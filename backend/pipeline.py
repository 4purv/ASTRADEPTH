import hashlib
import json
import time
from pathlib import Path
import numpy as np
import rasterio
from PIL import Image
from . import inference
from .config import DEM
from .raster import read_scene, write_raster, slope_degrees, align_reference
from .calibration import fit_affine, gcp_anchors, dem_anchors
from .metrics import metrics
from .terrain import build_terrain
from .automatic import discover_dem, dem_surfaces
from .matching import find_known_image


def save_json(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def digest(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def run_job(folder: Path, options, progress):
    started = time.monotonic()
    progress('Reading RGB and spatial metadata', 8)
    scene = read_scene(folder / options['image'])
    progress('Checking local RGB dataset for a matching scene', 10)
    matched = find_known_image(scene) if not scene.crs and options.get('auto_match', False) else None
    match_info, matched_heights = matched if matched else (None, None)
    warnings = ['Research baseline: survey-grade accuracy has not been established.']
    if scene.crs and options.get('datum', 'unknown') == 'unknown':
        warnings.append('Vertical datum is unspecified. Confirm it before comparing absolute elevations.')
    if not scene.crs and (options.get('dem') or options.get('gcps')):
        raise ValueError('Calibration requires a georeferenced input. This image has no CRS/affine transform.')
    discovery = None
    sources_paths = []
    if scene.crs and not options.get('gcps'):
        if options.get('dem'):
            sources_paths = [folder / options['dem']]
        else:
            if options.get('datum', 'unknown') not in ('unknown', 'EGM96'):
                raise ValueError('Automatic SRTM-derived tiles are not converted to your selected vertical datum. Supply a DEM/GCPs in that datum or select Unspecified/EGM96.')
            sources_paths, discovery = discover_dem(scene, progress, options.get('dem_provider','auto'))
            if discovery.get('vertical_datum') and options.get('datum','unknown')=='unknown':
                options={**options,'datum':discovery['vertical_datum']}
                warnings=[w for w in warnings if not w.startswith('Vertical datum is unspecified')]
    progress('Running Depth Anything V2', 22)
    raw, model_info = inference.predict(scene.rgb, quality=options['quality']) if options.get('quality') else inference.predict(scene.rgb)
    if not model_info.get('fine_tuned'):
        warnings.append('This model has not been fine-tuned on remote-sensing imagery.')
    lo, hi = np.percentile(raw[scene.valid], [1, 99])
    if hi-lo < 1e-6 and matched_heights is None and not scene.crs:
        raise ValueError('Predicted relative depth is constant. Try a different image.')
    relative = np.clip((raw-lo)/max(hi-lo,1e-6), 0, 1).astype('float32')
    if options.get('invert'):
        relative = 1-relative
    relative[~scene.valid] = np.nan
    if matched_heights is not None:
        valid = scene.valid & np.isfinite(matched_heights)
        if not valid.any(): raise ValueError('Matched labels contain no valid pixels.')
        ml, mh = np.percentile(matched_heights[valid], [1,99])
        relative = np.clip((matched_heights-ml)/max(mh-ml,1e-6),0,1).astype('float32')
        if options.get('invert'): relative = 1-relative
        scene.valid = valid
        relative[~valid]=np.nan
        warnings.append('Matched GAMUS height labels were reused. This is dataset-assisted reconstruction, not unseen-image model validation.')
    if not scene.crs and not match_info:
        warnings.append('No location metadata or strict local RGB match found. SRTM cannot identify an unknown picture; output remains relative.')
    calibration = None
    baseline = None
    mode = 'relative'
    product_type = 'dataset_assisted_relative' if matched_heights is not None else 'predicted_relative'
    values = relative
    progress('Calibrating elevation anchors', 52)
    if scene.crs:
        if options.get('gcps'):
            x, y = gcp_anchors(folder / options['gcps'], relative, scene)
            sources = [options['gcps']]
            method = 'GCP robust affine regression'
            scale, offset, calibration = fit_affine(x, y)
            values = (relative*scale+offset).astype('float32')
            product_type = 'gcp_calibrated_dsm'
        else:
            baseline, lowpass = dem_surfaces(sources_paths, relative, scene)
            sources = [p.name for p in sources_paths]
            try:
                x, y, sources = dem_anchors(sources_paths, relative, scene)
                scale, offset, calibration = fit_affine(x,y)
                if abs(calibration['feature_anchor_correlation']) < .5:
                    raise ValueError('Weak model/DEM correlation; inferred structural scale is unreliable.')
                values = baseline + scale*np.where(np.isfinite(lowpass), relative-lowpass, 0)
                product_type = 'dem_anchored_dsm'
                method = 'DEM terrain plus calibrated native-grid high-frequency relative residual'
            except ValueError as exc:
                values = baseline
                scale, offset = 0, 0
                calibration = dict(anchor_count=0, scale=None, offset=None, fit_rmse_m=None,
                                   feature_anchor_correlation=None, note=str(exc))
                product_type = 'dem_baseline'
                method = 'DEM-only baseline: structural scale could not be established'
                warnings.append(f'{exc} Showing absolute DEM terrain only; building heights have not been recovered.')
            warnings.append('Coarse DEM anchors constrain broad elevations, not individual building heights. SRTM is not a bare-earth DTM everywhere.')
        calibration.update(method=method, sources=sources, vertical_datum=options.get('datum', 'unknown'))
        if calibration['feature_anchor_correlation'] is not None and abs(calibration['feature_anchor_correlation']) < .5:
            warnings.append('Weak feature/anchor correlation. Treat this calibrated DSM as low-confidence.')
        if scale < 0:
            warnings.append('Calibration fitted a negative height orientation; inspect anchor quality and terrain geometry.')
        scene.valid &= np.isfinite(values)
        if not scene.valid.any(): raise ValueError('DEM coverage contains no usable elevations.')
        values = np.where(scene.valid, values, np.nan).astype('float32')
        mode = 'absolute'
    units = 'm' if mode == 'absolute' else 'relative (0-1)'
    slope = slope_degrees(values, scene) if mode == 'absolute' else None
    progress('Writing elevation rasters and preview mesh', 72)
    tags = dict(product=product_type,
                model=model_info['backbone'], vertical_datum=options.get('datum', 'not applicable'),
                accuracy='unvalidated research baseline', height_units=units)
    write_raster(folder / 'dsm.tif', values, scene, units, tags)
    write_raster(folder / 'relative.tif', relative, scene, 'relative', {'product': 'normalized relative inverse-depth feature'})
    if slope is not None:
        write_raster(folder / 'slope.tif', slope, scene, 'degree', {'method': 'local metric Jacobian at scene center'})
    finite = values[scene.valid]
    preview = np.nan_to_num((values-finite.min())/max(float(np.ptp(finite)), 1e-6))
    Image.fromarray((preview*65535).astype('uint16')).save(folder / 'heightmap.png')
    mesh = build_terrain(values, scene, slope, folder)
    save_json(folder / 'terrain.json', mesh)
    validation = None
    if options.get('reference'):
        if not options.get('reference_confirmed'):
            raise ValueError('Confirm reference independence, image alignment, and matching units/datum for absolute validation.')
        if matched_heights is not None:
            raise ValueError('Disable known-image label reuse before independent validation.')
        refpath = folder / options['reference']
        if options.get('dem') and digest(refpath) == digest(folder / options['dem']):
            raise ValueError('Calibration DEM and validation reference are identical; use independent reference data.')
        if any(digest(refpath) == digest(p) for p in DEM.rglob('*') if p.suffix in ('.tif', '.hgt')):
            raise ValueError('Validation reference matches a bundled calibration DEM. Use independent data.')
        progress('Validating against independent reference', 90)
        if mode == 'absolute':
            with rasterio.open(refpath) as src:
                reference_datum = src.tags().get('vertical_datum')
            if reference_datum and reference_datum != options.get('datum'):
                raise ValueError(f'Reference datum is {reference_datum}, but anchors are {options.get("datum", "unknown")}. Convert the datum or provide matching anchors before metric validation.')
            reference = align_reference(refpath, scene)
            validation_units = 'm'
            alignment = 'bilinear to RGB grid; no vertical datum conversion'
        else:
            with rasterio.open(refpath) as src:
                if src.count != 1 or (src.height, src.width) != scene.shape or src.crs:
                    raise ValueError('Relative validation needs a single-band reference with the same pixel grid and no CRS, such as the supplied GAMUS nDSM TIFF.')
                reference = src.read(1, masked=True).astype('float32').filled(np.nan)
            valid = scene.valid & np.isfinite(reference) & (reference>=0) & (reference<1000)
            if valid.sum()<3:
                raise ValueError('Insufficient valid relative reference pixels.')
            rl, rh = np.percentile(reference[valid], [1,99])
            if rh-rl<1e-6:
                raise ValueError('Constant reference: normalized relative accuracy is undefined.')
            reference = np.where(valid, np.clip((reference-rl)/(rh-rl),0,1), np.nan)
            validation_units = 'relative (0-1)'
            alignment = 'same pixel grid; reference independently 1st/99th-percentile normalized; no metric accuracy claim'
        validation = metrics(values, reference, scene.valid)
        write_raster(folder / 'error.tif', values-reference, scene, validation_units,
                     {'product': 'signed independent reference residual: prediction minus reference'})
        if baseline is not None:
            baseline_metrics = metrics(baseline, reference, scene.valid & np.isfinite(values))
            validation['dem_baseline'] = baseline_metrics
            validation['rmse_improvement_over_dem_m'] = baseline_metrics['rmse'] - validation['rmse']
            if validation['rmse_improvement_over_dem_m'] < 0:
                warnings.append('The model residual made RMSE worse than the DEM baseline on this reference. Use the baseline or improve training/anchors.')
        validation.update(units=validation_units, landscape=options['landscape'],
                          alignment=alignment,
                          independence='user-confirmed; identical calibration files rejected')
    result = dict(mode=mode, units=units, width=scene.shape[1], height=scene.shape[0],
                  crs=str(scene.crs) if scene.crs else None,
                  transform=list(scene.transform)[:6] if scene.crs else None,
                  model=model_info, calibration=calibration, validation=validation,
                  product_type=product_type, dataset_match=match_info, dem_discovery=discovery,
                  visual_exports=['textured GLB model', 'self-contained interactive HTML', 'current-view PNG'],
                  statistics=dict(min=float(finite.min()), max=float(finite.max()), mean=float(finite.mean()), valid_pixels=int(scene.valid.sum())),
                  warnings=warnings, landscape=options['landscape'],
                  elapsed_seconds=round(time.monotonic()-started, 2), input_sha256=digest(folder / options['image']),
                  preview_vertices=mesh['vertices'], slope_note='Local scene-center metric approximation; preview is decimated, downloads retain the input raster grid.',
                  downloads=['dsm.tif', 'relative.tif', 'heightmap.png', 'report.json'] + (['slope.tif'] if slope is not None else []) + (['error.tif'] if validation else []))
    save_json(folder / 'report.json', result)
    return result
