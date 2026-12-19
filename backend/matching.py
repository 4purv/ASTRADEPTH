"""Conservative known-image retrieval; never guesses global location from appearance."""
from pathlib import Path
import h5py
import numpy as np
from PIL import Image
from affine import Affine
from .config import DATA
from .raster import read_scene


def signature(rgb):
    return np.asarray(Image.fromarray(rgb).resize((64,64), Image.Resampling.BILINEAR), dtype=float)


def find_known_image(scene):
    # Local paired GAMUS labels can refine known scenes; local RGB GeoTIFFs can
    # restore lost georeferencing. No dataset labels are used as validation truth.
    candidates = sorted((DATA/'gamus/images').rglob('*_RGB.h5'))[:256]
    candidates += sorted((DATA/'catalog').rglob('*.tif'))[:256]
    candidates += sorted((DATA/'catalog').rglob('*.tiff'))[:256]
    target = signature(scene.rgb)
    if target.std() < 8: return None
    matches = []
    for path in candidates:
        try:
            if path.suffix == '.h5':
                with h5py.File(path, 'r') as f: rgb = np.asarray(f['image'])
            else:
                rgb = read_scene(path).rgb
            if abs(rgb.shape[1]/rgb.shape[0] - scene.shape[1]/scene.shape[0]) > .002: continue
            thumb = signature(rgb)
            if thumb.std() < 8: continue
            corr = float(np.corrcoef(target.ravel(),thumb.ravel())[0,1])
            error = float(np.mean(np.abs(target-thumb)))
            if corr < .995 or error > 3: continue
            # Verify full-image correspondence (allow resized/JPEG copies only).
            compared = np.array(Image.fromarray(rgb).resize((scene.shape[1],scene.shape[0]),Image.Resampling.BILINEAR),dtype=float)
            mae = float(np.mean(np.abs(scene.rgb.astype(float)-compared)))
            if mae > 5: continue
            matches.append((mae,path,rgb.shape[:2],corr))
        except (OSError, KeyError, ValueError): continue
    matches.sort(key=lambda a:a[0])
    if not matches or (len(matches)>1 and matches[1][0]-matches[0][0]<1): return None
    mae,path,shape,corr = matches[0]
    info = dict(source=str(path.relative_to(DATA)), rgb_mae_255=mae, rgb_correlation=corr,
                method='strict same-image retrieval; no global place recognition', independent_validation=False)
    if path.suffix == '.h5':
        label = DATA/'gamus/heights'/path.parent.name/path.name.replace('_RGB','_AGL')
        if not label.exists(): return None
        with h5py.File(label,'r') as f: values=np.asarray(f['image'],dtype='float32')
        if values.shape != shape: return None
        # Conservative nearest sampling retains label holes when resizing.
        values=np.array(Image.fromarray(values).resize((scene.shape[1],scene.shape[0]),Image.Resampling.NEAREST))
        values[(values<0)|~np.isfinite(values)] = np.nan
        if np.isfinite(values).sum()<100: return None
        info.update(kind='paired_ndsm', note='Known dataset height labels reused for reconstruction; not independent model accuracy.')
        return info, values
    known=read_scene(path)
    if not known.crs: return None
    scene.crs=known.crs
    scene.transform=known.transform * Affine.scale(shape[1]/scene.shape[1],shape[0]/scene.shape[0])
    scene.valid &= np.array(Image.fromarray(known.valid.astype('uint8')).resize((scene.shape[1],scene.shape[0]),Image.Resampling.NEAREST)).astype(bool)
    info.update(kind='restored_georeferencing', note='Coordinates recovered from a matching local RGB GeoTIFF.')
    return info, None
