"""Coordinate-based DEM discovery and native-grid residual fusion."""
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject, transform_bounds
from rasterio.windows import from_bounds, Window
from .config import DEM
from scripts.download_srtm import download, tile_names


def geographic_bounds(scene):
    h, w = scene.shape
    corners = [scene.transform * p for p in [(0, 0), (w, 0), (w, h), (0, h)]]
    xs, ys = zip(*corners)
    bounds = transform_bounds(scene.crs, 'EPSG:4326', min(xs), min(ys), max(xs), max(ys), densify_pts=21)
    if not np.isfinite(bounds).all(): raise ValueError('Unable to locate image bounds in WGS84.')
    return bounds


def discover_dem(scene, progress, provider='auto'):
    bounds = geographic_bounds(scene)
    from .settings import setting
    from .opentopography import fetch_srtm
    if provider=='auto':provider=setting('ASTRA_DEM_PROVIDER','auto')
    if provider=='auto':provider='opentopography' if setting('OPENTOPOGRAPHY_API_KEY') else 'tilezen'
    if provider=='opentopography':return fetch_srtm(bounds,progress)
    if provider!='tilezen':raise ValueError('Unknown DEM provider in configuration')
    names = tile_names(bounds)
    missing = [name for name in names if not (DEM/name).exists()]
    progress(f'Locating {len(names)} covering DEM tiles ({len(missing)} to download)', 15)
    try:
        download(bounds, DEM)
    except Exception as exc:
        raise ValueError(f'Automatic DEM download failed: {exc}. Check internet access or provide a covering DEM in advanced options.') from exc
    return [DEM/name for name in names], dict(bounds_wgs84=list(bounds), tiles=names,
        newly_downloaded=missing, provider='Mapzen/Tilezen SRTM-derived multi-source DEM',
        matching='coordinate overlap, not visual similarity')


def dem_surfaces(paths, relative, scene):
    """Return interpolated DEM and feature low-pass sampled through the same DEM grid."""
    baseline = np.full(scene.shape, np.nan, dtype='float32')
    lowpass = np.full_like(baseline, np.nan)
    h, w = scene.shape
    corners = [scene.transform*p for p in [(0,0), (w,0), (w,h), (0,h)]]
    xs, ys = zip(*corners)
    masked = np.where(scene.valid, relative, np.nan).astype('float32')
    for path in paths:
        with rasterio.open(path) as src:
            if not src.crs or src.count != 1: continue
            b = transform_bounds(scene.crs, src.crs, min(xs), min(ys), max(xs), max(ys), densify_pts=21)
            try:
                win = from_bounds(*b, transform=src.transform)
                # Read a one-cell halo for interpolation at boundaries.
                left, top = int(np.floor(win.col_off))-1, int(np.floor(win.row_off))-1
                right, bottom = int(np.ceil(win.col_off+win.width))+1, int(np.ceil(win.row_off+win.height))+1
                win = Window(left, top, right-left, bottom-top).intersection(Window(0,0,src.width,src.height))
            except rasterio.errors.WindowError: continue
            if win.width*win.height > 4_000_000: raise ValueError('DEM overlap is too large; crop the image.')
            elevation = src.read(1, window=win, masked=True).astype('float32').filled(np.nan)
            feature = np.full_like(elevation, np.nan)
            t = src.window_transform(win)
            reproject(masked, feature, src_transform=scene.transform, src_crs=scene.crs,
                      dst_transform=t, dst_crs=src.crs, src_nodata=np.nan, dst_nodata=np.nan, resampling=Resampling.average)
            for source, destination in [(elevation, baseline), (feature, lowpass)]:
                aligned = np.full(scene.shape, np.nan, dtype='float32')
                reproject(source, aligned, src_transform=t, src_crs=src.crs,
                          dst_transform=scene.transform, dst_crs=scene.crs,
                          src_nodata=np.nan, dst_nodata=np.nan, resampling=Resampling.bilinear)
                take = np.isnan(destination) & np.isfinite(aligned)
                destination[take] = aligned[take]
    if not (np.isfinite(baseline) & scene.valid).any():
        raise ValueError('Selected DEM has no valid coverage of the image.')
    return baseline, lowpass
