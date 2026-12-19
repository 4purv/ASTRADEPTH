import json
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject, transform_bounds
from rasterio.windows import from_bounds, Window
from sklearn.linear_model import HuberRegressor
from .raster import Scene


def fit_affine(features, heights):
    x, y = np.asarray(features, dtype=float), np.asarray(heights, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 4 or np.ptp(x) < 1e-5:
        raise ValueError('Need at least four valid anchors spanning different predicted heights.')
    if np.ptp(y) < .25:
        raise ValueError('Anchors are nearly flat; metric scale cannot be identified. Use GCPs spanning heights.')
    mean, std = x.mean(), x.std()
    reg = HuberRegressor(alpha=0, max_iter=500).fit(((x-mean)/std)[:, None], y)
    scale = float(reg.coef_[0]/std)
    offset = float(reg.intercept_ - scale*mean)
    residual = scale*x+offset-y
    corr = float(np.corrcoef(x, y)[0, 1])
    # Assess robust-fit support on inliers, so one bad GCP does not defeat Huber fitting.
    inliers = ~reg.outliers_
    inlier_corr = float(np.corrcoef(x[inliers], y[inliers])[0, 1]) if inliers.sum() >= 4 and np.std(y[inliers]) > 1e-9 and np.std(x[inliers]) > 1e-9 else 0.0
    if abs(inlier_corr) < .1 or abs(scale) < 1e-6:
        raise ValueError('Anchors show too little relation to predicted geometry for a defensible scale fit. Try better GCPs or fine-tuning.')
    return scale, offset, dict(anchor_count=len(x), scale=scale, offset=offset,
                              fit_rmse_m=float(np.sqrt(np.mean(residual**2))),
                              feature_anchor_correlation=corr, inlier_correlation=inlier_corr,
                              inlier_count=int(inliers.sum()),
                              note='Calibration fit residual, NOT independent validation accuracy.')


def gcp_anchors(path, relative, scene):
    points = json.loads(path.read_text(encoding='utf-8-sig'))
    if not isinstance(points, list) or not 4 <= len(points) <= 10000:
        raise ValueError('GCP JSON must contain 4 to 10000 points: row, col, elevation.')
    xs, ys, seen = [], [], set()
    for p in points:
        r, c, z = float(p['row']), float(p['col']), float(p['elevation'])
        if not all(np.isfinite([r, c, z])) or not r.is_integer() or not c.is_integer():
            raise ValueError('GCP rows/columns must be finite integer pixel indices; elevations must be finite.')
        r, c = int(r), int(c)
        if not (0 <= r < scene.shape[0] and 0 <= c < scene.shape[1]) or not scene.valid[r, c]:
            raise ValueError('GCP is outside the image or on a masked pixel.')
        if (r, c) in seen:
            raise ValueError('Duplicate GCP pixel coordinates.')
        seen.add((r, c)); xs.append(relative[r, c]); ys.append(z)
    return np.array(xs), np.array(ys)


def dem_anchors(paths, relative, scene):
    """Average the feature onto native DEM cells; never inflate anchors by upsampling DEM."""
    xs, ys, sources = [], [], []
    from rasterio.transform import array_bounds
    bounds = array_bounds(*scene.shape, scene.transform)
    masked = np.where(scene.valid, relative, np.nan).astype('float32')
    for path in paths:
        with rasterio.open(path) as src:
            if not src.crs or src.count != 1:
                continue
            b = transform_bounds(scene.crs, src.crs, *bounds, densify_pts=21)
            try:
                win = from_bounds(*b, transform=src.transform).round_offsets().round_lengths()
                win = win.intersection(Window(0, 0, src.width, src.height))
                if win.width < 1 or win.height < 1:
                    continue
            except rasterio.errors.WindowError:
                continue
            # Limit native-cell processing for oversized reference rasters.
            if win.width*win.height > 4_000_000:
                raise ValueError('DEM overlap is too large. Crop the reference raster first.')
            height = src.read(1, window=win, masked=True).astype('float32').filled(np.nan)
            aligned = np.full(height.shape, np.nan, dtype='float32')
            reproject(masked, aligned, src_transform=scene.transform, src_crs=scene.crs,
                      dst_transform=src.window_transform(win), dst_crs=src.crs,
                      src_nodata=np.nan, dst_nodata=np.nan, resampling=Resampling.average)
            ok = np.isfinite(aligned) & np.isfinite(height)
            x, y = aligned[ok], height[ok]
            if len(x):
                stride = max(1, int(np.ceil(len(x)/50000)))
                xs.extend(x[::stride]); ys.extend(y[::stride]); sources.append(path.name)
    if len(xs) < 8:
        raise ValueError('Fewer than eight overlapping DEM cells. Add a DEM covering this image, enlarge the study area, or provide GCPs.')
    return np.array(xs), np.array(ys), sources
