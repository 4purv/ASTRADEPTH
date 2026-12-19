from dataclasses import dataclass
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
import rasterio
from rasterio.enums import ColorInterp, Resampling
from rasterio.warp import reproject
from affine import Affine
from pyproj import CRS, Transformer
from .config import MAX_PIXELS


@dataclass
class Scene:
    rgb: np.ndarray
    valid: np.ndarray
    transform: Affine | None = None
    crs: object = None

    @property
    def shape(self):
        return self.valid.shape


def read_scene(path: Path) -> Scene:
    if path.suffix.lower() in ('.tif', '.tiff'):
        with rasterio.open(path) as src:
            if src.width * src.height > MAX_PIXELS:
                raise ValueError('Image exceeds 16 million pixels. Crop a smaller study area first.')
            if src.count < 3:
                raise ValueError('Optical TIFF needs at least three RGB bands.')
            if src.crs and src.transform == Affine.identity():
                raise ValueError('TIFF has a CRS but no usable affine geotransform.')
            colors = src.colorinterp
            bands = [colors.index(c) + 1 for c in (ColorInterp.red, ColorInterp.green, ColorInterp.blue)] if all(c in colors for c in (ColorInterp.red, ColorInterp.green, ColorInterp.blue)) else [1, 2, 3]
            data = src.read(bands, masked=True).astype(np.float32)
            valid = (~np.ma.getmaskarray(data).any(axis=0)) & np.isfinite(data.data).all(axis=0)
            rgb = np.zeros((*valid.shape, 3), dtype=np.uint8)
            if not valid.any():
                raise ValueError('No valid RGB pixels.')
            for i in range(3):
                band = data.data[i]
                if all(src.dtypes[b-1] == 'uint8' for b in bands):
                    rgb[..., i] = np.clip(band, 0, 255).astype('uint8')
                else:
                    lo, hi = np.percentile(band[valid], [2, 98])
                    rgb[..., i] = (np.clip((np.nan_to_num(band)-lo)/max(hi-lo, 1e-6), 0, 1)*255).astype('uint8')
            rgb[~valid] = 0
            scene = Scene(rgb, valid, src.transform if src.crs else None, src.crs)
    else:
        with Image.open(path) as im:
            if im.width * im.height > MAX_PIXELS:
                raise ValueError('Image exceeds 16 million pixels.')
            im = ImageOps.exif_transpose(im).convert('RGBA')
            a = np.array(im)
            scene = Scene(a[..., :3], a[..., 3] > 0)
    if min(scene.shape) < 16 or not scene.valid.any():
        raise ValueError('Image needs valid pixels and dimensions of at least 16 x 16.')
    return scene


def write_raster(path, values, scene, units, tags=None):
    array = np.where(scene.valid & np.isfinite(values), values, -9999).astype('float32')
    profile = dict(driver='GTiff', width=array.shape[1], height=array.shape[0], count=1,
                   dtype='float32', nodata=-9999, compress='deflate', tiled=True)
    if scene.crs:
        profile.update(crs=scene.crs, transform=scene.transform)
    with rasterio.open(path, 'w', **profile) as dst:
        dst.write(array, 1)
        dst.set_band_unit(1, units)
        dst.update_tags(**(tags or {}))


def align_reference(path, scene):
    if not scene.crs:
        raise ValueError('Geospatial reference alignment requires a georeferenced RGB image.')
    with rasterio.open(path) as src:
        if not src.crs or src.count != 1:
            raise ValueError('Reference must be a single-band georeferenced elevation raster.')
        result = np.full(scene.shape, np.nan, dtype='float32')
        values = src.read(1, masked=True).astype('float32').filled(np.nan)
        reproject(values, result, src_transform=src.transform, src_crs=src.crs,
                  dst_transform=scene.transform, dst_crs=scene.crs, src_nodata=np.nan,
                  dst_nodata=np.nan, resampling=Resampling.bilinear)
        return result


def local_coordinates(scene, rows, cols):
    if not scene.crs:
        return cols.astype(float), -rows.astype(float)
    t = scene.transform
    x = t.a*(cols+.5)+t.b*(rows+.5)+t.c
    y = t.d*(cols+.5)+t.e*(rows+.5)+t.f
    lon, lat = Transformer.from_crs(scene.crs, 'EPSG:4326', always_xy=True).transform(
        *(t * (scene.shape[1]/2, scene.shape[0]/2)))
    local = CRS.from_proj4(f'+proj=aeqd +lat_0={lat} +lon_0={lon} +datum=WGS84 +units=m')
    return Transformer.from_crs(scene.crs, local, always_xy=True).transform(x, y)


def slope_degrees(values, scene):
    if not scene.crs:
        return None
    # Local metric Jacobian respects rotation and angular/projected source CRSs.
    h, w = scene.shape
    r = np.array([h/2, h/2, h/2+1]); c = np.array([w/2, w/2+1, w/2])
    x, z = local_coordinates(scene, r, c)
    matrix = np.array([[x[1]-x[0], z[1]-z[0]], [x[2]-x[0], z[2]-z[0]]])
    dr, dc = np.gradient(values)
    inv = np.linalg.inv(matrix)
    gx = inv[0, 0]*dc + inv[0, 1]*dr
    gz = inv[1, 0]*dc + inv[1, 1]*dr
    return np.degrees(np.arctan(np.hypot(gx, gz))).astype('float32')
