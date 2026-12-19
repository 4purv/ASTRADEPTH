"""Read native raster samples; measurements never use exaggerated display vertices."""
import numpy as np
import rasterio
from rasterio.windows import Window
from .raster import Scene, local_coordinates


def sample(folder, row, col, surface='elevation'):
    with rasterio.open(folder/('relative.tif' if surface == 'relative' else 'dsm.tif')) as src:
        if not (0 <= row < src.height and 0 <= col < src.width):
            raise ValueError('Pixel is outside the elevation raster.')
        value = src.read(1, window=Window(col,row,1,1), masked=True)
        if np.ma.is_masked(value[0,0]) or not np.isfinite(value[0,0]):
            raise ValueError('No elevation data at this pixel.')
        result = dict(row=row, col=col, elevation=float(value[0,0]), units=src.units[0] or 'relative',
                      slope_degrees=None, x=None, y=None, crs=str(src.crs) if src.crs else None,
                      local_east_m=None, local_north_m=None)
        if src.crs:
            x,y = src.xy(row,col)
            result.update(x=x, y=y)
            scene = Scene(np.empty((0,0,3)), np.empty((src.height,src.width),dtype=bool), src.transform, src.crs)
            east,north = local_coordinates(scene, np.array([row]), np.array([col]))
            result.update(local_east_m=float(east[0]),local_north_m=float(north[0]))
    if surface != 'relative' and (folder/'slope.tif').exists():
        with rasterio.open(folder/'slope.tif') as src:
            s = src.read(1, window=Window(col,row,1,1), masked=True)[0,0]
            if not np.ma.is_masked(s) and np.isfinite(s):
                result['slope_degrees'] = float(s)
    return result
