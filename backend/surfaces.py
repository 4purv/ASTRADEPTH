"""Select display surfaces without changing calibrated scientific outputs."""
import json
import numpy as np
import rasterio
from .raster import read_scene, Scene
from .terrain import build_terrain


def surface_mesh(folder, surface='elevation'):
    if surface == 'elevation':
        return json.loads((folder/'terrain.json').read_text())
    if surface != 'relative':
        raise ValueError('Unknown surface')
    options = json.loads((folder/'options.json').read_text())
    optical = read_scene(folder/options['image'])
    with rasterio.open(folder/'relative.tif') as src:
        values = src.read(1, masked=True).astype('float32').filled(np.nan)
    valid = optical.valid & np.isfinite(values)
    # Relative display has an arbitrary vertical scale; do not export it as metres.
    scene = Scene(optical.rgb, valid)
    mesh = build_terrain(values, scene, None, folder, write_texture=False)
    finite = values[valid]
    mesh['statistics'] = dict(min=float(finite.min()), max=float(finite.max()),
                              mean=float(finite.mean()), valid_pixels=int(valid.sum()))
    mesh['surface'] = 'relative'
    return mesh
