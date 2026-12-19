"""Integration check of coordinate lookup/download/cache, not an imagery accuracy test."""
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from rasterio.transform import from_bounds
from backend.raster import Scene
from backend.automatic import discover_dem, dem_surfaces

if __name__=='__main__':
    bounds=(78.1,28.1,78.12,28.12)
    shape=(64,64)
    scene=Scene(np.zeros((*shape,3),dtype='uint8'),np.ones(shape,bool),from_bounds(*bounds,64,64),'EPSG:4326')
    paths,lookup=discover_dem(scene,lambda message,p:print(message,flush=True))
    baseline,_=dem_surfaces(paths,np.ones(shape,dtype='float32')*.5,scene)
    assert np.isfinite(baseline).all()
    _,cached=discover_dem(scene,lambda message,p:print(message,flush=True))
    assert not cached['newly_downloaded']
    result=dict(note='Coordinate-only synthetic grid integration test; no optical accuracy claim.',lookup=lookup,
                baseline_min_m=float(baseline.min()),baseline_max_m=float(baseline.max()),cache_reuse=True)
    Path('examples/automatic-dem-check.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
