import json
import numpy as np
import rasterio
from rasterio.transform import from_origin
from backend.raster import Scene, write_raster
from backend.terrain import build_terrain
from backend.surfaces import surface_mesh
from backend.measurement import sample


def test_relative_view_preserves_metric_output_and_texture(tmp_path):
    n=32
    scene=Scene(np.full((n,n,3),120,dtype='uint8'),np.ones((n,n),bool),from_origin(500000,3100000,2,2),'EPSG:32643')
    with rasterio.open(tmp_path/'image.tif','w',driver='GTiff',width=n,height=n,count=3,dtype='uint8',crs=scene.crs,transform=scene.transform) as dst:
        dst.write(scene.rgb.transpose(2,0,1))
    (tmp_path/'options.json').write_text(json.dumps({'image':'image.tif'}))
    z=np.full((n,n),100,dtype='float32')
    rel=(np.indices((n,n))[0]/31).astype('float32')
    write_raster(tmp_path/'dsm.tif',z,scene,'m')
    write_raster(tmp_path/'relative.tif',rel,scene,'relative')
    write_raster(tmp_path/'slope.tif',z*0,scene,'degree')
    original=build_terrain(z,scene,z*0,tmp_path)
    (tmp_path/'terrain.json').write_text(json.dumps(original))
    before=[(tmp_path/p).read_bytes() for p in ['dsm.tif','texture.png','terrain.json']]
    relative=surface_mesh(tmp_path,'relative')
    assert np.ptp(np.array(relative['positions']).reshape(-1,3)[:,1])>0
    assert relative['horizontal_units']=='pixels' and relative['slopes'] is None
    assert surface_mesh(tmp_path)['positions']==original['positions']
    assert sample(tmp_path,15,15,'relative')['units']=='relative'
    assert sample(tmp_path,15,15,'relative')['slope_degrees'] is None
    assert sample(tmp_path,15,15)['elevation']==100
    assert before==[(tmp_path/p).read_bytes() for p in ['dsm.tif','texture.png','terrain.json']]
