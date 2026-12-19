import json
import struct
from pathlib import Path
import numpy as np
import pytest
import h5py
from PIL import Image
import rasterio
from rasterio.transform import from_origin
from backend.exports import textured_glb
from backend.raster import Scene, write_raster
from backend.terrain import build_terrain
from backend.automatic import geographic_bounds, discover_dem, dem_surfaces
from backend.matching import find_known_image
from backend.pipeline import run_job
from scripts.download_srtm import tile_names


def test_glb_embeds_texture_correct_winding_and_relief(tmp_path):
    rgb=np.zeros((20,20,3),dtype='uint8');rgb[:10,:,0]=255;rgb[10:,:,2]=255
    s=Scene(rgb,np.ones((20,20),bool))
    mesh=build_terrain(np.indices((20,20))[0]/19,s,None,tmp_path)
    png=(tmp_path/'texture.png').read_bytes()
    data=textured_glb(mesh,png,2)
    magic,version,total=struct.unpack_from('<III',data)
    assert magic==0x46546c67 and version==2 and total==len(data)
    size,kind=struct.unpack_from('<II',data,12)
    doc=json.loads(data[20:20+size]);binary=data[28+size:]
    def array(index,dtype):
        v=doc['bufferViews'][index];return np.frombuffer(binary[v['byteOffset']:v['byteOffset']+v['byteLength']],dtype=dtype)
    pos=array(0,'<f4').reshape(-1,3);normal=array(1,'<f4').reshape(-1,3)
    indices=array(3,'<u4').reshape(-1,3);original=np.array(mesh['positions']).reshape(-1,3)
    assert np.allclose(pos[:,1],original[:,1]*2)
    assert np.allclose(pos[:,2],-original[:,2])
    face_normal=np.cross(pos[indices[:,1]]-pos[indices[:,0]],pos[indices[:,2]]-pos[indices[:,0]])
    assert (face_normal[:,1]>0).all() and np.allclose(np.linalg.norm(normal,axis=1),1)
    image=doc['bufferViews'][doc['images'][0]['bufferView']]
    assert binary[image['byteOffset']:image['byteOffset']+image['byteLength']]==png


def test_tile_selection_including_south_west_and_limits():
    assert tile_names((77.1,28.2,78,29))==['N28E077.hgt']
    assert tile_names((-1.2,-2.1,-.2,-1.1))==['S03W002.hgt','S03W001.hgt','S02W002.hgt','S02W001.hgt']
    with pytest.raises(ValueError):tile_names((0,0,20,20))


def test_metric_glb_preserves_physical_scale(tmp_path):
    s=Scene(np.zeros((20,20,3),dtype='uint8'),np.ones((20,20),bool),from_origin(500000,3100000,2,2),'EPSG:32643')
    mesh=build_terrain(np.indices((20,20))[0].astype(float),s,None,tmp_path)
    data=textured_glb(mesh,(tmp_path/'texture.png').read_bytes())
    size=struct.unpack_from('<I',data,12)[0];doc=json.loads(data[20:20+size]);binary=data[28+size:]
    v=doc['bufferViews'][0]
    p=np.frombuffer(binary[v['byteOffset']:v['byteOffset']+v['byteLength']],dtype='<f4').reshape(-1,3)
    assert np.ptp(p[:,1])==pytest.approx(19,abs=.001)
    assert np.ptp(p[:,0])==pytest.approx(38,abs=.1)


def test_discovery_uses_bounds_and_cache(tmp_path,monkeypatch):
    s=Scene(np.zeros((20,20,3),dtype='uint8'),np.ones((20,20),bool),from_origin(77.2,28.8,.001,.001),'EPSG:4326')
    monkeypatch.setattr('backend.automatic.DEM',tmp_path)
    calls=[]
    monkeypatch.setattr('backend.automatic.download',lambda bounds,out:calls.append((bounds,out)))
    paths,info=discover_dem(s,lambda *args:None)
    assert info['tiles']==['N28E077.hgt'] and calls[0][1]==tmp_path
    assert paths==[tmp_path/'N28E077.hgt']


def test_native_dem_baseline_and_lowpass(tmp_path):
    transform=from_origin(500000,3100000,2,2)
    s=Scene(np.zeros((64,64,3),dtype='uint8'),np.ones((64,64),bool),transform,'EPSG:32643')
    coarse=Scene(np.zeros((8,8,3),dtype='uint8'),np.ones((8,8),bool),from_origin(500000,3100000,16,16),'EPSG:32643')
    p=tmp_path/'dem.tif';write_raster(p,np.ones((8,8))*250,coarse,'m')
    base,low=dem_surfaces([p],np.ones((64,64),dtype='float32')*.5,s)
    assert np.allclose(base,250) and np.allclose(low,.5)


def test_known_image_match_and_reject_unrelated(tmp_path,monkeypatch):
    monkeypatch.setattr('backend.matching.DATA',tmp_path)
    image=tmp_path/'gamus/images/test/a_RGB.h5';height=tmp_path/'gamus/heights/test/a_AGL.h5'
    image.parent.mkdir(parents=True);height.parent.mkdir(parents=True)
    rgb=np.random.default_rng(2).integers(0,256,(64,64,3),dtype='uint8')
    with h5py.File(image,'w') as f:f['image']=rgb
    with h5py.File(height,'w') as f:f['image']=np.ones((64,64),dtype='float32')*8
    s=Scene(rgb,np.ones((64,64),bool));info,values=find_known_image(s)
    assert info['kind']=='paired_ndsm' and np.all(values==8) and not info['independent_validation']
    s.rgb=255-rgb
    assert find_known_image(s) is None


def test_flat_dem_falls_back_without_inventing_buildings(tmp_path,monkeypatch):
    n=32;t=from_origin(77.2,28.8,.001,.001);crs='EPSG:4326'
    rgb=np.full((3,n,n),120,dtype='uint8')
    with rasterio.open(tmp_path/'image.tif','w',driver='GTiff',count=3,width=n,height=n,dtype='uint8',crs=crs,transform=t) as f:f.write(rgb)
    s=Scene(rgb.transpose(1,2,0),np.ones((n,n),bool),t,crs)
    write_raster(tmp_path/'dem.tif',np.ones((n,n))*200,s,'m')
    monkeypatch.setattr('backend.inference.predict',lambda a:(np.indices(a.shape[:2])[0].astype(float),{'backbone':'TEST FIXTURE','device':'cpu'}))
    result=run_job(tmp_path,dict(image='image.tif',dem='dem.tif',landscape='urban'),lambda *args:None)
    assert result['mode']=='absolute' and result['product_type']=='dem_baseline'
    with rasterio.open(tmp_path/'dsm.tif') as f:assert np.allclose(f.read(1),200)
