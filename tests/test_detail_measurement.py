import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from PIL import Image
from backend.detail import multiscale
from backend.measurement import sample
from backend.raster import Scene, write_raster
from backend.pipeline import run_job


def test_tiled_alignment_preserves_global_plane_without_seams():
    r,c=np.indices((120,160))
    rgb=np.stack((r,c,r+c),axis=-1).astype('uint8')
    calls=[]
    def infer(a):
        calls.append(a.shape)
        z=a[...,0].astype(float)+a[...,1]*.2
        return z if len(calls)==1 else z*3+50
    actual,info=multiscale(rgb,infer,tile_size=64,overlap=16)
    assert len(calls)>1 and info['rejected_tiles']==0
    assert np.allclose(actual,r+c*.2,atol=1e-4)


def test_tiled_negative_orientation_falls_back_to_global():
    r,c=np.indices((80,100));rgb=np.stack((r,c,r+c),-1).astype('uint8')
    calls=[]
    def infer(a):
        calls.append(1)
        return a[...,0].astype(float)*(1 if len(calls)==1 else -1)
    out,info=multiscale(rgb,infer,tile_size=48,overlap=16)
    assert info['tiles']==info['rejected_tiles']
    assert np.allclose(out,r)


def test_measure_native_raster_not_decimated_mesh(tmp_path):
    s=Scene(np.zeros((32,32,3),dtype='uint8'),np.ones((32,32),bool),from_origin(500000,3100000,2,2),'EPSG:32643')
    s.valid[1,1]=False
    z=np.indices(s.shape)[0].astype(float)+100
    write_raster(tmp_path/'dsm.tif',z,s,'m')
    write_raster(tmp_path/'slope.tif',np.full(s.shape,26.565),s,'degree')
    a,b=sample(tmp_path,3,4),sample(tmp_path,13,4)
    assert a['elevation']==103 and b['elevation']-a['elevation']==10
    assert abs(b['local_north_m']-a['local_north_m'])==pytest.approx(20,abs=.05)
    assert a['slope_degrees']==pytest.approx(26.565,abs=.001)
    with pytest.raises(ValueError,match='No elevation'):sample(tmp_path,1,1)
    with pytest.raises(ValueError,match='outside'):sample(tmp_path,32,1)


def test_relative_reference_is_unitless_and_label_retrieval_off(tmp_path,monkeypatch):
    s=Scene(np.zeros((32,32,3),dtype='uint8'),np.ones((32,32),bool))
    Image.fromarray(s.rgb).save(tmp_path/'image.png')
    z=np.indices(s.shape)[0].astype(float)
    write_raster(tmp_path/'reference.tif',z*3,s,'m')
    monkeypatch.setattr('backend.inference.predict',lambda a:(z,{'backbone':'FIXTURE','device':'cpu'}))
    monkeypatch.setattr('backend.pipeline.find_known_image',lambda a:pytest.fail('Label retrieval must be opt-in'))
    result=run_job(tmp_path,dict(image='image.png',reference='reference.tif',reference_confirmed=True,landscape='urban'),lambda *a:None)
    assert result['validation']['units']=='relative (0-1)'
    assert result['validation']['rmse']<1e-6
    assert 'error.tif' in result['downloads']


def test_explicit_vertical_datum_mismatch_is_rejected(tmp_path,monkeypatch):
    s=Scene(np.zeros((32,32,3),dtype='uint8'),np.ones((32,32),bool),from_origin(500000,3100000,2,2),'EPSG:32643')
    with rasterio.open(tmp_path/'image.tif','w',driver='GTiff',height=32,width=32,count=3,dtype='uint8',crs=s.crs,transform=s.transform) as dst:dst.write(s.rgb.transpose(2,0,1))
    z=np.indices(s.shape)[0].astype(float)
    write_raster(tmp_path/'dem.tif',z+100,s,'m')
    write_raster(tmp_path/'reference.tif',z+110,s,'m',{'vertical_datum':'NAVD88'})
    monkeypatch.setattr('backend.inference.predict',lambda a:(z,{'backbone':'FIXTURE','device':'cpu'}))
    with pytest.raises(ValueError,match='Reference datum'):
        run_job(tmp_path,dict(image='image.tif',dem='dem.tif',reference='reference.tif',reference_confirmed=True,datum='EGM96',landscape='urban'),lambda *a:None)
