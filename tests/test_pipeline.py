import json
from pathlib import Path
import numpy as np
from PIL import Image
import pytest
import rasterio
from rasterio.transform import from_origin
from backend.raster import Scene, read_scene, write_raster, align_reference, slope_degrees
from backend.calibration import fit_affine, dem_anchors, gcp_anchors
from backend.metrics import metrics
from backend.pipeline import run_job
from backend.terrain import build_terrain


def scene(n=32, geo=True):
    rgb=np.full((n,n,3),100,dtype='uint8')
    return Scene(rgb,np.ones((n,n),bool),from_origin(500000,3100000,2,2) if geo else None,
                 rasterio.crs.CRS.from_epsg(32643) if geo else None)


def test_robust_fit_and_degenerate_rejection():
    x=np.linspace(0,1,100);y=70*x+125;y[0]=1000
    a,b,info=fit_affine(x,y)
    assert a==pytest.approx(70,abs=.05)
    assert b==pytest.approx(125,abs=.05)
    with pytest.raises(ValueError,match='flat'):
        fit_affine(x,np.ones(100))
    with pytest.raises(ValueError,match='four'):
        fit_affine([1,2],[1,2])


def test_geotiff_preserves_grid_and_mask(tmp_path):
    s=scene();s.valid[0,0]=False
    p=tmp_path/'dsm.tif';write_raster(p,np.full(s.shape,120.5),s,'m')
    with rasterio.open(p) as r:
        assert r.crs==s.crs and r.transform==s.transform
        assert r.read(1,masked=True).mask[0,0]
        assert r.read(1)[1,1]==120.5 and r.units==('m',)


def test_native_dem_cells_are_not_upsampled_anchors(tmp_path):
    s=scene(64);r,c=np.indices(s.shape);relative=(r+c).astype('float32')
    dem_scene=scene(8);dem_scene.transform=from_origin(500000,3100000,16,16)
    expected=relative.reshape(8,8,8,8).mean(axis=(1,3))
    path=tmp_path/'coarse.tif';write_raster(path,expected*3+100,dem_scene,'m')
    x,y,sources=dem_anchors([path],relative,s)
    assert len(x)==64
    a,b,_=fit_affine(x,y)
    assert a==pytest.approx(3,abs=.01) and b==pytest.approx(100,abs=.01)


def test_nodata_metrics_and_constant_correlation():
    result=metrics(np.array([1.,3.,np.nan,5]),np.array([2.,2.,9,4]))
    assert result['rmse']==1 and result['mae']==1 and result['count']==3
    assert metrics(np.ones(4),np.arange(4.))['pearson_r'] is None


def test_metric_slope():
    s=scene();r,c=np.indices(s.shape)
    slopes=slope_degrees(c.astype(float)*2,s)
    assert np.nanmedian(slopes)==pytest.approx(45,abs=.1)


def test_mesh_orientation_uv_and_holes(tmp_path):
    s=scene(32,False);s.valid[10:14,10:14]=False
    r,c=np.indices(s.shape);values=(r/31).astype(float);values[~s.valid]=np.nan
    mesh=build_terrain(values,s,None,tmp_path)
    pos=np.array(mesh['positions']).reshape(-1,3);tri=np.array(mesh['indices']).reshape(-1,3)
    assert np.isfinite(pos).all()
    assert (np.cross(pos[tri[:,1]]-pos[tri[:,0]],pos[tri[:,2]]-pos[tri[:,0]])[:,1]>0).all()
    assert np.array(mesh['normals']).reshape(-1,3)[:,1].max()>0
    assert not (~s.valid.ravel()[tri]).any()
    assert mesh['uvs'][0]==pytest.approx(.5/32)


def test_gcp_duplicates_and_range(tmp_path):
    p=tmp_path/'points.json';s=scene()
    p.write_text(json.dumps([dict(row=0,col=0,elevation=100)]*4))
    with pytest.raises(ValueError,match='Duplicate'):
        gcp_anchors(p,np.ones(s.shape),s)


def test_relative_full_pipeline_contract(tmp_path,monkeypatch):
    s=scene(32,False);Image.fromarray(s.rgb).save(tmp_path/'image.png')
    monkeypatch.setattr('backend.inference.predict',lambda a:(np.indices(a.shape[:2])[0].astype(float),{'backbone':'TEST FIXTURE','device':'cpu'}))
    result=run_job(tmp_path,{'image':'image.png','landscape':'urban'},lambda *args:None)
    assert result['mode']=='relative' and result['validation'] is None
    with rasterio.open(tmp_path/'dsm.tif') as r:
        assert r.crs is None and r.read(1).max()==1
    assert (tmp_path/'terrain.json').exists()


def test_absolute_gcp_pipeline_and_independent_reference(tmp_path,monkeypatch):
    s=scene();r,c=np.indices(s.shape);feature=r+c
    with rasterio.open(tmp_path/'image.tif','w',driver='GTiff',count=3,width=32,height=32,dtype='uint8',crs=s.crs,transform=s.transform) as dst:
        dst.write(s.rgb.transpose(2,0,1))
    lo,hi=np.percentile(feature,[1,99]);z=np.clip((feature-lo)/(hi-lo),0,1)*50+100
    p=[dict(row=r,col=c,elevation=float(z[r,c])) for r,c in [(5,5),(10,10),(20,20),(25,25),(6,15),(22,17)]]
    (tmp_path/'gcp.json').write_text(json.dumps(p))
    write_raster(tmp_path/'ref.tif',z,s,'m')
    monkeypatch.setattr('backend.inference.predict',lambda a:(feature,{'backbone':'TEST FIXTURE','device':'cpu'}))
    result=run_job(tmp_path,dict(image='image.tif',gcps='gcp.json',reference='ref.tif',reference_confirmed=True,landscape='hilly',datum='EGM96'),lambda *args:None)
    assert result['mode']=='absolute'
    assert result['validation']['rmse']<.001
    assert (tmp_path/'slope.tif').exists()


def test_alignment_reprojects_reference(tmp_path):
    s=scene();coarse=scene(16);coarse.transform=from_origin(500000,3100000,4,4)
    path=tmp_path/'ref.tif';write_raster(path,np.ones((16,16))*200,coarse,'m')
    aligned=align_reference(path,s)
    assert aligned.shape==s.shape and np.allclose(aligned,200)
