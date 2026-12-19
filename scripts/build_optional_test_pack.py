"""Build reproducible optional-input examples from already downloaded public data."""
import hashlib
import json
import shutil
import sys
from pathlib import Path
import numpy as np
import rasterio
from rasterio.windows import from_bounds, Window
from rasterio.warp import transform_bounds
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.raster import read_scene, align_reference, write_raster

ROOT=Path(__file__).resolve().parents[1]
PACK=ROOT/'examples/optional-tests'
SOURCE=ROOT/'examples/test-datasets'


def main():
    for name in ['images','dem','gcps','references','expected-errors']:
        (PACK/name).mkdir(parents=True,exist_ok=True)
    for name in ['washington_urban_RGB.tif','rock_creek_woodland_RGB.tif','DC_03_26_RGB.tif']:
        shutil.copy2(SOURCE/name,PACK/'images'/name)
    gamus=read_scene(SOURCE/'DC_03_26_RGB.tif')
    Image.fromarray(gamus.rgb).save(PACK/'images/GAMUS_DC_03_26.png')
    Image.fromarray(gamus.rgb).save(PACK/'images/GAMUS_DC_03_26.jpg',quality=95,subsampling=0)
    shutil.copy2(SOURCE/'DC_03_26_reference_nDSM.tif',PACK/'references/GAMUS_DC_03_26_reference_nDSM.tif')
    provenance=[]
    for name in ['washington_urban','rock_creek_woodland']:
        scene=read_scene(SOURCE/(name+'_RGB.tif'))
        with rasterio.open(SOURCE/(name+'_RGB.tif')) as image, rasterio.open(ROOT/'data/dem/N38W078.hgt') as src:
            bounds=transform_bounds(image.crs,src.crs,*image.bounds)
            win=from_bounds(*bounds,transform=src.transform).round_offsets().round_lengths()
            win=Window(win.col_off-3,win.row_off-3,win.width+6,win.height+6).intersection(Window(0,0,src.width,src.height))
            z=src.read(1,window=win,masked=True).astype('float32').filled(-9999)
            path=PACK/'dem'/(name+'_native_DEM.tif')
            with rasterio.open(path,'w',driver='GTiff',count=1,width=z.shape[1],height=z.shape[0],dtype='float32',
                               crs=src.crs,transform=src.window_transform(win),nodata=-9999,compress='deflate') as dst:
                dst.write(z,1);dst.set_band_unit(1,'m')
                dst.update_tags(source='Mapzen/Tilezen N38W078.hgt',vertical_datum='unknown',
                                purpose='Manual DEM input; native grid crop; regional source datum unverified')
        lidar=SOURCE/(name+'_reference_DSM_NAVD88.tif')
        aligned=align_reference(lidar,scene)
        # Fixed spatial grid selected BEFORE inspecting model output or fitting.
        points=[]
        for row in [128,384,640,896]:
            for col in [96,224,352]:
                z=float(aligned[row,col])
                if np.isfinite(z) and scene.valid[row,col]:
                    points.append(dict(row=row,col=col,elevation=z))
        if len(points)<4:raise ValueError('Insufficient valid LiDAR-derived control points')
        (PACK/'gcps'/(name+'_lidar_NAVD88.json')).write_text(json.dumps(points,indent=2))
        # Right-hand region is withheld, with a spatial gap from the anchor region.
        heldout=aligned.copy();heldout[:,:576]=np.nan
        write_raster(PACK/'references'/(name+'_heldout_DSM_NAVD88.tif'),heldout,scene,'m',
                     dict(vertical_datum='NAVD88',source='DC OCTO 2022 LiDAR DSM',
                          split='GCP columns 96,224,352; reference columns >=576; disjoint pixels',
                          independence='Spatially held-out, same LiDAR acquisition; NOT independent survey',
                          note='Bilinear alignment to NAIP RGB grid; 2022 vs 2023 acquisition mismatch'))
        provenance.append(dict(scene=name,gcps=len(points),gcp_selection='fixed 4x3 left-side grid; no prediction-dependent selection',
                               reference_valid_pixels=int(np.isfinite(heldout).sum()),source_lidar=lidar.name))
    (PACK/'expected-errors/duplicate_gcps.json').write_text(json.dumps([dict(row=128,col=96,elevation=50)]*4,indent=2))
    (PACK/'expected-errors/outside_image_gcps.json').write_text(json.dumps([dict(row=99999,col=c,elevation=50+c) for c in range(4)],indent=2))
    cases=[
        dict(id='manual_dem',image='images/rock_creek_woodland_RGB.tif',dem='dem/rock_creek_woodland_native_DEM.tif',datum='unknown',landscape='forested',expected='completed'),
        dict(id='lidar_gcps',image='images/rock_creek_woodland_RGB.tif',gcps='gcps/rock_creek_woodland_lidar_NAVD88.json',datum='NAVD88',landscape='forested',expected='completed'),
        dict(id='heldout_validation',image='images/rock_creek_woodland_RGB.tif',gcps='gcps/rock_creek_woodland_lidar_NAVD88.json',reference='references/rock_creek_woodland_heldout_DSM_NAVD88.tif',datum='NAVD88',reference_confirmed=True,landscape='forested',expected='completed'),
        dict(id='gcp_priority',image='images/rock_creek_woodland_RGB.tif',dem='dem/rock_creek_woodland_native_DEM.tif',gcps='gcps/rock_creek_woodland_lidar_NAVD88.json',datum='NAVD88',landscape='forested',expected='completed'),
        dict(id='relative_validation',image='images/GAMUS_DC_03_26.png',reference='references/GAMUS_DC_03_26_reference_nDSM.tif',reference_confirmed=True,expected='completed'),
        dict(id='known_image_retrieval',image='images/GAMUS_DC_03_26.png',auto_match=True,expected='completed'),
        dict(id='reverse_orientation',image='images/GAMUS_DC_03_26.jpg',invert=True,expected='completed'),
        dict(id='detail_inference',image='images/GAMUS_DC_03_26.jpg',quality='detail',expected='completed'),
        dict(id='duplicate_gcps',image='images/rock_creek_woodland_RGB.tif',gcps='expected-errors/duplicate_gcps.json',datum='NAVD88',expected='failed',error_contains='Duplicate'),
        dict(id='outside_gcps',image='images/rock_creek_woodland_RGB.tif',gcps='expected-errors/outside_image_gcps.json',datum='NAVD88',expected='failed',error_contains='outside'),
        dict(id='datum_mismatch',image='images/rock_creek_woodland_RGB.tif',gcps='gcps/rock_creek_woodland_lidar_NAVD88.json',reference='references/rock_creek_woodland_heldout_DSM_NAVD88.tif',datum='EGM96',reference_confirmed=True,expected='failed',error_contains='Reference datum'),
        dict(id='missing_confirmation',image='images/GAMUS_DC_03_26.png',reference='references/GAMUS_DC_03_26_reference_nDSM.tif',expected='failed',error_contains='Confirm reference'),
        dict(id='label_reuse_validation',image='images/GAMUS_DC_03_26.png',reference='references/GAMUS_DC_03_26_reference_nDSM.tif',auto_match=True,reference_confirmed=True,expected='failed',error_contains='Disable known-image'),
    ]
    (PACK/'cases.json').write_text(json.dumps(cases,indent=2))
    (PACK/'provenance.json').write_text(json.dumps(dict(derived=provenance,
        sources=['https://planetarycomputer.microsoft.com/dataset/naip','https://imagery.dcgis.dc.gov/dcgis/rest/services/Lidar/DSM_2022/ImageServer',
                 'https://huggingface.co/datasets/earthflow/GAMUS','https://github.com/tilezen/joerd/blob/master/docs/attribution.md'],
        attribution='USDA NAIP (public domain); DC OCTO/Open Data DC 2022 LiDAR; Earthflow GAMUS (CC BY 4.0); NASA/USGS and Mapzen/Tilezen terrain data',
        limitations='LiDAR-derived points, not field-surveyed GCPs. Withheld reference shares LiDAR acquisition. No independent survey-accuracy claim.',
        files=[dict(path=p.relative_to(PACK).as_posix(),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in PACK.rglob('*') if p.suffix in ('.tif','.png','.jpg')]),indent=2))
    print('Built:',PACK,flush=True)


if __name__=='__main__':main()
