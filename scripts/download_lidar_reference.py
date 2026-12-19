"""Download public DC 2022 LiDAR DSM crops as numeric float32 GeoTIFFs.

NAVD88 metres: do NOT compare directly with an EGM96 SRTM product. Imagery is
from 2023, so differences can also reflect construction and vegetation changes.
"""
import json
from pathlib import Path
import requests
import rasterio
from rasterio.warp import transform_bounds

OUT = Path(__file__).resolve().parents[1]/'examples/test-datasets'
SERVICE = 'https://imagery.dcgis.dc.gov/dcgis/rest/services/Lidar/DSM_2022/ImageServer'


def main():
    r = requests.get(SERVICE, params={'f':'json'}, timeout=60)
    r.raise_for_status()
    metadata = r.json()
    if metadata.get('heightModelInfo',{}).get('heightUnit') != 'meter':
        raise ValueError('Unexpected LiDAR height units; inspect metadata before use.')
    (OUT/'dc_lidar_service_metadata.json').write_text(json.dumps(metadata,indent=2))
    for image in [OUT/'washington_urban_RGB.tif', OUT/'rock_creek_woodland_RGB.tif']:
        path = image.with_name(image.stem.replace('_RGB','_reference_DSM_NAVD88')+'.tif')
        if path.exists():
            print('Already cached:', path.name, flush=True)
            continue
        with rasterio.open(image) as src:
            bounds = transform_bounds(src.crs,'EPSG:26985',*src.bounds)
        width, height = [max(1, round(bounds[i+2]-bounds[i])) for i in (0,1)]
        if max(width,height)>2048:
            raise ValueError('Reference crop exceeds the bounded study area.')
        params = dict(f='json',bbox=','.join(map(str,bounds)),bboxSR=26985,imageSR=26985,
                      size=f'{width},{height}',format='tiff',pixelType='F32',
                      interpolation='RSP_NearestNeighbor',renderingRule=json.dumps({'rasterFunction':'None'}))
        response = requests.get(SERVICE+'/exportImage',params=params,timeout=120)
        response.raise_for_status()
        info = response.json()
        if 'href' not in info:
            raise ValueError(f'LiDAR export unavailable: {info}')
        response = requests.get(info['href'],timeout=120)
        response.raise_for_status()
        tmp = path.with_suffix('.part.tif')
        tmp.write_bytes(response.content)
        with rasterio.open(tmp, 'r+') as dst:
            if dst.count != 1 or dst.dtypes[0] != 'float32' or not dst.crs:
                raise ValueError('Provider returned a rendered image instead of numerical elevation.')
            dst.set_band_unit(1,'m')
            dst.update_tags(vertical_datum='NAVD88',source=SERVICE,acquisition='2022',
                            purpose='LiDAR DSM reference; requires matching vertical datum',
                            limitations='Public source redactions; 2023 optical imagery has a different acquisition date')
        tmp.replace(path)
        print('Saved',path,flush=True)


if __name__ == '__main__':main()
