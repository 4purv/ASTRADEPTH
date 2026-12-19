"""Download real georeferenced NAIP RGB crops; export existing GAMUS test pairs as TIFF.

NAIP is aerial optical imagery, not satellite imagery. No coordinates are invented
for GAMUS. The nDSM reference is used only by the offline relative benchmark.
"""
import hashlib
import json
from pathlib import Path
import sys
import requests
import rasterio
from rasterio.enums import ColorInterp
from rasterio.windows import Window
from pyproj import Transformer
import numpy as np
import h5py
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'examples' / 'test-datasets'


def get_json(url, **kwargs):
    r = requests.get(url, timeout=90, **kwargs)
    r.raise_for_status()
    return r.json()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    records = []
    for name, lon, lat, landscape in [('washington_urban', -77.0365, 38.9005, 'urban'),
                                       ('rock_creek_woodland', -77.047, 38.963, 'forested')]:
        path = OUT / (name + '_RGB.tif')
        metadata = path.with_suffix('.json')
        if path.exists() and metadata.exists():
            rec=json.loads(metadata.read_text())
            rec['purpose']='Georeferenced RGB input; matching NAVD88 LiDAR available via download_lidar_reference.py'
            metadata.write_text(json.dumps(rec,indent=2))
            records.append(rec)
            continue
        query = get_json('https://planetarycomputer.microsoft.com/api/stac/v1/search',
                         params={'collections': 'naip', 'bbox': f'{lon-.001},{lat-.001},{lon+.001},{lat+.001}', 'limit': 20})
        items = sorted(query['features'], key=lambda x: x['properties'].get('datetime', ''), reverse=True)
        if not items:
            raise RuntimeError('No NAIP imagery found at the selected public study site.')
        item = items[0]
        asset = item['assets']['image']['href']
        signed = get_json('https://planetarycomputer.microsoft.com/api/sas/v1/sign', params={'href': asset})['href']
        print('Reading bounded NAIP crop:', name, item['id'], flush=True)
        with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR', GDAL_HTTP_TIMEOUT='90',
                          CPL_VSIL_CURL_ALLOWED_EXTENSIONS='.tif'):
            with rasterio.open(signed) as src:
                x, y = Transformer.from_crs('EPSG:4326', src.crs, always_xy=True).transform(lon, lat)
                row, col = src.index(x, y)
                win = Window(max(0, min(src.width-1024, col-512)), max(0, min(src.height-1024, row-512)), 1024, 1024)
                rgb = src.read([1, 2, 3], window=win)
                mask = src.dataset_mask(window=win)
                profile = dict(driver='GTiff', height=1024, width=1024, count=3, dtype=rgb.dtype,
                               crs=src.crs, transform=src.window_transform(win), tiled=True, compress='deflate')
                with rasterio.open(path, 'w', **profile) as dst:
                    dst.write(rgb)
                    dst.write_mask(mask)
                    dst.colorinterp = (ColorInterp.red, ColorInterp.green, ColorInterp.blue)
                    dst.update_tags(source='USDA NAIP via Microsoft Planetary Computer', source_item=item['id'])
        rec = dict(file=path.name, source_item=item['id'], source_asset=asset,
                   date=item['properties'].get('datetime'), landscape=landscape, license='Public Domain (NAIP)',
                   purpose='Georeferenced RGB input; matching NAVD88 LiDAR available via download_lidar_reference.py',
                   sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        metadata.write_text(json.dumps(rec, indent=2))
        records.append(rec)
        print('Saved', path, flush=True)
    for p in sorted((ROOT/'data/gamus/images/test').glob('*_RGB.h5')):
        heights = ROOT/'data/gamus/heights/test'/p.name.replace('_RGB', '_AGL')
        if not heights.exists():
            continue
        for source, count, suffix in [(p, 3, '_RGB.tif'), (heights, 1, '_reference_nDSM.tif')]:
            with h5py.File(source) as f:
                a = np.asarray(f['image'])
            path = OUT / (p.stem.removesuffix('_RGB') + suffix)
            array = a.transpose(2, 0, 1) if count == 3 else a[None].astype('float32')
            with rasterio.open(path, 'w', driver='GTiff', width=a.shape[1], height=a.shape[0],
                               count=count, dtype=array.dtype, compress='deflate') as dst:
                dst.write(array)
                if count == 1:
                    dst.set_band_unit(1, 'm')
                dst.update_tags(source='earthflow/GAMUS', semantics='RGB' if count == 3 else 'height above ground in metres; NOT absolute DSM',
                                georeferencing='unavailable in source HDF5; intentionally not fabricated')
        records.append(dict(file=p.stem+'.tif', source='https://huggingface.co/datasets/earthflow/GAMUS',
                            license='CC BY 4.0', purpose='Non-georeferenced RGB plus paired nDSM test reference'))
    (OUT/'manifest.json').write_text(json.dumps(records, indent=2))
    print('Test dataset files ready:', OUT, flush=True)


if __name__ == '__main__':
    main()
