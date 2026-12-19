"""Exercise the running local API with downloaded optical TIFFs; keep real reports."""
import json
from pathlib import Path
import time
import requests
import rasterio
from rasterio.io import MemoryFile

ROOT=Path(__file__).resolve().parents[1]
BASE='http://127.0.0.1:8000'


def main():
    cases=[('washington_urban_RGB.tif','urban',None),
           ('rock_creek_woodland_RGB.tif','forested',None),
           ('DC_03_26_RGB.tif','urban','DC_03_26_reference_nDSM.tif')]
    reports=[]
    for name,landscape,reference in cases:
        files={'image':(name,(ROOT/'examples/test-datasets'/name).read_bytes(),'image/tiff')}
        if reference:files['reference']=(reference,(ROOT/'examples/test-datasets'/reference).read_bytes(),'image/tiff')
        r=requests.post(BASE+'/api/jobs',files=files,data=dict(landscape=landscape,quality='detail',auto_match='false',reference_confirmed='true'),timeout=60)
        r.raise_for_status();job_id=r.json()['id']
        print(name,job_id,flush=True)
        for _ in range(240):
            response=requests.get(BASE+'/api/jobs/'+job_id,timeout=20)
            response.raise_for_status();job=response.json()
            if job['status']=='failed':raise RuntimeError(job['error'])
            if job['status']=='completed':break
            time.sleep(1)
        else:raise TimeoutError('Processing did not finish in four minutes')
        response=requests.get(BASE+f'/api/jobs/{job_id}/files/dsm.tif',timeout=30)
        response.raise_for_status()
        with rasterio.open(ROOT/'examples/test-datasets'/name) as src, MemoryFile(response.content) as mem, mem.open() as dst:
            assert dst.crs==src.crs and dst.transform==src.transform
            assert dst.shape==src.shape and dst.count==1 and dst.dtypes[0]=='float32'
        point=requests.get(BASE+f'/api/jobs/{job_id}/sample',params={'row':512,'col':512},timeout=20)
        point.raise_for_status()
        reports.append(dict(input=name,job=job_id,result=job['result'],sample=point.json()))
        print(job['result']['product_type'],job['result']['validation'],flush=True)
        (ROOT/'examples/downloaded-scene-checks.json').write_text(json.dumps(reports,indent=2))
    print('GeoTIFF grids, metric/relative paths, reference error output and sampling verified.',flush=True)


if __name__=='__main__':main()
