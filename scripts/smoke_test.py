"""Actual model/API smoke test. Does not claim DSM accuracy from invented anchors."""
from pathlib import Path
import json
import time
import httpx

ROOT=Path(__file__).resolve().parents[1]


def submit(image,extra=None):
    with httpx.Client(base_url='http://127.0.0.1:8000',timeout=120) as client:
        with image.open('rb') as f:
            response=client.post('/api/jobs',files={'image':(image.name,f,'image/png')},data=extra or {})
        response.raise_for_status();job=response.json();print(job['id'],flush=True)
        for _ in range(300):
            state=client.get('/api/jobs/'+job['id']).json()
            if state['status']=='completed':
                for name in ('dsm.tif','terrain.json','texture.png','report.json'):
                    r=client.get('/api/jobs/'+job['id']+'/files/'+name);r.raise_for_status()
                    assert len(r.content)>0
                print(json.dumps(state['result'],indent=2),flush=True);return state
            if state['status']=='failed':raise RuntimeError(state['error'])
            time.sleep(1)
    raise TimeoutError('Inference did not finish within five minutes.')


if __name__=='__main__':
    result=submit(ROOT/'examples/GAMUS_DC_03_26.png')
    (ROOT/'examples/smoke-result.json').write_text(json.dumps(result,indent=2))
