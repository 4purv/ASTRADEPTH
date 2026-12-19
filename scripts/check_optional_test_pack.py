"""Run optional-input fixtures against the local server, including expected failures."""
import json
import time
from pathlib import Path
import requests

ROOT=Path(__file__).resolve().parents[1]
PACK=ROOT/'examples/optional-tests'
BASE='http://127.0.0.1:8000'


def main():
    records=[]
    for case in json.loads((PACK/'cases.json').read_text()):
        files={key:(Path(case[key]).name,(PACK/case[key]).read_bytes()) for key in ['image','dem','gcps','reference'] if key in case}
        settings=dict(quality='standard',landscape='urban',auto_match=False)
        settings.update({k:v for k,v in case.items() if k not in ['image','dem','gcps','reference','id','expected','error_contains']})
        settings={k:str(v).lower() if isinstance(v,bool) else v for k,v in settings.items()}
        r=requests.post(BASE+'/api/jobs',data=settings,files=files,timeout=60);r.raise_for_status()
        job_id=r.json()['id']
        for _ in range(300):
            r=requests.get(BASE+'/api/jobs/'+job_id,timeout=30);r.raise_for_status();job=r.json()
            if job['status'] in ('completed','failed'):break
            time.sleep(1)
        passed=job['status']==case['expected'] and (case.get('error_contains','') in job.get('error',''))
        record=dict(case=case['id'],passed=passed,job_id=job_id,status=job['status'],error=job.get('error'),
                    product=job.get('result',{}).get('product_type'),validation=job.get('result',{}).get('validation'))
        records.append(record);print(record,flush=True)
        (PACK/'verification.json').write_text(json.dumps(records,indent=2))
    if not all(r['passed'] for r in records):raise SystemExit('Some cases did not match expectations; inspect verification.json')
    print(f'All {len(records)} optional-input cases matched their expected outcome.',flush=True)


if __name__=='__main__':main()
