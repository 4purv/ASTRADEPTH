"""Relative-only GAMUS baseline: normalized errors are unitless, not metre accuracy."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from backend.inference import predict
from backend.metrics import metrics
from scripts.train import read_array


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('data/gamus'))
    parser.add_argument('--output',type=Path,default=Path('examples/gamus-relative-baseline.json'))
    parser.add_argument('--quality',choices=['standard','detail'],default='standard')
    args=parser.parse_args();reports=[]
    for image in sorted((args.root/'images/test').glob('*_RGB.h5')):
        height=args.root/'heights/test'/image.name.replace('_RGB','_AGL')
        if not height.exists():continue
        rgb=read_array(image);truth=read_array(height).astype('float32')
        raw,info=predict(rgb,quality=args.quality)
        valid=np.isfinite(truth)&(truth>=0)&(truth<1000)
        def normalize(x):
            lo,hi=np.percentile(x[valid],[1,99])
            return np.clip((x-lo)/max(float(hi-lo),1e-6),0,1)
        m=metrics(normalize(raw),normalize(truth),valid)
        reports.append(dict(image=image.name,units='unitless independently normalized relative height',
                            metrics=m,raw_pearson_r=metrics(raw,truth,valid)['pearson_r'],model=info))
        print(image.name,m,flush=True)
    if not reports:raise ValueError('No downloaded GAMUS test pairs found.')
    args.output.write_text(json.dumps(dict(note='Small urban sample diagnostic only. No metric DSM accuracy claim. Labels are nDSM; both arrays independently percentile-normalized for these errors. No training or calibration on these samples.',scenes=reports),indent=2))
