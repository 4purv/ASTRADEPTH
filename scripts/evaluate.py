"""Evaluate metric DSM pairs and aggregate by landscape without refitting predictions."""
import argparse
import csv
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import rasterio
from backend.raster import Scene, align_reference
from backend.metrics import metrics

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest',type=Path,help='CSV: prediction,reference,landscape; paths relative to manifest')
    parser.add_argument('--output',type=Path,default=Path('evaluation.json'))
    args=parser.parse_args();results=[];groups={}
    with args.manifest.open(newline='') as f:
        for row in csv.DictReader(f):
            if row['landscape'] not in ('urban','sparse','hilly','forested'):
                raise ValueError('Unknown landscape label')
            with rasterio.open(args.manifest.parent/row['prediction']) as src:
                if not src.crs or src.units[0]!='m':
                    raise ValueError('Metric evaluation requires georeferenced predictions tagged in metres.')
                pred=src.read(1,masked=True).astype('float32').filled(np.nan)
                scene=Scene(np.empty((0,0,3)),np.isfinite(pred),src.transform,src.crs)
            ref=align_reference(args.manifest.parent/row['reference'],scene)
            m=metrics(pred,ref);results.append(dict(**row,**m))
            group=groups.setdefault(row['landscape'],[]);group.append(m)
    aggregate={}
    for name,items in groups.items():
        n=sum(m['count'] for m in items)
        aggregate[name]=dict(count=n, scenes=len(items),rmse=(sum(m['rmse']**2*m['count'] for m in items)/n)**.5,
            mae=sum(m['mae']*m['count'] for m in items)/n,
            bias=sum(m['bias']*m['count'] for m in items)/n,
            mean_scene_pearson_r=float(np.mean([m['pearson_r'] for m in items if m['pearson_r'] is not None])) if any(m['pearson_r'] is not None for m in items) else None)
    args.output.write_text(json.dumps(dict(scenes=results,by_landscape=aggregate,
        note='Confirm independent references, matching vertical datums and metre units; no vertical conversion is applied. Correlation aggregate is mean scene correlation, not pooled Pearson.'),indent=2))
    print(args.output)
