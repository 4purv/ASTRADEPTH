"""Download a bounded selection of matching RGB/height GAMUS files."""
import argparse
import os
from pathlib import Path
os.environ['HF_HUB_DISABLE_XET']='1'
from huggingface_hub import HfApi, hf_hub_download

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--limit',type=int,default=2)
    parser.add_argument('--split',choices=['train','val','test'],default='test')
    parser.add_argument('--city', choices=['DC','PHL','NYC'], help='Select geographic city for disjoint experiments')
    parser.add_argument('--spread', action='store_true', help='Sample evenly through sorted scene IDs instead of adjacent tiles')
    args=parser.parse_args()
    if not 1<=args.limit<=100:
        parser.error('Use a limit between 1 and 100; full GAMUS is about 80 GB.')
    repo='earthflow/GAMUS'
    files=HfApi().list_repo_files(repo,repo_type='dataset')
    print('RGB examples:', [f for f in files if f.startswith('images/')][:3], flush=True)
    def key(f):
        return (Path(f).parent.name, Path(f).stem.removesuffix('_AGL').removesuffix('_RGB'))
    heights={key(f): f for f in files if f.startswith('heights/') and f.endswith(('.tif','.tiff','.png','.npy','.h5'))}
    images=[f for f in files if f.startswith('images/'+args.split+'/') and key(f) in heights]
    if args.city:
        images=[f for f in images if Path(f).name.startswith(args.city+'_')]
    if not images:
        raise RuntimeError('No exact image/height stem matches. Inspect current GAMUS layout before downloading.')
    root=Path(__file__).resolve().parents[1]/'data/gamus'
    selected = images[:args.limit]
    if args.spread and len(images)>args.limit:
        selected = [images[round(i*(len(images)-1)/max(1,args.limit-1))] for i in range(args.limit)]
    for f in selected:
        for name in (f,heights[key(f)]):
            print(name,flush=True)
            hf_hub_download(repo,name,repo_type='dataset',local_dir=root)
    print(f'Downloaded {min(args.limit,len(images))} paired samples. Heights are nDSM, not absolute DSM.')
