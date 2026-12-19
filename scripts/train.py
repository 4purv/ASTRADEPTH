"""Fine-tune DA-V2's decoder on paired RGB/nDSM, preserving relative-height semantics.

Manifest CSV columns: image,height,split (train or val),group.
Use disjoint geographic groups to avoid spatial leakage. Heights must be nDSM in metres.
"""
import argparse
import csv
import json
from pathlib import Path
import random
import h5py
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModelForDepthEstimation


def read_array(path):
    if path.suffix.lower() in ('.h5','.hdf5'):
        with h5py.File(path,'r') as f:
            keys=[]
            f.visititems(lambda name,obj:keys.append(name) if isinstance(obj,h5py.Dataset) else None)
            if len(keys)!=1:
                raise ValueError(f'{path}: expected one HDF5 dataset, found {keys}; select the intended array before training.')
            return np.asarray(f[keys[0]])
    if path.suffix.lower()=='.npy':
        return np.load(path,allow_pickle=False)
    return np.array(Image.open(path))


class Pairs(Dataset):
    def __init__(self,rows,root,size=294):
        self.rows,self.root,self.size=rows,root,size
    def __len__(self):return len(self.rows)
    def __getitem__(self,index):
        row=self.rows[index]
        rgb=read_array(self.root/row['image'])
        if rgb.ndim==3 and rgb.shape[0]==3 and rgb.shape[-1]!=3:rgb=rgb.transpose(1,2,0)
        height=read_array(self.root/row['height']).squeeze().astype('float32')
        if rgb.shape[:2]!=height.shape or rgb.ndim!=3 or rgb.shape[-1]!=3:
            raise ValueError('Paired RGB and nDSM arrays must share H,W and RGB must have three channels.')
        if rgb.dtype!=np.uint8:raise ValueError('Training RGB must be uint8; preprocess radiometry explicitly.')
        valid=np.isfinite(height)&(height>=0)&(height<1000)
        n=self.size
        image=torch.from_numpy(rgb.transpose(2,0,1).copy()).float()[None]/255
        image=torch.nn.functional.interpolate(image,size=(n,n),mode='bilinear',align_corners=False)[0]
        target=torch.from_numpy(np.nan_to_num(height))[None,None]
        target=torch.nn.functional.interpolate(target,size=(n,n),mode='nearest')[0,0]
        mask=torch.nn.functional.interpolate(torch.from_numpy(valid.astype('float32'))[None,None],size=(n,n),mode='nearest')[0,0].bool()
        mean=torch.tensor([.485,.456,.406])[:,None,None];std=torch.tensor([.229,.224,.225])[:,None,None]
        return (image-mean)/std,target,mask


def relative_loss(pred,target,mask):
    """Scale/shift-invariant L1 plus height-edge loss; not an absolute elevation loss."""
    losses=[]
    for p,t,m in zip(pred,target,mask):
        if m.sum()<100:continue
        pm,tm=p[m].median(),t[m].median()
        ps,ts=(p[m]-pm).abs().mean(),(t[m]-tm).abs().mean()
        if ts<.05:continue
        pn=(p-pm)/ps.clamp_min(1e-6);tn=(t-tm)/ts
        loss=(pn[m]-tn[m]).abs().mean()
        for dim in (0,1):
            valid=m[1:,:]&m[:-1,:] if dim==0 else m[:,1:]&m[:,:-1]
            if valid.any():loss=loss+.25*(torch.diff(pn,dim=dim)-torch.diff(tn,dim=dim))[valid].abs().mean()
        losses.append(loss)
    if not losses:raise ValueError('No non-flat valid nDSM labels in batch.')
    return torch.stack(losses).mean()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest',type=Path)
    parser.add_argument('--epochs',type=int,default=5)
    parser.add_argument('--size',type=int,default=294,help='Multiple of 14; use 294 for 6GB GPU')
    parser.add_argument('--output',type=Path,default=Path('data/models/gamus-relative'))
    parser.add_argument('--model',type=Path,default=Path('data/models/depth-anything-v2-small'))
    parser.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    args=parser.parse_args()
    if args.size%14 or not 28<=args.size<=518 or args.epochs<1:parser.error('Use size 28..518 divisible by 14 and positive epochs.')
    random.seed(42);np.random.seed(42);torch.manual_seed(42)
    torch.set_num_threads(min(8,torch.get_num_threads()))
    rows=list(csv.DictReader(args.manifest.open(newline='')))
    train=[r for r in rows if r['split']=='train'];val=[r for r in rows if r['split']=='val']
    if not train or not val:raise ValueError('Provide both train and val splits.')
    if {r['group'] for r in train}&{r['group'] for r in val}:raise ValueError('Train and validation geographic groups overlap.')
    if {r['image'] for r in train}&{r['image'] for r in val}:raise ValueError('Train/val imagery overlaps.')
    model=AutoModelForDepthEstimation.from_pretrained(str(args.model),local_files_only=True,use_safetensors=True).to(args.device)
    for p in model.backbone.parameters():p.requires_grad=False
    opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=1e-5)
    loaders=[DataLoader(Pairs(x,args.manifest.parent,args.size),batch_size=1,shuffle=i==0,num_workers=0) for i,x in enumerate((train,val))]
    best=float('inf');history=[]
    for epoch in range(-1, args.epochs):
        record={'epoch':epoch+1}
        for phase,loader in zip(('train','val'),loaders):
            if epoch == -1 and phase == 'train':
                continue
            model.train(phase=='train');model.backbone.eval();losses=[]
            for image,target,mask in loader:
                image,target,mask=image.to(args.device),target.to(args.device),mask.to(args.device)
                with torch.set_grad_enabled(phase=='train'):
                    pred=model(pixel_values=image).predicted_depth
                    loss=relative_loss(pred,target,mask)
                    if not torch.isfinite(loss):raise ValueError('Nonfinite training loss')
                    if phase=='train':
                        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1);opt.step()
                losses.append(loss.item())
            record[phase+'_relative_loss']=float(np.mean(losses))
        history.append(record);print(record,flush=True)
        if record['val_relative_loss']<best:
            best=record['val_relative_loss'];args.output.mkdir(parents=True,exist_ok=True)
            model.save_pretrained(args.output,safe_serialization=True)
            (args.output/'training_info.json').write_text(json.dumps(dict(dataset='user paired nDSM manifest',
                manifest=str(args.manifest.resolve()), output_semantics='relative height, NOT metric DSM',
                train_samples=len(train),val_samples=len(val),trained=epoch>=0,history=history),indent=2))
    (args.output/'history.json').write_text(json.dumps(history,indent=2))
    improved = best < history[0]['val_relative_loss']
    (args.output/'experiment.json').write_text(json.dumps(dict(improved_over_pretrained=improved,
        baseline_validation_loss=history[0]['val_relative_loss'],best_validation_loss=best,
        decision='candidate; requires independent test evaluation' if improved else 'rejected; retain pretrained model'),indent=2))
    print(f'Best checkpoint: {args.output}. Improved validation: {improved}. Do not deploy without held-out test evaluation.')


if __name__=='__main__':main()
