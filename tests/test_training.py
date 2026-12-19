import numpy as np
import torch
from scripts.train import relative_loss


def test_training_loss_preserves_shift_scale_and_backpropagates():
    target=torch.arange(1024,dtype=torch.float32).reshape(1,32,32)/50
    pred=(target*2+5).clone().requires_grad_()
    mask=torch.ones_like(target,dtype=torch.bool)
    loss=relative_loss(pred,target,mask)
    assert loss.item()<1e-5
    distorted=(target+torch.sin(target)).requires_grad_()
    bad=relative_loss(distorted,target,mask)
    bad.backward()
    assert bad.item()>0 and torch.isfinite(distorted.grad).all()
