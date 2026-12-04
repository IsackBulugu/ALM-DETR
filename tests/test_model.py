import torch
from almdetr.model import ALMDETR
from almdetr.loss import criterion,gaussian_target

def test_forward_backward():
    torch.set_num_threads(2)
    model=ALMDETR(hidden=32,queries=10,layers=2)
    x=torch.rand(2,3,64,64); targets=[torch.tensor([[.5,.5,.2,.2]]),torch.empty(0,4)]
    out=model(x); assert out['boxes'].shape==(2,10,4)
    for w in out['weights']: assert torch.allclose(w.sum(1),torch.ones_like(w[:,0]),atol=1e-6)
    loss=criterion(out,targets); assert torch.isfinite(loss); loss.backward(); assert model.att[0].alpha.grad is not None

def test_empty_target():
    assert gaussian_target(torch.empty(0,4),8,8).sum()==0
