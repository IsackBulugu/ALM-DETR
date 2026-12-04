import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from torchvision.ops import generalized_box_iou, box_convert

def xyxy(b): return box_convert(b,'cxcywh','xyxy')

def gaussian_target(boxes,h,w,kappa=.25,sigma_min=.5):
    y,x=torch.meshgrid(torch.arange(h,device=boxes.device),torch.arange(w,device=boxes.device),indexing='ij')
    if not len(boxes): return torch.zeros((h,w),device=boxes.device)
    cx,cy,bw,bh=boxes.float().unbind(-1); sx=(kappa*bw*w).clamp_min(sigma_min); sy=(kappa*bh*h).clamp_min(sigma_min)
    return torch.exp(-.5*((x-cx[:,None,None]*w)**2/sx[:,None,None]**2+(y-cy[:,None,None]*h)**2/sy[:,None,None]**2)).amax(0)

def detection_loss(out,targets,gamma=0.,tau=.02):
    logits=out['logits'].float(); boxes=out['boxes'].float(); labels=torch.zeros_like(logits); reg=[]; raw=[]
    for i,t in enumerate(targets):
        t=t.float()
        if not len(t): continue
        with torch.no_grad():
            cost=5*torch.cdist(boxes[i],t,p=1)-2*generalized_box_iou(xyxy(boxes[i]),xyxy(t))-logits[i].sigmoid()[:,None]
            a,b=linear_sum_assignment(cost.cpu().numpy())
        a=torch.as_tensor(a,device=t.device); b=torch.as_tensor(b,device=t.device); labels[i,a]=1; p=boxes[i,a]; g=t[b]
        reg.append(5*(p-g).abs().sum(-1)+2*(1-generalized_box_iou(xyxy(p),xyxy(g)).diag())); raw.append(1+gamma*torch.exp(-g[:,2]*g[:,3]/tau))
    prob=logits.sigmoid(); pt=torch.where(labels.bool(),prob,1-prob); alpha=torch.where(labels.bool(),.25,.75)
    cls=(F.binary_cross_entropy_with_logits(logits,labels,reduction='none')*alpha*(1-pt)**2).sum()/labels.sum().clamp_min(1)
    if reg:
        r=torch.cat(raw); loc=(torch.cat(reg)*r/r.mean()).mean()
    else: loc=boxes.sum()*0
    return cls+loc

def criterion(out,targets,gamma=1.,tau=.02,kappa=.25,sigma_min=.5,lambda_m=.5):
    loss=detection_loss(out,targets,gamma,tau)
    for aux in out['aux']: loss=loss+detection_loss(aux,targets)
    maps=[]
    for m in out['maps']:
        p=m[:,0].float(); t=torch.stack([gaussian_target(b,*p.shape[-2:],kappa,sigma_min) for b in targets]); dice=1-(2*(p*t).sum((1,2))+1e-6)/((p+t).sum((1,2))+1e-6); maps.append(F.binary_cross_entropy(p.clamp(1e-6,1-1e-6),t)+dice.mean())
    if maps: loss=loss+lambda_m*torch.stack(maps).mean()
    return loss
