"""Generate figures from real inference exports; no fabricated predictions."""
import argparse
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle,Ellipse
from almdetr.loss import gaussian_target
import torch
from torchvision.ops import box_iou

def boxes_from_labels(path,geometry):
    w,h,nw,nh,dx,dy,size=geometry; rows=[]
    for line in open(path):
        if not line.strip(): continue
        _,x,y,bw,bh=map(float,line.split()); rows.append([(x-bw/2)*nw+dx,(y-bh/2)*nh+dy,(x+bw/2)*nw+dx,(y+bh/2)*nh+dy])
    return np.array(rows).reshape(-1,4)
def draw(ax,boxes,color):
    for x,y,X,Y in boxes: ax.add_patch(Rectangle((x,y),X-x,Y-y,fill=False,edgecolor=color,linewidth=1))
def missed(ax,gt,pred):
    iou=box_iou(torch.tensor(pred).float(),torch.tensor(gt).float()); used=set()
    for row in iou:
        for j in row.argsort(descending=True).tolist():
            if row[j]<.5: break
            if j not in used: used.add(j); break
    for j,(x,y,X,Y) in enumerate(gt):
        if j not in used: ax.add_patch(Ellipse(((x+X)/2,(y+Y)/2),1.4*(X-x),1.4*(Y-y),fill=False,edgecolor='red',linestyle='--'))
p=argparse.ArgumentParser(); p.add_argument('--figure',choices=['7','8'],required=True); p.add_argument('--baseline',nargs='+'); p.add_argument('--proposed',nargs='+',required=True); p.add_argument('--labels',nargs='+',required=True); p.add_argument('--output',default='Figure'); a=p.parse_args()
if a.figure=='8':
    z=np.load(a.proposed[0]); gt=boxes_from_labels(a.labels[0],z['geometry']); size=z['geometry'][-1]; b=torch.tensor(gt).float()/size; b=torch.cat([(b[:,:2]+b[:,2:])/2,b[:,2:]-b[:,:2]],1); m=z['laam_0']; weights=z['amfm_0']; target=gaussian_target(b,*m.shape).numpy(); fig,axes=plt.subplots(2,3,figsize=(12,8)); axes.flat[0].imshow(z['image']); draw(axes.flat[0],gt,'white');
    for ax,v in zip(list(axes.flat)[1:],[target,m,*weights]): heat=ax.imshow(v,vmin=0,vmax=1,cmap='turbo',interpolation='bilinear')
    for ax,title in zip(axes.flat,['Input','Gaussian target','LAAM','High weight','Medium weight','Deep weight']): ax.set_title(title); ax.axis('off')
    fig.colorbar(heat,ax=list(axes.flat),orientation='horizontal',fraction=.05)
else:
    if not a.baseline or not(len(a.baseline)==len(a.proposed)==len(a.labels)): p.error('Supply equal lists of baseline, proposed and label paths')
    fig,axes=plt.subplots(len(a.labels),3,squeeze=False,figsize=(12,3*len(a.labels)))
    for row,(bp,pp,lp) in enumerate(zip(a.baseline,a.proposed,a.labels)):
        b,z=np.load(bp),np.load(pp); assert np.array_equal(b['image'],z['image']); gt=boxes_from_labels(lp,z['geometry'])
        for ax in axes[row]: ax.imshow(z['image']); ax.axis('off')
        draw(axes[row,0],gt,'white')
        for ax,d,color in [(axes[row,1],b,'yellow'),(axes[row,2],z,'lime')]:
            order=np.argsort(-d['scores']); pred=d['boxes_xyxy_letterbox'][order]; draw(ax,pred,color); missed(ax,gt,pred)
    for ax,t in zip(axes[0],['Ground truth','Baseline','ALM-DETR']): ax.set_title(t)
fig.savefig(a.output+'.png',dpi=600,bbox_inches='tight'); fig.savefig(a.output+'.pdf',bbox_inches='tight')
