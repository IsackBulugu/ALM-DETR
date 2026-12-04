import cv2
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from .loss import xyxy

@torch.no_grad()
def infer(model,path,size,device,out,confidence):
    im=cv2.imread(path)
    if im is None: raise ValueError(path)
    h,w=im.shape[:2]; scale=min(size/w,size/h); nw,nh=round(w*scale),round(h*scale); dx,dy=(size-nw)//2,(size-nh)//2
    canvas=np.full((size,size,3),114,np.uint8); canvas[dy:dy+nh,dx:dx+nw]=cv2.resize(im,(nw,nh)); rgb=canvas[:,:,::-1].copy(); model.eval(); pred=model(torch.from_numpy(rgb).permute(2,0,1)[None].float().to(device)/255)
    scores=pred['logits'][0].sigmoid().cpu(); boxes=xyxy(pred['boxes'][0]).cpu()*size; keep=scores>=confidence
    fig,ax=plt.subplots(); ax.imshow(rgb)
    for b,s in zip(boxes[keep],scores[keep]):
        x,y,X,Y=b.tolist(); ax.add_patch(Rectangle((x,y),X-x,Y-y,fill=False,edgecolor='lime')); ax.text(x,y,f'{s:.2f}',color='white',fontsize=7)
    ax.axis('off'); fig.savefig(out/'prediction.png',dpi=300,bbox_inches='tight'); plt.close(fig)
    arrays={'boxes_xyxy_letterbox':boxes[keep].numpy(),'scores':scores[keep].numpy(),'image':rgb,'geometry':np.array([w,h,nw,nh,dx,dy,size])}
    for i,m in enumerate(pred['maps']): arrays[f'laam_{i}']=m[0,0].cpu().numpy()
    for i,m in enumerate(pred['weights']): arrays[f'amfm_{i}']=m[0].cpu().numpy()
    np.savez_compressed(out/'features.npz',**arrays)
