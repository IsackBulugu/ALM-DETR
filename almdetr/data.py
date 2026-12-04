from pathlib import Path
import random
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

class LesionDataset(Dataset):
    def __init__(self,root,split,size=640,augment=False):
        self.root=Path(root); self.split=split; self.size=size; self.augment=augment
        self.paths=sorted(p for p in (self.root/'images'/split).rglob('*') if p.suffix.lower() in ('.jpg','.jpeg','.png','.webp'))
        if not self.paths: raise ValueError(f'No images: {root}/images/{split}')
    def __len__(self): return len(self.paths)
    def __getitem__(self,i):
        p=self.paths[i]; im=cv2.imread(str(p));
        if im is None: raise ValueError(f'Unreadable {p}')
        h,w=im.shape[:2]; s=min(self.size/w,self.size/h); nw,nh=round(w*s),round(h*s); dx,dy=(self.size-nw)//2,(self.size-nh)//2
        label=self.root/'labels'/self.split/p.relative_to(self.root/'images'/self.split).with_suffix('.txt')
        if not label.exists(): raise FileNotFoundError(f'{label}; use empty file for verified negatives')
        boxes=[]
        for line in label.read_text().splitlines():
            if not line.strip(): continue
            cls,x,y,bw,bh=map(float,line.split());
            if cls!=0 or min(bw,bh)<=0 or not (0<=x-bw/2<=x+bw/2<=1.00001 and 0<=y-bh/2<=y+bh/2<=1.00001): raise ValueError(f'Invalid label {label}: {line}')
            boxes.append([(x*nw+dx)/self.size,(y*nh+dy)/self.size,bw*nw/self.size,bh*nh/self.size])
        canvas=np.full((self.size,self.size,3),114,np.uint8); canvas[dy:dy+nh,dx:dx+nw]=cv2.resize(im,(nw,nh)); boxes=torch.tensor(boxes,dtype=torch.float32).reshape(-1,4)
        if self.augment:
            if random.random()<.5: canvas=canvas[:,::-1]; boxes[:,0]=1-boxes[:,0]
            canvas=np.clip(canvas.astype(np.float32)*random.uniform(.8,1.2)+random.uniform(-12,12),0,255).astype(np.uint8)
        return torch.from_numpy(canvas[:,:,::-1].copy()).permute(2,0,1).float()/255,boxes,str(p)

def collate(batch):
    x,y,p=zip(*batch); return torch.stack(x),list(y),list(p)
