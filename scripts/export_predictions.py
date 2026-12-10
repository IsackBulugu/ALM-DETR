"""Export actual single-class model predictions and ORIGINAL image GT to JSON.

This works with the existing ALM-DETR research prototype, not an official RT-DETR-L
checkpoint. The output format is consumed by scripts.evaluate_predictions.
"""
import argparse,json
from pathlib import Path
import cv2,numpy as np,torch
from torch.utils.data import DataLoader
from almdetr.model import ALMDETR
from almdetr.data import LesionDataset,collate


def restore_boxes(boxes,w,h,size):
    """Undo the current LesionDataset letterbox exactly (rounding included)."""
    boxes=np.asarray(boxes,dtype=float).reshape(-1,4)
    s=min(size/w,size/h);nw,nh=round(w*s),round(h*s)
    dx,dy=(size-nw)//2,(size-nh)//2
    res=boxes.copy()
    if len(res):
        res[:,0]=(res[:,0]*size-dx)/nw
        res[:,1]=(res[:,1]*size-dy)/nh
        res[:,2]=res[:,2]*size/nw
        res[:,3]=res[:,3]*size/nh
    return res


def valid_box(box):
    x,y,w,h=box
    return w>0 and h>0 and x-w/2>=0 and y-h/2>=0 and x+w/2<=1 and y+h/2<=1


def original_gt(image_path,root,split):
    image_dir=Path(root)/'images'/split
    rel=Path(image_path).relative_to(image_dir)
    label=Path(root)/'labels'/split/rel.with_suffix('.txt')
    if not label.is_file():raise FileNotFoundError(label)
    boxes=[]
    for line in label.read_text(encoding='utf-8').splitlines():
        if line.strip():
            c,*coords=map(float,line.split())
            if c!=0:raise ValueError(f'not a single-class label: {label}')
            boxes.append(coords)
    return boxes

@torch.inference_mode()
def export(checkpoint,data,split,output,device='cpu',batch=None):
    checkpoint=torch.load(checkpoint,map_location='cpu',weights_only=True)
    config=checkpoint['config']
    model=ALMDETR(**dict(config['model'],pretrained=False)).to(device)
    model.load_state_dict(checkpoint['model'],strict=True);model.eval()
    ds=LesionDataset(data,split,config['size'],augment=False)
    loader=DataLoader(ds,batch_size=batch or config['batch'],shuffle=False,collate_fn=collate,num_workers=0)
    images=[]
    for x,_,paths in loader:
        out=model(x.to(device));scores=out['logits'].sigmoid().cpu().numpy();boxes=out['boxes'].cpu().numpy()
        for p,s,b in zip(paths,scores,boxes):
            im=cv2.imread(str(p))
            if im is None:raise FileNotFoundError(p)
            h,w=im.shape[:2];restored=restore_boxes(b,w,h,config['size'])
            mask=np.array([valid_box(v) for v in restored],bool)
            images.append(dict(image_id=str(Path(p).relative_to(Path(data)/'images'/split)),ground_truth=original_gt(p,data,split),predictions={'boxes':restored[mask].tolist(),'scores':s[mask].tolist()}))
    path=Path(output);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps({'metadata':{'checkpoint_seed':checkpoint.get('seed'),'split':split,'coordinate_system':'original normalized cxcywh','source':'real checkpoint predictions from custom prototype, NOT official RT-DETR-L'},'images':images},indent=2),encoding='utf-8')
    return len(images)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);p.add_argument('--data',required=True);p.add_argument('--split',default='test',choices=['train','val','test']);p.add_argument('--output',required=True);p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu');p.add_argument('--batch',type=int);a=p.parse_args()
    print(f'Exported predictions for {export(a.checkpoint,a.data,a.split,a.output,a.device,a.batch)} real images')
