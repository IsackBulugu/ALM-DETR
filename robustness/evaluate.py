"""Run actual ALM-DETR prototype checkpoint on unmodified and perturbed field images.

This evaluates model robustness against deterministic pixel perturbations, NOT
independent geographic or seasonal generalization. GT uses original coordinates.
"""
import argparse,hashlib,json
from pathlib import Path
import cv2,numpy as np,torch
from almdetr.model import ALMDETR
from scripts.export_predictions import original_gt,restore_boxes,valid_box
from evaluation.metrics import summarize
from robustness.perturbations import perturb

KINDS=('low_brightness','high_brightness','low_contrast','gaussian_noise','gaussian_blur','partial_occlusion')
EXT={'.jpg','.jpeg','.png','.webp'}

def letterbox(image,size):
    h,w=image.shape[:2];s=min(size/w,size/h);nw,nh=round(w*s),round(h*s)
    dx,dy=(size-nw)//2,(size-nh)//2
    canvas=np.full((size,size,3),114,dtype=np.uint8)
    canvas[dy:dy+nh,dx:dx+nw]=cv2.resize(image,(nw,nh))
    return torch.from_numpy(canvas[:,:,::-1].copy()).permute(2,0,1).float().div_(255)

@torch.inference_mode()
def evaluate(checkpoint,data,split,device,confidence):
    ck=torch.load(checkpoint,map_location='cpu',weights_only=True);c=ck['config'];size=c['size']
    model=ALMDETR(**dict(c['model'],pretrained=False)).to(device).eval()
    model.load_state_dict(ck['model'],strict=True)
    root=Path(data)/'images'/split
    paths=sorted(p for p in root.rglob('*') if p.suffix.lower() in EXT)
    if not paths:raise ValueError(f'No images in {root}')
    output={}
    for kind,severity in [('original',None)]+[(k,v) for k in KINDS for v in range(3)]:
        preds=[];gts=[]
        for path in paths:
            img=cv2.imread(str(path))
            if img is None:raise FileNotFoundError(path)
            h,w=img.shape[:2]
            salt=int.from_bytes(hashlib.sha256(str(path.relative_to(root)).encode()).digest()[:4],'big')
            if kind!='original':img=perturb(img,kind,severity,seed=42+salt)
            x=letterbox(img,size).unsqueeze(0).to(device)
            result=model(x)
            box=restore_boxes(result['boxes'][0].detach().cpu().numpy(),w,h,size)
            scores=result['logits'][0].sigmoid().detach().cpu().numpy()
            mask=np.asarray([valid_box(b) for b in box],bool)
            preds.append({'boxes':box[mask].tolist(),'scores':scores[mask].tolist()})
            gts.append(original_gt(path,data,split))
        key=kind if severity is None else f'{kind}_severity_{severity}'
        output[key]=summarize(preds,gts,confidence)
        print(key,output[key]['AP50_95'],flush=True)
    return output

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);p.add_argument('--data',required=True);p.add_argument('--split',default='test',choices=['val','test']);p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu');p.add_argument('--confidence',type=float,default=.25);p.add_argument('--output',required=True);a=p.parse_args()
    res=evaluate(a.checkpoint,a.data,a.split,a.device,a.confidence)
    path=Path(a.output);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps({'metadata':{'checkpoint':a.checkpoint,'split':a.split,'note':'Model accuracy measured from actual checkpoint, synthetic pixel perturbations; not independent-field validation'},'results':res},indent=2,allow_nan=True),encoding='utf-8')
