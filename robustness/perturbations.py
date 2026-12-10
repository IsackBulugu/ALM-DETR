"""Deterministic, image-space test-time perturbations; boxes stay unchanged.
Do not treat transformed photographs as independent validation sites.
"""
import argparse,json
from pathlib import Path
import cv2,numpy as np

def perturb(img,kind,severity=1,seed=42):
    if severity not in (0,1,2):raise ValueError('severity must be 0,1,2')
    if kind=='low_brightness': return np.uint8(np.clip(img.astype(float)*[.8,.6,.4][severity],0,255))
    if kind=='high_brightness':return np.uint8(np.clip(img.astype(float)*[1.2,1.4,1.6][severity],0,255))
    if kind=='low_contrast':return np.uint8(np.clip((img.astype(float)-127.5)*[.8,.6,.4][severity]+127.5,0,255))
    if kind=='gaussian_noise':
        rng=np.random.default_rng(seed);return np.uint8(np.clip(img.astype(float)+rng.normal(0,[.02,.05,.1][severity]*255,img.shape),0,255))
    if kind=='gaussian_blur':
        k=[3,5,9][severity];return cv2.GaussianBlur(img,(k,k),0)
    if kind=='partial_occlusion':
        rng=np.random.default_rng(seed);h,w=img.shape[:2];fraction=[.1,.2,.3][severity]
        rect_h=max(1,int(round(h*fraction**.5)));rect_w=max(1,int(round(w*fraction**.5)))
        y=int(rng.integers(0,max(h-rect_h+1,1)));x=int(rng.integers(0,max(w-rect_w+1,1)))
        res=img.copy();res[y:y+rect_h,x:x+rect_w]=114;return res
    raise ValueError(f'unknown perturbation {kind}')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--input',required=True);p.add_argument('--output',required=True);p.add_argument('--type',required=True);p.add_argument('--severity',type=int,default=1);p.add_argument('--seed',type=int,default=42);a=p.parse_args()
    image=cv2.imread(a.input)
    if image is None:raise FileNotFoundError(a.input)
    out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
    if not cv2.imwrite(str(out),perturb(image,a.type,a.severity,a.seed)):raise IOError(out)
