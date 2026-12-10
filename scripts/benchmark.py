"""Model-only inference latency for EXISTING prototype checkpoints on synthetic tensors.
Not end-to-end camera or image preprocessing FPS. Does NOT benchmark official RT-DETR-L.
"""
import argparse,json,time
from pathlib import Path
import torch
from almdetr.model import ALMDETR


def time_forward(model,input_tensor,warmup=20,repeats=100):
    device=input_tensor.device
    if device.type=='cuda':torch.cuda.synchronize(device)
    with torch.inference_mode():
        for _ in range(warmup):model(input_tensor)
        if device.type=='cuda':torch.cuda.synchronize(device)
        measured=[]
        for _ in range(repeats):
            if device.type=='cuda':torch.cuda.synchronize(device)
            start=time.perf_counter();model(input_tensor)
            if device.type=='cuda':torch.cuda.synchronize(device)
            measured.append((time.perf_counter()-start)*1000)
    return measured

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu');p.add_argument('--warmup',type=int,default=20);p.add_argument('--repeats',type=int,default=100);p.add_argument('--batch',type=int,default=1);p.add_argument('--output');a=p.parse_args()
    ck=torch.load(a.checkpoint,map_location='cpu',weights_only=True);c=ck['config'];device=torch.device(a.device)
    m=ALMDETR(**dict(c['model'],pretrained=False)).to(device).eval();m.load_state_dict(ck['model'],strict=True)
    x=torch.zeros((a.batch,3,c['size'],c['size']),device=device)
    times=time_forward(m,x,a.warmup,a.repeats)
    pcount=sum(p.numel() for p in m.parameters());avg=sum(times)/len(times)
    result=dict(model='ALM-DETR repository prototype',batch=a.batch,image_size=c['size'],device=str(device),precision=str(x.dtype),parameters=pcount,model_only_latency_ms_mean=avg,model_only_latency_ms_median=sorted(times)[len(times)//2],throughput_images_per_second=a.batch*1000/avg,warmup=a.warmup,repeats=a.repeats,important_note='No image decoding/preprocessing/postprocessing, no guaranteed apples-to-apples baseline comparison')
    s=json.dumps(result,indent=2);print(s)
    if a.output:Path(a.output).write_text(s,encoding='utf-8')
