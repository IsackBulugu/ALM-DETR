import argparse,json,random,time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision.ops import box_iou
from almdetr.model import ALMDETR
from almdetr.loss import criterion,xyxy
from almdetr.data import LesionDataset,collate

# Single-class, 101-point interpolated AP; custom evaluator, not COCO size AP.
def metrics(records):
    aps=[]
    for threshold in np.arange(.5,.96,.05):
        total=sum(len(t) for _,_,t in records); ranked=[]
        for i,(s,b,t) in enumerate(records):
            ranked.extend((float(v),i,j) for j,v in enumerate(s))
        used=[set() for _ in records]; tp=[]
        for _,i,j in sorted(ranked,reverse=True):
            s,b,t=records[i]; hit=False
            if len(t):
                ious=box_iou(xyxy(b[j:j+1]),xyxy(t))[0]; order=ious.argsort(descending=True)
                for k in order.tolist():
                    if ious[k]<threshold: break
                    if k not in used[i]: used[i].add(k); hit=True; break
            tp.append(hit)
        if not total: raise ValueError('AP undefined: no positive ground truth')
        r=np.cumsum(tp)/total; p=np.cumsum(tp)/np.arange(1,len(tp)+1); aps.append(float(np.mean([p[r>=v].max(initial=0) for v in np.linspace(0,1,101)])))
    return {'AP50':aps[0],'AP75':aps[5],'AP50_95':float(np.mean(aps))}

@torch.no_grad()
def evaluate(model,loader,device):
    model.eval(); records=[]
    for x,y,_ in loader:
        o=model(x.to(device)); records.extend((s.sigmoid().cpu(),b.cpu(),t) for s,b,t in zip(o['logits'],o['boxes'],y))
    return metrics(records)

def main():
    p=argparse.ArgumentParser(); p.add_argument('mode',choices=['train','eval','infer']); p.add_argument('--config',default='configs/full.json'); p.add_argument('--data',default='data'); p.add_argument('--output',default='runs/full'); p.add_argument('--checkpoint'); p.add_argument('--split',default='test'); p.add_argument('--seed',type=int,default=42); p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu'); p.add_argument('--image'); p.add_argument('--confidence',type=float,default=.25); a=p.parse_args(); c=json.loads(Path(a.config).read_text()); random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); device=torch.device(a.device); out=Path(a.output); out.mkdir(parents=True,exist_ok=True)
    if a.checkpoint:
        ck=torch.load(a.checkpoint,map_location='cpu',weights_only=True); c=ck['config']
    model=ALMDETR(**(dict(c['model'],pretrained=False) if a.checkpoint else c['model'])).to(device)
    if a.checkpoint: model.load_state_dict(ck['model'])
    def loader(split,aug=False): return DataLoader(LesionDataset(a.data,split,c['size'],aug),batch_size=c['batch'],shuffle=aug,collate_fn=collate,num_workers=0)
    if a.mode=='eval':
        if not a.checkpoint: p.error('eval requires checkpoint')
        result=evaluate(model,loader(a.split),device); print(result); (out/'metrics.json').write_text(json.dumps(result,indent=2)); return
    if a.mode=='infer':
        if not a.checkpoint or not a.image: p.error('infer requires checkpoint and image')
        from almdetr.visualize import infer
        infer(model,a.image,c['size'],device,out,a.confidence); return
    train=loader('train',True); val=loader('val'); opt=torch.optim.AdamW(model.parameters(),lr=c['lr'],weight_decay=1e-4); best=-1; stale=0; history=[]
    for epoch in range(c['epochs']):
        model.train(); losses=[]; warm=min(5,max(1,c['epochs']//10)); factor=(epoch+1)/warm if epoch<warm else .01+.99*(1+np.cos(np.pi*(epoch-warm)/max(1,c['epochs']-warm)))/2
        for g in opt.param_groups: g['lr']=c['lr']*factor
        for x,y,_ in train:
            opt.zero_grad(); loss=criterion(model(x.to(device)),[t.to(device) for t in y],**c['loss']); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),.1); opt.step(); losses.append(loss.item())
        m=evaluate(model,val,device); row=dict(epoch=epoch+1,loss=float(np.mean(losses)),**m); history.append(row); print(row,flush=True); (out/'history.json').write_text(json.dumps(history,indent=2))
        if m['AP50_95']>best:
            best=m['AP50_95']; stale=0; torch.save({'model':model.state_dict(),'config':c,'seed':a.seed},out/'best.pt')
        else: stale+=1
        if stale>=50: break
if __name__=='__main__': main()
