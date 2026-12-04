import torch
from torch import nn
import torch.nn.functional as F
from torchvision.models import resnet50, ResNet50_Weights

class LAAM(nn.Module):
    def __init__(self,c,reduction=4,dilation=2):
        super().__init__(); d=c//reduction
        self.reduce=nn.Sequential(nn.Conv2d(c,d,1),nn.BatchNorm2d(d),nn.SiLU())
        self.local=nn.Conv2d(d,d,3,padding=1,groups=d)
        self.context=nn.Conv2d(d,d,3,padding=dilation,dilation=dilation,groups=d)
        self.map=nn.Sequential(nn.Conv2d(3*d,d,1),nn.SiLU(),nn.Conv2d(d,1,1))
        self.alpha=nn.Parameter(torch.zeros(()))
    def forward(self,x):
        z=self.reduce(x); l,g=self.local(z),self.context(z)
        m=self.map(torch.cat([l,g,(l-g).abs()],1)).sigmoid()
        return x*(1+self.alpha.sigmoid()*m),m

class AMFM(nn.Module):
    def __init__(self,c,conditioned=True):
        super().__init__(); self.conditioned=conditioned
        self.score=nn.ModuleList([nn.Sequential(nn.Conv2d(c+int(conditioned),c//4,1),nn.SiLU(),nn.Conv2d(c//4,1,1)) for _ in range(3)])
        self.out=nn.ModuleList([nn.Conv2d(c,c,3,padding=1) for _ in range(3)])
    def forward(self,fs,ms):
        outs,weights=[],[]
        for k,f in enumerate(fs):
            size=f.shape[-2:]; aligned=[F.interpolate(v,size,mode='bilinear',align_corners=False) for v in fs]
            maps=[F.interpolate(m,size,mode='bilinear',align_corners=False) for m in ms]
            logits=torch.cat([self.score[k](torch.cat([v,m],1) if self.conditioned else v) for v,m in zip(aligned,maps)],1)
            w=logits.softmax(1); weights.append(w)
            outs.append(f+self.out[k](sum(v*w[:,i:i+1] for i,v in enumerate(aligned))))
        return outs,weights

class BaselineFusion(nn.Module):
    def __init__(self,c):
        super().__init__(); self.top=nn.ModuleList([nn.Conv2d(2*c,c,3,padding=1) for _ in range(2)]); self.bottom=nn.ModuleList([nn.Conv2d(2*c,c,3,padding=1) for _ in range(2)])
    def forward(self,fs,ms):
        a,b,c=fs; b=self.top[0](torch.cat([b,F.interpolate(c,b.shape[-2:],mode='nearest')],1)); a=self.top[1](torch.cat([a,F.interpolate(b,a.shape[-2:],mode='nearest')],1)); b=self.bottom[0](torch.cat([b,F.interpolate(a,b.shape[-2:],mode='area')],1)); c=self.bottom[1](torch.cat([c,F.interpolate(b,c.shape[-2:],mode='area')],1)); return [a,b,c],[]

def pos2d(h,w,c,device,dtype):
    y,x=torch.meshgrid(torch.linspace(0,1,h,device=device),torch.linspace(0,1,w,device=device),indexing='ij'); freq=10000**(-torch.arange(c//4,device=device)/(c//4)); x=x.flatten()[:,None]*6.283*freq; y=y.flatten()[:,None]*6.283*freq
    return torch.cat([x.sin(),x.cos(),y.sin(),y.cos()],-1).to(dtype)

class DecoderLayer(nn.Module):
    """Sparse multi-scale sampling cross-attention (single sampling head)."""
    def __init__(self,c,points=4):
        super().__init__(); self.points=points; self.selfatt=nn.MultiheadAttention(c,8,batch_first=True); self.offset=nn.Linear(c,3*points*2); self.weight=nn.Linear(c,3*points); self.proj=nn.Linear(c,c); self.ff=nn.Sequential(nn.Linear(c,4*c),nn.GELU(),nn.Linear(4*c,c)); self.norm=nn.ModuleList([nn.LayerNorm(c) for _ in range(3)])
    def forward(self,q,ref,fs):
        q=self.norm[0](q+self.selfatt(q,q,q,need_weights=False)[0]); b,n,c=q.shape; p=self.points
        offsets=self.offset(q).reshape(b,n,3,p,2).tanh(); weights=self.weight(q).softmax(-1).reshape(b,n,3,p)
        out=0
        for i,f in enumerate(fs):
            grid=(ref[:,:,None,:2]+offsets[:,:,i]*ref[:,:,None,2:]/2)*2-1
            sample=F.grid_sample(f,grid.to(f.dtype),align_corners=False).permute(0,2,3,1)
            out=out+(sample*weights[:,:,i,:,None]).sum(2)
        q=self.norm[1](q+self.proj(out)); return self.norm[2](q+self.ff(q))

class ALMDETR(nn.Module):
    def __init__(self,hidden=256,queries=300,layers=6,laam=True,amfm=True,pretrained=False,reduction=4,dilation=2):
        super().__init__(); self.queries=queries; self.use_laam=laam
        self.backbone=resnet50(weights=ResNet50_Weights.DEFAULT if pretrained else None)
        self.backbone.fc=nn.Identity(); self.project=nn.ModuleList([nn.Sequential(nn.Conv2d(c,hidden,1),nn.BatchNorm2d(hidden)) for c in [512,1024,2048]])
        self.att=nn.ModuleList([LAAM(hidden,reduction,dilation) for _ in range(3)]) if laam else None
        self.aifi=nn.TransformerEncoderLayer(hidden,8,4*hidden,batch_first=True,dropout=0)
        self.fusion=AMFM(hidden,laam) if amfm else BaselineFusion(hidden)
        self.enc_cls=nn.Linear(hidden,1); self.enc_box=nn.Linear(hidden,4)
        self.decoder=nn.ModuleList([DecoderLayer(hidden) for _ in range(layers)]); self.cls=nn.ModuleList([nn.Linear(hidden,1) for _ in range(layers)]); self.box=nn.ModuleList([nn.Linear(hidden,4) for _ in range(layers)])
    def forward(self,x):
        r=self.backbone; x=r.layer1(r.maxpool(r.relu(r.bn1(r.conv1(x))))); a=r.layer2(x); b=r.layer3(a); c=r.layer4(b)
        fs=[p(v) for p,v in zip(self.project,[a,b,c])]; ms=[]
        if self.att is not None:
            pairs=[m(v) for m,v in zip(self.att,fs)]; fs,ms=map(list,zip(*pairs))
        else: ms=[v[:,:1]*0 for v in fs]
        b,c,h,w=fs[-1].shape; z=fs[-1].flatten(2).transpose(1,2); fs[-1]=self.aifi(z+pos2d(h,w,c,z.device,z.dtype)).transpose(1,2).reshape(b,c,h,w)
        fs,weights=self.fusion(fs,ms); tokens=torch.cat([f.flatten(2).transpose(1,2) for f in fs],1)
        anchors=[]
        for i,f in enumerate(fs):
            h,w=f.shape[-2:]; y,x=torch.meshgrid((torch.arange(h,device=f.device)+.5)/h,(torch.arange(w,device=f.device)+.5)/w,indexing='ij'); anchors.append(torch.stack([x,y,torch.full_like(x,.05*2**i),torch.full_like(y,.05*2**i)],-1).reshape(-1,4))
        anchors=torch.cat(anchors).clamp(.001,.999); scores=self.enc_cls(tokens).squeeze(-1); boxes=(self.enc_box(tokens)+torch.logit(anchors)).sigmoid(); idx=scores.topk(min(self.queries,scores.shape[1]),1).indices
        q=tokens.gather(1,idx[:,:,None].expand(-1,-1,tokens.shape[-1])); ref=boxes.gather(1,idx[:,:,None].expand(-1,-1,4)); enc={'logits':scores.gather(1,idx),'boxes':ref}; ref=ref.detach(); outputs=[]
        for layer,cls,box in zip(self.decoder,self.cls,self.box):
            q=layer(q,ref,fs); pred=(box(q)+torch.logit(ref.clamp(.001,.999))).sigmoid(); outputs.append({'logits':cls(q).squeeze(-1),'boxes':pred}); ref=pred.detach()
        return dict(outputs[-1],aux=outputs[:-1]+[enc],maps=ms if self.use_laam else [],weights=weights)
