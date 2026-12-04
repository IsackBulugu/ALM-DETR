"""Split a CSV manifest by plant/acquisition group; copy original images and labels."""
import argparse,csv,random,shutil
from pathlib import Path
p=argparse.ArgumentParser(); p.add_argument('manifest'); p.add_argument('--output',default='data'); p.add_argument('--seed',type=int,default=42); a=p.parse_args(); rows=list(csv.DictReader(open(a.manifest,encoding='utf-8-sig'))); groups=sorted({r['group'] for r in rows}); random.Random(a.seed).shuffle(groups)
if len(groups)<7: raise ValueError('Need at least seven independent groups')
n=len(groups); nval=max(1,round(.15*n)); ntest=max(1,round(.15*n)); split={g:('test' if i<ntest else 'val' if i<ntest+nval else 'train') for i,g in enumerate(groups)}; seen=set(); out=Path(a.output)
for i,r in enumerate(rows):
    im=Path(r['image']); label=Path(r['label']); key=im.resolve()
    if key in seen: raise ValueError(f'Duplicate image: {im}')
    seen.add(key); s=split[r['group']]; name=f'{i:06d}_{im.stem}'; dest=out/'images'/s/(name+im.suffix.lower()); lab=out/'labels'/s/(name+'.txt'); dest.parent.mkdir(parents=True,exist_ok=True); lab.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(im,dest); shutil.copy2(label,lab); r.update(split=s,output_image=str(dest))
with open(out/'split_manifest.csv','w',newline='',encoding='utf-8') as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
