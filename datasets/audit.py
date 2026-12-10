"""Audit YOLO single-class dataset; no data are bundled or fabricated."""
import argparse,csv,hashlib,json
from collections import Counter,defaultdict
from pathlib import Path
from PIL import Image

EXT={'.jpg','.jpeg','.png','.webp'}

def audit(root,manifest=None):
    root=Path(root);stats={};hashes=defaultdict(list);names={};errors=[]
    for split in ('train','val','test'):
        image_dir=root/'images'/split;images=sorted(p for p in image_dir.rglob('*') if p.suffix.lower() in EXT) if image_dir.exists() else []
        sizes=Counter();boxes=0;negatives=0
        for p in images:
            rel=p.relative_to(image_dir);lab=root/'labels'/split/rel.with_suffix('.txt')
            try:
                with Image.open(p) as im:im.verify()
                digest=hashlib.sha256(p.read_bytes()).hexdigest(); hashes[digest].append(f'{split}:{rel}')
                if not lab.exists():raise ValueError('label missing')
                lines=[line.strip() for line in lab.read_text(encoding='utf-8').splitlines() if line.strip()]
                negatives+=int(not lines)
                for line in lines:
                    col=line.split()
                    if len(col)!=5:raise ValueError(f'not five YOLO columns: {line}')
                    cl,x,y,w,h=map(float,col)
                    if cl!=0 or w<=0 or h<=0 or x-w/2<0 or y-h/2<0 or x+w/2>1.00001 or y+h/2>1.00001: raise ValueError(f'invalid box: {line}')
                    area=w*h;size='small' if area<.0025 else 'medium' if area<.0225 else 'large';sizes[size]+=1;boxes+=1
                names[f'{split}/{rel}']=split
            except Exception as e:errors.append(f'{p}: {e}')
        stats[split]=dict(images=len(images),negative_images=negatives,boxes=boxes,by_size=dict(sizes))
    cross_duplicates={d:v for d,v in hashes.items() if len({s.split(':')[0] for s in v})>1}
    if cross_duplicates:errors.append(f'{len(cross_duplicates)} exact-image hashes cross split boundaries')
    if manifest:
        with open(manifest,encoding='utf-8-sig',newline='') as f: rows=list(csv.DictReader(f))
        groups=defaultdict(set)
        for r in rows:
            if not r.get('group') or not r.get('split'):errors.append('manifest requires group and split columns');break
            groups[r['group']].add(r['split'])
        violations=[k for k,v in groups.items() if len(v)>1]
        if violations:errors.append(f'{len(violations)} groups cross splits: {violations[:10]}')
    return dict(splits=stats,errors=errors,valid=not errors,duplicate_hash_count=len(cross_duplicates),size_definition='normalized area: small <0.0025; medium <0.0225; large >=0.0225; not COCO standard')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--manifest');p.add_argument('--output');a=p.parse_args()
    r=audit(a.data,a.manifest);s=json.dumps(r,indent=2);print(s)
    if a.output:Path(a.output).write_text(s,encoding='utf-8')
    raise SystemExit(0 if r['valid'] else 1)
