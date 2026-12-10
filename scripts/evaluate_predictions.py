"""Score exported actual predictions JSON; do not generate or supply synthetic results.
Expected JSON: {'images':[{'image_id':'...', 'ground_truth':[[cx,cy,w,h],...],
'predictions':{'boxes':[[cx,cy,w,h],...],'scores':[...]}},...]}
"""
import argparse,json
from pathlib import Path
from evaluation.metrics import summarize

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--input',required=True);p.add_argument('--output');p.add_argument('--confidence',type=float,default=.25);a=p.parse_args()
    items=json.loads(Path(a.input).read_text(encoding='utf-8'))['images']
    result=summarize([r['predictions'] for r in items],[r['ground_truth'] for r in items],a.confidence)
    print(json.dumps(result,indent=2,allow_nan=True))
    if a.output:Path(a.output).write_text(json.dumps(result,indent=2,allow_nan=True),encoding='utf-8')
