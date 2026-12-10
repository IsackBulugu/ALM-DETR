"""Run real multi-seed experiments; never fabricates training outcomes."""
import argparse,csv,json,subprocess,sys
from pathlib import Path

SEEDS=(42,123,2024,2025,2026)

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--config',default='configs/full.json');p.add_argument('--output',default='runs/multiseed');p.add_argument('--seeds',type=int,nargs='+',default=list(SEEDS));p.add_argument('--device');p.add_argument('--evaluate-test',action='store_true');a=p.parse_args()
    root=Path(a.output);root.mkdir(parents=True,exist_ok=True);rows=[]
    for seed in a.seeds:
        run=root/f'seed_{seed}';cmd=[sys.executable,'run.py','train','--config',a.config,'--data',a.data,'--output',str(run),'--seed',str(seed)]
        if a.device:cmd+=['--device',a.device]
        subprocess.run(cmd,check=True)
        best=run/'best.pt'
        if not best.is_file():raise FileNotFoundError(f'Expected trained checkpoint {best}')
        if a.evaluate_test:
            evaluation=run/'test';subprocess.run([sys.executable,'run.py','eval','--checkpoint',str(best),'--data',a.data,'--split','test','--output',str(evaluation)],check=True)
            m=json.loads((evaluation/'metrics.json').read_text());rows.append({'model':'ALM-DETR-prototype','seed':seed,'AP50_95':m['AP50_95'],'checkpoint':str(best)})
    if rows:
        with (root/'measurements.csv').open('w',newline='',encoding='utf-8') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    print('Completed actual seed runs. Test scoring enabled:',a.evaluate_test)

if __name__=='__main__':main()
