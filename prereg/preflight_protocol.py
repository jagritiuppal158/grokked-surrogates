"""Domain-only preflight for selected equations; never computes model/recovery outcomes.

Checks source-backed train/selection/monitor sampling and the extrapolation shell for
replicates 0..9. It does not create or inspect the locked clean test split.
"""
import argparse, csv, json, hashlib
from pathlib import Path
from src.data.srsd_registry import load_registry
from src.data.research_protocol import _draw_valid, _shell, _rng


def main():
    p=argparse.ArgumentParser(); p.add_argument('--registry',default='prereg/srsd_equations_verified.json')
    p.add_argument('--selection',default='prereg/equation_selection.json'); p.add_argument('--N',type=int,default=1024)
    p.add_argument('--replicates',type=int,default=10); p.add_argument('--out',default='prereg/protocol_preflight.json'); a=p.parse_args()
    selection=json.loads(Path(a.selection).read_text(encoding='utf-8'))
    registry={r['srsd_id']:r for r in load_registry(a.registry)}
    results=[]
    for eid in selection['dev']+selection['test']:
        spec=registry[eid]
        for rep in range(a.replicates):
            item={'srsd_id':eid,'rep':rep,'N':a.N,'passed':True,'rejection':{}}
            try:
                for split,n in [('train',a.N),('sel',max(16,a.N//4)),('mon',5000)]:
                    _,rej,attempted=_draw_valid(spec,_rng(eid,a.N,0.0,rep,split),n,0.01)
                    item['rejection'][split]={'rejected':rej,'attempted':attempted,'fraction':rej/max(attempted,1)}
                _,rej,attempted=_shell(spec,_rng(eid,a.N,0.0,rep,'ext'),2000,0.5,0.01)
                item['rejection']['ext']={'rejected':rej,'attempted':attempted,'fraction':rej/max(attempted,1)}
            except Exception as e:
                item['passed']=False; item['error']=f'{type(e).__name__}: {e}'
            results.append(item)
    out={'N':a.N,'replicates':a.replicates,'selection_sha256':selection.get('sha256'),
         'registry_sha256':hashlib.sha256(Path(a.registry).read_bytes()).hexdigest(),
         'equations':len(selection['dev'])+len(selection['test']),
         'checks':len(results),'passed':sum(x['passed'] for x in results),'failed':sum(not x['passed'] for x in results),
         'locked_test_split_created':False,'results':results}
    Path(a.out).write_text(json.dumps(out,indent=2,sort_keys=True)+'\n',encoding='utf-8')
    print(f"Protocol preflight: {out['passed']}/{out['checks']} passed; locked test split not created; {a.out}")
    if out['failed']: raise SystemExit(1)

if __name__=='__main__': main()
