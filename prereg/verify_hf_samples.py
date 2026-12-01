"""Download and verify one official SRSD training file for every selected equation.

Run in an internet-enabled environment. Files and hashes are recorded under
research_data/source_samples/ and prereg/official_sample_verification.json.
"""
import argparse, hashlib, json, urllib.request
from pathlib import Path
import numpy as np
import sympy as sp
from src.data.srsd_registry import load_registry


def main():
    p=argparse.ArgumentParser(); p.add_argument('--registry',default='prereg/srsd_equations_verified.json')
    p.add_argument('--selection',default='prereg/equation_selection.json'); p.add_argument('--outdir',default='research_data/source_samples')
    p.add_argument('--report',default='prereg/official_sample_verification.json'); a=p.parse_args()
    selection=json.loads(Path(a.selection).read_text(encoding='utf-8'))
    registry={r['srsd_id']:r for r in load_registry(a.registry)}; outdir=Path(a.outdir); outdir.mkdir(parents=True,exist_ok=True)
    results=[]
    for eid in selection['dev']+selection['test']:
        row=registry[eid]; tier=row['tier']; repo=row['source_dataset_repo']
        filename=row['source_equation_name']+'.txt'
        url=f'https://huggingface.co/datasets/{repo}/resolve/{row["source_dataset_revision"]}/train/{filename}'
        dest=outdir/f'{eid}.txt'
        try:
            urllib.request.urlretrieve(url,dest)
            raw=dest.read_bytes(); digest=hashlib.sha256(raw).hexdigest()
            data=np.loadtxt(dest,dtype=np.float64); X=data[:,:-1]; y=data[:,-1]
            syms=sp.symbols(' '.join(row['variables'])); syms=(syms,) if len(row['variables'])==1 else syms
            expr=sp.sympify(row['expression'],locals={str(x):x for x in syms}); fn=sp.lambdify(syms,expr,modules='numpy')
            with np.errstate(all='ignore'): pred=np.asarray(fn(*X.T),dtype=np.float64).reshape(-1)
            finite=np.isfinite(pred)&np.isfinite(y); scale=np.maximum(np.maximum(np.abs(pred),np.abs(y)),1e-300)
            rel=np.abs(pred-y)/scale; passed=bool(finite.all() and np.max(rel)<=1e-7)
            results.append({'srsd_id':eid,'tier':tier,'url':url,'source_file':dest.as_posix(),'sha256':digest,
                'rows':int(len(y)),'columns':int(data.shape[1]),'finite_fraction':float(finite.mean()),
                'max_relative_error':float(np.max(rel)) if finite.all() else None,'passed':passed})
        except Exception as e:
            results.append({'srsd_id':eid,'tier':tier,'url':url,'passed':False,'error':f'{type(e).__name__}: {e}'})
    report={'results':results,'passed':sum(x['passed'] for x in results),'failed':sum(not x['passed'] for x in results),
            'total':len(results),'license':'CC-BY-4.0'}
    Path(a.report).write_text(json.dumps(report,indent=2,sort_keys=True)+'\n',encoding='utf-8')
    print(f"Official sample verification: {report['passed']}/{report['total']} passed; report: {a.report}")
    if report['failed']: raise SystemExit(1)

if __name__=='__main__': main()
