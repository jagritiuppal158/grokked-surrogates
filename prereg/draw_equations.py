"""Outcome-blind stratified draw from a verified eligibility CSV.

CSV columns required: srsd_id,tier,eligible,expression,node_count,variables,
lo,hi,valid_lo,valid_hi,distribution,source. Ranges are JSON arrays.
"""
import argparse, csv, hashlib, json
from pathlib import Path
import numpy as np

DEV={"easy":2,"medium":2,"hard":1}
TEST={"easy":8,"medium":10,"hard":6}


def draw(rows, seed):
    by={k:[] for k in DEV}
    for row in rows:
        if str(row.get("eligible","")).lower() not in {"true","1","yes"}: continue
        tier=str(row.get("tier","")).lower()
        if tier in by: by[tier].append(str(row["srsd_id"]))
    rng=np.random.default_rng(seed); dev=[]; test=[]; counts={}
    for tier in ("easy","medium","hard"):
        ids=sorted(set(by[tier])); rng.shuffle(ids)
        nd=min(DEV[tier],len(ids)); nt=min(TEST[tier],max(0,len(ids)-nd))
        dev.extend(ids[:nd]); test.extend(ids[nd:nd+nt])
        counts[tier]={"eligible":len(ids),"dev_requested":DEV[tier],"dev_selected":nd,"test_requested":TEST[tier],"test_selected":nt}
    payload={"seed":int(seed),"dev":dev,"test":test,"counts":counts}
    canonical=json.dumps(payload,sort_keys=True,separators=(",",":"))
    payload["sha256"]=hashlib.sha256(canonical.encode()).hexdigest()
    payload["complete"]=(len(dev)==5 and len(test)==24)
    return payload


def main():
    p=argparse.ArgumentParser(); p.add_argument("csv_path"); p.add_argument("--seed",type=int,required=True); p.add_argument("--out",default="prereg/equation_selection.json"); a=p.parse_args()
    with open(a.csv_path,newline="",encoding="utf-8") as f: result=draw(list(csv.DictReader(f)),a.seed)
    Path(a.out).write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(result,indent=2))
    if not result["complete"]: raise SystemExit("Selection incomplete: resolve source eligibility/tier shortage before the pilot; do not fabricate replacements.")

if __name__=="__main__": main()
