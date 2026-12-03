#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-or-later
"""Twelve bounded alternating BGK/NRCSM whole-step timing runs."""
import argparse
import csv
import json
import os
from pathlib import Path
import statistics
import subprocess
import time


def main():
    p=argparse.ArgumentParser();p.add_argument('--binary',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False);binary=a.binary.resolve()
    (a.output/'budget.json').write_text(json.dumps(dict(cases=12,grid=16,steps=16,ranks=4,
        threads=1,warmup_steps=2,total_fluid_updates=786432,timeout=20,total_seconds=180),indent=2))
    rows=[];started=time.monotonic();env=os.environ|{'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'}
    for q in [19,27]:
        for repeat in range(3):
            for enabled in ([0,1]if repeat%2==0 else [1,0]):
                remaining=180-(time.monotonic()-started)
                if remaining<=0:raise RuntimeError('performance budget exhausted')
                command=['mpiexec','-n','4',str(binary),str(q),'1','0',str(enabled),'.05','manufactured','','16','16']
                before=time.monotonic()
                result=subprocess.run(command,text=True,capture_output=True,cwd=a.output,env=env,
                                      timeout=min(20,remaining),check=True)
                elapsed=time.monotonic()-before
                (a.output/f'q{q}_repeat{repeat}_enabled{enabled}.log').write_text(result.stdout+result.stderr)
                row=next(json.loads(x.split(' ',1)[1])for x in result.stdout.splitlines()if x.startswith('NRCSM_RESULT '))
                assert row['pass'];rows.append(row|dict(repeat=repeat,wallclock_with_launch=elapsed))
    with(a.output/'timings.csv').open('w')as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
    summary=[]
    for q in [19,27]:
        baseline=statistics.median(x['seconds']for x in rows if x['q']==q and x['enabled']==0)
        for enabled in [0,1]:
            group=[x for x in rows if x['q']==q and x['enabled']==enabled]
            summary.append(dict(q=q,enabled=enabled,repeats=3,
                median_mlups=statistics.median(x['mlups']for x in group),
                min_mlups=min(x['mlups']for x in group),max_mlups=max(x['mlups']for x in group),
                median_seconds=statistics.median(x['seconds']for x in group),
                time_ratio_to_BGK=statistics.median(x['seconds']for x in group)/baseline))
    (a.output/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
