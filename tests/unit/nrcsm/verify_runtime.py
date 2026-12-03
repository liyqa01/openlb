#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-or-later
"""Bounded real BGK/Guo, field lifecycle, MPI and zero-SGS checks."""
import argparse
import csv
import itertools
import json
import os
from pathlib import Path
import subprocess
import time
import numpy as np


def main():
    p=argparse.ArgumentParser();p.add_argument('--binary',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False);binary=a.binary.resolve()
    env=os.environ|{'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','PYTHONDONTWRITEBYTECODE':'1'}
    rows=[];negative=[];comparisons=[];started=time.monotonic();updates=0
    (a.output/'budget.json').write_text(json.dumps(dict(max_cases=108,grid=8,steps=8,
        max_fluid_updates=108*8**3*8,per_case_timeout_seconds=20,total_budget_seconds=480),indent=2))
    def run(q,forced,wall,rank,enabled=1,c=.05,mode='manufactured',expect_failure=False):
        nonlocal updates
        elapsed=time.monotonic()-started
        if elapsed>=480:raise RuntimeError('runtime budget exhausted')
        name=f'q{q}_f{forced}_w{wall}_r{rank}_e{enabled}_c{c}_{mode}'
        pop=a.output/(name+'.bin')
        command=['mpiexec','-n',str(rank),str(binary),str(q),str(forced),str(wall),str(enabled),str(c),mode,str(pop),'8','8']
        result=subprocess.run(command,cwd=a.output,env=env,capture_output=True,text=True,timeout=min(20,480-elapsed))
        (a.output/(name+'.log')).write_text(result.stdout+result.stderr)
        updates+=8**3*8
        if expect_failure:
            assert result.returncode!=0 and ('NRCSM'in result.stdout+result.stderr or 'gradient SGS'in result.stdout+result.stderr),(name,result.returncode)
            negative.append(dict(case=name,returncode=result.returncode,diagnosed=True));return None,None
        assert result.returncode==0,(name,result.stdout[-400:],result.stderr[-400:])
        data=[json.loads(x.split(' ',1)[1])for x in result.stdout.splitlines()if x.startswith('NRCSM_RESULT ')]
        assert len(data)==1 and data[0]['pass'],name
        row=data[0]|dict(rank=rank,C1=c,mode=mode)
        values=np.fromfile(pop,dtype=np.float64);assert np.isfinite(values).all()
        rows.append(row);print(name,'PASS',flush=True);return row,values
    references={}
    for q,forced,wall in itertools.product([19,27],[0,1],[0,1]):
        for rank in [1,2,4]:
            row,values=run(q,forced,wall,rank)
            key=(q,forced,wall)
            if key in references:
                error=float(np.max(abs(values-references[key])));assert error<2e-14
                comparisons.append(dict(q=q,forced=forced,wall=wall,rank=rank,max_difference=error))
            else:references[key]=values
            _,zero=run(q,forced,wall,rank,c=0.)
            _,baseline=run(q,forced,wall,rank,enabled=0,c=0.)
            error=float(np.max(abs(zero-baseline)));assert error<2e-14
            comparisons.append(dict(q=q,forced=forced,wall=wall,rank=rank,zero_SGS_BGK_difference=error,
                                    bit_exact=bool(np.array_equal(zero,baseline))))
    for q,forced,rank in itertools.product([19,27],[0,1],[1,2,4]):
        row,_=run(q,forced,0,rank,mode='uniform');assert row['nu_max']==0
        run(q,forced,1,rank,mode='thin')
    for rank,mode in itertools.product([2,4],['bad_coefficient','bad_velocity','bad_mask','bad_rate','missing','duplicate']):
        run(27,1,0,rank,mode=mode,expect_failure=True)
    assert len(rows)+len(negative)==108 and updates<=108*8**3*8
    with(a.output/'runtime.csv').open('w')as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
    summary=dict(normal_cases=len(rows),negative_cases=len(negative),all_pass=True,
        elapsed_seconds=time.monotonic()-started,fluid_updates_upper_bound=updates,
        maximum_gradient_error=max(x['gradient_error']for x in rows),
        maximum_nu_error=max(x['nu_error']for x in rows),
        maximum_rate_error=max(x['rate_error']for x in rows),
        maximum_mass_error=max(x['mass_error']for x in rows),
        comparisons=comparisons,negative=negative)
    (a.output/'summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps({k:v for k,v in summary.items()if k not in ['comparisons','negative']}))


if __name__=='__main__':main()
