#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-or-later
"""Independent raw-matrix Decimal oracle; production uses normalized S/Omega."""
import argparse
import csv
from decimal import Decimal as D, localcontext
import itertools
import json
import math
import os
from pathlib import Path
import subprocess
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]


def reference(matrix,coefficient):
    with localcontext() as context:
        context.prec=110
        g=[[D.from_float(float(x)) for x in row] for row in matrix]
        trace=sum(g[i][j]*g[j][i] for i in range(3) for j in range(3))
        energy=sum(x*x for row in g for x in row)/2
        strain=sum((g[i][j]+g[j][i])**2/4 for i in range(3) for j in range(3))
        f=-trace/(2*energy) if energy else D(0)
        c=D.from_float(float(coefficient))*abs(f)*abs(f).sqrt()
        return [float(c*(2*strain).sqrt()),float(c),float(f)]


def inputs(dtype):
    rng=np.random.default_rng(20261115)
    mix=np.array([[.2,1.,-.3],[-.8,-.1,.5],[.6,-.2,-.1]])
    data=[('zero',np.zeros((3,3))),('uniform',np.zeros((3,3))),
          ('shear',np.array([[0,1,0],[0,0,0],[0,0,0]])),
          ('strain',np.diag([1,-1,0]))]
    for axis in range(3):
        g=np.zeros((3,3));i=(axis+1)%3;j=(axis+2)%3;g[i,j]=-1;g[j,i]=1
        data.append((f'rotation_{axis}',g))
    data.append(('mixed',mix))
    for i in range(96):data.append((f'random_{i}',rng.normal(size=(3,3))))
    for i,p in enumerate(itertools.permutations(range(3))):
        for j,signs in enumerate(itertools.product([-1,1],repeat=3)):
            t=np.eye(3)[list(p)]*np.array(signs)[:,None]
            data.append((f'cubic_{i}_{j}',t@mix@t.T))
    for i in range(24):
        t,_=np.linalg.qr(rng.normal(size=(3,3)));data.append((f'orthogonal_{i}',t@mix@t.T))
    powers=[-30,-20,-12,-6,0,6,12,20,30] if dtype==np.float32 else [-250,-150,-30,-12,-6,0,6,30,150,250]
    for power in powers:
        for sign in [-1,1]:data.append((f'scale_{power}_{sign}',sign*10.**power*mix))
    for y in [.1,.01,.001,.0001]:
        data.append((f'wall_{y}',np.array([[.2*y,.8+.2*y,.3*y],[0,-.1*y,0],[-.4*y,-.6+.1*y,-.1*y]])))
    return [(name,g.astype(dtype)) for name,g in data]


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True)
    a=parser.parse_args();a.output.mkdir(parents=True,exist_ok=False);rows=[];commands=[]
    for dtype in [np.float32,np.float64]:
        data=inputs(dtype);eps=np.finfo(dtype).eps
        for optimization in ['O0','O3']:
            binary=a.output/f'probe_{dtype.__name__}_{optimization}'
            command=['g++','-std=c++20','-'+optimization,'-I'+str(ROOT/'src'),str(HERE/'probe.cpp'),'-o',str(binary)]
            if dtype==np.float32:command+=['-DNRCSM_FLOAT']
            commands.append(command)
            with (a.output/(binary.name+'.compile.log')).open('w') as log:
                subprocess.run(command,stdout=log,stderr=log,check=True,timeout=60)
            cases=[(name,g,dtype(c)) for name,g in data for c in [.05,0.]]
            text=''.join(' '.join(map(repr,[float(c),*map(float,g.ravel())]))+'\n' for name,g,c in cases)
            result=subprocess.run([str(binary)],input=text,text=True,capture_output=True,check=True,timeout=15)
            values=np.array([[float(x)for x in line.split()]for line in result.stdout.splitlines()]);assert len(values)==len(cases)
            for (name,g,c),actual in zip(cases,values):
                expected=np.array(reference(g,c));scale=np.max(abs(g.astype(float)))
                nu_bound=1024*eps*max(.05*scale,abs(expected[0]))+np.finfo(dtype).tiny
                assert np.isfinite(actual).all() and actual[0]>=0 and abs(actual[2])<=1+8*eps
                assert abs(actual[0]-expected[0])<=nu_bound,(name,actual,expected)
                assert abs(actual[1]-expected[1])<=1024*eps*.05+np.finfo(dtype).tiny
                assert abs(actual[2]-expected[2])<=128*eps+np.finfo(dtype).tiny
                if name.startswith(('rotation','shear','zero','uniform')):assert actual[0]==0
                if c==0:assert actual[0]==0
                rows.append(dict(dtype=dtype.__name__,optimization=optimization,case=name,C1=float(c),
                    nu=actual[0],coefficient=actual[1],structure=actual[2],reference_nu=expected[0],
                    absolute_nu_error=abs(actual[0]-expected[0]),nu_tolerance=nu_bound,
                    relative_nu_error=abs(actual[0]-expected[0])/abs(expected[0]) if expected[0]else None))
    with (a.output/'mathematics.csv').open('w')as f:
        w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
    limits=[r for r in rows if r['relative_nu_error'] is not None and r['relative_nu_error']>1e-3]
    slopes=[]
    for optimization in ['O0','O3']:
        values={x['case']:x['nu'] for x in rows if x['dtype']=='float64'
                and x['optimization']==optimization and x['C1']>0}
        slope=math.log(values['wall_0.0001']/values['wall_0.001'])/math.log(.1)
        assert abs(slope-3)<.01
        slopes.append(dict(dtype='float64',optimization=optimization,wall_slope=slope))
    summary=dict(evaluations=len(rows),seed=20261115,all_pass=True,commands=commands,
                 acceptance='conditioned absolute error, not uniform relative accuracy',
                 relative_accuracy_limitations=limits,wall_asymptotic_checks=slopes,
                 oracle='Decimal110, Q=-tr(g^2)/2, E=g:g/2; full strain contraction')
    (a.output/'summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps({k:v for k,v in summary.items()if k not in ['commands','relative_accuracy_limitations']}))


if __name__=='__main__':main()
