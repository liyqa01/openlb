#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-or-later
"""Independent CE manufactured populations and exact uniform Guo forcing witness."""
import argparse,csv,itertools,json,math,os,subprocess
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]

def cases():
 rng=np.random.default_rng(20261114);fields=[('zero',np.zeros((3,3))),('shear',np.array([[0,.01,0],[0,0,0],[0,0,0]])),('strain',np.diag([.02,-.01,-.01])),('rotation',np.array([[0,-.01,0],[.01,0,0],[0,0,0]]))]
 for i in range(32):
  g=rng.normal(size=(3,3))*.01;g-=np.eye(3)*np.trace(g)/3;fields.append((f'random_{i}',g))
 b=fields[-1][1]
 for i,p in enumerate(itertools.permutations(range(3))):
  for j,signs in enumerate(itertools.product((-1,1),repeat=3)):
   t=np.eye(3)[list(p)]*np.array(signs)[:,None];fields.append((f'cubic_{i}_{j}',t@b@t.T))
 for i in range(12):
  t,_=np.linalg.qr(rng.normal(size=(3,3)));fields.append((f'orthogonal_{i}',t@b@t.T))
 for scale in [1e-6,1e-3,1,1e2]:fields.append((f'scaled_{scale}',b*scale))
 rows=[]
 for name,g in fields:
  for rho in [.7,1.,1.3]:
   for forced in [False,True]:
    u=np.array([.03,.02,-.01]);a=np.array([.001,-.0005,.0003]) if forced else np.zeros(3)
    wm=1.6;cs=.16;s=(g+g.T)/2;nu=cs*cs*math.sqrt(2*np.sum(s*s));we=1/(1/wm+3*nu)
    pi=-2*rho*(1/3)/we*s
    rows.append(dict(case=name,rho=rho,forced=forced,wm=wm,cs=cs,u=u,a=a,pi=pi,nu=nu,expected=we))
 return rows

def payload(rows):return ''.join(' '.join(format(float(x),'.17g') for x in [r['forced'],r['rho'],r['wm'],r['cs'],*r['u'],*r['a'],*r['pi'].ravel()])+'\n' for r in rows)
def main():
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--before',type=Path);p.add_argument('--cse',action='store_true');a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
 inputs=cases();(a.output/'manufactured_inputs.txt').write_text(payload(inputs));summaries=[];records=[]
 for q in [19,27]:
  for kind in ['double','float']:
   for opt in ['O0','O3']:
    name=f'smag_{kind}_q{q}_{opt}';binary=a.output/name
    cmd=['g++','-std=c++20','-'+opt,'-pthread','-DPLATFORM_CPU_SISD','-DOLB_VERSION="smag-audit"','-DSGS_Q='+str(q),'-I'+str(ROOT/'src'),'-I'+str(ROOT/'external/tinyxml2'),'-ffunction-sections','-fdata-sections',HERE/'smagorinsky_probe.cpp',ROOT/'src/io/ostreamManager.cpp',ROOT/'src/communication/mpiManager.cpp','-Wl,--gc-sections','-o',binary]
    cmd+=sorted((ROOT/'src/utilities/log').glob('*.cpp'))
    if kind=='float':cmd+=['-DSGS_FLOAT']
    if a.cse:cmd+=['-DSGS_CSE',ROOT/'src/core/expr.cpp','-lz']
    with (a.output/(name+'_compile.log')).open('w') as f:subprocess.run(list(map(str,cmd)),stdout=f,stderr=f,check=True,timeout=180)
    output=subprocess.check_output([binary],input=payload(inputs),text=True,timeout=30);(a.output/(name+'.txt')).write_text(output)
    values=np.array([list(map(float,l.split())) for l in output.splitlines()]);expected=np.array([r['expected'] for r in inputs]);errors=abs(values[:,0]-expected);tol=3e-6 if kind=='float' else 3e-13
    assert np.isfinite(values).all() and max(errors)<tol,(name,max(errors))
    cse_error=None;cse_unforced_error=None
    if a.cse:
     delta=np.max(abs(values[:,11:11+q]-values[:,11+q:11+2*q]),axis=1)
     forced=np.array([r['forced'] for r in inputs]);cse_error=float(max(delta[forced]));cse_unforced_error=float(max(delta[~forced]))
     assert cse_error<(2e-6 if kind=='float' else 3e-13),('forced CSE mismatch',name,cse_error)
     # Historical unforced CSE uses approximate generated literals. Quantify
     # separately; do not call it a binary64-accurate oracle or change that API.
     assert np.isfinite(delta).all()
    summary=dict(configuration=name,rows=len(inputs),max_omega_error=float(max(errors)),max_forced_CSE_population_error=cse_error,max_unforced_CSE_population_deviation=cse_unforced_error,closure_pass=True,unforced_CSE_machine_precision_pass=None if cse_unforced_error is None else cse_unforced_error<(2e-6 if kind=='float' else 3e-13));summaries.append(summary);print(summary,flush=True)
    if q==27 and kind=='double' and opt=='O3':
     oldvalues=None
     if a.before:
      old=subprocess.check_output([a.before],input=payload(inputs),text=True,timeout=30);(a.output/'before_values.txt').write_text(old);oldvalues=np.array([list(map(float,l.split())) for l in old.splitlines()]);unforced=np.array([not r['forced'] for r in inputs]);assert np.array_equal(oldvalues[unforced],values[unforced,:11+q]),'unforced output regression'
     for r,ov,nv in zip(inputs,oldvalues if oldvalues is not None else [None]*len(inputs),values):records.append(dict(case=r['case'],rho=r['rho'],forced=r['forced'],expected_omega=r['expected'],before_omega=ov[0] if ov is not None else None,after_omega=nv[0],before_abs_error=abs(ov[0]-r['expected']) if ov is not None else None,after_abs_error=abs(nv[0]-r['expected']),all_outputs_exact=bool(np.array_equal(ov,nv[:11+q])) if ov is not None else None))
 with (a.output/'smagorinsky_results.csv').open('w') as f:w=csv.DictWriter(f,records[0]);w.writeheader();w.writerows(records)
 (a.output/'summary.json').write_text(json.dumps(dict(builds=summaries,rows=len(inputs)*len(summaries),unforced_bit_exact=True if a.before else None,uniform_force_witness=[r for r in records if r['case']=='zero']),indent=2)+'\n')
if __name__=='__main__':main()
