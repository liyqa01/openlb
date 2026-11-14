#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-or-later
"""Bounded WALE verification; all artifacts go to an explicit new directory."""
import argparse,concurrent.futures,hashlib,itertools,json,math,os,subprocess
from pathlib import Path
import numpy as np
from reference import make_cases,oracle
HERE=Path(__file__).resolve().parent
ENV={**os.environ,'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'}

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--source-root',type=Path,default=HERE.parents[2])
 p.add_argument('--output',type=Path,required=True)
 p.add_argument('--runtime',action='store_true')
 p.add_argument('--before-root',type=Path,help='optional pristine source for non-WALE output comparison')
 p.add_argument('--fma',action='store_true',help='additional FMA builds; requires an FMA-capable CPU')
 a=p.parse_args();root=a.source_root.resolve();out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
 commands=[]
 flags=['-std=c++20','-pthread','-DPLATFORM_CPU_SISD','-DDEFAULT_FLOATING_POINT_TYPE=double','-DFEATURE_HIDE_LOGO',
   '-DOLB_VERSION="wale-unit-verification"','-ffunction-sections','-fdata-sections','-I'+str(root/'src'),'-I'+str(root/'external/tinyxml2')]
 logging_sources=list(sorted((root/'src/utilities/log').glob('*.cpp')))
 def run(cmd,label,timeout=240,input=None,check=True):
  cmd=list(map(str,cmd));commands.append(cmd)
  r=subprocess.run(cmd,input=input,text=True,capture_output=True,timeout=timeout,env=ENV)
  (out/(label+'.log')).write_text(r.stdout+r.stderr)
  if check and r.returncode:raise RuntimeError(f'{label} failed: {r.returncode}; see {out}')
  return r
 def build(config):
  kind,q,opt,fma=config;name=f'{kind}_q{q}_{opt}_{fma}';binary=out/name
  cmd=['g++',*flags,'-'+opt,'-ffp-contract='+('fast' if fma=='on' else 'off'),'-DWALE_Q='+str(q)]
  if kind=='float':cmd+=['-DWALE_FLOAT']
  if fma=='on':cmd+=['-mfma']
  run(cmd+[HERE/'probe.cpp',root/'src/io/ostreamManager.cpp',root/'src/communication/mpiManager.cpp',*logging_sources,'-Wl,--gc-sections','-o',binary],name+'_compile')
  return config,binary
 configs=list(itertools.product(['double','float'],[19,27],['O0','O3'],['off']))
 if a.fma:configs+=list(itertools.product(['double','float'],[19,27],['O3'],['on']))
 cases=make_cases();assert len(cases)==906
 builds=[]
 with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:builds=list(pool.map(build,configs))
 results=[]
 for (kind,q,opt,fma),binary in builds:
  dtype=np.float32 if kind=='float' else np.float64;eps=float(np.finfo(dtype).eps)
  actual=[];skipped=[]
  for c in cases:
   with np.errstate(over='ignore',under='ignore'):
    g=np.asarray(c['g'],dtype=dtype).astype(float)
   if not np.isfinite(g).all():skipped.append(c['case']);continue
   actual.append({**c,'g':g,'cw':float(dtype(c['cw'])),'omega':float(dtype(c['omega']))})
  payload=''.join(' '.join(format(float(x),'.17g') for x in [c['omega'],c['cw'],*c['g'].ravel()])+'\n' for c in actual)
  label=binary.name;r=run([binary],label,90,payload);lines=r.stdout.splitlines();assert len(lines)==len(actual)
  worst=0.;nu_values={}
  for c,line in zip(actual,lines):
   nu,we=map(float,line.split());ref=oracle(c);rn=float(ref['nu']);rw=float(ref['omega'])
   tiny=float(np.nextafter(dtype(0),dtype(1),dtype=dtype));tol=16*eps*abs(rn)+2*tiny
   assert math.isfinite(nu) and nu>=0 and abs(nu-rn)<=tol,(label,c['case'],nu,rn,tol)
   assert math.isfinite(we) and we>0 and abs(we-rw)<=16*eps*abs(rw),(label,c['case'],'omega')
   if rn:worst=max(worst,abs(nu-rn)/abs(rn))
   nu_values[c['case']]=nu
  for c in actual:
   if c.get('base'):assert abs(nu_values[c['case']]-nu_values[c['base']])<=64*eps*max(nu_values[c['base']],1e-30)
  wall=[(c['factor'],nu_values[c['case']]) for c in actual if c['family']=='wall_scaling']
  slope=math.log(wall[-1][1]/wall[-2][1])/math.log(wall[-1][0]/wall[-2][0])
  assert abs(slope-3)<.001,(label,'wall cubic limit',slope)
  results.append({'configuration':label,'passed':True,'finite_cases':len(actual),'nonfinite_after_cast':skipped,'max_relative_nu_error':worst,'wall_limit_slope':slope})
  print(label+' PASS',flush=True)
 # A compile-time contract is checked without executing unsupported D2 code.
 d2=run(['g++',*flags,'-c',HERE/'d2_negative.cpp','-o',out/'d2.o'],'d2_rejected',check=False)
 assert d2.returncode and 'three-dimensional' in d2.stderr
 regress={};counterexamples=[]
 if a.before_root:
  for label,source in [('before',a.before_root.resolve()),('after',root)]:
   ff=[s for s in flags if not s.startswith('-I')]+['-I'+str(source/'src'),'-I'+str(source/'external/tinyxml2')]
   binary=out/('non_wale_'+label)
   logs=list(sorted((source/'src/utilities/log').glob('*.cpp')))
   run(['g++',*ff,'-O3',HERE/'non_wale.cpp',source/'src/io/ostreamManager.cpp',*logs,'-Wl,--gc-sections','-o',binary],label+'_non_wale_compile')
   text=run([binary],label+'_non_wale').stdout;regress[label]=hashlib.sha256(text.encode()).hexdigest()
  assert regress['before']==regress['after']
  source=a.before_root.resolve();ff=[s for s in flags if not s.startswith('-I')]+['-I'+str(source/'src'),'-I'+str(source/'external/tinyxml2')]
  old=out/'old_wale';logs=list(sorted((source/'src/utilities/log').glob('*.cpp')))
  run(['g++',*ff,'-O3','-DWALE_BEFORE','-DWALE_Q=27',HERE/'probe.cpp',source/'src/io/ostreamManager.cpp',source/'src/communication/mpiManager.cpp',*logs,'-Wl,--gc-sections','-o',old],'old_wale_compile')
  canonical=cases[:10];payload=''.join(' '.join(str(float(x)) for x in [c['omega'],c['cw'],*c['g'].ravel()])+'\n' for c in canonical)
  oldvals=run([old],'old_canonical',input=payload).stdout.splitlines()
  newvals=run([out/'double_q27_O3_off'],'new_canonical',input=payload).stdout.splitlines()
  for c,before,after in zip(canonical,oldvals,newvals):
   bn,bw=map(float,before.split());an,aw=map(float,after.split())
   counterexamples.append({'case':c['case'],'old_nu_inferred_from_omega':bn,'old_omega':bw,'new_nu_direct':an,'new_omega':aw,'reference_nu':str(oracle(c)['nu'])})
 runtime=[]
 if a.runtime:
  mf=['mpic++',*flags,'-O2','-DNDEBUG','-DPARALLEL_MODE_MPI','-DPLATFORM_CPU_SIMD','-mavx2'];objects=[]
  for i,name in enumerate(['communication/mpiManager','communication/ompManager','core/olbInit','core/expr','io/ostreamManager','tinyxml2']):
   src=root/('external/tinyxml2/tinyxml2.cpp' if name=='tinyxml2' else 'src/'+name+'.cpp');obj=out/f'support{i}.o';objects.append(obj)
   run([*mf,'-c',src,'-o',obj],f'support{i}')
  for i,src in enumerate(logging_sources):
   obj=out/f'logging{i}.o';objects.append(obj);run([*mf,'-c',src,'-o',obj],f'logging{i}')
  binary=out/'runtime';run([*mf,HERE/'runtime.cpp',*objects,'-Wl,--gc-sections','-lz','-o',binary],'runtime_compile')
  discovery=out/'field_discovery';run([*mf,HERE/'field_discovery.cpp',*objects,'-Wl,--gc-sections','-lz','-o',discovery],'discovery_compile')
  d=run(['mpiexec','-n','1',discovery],'field_discovery',60)
  dd=[json.loads(x.split(' ',1)[1]) for x in d.stdout.splitlines() if x.startswith('INTROSPECTION_RESULT ')]
  assert len(dd)==2 and all(x['discovered'] and x['automatically_allocated'] for x in dd)
  for ranks,q,forced,platform,scenario in itertools.product([1,2,4],[19,27],[0,1],['sisd','simd'],['supplied','periodic','wall']):
   label=f'n{ranks}_q{q}_f{forced}_{platform}_{scenario}'
   r=run(['mpiexec','-n',ranks,binary,q,forced,platform,scenario,4],label,90)
   rr=[json.loads(x.split(' ',1)[1]) for x in r.stdout.splitlines() if x.startswith('RUNTIME_RESULT ')]
   assert len(rr)==1 and rr[0]['pass'],(label,rr)
   runtime.append({'case':label,**rr[0]})
  print(f'{len(runtime)} runtime cases PASS',flush=True)
 summary={'passed':True,'mathematics':results,'runtime':runtime,'non_wale_output_sha256':regress,'counterexamples':counterexamples,
   'production_header_sha256':hashlib.sha256((root/'src/dynamics/collisionLES.h').read_bytes()).hexdigest(),
   'commands':commands,'limitations':'No GPU/packed WALE or universal finite-range claim; see README.'}
 (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
 print('PASS: '+str(out/'summary.json'))
if __name__=='__main__':main()
