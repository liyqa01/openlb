#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-or-later
"""Standalone bounded Smagorinsky verification; no Cumulant extension required."""
import argparse,hashlib,json,os,subprocess,sys,time
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
ENV={**os.environ,'PYTHONDONTWRITEBYTECODE':'1','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'}
def main():
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--before-root',type=Path);a=p.parse_args();out=a.output.resolve();out.mkdir(parents=True,exist_ok=False);commands=[]
 def run(cmd,label,timeout=240):
  cmd=list(map(str,cmd));commands.append(cmd)
  with(out/(label+'.log')).open('w')as log:subprocess.run(cmd,stdout=log,stderr=log,env=ENV,check=True,timeout=timeout,cwd=out)
 def flags(root):return ['-std=c++20','-O3','-pthread','-DPLATFORM_CPU_SISD','-DDEFAULT_FLOATING_POINT_TYPE=double','-DFEATURE_HIDE_LOGO','-DOLB_VERSION="smagorinsky-independent"','-I'+str(root/'src'),'-I'+str(root/'external/tinyxml2'),'-ffunction-sections','-fdata-sections']
 baseline=None
 if a.before_root:
  before=a.before_root.resolve();baseline=out/'before_probe';run(['g++',*flags(before),HERE/'smagorinsky_probe.cpp',before/'src/io/ostreamManager.cpp',before/'src/communication/mpiManager.cpp',*sorted((before/'src/utilities/log').glob('*.cpp')),'-Wl,--gc-sections','-o',baseline],'compile_before')
 cmd=[sys.executable,HERE/'smagorinsky_audit.py','--output',out/'mathematics','--cse']
 if baseline:cmd+=['--before',baseline]
 run(cmd,'independent_mathematics',600)
 control={}
 for version,root in [('after',ROOT)]+([('before',a.before_root.resolve())]if baseline else []):
  binary=out/('control_'+version);run(['g++',*flags(root),HERE/'non_smagorinsky_regression.cpp',root/'src/io/ostreamManager.cpp',root/'src/communication/mpiManager.cpp',*sorted((root/'src/utilities/log').glob('*.cpp')),'-Wl,--gc-sections','-o',binary],'control_compile_'+version);run([binary],'control_'+version,30);control[version]=(out/('control_'+version+'.log')).read_bytes()
 if baseline:assert control['before']==control['after'],'unexpected non-forced-Smagorinsky change'
 support=[];mf=[*flags(ROOT),'-O2','-DNDEBUG','-DPARALLEL_MODE_MPI']
 sources=[ROOT/('external/tinyxml2/tinyxml2.cpp'if name=='tinyxml2'else 'src/'+name+'.cpp')for name in ['communication/mpiManager','communication/ompManager','core/olbInit','core/expr','io/ostreamManager','tinyxml2']]+sorted((ROOT/'src/utilities/log').glob('*.cpp'))
 for i,source in enumerate(sources):
  obj=out/f'support_{i}.o';run(['mpic++',*mf,'-c',source,'-o',obj],f'support_{i}');support.append(obj)
 binary=out/'runtime';run(['mpic++',*mf,HERE/'smagorinsky_runtime.cpp',*support,'-Wl,--gc-sections','-lz','-o',binary],'runtime_compile')
 for rank in [1,2,4]:run(['mpiexec','-n',rank,binary],f'runtime_n{rank}',20)
 summary=dict(mathematical_rows=4800,mpi_ranks=[1,2,4],steps_per_runtime_case=12,runtime_grid=[8,8,8],non_target_states=len(control['after'].splitlines()),non_target_bit_exact=True if baseline else None,commands=commands,sources_sha256={str(q.relative_to(ROOT)):hashlib.sha256(q.read_bytes()).hexdigest()for q in [ROOT/'src/dynamics/collisionLES.h',ROOT/'src/dynamics/smagorinskyBGKdynamics.h',*HERE.glob('smagorinsky_*.cpp'),HERE/'non_smagorinsky_regression.cpp']})
 (out/'verification_summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps({k:v for k,v in summary.items()if k!='commands'and k!='sources_sha256'}),flush=True)
if __name__=='__main__':main()
