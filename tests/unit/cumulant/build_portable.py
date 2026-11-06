#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-or-later
"""Small isolated CPU builds, without modifying config.mk or old binaries."""
import argparse,hashlib,json,os,subprocess
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
ENV={**os.environ,'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'}
SUPPORT=('communication/mpiManager','communication/ompManager','core/olbInit','core/expr','io/ostreamManager')

def flags(root,overlays=(),mpi=False):
    return ['-std=c++20','-pthread','-DPLATFORM_CPU_SISD','-DDEFAULT_FLOATING_POINT_TYPE=double',
            '-DFEATURE_HIDE_LOGO','-DOLB_VERSION="cumulant-verification"',
            *(['-DPARALLEL_MODE_MPI'] if mpi else []),
            *['-I'+str(p) for p in overlays],'-I'+str(root/'src'),'-I'+str(root/'external/tinyxml2')]

def run(args,log):
    with Path(log).open('w') as f:subprocess.run(list(map(str,args)),check=True,stdout=f,stderr=f,env=ENV)

def support(root,out,mpi=False,overlays=()):
    out.mkdir(parents=True,exist_ok=True);compiler='mpic++' if mpi else 'g++';objects=[]
    extra=tuple(str(p.relative_to(root/'src')).removesuffix('.cpp') for p in sorted((root/'src/utilities/log').glob('*.cpp')))
    for index,name in enumerate((*SUPPORT,'tinyxml2',*extra)):
        source=root/('external/tinyxml2/tinyxml2.cpp' if name=='tinyxml2' else 'src/'+name+'.cpp')
        obj=out/f'support_{index}.o';run([compiler,*flags(root,overlays,mpi),'-O2','-c',source,'-o',obj],out/f'support_{index}.log');objects.append(obj)
    return objects

def binary(source,target,root,objects,optimization='-O3',mpi=False,overlays=(),defines=()):
    args=['mpic++' if mpi else 'g++',*flags(root,overlays,mpi),optimization,
          *(['-DNDEBUG'] if optimization=='-O3' else []),*defines,source,*objects,'-lz','-o',target]
    run(args,str(target)+'.compile.log')
    return args

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=ROOT);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--mpi',action='store_true');p.add_argument('--before-include',type=Path);p.add_argument('--target',choices=('models','example','all'),default='models');a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True);overlays=[a.before_include] if a.before_include else []
    objects=support(a.root,a.output,a.mpi,overlays);commands=[]
    if a.target in ('models','all'):
        for opt,label in [('-O0','debug'),('-O3','optimized')]:
            for model in ('K15','K17','K17L','KF3','KF3L'):
                commands.append(binary(HERE/'probe.cpp',a.output/f'probe_{model}_{label}',a.root,objects,opt,a.mpi,overlays,['-DCUM_MODEL='+model]))
            commands.append(binary(HERE/'gr_probe.cpp',a.output/f'gr_probe_{label}',a.root,objects,opt,a.mpi,overlays))
        commands.append(binary(HERE/'legacy_probe.cpp',a.output/'legacy_probe',a.root,objects,mpi=a.mpi,overlays=overlays))
        commands.append(binary(HERE/'default_collision.cpp',a.output/'default_collision',a.root,objects,mpi=a.mpi,overlays=overlays))
        odr=['g++','-std=c++20','-Dany_platform=','-Dplatform_constant=',
             '-I'+str(a.root/'src'),HERE/'descriptor_odr_a.cpp',HERE/'descriptor_odr_b.cpp',
             '-o',a.output/'descriptor_odr']
        run(odr,a.output/'descriptor_odr.compile.log');commands.append(odr)
    if a.target in ('example','all'):
        commands.append(binary(ROOT/'examples/turbulence/cumulant3d/cumulant3d.cpp',a.output/'cumulant3d',a.root,objects,mpi=a.mpi,overlays=overlays))
    (a.output/'build.json').write_text(json.dumps(dict(commands=[[str(v) for v in c] for c in commands],compiler=subprocess.check_output(['g++','--version'],text=True).splitlines()[0]),indent=2)+'\n')

if __name__=='__main__':main()
