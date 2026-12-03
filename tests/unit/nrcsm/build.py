#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-or-later
"""Isolated CPU_SISD/MPI test/example build; never edits config.mk."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    flags=['-std=c++20','-O2','-DNDEBUG','-pthread','-DPARALLEL_MODE_MPI',
        '-DPLATFORM_CPU_SISD','-DDEFAULT_FLOATING_POINT_TYPE=double','-DFEATURE_HIDE_LOGO',
        '-DOLB_VERSION="nrcsm-verification"','-I'+str(ROOT/'src'),
        '-I'+str(ROOT/'external/tinyxml2'),'-ffunction-sections','-fdata-sections']
    commands=[];objects=[]
    sources=[ROOT/('external/tinyxml2/tinyxml2.cpp'if x=='tinyxml2'else 'src/'+x+'.cpp')
        for x in ['communication/mpiManager','communication/ompManager','core/olbInit',
                  'core/expr','io/ostreamManager','tinyxml2']]
    sources+=sorted((ROOT/'src/utilities/log').glob('*.cpp'))
    inputs=[ROOT/'src/dynamics'/x for x in ['sgsNrcsm.h','nrcsmDynamics.h',
        'nrcsmPostProcessor3D.h','velocityGradientPostProcessor3D.h']]
    inputs+=list(HERE.glob('*.cpp'))+[ROOT/'examples/turbulence/nrcsm3d/nrcsm3d.cpp']
    hashes={str(x):hashlib.sha256(x.read_bytes()).hexdigest()for x in inputs}
    def run(command,name):
        command=list(map(str,command));commands.append(command)
        with(out/(name+'.log')).open('w')as log:
            subprocess.run(command,stdout=log,stderr=log,check=True,timeout=300,
                env=os.environ|{'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'})
    for i,source in enumerate(sources):
        obj=out/f'support_{i}.o';run(['mpic++',*flags,'-c',source,'-o',obj],f'support_{i}');objects.append(obj)
    targets=['runtime','field_discovery','contracts','example','profile',
             'invalid_parameters','non_nrcsm_before','non_nrcsm_after']
    for name in targets:
        source=(ROOT/'examples/turbulence/nrcsm3d/nrcsm3d.cpp'if name=='example'
                else HERE/('non_nrcsm.cpp'if name.startswith('non_nrcsm_')else name+'.cpp'))
        extra=['-UNDEBUG']if name=='contracts'else []
        if name=='non_nrcsm_after':extra+=['-DNRCSM_LOADED']
        run(['mpic++',*flags,*extra,source,*objects,'-Wl,--gc-sections','-lz','-o',out/name],name+'_compile')
        print(name+' build PASS',flush=True)
    assert all(hashlib.sha256(Path(x).read_bytes()).hexdigest()==h for x,h in hashes.items())
    (out/'manifest.json').write_text(json.dumps(dict(commands=commands,sources_sha256=hashes,
        binaries_sha256={x:hashlib.sha256((out/x).read_bytes()).hexdigest()
                         for x in targets}),indent=2))


if __name__=='__main__':main()
