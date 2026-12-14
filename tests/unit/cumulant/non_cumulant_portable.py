#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-or-later
"""Standard Dynamics, optional coherent before include tree, and rank splits."""
import argparse,csv,json,math,os,subprocess
from pathlib import Path
import build_portable as build

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--before-include',type=Path);p.add_argument('--mpi',action='store_true');a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True);objects=build.support(build.ROOT,a.output,mpi=a.mpi);binaries={}
    for version in ('before','after') if a.before_include else ('after',):
        binary=a.output/version;build.binary(build.HERE/'non_cumulant_regression.cpp',binary,build.ROOT,objects,mpi=a.mpi,overlays=[a.before_include] if version=='before' else []);binaries[version]=binary
    cases=[]
    for model in ('BGK','ForcedBGK','RLB','MRT','SmagorinskyBGK'):
        for flow in (0,1):
            baseline=None
            for version,binary in binaries.items():
                for blocks,ranks in ([(1,1),(4,1),(4,2)] if a.mpi else [(1,1),(4,1)]):
                    name=f'{model}_{flow}_{version}_b{blocks}_r{ranks}';prefix=a.output/name
                    cmd=[str(binary),model,str(prefix),str(blocks),str(flow)]
                    if ranks>1:cmd=['mpiexec','-n',str(ranks),*cmd]
                    result=subprocess.run(cmd,capture_output=True,text=True,env={**os.environ,'OMP_NUM_THREADS':'1'},timeout=90)
                    (a.output/(name+'.log')).write_text(result.stdout+result.stderr);assert result.returncode==0,result.stderr
                    values=[]
                    for rank in range(ranks):
                        with Path(str(prefix)+f'.rank{rank}.csv').open() as f:values +=[list(map(float,row)) for row in csv.reader(f)]
                    values.sort(key=lambda r:r[:3]);assert len(values)==1024 and all(len(r)==22 and all(map(math.isfinite,r)) for r in values)
                    if baseline is None:baseline=values
                    assert values==baseline,(model,flow,version,blocks,ranks)
                    cases.append(dict(model=model,flow=flow,version=version,blocks=blocks,ranks=ranks,max_population_difference=0))
        print(model,'non-cumulant bitwise regression passed',flush=True)
    (a.output/'summary.json').write_text(json.dumps(dict(passed=True,cases=cases),indent=2)+'\n')

if __name__=='__main__':main()
