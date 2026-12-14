#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-or-later
"""Alternating warmed-up short arithmetic timings; starts no CFD solver."""
import argparse,csv,hashlib,io,json,os,statistics,subprocess
from pathlib import Path

def main():
    p=argparse.ArgumentParser();p.add_argument('--before',type=Path,required=True);p.add_argument('--after',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--pairs',type=int,default=7);p.add_argument('--iterations',type=int,default=64);a=p.parse_args()
    compilers=[]
    for proc in Path('/proc').iterdir():
        try:
            if proc.name.isdigit() and (proc/'comm').read_text().strip() in ('cc1plus','g++','clang++'):compilers.append(proc.name)
        except (FileNotFoundError,PermissionError,ProcessLookupError):pass
    if compilers:raise RuntimeError('Compiler processes are active; time after builds finish: '+','.join(compilers))
    a.output.mkdir(parents=True,exist_ok=False);rows=[]
    for pair in range(a.pairs):
        for version in ('before','after') if pair%2==0 else ('after','before'):
            binary=getattr(a,version);result=subprocess.run([str(binary),str(a.iterations)],capture_output=True,text=True,check=True,env={**os.environ,'OMP_NUM_THREADS':'1'})
            (a.output/f'{pair}_{version}.csv').write_text(result.stdout)
            rows += [dict(pair=pair,version=version,**r) for r in csv.DictReader(io.StringIO(result.stdout))]
    summary=[]
    for model,stage in sorted({(r['model'],r['stage']) for r in rows}):
        def values(version):return [float(r['ns_per_cell']) for r in rows if (r['model'],r['stage'],r['version'])==(model,stage,version)]
        before,after=values('before'),values('after');ratios=[y/x for x,y in zip(before,after)]
        summary.append(dict(model=model,stage=stage,before_median_ns=statistics.median(before),after_median_ns=statistics.median(after),ratio=statistics.median(after)/statistics.median(before),paired_ratio_median=statistics.median(ratios),before_range=[min(before),max(before)],after_range=[min(after),max(after)]))
    with (a.output/'timings.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    (a.output/'summary.json').write_text(json.dumps(dict(passed=True,pairs=a.pairs,iterations=a.iterations,results=summary,
        binaries={k:hashlib.sha256(getattr(a,k).read_bytes()).hexdigest() for k in ('before','after')},
        cpu=Path('/proc/cpuinfo').read_text(),affinity=sorted(os.sched_getaffinity(0)),load_average=os.getloadavg(),
        interpretation='arithmetic microbenchmarks; q/H not additive; no MPI communication timing; overlapping ranges do not establish superiority'),indent=2)+'\n')
    print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
