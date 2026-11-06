#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-or-later
"""Short analytic checks plus real 1/2/4-rank population comparisons."""
import argparse,csv,json,math,os,subprocess
from pathlib import Path

MODELS=[('K15','none'),('K17','none'),('K17L','soft'),('KF3','none'),('KF3L','soft'),('K17','gr'),('KF3','gr')]
ENV={**os.environ,'OMP_NUM_THREADS':'1'}
def records(file):
    with file.open() as f:return list(csv.DictReader(f))
def main():
    p=argparse.ArgumentParser();p.add_argument('--binary',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--mpi',action='store_true');a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True);cases=[];comparisons=[]
    def run(model,reg,flow,ranks=1):
        name=f'{model}_{reg}_{flow}_r{ranks}';file=a.output/(name+'.csv');prefix=a.output/(name+'_final')
        command=[str(a.binary),'--model',model,'--regularization',reg,'--flow',flow,'--n','16','--steps','40','--blocks','4' if a.mpi else '1','--output',str(file),'--dump-prefix',str(prefix)]
        if ranks>1:command=['mpiexec','-n',str(ranks),*command]
        result=subprocess.run(command,capture_output=True,text=True,env=ENV,timeout=120)
        (a.output/(name+'.log')).write_text(result.stdout+result.stderr);assert result.returncode==0,(command,result.stderr)
        rows=records(file);h={k:[float(r[k]) for r in rows] for k in rows[0]}
        assert len(rows)==41 and all(math.isfinite(x) for values in h.values() for x in values)
        mass=max(abs(x-h['mass'][0]) for x in h['mass']);momentum=max(abs(x-h[k][0]) for k in ('px','py','pz') for x in h[k]);assert max(mass,momentum)<2e-12
        de=max(abs(x-h['energy'][0]) for x in h['energy'])
        if flow in ('rest','uniform'):assert de<1e-13
        nu=None
        if flow=='shear':
            # Product equilibrium lacks the CE stress. Fit a late decay slope
            # rather than dividing the startup amplitude offset by elapsed time.
            x=h['step'][20:];y=[math.log(math.hypot(s,c)) for s,c in zip(h['sine'][20:],h['cosine'][20:])]
            xm=sum(x)/len(x);ym=sum(y)/len(y);slope=sum((xx-xm)*(yy-ym) for xx,yy in zip(x,y))/sum((xx-xm)**2 for xx in x)
            nu=-slope/(2*math.pi/16)**2;assert abs(nu/.02-1)<.035,(model,reg,nu)
        H=max(h['H_max'])
        if model.startswith('KF3') and flow=='tgv':assert H>1e-10
        values={}
        for f in a.output.glob(prefix.name+'.rank*.csv'):
            with f.open() as handle:
                for r in csv.reader(handle):
                    point=tuple(map(float,r[:3]));assert point not in values;values[point]=list(map(float,r[3:]))
        assert len(values)==16**3
        cases.append(dict(model=model,regularization=reg,flow=flow,ranks=ranks,mass_drift=mass,momentum_drift=momentum,energy_change=de,nu_late_decay_fit=nu,H_max=H,command=command))
        return values
    for model,reg in MODELS:
        for flow in ('rest','uniform','shear','tgv'):
            baseline=run(model,reg,flow)
            if a.mpi and flow in ('uniform','tgv'):
                for ranks in (2,4):
                    other=run(model,reg,flow,ranks)
                    error=max(abs(x-y) for point in baseline for x,y in zip(baseline[point],other[point]));assert error<3e-14
                    comparisons.append(dict(model=model,regularization=reg,flow=flow,ranks=ranks,max_population_difference=error))
    invalid=[['--model','K15','--regularization','gr'],['--model','K17L','--regularization','gr'],['--model','K17L','--lambda','0'],['--model','K17','--regularization','gr','--gr-coefficient','-1'],['--nu','nan'],['--n','bad'],['--nu','.03']]
    for i,opts in enumerate(invalid):
        result=subprocess.run([str(a.binary),*opts],capture_output=True,text=True,env=ENV,timeout=60)
        assert result.returncode>0 and 'cumulant3d:' in result.stderr
        (a.output/f'invalid_{i}.log').write_text(result.stdout+result.stderr)
    (a.output/'summary.json').write_text(json.dumps(dict(passed=True,cases=cases,MPI_comparisons=comparisons,invalid_cases=len(invalid),scope='short N16/40-step verification; late-window shear slope, no long CFD'),indent=2)+'\n')
    print('EXAMPLE PASS',len(cases),'short cases;',len(comparisons),'MPI comparisons')

if __name__=='__main__':main()
