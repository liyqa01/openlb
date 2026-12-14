#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-or-later
"""Small stencil and actual SuperLattice tests; no flow grid-convergence study."""
import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import subprocess
import sys

sys.dont_write_bytecode = True
import build_portable as local
import reference as ref
from verify import pack
VELOCITIES=[(x,y,z) for z in (-1,0,1) for y in (-1,0,1) for x in (-1,0,1)]
MODELS=("K15","K17","K17L","KF3","KF3L","K17GR","KF3GR")

HERE, ROOT = local.HERE, local.ROOT
BUILD = HERE / 'build'


def build(configuration, output):
    mpi = configuration == 'mpi'
    compiler = 'mpic++' if mpi else 'g++'
    flags = [*local.flags(ROOT), '-DFEATURE_HIDE_LOGO']
    if mpi:
        flags += ['-DPARALLEL_MODE_MPI']
    if configuration == 'openmp':
        flags += ['-fopenmp', '-DPARALLEL_MODE_OMP']
    optimization = ['-O0', '-g', '-fsanitize=undefined', '-fno-sanitize-recover=all'] if configuration == 'debug' else ['-O3']
    objects = []
    extra=tuple(str(p.relative_to(ROOT/'src')).removesuffix('.cpp') for p in sorted((ROOT/'src/utilities/log').glob('*.cpp')))
    for i, name in enumerate(('communication/mpiManager', 'communication/ompManager', 'core/olbInit',
                              'core/expr', 'io/ostreamManager', 'tinyxml2', *extra)):
        source = ROOT / ('external/tinyxml2/tinyxml2.cpp' if name == 'tinyxml2' else 'src/' + name + '.cpp')
        target = BUILD / f'integration_{configuration}_{i}.o'
        local.run([compiler, *flags, '-O2', '-c', str(source), '-o', str(target)],
                              output / f'support_{i}.log')
        objects.append(str(target))
    target = BUILD / f'integration_{configuration}'
    local.run([compiler, *flags, *optimization, str(HERE / 'integration.cpp'),
                           *objects, '-pthread', '-lz', '-o', str(target)], output / 'compile.log')
    return target


def stencils(binary):
    rows, expected = [], []
    shapes = [(1,[0,1,1,1,0]), (2,[0,0,1,1,1]), (3,[1,1,1,0,0]),
              (4,[0,2,1,1,2]), (5,[2,1,1,2,0]), (6,[0,2,1,2,0]), (0,[0,0,1,1,0])]
    for number, mask in shapes:
        for h in (0.1, 0.05, 0.025):
            def q(x):
                if number == 4: return (x+h/2)*math.exp(x)
                if number == 5: return (x-h/2)*math.exp(x)
                if number == 6: return (x*x-h*h/4)*math.exp(x)
                return math.exp(x)
            exact = 1+h/2 if number == 4 else 1-h/2 if number == 5 else -h*h/4 if number == 6 else 1.0
            rows.append([h,*mask,*(q(i*h) for i in range(-2,3))])
            expected.append((number,h,exact))
    process = subprocess.run([str(binary),'stencil'], input=pack(rows), capture_output=True,text=True,check=True)
    errors = {}
    for line,(number,h,exact) in zip(process.stdout.splitlines(), expected,strict=True):
        value,kind = map(float,line.split())
        assert int(kind) == number,(kind,number)
        if number: errors.setdefault(str(number),[]).append({'h':h,'error':abs(value-exact)})
    for items in errors.values():
        ratios = [items[i]['error']/items[i+1]['error'] for i in (0,1)]
        assert all(3.5 < r < 4.6 for r in ratios),ratios
    return errors


def read_snapshots(prefix):
    data = {}
    for file in prefix.parent.glob(prefix.name+'.rank*.txt'):
        for line in file.read_text().splitlines():
            parts = line.split()
            step,x,y,z,material = map(int,parts[:5])
            key = (step,x,y,z)
            assert key not in data,key
            data[key] = (material,list(map(float,parts[5:])))
    return data


def run_case(binary, output, model, blocks, kind, forced, ranks=1, expect_failure=False, steps=3):
    name = f'{model}_{kind}_f{int(forced)}_b{blocks}_r{ranks}'
    prefix = output / name
    command = [str(binary),model,str(blocks),str(steps),kind,str(int(forced)),str(prefix)]
    if ranks>1: command = ['mpiexec','-n',str(ranks),*command]
    env = {**os.environ,'OMP_NUM_THREADS':'1','OMPI_ALLOW_RUN_AS_ROOT':'1','OMPI_ALLOW_RUN_AS_ROOT_CONFIRM':'1'}
    result = subprocess.run(command,capture_output=True,text=True,timeout=90,env=env)
    (output/(name+'.log')).write_text(result.stdout+result.stderr)
    if expect_failure:
        assert result.returncode != 0 and 'no second-order stencil' in result.stderr,result.stderr
        return None
    assert result.returncode == 0,(command,result.returncode,result.stderr[-4000:])
    data = read_snapshots(prefix)
    nx,ny,nz = 12,3 if kind in ('thin1','unsupported') else 4 if kind=='thin2' else 8,6
    assert len(data) == (steps+1)*nx*ny*nz,(len(data),kind)
    assert all(math.isfinite(v) for _,values in data.values() for v in values)
    return data


def compare(actual, expected):
    assert actual.keys() == expected.keys()
    assert all(actual[k][0] == expected[k][0] for k in actual)
    # Solid-node populations incoming from outside-domain padding have no
    # physical meaning. Compare every fluid population and all fluid q/H fields.
    error = max(abs(a-b) for k in actual if expected[k][0]==1
                for a,b in zip(actual[k][1],expected[k][1]))
    assert error < 3e-14,error
    return error


def validate_fields(data, model, kind, forced):
    periodic = kind in ('periodic','equilibrium')
    ny = 3 if kind=='thin1' else 4 if kind=='thin2' else 8
    shape = (12,ny,6)
    def fetch(step,r):
        if periodic: r=tuple(c%n for c,n in zip(r,shape))
        return data.get((step,*r),(0,[0.0]*33))
    worst_q,worst_h,mass_error,equilibrium_error,momentum_error = 0.0,0.0,0.0,0.0,0.0
    # q/H dumped after a step belong to the PRE-collision populations at step-1.
    # At step 2 both relaxation parameters change; this tests parameter freshness.
    for after in (1,2,3):
        before=after-1
        w1,w2 = (1.9,1.05) if after==1 else (1.73,0.93)
        q = {}
        for (step,x,y,z),(material,values) in data.items():
            if step!=before or material!=1: continue
            rho,u=ref.macros(dict(zip(VELOCITIES,values[:27])))
            if forced: u=[u[0]+1e-5,u[1]-0.5e-5,u[2]+1.5e-5]
            second=[math.fsum(f*(v[d]-u[d])**2 for f,v in zip(values,VELOCITIES))-1/3 for d in range(3)]
            xx,yy,zz=second
            gx=-w1/(2*rho)*(2*xx-yy-zz)-w2/(2*rho)*(xx+yy+zz-(rho-1))
            grad=[gx,gx+1.5*w1/rho*(xx-yy),gx+1.5*w1/rho*(xx-zz)]
            q[(x,y,z)]=[u[d]*grad[d] for d in range(3)]
        for r,flux in q.items():
            values=data[(after,*r)][1]
            if not model.startswith('KF3'):
                assert values[27:]==[7,8,9,11,12,13]
                continue
            worst_q=max(worst_q,max(abs(a-b) for a,b in zip(flux,values[27:30])))
            for d in range(3):
                def sample(offset):
                    coord=list(r);coord[d]+=offset
                    if periodic: coord=[c%n for c,n in zip(coord,shape)]
                    material,_=fetch(before,tuple(coord))
                    return material,q.get(tuple(coord),[0]*3)[d]
                lm,l=sample(-1);rm,rr=sample(1);llm,ll=sample(-2);rrm,rrr=sample(2)
                c=flux[d]
                if lm==1 and rm==1: h=(rr-l)/2
                elif rm==1 and rrm==1: h=(-3*c+4*rr-rrr)/2
                elif lm==1 and llm==1: h=(3*c-4*l+ll)/2
                elif lm==2 and rm==1: h=c+rr/3
                elif rm==2 and lm==1: h=-c-l/3
                elif lm==2 and rm==2: h=0
                else: raise AssertionError(('unsupported reference stencil',r,d))
                worst_h=max(worst_h,abs(values[30+d]-h))
    if periodic:
        initial_mass=math.fsum(math.fsum(v[:27]) for (s,*_),(m,v) in data.items() if s==0)
        def momentum(step):
            return [math.fsum(f*c[d] for (s,*_),(m,v) in data.items() if s==step
                              for f,c in zip(v[:27],VELOCITIES)) for d in range(3)]
        initial_momentum=momentum(0)
        for step in (1,2,3):
            mass=math.fsum(math.fsum(v[:27]) for (s,*_),(m,v) in data.items() if s==step)
            mass_error=max(mass_error,abs(mass/initial_mass-1))
            acceleration=[2e-5,-1e-5,3e-5] if forced else [0]*3
            momentum_error=max(momentum_error,max(abs(p/initial_mass-p0/initial_mass-step*g)
                for p,p0,g in zip(momentum(step),initial_momentum,acceleration)))
            if kind=='equilibrium':
                equilibrium_error=max(equilibrium_error,max(abs(a-b) for (s,x,y,z),(m,v) in data.items() if s==step
                    for a,b in zip(v[:27],data[(0,x,y,z)][1][:27])))
        assert mass_error<2e-13,mass_error
        assert momentum_error<2e-13,momentum_error
        assert equilibrium_error<2e-14,equilibrium_error
    assert worst_q<2e-15 and worst_h<3e-15,(worst_q,worst_h)
    return dict(flux_error=worst_q,derivative_error=worst_h,mass_error=mass_error,
                equilibrium_error=equilibrium_error,momentum_error=momentum_error)


def main():
    global BUILD
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--configuration',choices=('debug','optimized','openmp','mpi'),default='optimized')
    parser.add_argument('--skip-build',action='store_true');parser.add_argument('--build-dir',type=Path)
    args=parser.parse_args()
    output=args.output_dir.resolve();output.mkdir(parents=True,exist_ok=True);BUILD=args.build_dir or output/"build";BUILD.mkdir(parents=True,exist_ok=True)
    binary=BUILD/f'integration_{args.configuration}'
    if not args.skip_build: binary=build(args.configuration,output)
    results=[]
    stencil_results=stencils(binary)
    for model in MODELS:
        for forced in (False,True):
            base=run_case(binary,output,model,1,'periodic',forced)
            metrics=validate_fields(base,model,'periodic',forced)
            for blocks in (2,4):
                split=run_case(binary,output,model,blocks,'periodic',forced)
                metrics['block_'+str(blocks)+'_difference']=compare(split,base)
            if args.configuration=='mpi':
                split=run_case(binary,output,model,4,'periodic',forced,ranks=2)
                metrics['mpi_2_rank_difference']=compare(split,base)
                metrics['mpi_4_rank_difference']=compare(run_case(binary,output,model,4,'periodic',forced,ranks=4),base)
            results.append({'model':model,'kind':'periodic','forced':forced,**metrics})
        eq=run_case(binary,output,model,1,'equilibrium',False)
        results.append({'model':model,'kind':'equilibrium',**validate_fields(eq,model,'equilibrium',False)})
        for forced in (False,True):
            api=run_case(binary,output,model,1,'api_equilibrium',forced)
            force=[2e-5,-1e-5,3e-5] if forced else [0.,0.,0.]
            velocity=[.13,-.07,.04]
            expected=ref.equilibrium(1.03,[u-g/2 for u,g in zip(velocity,force)])
            initial_error=max(abs(values[q]-expected[v]) for key,(_,values) in api.items() if key[0]==0
                              for q,v in enumerate(VELOCITIES))
            momentum_error=0.;fixed_error=0.
            for key,(_,values) in api.items():
                rho,raw=ref.macros(dict(zip(VELOCITIES,values[:27])))
                momentum_error=max(momentum_error,abs(rho-1.03),
                                   *(abs(raw[d]+force[d]/2-velocity[d]-key[0]*force[d]) for d in range(3)))
                if not forced:fixed_error=max(fixed_error,max(abs(values[q]-expected[v]) for q,v in enumerate(VELOCITIES)))
            assert max(initial_error,momentum_error,fixed_error)<3e-14
            metrics={'initial_equilibrium_error':initial_error,'momentum_error':momentum_error,'fixed_point_error':fixed_error if not forced else None}
            metrics['block_4_difference']=compare(run_case(binary,output,model,4,'api_equilibrium',forced),api)
            if args.configuration=='mpi':
                metrics['mpi_2_rank_difference']=compare(run_case(binary,output,model,4,'api_equilibrium',forced,ranks=2),api)
                metrics['mpi_4_rank_difference']=compare(run_case(binary,output,model,4,'api_equilibrium',forced,ranks=4),api)
            results.append({'model':model,'kind':'api_equilibrium','forced':forced,**metrics})
        print(model,'periodic and equilibrium passed',flush=True)
    for model in ('KF3','KF3L','KF3GR'):
        for kind in ('box','thin1','thin2'):
            base=run_case(binary,output,model,1,kind,True,steps=8)
            metrics=validate_fields(base,model,kind,True)
            split=run_case(binary,output,model,4,kind,True,steps=8)
            metrics['block_4_difference']=compare(split,base)
            if args.configuration=='mpi':
                split=run_case(binary,output,model,4,kind,True,ranks=2,steps=8)
                metrics['mpi_2_rank_difference']=compare(split,base)
                metrics['mpi_4_rank_difference']=compare(run_case(binary,output,model,4,kind,True,ranks=4,steps=8),base)
            results.append({'model':model,'kind':kind,'forced':True,**metrics})
        run_case(binary,output,model,1,'unsupported',False,expect_failure=True)
        print(model,'walls, corners, thin channels and unsupported geometry passed',flush=True)
    for model in ('KF3','KF3L','KF3GR'):
        result=subprocess.run([str(binary),model,'1','0','duplicate_setup','0',str(output/(model+'_duplicate'))],capture_output=True,text=True,timeout=60)
        assert result.returncode!=0 and 'already installed' in result.stderr,result.stderr
    summary={'configuration':args.configuration,'passed':True,'created_at_utc':datetime.now(timezone.utc).isoformat(),
             'stencils':stencil_results,
             'cases':results,'OMP_NUM_THREADS':'1'}
    (output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print('PASS',args.configuration,len(results),'scenario groups',flush=True)


if __name__=='__main__': main()
