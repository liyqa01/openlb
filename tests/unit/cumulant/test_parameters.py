#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-or-later
"""Initial/update parameter validation through normal OpenLB APIs, including Release."""
import argparse,csv,hashlib,json,math,os,subprocess,sys
from decimal import Decimal as D,localcontext
from pathlib import Path
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
from build_portable import flags
CORE_FLAGS=flags(ROOT)
MODELS=('K15','K17','K17L','KF3','KF3L')

def build(config,out):
    folder=out/config;folder.mkdir(parents=True,exist_ok=True)
    compiler='mpic++' if config=='mpi' else 'g++'
    flags=[*CORE_FLAGS,'-DFEATURE_HIDE_LOGO']
    flags+=['-O0','-g','-fsanitize=undefined','-fno-sanitize-recover=all'] if config=='debug' else ['-O3','-DNDEBUG']
    if config=='mpi':flags+=['-DPARALLEL_MODE_MPI']
    if config=='openmp':flags+=['-fopenmp','-DPARALLEL_MODE_OMP']
    commands=[];objects=[]
    with (folder/'build.log').open('w') as log:
        extra=tuple(str(p.relative_to(ROOT/'src')).removesuffix('.cpp') for p in sorted((ROOT/'src/utilities/log').glob('*.cpp')))
        for i,name in enumerate(('communication/mpiManager','communication/ompManager','core/olbInit','core/expr','io/ostreamManager','tinyxml2',*extra)):
            src=ROOT/('external/tinyxml2/tinyxml2.cpp' if name=='tinyxml2' else 'src/'+name+'.cpp');obj=folder/f'support_{i}.o'
            cmd=[compiler,*flags,'-c',str(src),'-o',str(obj)];commands.append(cmd);subprocess.run(cmd,stdout=log,stderr=log,check=True);objects.append(str(obj))
        binary=folder/'probe';cmd=[compiler,*flags,str(HERE/'parameter_validation.cpp'),*objects,'-lz','-pthread','-o',str(binary)]
        commands.append(cmd);subprocess.run(cmd,stdout=log,stderr=log,check=True)
    (folder/'build.json').write_text(json.dumps({'commands':commands,'binary_sha256':hashlib.sha256(binary.read_bytes()).hexdigest()},indent=2)+'\n')
    return binary

def independent_conditions(w1,w2):
    with localcontext() as ctx:
        ctx.prec=70;a,b=map(D.from_float,(w1,w2));s,t=(2-a)/(2*a),(2-b)/(2*b);h=D('1e-30')
        def coeff(x,y):return (-2*(y*y-3*x*y-x*x)/((y-x)*(4*y-x)),2*(y*y+16*x*y+x*x)/(3*(y-x)*(4*y-x)))
        f=coeff(s,t);sig=[];omg=[]
        for k in range(2):
            ds=(coeff(s*(1+h),t)[k]-coeff(s*(1-h),t)[k])/(2*h)
            dt=(coeff(s,t*(1+h))[k]-coeff(s,t*(1-h))[k])/(2*h)
            sig.append((abs(ds)+abs(dt))/max(D(1),abs(f[k])))
            def wcoeff(x,y):return coeff((2-x)/(2*x),(2-y)/(2*y))[k]
            da=(wcoeff(a*(1+h),b)-wcoeff(a*(1-h),b))/(2*h)
            db=(wcoeff(a,b*(1+h))-wcoeff(a,b*(1-h)))/(2*h)
            omg.append((abs(da)+abs(db))/max(D(1),abs(f[k])))
        return sig+omg

def k15_exemptions(binary,folder):
    cases=[]
    for name,w1,w2 in [('equal_rates',1.,1.),('K17_second_pole',2/3,4/3),('K17_omega4_range',1.5,1.)]:
        cmd=[str(binary),'--model','K15','--w1',repr(w1),'--w2',repr(w2)]
        result=subprocess.run(cmd,capture_output=True,text=True,timeout=60,env={**os.environ,'OMP_NUM_THREADS':'1','OLB_NUM_THREADS':'1'})
        log=folder/('K15_exemption_'+name+'.log');log.write_text(result.stdout+result.stderr)
        assert result.returncode==0 and 'API_PASS K15' in result.stdout,(cmd,result.stderr)
        cases.append({'name':name,'command':cmd,'returncode':0,'log':str(log)})
    (folder/'k15_exemptions.json').write_text(json.dumps({'passed':True,'cases':cases},indent=2)+'\n')
    return cases

def run(binary,config,out):
    folder=out/config;records=[];sequence=0
    env={**os.environ,'OMP_NUM_THREADS':'1','OLB_NUM_THREADS':'1'}
    def case(model,name,expected=0,needle='',ranks=1,**args):
        nonlocal sequence
        cfg={'model':model,**args};cmd=[str(binary)]
        for k,v in cfg.items():cmd+=['--'+k,str(v)]
        if ranks>1:cmd=['mpiexec','--bind-to','core','--map-by','core','-n',str(ranks),*cmd]
        try:result=subprocess.run(cmd,capture_output=True,text=True,env=env,timeout=60)
        except subprocess.TimeoutExpired as error:
            # Preserve a stalled launch and retry once; do not discard a case.
            (folder/f'{sequence:04d}_{model}_{name}_timeout.json').write_text(json.dumps({'command':cmd,'timeout_seconds':60,'stdout':str(error.stdout),'stderr':str(error.stderr)},indent=2)+'\n')
            result=subprocess.run(cmd,capture_output=True,text=True,env=env,timeout=120)
        text=result.stdout+result.stderr
        log=folder/f'{sequence:04d}_{model}_{name}.log';log.write_text(text);sequence+=1
        if expected==0:assert result.returncode==0,(cfg,result.returncode,text[-2000:])
        else:
            fatal=ranks>1 and 'FATAL:' in text and '[ParameterValidation rank=' in text
            assert result.returncode>0 and ('PARAMETER_ERROR' in text or fatal) and needle in text,(cfg,result.returncode,text[-2000:])
            assert 'Floating point exception' not in text and 'SIGFPE' not in text
            if args.get('mode','api')=='api' and not fatal:assert 'cells_unchanged=1' in text,(cfg,text)
        records.append({'model':model,'name':name,'expected':'accept' if expected==0 else 'error','returncode':result.returncode,
                        'ranks':ranks,'parameters':cfg,'command':cmd,'log':str(log)})
        return text
    for model in MODELS:
        text=case(model,'cache',mode='cache');assert 'evaluations=2 rejected=2' in text
        for path in ('super','dynamics','block','abstract','raw'):
            case(model,'valid_'+path,path=path)
            case(model,'update_'+path,path=path,update=1,w1=1.73,w2=.93)
            case(model,'invalid_initial_'+path,expected=2,needle='omega1' if path!='super' else '',path=path,w1=2)
            case(model,'invalid_update_'+path,expected=2,needle='omega1' if path!='super' else '',path=path,update=1,w1=2)
        case(model,'block_direct_invalid',expected=2,needle='omega1',path='raw',w1=2,update=1,block_only=1)
        case(model,'super_collide_invalid',expected=2,needle='omega1',path='raw',w1=2,update=1,collide_only=1)
        case(model,'last_block_invalid',expected=2,needle='omega1',path='block',w1=2,blocks=4,last_block=1)
        case(model,'fixed_bulk',fixed_bulk=1,w1=1.9,l3=0,l4=-1,l5='nan') if not model.endswith('L') else case(model,'fixed_bulk',fixed_bulk=1,w1=1.9)
        case(model,'unused_cumulant',replace_bgk=1,w1=2)
        case(model,'introspection_disabled_valid',no_introspection=1)
        case(model,'introspection_disabled_invalid',expected=2,needle='omega1',no_introspection=1,path='dynamics',w1=2)
        for which in ('w1','w2'):
            for value in (0,2,-1,'nan','inf'):
                case(model,'invalid_'+which+'_'+str(value),expected=2,needle='finite' if value in ('nan','inf') else which.replace('w','omega'),mode='diagnose',**{which:value})
                case(model,'api_'+which+'_'+str(value),expected=2,path='dynamics',**{which:value})
                text=case(model,'super_'+which+'_'+str(value),expected=2,path='super',**{which:value})
                phase='initialize' if which=='w1' and value in (2,'inf') else 'setting'
                assert 'phase='+phase in text,(model,which,value,text)
        regular=[(1.9,1.),(1.76,1.),(2-1e-8,2-1e-5),(2-1e-12,2-1e-9),
                 (math.nextafter(2.,0.),1.),(2-1e-12,2-1.25e-12),(.5,1.9)]
        if model=='K15':regular += [(1.,1.),(1.5,1.),(2/3,4/3)]
        for i,(w1,w2) in enumerate(regular):
            text=case(model,'valid_diag_'+str(i),mode='diagnose',w1=w1,w2=w2,l3=.01,l4=.02,l5=.03)
            diag=list(map(float,next(s for s in text.splitlines() if s.startswith('DIAG ')).split()[1:]))
            assert diag[-1]==0,(model,w1,w2,diag)
        case(model,'near_two_api',w1=2-1e-12,w2=2-1e-9)
        if model!='K15':
            for name,w1,w2 in [('equal',1.9,1.9),('rounded_pole',2/3,4/3),('omega4_range',1.5,1.),('omega4_endpoint',1.75,1.)]:
                case(model,name,expected=2,mode='diagnose',w1=w1,w2=w2,needle='denominator' if name=='rounded_pole' else 'omega4' if name.startswith('omega4') else 'mathematical pole')
                case(model,'api_'+name,expected=2,path='dynamics',w1=w1,w2=w2)
            for i,(w1,w2) in enumerate([(1.9,math.nextafter(1.9,0.)),(1.8,math.nextafter(8*1.8/(2+3*1.8),0.))]):
                text=case(model,'warning_'+str(i),mode='diagnose',w1=w1,w2=w2)
                diag=list(map(float,next(s for s in text.splitlines() if s.startswith('DIAG ')).split()[1:]));assert diag[-1]==1
                ref=independent_conditions(w1,w2)
                for got,target in zip(diag[9:13],ref):assert abs(D.from_float(got)-target)/max(D(1),abs(target))<D('1e-12'),(model,i,got,target)
            text=case(model,'warning_api',w1=1.9,w2=math.nextafter(1.9,0.),steps=0,explicit=1)
            assert text.count('WARNING')==1,text
        if model.endswith('L'):
            for limit in ('l3','l4','l5'):
                for value in (0,-1,'nan','inf'):
                    case(model,limit+str(value),expected=2,needle=limit.replace('l','lambda'),mode='diagnose',**{limit:value})
                    case(model,'api_'+limit+str(value),expected=2,path='dynamics',update=1,**{limit:value})
                    text=case(model,'super_'+limit+str(value),expected=2,path='super',update=1,**{limit:value})
                    assert 'phase=update_set' in text,text
            for name,args in [('overflow',dict(rho=1e300,l3=1e100)),('underflow',dict(rho=1e-200,l3=1e-200)),('sum_overflow',dict(rho=1.,l3=1e308,bound=1e308))]:
                case(model,'density_'+name,expected=2,needle='not representable',mode='diagnose',density=1,**args)
            case(model,'density_valid',mode='diagnose',density=1,rho=1.03,l3=.01,l4=.02,l5=.03)
        if model.startswith('KF3'):
            case(model,'direct_prepare_invalid',expected=2,needle='omega1',path='raw',w1=2,update=1,prepare=1)
        if config=='mpi':
            case(model,'mpi_update',ranks=2,blocks=4,update=1,w1=1.73,w2=.93)
            case(model,'mpi_rank_local_error',expected=2,ranks=2,blocks=4,path='raw',update=1,w1=2,rank_bad=1)
            if model!='K15':
                text=case(model,'mpi_rank_local_warning',ranks=2,blocks=4,rank_bad=1,
                          w1=1.9,w2=math.nextafter(1.9,0.),steps=0)
                assert 'CumulantParameters rank=1] WARNING' in text,text
        print(config,model,'input/API checks passed',flush=True)
    (folder/'cases.json').write_text(json.dumps(records,indent=2)+'\n')
    result={'passed':True,'configuration':config,'cases':len(records),'accepted':sum(r['expected']=='accept' for r in records),
            'rejected':sum(r['expected']=='error' for r in records),'binary_sha256':hashlib.sha256(binary.read_bytes()).hexdigest()}
    (folder/'summary.json').write_text(json.dumps(result,indent=2)+'\n');print(result,flush=True)
    k15_exemptions(binary,folder)
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--configuration',choices=('debug','release','openmp','mpi','all'),default='all');p.add_argument('--skip-build',action='store_true');p.add_argument('--exemptions-only',action='store_true');a=p.parse_args()
    out=a.output.resolve();out.mkdir(parents=True,exist_ok=True);results=[]
    for cfg in (('debug','release','openmp') if a.configuration=='all' else (a.configuration,)):
        if a.exemptions_only:
            k15_exemptions(out/cfg/'probe',out/cfg);continue
        binary=out/cfg/'probe' if a.skip_build else build(cfg,out);results.append(run(binary,cfg,out))
    if not a.exemptions_only:(out/('summary_mpi.json' if a.configuration=='mpi' else 'summary.json')).write_text(json.dumps({'passed':True,'results':results},indent=2)+'\n')
