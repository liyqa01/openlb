#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-or-later
"""Independent GR/rate checks and optional before/after regression.

Build first with build_portable.py. Uses only the Python standard library.
The polynomial reference never imports production collision formulas.
"""
import argparse,itertools,json,math,random,subprocess
from decimal import Decimal,localcontext
from pathlib import Path
import reference as ref

V=[(x,y,z) for z in (-1,0,1) for y in (-1,0,1) for x in (-1,0,1)]
MODELS=('K15','K17','K17L','KF3','KF3L','K17GR','KF3GR')
def pack(rows):return '\n'.join(' '.join(format(float(v),'.17g') for v in row) for row in rows)+'\n'
def main():
    p=argparse.ArgumentParser();p.add_argument('--binary-dir',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--before-gr',type=Path);p.add_argument('--before-probes',type=Path)
    p.add_argument('--legacy-reference',type=Path);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    counts={};errors={};rate_rows=[]
    subprocess.run([str(a.binary_dir/'descriptor_odr')],check=True)
    counts['descriptor_two_translation_units']=1
    default=subprocess.run([str(a.binary_dir/'default_collision')],capture_output=True,text=True,check=True)
    (a.output/'default_collision.csv').write_text(default.stdout)
    counts['default_migration_single_modes']=2
    def check(key,x,y,tol=8e-13):
        assert len(x)==len(y);err=max(abs(u-v) for u,v in zip(x,y));assert err<tol,(key,err)
        counts[key]=counts.get(key,0)+1;errors[key]=max(errors.get(key,0),err)
    def invoke(binary,model,rows,op=None,success=True):
        cmd=[str(binary),model]+([op] if op else [])
        r=subprocess.run(cmd,input=pack(rows),text=True,capture_output=True,timeout=30)
        if not success:assert r.returncode>0 and ('outside (0,2)' in r.stderr or 'invalid' in r.stderr);return
        assert r.returncode==0,(cmd,r.stderr);return list(map(float,r.stdout.split()))
    for configuration in ('debug','optimized'):
        binary=a.binary_dir/f'gr_probe_{configuration}';rng=random.Random(20261031)
        assert subprocess.check_output([str(binary),'validation'],text=True).strip()=='4';counts['GR_host_invalid_and_cache']=counts.get('GR_host_invalid_and_cache',0)+4
        for model in ('K17GR','KF3GR'):
            for w,cw,rho,value in itertools.product((.001,.03,.172), (0.,.1,13.),(.8,1.,1.2),(0.,1e-20,1e-10,.001)):
                got=invoke(binary,model,[[1.96,1,cw],[.01]*3,[value,w,rho]],'rate')[0]
                with localcontext() as ctx:
                    ctx.prec=70;W,C,X=map(Decimal.from_float,(w,cw,abs(value)));target=W*(1+C*X)
                    delta=abs(Decimal.from_float(got)-target);assert delta<Decimal('3e-16')
                rate_rows.append(dict(configuration=configuration,model=model,base=w,C_omega=cw,rho=rho,C=value,result=got,absolute_error=str(delta)))
            invoke(binary,model,[[1.96,1,100],[.01]*3,[100,.2,1]],'rate',False)
            for trial in range(5):
                f={v:math.prod((1/6,2/3,1/6)[d+1] for d in v)*rng.uniform(.8,1.2) for v in V}
                w1,w2,cw=1.96,1.,13.;force=(.0001,-.0002,.00003);H=(.0003,-.0005,.0001)
                rho,u0=ref.macros(f);u=[v+g/2 for v,g in zip(u0,force)];m,c=ref.forward(f,u,True);par=ref.coefficients(w1,w2)
                post=ref.relax(c,rho,u,[w1,w2,*par[:3],1,1,1,1,1],*par[3:],H=H if model.startswith('KF3') else None)
                for odd in range(3):
                    axes=[d for d in range(3) if d!=odd]
                    pair=[tuple(1 if d==odd else 2*int(d==axis) for d in range(3)) for axis in axes]
                    plus=(c[pair[0]]+c[pair[1]]);minus=(c[pair[0]]-c[pair[1]])
                    plus*=1-par[0]*(1+cw*abs(plus));minus*=1-par[1]*(1+cw*abs(minus))
                    post[pair[0]],post[pair[1]]=(plus+minus)/2,(plus-minus)/2
                post[(1,1,1)]=(1-par[2]*(1+cw*abs(c[(1,1,1)])))*c[(1,1,1)]
                expected=ref.populations(ref.inverse_cumulants(post,rho,[-m[e] for e in ref.FIRST]),u)
                def collide(ff,g,h,bb=binary):return dict(zip(V,invoke(bb,model,[[w1,w2,cw],[.01]*3,g,h,[ff[v] for v in V]])))
                actual=collide(f,force,H)
                check('GR_log_MGF_27_'+configuration,[actual[v] for v in V],[expected[v] for v in V])
                rr,uu=ref.macros(actual);check('GR_mass_force_'+configuration,[rr,*uu],[rho,*[v+g for v,g in zip(u0,force)]])
                equilibrium=ref.equilibrium(1.013,(.031,-.017,.008));out=collide(equilibrium,(0,0,0),(0,0,0))
                check('GR_equilibrium_'+configuration,[out[v] for v in V],[equilibrium[v] for v in V])
                if a.before_gr:
                    previous=collide(f,force,H,a.before_gr)
                    check('GR_before_bitwise_'+configuration,[actual[v] for v in V],[previous[v] for v in V],1e-30)
                if trial==0:
                    for perm in itertools.permutations(range(3)):
                        for signs in itertools.product((-1,1),repeat=3):
                            mapping=lambda v:tuple(signs[d]*v[perm[d]] for d in range(3))
                            ff={mapping(v):x for v,x in f.items()};g=[signs[d]*force[perm[d]] for d in range(3)];h=[H[perm[d]] for d in range(3)]
                            changed=collide(ff,g,h);check('GR_48_symmetry_'+configuration,[changed[mapping(v)] for v in V],[actual[v] for v in V])
        for model in MODELS[:5]:
            if not a.before_probes:continue
            for trial in range(8):
                f=ref.equilibrium(1.01,(.03,-.02,.01));f={v:x*rng.uniform(.9,1.1) for v,x in f.items()}
                force=(.0001,-.0002,.00003);H=(.0003,-.0005,.0001);limits=[.01,.02,.03]
                got=invoke(binary,model,[[1.9,1.,0],limits,force,H,[f[v] for v in V]])
                old=a.before_probes/f'probe_{model}_optimized';rows=[[1.9,1.],limits,force,[f[v] for v in V]];op='force'
                if model.startswith('KF3'):rows.append(H);op='corrected_force'
                r=subprocess.run([str(old),op],input=pack(rows),capture_output=True,text=True,check=True)
                check('five_model_before_bitwise_'+configuration,got,list(map(float,r.stdout.split()))[:27],1e-30)
        for w1,w2 in [(1.9,1.),(1.76,1.),(2-1e-8,2-1e-5),(2-1e-12,2-1e-9),(2-1e-14,2-1e-10),(math.nextafter(2.,0.),1.)]:
            r=subprocess.run([str(a.binary_dir/f'probe_K17_{configuration}'),'parameters'],input=pack([[w1,w2]]),capture_output=True,text=True,check=True)
            got=list(map(float,r.stdout.split()))[:5];target=ref.coefficients(w1,w2)
            check('Henon_Decimal70_'+configuration,got,target,3e-12)
    if a.legacy_reference:
        got=subprocess.check_output([str(a.binary_dir/'legacy_probe')]);expected=subprocess.check_output([str(a.legacy_reference)])
        assert got==expected,'Published collision/equilibrium changed'
        counts['legacy_output_bitwise_values']=len(got.split())-1
    (a.output/'summary.json').write_text(json.dumps(dict(passed=True,counts=counts,max_absolute_errors=errors,GR_Decimal70_rates=len(rate_rows),claims='CPU_SISD double; independent polynomial reference, no CFD campaign'),indent=2)+'\n')
    import csv
    with (a.output/'gr_decimal70.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rate_rows[0]);writer.writeheader();writer.writerows(rate_rows)
    print('VERIFIED',sum(counts.values()),'comparisons +',len(rate_rows),'GR rates',errors,flush=True)

if __name__=='__main__':main()
