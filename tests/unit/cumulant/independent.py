#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-or-later
"""Independent whole-operator audit, without calling a Fortran reference."""
import argparse,itertools,json,math,random,subprocess,sys,hashlib
from fractions import Fraction
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
BINARY_DIR=HERE/'build'
import reference as ref
CANON=[(x,y,z) for z in (-1,0,1) for y in (-1,0,1) for x in (-1,0,1)]
EXP=[(x,y,z) for z in range(3) for y in range(3) for x in range(3)]
MODELS=('K15','K17','K17L','KF3','KF3L')

def pack(*rows):return '\n'.join(' '.join(format(float(v),'.17g') for v in r) for r in rows)+'\n'
def invoke(binary,operation,*rows):
    r=subprocess.run([str(binary),operation],input=pack(*rows),text=True,capture_output=True,check=True)
    return list(map(float,r.stdout.split()))
def distribution(rng):
    return {v:math.prod((1/6,2/3,1/6)[c+1] for c in v)*rng.uniform(.45,1.55)*rng.uniform(.85,1.15) for v in CANON}

def run(out,configuration='optimized'):
    out.mkdir(parents=True,exist_ok=True);metrics={};counts={}
    def check(name,a,b,tolerance=8e-13):
        error=max(abs(x-y) for x,y in zip(a,b));assert len(a)==len(b)
        assert error<tolerance,(name,error,a,b)
        metrics[name]=max(metrics.get(name,0.),error);counts[name]=counts.get(name,0)+1
    # Symmetry + two unaffected published equations determine the fourth target.
    p=Fraction(-4,3)-Fraction(2,3);p/=3;q=p+Fraction(2,3)
    assert (p,q)==(Fraction(-2,3),Fraction(0))
    normal2=[p+p-2*q,p+q-2*p,q+p-2*p]
    assert normal2==[Fraction(-4,3),Fraction(2,3),Fraction(2,3)]
    (out/'A_derivation.json').write_text(json.dumps({'present_axis_weight':str(p),'missing_axis_weight':str(q),'required_second_normal_rhs':list(map(str,normal2))},indent=2)+'\n')
    hashes={};diagnostics=[]
    for model in MODELS:
        binary=BINARY_DIR/f'probe_{model}_{configuration}';hashes[model]=hashlib.sha256(binary.read_bytes()).hexdigest()
        rng=random.Random(81732)
        for n in range(12):
            f=distribution(rng);rho,raw=ref.macros(f)
            center=raw if n%2==0 else [raw[d]+(.002,-.003,.001)[d] for d in range(3)]
            m,c=ref.forward(f,center,projected_first=True)
            actual=invoke(binary,'transform',[f[v] for v in CANON],center)
            check('direct_central_moments',actual[:27],[m[e]-ref.background(e) for e in EXP])
            check('polynomial_log_cumulants',[actual[27+i] for i,e in enumerate(EXP) if sum(e)>=2],[c[e] for e in EXP if sum(e)>=2])
            if n%2==0:
                _,exact=ref.forward(f,center)
                check('exact_log_at_mean',list(c.values()),list(exact.values()))
            w1=(1.76,1.9,2-1e-8)[n%3];w2=(1.,1.13)[n%2];limits=(.004,.017,.03)
            coefficients=[1.,1.,1.,0.,0.] if model=='K15' else ref.coefficients(w1,w2)
            rates=[w1,w2,*coefficients[:3],1.,1.,1.,1.,1.]
            for forced in (False,True):
                force=(.0001,-.0002,.00007) if forced else (0.,0.,0.)
                H=(.0017,-.0031,.0008)
                expected,m,c,post,mp=ref.collision(f,model,w1,w2,force,H,limits)
                operation='corrected_force' if forced else 'corrected_collide'
                rows=[[w1,w2],limits,force,[f[v] for v in CANON]]
                if model.startswith('KF3'):rows.append(H)
                actual=invoke(binary,operation if model.startswith('KF3') else ('force' if forced else 'collide'),*rows)
                check('whole_collision_force' if forced else 'whole_collision',[*actual[:27]],[expected[v] for v in CANON])
                rr,uu=ref.macros(dict(zip(CANON,actual[:27])))
                check('mass_and_force_increment',[rr,*uu],[rho,*[x+g for x,g in zip(raw,force)]])
        # Single modes plus simultaneous nonsymmetric modes, independent projectors.
        for index,e in enumerate([e for e in EXP if sum(e)>=2]+[None]):
            rho=1.031;u=(.037,-.019,.011);K={e:0. for e in EXP};K[(0,0,0)]=rho-1
            c={e:0. for e in EXP if sum(e)>=2}
            if e is not None:c[e]=.017
            else:c={e:math.sin(i+1)*.003 for i,e in enumerate(c)}
            w1,w2=1.87,.93;p=[1.,1.,1.,0.,0.] if model=='K15' else ref.coefficients(w1,w2)
            rates=[w1,w2,*p[:3],1.,1.,1.,1.,1.];H=(.0011,-.0007,.0023);limits=(.004,.017,.03)
            expected=ref.relax(c,rho,u,rates,p[3],p[4],model.endswith('L'),limits,H if model.startswith('KF3') else None)
            rows=[[rho,*u],[w1,w2],limits,[K[e] for e in EXP],[c.get(e,0.) for e in EXP]]
            if model.startswith('KF3'):rows.append(H)
            actual=invoke(binary,'corrected_relax' if model.startswith('KF3') else 'relax',*rows)
            check('all_modes_projectors',[actual[i] for i,e in enumerate(EXP) if sum(e)>=2],[expected[e] for e in EXP if sum(e)>=2])
        f=distribution(rng);force=(.0011,-.0007,.0003);H=(.003,-.001,.002);limits=(.004,.017,.03)
        def collide(f,g,h):
            rows=[[1.87,.93],limits,g,[f[v] for v in CANON]]
            if model.startswith('KF3'):rows.append(h)
            return dict(zip(CANON,invoke(binary,'corrected_force' if model.startswith('KF3') else 'force',*rows)[:27]))
        base=collide(f,force,H)
        for perm in itertools.permutations(range(3)):
            for signs in itertools.product((-1,1),repeat=3):
                def mapped(v):return tuple(signs[d]*v[perm[d]] for d in range(3))
                altered={mapped(v):x for v,x in f.items()}
                after=collide(altered,[signs[d]*force[perm[d]] for d in range(3)],[H[perm[d]] for d in range(3)])
                check('48_cubic_symmetries',[after[mapped(v)] for v in CANON],[base[v] for v in CANON])
        print(model,'independent transforms, all modes, 27 populations, forcing and 48 symmetries passed',flush=True)
    # Explicitly expose the force-centered approximation rather than treating it
    # as an exact log-MGF identity at a non-mean expansion center.
    f=distribution(random.Random(172));rho,u=ref.macros(f)
    for amplitude in (0.,1e-6,1e-4,.01):
        center=[u[d]+amplitude*(1,-2,3)[d]/2 for d in range(3)]
        _,exact=ref.forward(f,center);_,projected=ref.forward(f,center,True)
        diagnostics.append({'acceleration_scale':amplitude,'max_exact_vs_paper_cumulant_difference':max(abs(exact[e]-projected[e]) for e in exact)})
    result={'passed':True,'configuration':configuration,'metrics':metrics,'check_counts':counts,'binary_sha256':hashes,
            'force_centered_definition_diagnostic':diagnostics,'reference_sha256':hashlib.sha256(Path(ref.__file__).read_bytes()).hexdigest()}
    (out/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'passed':True,'metrics':metrics,'checks':sum(counts.values())}),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--binary-dir',type=Path,default=BINARY_DIR);parser.add_argument('--output',type=Path,required=True);parser.add_argument('--configuration',choices=('debug','optimized'),default='optimized');args=parser.parse_args();BINARY_DIR=args.binary_dir;run(args.output,args.configuration)
