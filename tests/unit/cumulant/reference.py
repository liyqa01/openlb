# SPDX-License-Identifier: GPL-2.0-or-later
"""Independent D3Q27 reference: truncated polynomial log/exp and tensor projectors.

No production transforms or expanded cumulant formulas are imported. The finite
ring R[X,Y,Z]/(X^3,Y^3,Z^3) suffices for all retained multi-indices through 222.
For the published force-centered kernel, first moments are projected out during
log/exp and reversed separately. This is explicitly distinct from the exact
log-MGF of a distribution whose expansion center differs from its mean.
"""
import itertools
import math
from decimal import Decimal, localcontext

E = list(itertools.product(range(3), repeat=3))
V = list(itertools.product((-1, 0, 1), repeat=3))
ORDER = sorted(E, key=sum)
FAC = {e:math.prod(math.factorial(n) for n in e) for e in E}
ZERO = (0, 0, 0)
FIRST = [tuple(int(i == d) for i in range(3)) for d in range(3)]
DIAG = [tuple(2*int(i == d) for i in range(3)) for d in range(3)]

def background(e):
    return math.prod((1., 0., 1/3)[n] for n in e)

def multiply(a, b):
    terms = {}
    for e,x in a.items():
        for f,y in b.items():
            g = tuple(e[d]+f[d] for d in range(3))
            if max(g) <= 2:
                terms.setdefault(g, []).append(x*y)
    return {e:math.fsum(t) for e,t in terms.items()}

def log_mgf(moments):
    p = {e:moments[e]/FAC[e] for e in E if e != ZERO}
    power = {ZERO:1.}; coefficients = {e:[] for e in E}
    for n in range(1, 7):
        power = multiply(power, p)
        for e,x in power.items():coefficients[e].append((1 if n%2 else -1)*x/n)
    return {e:math.fsum(coefficients[e])*FAC[e] for e in E}

def exp_cgf(cumulants):
    p = {e:cumulants.get(e, 0.)/FAC[e] for e in E if e != ZERO}
    power = {ZERO:1.}; coefficients = {e:[] for e in E}
    coefficients[ZERO].append(1.)
    for n in range(1, 7):
        power = multiply(power, p)
        for e,x in power.items():coefficients[e].append(x/math.factorial(n))
    return {e:math.fsum(coefficients[e])*FAC[e] for e in E}

def macros(f):
    rho = math.fsum(f.values())
    return rho, [math.fsum(f[v]*v[d] for v in V)/rho for d in range(3)]

def moments(f, center):
    return {e:math.fsum(f[v]*math.prod((v[d]-center[d])**e[d] for d in range(3)) for v in V) for e in E}

def forward(f, center, projected_first=False):
    rho = math.fsum(f.values()); m = moments(f, center)
    normalized = {e:x/rho for e,x in m.items()}; normalized[ZERO] = 1.
    if projected_first:
        for e in FIRST:normalized[e] = 0.
    c = log_mgf(normalized)
    return m, {e:rho*c[e]-(1/3 if e in DIAG else 0.) for e in E if sum(e)>=2}

def inverse_cumulants(c, rho, first=(0.,0.,0.)):
    k = {e:(x+(1/3 if e in DIAG else 0.))/rho for e,x in c.items()}
    m = {e:rho*x for e,x in exp_cgf(k).items()}
    for e,x in zip(FIRST,first):m[e] = x
    return m

def populations(m, center):
    # Integrate tensor Lagrange cardinal polynomials on nodes -1,0,+1.
    def cardinal(c, u):
        return (1-u*u,-2*u,-1.) if c==0 else ((u*u+c*u)/2,u+c/2,.5)
    return {v:math.fsum(m[e]*math.prod(cardinal(v[d],center[d])[e[d]] for d in range(3)) for e in E) for v in V}

def equilibrium(rho, u):
    m = {e:rho*background(e) for e in E}
    return populations(m, u)

def coefficients(w1, w2):
    with localcontext() as context:
        context.prec = 70
        a,b = (Decimal.from_float(x) for x in (w1,w2))
        s,t = 1/a-Decimal('.5'), 1/b-Decimal('.5')
        h = ((2*t+s)/(8*s*(5*t+s)), (2*t-5*s)/(8*s*(t-7*s)),
             (8*t*t+17*t*s+2*s*s)/(24*s*(2*t*t+9*t*s+s*s)))
        den = (t-s)*(4*t-s)
        return [float(1/(x+Decimal('.5'))) for x in h]+[
            float(-2*(t*t-3*t*s-s*s)/den),float(2*(t*t+16*t*s+s*s)/(3*den))]

def gradients(c, rho, w1, w2):
    diagonal = [c[e] for e in DIAG]; trace = math.fsum(diagonal)
    dilatation = -3*w2*(trace-(rho-1))/(2*rho)
    g = [-3*w1*(x-trace/3)/(2*rho)+dilatation/3 for x in diagonal]
    shear = {}
    for i,j in itertools.combinations(range(3),2):
        e=tuple(int(d in (i,j)) for d in range(3));shear[i,j] = -3*w1*c[e]/rho
    return g,shear

def relax(c, rho, u, rates, A, B, limited=False, limits=(.01,.01,.01), H=None, strain=None):
    """Isotropic trace/deviatoric projectors, independent of production normal modes."""
    w1,w2 = rates[:2]; sigma = (2-w1)/(2*w1)
    g,shear = gradients(c,rho,w1,w2) if strain is None else strain
    out = dict(c); before = [c[e] for e in DIAG]; trace = math.fsum(before)
    cubic = [u[d]**2*g[d] for d in range(3)]; total = math.fsum(cubic)
    new_trace = (1-w2)*trace+w2*(rho-1)-3*rho*(1-w2/2)*total
    dev = [(1-w1)*(x-trace/3)-3*rho*(1-w1/2)*(a-total/3) for x,a in zip(before,cubic)]
    if H is not None:
        totalH = math.fsum(H)
        new_trace += rho*(6-3*(w1+w2)+w1*w2)*totalH/(3*w1)
        dev = [x+rho*w1*(2*sigma*sigma-1/6)*(h-totalH/3) for x,h in zip(dev,H)]
    for d,e in enumerate(DIAG):out[e] = dev[d]+new_trace/3
    for i,j in itertools.combinations(range(3),2):
        e = tuple(int(d in (i,j)) for d in range(3));out[e] = (1-w1)*c[e]
    def damp(q, w, limit):
        return (1-w)*q/(1+abs(q)/(rho*limit)) if limited else (1-w)*q
    for odd in range(3):
        axes = [d for d in range(3) if d != odd]
        pair = [tuple(1 if d==odd else 2*int(d==a) for d in range(3)) for a in axes]
        q,r = (c[e] for e in pair)
        plus = damp(q+r,rates[2],limits[0]);minus = damp(q-r,rates[3],limits[1])
        out[pair[0]],out[pair[1]] = (plus+minus)/2,(plus-minus)/2
    out[(1,1,1)] = damp(c[(1,1,1)],rates[4],limits[2])
    fourth = [tuple(2*int(d!=missing) for d in range(3)) for missing in range(3)]
    old = [c[e] for e in fourth]; old_mean = math.fsum(old)/3
    target = [-2*sigma*A*rho*sum(g[d] for d in range(3) if d!=missing)/3 for missing in range(3)]
    target_mean = math.fsum(target)/3
    for e,x,t in zip(fourth,old,target):
        out[e] = (1-rates[5])*(x-old_mean)+rates[5]*(t-target_mean)+(1-rates[6])*old_mean+rates[6]*target_mean
    for repeated in range(3):
        others = tuple(d for d in range(3) if d!=repeated)
        e = tuple(2 if d==repeated else 1 for d in range(3))
        out[e] = (1-rates[7])*c[e]-sigma*rates[7]*B*rho*shear[others]/3
    for e in E:
        if sum(e)==5:out[e]=(1-rates[8])*c[e]
        elif sum(e)==6:out[e]=(1-rates[9])*c[e]
    return out

def collision(f, model='K17', w1=1.9, w2=1., force=(0.,0.,0.), H=(0.,0.,0.), limits=(.01,.01,.01),
              rates=None, A=None, B=None):
    rho, raw = macros(f); u = [x+g/2 for x,g in zip(raw,force)]
    m,c = forward(f,u,projected_first=True)
    if rates is None:
        p = [1.,1.,1.,0.,0.] if model=='K15' else coefficients(w1,w2)
        rates = [w1,w2,*p[:3],1.,1.,1.,1.,1.];A,B = p[3:]
    correction = H if model.startswith('KF3') else None
    post = relax(c,rho,u,rates,A,B,model.endswith('L'),limits,correction)
    mp = inverse_cumulants(post,rho,[-m[e] for e in FIRST])
    return populations(mp,u),m,c,post,mp
