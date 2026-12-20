# SPDX-License-Identifier: GPL-2.0-or-later
"""Independent Fraction/Decimal100 WALE reference and deterministic 906 cases."""
import itertools
from decimal import Decimal,localcontext
from fractions import Fraction
import numpy as np
SEED=20261106
PRECISION=100

def near_wall_gradient(y):
    # u=(y*z,0,y), wall y=0, evaluated at z=0. Exactly divergence-free.
    return np.array([[0., 0., y], [0., 0., 0.], [0., 1., 0.]])

def make_cases():
    cases = []

    def add(label, family, g, **details):
        cases.append({'case': label, 'family': family, 'g': np.asarray(g, float),
                      'omega': 1.6, 'cw': .5, **details})

    canonical = {
        'zero': np.zeros((3, 3)),
        'simple_shear_xy': [[0, 1, 0], [0, 0, 0], [0, 0, 0]],
        'pure_strain': np.diag([1., -1., 0.]),
        'axial_strain': np.diag([1., 1., -2.]),
        'rotation_z': [[0, -1, 0], [1, 0, 0], [0, 0, 0]],
        'rotation_x': [[0, 0, 0], [0, 0, -1], [0, 1, 0]],
        'rotation_y': [[0, 0, 1], [0, 0, 0], [-1, 0, 0]],
        'isotropic_expansion': np.eye(3),
        'dense_asymmetric': [[.4, 2., -.3], [-1., -.2, .7], [.6, -.8, -.2]],
        'nilpotent_chain': [[0, 1, 0], [0, 0, 1], [0, 0, 0]],
    }
    for name, g in canonical.items():
        add(name, 'canonical', g)
    rng = np.random.default_rng(SEED)
    random_matrices = []
    for n in range(96):
        g = rng.normal(size=(3, 3))
        if n % 2 == 0:
            g -= np.eye(3) * np.trace(g) / 3
        random_matrices.append(g)
        add(f'random_{n:03d}', 'random', g)
    for n, g in enumerate(random_matrices[:12]):
        for p, permutation in enumerate(itertools.permutations(range(3))):
            for sign_index, signs in enumerate(itertools.product((-1, 1), repeat=3)):
                q = np.diag(signs) @ np.eye(3)[list(permutation)]
                add(f'cubic_{n:02d}_{p}_{sign_index}', 'cubic_symmetry', q @ g @ q.T,
                    base=f'random_{n:03d}', determinant=float(np.linalg.det(q)))
    for n, g in enumerate(random_matrices[:12]):
        for index in range(16):
            q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
            if index % 2:
                q[:, 0] *= -1
            add(f'orthogonal_{n:02d}_{index:02d}', 'orthogonal_symmetry', q @ g @ q.T,
                base=f'random_{n:03d}', determinant=float(np.linalg.det(q)))
    for exponent in (-300, -160, -100, -20, -10, -8, -6, -5, -4, -3, -2, -1, 0, 1, 10, 50, 80, 100, 150):
        factor = 10. ** exponent
        add(f'gradient_scale_{exponent:+d}', 'gradient_scaling', factor * np.diag([1., -1., 0.]),
            factor=factor)
    for exponent in range(1, 9):
        y = 10. ** -exponent
        add(f'wall_y_1e-{exponent}', 'wall_scaling', near_wall_gradient(y), factor=y)
    for cw in (.0, .15, .325, .5, 1.):
        add(f'Cw_{cw:g}', 'coefficient_scaling', canonical['dense_asymmetric'], cw=cw)
    return cases

def decimal_fraction(f):
    return Decimal(f.numerator)/Decimal(f.denominator)

def oracle(case):
    # All polynomial tensor arithmetic is exact in the ACTUAL cast input bits.
    g=[[Fraction.from_float(float(x)) for x in row] for row in case['g']]
    s=[[(g[i][j]+g[j][i])/2 for j in range(3)] for i in range(3)]
    h=[[sum((g[i][k]*g[k][j] for k in range(3)),Fraction())
        for j in range(3)] for i in range(3)]
    trace=sum(h[i][i] for i in range(3))
    d=[[(h[i][j]+h[j][i])/2-(trace/3 if i==j else 0)
        for j in range(3)] for i in range(3)]
    a=sum(x*x for row in s for x in row)
    b=sum(x*x for row in d for x in row)
    with localcontext() as context:
        context.prec=PRECISION
        ad,bd=decimal_fraction(a),decimal_fraction(b)
        frequency=bd*bd.sqrt()/(ad*ad*ad.sqrt()+bd*bd.sqrt().sqrt()) if b else Decimal(0)
        cw=Decimal.from_float(case['cw'])
        nu=frequency*cw*cw
        tau=1/Decimal.from_float(case['omega'])
        omega=1/(tau+3*nu)
        return dict(nu=+nu,omega=+omega,A=+ad,B=+bd)
