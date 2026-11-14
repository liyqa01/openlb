# WALE verification

This bounded test suite evaluates the actual WALE collision helper against
independent Fraction/Decimal100 matrix algebra. It has no Cumulant dependency.
The 906 deterministic gradients include random matrices, all 48 signed coordinate
maps, general orthogonal transforms, uniform scales, rigid rotations, simple
shear and a divergence-free no-slip field with the cubic wall limit.

From the repository root, use a **new output directory**:

```sh
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 \
  python3 tests/unit/wale/verify.py --output /tmp/wale-check
```

Requirements: C++20 compiler, Python and NumPy. Default builds cover float/double,
D3Q19/D3Q27 and O0/O3. Float comparisons use the actual converted input values;
inputs made nonfinite by conversion are recorded separately. `--fma` adds four
FMA builds and requires an FMA-capable CPU. Unsupported D2 evaluation must fail
with the intended three-dimensional descriptor diagnostic.

`--runtime` additionally requires MPI and an AVX2-capable CPU. It builds a real
SuperLattice witness and runs 72 small cases: 1/2/4 ranks, D3Q19/D3Q27, with/without
Guo forcing, CPU_SISD/CPU_SIMD scalar fallback, supplied/periodic/wall gradients.
It checks full populations, molecular OMEGA ownership, field preservation,
parameter changes and field discovery. The wall witness is a polynomial stencil
test, not a turbulent-wall validation. No large CFD job is started.

`--before-root /path/to/pristine/source` compares unchanged BGK, Smagorinsky and
Guo-forced outputs byte for byte. `--source-root` can select an isolated patched
upstream tree; no source or global build configuration is changed by the runner.

The production normalization removes the fixed denominator epsilon and preserves
uniform-scale homogeneity. It is **not** a full finite-range guarantee: an
extremely large, almost simple-shear gradient can lose a small invariant through
intermediate underflow. For example, double precision with
`g=1e300*[[0,1,0],[1e-110,0,0],[0,0,0]]`, Cw=.5 has a representable reference
viscosity about 7.698e-31 but the normalized evaluator returns zero. This remains
a documented limitation, not an accepted numerical reference or a clipping rule.

The original Cw default, field layout, local parameter-copy lifecycle and forcing
composition are preserved. GPU and packed-vector WALE execution are unverified.
The existing `is_vectorizable=false` contract selects scalar fallback on tested
CPU_SIMD storage. NaN results diagnose invalid inputs locally; no new global
solver-abort mechanism is introduced.

Reference: Nicoud and Ducros (1999), *Subgrid-Scale Stress Modelling Based on the
Square of the Velocity Gradient Tensor*, DOI 10.1023/A:1009995426001, Eqs. (10),(13).
The reference and probes are independently written; no external solver code is
copied. New test files use GPL-2.0-or-later, following the source-file license.
