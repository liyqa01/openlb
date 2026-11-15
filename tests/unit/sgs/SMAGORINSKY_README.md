# Guo-forced Smagorinsky stress verification

This package is independent of the cumulant/SGS feature extension. It checks the
standard stress-based Smagorinsky closure, not a new LES model.

From the OpenLB root, into a new output directory:

```sh
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 python3 tests/unit/sgs/verify_smagorinsky.py --output /tmp/smag-check --before-root /path/to/pristine/openlb
```

Omit `--before-root` to run only the independent after checks. The optional
pristine tree supplies headers/support sources; no files there are modified.
No package installation, long CFD, research data or Cumulant extension is needed.
NumPy, a C++20 compiler and Open MPI are required for the complete runner.

The oracle manufactures CE-matched second moments with density .7/1/1.3, random
and analytic gradients, signed cubic and general orthogonal transforms, force
on/off, and small/large finite amplitudes. D3Q19/D3Q27, float/double, O0/O3:
4,800 evaluations. The force-specific identity uses
`f = feq(rho,u) - G(u)/2`, an exact uniform Guo-accelerated solution. It must have
zero inferred SGS viscosity and molecular omega 1.6, rather than the historical
1.5999783840757651 for the documented witness.

The actual SuperLattice test has 8^3 cells and twelve steps, changing molecular
omega from 1.6 to 1.7 at step six; MPI 1/2/4 tests have 20-second timeouts.
A separate control prints all distributions of BGK, Guo BGK, unforced
Smagorinsky and WALE in each source tree. The optional
`SMAG_CONTROL_CUM` compile macro also exercises the baseline CUM API in source
trees where its existing D3Q27/concept-placeholder instantiation is supported.
It is off on the public master, which has an unrelated pre-existing CUM
placeholder compile failure. Before/after
outputs must be byte-identical. This is a regression check of the source tree's
existing models, not a verification of any pre-existing WALE/CUM defects.

The forced alias uses a dedicated Guo composition so cached expressions for the
historical type cannot bypass the corrected stress evaluation. No generated
CSE file is edited. Directly spelling the old Tuple and selecting its cached
CSE is outside this alias-level fix. Existing unforced D3Q19 CSE literals have
a finite approximation deviation: the audit records it separately and does
not label it binary64-accurate. Other LES variants, GPU/packed SIMD and arbitrary
extreme floating-point inputs are not validated by this package.

The optional `smagorinsky_performance.cpp` measures bounded local collision
sweeps; use the same compiler/options and alternating runs against before/after
source trees. It does not estimate whole-solver overhead from kernel timings.

Reference: Guo, Zheng & Shi, Physical Review E 65 (2002) 046308,
https://doi.org/10.1103/PhysRevE.65.046308.
