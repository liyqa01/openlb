# Independent NRCSM verification

From the OpenLB source root, always using new output directories:

```sh
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 python3 tests/unit/nrcsm/reference.py --output /tmp/nrcsm-math
PYTHONDONTWRITEBYTECODE=1 python3 tests/unit/nrcsm/build.py --output /tmp/nrcsm-build
PYTHONDONTWRITEBYTECODE=1 python3 tests/unit/nrcsm/verify_runtime.py --binary /tmp/nrcsm-build/runtime --output /tmp/nrcsm-runtime
mpiexec -n 1 /tmp/nrcsm-build/contracts
mpiexec -n 1 /tmp/nrcsm-build/field_discovery
mpiexec -n 1 /tmp/nrcsm-build/invalid_parameters
mpiexec -n 4 /tmp/nrcsm-build/example 8 0.05
PYTHONDONTWRITEBYTECODE=1 python3 tests/unit/nrcsm/performance.py --binary /tmp/nrcsm-build/runtime --output /tmp/nrcsm-performance
mpiexec -n 4 /tmp/nrcsm-build/profile 19
mpiexec -n 4 /tmp/nrcsm-build/profile 27
```

C++20, Open MPI and NumPy are required. No package installation or long CFD is
performed. The standard Makefile example can also be built under
`examples/turbulence/nrcsm3d/` with the repository's selected platform config;
the isolated build above leaves config.mk and existing binaries untouched.

The mathematical oracle computes Q from raw tr(g^2) and E from g:g with Decimal
precision 110. Production evaluates normalized symmetric/antisymmetric tensors.
Acceptance uses a conditioned absolute error bound; the output separately reports
large relative errors near shear in float. Wall cubic asymptotics are checked in
double. The constants are not fitted to any CFD result.

Runtime budget: 108 cases total, 8^3 fluid cells, eight steps, MPI 1/2/4, each
with a 20-second timeout and a 480-second total budget. This covers 96 normal
cases and 12 negative cases. Global population arrays are only gathered in tests
to compare rank partitions and zero-SGS with BGK. Existing generated BGK kernels
can differ at roundoff level; these comparisons use a 2e-14 absolute bound.
The common Cumulant NONE/WALE bitwise regressions are maintained separately in
the development tree and are not a dependency of this standalone package.

`runtime` also accepts bounded manual arguments:

```
runtime Q forced wall enabled C1 mode [population_dump] [grid] [steps]
```

Q=19/27; booleans=0/1; modes include manufactured, uniform and thin. Grid is
bounded to 4–24 and steps to 4–24. Thin mode has one fluid node between tagged
halfway walls. Deliberate negative modes inject bad coefficient, velocity, mask,
effective rate, missing installation or duplicate installation. Do not run
negative modes in a real calculation. Their MPI aborts are expected test results.

The optional timing program alternates BGK/NRCSM three times, 16^3 cells and 16
steps, with a 180-second budget. The profiler brackets the installed PreCollide
task without changing production code. Preparation, remaining and whole-step
times are separately reduced rank maxima and need not add exactly. Timings
include communication and are not isolated scalar constitutive costs.

`contracts.cpp` checks invalid scalar inputs. Compiling it with `NRCSM_BAD_D2`
must fail with the explicit D3Q19/D3Q27 diagnostic. `non_nrcsm.cpp` prints existing
BGK/Guo/unforced Smagorinsky/WALE control populations; compile/run before/after
with `NRCSM_LOADED` defined only after, and compare outputs byte for byte.
The build script provides `non_nrcsm_before` and `non_nrcsm_after` for this check.
`invalid_parameters` verifies that real unprepared/prepared cells still reject
invalid molecular rates and viscosities, despite the synthetic discovery probe.

See `doc/nrcsm.md` for formulas, the field-discovery sentinel, initialization
order, wall/communication contracts and platform limitations.
