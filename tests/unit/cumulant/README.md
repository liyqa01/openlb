# D3Q27 cumulant verification

The portable suite uses C++20, the existing system zlib/tinyxml2 support, GNU
Fortran only for the separate historical research harness, and Python 3's
standard library for the upstream tests. No sibling research directory or
machine-learning package is needed by the portable targets.

## Build and local checks

```sh
make check
```

This builds explicit K15/K17/K17L/KF3/KF3L probes and a GR probe with `-O0` and
`-O3 -DNDEBUG`. `verify.py` checks GR rates against Decimal70, all seven modes,
all 27 post-collision populations against an independent log/exp reference,
forcing, equilibrium, 48 signed coordinate symmetries, and stable Hénon rates.
`independent.py` separately checks direct moment sums, polynomial cumulants,
independent inverse transforms and trace/deviatoric relaxation projectors.
The reference operates in a truncated multivariate polynomial ring; it does not
import expanded production transforms.

The default three-argument `CUMdynamics` uses verified K15 and product equilibrium.
This intentionally fixes a published structured-binding copy bug that prevented
relaxation from reaching the inverse transform. `default_collision.cpp` isolates
second-/third-order modes, reproduces the old identity behavior and checks the
new default against explicit K15. The old numerical output is preserved only
through `LegacyCUMdynamics`/`collision::LegacyCUM`/`legacyCollision` for replay.

`legacy_probe.cpp` compares that historical replay initialization, collision and
helpers against separately compiled unmodified published code. Its reference
mode bypasses the original D2Q9 concept-probe assertion without changing the
numerical source. Supply `--legacy-reference` to `verify.py` for that comparison;
`--before-gr`/`--before-probes` optionally compare archived explicit-model outputs
bitwise. Archives are not dependencies of the portable upstream tests.

## SuperLattice, walls and MPI

```sh
python3 integration_portable.py --configuration optimized --output-dir build/integration-serial
python3 integration_portable.py --configuration mpi --output-dir build/integration-mpi
```

The suite covers all five explicit models and K17GR/KF3GR, force-centered
momenta, product-equilibrium fixed points, parameter changes between steps,
1/2/4 blocks, and 1/2/4 ranks where MPI is enabled. KF3 tests independently
reconstruct q and its same-time finite difference from saved pre-collision
populations. They include stationary halfway walls, edges/corners, one/two-cell
channels, rejected unsupported stencils and rejected duplicate installation.
Finite-difference convergence tests verify the operator's second-order
accuracy; these small tests do not establish an entire flow's convergence order.
The default integration build is isolated beneath the chosen output directory.

## Release parameter validation

```sh
python3 test_parameters.py --configuration release --output build/parameters
python3 test_parameters.py --configuration mpi --output build/parameters
```

Tests cover standard setters, Dynamics-specific setters, Block/abstract/raw
parameter references, initial and mid-run invalid input, K15 exemptions,
non-root MPI errors/warnings, finite coefficient/rate bounds, limiter scales,
near-pole diagnostics and Decimal70 independent condition estimates. Invalid
input must produce an explicit diagnostic, not SIGFPE or silent NaN propagation.
`gr_probe.cpp` adds GR coefficient/cache/state-domain checks.

## Example smoke tests

```sh
python3 build_portable.py --target example --output build/example
python3 test_example.py --binary "$PWD/build/example/cumulant3d" --output build/example-tests
python3 build_portable.py --target example --mpi --output build/example-mpi
python3 test_example.py --binary "$PWD/build/example-mpi/cumulant3d" --mpi --output build/example-mpi-tests
```

Each case uses 16³ and 40 steps: rest, uniform velocity, shear-wave decay and a
small TGV, with all supported selections. MPI compares full final populations
for 1/2/4 ranks. Use new output directories; the example refuses to overwrite
existing CSVs. Effective viscosity is fitted over steps 20–40 because product
initialization lacks CE stress and gives a startup amplitude offset. No long
TGV/HDT run is part of these commands.

## Non-cumulant and performance regressions

```sh
python3 non_cumulant_portable.py --mpi --output build/non-cumulant
```

This verifies BGK/ForcedBGK/RLB/MRT/SmagorinskyBGK and Block/MPI equivalence.
An optional `--before-include` argument takes a **complete coherent include tree**,
not a few shadow headers: quoted includes otherwise select the current local
headers and invalidate a before/after comparison.

`performance.cpp` isolates local collision, diagonal-moment q preparation and
centered-H arithmetic. It covers K17, K17GR, KF3 and KF3GR. Compile it twice using
`build_portable.binary`, once against the complete archived include tree and
once against the current source. Alternate warmed-up executions and report
medians/ranges, not only the fastest sample. The q/H microtimings are not
additive SuperLattice costs, and include neither MPI halo time nor wall stencils.
Do not run timed comparisons concurrently with compiler jobs.

All claimed verification is CPU_SISD, scalar double. No GPU/SIMD, dynamic
geometry, curved/moving-wall reconstruction, arbitrary-rate wrapper or long-time
stability guarantee is implied. The product equilibrium and force-centering
conventions, model-specific parameter domains and literature references are
explained in `doc/cumulant.md`.

## Safety and lifecycle regression

Run `make safety` with a new output directory. AddressSanitizer/UBSan check
operator move/destruction/re-setup and Dynamics replacement. MPI negative tests
inject invalid parameters and runtime GR/KF3 failures only on a non-root rank,
with bounded timeouts and cleanup of the test's own process group. The library
uses OpenLB's existing fatal MPI path for unrecoverable lattice errors;
single-rank arithmetic helpers retain their C++ exception behavior. Inactive
CUM validators do not change a BGK-only block's error policy.

First-step and restart tests use periodic, stationary-wall and thin-channel
grids with 1/2/4 ranks. Derived q/H are poisoned before setup/restart, then must
match clean runs bitwise after the real PreCollide stage. The fixture restores
a step-1 populations-only checkpoint with the same geometry, parameters and
partition, not a general cross-partition checkpoint converter.

## Research material outside the upstream payload

Historical `run.py`, `review_*`, precision and Fortran-comparison scripts remain
in the development workspace for reproducibility. They may require the sibling
Fortran project and archived binaries. They are not dependencies of the portable
suite above and are excluded from the minimal upstream patch, as are research
campaigns, NS solvers, optimizer code and numerical output.
