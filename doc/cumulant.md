# D3Q27 cumulant collision models

This extension implements published single-phase cumulant formulations on
`CPU_SISD` with scalar `double`, using a shared transform, relaxation, and inverse
transform. It does not select parameters through machine learning, add an SGS
model, or modify free-surface dynamics. GPU/SIMD paths are not verified here.

## Compatibility and explicit model selection

`CUMdynamics<T,D>` and `collision::CUM` now use verified K15. This is an
**intentional numerical bug fix**, not a bitwise-compatible replacement. In the
checked public source, `auto [mbbb,...] = moments` copies the central moments;
relaxation updates the copy while the inverse transform reads the original.
The published operator consequently acts as the identity to roundoff on tested
non-equilibrium states. A dedicated two-/three-order mode test reproduces this
and checks the new relaxation.

The first three template arguments and OMEGA interface remain source-compatible.
The default product equilibrium is consistent with verified K15; it also changes
initialization relative to SecondOrder. Existing results must be requalified.
For exact historical replay use `LegacyCUMdynamics<T,D,MOMENTA>` (or explicit
`cumulant::Legacy`), `collision::LegacyCUM`, and the direct `legacyCollision`
helper. Those retain the copy bug and are not a physical-collision recommendation.
Historical flat Chimera helpers are retained bitwise; the normal `cumCollision`
entry uses verified K15, with an optional explicit bulk argument.

Select the fourth template argument to use the verified models:

```cpp
using D = olb::descriptors::D3Q27<olb::descriptors::tag::CUM>;
using DY = olb::CUMdynamics<double,D,olb::momenta::BulkTuple,olb::cumulant::K17>;
```

The verified models, including the default K15, use `equilibria::CumulantProduct`, the tensor
product equilibrium whose higher mixed cumulants vanish. A second-order Hermite
equilibrium is generally not a fixed point of this operator at nonzero velocity.
Do not silently change an existing application's initialization when migrating:
select the model explicitly, initialize through its equilibrium, and reassess
the initial transient. K15 also includes the published velocity-dependent
viscosity correction; it is not an alias for the historical OpenLB operator.

| Model | Third-order base rates | A/B correction | Soft limiter | Nonlocal H |
|---|---|---|---|---|
| K15 | 1 | no | no | no |
| K17 | optimized Hénon parametrization | yes | no | no |
| K17L | as K17 | yes | yes | no |
| KF3 | as K17 | yes | no | yes |
| KF3L | as K17 | yes | yes | yes |
| K17GR / KF3GR | as K17 | yes | GR instead | KF3GR only |

`K17L` is an alias for `WithRegularization<K17,regularization::Soft>`, and
`K17GR` for `WithRegularization<K17,regularization::GR>`. The same composition is
available for KF3. Unsupported base/policy combinations fail at compile time;
in particular K15 fixes third-order rates to one and has no limiter option.
Policies are compile-time choices with no per-cell model-selection branch.

## Parameters

`CUMdynamics<T,D,MOMENTA,MODEL>` fixes the bulk rate to one.
`CUMWithBulkDynamics<T,D,MOMENTA,MODEL>` exposes `collision::CUM_BULK_OMEGA`:

```cpp
using DY = olb::CUMWithBulkDynamics<double,D,olb::momenta::BulkTuple,olb::cumulant::K17L>;
lattice.defineDynamics<DY>(geometry, 1);
lattice.setParameter<olb::descriptors::OMEGA>(1.9);
lattice.setParameter<olb::collision::CUM_BULK_OMEGA>(1.0);
lattice.setParameter<olb::collision::CUM_LIMITER>({0.01,0.01,0.01});
```

Values above illustrate the API, not a universal stable configuration.
OMEGA is the shear rate, with lattice kinematic viscosity
`nu = (1/omega1 - 1/2)/3`. Both base rates must be finite and strictly in `(0,2)`.
Limited models require three finite, positive thresholds. Unused thresholds are
not required by other models.

Host validation runs before initialization/collision and again when parameters
change. A cached parameter snapshot avoids repeating coefficient validation per
cell. Changes through standard setters or mutable parameter references are
checked before the next use. A pair of setters may pass through an intermediate
invalid combination; validation of the complete set occurs at use time. Call
`lattice.validateParameters()` to check explicitly. Scalar field setters retain
their existing immediate checks.

Callbacks capture Block-owned parameter/mask objects rather than an operator's
`this`, and are replaced by Dynamics identity on repeated setup. On multiple
MPI ranks, exceptions detected at validated lattice parameter/collision
boundaries print a rank diagnostic and use OpenLB's `singleton::exit` fatal
path (MPI_Abort). This prevents a failed rank from returning while peers enter
halo communication. There is no added normal-path collective. Serial and
single-rank exceptions, and ordinary non-CUM errors in blocks with no active
validated Dynamics, retain their previous behavior. Invalid Cumulant-specific
field setters abort a multi-rank job even on a rank without active fluid cells.
Pure local arithmetic helpers still throw; callers
using those outside lattice boundaries own their MPI failure policy.

Optimized models require finite coefficients and `0 < omega3,omega4,omega5 < 2`.
The poles `sigma1=sigma2` and `4*sigma2=sigma1` are rejected. The interval
`2.5 < sigma2/sigma1 < 7` produces an inadmissible omega4; its endpoints also fail
when the computed rate is 0 or 2. With bulk rate one, the usual low-viscosity
branch is `7/4 < omega1 < 2`, not all positive viscosities.

Use `sigma=(2-omega)/(2*omega)` and the stable Hénon expressions for the optimized
rates and A/B. Near-pole sensitivity is diagnosed with scale-aware conditions;
`epsilon * condition >= sqrt(epsilon)` warns without modifying otherwise valid
inputs. A mathematical pole, a zero working-precision denominator, nonfinite
arithmetic, or a rate outside `(0,2)` is an error. No automatic clipping is used.
These checks do not guarantee physical stability at arbitrary Reynolds/Mach
numbers, or validate cell-generated rates in custom collision wrappers.

## Soft regularization

For each of the seven third-order modes, with raw density-scaled cumulant C,

```
q = abs(C)/rho
a = q/(lambda + q)
omega_eff = omega + (1-omega)*a
```

There are three sum modes (group 3), three difference modes (group 4), and C111
(group 5). These are groups of third-order cumulants, not orders 3/4/5. Smaller
lambda gives stronger motion toward rate one. The collision evaluates an
algebraically equivalent residual to preserve precision near saturation.

## Gehrke & Rung multiplicative regularization

The GR policy uses the **raw density-scaled C**, without replacing it by q:

```
omega_eff = omega * (1 + C_omega * abs(C))
C_omega = Re_Delta/(10*Ma)
```

Set `collision::CUM_GR_COEFFICIENT` explicitly on K17GR/KF3GR. A zero coefficient
leaves rates unchanged; finite nonnegative values are accepted. When the same
representative lattice velocity defines `Re_Delta=U/nu` and `Ma=sqrt(3)*U`,
`C_omega = 1/(10*sqrt(3)*nu)`. This cancellation is useful in zero-mean periodic
flows; never compute Ma from the mean velocity of decaying turbulence. Keep the
coefficient fixed unless intentionally defining a different model. Document the
representative speed and scaling in each application. Do not import a channel
flow's geometry-specific velocity conversion into another problem.

Each computed GR rate must remain finite and strictly in `(0,2)`. The collision
reports the model, base rate, cumulant and coefficient when that condition fails,
without silently clipping the rate. A small negative/positive fluctuation is
treated through its magnitude. GR multiplicative regularization is distinct from
the authors' dynamic SGS model. No GR-to-soft slope-matched research variant is
part of this API.

## KF3 neighborhood and MPI requirements

Use these descriptor fields only for a KF3-family Dynamics:

```cpp
using D = olb::descriptors::D3Q27<olb::descriptors::tag::CUM,
  olb::cumulant::ADVECTION_FLUX,
  olb::cumulant::ADVECTION_CORRECTION,
  olb::cumulant::FD_DOMAIN>;
using DY = olb::CUMWithBulkDynamics<double,D,olb::momenta::BulkTuple,olb::cumulant::KF3GR>;
// Construct the standard SuperLattice/SuperGeometry with overlap >= 2.
// Define DY on material 1 and initialize its parameters and populations.
olb::cumulant::installAdvectionCorrection<DY>(lattice,geometry,{1},{2});
lattice.initialize();
lattice.collideAndStream();
```

The optional material-2 list must identify **stationary halfway no-slip walls**,
not generic solids. Installation is once per lattice, with one selected KF3
Dynamics on all marked fluid cells and a static geometry. `FD_DOMAIN` is owned by
the installed stage, not an application input. Duplicate installation is rejected
collectively before an additional task is registered.

At every PreCollide stage, all blocks first compute q=(u Dxu,v Dyv,w Dzw) from the
same pre-collision populations, using diagonal gradients from second cumulants.
Then q halos are exchanged (overlap two), all H=(Dx qx,Dy qy,Dz qz) are evaluated,
and only then does collision/streaming modify the populations. The geometry mask
is exchanged once. H stays local and is not unnecessarily communicated. The
fields occupy seven scalar values per allocated cell; local K15/K17 models need
neither these fields nor the extra pass/communication.

Installation exchanges only the geometry mask and prepares communication
requests. Topology validation reads the mask, not q/H. CPU fields start at zero;
their contents are not physical q/H until the first preparation. No setup-time
q exchange or H evaluation is needed. The first real PreCollide regenerates
q/H from the current populations, including after a matching checkpoint restore.
Install on a fresh lattice before restoring fields; do not install twice on
an already marked domain. KF3 setup/preparation exceptions abort a multi-rank
MPI calculation through OpenLB's fatal path. All ranks must participate in
the collective setup/preparation APIs.

Interior derivatives use a second-order centered difference. Near planar walls,
three connected fluid nodes give a second-order one-sided difference. In thin
passages only, explicitly known halfway walls with q_wall=0 complete a quadratic
reconstruction. Unknown topology or insufficient samples is an error, not an
unannounced first-order fallback. Curved/moving walls and dynamic geometry are
not covered by this reconstruction.

Register any task that changes populations or force **before** the installed
PreCollide task. Do not change them between q preparation and collision.
Parameter values come from the actual Dynamics, so changes are not copied into
stale postprocessor settings. Direct Block/Cell users must call the corresponding
preparation stage or supply H themselves. The optimized diagonal-moment q path
and direct column access are retained. Halo and block/rank equivalence are
verified for CPU_SISD; no GPU/SIMD neighborhood implementation is claimed.

## Forcing and equilibrium

`ForcedCUMdynamics` and `ForcedCUMWithBulkDynamics` use force-centered momenta
`u=j/rho+FORCE/2`. First central moments are reversed to apply the full increment.
Do not add Guo forcing on top of this formulation. Use a descriptor containing
`descriptors::FORCE`. The projected first-cumulant convention in the published
force-centered kernel is not an exact log-MGF at an arbitrary non-mean center;
the independent reference explicitly tests this distinction.

## Example and verification

See `examples/turbulence/cumulant3d/README.md` for rest, uniform, periodic shear
and short TGV cases, including GR and the required KF3 installation.
`tests/unit/cumulant/README.md` describes independent log/exp references,
Decimal70 rates, all 27 populations, all 48 signed axis transformations, parameter
diagnostics, stationary walls, thin channels, forcing, and 1/2/4-rank comparisons.
These short tests are verification; they do not establish long-time stability,
universal fourth-order convergence, or best parameters for arbitrary flows.

## References and implementation provenance

- Geier et al. (2015), *The cumulant lattice Boltzmann equation in three
  dimensions: Theory and validation*, DOI:10.1016/j.camwa.2015.05.001.
- Geier et al. (2017), *Parametrization ... fourth order accurate diffusion,
  Part I*, DOI:10.1016/j.jcp.2017.05.040 (Hénon parametrization, Eqs.106–110).
- Geier & Pasquali (2018), DOI:10.1016/j.compfluid.2018.01.015.
- Geier et al. (2021), DOI:10.1007/s00162-020-00555-7, Appendix A, including H.
- Gehrke & Rung (2022), DOI:10.1063/5.0098032, Eqs.16–23; related periodic-hill
  study DOI:10.1002/fld.5085.

The verified transforms and collision were independently developed from these
equations and the contributor's Fortran verification implementation. Public
VirtualFluids code was used for algorithm/equation comparison, not copied. The
fourth-order A targets pair C220 with gx+gy, C202 with gx+gz, and C022 with gy+gz;
this axis-consistent form is independently derived and tested. A formal erratum
for the differing printed normal-mode expression has not been confirmed.
The legacy header preserves OpenLB's original source and copyright notices.
