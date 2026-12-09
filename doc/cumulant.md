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

| Model | Third-order rates | A/B | Regularization |
|---|---|---|---|
| K15 | 1 | no | none |
| K17 | optimized Hénon | yes | none |
| K17L | optimized Hénon | yes | soft |
| K17GR | optimized Hénon | yes | raw GR |

K17L/K17GR compose K17 with regularization::Soft/GR respectively.
Unsupported base/policy combinations fail at compile time. K15 fixes the
third-order rates to one and has no regularization parameter. KF3 and its
neighbor-dependent correction are supplied by dependent MR 2.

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

Set `collision::CUM_GR_COEFFICIENT` explicitly on K17GR. A zero coefficient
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

## Forcing and equilibrium

`ForcedCUMdynamics` and `ForcedCUMWithBulkDynamics` use force-centered momenta
`u=j/rho+FORCE/2`. First central moments are reversed to apply the full increment.
Do not add Guo forcing on top of this formulation. Use a descriptor containing
`descriptors::FORCE`. The projected first-cumulant convention in the published
force-centered kernel is not an exact log-MGF at an arbitrary non-mean center;
the independent reference explicitly tests this distinction.

## Example and verification

See `examples/turbulence/cumulant3d/README.md` for rest, uniform, periodic shear
and short TGV cases, including GR.
`tests/unit/cumulant/README.md` describes independent log/exp references,
Decimal70 rates, all 27 populations, all 48 signed axis transformations, parameter
diagnostics, forcing and 1/2/4-rank comparisons.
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
