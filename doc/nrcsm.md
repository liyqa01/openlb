# Velocity-gradient NRCSM for BGK

`NRCSMBGKdynamics<T,Descriptor>` and `ForcedNRCSMBGKdynamics<T,Descriptor>` are
opt-in, single-phase BGK dynamics. Existing BGK/Smagorinsky/WALE aliases are
unchanged. The forced alias uses OpenLB's Guo composition and physical velocity
`u=j/rho+a/2`; the SGS estimate never uses non-equilibrium stress.

Include `dynamics/nrcsmPostProcessor3D.h` after the usual OpenLB headers. Define
the dynamics and a static geometry, set molecular `descriptors::OMEGA`, and call:

```cpp
using Dynamics = olb::ForcedNRCSMBGKdynamics<double,Descriptor>;
lattice.defineDynamics<Dynamics>(geometry,1);
lattice.setParameter<olb::descriptors::OMEGA>(1.7);
lattice.setParameter<olb::collision::LES::NRCSM_C>(0.05);
olb::sgs::installNrcsm<Dynamics>(lattice,geometry,{1},{2});
// Material 2 must explicitly mean stationary halfway no-slip wall nodes.
// Set forces and initial populations, then lattice.initialize().
// Every collideAndStream() now performs the registered PreCollide task.
```

The runnable bounded example is `examples/turbulence/nrcsm3d/`. Periodic cases
omit the wall-material argument. All marked fluid nodes must use exactly the
supplied dynamics. Install once, before `initialize()`. Set parameters and forces
before preparation, not from another task between preparation and collision.
The abstract `Cell::iniEquilibrium` API takes physical velocity and performs its
own inverse half-force shift; do not subtract a/2 a second time there.

## Formulation and units

All nine row-major entries `g[3*i+j]=du_i/dx_j` are computed from spatial velocity
differences. With `S=(g+g^T)/2` and `Omega=(g-g^T)/2`,

`Q=(Omega:Omega-S:S)/2`, `E=(Omega:Omega+S:S)/2`, `F=Q/E`,

`C=C1 abs(F)^(3/2)`, `nu_SGS=C Delta^2 sqrt(2 S:S)`.

The default is **C1=1/20=.05**, used directly, not squared. This differs from the
standard Smagorinsky coefficient `Cs^2`. The rotating-CSM factor `(1-F)` and its
`1/22` constant are not included. No dynamic coefficient, wall-distance damping,
clipping or AI selection is used.

On the supported uniform lattice, velocity and derivatives are in lattice units
and `Delta_LB=1`: physical filter width equals the local lattice spacing. The
returned viscosity has units `dx_LB^2/dt_LB`. Convert with the same `dx^2/dt` as
molecular viscosity. The rate is

`omega_eff=omega_mol/(1+invCs2*omega_mol*nu_SGS)`.

For D3Q19/D3Q27, `invCs2=3`. At zero SGS viscosity the molecular rate is copied
exactly. The dynamics tuple copies parameters per cell, so its shared molecular
`OMEGA` remains unchanged; Guo's force addition receives the same local effective
rate as the BGK collision. Require finite `0<omega_mol<2` and finite `C1>=0`.

`sgs::evaluateNrcsm(g,C1)` returns viscosity, local coefficient and F.
`sgs::nrcsmViscosity(g,C1)` returns only viscosity. Zero gradient gives viscosity
and coefficient zero; F=0 is the diagnostic convention for undefined Q/E there.
Invalid input produces NaN in these scalar helpers, which the lattice adapter
diagnoses as an error. It never silently replaces invalid input with zero.

## Execution, communication and fields

The task reads the current distributions and current force for **all** marked
fluid cells; exchanges `sgs::GradientVelocity`; computes all nine `VELO_GRAD`
entries; then produces `sgs::NrcsmViscosity` and `sgs::NrcsmOmega`. Only then may
any cell collide and stream. There is one velocity halo exchange per step and a
one-time static `GradientDomain` exchange at installation. No per-step collective
reductions or dynamic allocation are added by the preparation path.

Derivatives use centered FD2 on fluid nodes. An explicitly tagged stationary
halfway wall supplies a quadratic wall stencil. An all-fluid one-sided FD2
stencil is used where available; unsupported stencils are errors. Two opposite
halfway walls around one fluid node give a zero wall-normal derivative by the
symmetric quadratic convention. That test does not establish a resolved wall
model or arbitrary curved-wall support. Overlap must be at least two nodes.

The `NrcsmReady` field is set by preparation and consumed by collision. Missing
preparation with a valid molecular rate is diagnosed. OpenLB also calls a
synthetic zero-parameter, zero-state collision for field discovery: a reserved
initial sentinel allows that probe to read fields without numerical validation.
`installNrcsm` replaces the sentinel on real marked cells, so invalid rates,
including zero, are rejected in the supported lifecycle. Directly colliding an
uninstalled, zero-parameter synthetic cell is not a supported simulation path.
Symbolic collision optimization is explicitly unavailable; no cached CSE
specialization is introduced. Required local fields are discovered automatically;
the preparation task also allocates its velocity/domain/gradient fields.

Rank-local exceptions in preparation or collision use OpenLB's existing
`singleton::exit`/MPI abort for multi-rank execution, with a diagnostic containing
the failing rank. Single-rank execution throws. Normal steps add no collective
error handshake. Restart requires the same geometry/model/parameter conventions
and installation of the same task; preparation rebuilds current velocity and SGS
fields, rather than treating stored gradients as current.

## Verification and limitations

`tests/unit/nrcsm/` contains a Decimal110 raw-matrix oracle, float/double O0/O3
evaluations, signed cubic/general orthogonal transforms, scale and wall limits,
actual BGK/Guo MPI tests, zero-SGS/standard-BGK comparisons, field discovery and
negative cases. It uses no Cumulant code or unmerged WALE/Smagorinsky changes.

The constitutive code normalizes by max|g| before contractions. This avoids a
fixed epsilon and uniform-scale underflow/overflow, but not all cancellation.
Near simple shear, Q is a small difference of large contractions. In the supplied
wall family float can lose relative accuracy and eventually return zero for a
tiny nonzero viscosity; double has a much wider useful range. Tests report these
conditioned-error cases explicitly. No accuracy claim is made for every finite
mixed-scale input, and representability loss of the final rate is an error.

Validated execution scope is D3Q19/D3Q27, CPU_SISD, double, MPI 1/2/4, a uniform
static mesh, periodic boundaries and tagged static planar halfway walls. Scalar
float arithmetic has independent constitutive tests. GPU, packed SIMD preparation,
dynamic geometry, AMR, moving/curved walls and free surfaces are not validated.
Short flow checks are verification, not a long-time turbulence validation or a
claim of physical superiority over WALE or standard Smagorinsky.

## References

- Kobayashi (2005), Physics of Fluids 17, 045104,
  https://doi.org/10.1063/1.1874212.
- Kobayashi (2010), Nagare 29, 157–160, Eqs. (2), (5)–(8).
  [Author's explanation](https://www.nagare.or.jp/download/noauth.html?d=29-3ryumon1.pdf&dir=175).
  Equation (9) is the separate rotating model.
- Watanabe et al. (2023), Eqs. (11)–(18),
  https://doi.org/10.1080/19942060.2023.2211143.

The supplied 2010 PDF was inspected directly, including its equations. Full text
of the 2005 article was not obtained; its detailed equation numbering is not
claimed as checked. The implementation was independently written from equations,
without copying another project's source code.
