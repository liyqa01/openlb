# Periodic D3Q27 cumulant example

This single-phase example selects the published K15/K17/KF3 formulations and
optional soft or GR regularization. It is a small verification/use example,
not a high-Reynolds-number production benchmark. Inputs are lattice units.

Build with the normal configured OpenLB example workflow:

```sh
make
./cumulant3d --model K17 --flow shear --nu .02 --steps 40 --output shear.csv
./cumulant3d --model K17L --lambda .01 --flow shear --output soft.csv
./cumulant3d --model K17 --regularization gr --flow tgv --output gr.csv
mpiexec -n 4 ./cumulant3d --model KF3 --regularization gr --flow tgv \
  --blocks 4 --n 16 --steps 40 --output kf3_gr.csv
```

The standard Makefile delegates to OpenLB's `default.mk`. If no configured
library build exists, the isolated test builder can compile this frontend with
the system compiler without creating/changing `config.mk`; see the test README.

`--help` prints implemented flags. `--flow` also accepts `rest` and `uniform`.
`--nu` and `--bulk` set the shear viscosity and bulk relaxation rate. Invalid
combinations/parameters are diagnosed. With bulk one, the usual low-viscosity
branch is nu<1/42; other algebraically admissible settings do not imply the same
accuracy or physical stability. K15 has no regularizer.

`K17L` and `KF3L` are shorthand for the corresponding base plus `soft`. Specify
three separate `--lambda3`, `--lambda4`, `--lambda5` values if needed; otherwise
`--lambda` supplies all three. These are user parameters, not learned defaults.
For GR, `--gr-coefficient` defaults to `1/(10*sqrt(3)*nu)` using consistent Re/Ma
definitions. This is multiplicative regularization, not a dynamic SGS model.

The example uses the standard CLIreader and SuperLattice lifecycle. It installs
the same-time, overlap-two q/halo/H preparation only for KF3 families. It uses
the selected product equilibrium; initial non-equilibrium CE stress is not added,
so startup transients must not be misinterpreted as a long-time accuracy result.
The default is a transverse periodic shear wave on a 16³ lattice for 40 steps.
The `tgv` initial velocity excites a nonzero KF3 correction.

The CSV contains step, average mass and momentum, kinetic energy, sine/cosine
wave projections and H RMS/max. H is in lattice units and belongs to the
pre-collision state used by the last step. `--dump-prefix` optionally writes
final populations per rank for partition comparisons. Output paths must be new.
No large 3D sequence is produced.

CPU_SISD and scalar double are tested. GPU/SIMD, moving/curved walls and free
surfaces are outside this example's verified scope. See `doc/cumulant.md`.
