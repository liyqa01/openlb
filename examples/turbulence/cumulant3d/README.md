# Periodic local D3Q27 cumulant example (MR 1)

The standard OpenLB default.mk example selects K15, K17, K17L and K17GR.
Input quantities are lattice units. KF3 and its required neighborhood stage
are added in dependent MR 2, not silently approximated by a local collision.

```sh
make
./cumulant3d --model K17 --flow shear --nu .02 --steps 40 --output shear.csv
./cumulant3d --model K17L --lambda .01 --flow shear --output soft.csv
mpiexec -n 4 ./cumulant3d --model K17 --regularization gr --flow tgv --blocks 4 --output gr.csv
```

`--help` lists the actual flags. Rest/uniform/shear/TGV are short single-phase
verification cases, not production turbulence runs. Three separate lambda
flags are supported. GR defaults to 1/(10*sqrt(3)*nu), with consistent Re/Ma.
Unknown models, unsupported regularization and invalid parameters are rejected.
Product equilibrium is used without initial CE stress. No automatic parameter
selection is performed. CSV paths must be new; existing results are preserved.
H columns are zero placeholders for a stable diagnostic format in MR 1.
Only CPU_SISD scalar double is verified. The portable test builder can compile
this frontend without changing config.mk; see tests/unit/cumulant/README.md.
