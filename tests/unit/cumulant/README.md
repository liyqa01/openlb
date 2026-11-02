# Local D3Q27 cumulant verification (MR 1)

This source state contains K15, K17, K17L and K17GR only. The KF3 neighbor
operator, H correction, fields and communication are supplied by dependent MR 2.
No sibling Fortran project, research dataset or ML package is required.

```sh
make check
python3 test_parameters.py --configuration release --output build/parameters
python3 test_parameters.py --configuration mpi --output build/parameters-mpi
python3 build_portable.py --target example --mpi --output build/example-mpi
python3 test_example.py --binary "$PWD/build/example-mpi/cumulant3d" --mpi --output build/example-checks
python3 non_cumulant_portable.py --mpi --output build/non-cumulant
```

O0/O3 tests cover direct central moments, independent polynomial log/exp,
all relaxation modes, all 27 populations, forcing/conservation, product fixed
points, 48 signed coordinate symmetries and Decimal70 Hénon/GR coefficients.
The single-mode default test reproduces the published structured-binding copy
bug, then verifies the intentional K15/product default migration. Historical
replay is explicit in LegacyCUMdynamics/LegacyCUM/legacyCollision.
Optional verify.py arguments compare archived explicit models and published
numerical outputs; those archives are not upstream dependencies.

The MPI example compares complete populations over 1/2/4 ranks for rest,
uniform, shear and short TGV cases (16 cubed, 40 steps). The analytic viscosity
fit uses steps 20–40 to distinguish equilibrium startup from the decay slope.
Release checks exercise setters, mutable parameter references and changes
between steps. Non-CUM regression covers five standard Dynamics.
Output/build directories are isolated; config.mk is not modified.
Only CPU_SISD double is verified. See doc/cumulant.md for equations and domains.

## Safety checks

Run `make safety` with a new output directory. ASan/UBSan verify operator
move/destruction and callback replacement. Bounded MPI 2/4-rank negative
tests check fatal termination for active CUM errors and unchanged exception
behavior after replacing all CUM cells with BGK. No normal-path collective
is added. Serial/local arithmetic helpers keep their exceptions.
