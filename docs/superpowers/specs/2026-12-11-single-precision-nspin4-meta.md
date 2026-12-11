# 2026-12-11 Single-Precision nspin4 Meta SCF Fix

## Test plan
Verify that GPU single-precision r2SCAN-L nspin4 Fe2 does not collapse to the
wrong nonmagnetic state, while keeping double precision, PBE single, and
r2SCAN-L nspin2 behavior unchanged.

## Test setup
- Worktree: `/tmp/opencode/abacus-latest`, branch `accel`
- Single build: `build_gpu_single` (`ENABLE_FLOAT_FFTW=ON`, `USE_CUDA=ON`)
- Double build: `build_gpu`
- Fe2 30 Ry, `dav_subspace`, `gga_grad=2`, `nspin=4`
- Input betas: `mixing_beta=0.2`, `mixing_beta_mag=0.4`
- Commands use `OMP_NUM_THREADS=1`, one MPI rank, one RTX 3070 Ti.

## Root cause
The first four SCF iterations matched double precision closely. At iteration 5
the single-precision run collapsed (`AMAG 5.53 -> 0.44`, total density
1457.73 -> 858). Double precision remained magnetic. This is an SCF
mixing-instability driven by float32 rho/tau noise, not a missing `vofk`:
- `vofk` is zero for deorbitalized r2SCAN-L and nonzero for SCAN.
- `rho`, `kin_r`, `v`, and `vofk` were nonzero before the collapse.
- Lowering both betas to 0.1 made r2SCAN-L stable; SCAN needed 0.05.

## Results
| Case | Result |
|---|---|
| r2SCAN-L nspin4 single, original 0.2/0.4 | collapsed to AMAG~0 |
| r2SCAN-L nspin4 single, cap 0.1/0.1, 10 steps | stable, AMAG 5.51 |
| r2SCAN-L nspin4 single, cap 0.1/0.1, 120 steps | stable, AMAG ~5.55, E ~-6385.847 eV |
| SCAN nspin4 single, cap 0.05/0.05, 10 steps | stable, AMAG ~5.53 |
| r2SCAN-L nspin4 double, same input | unchanged, AMAG 5.61 at iter 5 |
| PBE nspin4 single, 10 steps | unchanged, AMAG ~5.17 |
| r2SCAN-L nspin2 single, 10 steps | unchanged, AMAG ~5.30 |

## Analysis
The electronic structure and first-step density/tau match double precision.
The failure is a precision-sensitive mixing instability, so the fix caps the
initial charge and magnetization mixing betas for single-precision nspin4
meta-GGA:
- r2SCAN-L: cap at 0.1
- SCAN: cap at 0.05
The cap is applied before adaptive damping is initialized, so the adaptive
controller cannot raise it back to the unstable 0.2/0.4 range. PBE
(`func_type != 3`), nspin2, and double precision are not affected.

The 120-step single-precision energy is ~0.006 eV above the double reference;
the magnetic state is correct and no nonmagnetic collapse occurs. This is
consistent with the float32 noise floor.

## Next steps
- Optional: reduce single-precision SCF energy noise further with mixed
  double accumulation for rho/tau/v if a tighter `scf_ene_thr` is required.
- Re-run the full Fe2 stress/relax checks with the capped single-precision
  path if single-precision relax is needed.
