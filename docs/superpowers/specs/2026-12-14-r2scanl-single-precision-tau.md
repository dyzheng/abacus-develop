# 2026-12-14 r2SCAN-L single-precision tau k-accumulation fix

## Test plan

1. Confirm `mixing_beta_mag=0` validation (previous round) is committed and pushed.
2. Investigate the next documented single-precision item for r2SCAN-L:
   "mixed double accumulation for rho/tau" (2026-12-11 note, next steps).
3. Implement a *safe* precision fix and verify it does not change the SCF.
4. Record the more aggressive per-band double-accumulation experiment and why it
   was rejected.

## Test setup

- Branch/worktree: `accel` at `/tmp/opencode/abacus-latest`, base `19ca5f8de` +
  committed `c8f8f9ef8` (mixing_beta_mag guard).
- Build: `build_gpu_single`, `USE_CUDA=ON`, `ENABLE_FLOAT_FFTW=ON`,
  `CMAKE_CUDA_ARCHITECTURES=86`, GPU = RTX 3070 Ti, `-std=gnu++14` (GCC).
- Case: canonical Fe2 `tests/01_PW/038_PW_NC`, r2SCAN-L, `noncolin 1` (nspin=4),
  `ecutwfc=30`, Gamma 1x1x2, `dav_subspace`, single precision, GPU,
  `mixing_beta=0.2` (capped 0.1), `mixing_beta_mag=0.1`, `mixing_gg0_mag=0`.

## Changes

### Kept: `cal_tau` double k-point accumulation

`source/source_estate/elecstate_pw_cal_tau.cpp`: `cal_tau` previously summed the
kinetic-energy density over all k points in `Real` (float for single precision)
and cast to double only at the end. `psiToRho` already sums k points in double
(commit 7d6958fb8). `cal_tau` now mirrors that: per-k float block, then D2H into
a double host buffer and accumulate in double before `kin_r_mpi()`.

- Only active for `Real=float && Device=GPU` (`sum_k_in_double`); double and CPU
  paths are untouched.
- Affects the tau used by ELF output and other `cal_tau` callers; it is not on
  the SCF path.

### Rejected: per-band double accumulation of rho/kin_r

Implemented mixed float-wavefunction -> double-density GPU kernels and double
band accumulators in `rhoBandK`. It built and ran, but on the Fe2 reference it
**changed the SCF trajectory for the worse**:

| step | baseline (float band sum) AMAG / DRHO / E(eV) | per-band double AMAG / DRHO / E(eV) |
|---|---|---|
| DS1 | 1.49 / 2.22 / -6397.93 | 1.49 / 2.22 / -6397.93 |
| DS2 | 1.68 / 1.29 / -6390.00 | 1.68 / 1.29 / -6390.00 |
| DS3 | 2.21 / 0.098 / -6392.89 | 2.21 / 0.098 / -6392.89 |
| DS4 | 2.58 / 0.081 / -6393.12 | **1.03 / 21.4 / -5951.33** |
| DS5 | 2.76 / 0.048 / -6393.04 | **0.009 / 49.6 / -6092.66** |

The DS1-DS3 results agree to ~1e-7 relative, then the trajectory bifurcates at
DS4 into the same magnetization-collapse pattern seen with `mixing_beta_mag=0`.
Because the underlying noncollinear r2SCAN-L SCF has no global-convergence
safeguard (trust-region/ADIIS not implemented), a more accurate density nudges
the system onto the unstable branch. Shipping this before the SCF globalization
would make results less reproducible, so it was reverted.

## Results

- `cal_tau` change builds cleanly; full GPU-single build `exit=0`.
- Fe2 SCF with the fix is bit-for-bit identical to the pre-fix run
  (DS4 AMAG 2.58 / DRHO 0.081), confirming `cal_tau` is off the SCF path.
- ELF smoke test (`tests/01_PW/038_PW_NC` geometry, `out_elf 1`, scf_nmax=5,
  GPU single): `exit=0`, `elftot.cube` written, no NaN/Inf, ELF max 0.861.
- Per-band double accumulation: rejected (see table).

## Analysis

- The safe, measurable single-precision fix in this round is the `cal_tau`
  k-point double accumulation: it removes a real float32 cross-k sum of tau and
  matches the established `psiToRho` pattern, with no SCF risk.
- The remaining SCF-path float32 noise (per-band rho/tau) cannot be safely
  fixed by accumulation precision alone: it changes where the unstable SCF lands.
  It must be paired with the P2 globalization (trust-region/ADIIS) before it can
  be enabled by default.

## Next steps

- Implement P2 residual trust-region / ADIIS, then re-evaluate per-band double
  accumulation under a globalized SCF.
- Consider `mixing_gg0_mag`/magnetic preconditoner recommendations for
  single-precision noncollinear meta-GGA.
- Port the `mixing_beta_mag=0` guard and the `cal_tau` fix to `develop`/`mbis`
  if needed.
