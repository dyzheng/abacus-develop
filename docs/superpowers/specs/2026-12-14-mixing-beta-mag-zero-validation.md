# 2026-12-14 mixing_beta_mag=0 validation (magnetic SCF)

## Test plan

1. Verify that `mixing_beta_mag = 0` is rejected with `WARNING_QUIT` for a
   magnetic calculation (`nspin >= 2`), before the SCF starts.
2. Verify that a positive `mixing_beta_mag` (0.1) is accepted and the SCF runs.
3. Verify that `nspin = 1` is not affected (still allowed to carry the ignored
   `mixing_beta_mag` value without aborting).
4. Re-confirm the Fe2 controlled A/B that motivated the guard: only changing
   `mixing_beta_mag` 0.1 -> 0.0 collapses the magnetization and blows up DRHO.

## Test setup

- Branch/worktree: `accel` at `/tmp/opencode/abacus-latest`,
  base commit `19ca5f8de`, local change uncommitted.
- Build: `build_gpu_single`, `USE_CUDA=ON`, `ENABLE_FLOAT_FFTW=ON`
  (single precision), `CMAKE_CUDA_ARCHITECTURES=86`, GPU = RTX 3070 Ti.
- Case: canonical Fe2 `tests/01_PW/038_PW_NC`, r2SCAN-L
  (`MGGA_X_R2SCANL+MGGA_C_R2SCANL`), `gga_grad 2`, `mixing_tau 1`,
  `noncolin 1` (nspin=4), `ecutwfc=30`, Gamma 1x1x2, `dav_subspace`,
  single precision, `mixing_beta=0.2` (capped to 0.1), `mixing_gg0_mag=0`.
- Only `mixing_beta_mag` and `scf_nmax` differ between runs.

## Change

`source/source_estate/module_charge/charge_mixing.cpp` (`Charge_Mixing::set_mixing`):

- Removed the duplicated (copy-paste) `mixing_beta_mag < 0` checks.
- Added a single validation for `nspin >= 2 && mixing_beta_mag <= 0.0` that
  calls `ModuleBase::WARNING_QUIT` with an explicit message explaining that
  zero freezes the magnetization channel and can lead to
  `Can't find even an electron!`.

## Results

### Guard behaviour

| Case | nspin | mixing_beta_mag | Result |
|---|---|---|---|
| Fe2 quit test | 4 | 0.0 | `WARNING_QUIT`, exit 1, SCF never starts |
| Fe2 positive control | 4 | 0.1 | passes setup, SCF runs (DS1 present) |
| Fe2 nonmagnetic control | 1 | 0.0 | not affected, SCF runs (DS1 present) |

Quit message printed before SCF:

```
 mixing_beta_mag must be > 0 for a magnetic calculation (nspin>=2).
    Setting mixing_beta_mag = 0 freezes the magnetization channel: the
    magnetic density is never updated while it still enters the Broyden
    fit, so the charge density can collapse and ABACUS aborts with
    'Can't find even an electron!'. Use a positive value instead, e.g.
    mixing_beta_mag = 0.1-0.2 (default: 4*mixing_beta, capped at 1.6).
```

### Fe2 A/B (only mixing_beta_mag changed)

| step | beta_mag=0.1 AMAG / DRHO / E(eV) | beta_mag=0.0 AMAG / DRHO / E(eV) |
|---|---|---|
| DS1 | 1.49 / 2.22 / -6397.9 | 1.49 / 2.22 / -6397.9 |
| DS3 | 2.21 / 0.098 / -6392.9 | 2.04 / 0.106 / -6392.6 |
| DS4 | 2.58 / 0.081 / -6393.1 | 0.72 / 30.3 / -6691.8 |
| DS5 | 2.76 / 0.048 / -6393.0 | 0.015 / 49.0 / -6084.7 |
| DS100 | 4.37 / 1.2e-3 / -6393.57 | 0.00 / 3.8e-2 / -4225.6, DKIN~1e-24 |

## Analysis

- `mixing_beta_mag = 0` freezes the magnetization update (`out = in`), yet the
  magnetic residual still enters the shared Broyden fit. At DS4 the magnetic
  channel collapses (AMAG 2.04 -> 0.72 -> 0), DRHO explodes from ~0.1 to 30-50,
  DKIN underflows to ~1e-24, and the SCF lands in a wrong nonmagnetic state.
  This is the precursor of the `Can't find even an electron!` abort seen with
  harsher settings (lspinorb, ecut=100, large k-grid, cell-relax).
- Therefore `mixing_beta_mag = 0` is never valid for a magnetic calculation and
  must be rejected at input time. The `19ca5f8` cap (`min(mixing_beta_mag,0.1)`)
  is a no-op for zero and did not protect the failing runs.
- The guard is scoped to `nspin >= 2`, so `nspin = 1` (where the value is unused)
  is unaffected.

## Next steps

- Port the same validation to `develop`/`mbis` if desired.
- Optional follow-up: mixed-density safety valve (reject/rollback a step when
  `min(rho) < -tol` or `|∫rho - nelec| > tol`) so divergence is caught at the
  mixer instead of at `Charge::sum_rho`.
- Optional follow-up: make the noncollinear meta-GGA spin map stop silently
  rectifying a negative total density via `|rho[0]+rho_core|`
  (`xc_ncgga_radial.cpp:86-91`).
