# Adaptive damping for noncollinear meta-GGA SCF

Date: 2026-12-10
Branch: accel

## Change

- Re-introduce `Charge_Mixing::adapt_mixing(residual)` for nspin=4 meta-GGA.
- Enabled when `mixing_beta_mag > 0.5` or `mixing_gg0_mag < 0.1`, i.e. the
  A2 fast path (`mixing_gg0_mag=0`) and risky magnetic defaults.
- If the raw density residual grows by >1.5x, halve `mixing_beta` and
  `mixing_beta_mag` (scale floor 0.05); after two good decreases, restore 10%.
- Called in `ESolver_KS::runner` before charge mixing, using the raw
  output-input DRHO.

## Smoke test

N048_S01 MnCl2, r2SCAN-L, GPU single rank, `mixing_gg0_mag=0`,
`mixing_beta_mag=0.1`, target Mn 4.537 (PBE natural), `scf_nmax=5`:
SCF starts normally, DRHO 0.1076 -> 0.0244, no crash. Full convergence
test remains open.

## Follow-up: floor at 0.25

The first implementation used a scale floor of 0.05, which over-damped Fe2
(SCF stalled around DRHO~0.05 after repeatedly reducing beta to 0.01).
The floor is now 0.25; with base beta=0.2 this means beta >= 0.05.

Fe2 r2SCAN-L, ecut=30, KPT Gamma 1x1x2, nspin=4, A2 settings
(`mixing_gg0_mag=0`, `mixing_beta_mag=0.1`, `mixing_tau=1`):

- adaptive damping triggered several times;
- effective beta bottomed at 0.05 / magnet 0.025;
- SCF converged at iteration 93:
  `FINAL_ETOT_IS -6395.0436720299 eV`, AMAG=6.4559.

This confirms adaptive damping with the 0.25 floor is functional.

## Algorithm details

### Trigger

Adaptive damping is enabled only when all of the following hold:

- `nspin == 4` (noncollinear);
- the XC functional is meta-GGA (`func_type == 3` or `5`);
- `mixing_beta_mag > 0.5` or `mixing_gg0_mag < 0.1`.

Thus the A2 setting `mixing_gg0_mag=0` enables it automatically. PBE and
nspin=2 never enable it.

### Residual

`ESolver_KS::runner` calls `p_chgmix->adapt_mixing(drho)` before charge mixing.
`drho` is the raw output-input density residual from `get_drho()`. It is not
normalized, filtered, or replaced by DKIN. The first iteration only stores the
value; it never changes beta on the first step.

### Update rule

Let `r_k` be the current residual, `r_{k-1}` the previous one, and `s_k` the
adaptive scale (initial 1). The effective betas are

```text
beta_k     = beta_0     * s_k
beta_mag,k = beta_mag_0 * s_k
```

For `k > 1`:

```text
if r_k > 1.5 * r_{k-1}:
    s_k = max(0.25, 0.5 * s_{k-1})
    beta_k     = beta_0     * s_k
    beta_mag,k = beta_mag_0 * s_k
    good_steps = 0

elif r_k < 0.7 * r_{k-1}:
    good_steps += 1
    if good_steps >= 2 and s_k < 1:
        s_k = min(1.0, 1.1 * s_k)
        beta_k     = beta_0     * s_k
        beta_mag,k = beta_mag_0 * s_k
        good_steps = 0

else:
    good_steps = 0
    # scale and betas unchanged

r_{k-1} = r_k
```

The scale floor is 0.25: with `mixing_beta=0.2` and
`mixing_beta_mag=0.1`, the minimum values are 0.05 and 0.025. The scale is
restored by at most 10% after two consecutive >30% residual drops.

### Side effects

- If `mixing_beta` falls to `<= 0.1`, the existing `Kerker_screen_recip()`
  returns early, so charge Kerker is effectively disabled.
- The direct fields changed by this routine are `mixing_beta` and
  `mixing_beta_mag`; there is no separate `mixing_beta_tau` in this branch.
- `adaptive_prev_residual` is only the previous raw DRHO; no averaging,
  smoothing, or DKIN coupling is performed.

## Default for nspin=4

Adaptive damping is now enabled by default for every nspin=4 calculation
(not only meta-GGA). The default controller is the smooth residual-ratio
scheme; legacy hard halving remains available via
`ABACUS_ADAPT_SCHEME=legacy`, and the optional per-channel tau controller via
`ABACUS_ADAPT_SCHEME=channel`.

Fe2 r2SCAN-L smoke test with defaults:
- SCF converged at iteration 91;
- FINAL_ETOT_IS -6385.8529724 eV.
