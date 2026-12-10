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
