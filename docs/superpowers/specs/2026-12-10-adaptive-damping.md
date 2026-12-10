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
