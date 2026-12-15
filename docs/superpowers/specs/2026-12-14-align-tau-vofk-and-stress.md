# 2026-12-14 align tau operator dual (vofk) and stress consistency

## Test plan

1. Audit the noncollinear meta-GGA stress path (`stress_mgga`,
   `gradcorr_ncl_meta_lca`, `-(etxc-vtxc)/omega`) for alignment with the
   smooth-blended tau.
2. Fix any dual-basis inconsistency in the tau operator coefficient `vofk`.
3. Run the XC/charge unit tests and a real noncollinear r2SCAN-L stress run.

## Audit findings

- `Stress_Func::stress_mgga` (nspin=4) contracts `v_of_k(ch)` with the raw
  kinetic tensor channels `(kin_r[ch]*delta + crosstaus[ch])`. This is the
  correct metric-stress contraction as long as `vofk` is the derivative
  `dE/d(kin_r raw channels)`. So stress_mgga needs no direct change; it consumes
  the potential's vofk.
- The `-(etxc - vtxc)/omega` diagonal term uses `vtxc = sum v*rho` computed in
  `v_xc_meta_nspin4_lca`; the smooth-saturation C (dE/dw) term is already part
  of `v`, hence included.
- `gradcorr_ncl_meta_lca` forward tau already uses the smooth blend.
- Found one dual inconsistency: forward `tau_proj = sum_i (grad S_eta)_i
  kin_r_vec_i` uses `radial.gradient = dS_eta/dm`, but `vofk(i+1)` used
  `radial.direction = m/|m|`. They coincide only for |m| >= eta; for |m| < eta
  the gradient is the true dual `dP/dkin_r_vec_i`.

## Change

`source/source_hamilt/module_xc/libxc_pot.cpp` (`v_xc_meta_nspin4_lca`):
use `radial.gradient[i]` (not `radial.direction[i]`) for `vofk(i+1) = B * ...`,
consistent with the forward projection and the `B*(dP/dm)` chain term.

## Results

- 7/7 ctest pass (charge, charge_mixing, VXC, GRADCORR, LAPL, SCANL_LAPL,
  NCGGA_RADIAL); collinear-limit potential/vofk/stress tests unchanged.
- Real Fe2 noncollinear r2SCAN-L cell-relax (double, ecut=30, cal_force=1,
  cal_stress=1, relax_nmax=1): stress path executes; `TOTAL-STRESS` finite and
  symmetric:
  ```
  -17603.64    6.41   -12.89
     6.41  -17559.74    7.49
   -12.89    7.49  -17563.55  (kbar)
  ```
  (large magnitude expected: compressed Fe2, ecut=30; SCF not fully converged
  at scf_thr=1e-4 within 80 steps). Force finite and Newton-third-law.

## Analysis

- stress_mgga was already wired to the smooth-tau vofk; the only tau/stress
  alignment defect was the small-|m| dual-basis mismatch, now fixed.
- The remaining known stress gap is the nonlinear density-map chain rule under
  strain (documented) and the inconsistent `stress_mgga` raw tensor interplay
  only in the extreme saturation noise regime; the noncollinear meta stress
  path itself runs cleanly.

## Next steps

- Add a finite-difference stress test for a saturated/noncollinear density
  (requires a controlled strain implementation in the XC test).
- 125k single vs double on the 61 GB/L20 machine.
