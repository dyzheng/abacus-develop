# 2026-12-14 smooth tau saturation consistent with smooth clipping

## Test plan

1. Replace the hard `if (saturated)` tau assignment in the noncollinear
   meta-GGA potential/stress forward graph with a smooth blend driven by the
   smooth clipping weight `w = dc/da`.
2. Update the reverse chain rule for the density/kinetic potentials
   (vofk, P-chain, w-chain) consistently.
3. Verify with finite-difference unit tests and the XC/charge ctest set.
4. Sanity-run Fe2 and Fe16 (single, r2SCAN-L).

## Changes

- `xc_ncgga_radial.h/.cpp`: store second derivatives of the smooth clipping
  `clip_derivative2_a = d(clip_derivative_a)/da`,
  `clip_derivative2_r = d(clip_derivative_a)/dr`.
- `libxc_pot.cpp`:
  - new `make_ncgga_tau_point(T, P, w)`:
    `tau_up = (1-w)*smooth_pos((T+P)/4) + w*T/2`,
    `tau_dn = (1-w)*smooth_pos((T-P)/4)` (smooth_pos with a tiny relative
    delta for a C1-safe zero clamp). `w = clip_derivative_a` (0 unsaturated,
    1 saturated).
  - forward tau updated in `v_xc_meta_nspin4_lca` and
    `gradcorr_ncl_meta_lca`.
  - reverse in `v_xc_meta_nspin4_lca`:
    `A = dE/dT = vu*((1-w)*s_u/2 + w) + vd*(1-w)*s_d/2`,
    `B = dE/dP = (1-w)*(vu*s_u - vd*s_d)/2`,
    `C = dE/dw = 2*(vu*(T/2 - val_u) - vd*val_d)`;
    `vofk = A*I + B*dir`, `v += B*(dP/dm) + C*(dw/drho, dw/dm)`.
  - In the unsaturated/positive-tau limit this reduces exactly to the previous
    `a=(vu+vd)/2`, `b=(vu-vd)/2` formulas.
- `test_xc_ncgga_radial.cpp`: extend the FD test to verify `clip_derivative2_a/r`.

## Results

- `MODULE_HAMILT_XCTest_NCGGA_RADIAL`: 4/4 pass (Jacobian and second
  derivatives match FD outside the ultra-narrow boundary layer).
- 7-target ctest (charge, charge_mixing, VXC, GRADCORR, LAPL, SCANL_LAPL,
  NCGGA_RADIAL): 7/7 pass.
- Fe2 ecut=30: identical trajectory to before (unsaturated limit preserved);
  `SCF NOT CONVERGED`, bounded.
- Fe2 ecut=20: slight trajectory shift (still converges to nonmagnetic basin,
  no fatal).
- Fe16 ecut=30/k=8: trajectory changed (DS15 AMAG 42->15, DRHO 1.4e-2->0.67),
  still bounded, no fatal. Expected: the old saturated-tau reverse potential
  was not the derivative of its forward saturated assignment; the new one is.

## Analysis

- The old saturated branch forced `tau_up=0.5T, tau_dn=0` while the reverse
  reused `a=0.5(vu+vd)`, `b=0.5(vu-vd)`, which is not the derivative of that
  forward choice. The smooth blend + A/B/C is variationally consistent and
  reduces to the old formulas away from saturation.
- `stress_mgga` still uses the raw `kin_r` tau for the kinetic stress term; a
  full noncollinear stress chain-rule update for the smooth saturation remains
  a known gap (already listed as incomplete in branch docs).

## Next steps

- Reconcile `stress_mgga` with the smooth noncollinear tau.
- 125k single vs double on the 61 GB/L20 machine.
