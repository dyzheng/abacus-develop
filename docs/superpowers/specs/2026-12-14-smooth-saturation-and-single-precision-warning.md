# 2026-12-14 smooth saturation boundary + single-precision meta warning

## Test plan

1. Replace the hard `min(r, a)` saturation in the noncollinear meta-GGA spin
   map with a scale-invariant C-infinity smooth min, with a derivative-consistent
   Jacobian, to remove the potential kink when grid points cross |m| = rho.
2. Verify the analytic Jacobian against finite differences.
3. Add a user-facing warning for single-precision noncollinear meta-GGA SCF.
4. Regression-test Fe2 (ecut 20/30) and Fe16 (ecut 30, k=8).

## Test setup

- `accel` worktree (base `19ca5f8de` + commits up to `8326a7fea`),
  `build_gpu_single`.
- Fe2 `tests/01_PW/038_PW_NC` geometry, FR `Fe.upf`, lspinorb, single, r2SCAN-L.
- Fe16 bcc-FM, single, r2SCAN-L, k=2x2x2, ecut=30.

## Changes

1. `source/source_hamilt/module_xc/xc_ncgga_radial.{h,cpp}`:
   - `c = r - srelu(r-a)`, `srelu(z)=0.5*(z+sqrt(z^2+d^2))`,
     `d = eps*(a+r)`, `eps = 1e-6` (scale-invariant).
   - stores `clip_derivative_a`, `clip_derivative_r`; `jacobian` now uses the
     unified chain rule
     `d rho_s / dn = 0.5*sign*(1 +/- dc/da)`,
     `d rho_s / dm_j = 0.5*sign*dc/dr*dr/dm_j`,
     which reduces to the old hard-min branches far from r=a.
   - `eps=1e-6` chosen so far-field deviation ~eps^2*a/4 stays below the
     collinear-limit (nspin4 vs nspin2) 1e-10 tolerance.
2. `source/source_estate/module_charge/charge_mixing.cpp`:
   - in the single-precision nspin=4 meta-GGA block, write a warning to
     `warning.log` and the running log that single-precision noncollinear
     meta-GGA is numerically fragile (prefer double precision + converged ecut).

## Results

- Finite-difference Jacobian test (random rho, m; eta=1e-3/1e-2):
  max rel err 1.2e-5 (FD-limited near the narrow smoothing window) -> PASS.
- Fe2 ecut=20: warning written; converges to nonmagnetic basin (AMAG ~0.02),
  no fatal; DS40 DRHO 3.5e-7.
- Fe2 ecut=30: DS40 AMAG 2.32, DRHO 2.0e-2, `SCF NOT CONVERGED` (bounded).
- Fe16 ecut=30/k=8: DS15 AMAG 42.2, DRHO 1.4e-2, bounded, no fatal.
- `numerically fragile` warning present in warning.log / running log.

Note: the low-ecut Fe2 SCF is oscillating/ill-conditioned, so even a
~1e-13-level functional perturbation changes the DS40 trajectory; DS40 values
should not be compared as converged energies.

## Analysis

- The smooth min removes the |m|=rho Jacobian jump while staying numerically
  identical to hard min outside a tiny window; the FD test confirms the Jacobian
  matches the forward map.
- Smoothing with a large eps (1e-4) changed Fe2 energy more and risks the
  collinear-limit unit-test tolerance, so eps=1e-6 is used.
- The tau saturation branch (tau_up/dn assignment at saturation) remains
  piecewise for now; it is only reached in the same low-density/extreme region.

## Next steps

- Enable BUILD_TESTING and run the XC collinear-limit/tau unit tests after this
  change.
- Make the tau saturation branch consistent with the smooth clipping.
- 125k single-vs-double on the 61 GB/L20 machine.
