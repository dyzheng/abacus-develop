# 2026-12-14 robustness: NaN-safe sum_rho + noncollinear density clamp

## Test plan

1. Catch non-finite charge density in `Charge::sum_rho` (NaN compares false
   against `<= 0.1`, so it previously slipped past the guard) and emit precise
   diagnostics (min/max/negative-point count) before quitting.
2. Stop silently rectifying a negative total density via `|rho|` in the
   noncollinear meta-GGA spin map; clamp to zero instead.
3. Confirm normal Fe2 results are not regressed.

## Test setup

- Branch/worktree: `accel` at `/tmp/opencode/abacus-latest` (base `19ca5f8de` +
  pushed `c8f8f9ef8`, `330020b63`, `240a239a9`, `82792118d`), `build_gpu_single`.
- Fe2 `tests/01_PW/038_PW_NC` geometry, FR `Fe.upf`, lspinorb, single, r2SCAN-L,
  `ecut=20/30`, `scf_nmax=40`.

## Changes

1. `source/source_estate/module_charge/charge.cpp` (`Charge::sum_rho`):
   - guard is now `!std::isfinite(sum_rho) || sum_rho <= 0.1`;
   - writes `sum_rho`, `nelec`, `rho_min`, `rho_max`, `negative_points` to
     `warning.log`;
   - distinct `WARNING_QUIT` messages for non-finite density vs collapsed
     (`sum_rho <= 0.1`), keeping the recognizable "Can't find even an electron!"
     phrase with added guidance (precision/ecutwfc/mixing).

2. `source/source_hamilt/module_xc/xc_ncgga_radial.cpp` /
   `xc_ncgga_radial.h` (`make_ncgga_spin_map_point`):
   - `absolute_density = std::max(0.0, total_density)` instead of
     `std::abs(total_density)`;
   - `density_sign = total_density > 0.0 ? 1.0 : 0.0` (no sign flip for a
     negative total density: spin densities and Jacobian go to zero).

## Results

| case | baseline | after fixes |
|---|---|---|
| Fe2 ecut=30 DS40 | AMAG 1.78, DRHO 6.7282e-3, E -6669.30657 | identical |
| Fe2 ecut=20 | DS40 AMAG 0.0134, DRHO 2.25e-7, E -6402.37517 | converges at DS38, AMAG 0.0165, DRHO 5.1e-8, E -6402.36524 |

- ecut=30 is bit-identical (no negative total density encountered).
- ecut=20 reaches the threshold two steps earlier with a ~0.01 eV energy
  difference, consistent with clamping a few negative-total-density points near
  convergence; it still ends in the nonmagnetic basin (basis under-convergence,
  not fixed by this change).
- No NaN/Inf occurred in these runs, so the non-finite branch is defensive.

## Analysis

- The NaN guard closes a real hole: a NaN density made `sum_rho <= 0.1` false
  and propagated silently instead of aborting. The new diagnostics make SCF
  divergence much easier to diagnose (negative-point count and min/max).
- Clamping negative total density removes the sign-flip discontinuity in the
  Jacobian and stops the XC potential from being evaluated on `|rho|`; the cost
  is treating a (diverged) negative region as vacuum.

## Next steps

- Mixer-level safety valve (per-step detection + reject/rollback) so divergence
  is caught before `sum_rho`.
- Evaluate radial `eta` (1e-3) and the Hessian chain term for stiffness.
- On the 61 GB/L20 machine: 125k single vs double, PBE vs r2SCAN-L.
