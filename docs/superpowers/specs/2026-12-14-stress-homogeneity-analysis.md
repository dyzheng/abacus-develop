# 2026-12-14 stress mapping-derivative scope analysis + homogeneity test

## Test plan

Locate the scope of the known "stress chain rule (mapping derivative)" gap by
analyzing the homogeneity of the LCA spin map, and lock the property with a unit
test.

## Analysis

The explicit XC stress formula used by `gradcorr_ncl_meta_lca` /
`-(etxc-vtxc)` treats the mapped spin densities `rho_s = f_s(rho, m)` as the
independent fields. It equals the true stress upon varying `(rho, m)` whenever
`f_s` is homogeneous of degree 1 in the densities, `f_s(s*x) = s*f_s(x)`
(then `J = df/dx` is degree 0 and the mapped fields transform like scalar
densities under affine strain).

Checked components:
- `a = max(rho + rho_core, 0)`: homogeneous degree 1.
- smooth clipping `c = r - srelu(r - a)` with `d = eps*(a+r)`: every term is
  degree 1 in `(a, r)`, so `c` is degree 1.
- `rho_up/down = (a +/- c)/2`: degree 1.
- radial map `S_eta(|m|) = |m|` for `|m| >= eta`: degree 1.

Therefore the only non-homogeneous part is the C2 splice
`S_eta(|m|) = eta*x^3*(3x^2-8x+6)` with `x=|m|/eta` for `|m| < eta = 1e-3`,
i.e. the stress chain-rule gap is confined to an extremely small magnetization
window (`|m| < 1e-3`), not a global defect.

## Change

- `test_xc_ncgga_radial.cpp`: new `HomogeneousDegreeOneOutsideSplice` test
  checking `rho_s(s*a, s*m) == s*rho_s(a, m)` for random points with
  `|m| > 2*eta` (both spin channels, scales 0.5 and 2).

## Results

- `MODULE_HAMILT_XCTest_NCGGA_RADIAL`: 5/5 pass (new homogeneity test passes).
- 7-target ctest: 7/7 pass.

## Next steps

- Optional: add the exact chain-rule correction inside `|m| < eta` if a
  stress-insensitive-to-splice case ever needs it; expected effect is tiny.
- 125k single vs double on the 61 GB/L20 machine.
