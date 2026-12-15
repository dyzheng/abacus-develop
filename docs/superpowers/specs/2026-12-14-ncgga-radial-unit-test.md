# 2026-12-14 NcggaRadial unit test

## Test plan

Lock in the smooth noncollinear spin-map/Jacobian behavior with a dedicated
gtests target, covering unsaturated, saturated, negative-density and
finite-difference derivative cases.

## Test setup

- `accel` worktree (base `19ca5f8de` + commits up to `29f8b4461`),
  `build_gpu_single` with `BUILD_TESTING=ON`.

## Change

- New: `source/source_hamilt/module_xc/test/test_xc_ncgga_radial.cpp`
  (4 tests: UnsaturatedMatchesHardMin, SaturatedClampsToDensity,
  NegativeDensityClampsToZero, JacobianMatchesFiniteDifference).
- `source/source_hamilt/module_xc/test/CMakeLists.txt`: add target
  `MODULE_HAMILT_XCTest_NCGGA_RADIAL`.

## Results

`ctest -R` on the 7 relevant targets: 7/7 passed (0.97 s), including the new
`MODULE_HAMILT_XCTest_NCGGA_RADIAL` (4/4 gtests).

## Analysis

The new tests verify that:
- unsaturated regions reproduce the old hard-min spin densities/Jacobian;
- saturated regions clamp rho_down to 0 with vanishing magnetization Jacobian;
- negative total density maps to zero spin density and zero Jacobian;
- the analytic Jacobian matches central finite differences across random
  (rho, m) and eta values (max abs deviation within gtest tolerance).

## Next steps

- Run broader CTest suite in CI.
- Optional: dedicated unit test for the mixing reject path end-to-end.
