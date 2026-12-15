# 2026-12-14 unit tests for robustness changes

## Test plan

Enable `BUILD_TESTING=ON` in the existing GPU-single build and run the XC and
charge/mixing unit tests to validate the recent robustness changes
(smooth noncollinear saturation, negative-density clamp, mixing_beta_mag guard,
reject guard).

## Test setup

- `accel` worktree (base `19ca5f8de` + commits up to `7f8ba7ec2`),
  `build_gpu_single` reconfigured with `-DBUILD_TESTING=ON`
  (`/opt/cmake-3.18.6/bin/cmake`), GTest from conda.
- Built targets: `MODULE_HAMILT_XCTest_VXC`, `MODULE_HAMILT_XCTest_GRADCORR`,
  `MODULE_HAMILT_XCTest_LAPL`, `MODULE_HAMILT_XCTest_SCANL_LAPL`,
  `MODULE_ESTATE_charge_test`, `MODULE_ESTATE_charge_mixing`.

## Changes

- `source/source_estate/test/charge_mixing_test.cpp`:
  - update the expected `set_mixing` error string for `mixing_beta_mag < 0` to
    the new `mixing_beta_mag must be > 0 ...` message;
  - add a case asserting `mixing_beta_mag = 0` also exits for nspin=4.
- `source/source_estate/test/charge_test.cpp`:
  - add `CheckMixedDensityAndRestore`: verifies `check_mixed_density` accepts a
    normalized density, rejects a negative/collapsed density, rejects NaN and a
    runaway (>4*nelec) density, and that `restore_rho_from_save` recovers the
    saved valid density.

## Results

`ctest -R` on the 6 targets: **6/6 passed** (total 0.90 s), including:
- Fe2/noncollinear XC tests: `XCTest_VXC`, `XCTest_GRADCORR`, `XCTest_LAPL`,
  `XCTest_SCANL_LAPL` (validates smooth saturation / tau clamp did not regress).
- `MODULE_ESTATE_charge_test` (includes the new mixed-density test),
  `MODULE_ESTATE_charge_mixing` (includes the guard message/zero cases).

First run had 1 failure (`ChargeMixingTest.SetMixingTest`) because it still
expected the old `You'd better set mixing_beta_mag >= 0.0!` text; fixed by
updating the expectation.

## Next steps

- Add a dedicated XC unit test for `make_ncgga_spin_map_point`/Jacobian
  (currently validated by a standalone finite-difference check).
- Run the broader unit-test suite in CI.
