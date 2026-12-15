# 2026-12-14 end-to-end reject-mixed-density unit test

## Test plan

Extract the inline mixed-density guard from `chgmixing.cpp` into a testable
method and add an end-to-end unit test for reject -> restore -> reset -> damp.

## Test setup

- `accel` worktree (base `19ca5f8de` + commits up to `961f19d7d`),
  `build_gpu_single` with `BUILD_TESTING=ON`.

## Changes

- `charge_mixing.h/.cpp`: new public
  `bool Charge_Mixing::handle_mixed_density(Charge* chr)`:
  - returns true if `chr->check_mixed_density` passes;
  - otherwise logs a warning, calls `chr->restore_rho_from_save()`,
    `this->mix_reset()`, `this->damp_after_reject()`, and returns false.
- `chgmixing.cpp`: call `handle_mixed_density(&chr)` instead of inline logic.
- `charge_mixing_test.cpp`:
  - mock `Charge::check_mixed_density` / `restore_rho_from_save` (this test
    target compiles `charge_mixing.cpp` without `charge.cpp`);
  - new `ChargeMixingTest.RejectMixedDensityTest`: corrupted density ->
    `handle_mixed_density` returns false, restore called once, betas halved
    (0.8->0.4, 1.6->0.8) including adaptive base betas, flored at 0.01; valid
    density -> returns true with no restore/beta change.

## Results

`MODULE_ESTATE_charge_mixing`: 13/13 gtests pass. Full 7-target selection:
7/7 ctest pass.

## Next steps

- Run broader CTest suite in CI.
