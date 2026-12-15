# 2026-12-14 mixing rollback guard for pathological mixed density

## Test plan

1. Add a trust-region style guard around charge mixing: if the mixed density is
   non-finite, collapsed (`sum_rho <= 0.1`) or exploded (`sum_rho > 4*nelec`),
   reject the step (restore previous density, reset mixing, halve betas) instead
   of letting `renormalize_rho` abort.
2. Confirm no behaviour change on normal Fe2 runs (no false rejects).

## Test setup

- `accel` worktree (base `19ca5f8de` + `c8f8f9ef8`, `330020b63`, `240a239a9`,
  `82792118d`, `63463edc4`, `eddce1143`), `build_gpu_single`.
- Fe2 `tests/01_PW/038_PW_NC` geometry, FR `Fe.upf`, lspinorb, single, r2SCAN-L,
  `ecut=30`.
- Trigger attempt: synthetic dimer, double precision, `mixing_beta=0.9`,
  `mixing_beta_mag=0.9`, `scf_nmax=20`.

## Changes

- `source/source_estate/module_charge/charge.h/.cpp`:
  - `Charge::check_mixed_density(sum, min)`: non-aborting check (all components
    finite; charge integral in `(0.1, 4*nelec]`).
  - `Charge::restore_rho_from_save()`: copy `rho_save`/`kin_r_save` back into
    `rho`/`kin_r`.
- `source/source_estate/module_charge/charge_mixing.h/.cpp`:
  - `Charge_Mixing::damp_after_reject()`: halve `mixing_beta`, `mixing_beta_mag`,
    adaptive base betas, tau mixer beta (floor 0.01) and reset adaptive scales.
- `source/source_estate/module_charge/chgmixing.cpp`: after `mix_rho`, run the
  check; on failure restore, `mix_reset()`, `damp_after_reject()`, log a warning
  and skip `renormalize_rho`.

## Results

| test | result |
|---|---|
| Fe2 ecut=30 (normal) | DS40 identical (AMAG 1.78, DRHO 6.7282e-3, E -6669.30657), 0 rejects |
| synthetic dimer double beta=0.9 | diverges in energy/magnetization (DS20 AMAG 0), 0 rejects |

The reject path was not triggered: the tested divergences kept the charge
integral at `nelec` (they diverged in energy/magnetization, not charge). The
original 125k fail did collapse `sum_rho`, which is exactly the condition this
guard intercepts; exercising it requires the 61 GB/L20 machine (or a unit test).

## Analysis

- Normal runs are unchanged (thresholds `>0.1` and `<=4*nelec` are far from
  physical values, which stay ~1.0x nelec).
- Halving betas after reset lets a rejected step become acceptable on retry, so
  the rollback does not loop forever.

## Next steps

- Add a unit test for `check_mixed_density` / reject path.
- Run the 125k Fe16 fail case on the 61 GB/L20 machine to confirm the guard
  converts the fatal `sum_rho` abort into a damped/rolled-back SCF.
- P2 residual trust-region / ADIIS.
