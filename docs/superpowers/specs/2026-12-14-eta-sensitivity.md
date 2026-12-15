# 2026-12-14 noncollinear radial eta sensitivity

## Test plan

Evaluate whether the C2 radial splice scale `eta` (default 1e-3) is a useful
stability lever for noncollinear r2SCAN-L, by exposing an env-var override
(`ABACUS_NCGGA_ETA`) and testing Fe2 at low ecut (where the baseline shows
stagnation / magnetization collapse).

## Test setup

- `accel` worktree (base `19ca5f8de` + `c8f8f9ef8`, `330020b63`, `240a239a9`,
  `82792118d`, `63463edc4`), `build_gpu_single`.
- Fe2 `tests/01_PW/038_PW_NC` geometry, FR `Fe.upf`, lspinorb, single, r2SCAN-L,
  `scf_nmax=40`, `ecut=20` and `30`.

## Change

`source/source_hamilt/module_xc/xc_ncgga_radial.cpp`: `ncgga_lca_radial_eta()`
reads `ABACUS_NCGGA_ETA` when set to a positive value; default remains 1e-3.

## Results

| eta | ecut | final AMAG | final DRHO | E (eV) |
|---|---|---|---|---|
| 1e-3 (default) | 20 | 1.65e-2 (nonmagnetic) | 5.1e-8 (converged DS38) | -6402.365 |
| 0.01 | 20 | 2.31e-5 (nonmagnetic) | 4.5e-8 (converged DS35) | -6402.365 |
| 0.1 | 20 | 1.75e-5 (nonmagnetic) | 5.7e-7 (not converged) | -6402.365 |
| 1e-3 (default) | 30 | 1.78 | 6.7e-3 | -6669.307 |
| 0.01 | 30 | 1.58 | 1.5e-2 | -6669.274 |
| 0.1 | 30 | 4.02 | 1.5e-2 | -6670.092 |

## Analysis

Changing `eta` over two orders of magnitude does not change the qualitative
behaviour: ecut=20 still converges to the nonmagnetic basin and ecut=30 still
stagnates (DRHO ~1e-2). Larger eta does not prevent magnetization collapse and
slightly worsens DRHO at ecut=30. So `eta=1e-3` is not the cause of the low-ecut
stability problems; it stays as the default. The env override is kept only as a
diagnostic knob.

## Next steps

- Mixer-level early detection / rollback (reject a diverging mixed density
  before `sum_rho`).
- P2 residual trust-region / ADIIS.
- 125k single vs double on the 61 GB/L20 machine.
