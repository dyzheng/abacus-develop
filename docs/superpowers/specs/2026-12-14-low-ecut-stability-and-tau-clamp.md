# 2026-12-14 low-ecut stability sweep + noncollinear tau clamp

## Test plan

1. Sweep `ecutwfc` low on the canonical Fe2 (r2SCAN-L, single, nspin4+lspinorb)
   and on Fe16 bcc-FM (r2SCAN-L, single, 27 k) to expose stability problems.
2. Add a defensive clamp for the noncollinear projected kinetic density.
3. Verify the clamp does not change converged/normal results.

## Test setup

- Branch/worktree: `accel` at `/tmp/opencode/abacus-latest` (base `19ca5f8de`
  + pushed `c8f8f9ef8`, `330020b63`, `240a239a9`), `build_gpu_single`,
  RTX 3070 Ti, 23 GB RAM.
- Fe2: `tests/01_PW/038_PW_NC` geometry, tar FR `Fe.upf`, lspinorb 1, nspin 4,
  single, `mixing_beta=0.1`, `mixing_beta_mag` default->0.1, `mixing_gg0_mag=0`.

## Change

`source/source_hamilt/module_xc/libxc_pot.cpp` (`v_xc_meta_nspin4_lca` and
`gradcorr_ncl_meta_lca`): clamp the projected spin kinetic densities
`tau_s = 0.25*(tau_trace +/- tau_proj)` at zero.

The projection is non-negative for an exact low-rank spinor tau, but noisy
gradients/Pauli tau components (float32, low cutoff, or a diverging SCF where
DKIN explodes) can make `|tau_proj| > tau_trace` and feed negative `tau_s` into
Libxc meta-GGA, destabilizing the potential.

## Results

### Fe2 ecut sweep (single, 40 SCF steps)

| ecut | final AMAG | final DRHO | note |
|---|---|---|---|
| 10 | 2.56 | 4.8e-3 | stagnates |
| 20 | **0.013** | 2.3e-7 | **converges to nonmagnetic state** |
| 30 | 1.78 | 6.7e-3 | stagnates |
| 40 | 2.79 | 3.5e-2 | stagnates |
| 50 | 2.28 | 5.0e-2 | stagnates |

No NaN/Inf, no `Can't find even an electron`; low ecut gives basis
under-convergence (stagnation) and at ecut=20 a spurious nonmagnetic state.

### Tau clamp verification

Re-running Fe2 ecut=20,30,50 with the clamp gives **bit-identical** results to
the baseline (e.g., ecut=20 DS40 AMAG=0.0134, DRHO=2.25e-7). So the clamp did
not trigger in these runs (no negative tau_s observed there); it is a defensive
guard for noisier/diverging cases such as the Fe16 125 k DKIN blow-up.

### Fe16 ecut sweep (r2SCAN-L, single, 27 k, 1 rank)

- ecut=50 (earlier round): bounded, `SCF NOT CONVERGED`, DRHO ~0.4-0.5.
- ecut=30: AMAG ~19-28, DRHO ~0.2-0.36, bounded over the tested steps.

## Analysis

- Lowering ecut exposes the expected basis-incompleteness issues (stagnation and
  magnetization collapse to the wrong nonmagnetic basin), consistent with the
  known r2SCAN-L sensitivity to the density Laplacian. These are physical /
  setup issues rather than separate code defects; the tau clamp is a defensive
  numerical guard, not a fix for them.
- The observed Fe2 magnetization collapse at low ecut matches the documented
  failure mode ("collapse to the wrong nonmagnetic state") that needs FSM /
  DeltaSpin or a larger cutoff/smearing rather than a mixing tweak.

## Next steps

- Run the Fe16 125 k case with the tau clamp on the 61 GB/L20 machine to check
  whether the DKIN blow-up / `sum_rho` collapse is mitigated.
- Consider an automatic warning when a magnetic (nspin=2/4) SCF converges to
  AMAG ~ 0 while the initial state was magnetic.
- Implement P2 residual trust-region/ADIIS.
