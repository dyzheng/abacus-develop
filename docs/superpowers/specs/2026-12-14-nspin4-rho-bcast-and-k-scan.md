# 2026-12-14 nspin4 rho broadcast + Fe16 k-point sweep

## Test plan

1. Defensive fix: broadcast all `nspin` charge/magnetization components in the
   SCF loop instead of only `rho[0]`.
2. Verify the 4-rank/8k run is unchanged after the fix.
3. Sweep Fe16 bcc-FM k-point count (ecut=100, single, r2SCAN-L) to bracket the
   fatal `sum_rho` collapse seen at 5x5x5 (125 k).

## Test setup

- Branch/worktree: `accel` at `/tmp/opencode/abacus-latest` (base `19ca5f8de`
  + commits `c8f8f9ef8`, `330020b63`).
- Build: `build_gpu_single` (CUDA, `ENABLE_FLOAT_FFTW=ON`), RTX 3070 Ti,
  23 GB host RAM.
- Case: tar `task.bcc-FM` Fe16 (r2SCAN-L, nspin4+lspinorb, single, β=0.1,
  `mixing_beta_mag` default 0.4 capped 0.1, `mixing_gg0_mag=0`, relax_nmax=1).

## Change

`source/source_estate/module_charge/chgmixing.cpp`:

```cpp
// before
MPI_Bcast(chr.rho[0], nrxx, MPI_DOUBLE, 0, BP_WORLD);
// after (rho[is] = _space_rho + is*nrxx is contiguous, nspin*nrxx entries)
MPI_Bcast(chr.rho[0], PARAM.inp.nspin * nrxx, MPI_DOUBLE, 0, BP_WORLD);
```

Previously only the charge channel was broadcast for nspin=2/4; mx/my/mz were
left to per-rank values after mixing.

## Results

### 4-rank/8k unchanged

| step | before fix (4-rank) | after fix (4-rank) |
|---|---|---|
| DS11 | AMAG 33.3 / DRHO 0.758 / E -52977 | AMAG 33.3 / DRHO 0.758 / E -52977 |
| DS13 | AMAG 29.3 / DRHO 0.797 / E -53113 | AMAG 29.3 / DRHO 0.797 / E -53113 |

(no collapse, `SCF NOT CONVERGED` at nmax).

### Fe16 k-point sweep (ecut=100, single, r2SCAN-L, 1 rank unless noted)

| k-grid | k | ranks | result |
|---|---|---|---|
| 5x5x5 | 125 | 4 | collapses at DS11 (AMAG 0.23, DRHO 1.14) -> `Can't find even an electron` |
| 3x3x3 | 27 | 1 | stable DS20 (AMAG 37.8, DRHO 0.064), no collapse |
| 2x2x2 | 8 | 1 | stable DS13 (AMAG 29.3, DRHO 0.80), no collapse |
| 2x2x2 | 8 | 4 | stable DS13, matches 1 rank (AMAG 29.3, DRHO 0.80) |
| 4x4x4 | 64 | 1 | running (see below) |

Other observations from this round:
- ecut=50 (k=27): r2SCAN-L no fatal but DRHO ~0.5; PBE also not converged and
  loses magnetization (AMAG->0 at DS38). ecut=50 is too low for Fe.
- PBE (ecut=100, k=27, 1 rank): not converged (AMAG 15.5, DRHO 0.32) but no
  collapse.

## Analysis

- 4-rank and 1-rank are numerically identical at 8k, so the multi-rank
  broadcast gap was not the active cause of the collapse; the fix is a
  defensive correctness improvement only.
- The fatal collapse tracks the large k-point count (125 k) rather than ecut
  or MPI ranks. Fewer k points keep the SCF bounded (though not converged),
  consistent with the branch's convergence analysis that the noncollinear
  r2SCAN-L fixed-point map has near-degenerate modes (lambda >= 1) that no
  mixing beta can fix.

## Next steps

- Complete 4x4x4 (64 k) sweep to bracket the collapse threshold.
- On the 61 GB / L20 machine: 125 k with `precision double` vs single, and
  PBE vs r2SCAN-L at 125 k, to confirm single-precision + large-k as root cause.
- Add P2 residual trust-region/ADIIS for global convergence.
