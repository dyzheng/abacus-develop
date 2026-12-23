# 2026-12-18 DASSP 加速（warm start + Jacobian cache）与病态约束稳定性测试

## Test plan
1. Verify acceleration of the dense-λ inner solver on `27_LCAO_DS_S4_Z`:
   - remove duplicate `eval_q` calls;
   - warm-start λ from the previous outer SCF multiplier;
   - cache the susceptibility Jacobian across outer SCF steps.
2. Regression on x/y (`28_LCAO_DS_S4_XY`) and x/y/z (`26_LCAO_DS_S4_XYZ`).
3. Pathological constrained-DFT tests comparing DASSP dense-λ with DeltaSpin BFGS:
   overlapping local projectors, tiny smearing/small gap, near-infeasible moment target.

## Test setup
- Binary: `/root/abacus-develop/build_fix_cpu/abacus_basic_para`, branch `dassp`.
- Inputs from `tests/17_DS_DFTU/27_LCAO_DS_S4_Z` (Bcc Fe₂, z target ±2 uB),
  `sc_lambda_strategy=dassp` and `sc_lambda_strategy=bfgs` pairs.
- Efficiency run: `OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4`, `27_Z` (same as BFGS baseline).
- Pathological runs (`scf_nmax=80`, OMP=2, 240 s timeout):
  - `overlap`: second Fe moved from `(0.51,0.51,0.51)` to `(0.05,0.05,0.05)` (strong projector overlap);
  - `smear`: `smearing_sigma` reduced from `0.01` to `1e-4` (small gap);
  - `infeasible`: z target increased from ±2.0 to ±2.9 uB.

## Results
### Acceleration (`27_Z`, OMP=4)
- Deduplicated `eval_q`: wall 33.23 s, `diag_hegvd` 3980 calls (7.23 s).
- + warm start from previous outer λ: wall 28.46 s, `diag_hegvd` 1924 calls,
  ETOT -6777.701054 eV.
- + cached Jacobian across outers: wall **27.59 s** (BFGS baseline 27.14 s),
  `updateHk` 796 / `elpa_solve` 400 / `diag_hegvd` **1328** / `cal_mw` 99;
  BFGS: `updateHk` 1360 / `elpa_solve` 1360 / `cal_mw` 339.
  Final ETOT -6777.700915 eV, final λ `[0.02413,-0.02429]`, all 99 outer
  `qres < 1e-4` (max 9.93e-5, median 4.46e-6).
- Regression with acceleration:
  - `28_XY`: 28.47 s, ETOT -6777.701807 eV, λ
    `[0.02408,1.6e-5,-0.02419,-2.4e-5]`, qres 3.14e-5; 99 outer qres max 9.87e-5.
  - `26_XYZ`: 35.12 s, ETOT -6777.701375 eV, qres 1.81e-5; 99 outer qres max 9.78e-5.
  - Note: 28_XY outer density deviation remains ~2e-3 at `scf_nmax=100`, so its
    final ETOT varies by ~1e-3 eV with outer iteration path; constraints remain exact.

### Pathological scenarios (DASSP vs BFGS)
| Case | Method | Wall/s | ETOT/eV | Constraint/Mi | Inner diagnostics |
|---|---|---:|---:|---|---|
| overlap | DASSP | 43.1 | -6455.377020 | Mi_z=±2.0000 | λ=±1.36, qres 4.4e-5, 220 dense logs |
| overlap | BFGS | 45.3 | -6455.378827 | z exact | 377 `cal_mw` calls |
| smear 1e-4 | DASSP | 58.4 | -6777.657914 | Mi_z=±2.0000 | λ=±0.022, qres 1.2e-5, 491 dense logs |
| smear 1e-4 | BFGS | 151.0 | -6777.682938 | z residual ~1e-4 | 6207 `cal_mw` calls |
| target ±2.9 | DASSP | 15.7 | -6777.531140 | Mi_z=2.89997/-2.90006 | λ=-0.0297/+0.0304, qres 5.7e-5 |
| target ±2.9 | BFGS | 39.9 | -6777.531152 | z target reached | 181 `cal_mw` calls |

All runs stop at `scf_nmax` without density SCF convergence (legacy behavior for
DeltaSpin test inputs); comparison focuses on fixed-H moment convergence and cost.

## Analysis
- Warm start cuts dense Newton to ~1 step per outer SCF; Jacobian caching removes
  finite-difference probes, reducing dense diagonalizations below the BFGS ELPA
  count (1328 vs 1360) and bringing wall time to parity (27.6 vs 27.1 s).
- Remaining cost is dominated by outer `updateHk` and dense λ evaluation; further
  gains require analytic susceptibility χ₀ (avoiding finite-difference/Broyden
  iterations), reuse of `Linv/Wk`, and reducing outer KS updates.
- Pathological results show DASSP maintains exact constraint feasibility even for
  overlapping projectors (λ~±1.36), small-gap smearing (1e-4) and extreme targets,
  with qres ~1e-5. BFGS also converges on these tests but is often slower and
  leaves larger moment drift (smear case: 6207 `cal_mw` calls, 151 s).
- This is numerical stability/feasibility of constrained DFT (exact fixed-H
  constrained diagonalization + residual-controlled Newton), not resolution of
  physical multiple-SCF-solution ambiguity: multiple KKT/SCF solutions still
  require initial-density/target selection.

## Next steps
1. Implement analytic χ₀ Jacobian to eliminate remaining dense Newton probes.
2. Cache `Linv`/`Wk` across outer SCF or between inner steps.
3. Build tests with rank-deficient/near-dependent constraint Gram explicitly
   diagnosed (`condM`/pivot), and document multi-solution vs feasibility distinction.
4. Re-run `tests/17_DS_DFTU` full regression and standalone `tools/dassp_solver_test`.
