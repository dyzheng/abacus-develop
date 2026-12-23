# 2026-12-18 DASSP dense-λ vs 原两层 BFGS 约束 DFT 对比测试

## Test plan
1. 在良态约束算例 `27_LCAO_DS_S4_Z`、`28_LCAO_DS_S4_XY`、`26_LCAO_DS_S4_XYZ`
   上比较原两层 BFGS 与 DASSP dense-λ 的墙钟、对角化/外层求解次数、ETOT、Mi 和约束残差。
2. 为排除 OMP 线程造成的非确定性，用 `OMP_NUM_THREADS=1` 对三个标准算例做正确性对照；
   效率对照固定 `OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4` 串行执行。
3. 在病态约束算例上比较两者：重叠投影（Fe 原子移到 0.05,0.05,0.05）、
   小 gap（`smearing_sigma=1e-4`）、极端目标（±2.9 uB）。

## Test setup
- 二进制：`/root/abacus-develop/build_fix_cpu/abacus_basic_para`（当前工作区，含 warm-start 与 Jacobian cache）。
- 标准体系：`tests/17_DS_DFTU/{27_LCAO_DS_S4_Z,28_LCAO_DS_S4_XY,26_LCAO_DS_S4_XYZ}`，
  `scf_nmax=100`，`scf_thr=1e-6`；每对运行仅在 INPUT 中设置
  `sc_lambda_strategy bfgs|dassp`，其余输入一致；工作目录 `/tmp/compare_standard`。
- 正确性 OMP=1 工作目录：`/tmp/compare_28_omp1`、`/tmp/compare_*_omp1_*`。
- 病态工作目录：`/tmp/compare_patho`，基于 `27_Z`，`scf_nmax=80`；
  `overlap`、`smear`、`infeasible` 各跑 BFGS/DASSP，OMP=4。
- 记录：墙钟、`!FINAL_ETOT_IS`、末次 `Electron density deviation`、SCF 收敛标志、
  最终 Total Magnetism、`updateHk`/`elpa_solve`/`diag_hegvd`/`cal_mw_from_lambda` 调用数、
  DASSP `[dassp-dense]` qres 序列与最终 λ。

## Results

### 标准算例效率（OMP=4，串行）
| 算例 | 方法 | wall/s | ETOT/eV | 末 drho | SCF | updateHk | ELPA | diag_hegvd | cal_mw |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|
| 27_Z | BFGS | 26.73 | -6777.700980 | 2.25e-3 | NOT CONV | 1424 | 1424 | - | 355 |
| 27_Z | DASSP | **26.39** | -6777.701196 | 7.81e-4 | NOT CONV | 796 | 400 | 1280 | 99 |
| 28_XY | BFGS | 28.04 | -6777.701044 | 2.34e-4 | NOT CONV | 1656 | 1656 | - | 413 |
| 28_XY | DASSP | 28.06 | -6777.698475 | 3.97e-3 | NOT CONV | 796 | 400 | 1528 | 99 |
| 26_XYZ | BFGS | 28.34 | -6777.701370 | 1.59e-4 | NOT CONV | 1784 | 1784 | - | 445 |
| 26_XYZ | DASSP | 29.49 | -6777.701377 | 2.65e-4 | NOT CONV | 796 | 400 | 1440 | 99 |

- 标准算例 DASSP 的 99 个外步全部满足 `qres<1e-4`：
  27_Z max `9.47e-5` / median `3.97e-6`；28_XY max `9.97e-5` / median `1.90e-5`；
  26_XYZ max `9.70e-5` / median `2.49e-5`。
- 外层全 KS 求解从 BFGS 的 1424/1656/1784 次降到 DASSP 的 400 次
  （ELPA 0.28×/0.24×/0.22×），`cal_mw_from_lambda` 从 355/413/445 降到 99 次；
  但 DASSP 仍需 1280/1528/1440 次稠密对角化，墙钟在 4 线程下与 BFGS 基本持平
  （27_Z 略快、28_XY 持平、26_XYZ 慢约 4%）。

### 正确性对照（OMP=1）
| 算例 | BFGS ETOT/eV | DASSP ETOT/eV | \|ΔETOT\|/eV | BFGS drho | DASSP drho | DASSP qres max |
|---|---:|---:|---:|---:|---:|---:|
| 27_Z | -6777.700924 | -6777.701264 | 3.4e-4 | 8.19e-4 | 8.67e-4 | 9.47e-5 |
| 28_XY | -6777.701025 | -6777.700921 | 1.0e-4 | 2.53e-4 | 1.04e-3 | 9.50e-5 |
| 26_XYZ | -6777.701376 | -6777.701378 | 2.5e-6 | 3.46e-4 | 3.19e-4 | 9.96e-5 |

- 约束矩：DASSP 在所有标准算例均保持目标磁矩（27_Z z `±2.00000`；28_XY x `±2.0000`；
  26_XYZ 三分量 `≈±1.1550`），与 BFGS 的偏差在 1e-4 uB 量级。
- 28_XY 只约束 x/y，未约束 z：DASSP 的 z 分量约为 `-0.015/-0.008`，BFGS 约为
  `+0.002/-0.001`；这是未约束方向的路径差异，不是约束残差失败。
- OMP=1 下墙钟：27_Z 50.79 vs 52.26 s，28_XY 51.68 vs 53.37 s，
  26_XYZ 52.90 vs 55.43 s；DASSP 约慢 3–5%，但 ELPA 调用仍为 400 vs 1328–1736。
- 注意：这些标准输入在 `scf_nmax=100` 下均未达到密度收敛阈值（legacy 现象）；
  OMP=4 下 28_XY 的末态密度和 ETOT 对线程非确定性敏感，故正确性应以 OMP=1 对照为准。
  27_Z 的 BFGS/DASSP 末态 ETOT 仍差约 3e-4 eV，属于未收敛外层密度路径差异。

### 病态约束对照（OMP=4，scf_nmax=80）
| 算例 | 方法 | wall/s | ETOT/eV | 末 drho | SCF | Mi 约束状态 |
|---|---|---:|---:|---:|---|---|
| overlap | BFGS | 23.52 | -6455.377153 | 1.92e-5 | NOT CONV | z `±2.0000` |
| overlap | DASSP | **21.26** | -6455.376859 | 3.26e-5 | NOT CONV | z `±2.0000` |
| smear 1e-4 | BFGS | 84.93 | -6777.658311 | 5.10e-3 | NOT CONV | z `1.99997/-2.00006` |
| smear 1e-4 | DASSP | **49.25** | -6777.651877 | 7.45e-3 | NOT CONV | z `±2.0000` |
| infeasible ±2.9 | BFGS | 19.90 | -6777.531154 | 6.46e-6 | NOT CONV | z `2.90005/-2.89995` |
| infeasible ±2.9 | DASSP | **6.87** | -6777.531139 | 8.18e-7 | **CONVERGED** | z `2.89997/-2.90006` |

- overlap：墙钟 1.11×、ELPA 320 vs 1496、qres max `9.94e-5`，ETOT 差 `2.9e-4 eV`；
- infeasible：墙钟 2.90×，DASSP 23 外步即达到密度收敛，BFGS 跑满 80 步；
  ETOT 差 `1.5e-5 eV`，约束残差 ~`1e-5`；
- smear：墙钟 1.72×，ELPA 320 vs 14992，`cal_mw` 79 vs 3747；
  DASSP 在早期外步（含 outer 1–19 等约 20+ 步）出现 Broyden/线搜索未收敛，
  qres 最大 **0.517**，达到 max outer 15 步后回退；后续外步恢复并最终 qres `8.4e-6`。
  BFGS/DASSP 均未密度收敛，最终 ETOT 差 `6.4e-3 eV`，但 DASSP 保持 z 约束精确。

## Analysis
1. **良态体系效率和正确性**：DASSP 把完整 KS/ELPA 求解数压到 BFGS 的 0.22–0.28×，
   约束内层精确满足；当前加速（warm-start + Jacobian cache）后，4 线程墙钟与 BFGS 持平。
   OMP=1 下因稠密 λ 矩阵操作与重建 Hk，DASSP 反而稍慢 3–5%，瓶颈已从 ELPA
   转移到外层 `updateHk` 与 dense λ 求解，后续需要解析 χ₀、跨外层缓存 `Linv/Wk`。
2. **病态体系优势**：重叠投影、极端目标和极小 gap 下 DASSP 通常更快且约束投影更精确
   （尤其 infeasible 使 SCF 直接收敛、smear 保持 Mi 精确），符合 dense-λ
   固定 H 约束对角化的数值稳定性优势。
3. **正确性边界**：标准体系 ETOT 差在 `1e-4–3e-4 eV` 量级且外层密度均未收敛；
   28_XY 的线程敏感性说明不能仅凭一次 OMP=4 末态能量判定正确性。smear 早期
   Newton/Broyden 失稳（qres 0.517）是明确的算法健壮性缺口，不是外层物理多解。
4. DASSP 的数值稳定性收益主要体现在约束可行性/λ 求解，不消除外层电荷 SCF 的
   非收敛、分支选择和线程非确定性；这部分与物理/混合器/线程设置共享。

## Next steps
1. 为小 gap/病态响应增加 dense Newton 的全局化（解析 χ₀、Levenberg/trust-region、
   线搜索失败重算有限差分 Jacobian），避免早期 outer qres 失稳。
2. 固定线程数（OMP=1）运行最终正确性黄金回归，同时用 OMP=4 单独做效率基准；
   记录 drho 轨迹并把外层未收敛标记与约束收敛分开。
3. 在固定收敛密度（如 restart）或更严格外层预算下重复对照，区分 DASSP 内层误差
   与 BFGS/外层 SCF 路径差异。
4. 继续优化 DASSP 外层开销：缓存 `Linv/Wk`、减少每 outer 的 Hk 重建/稠密变换，
   目标是在 4 线程良态体系上稳定快于 BFGS 且不牺牲病态鲁棒性。

## Cost decomposition (OMP=4, timer leaves + residual other)

Timer note: `HSolverLCAO solve` contains `updateHk` and `hamiltSolvePsiK`;
`cal_mw_from_lambda` wraps the legacy inner KS solves; `Veff contributeHR` is
inside `updateHk`. The table below uses non-overlapping leaf buckets
(`updateHk`, `hamiltSolvePsiK`, `diag_hegvd`, `dm2rho`, `cal_veff`) and
`other = ESolver_KS runner - sum(buckets)` (outer control/mixing/constraint
wrappers and uncategorized timer overhead).

| Case | Method | runner/s | H build (grid part) | full KS diag (ELPA) | dense λ diag | dm2rho | other |
|---|---|---:|---:|---:|---:|---:|---:|
| 27_Z | BFGS | 26.33 | 12.47 (11.14) | 4.41 (4.12) | 0 | 7.40 | 1.37 |
| 27_Z | DASSP | 26.06 | 11.83 (11.02) | 1.22 (1.15) | 2.33 | 7.36 | 2.61 |
| 28_XY | BFGS | 27.70 | 12.87 (11.29) | 5.10 (4.77) | 0 | 7.52 | 1.52 |
| 28_XY | DASSP | 27.74 | 11.94 (11.08) | 1.23 (1.15) | 2.88 | 7.38 | 3.59 |
| 26_XYZ | BFGS | 28.02 | 12.75 (11.11) | 5.50 (5.14) | 0 | 7.45 | 1.61 |
| 26_XYZ | DASSP | 29.16 | 12.29 (11.42) | 1.28 (1.20) | 2.74 | 7.65 | 4.48 |

- Standard cases: grid part of H build (`Veff contributeHR`) is unchanged
  ~11.0–11.4 s. Full KS diag drops 4.41→1.22, 5.10→1.23, 5.50→1.28 s
  (ELPA calls 1424/1656/1784→400), replaced by dense `diag_hegvd`
  2.33/2.88/2.74 s and extra λ-solver/occ/transform overhead in `other`
  (+1.2–2.9 s). `dm2rho` ~7.4–7.7 s is unchanged and is now the largest
  single leaf alongside H build.
- Pathological cases: overlap saves full KS 4.58→0.99 s, spends 1.72 s dense
  (wall 23.52→21.26 s); smear saves full KS 46.23→1.00 s and H build
  22.12→9.73 s (14992→636 calls), spends 22.64 s dense due line-search probes
  (wall 84.93→49.25 s); infeasible converges in 23 outer vs 80, reducing H
  build 9.89→2.92 s and dm2rho 6.08→1.80 s (wall 19.90→6.87 s).

## Iteration-count comparison

| Case | Method | SCF outer | λ-active outer | inner optimizer steps (mean/max) | constrained trial diagonalizations | convergence |
|---|---|---:|---:|---|---:|---|
| 27_Z | BFGS | 100 | 99 | 227 (2.29/9) | 355 `cal_mw` / 356 HSolver (1424 ELPA) | 99/99 inner conv |
| 27_Z | DASSP | 100 | 99 | 213 dense Newton (2.15/9) | 320 eval_q (1280 `diag_hegvd`) | 99/99 qres<1e-4 |
| 28_XY | BFGS | 100 | 99 | 256 (2.59/9) | 413 `cal_mw` / 414 HSolver (1656 ELPA) | 99/99 inner conv |
| 28_XY | DASSP | 100 | 99 | 273 dense Newton (2.76/9) | 382 eval_q (1528 `diag_hegvd`) | 99/99 qres<1e-4 |
| 26_XYZ | BFGS | 100 | 99 | 272 (2.75/9) | 445 `cal_mw` / 446 HSolver (1784 ELPA) | 99/99 inner conv |
| 26_XYZ | DASSP | 100 | 99 | 240 dense Newton (2.42/10) | 360 eval_q (1440 `diag_hegvd`) | 99/99 qres<1e-4 |
| overlap | BFGS | 80 | 79 | 226 (2.86/23) | 373 `cal_mw` (1496 ELPA) | 79/79 inner conv |
| overlap | DASSP | 80 | 79 | 138 dense Newton (1.75/9) | 236 eval_q (944 `diag_hegvd`) | 79/79 qres<1e-4 |
| smear 1e-4 | BFGS | 80 | 79 | 1913 (24.22/100) | 3747 `cal_mw` (14992 ELPA) | 65/79 conv, 14 hit max |
| smear 1e-4 | DASSP | 80 | 79 | 568 dense Newton (7.19/15) | 3084 eval_q (12336 `diag_hegvd`) | 58/79 qres<1e-4 (max 0.517) |
| infeasible ±2.9 | BFGS | 80 | 79 | 128 (1.62/11) | 177 `cal_mw` (712 ELPA) | 79/79 inner conv; SCF 80 |
| infeasible ±2.9 | DASSP | 24 | 23 | 63 dense Newton (2.74/10) | 89 eval_q (356 `diag_hegvd`) | 23/23 qres<1e-4; SCF converged |

Notes: BFGS "inner optimizer steps" are `Step (Outer -- Inner)` lines; each
trial may issue multiple `cal_mw_from_lambda`/HSolver solves, so the trial
diagonalization count is given separately. DASSP "dense Newton" counts logged
nit lines; `eval_q` = `diag_hegvd` / nk(4) includes initial/line-search probes.

## Extended iteration test (27_Z, scf_nmax=300)

To test whether DASSP merely needs a larger iteration budget on an
unconverged standard case, both methods were rerun on `27_LCAO_DS_S4_Z` with
`scf_nmax=300` (OMP=4, otherwise identical inputs):

| Method | wall/s | last drho | last-20 drho range | SCF status |
|---|---:|---:|---|---|
| DASSP | 79.78 | 5.33e-3 | 3.56e-3 – 8.56e-3 | NOT CONVERGED |
| BFGS | 85.29 | 6.97e-3 | 5.04e-3 – 1.10e-2 | NOT CONVERGED |

Both enter a density-residual plateau/limit cycle around 5e-3–1e-2; increasing
the budget does not make the outer SCF converge. DASSP still has no guarantee:
its dense-λ solve enforces the moment constraint at fixed H, while the outer
density fixed-point iteration remains nonlinear and, for nspin=4, bypasses
the normal Broyden mixing in `esolver_ks_lcao.cpp`. Convergence therefore
requires a suitable outer density update/mixing and inner λ globalization,
not just a larger `scf_nmax`.
