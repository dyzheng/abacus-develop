# DASSP 在 accel 分支上的实现与同样测试结果（2026-12-30）

## 分支与范围说明

- 基准分支：`zdy/accel`，基点 commit `79381d303`（`zdy/accel` 最新）。
- 该分支与 `zdy/dassp` 差异很大：merge-base 为 `f4548f424`，`zdy/accel` 独有 289 个提交，
  `dassp` 分支独有 440 个提交；`accel` 原本**完全没有** `dassp_loop.cpp` 或 PR #20 矩阵 ensemble，
  仅支持 `sc_lambda_strategy=bfgs/linear_scan`，且 DeltaSpin 模板已改为 `SpinScalar<TK>` 支持单精度。
- 因此本次在 `accel-dassp` 分支（基于 `zdy/accel`）实现了**与 `dassp` 分支 PW 同步 DASSP 相同思想的
  单外环 λ-DASSP，并同时支持 PW 和 LCAO**（子空间响应预条件 + 每外层一次 λ 更新 + 正常全空间 HSolver），
  而不是直接硬合并 PR #20 的 4678 行矩阵 ensemble（后者依赖 `dassp` 分支特有的类成员/接口）。

## 代码改动

1. 输入参数：`sc_lambda_strategy` 允许 `dassp`（输入说明和合法性检查同步更新）。
2. PW 同步 DASSP：`source/source_lcao/module_deltaspin/dassp_pw_step.cpp`（移植自
   `dassp` 分支 `c29344959` 验证过的实现，默认 `alpha=1.0, trust=0.2 Ry/uB`）：
   - 新鲜子空间纯 `H0_sub` 与 `W_sub`，`Q_sub` 全局电子数一致的高斯展宽占据；
   - 中心有限差分 m×m 雅可比正则化求逆；一步阻尼/trust λ 更新；
   - 返回让正常全 PW HSolver 执行（`skip_solve=false`）。
3. LCAO 同步 DASSP：新增 `dassp_lcao_step.cpp`（默认 `alpha=0.8, trust=0.05 Ry/uB`）：
   - 用实际 `H(k)` 对单位 λ 扰动的差值构造与算符完全一致的 `W_ao`，再做 Cholesky 正交变换
     到 tilde 基（Linv），在该正交基做同样的 `Q_sub`/雅可比计算和一步 λ 更新；
   - 随后正常执行 `HSolverLCAO`（无内层 BFGS λ 循环）。
4. 收敛门：在 `chgmixing.cpp` 对 `sc_lambda_strategy=dassp`（PW/LCAO nspin4）在候选密度收敛帧
   重新计算刚解出波函数/密度对应的磁矩，要求受约束磁矩最大误差 `< sc_thr`，否则继续 SCF。
5. 修复 `accel` 分支原有的旧 DeltaSpin BFGS 基线崩溃：`cal_mw_from_lambda.cpp` 和
   `update_psi_charge` 的 LCAO 提前返回分支漏调 `timer::end`，导致第二次进入 timer 抛
   `runtime_error: timer::start ...` 使 BFGS abort（rc=-6）。补上两处 `timer::end` 后，
   同分支旧 BFGS 可正常作为对照运行。

## 测试结果环境

- 新编译二进制：`/tmp/opencode/abacus-dassp-accel/build_cpu/abacus_basic_para`；
- 测试条件：`kpar=1, OMP_NUM_THREADS=4, OPENBLAS_NUM_THREADS=4, scf_nmax=100`，顺序运行；
- 对照：`bfgs`（同二进制旧 DeltaSpin BFGS）vs `dassp`（本次实现）；
- 数据文件：`/tmp/accel_dassp_clean_suite.json`（默认阈值 + LCAO + 力），
  `/tmp/accel_pw_tight_summary.json`（PW 收紧阈值 + 力）。

## 1. PW 默认阈值（sc_thr=1e-4, scf_thr=1e-6，cal_force=1）

6/6 旧 BFGS 与 6/6 新 DASSP 全部收敛：

| 算例 | SCF 步数（旧/新） | wall（旧/新） | 新/旧 wall 比 | ΔETOT（新-旧） | max\|ΔF\| (eV/Å) | 新 HSolver 调用/SCF 步 |
|---|---:|---:|---:|---:|---:|---:|
| 12 nspin2 Z | 13 / 15 | 3.58 / 3.93 s | 1.10x | -0.038 meV | 0.01475 | 15/15 |
| 15 nspin4 Z | 19 / 21 | 9.79 / 10.80 s | 1.10x | +0.050 meV | 0.02674 | 21/21 |
| 16 nspin4 XY | 19 / 19 | 9.59 / 9.69 s | 1.01x | -0.011 meV | 0.00336 | 19/19 |
| 14 nspin4 XYZ | 25 / 25 | 12.40 / 12.50 s | **1.01x** | -0.055 meV | 0.00687 | 25/25 |
| 18 DFT+U nspin2 | 11 / 14 | 3.27 / 3.88 s | 1.18x | -0.470 meV | 0.01640 | 14/14 |
| 21 DFT+U nspin4 | 12 / 13 | 6.84 / 7.19 s | 1.05x | +0.299 meV | 0.00176 | 13/13 |

对比 `dassp` 分支结果：
- 在 `dassp` 分支上旧 BFGS 对 14_XYZ 只需 12 步、新同步 DASSP 要 37 步（wall 比 2.84x）；
- 换到 `accel` 分支后，**旧 BFGS 自身对 14_XYZ 也变成 25 步**，新 DASSP 同为 25 步，
  新/旧 wall 比从 2.84x 降到 **1.01x**；16_XY 也接近持平（19 vs 19，wall 1.01x）。
- 这说明加速分支自身的 SCF/混合改动同时影响了旧 BFGS 和新 DASSP 的外层收敛；新 DASSP 在
  accel 上的相对效率明显更稳，且与旧 BFGS 几乎一致。

## 2. PW 收紧阈值（sc_thr=1e-5, scf_thr=1e-8）

同样 6/6 全部收敛；收紧后能量更接近、新算法在 15/16/14 上比旧 BFGS 更快：

| 算例 | SCF 步数（旧/新） | wall（旧/新） | wall 比 | q_max 最终磁矩误差（旧/新） | ΔETOT（新-旧） | max\|ΔF\| (eV/Å) |
|---|---:|---:|---:|---:|---:|---:|
| 12 | 15 / 17 | 4.13 / 4.58 s | 1.11x | 3.08e-6 / 3.88e-6 | -0.0003 meV | 0.00075 |
| 15 | 22 / 24 | 12.30 / 12.05 s | **0.98x** | 3.92e-6 / 3.55e-6 | -0.0036 meV | 0.00312 |
| 16 | 23 / 21 | 12.50 / 10.40 s | **0.83x** | 3.08e-6 / 1.66e-6 | +0.0002 meV | 0.00086 |
| 14 | 33 / 27 | 15.96 / 13.31 s | **0.83x** | 3.31e-6 / 2.29e-6 | +0.0038 meV | 0.00360 |
| 18 | 14 / 17 | 4.28 / 4.58 s | 1.07x | 5.83e-6 / 4.44e-6 | +0.0010 meV | 0.00035 |
| 21 | 14 / 15 | 7.84 / 8.34 s | 1.06x | 8.65e-6 / 9.27e-6 | +0.0325 meV | 0.00032 |

## 3. LCAO 测试

### LCAO Fe2 ecut100（旧 BFGS 在 dassp 分支可收敛的难例，target ±2）

在补上 accel 原有 timer 泄漏后，同二进制对照：

| 方法 | 状态 | SCF 步数 | wall | ETOT/eV | max\|ΔF\| (eV/Å) |
|---|---|---:|---:|---:|---:|
| 旧 BFGS（accel） | CONVERGED | 29 | 38.84 s | -6773.088077369 | — |
| 新同步 DASSP（accel） | **CONVERGED** | **25** | **33.87 s** | -6773.088077244 | **0.00044** |

- ETOT 与旧差约 `0.00013 meV`（`1.3e-7 eV`），力差约 `4.4e-4 eV/Å`；
- 在 `dassp` 分支上，LCAO 矩阵 ensemble 对同一体系需 191 split 步 / 165 s 才过门；
  在 `accel` 上同步 λ-DASSP **25 步 / 33.9 s 即收敛，且比同分支旧 BFGS 更快（0.87x）**。

### LCAO ecut20 标准 28/27/26（sc_thr 与 scf_thr 1e-6）

在 100 步预算下，旧 BFGS 和新同步 DASSP **均未达到 SCF 收敛**（与 `dassp` 分支旧 BFGS 在
ecut20 1e-6 下不收敛的现象一致）：

| 算例 | 旧 BFGS 状态 / ETOT | 新同步 DASSP 状态 / ETOT |
|---|---|---|
| 28_XY | NOT CONVERGED，-6777.701043 | NOT CONVERGED，-6777.701248 |
| 27_Z | NOT CONVERGED，-6777.701009 | NOT CONVERGED，-6777.701043 |
| 26_XYZ | NOT CONVERGED，-6777.701560 | NOT CONVERGED，-6777.704141 |

所以 LCAO ecut20 严格 1e-6 仍是双方共同的收敛难点（可用 scf_thr=1e-4 控制等确认）；

## 4. 跨分支基线差异说明

`accel` 基线旧 BFGS 的 ETOT 与 `dassp` 分支旧 BFGS 有系统性小偏移：
- 无 DFT+U Fe2：约 `-6369.1982` vs `-6369.1995 eV`（差约 `+1.26 meV`）；
- DFT+U Fe2：约 `-6360.555` vs `-6360.558 eV`（差约 `+2.5 meV`）。

因此算法精度比较应优先看**同一分支同一二进制内**的 old/new 差（上表），跨分支差主要反映
accel 分支包含的 XC/非共线混合等基础改动。默认阈值下部分 PW 的 ΔETOT/ΔF 偏大（如 18 差 0.47 meV、
力差 0.016），收紧 `sc_thr=1e-5, scf_thr=1e-8` 后 18 的 ΔETOT 降到 `0.001 meV`、力差降到 `0.00035 eV/Å`，
证明默认阈值差异主要来自磁矩/U 占据残余敏感性。
