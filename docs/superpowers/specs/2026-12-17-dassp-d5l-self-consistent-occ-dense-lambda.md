# 2026-12-17 DASSP D5l：自洽占据权重固定-H 稠密 λ 求解与完整 Fe₂ SCF 对照

- 分支：`dassp`（跟踪 `zdy/dassp`）
- 承接：`2026-12-17-dassp-d5k-kkt-criterion-and-dense-lambda.md` §5。
- 目标：在固定-H 稠密 `H_eff(λ)` 求解中加入**自洽展宽占据**（由 `H_eff` 本征值 +
  全局化学势给出，替代冻结 `occw`），并跑完整 SCF 与 BFGS 对照。

---

## 1. 测试计划

1. 在 `ABA_DASSP_DENSE_LAMBDA=1` 的 `eval_q(λ)` 中：
   - 对每 k 对角化 `Hk+ΣλWk`；本征值除以 `wk` 得物理能量；
   - 用与 ABACUS 一致的 smearing（`dspin_wgauss`：gaussian/MP/cold/FD，
     `sigma=PARAM.inp.smearing_sigma`）和全局二分化学势，使
     `Σ_k wk Σ_i f(ε_ki) = N_e`；
   - 由自洽占据构建 `D(λ)` 并计算 `Q_a(λ)=Tr(Wk_a D)`；
   - 保持 3 点有限差分 Jacobian + 阻尼回溯 Newton 求 `Q(λ)=b`。
2. 单外步（`scf_nmax=2`，outer=1）：检查 `qres`、`λ`、最终 KS `Mi`。
3. **完整 Fe₂ SCF**（`scf_nmax=100`）：`ABA_DASSP_LOOP=1
   ABA_DASSP_YSTEP=exact ABA_DASSP_DENSE_LAMBDA=1 ABA_DASSP_LOOP_ITERS=1`，
   对照 BFGS `FINAL_ETOT/Mi/耗时`。
4. 回归：单测与默认路径。

---

## 2. 测试设置

- 构建：`cmake --build build_fix_cpu --target abacus_basic_para -j8`（EXIT=0）。
- 单测：`tools/dassp_solver_test.cpp` → **51 PASS / 0 FAIL**（`-Wall -Wextra` 干净）。
- 用例：`/tmp/dassp_loop_fe2`（`27_LCAO_DS_S4_Z` + `sc_lambda_strategy dassp`，
  `scf_thr=1e-6`，`smearing_method gaussian`，`smearing_sigma 0.01`）。
- 完整 SCF 运行命令：
  `ABA_DASSP_LOOP=1 ABA_DASSP_LOOP_ITERS=1 ABA_DASSP_YSTEP=exact
   ABA_DASSP_BETA=20 ABA_DASSP_TAU=0.5 ABA_DASSP_DENSE_LAMBDA=1
   OMP_NUM_THREADS=4 mpirun -np 1 abacus_basic_para`

### 2.1 本轮代码改动

| 文件 | 改动 |
|---|---|
| `dassp_loop.cpp` | 新增 `dspin_wgauss`（与 Occupy::wgauss 一致：FD/cold/MP/gaussian）；`eval_q(λ)` 改为自洽全局化学势二分 + smearing 占据构造 `D(λ)`（保留有限差分 Jacobian + 阻尼 Newton）；计算 `nelec_phys` 作为约束目标 |

---

## 3. 结果

### 3.1 单外步（outer=1，ADMM 1 步）

```text
[dassp-inner] direct-write Mi: atom=0 Mi=2 target=2 atom=1 Mi=-2 target=-2
[dassp-dense] nit=0 qres=0.3825 lam=[0,0]             Q=[2.382,-2.369]
[dassp-dense] nit=1 qres=0.1826 lam=[0.0266,-0.0287]
[dassp-dense] nit=2 qres=0.1613 lam=[0.0401,-0.0459]
[dassp-dense] nit=3 qres=0.0102 lam=[0.0351,-0.0404]
[dassp-dense] nit=4 qres=8.10e-5 lam=[0.0350,-0.0400] Q=[2.00000,-1.99992]
[dassp-inner] final lambda[0]=0.0349882 Mi[0]=2
              lambda[1]=-0.0399924 Mi[1]=-1.99992
```

- 自洽占据加入后，Newton **4 步**收敛到 `qres=8.1e-5`、`Mi=±2`；
  此前冻结权重停滞在 `qres~0.03`。

### 3.2 完整 Fe₂ SCF（`scf_nmax=100`）与 BFGS 对照

| 路径 | FINAL_ETOT (eV) | 最终 Mi (uB) | 用时 | 备注 |
|---|---:|---|---:|---|
| BFGS 基线 | **-6777.7010**（历史/多次独立运行 -6777.7010～-6777.7011） | ±2.0000 | 26–32 s | legacy 也打印 `!!SCF IS NOT CONVERGED!!`（drho~6e-4） |
| DASSP dense-λ（本轮） | **-6777.701139** | **+1.999995 / -2.000003** | 43 s | 同样 `!!SCF IS NOT CONVERGED!!`，drho~5.65e-4 |

- DASSP 路径最终 λ 收敛到 **`[0.02411, -0.02433]` Ry/uB**（与 BFGS λ ~±0.024 一致），
  每外步 `qres~5e-6`；
- 能量与 BFGS 差 `~1.4e-4 eV`（运行非确定性/SCF 尾段量级），磁矩精确命中目标；
- `dspin_wgauss` 的 smearing 行为与 ABACUS `Occupy::wgauss` 一致（gaussian type=0）。

### 3.3 回归

- `tools/dassp_solver_test.cpp`：51 PASS / 0 FAIL。
- 主程序增量构建 EXIT=0；未设 `ABA_DASSP_*` 时默认路径不变。

---

## 4. 分析

1. **关键闭环**：固定-H 内层约束求解必须使用**自洽占据**（H_eff 本征值 + 全局化学
   势 + 展宽），冻结 `occw` 会限制可实现矩组合（D5k 的 qres~0.03 平台）。加入后
   `qres→8e-5`、λ 对称收敛到 BFGS 值，完整 SCF 与 BFGS 能量/磁矩一致。
2. **DASSP 单环与稠密 λ 的关系**：
   - 本轮的稠密 `H_eff(λ)` Newton 是**固定-H 约束对角化的精确求解器**（相当于
     干净固定-H 的 λ 优化），在 `run_dassp_lcao_inner` 中利用 DASSP 的 tilde 空间、
     `Wk` 约束、k 权重归一化与自洽占据实现；
   - ADMM 部分在本路径仅用于构建初始密度/诊断（`LOOP_ITERS=1` 即可），实际 λ/密度
     由稠密 Newton + 最终 KS 一致化给出；这是当前最稳定、可用的真实 LCAO 路径；
   - 真正的“密度层单环 ADMM 完全替代”仍需解决对偶/KKT 收敛与加权谱理论（后续）。
3. **费用**：完整 SCF 43s vs BFGS 26–32s（可接受；每次 outer 4 次左右对角化 ×
   4 k，串行稠密；后续可优化用解析 χ₀/避免重复对角化）。
4. **适用边界**：当前仅串行稠密、noncollinear nspin4/npol2、z-only 约束；
   未处理 MPI/多 k 分布式、nspin2、x/y 约束与力/应力。

---

## 5. 下一步（D5m）

1. **移除/精简 ADMM 占位**：在 `DENSE_LAMBDA` 路径里不需要先跑 ADMM 1 步构建；
   可直接用初始 DMK 构造 `(H,W)`、自洽占据 Newton 求 λ，然后 KS 一致化
   （即固定-H 约束对角化直接作为 `sc_lambda_strategy=alm/dassp` 内层）。
2. **推广**：支持 nspin=2、x/y/xyz 约束（W_AO 的 σ_x/σ_y 构造与自旋子相位）、
   多 k/MPI 分布式（可复用 ELPA/ParaV 或 gather dense）。
3. **性能**：用 `W_k` 的低秩/投影结构加速 Newton Jacobian（解析 χ₀ 或 Broyden），
   降低每外步对角化次数；避免每步重复折叠 `pre_hr`。
4. **产品化**：将 `ABA_DASSP_LOOP`+`DENSE_LAMBDA` 提升为正式 INPUT / 策略分支，
   默认保留 `bfgs`，失败回退；补 tests/17_DS_DFTU 用例（27_Z/28_XY/26_XYZ）
   与完整 CI 回归。
5. **继续 DASSP 纯单环研究**（可选）：以 KKT 残差判据 + Anderson/DIIS 加速对偶，
   或将密度层单环与自洽占据/投影结合，探索超越固定-H 对角化的收敛优势。

---

## 6. 本轮文件

- 修改：`source/source_lcao/module_deltaspin/dassp_loop.cpp`。
- 新增：本文件。
- 更新：`docs/superpowers/specs/deltap-development-log.md`（S6.147）。
