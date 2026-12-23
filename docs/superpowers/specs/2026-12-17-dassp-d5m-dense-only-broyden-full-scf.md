# 2026-12-17 DASSP D5m：去除 ADMM 占位 + Broyden 稠密 λ 内层（完整 Fe₂ SCF）

- 分支：`dassp`（跟踪 `zdy/dassp`）
- 承接：`2026-12-17-dassp-d5l-self-consistent-occ-dense-lambda.md` §5。
- 目标：
  1. `ABA_DASSP_DENSE_LAMBDA=1` 时跳过 ADMM 迭代占位（`max_inner=0`），直接以
     固定-H 自洽占据稠密约束对角化作为内层；
  2. 稠密 λ Newton 的首步有限差分 Jacobian 之后改用 rank-1 Broyden 更新，降低
     对角化次数；
  3. 完整 Fe₂ SCF 回归对照 BFGS。

---

## 1. 测试计划

1. 在解析参数处：若 `ABA_DASSP_DENSE_LAMBDA` 设置则 `max_inner=0`（跳过 ADMM 循环，
   仍需构建 `(H̃,W̃)` 与 `nelec_phys`）。
2. 稠密 λ Newton：
   - 第 1 次迭代用 3 点有限差分构造 Jacobian；
   - 后续用秩-1 Broyden 更新 `J += (ΔQ−JΔλ)Δλ^T/||Δλ||²` 并对称化；
   - 残差回溯线搜索 + 自洽占据（`dspin_wgauss` + 全局化学势）。
3. 完整 Fe₂ SCF（`scf_nmax=100`）：
   `ABA_DASSP_LOOP=1 ABA_DASSP_DENSE_LAMBDA=1`（不再需 `LOOP_ITERS`），
   记录 `FINAL_ETOT`、最终 `Mi`、`λ`、每外步 Newton 迭代次数/`qres`、耗时。
4. 回归：`tools/dassp_solver_test.cpp`（51 断言）、主程序构建、默认路径不变。

---

## 2. 测试设置

- 构建：`cmake --build build_fix_cpu --target abacus_basic_para -j8`（EXIT=0）。
- 单测：`g++ -std=c++14 -O2 -Wall -Wextra -I source tools/dassp_solver_test.cpp`
  → **ALL PASS (0 failures)**。
- 用例：`/tmp/dassp_loop_fe2`（`27_LCAO_DS_S4_Z` + `sc_lambda_strategy dassp`，
  `scf_nmax=100`，`scf_thr=1e-6`）。

### 2.1 本轮代码改动

| 文件 | 改动 |
|---|---|
| `dassp_loop.cpp` | `ABA_DASSP_DENSE_LAMBDA` 自动置 `max_inner=0`（跳过 ADMM）；稠密 λ Newton 改为首次有限差分 Jacobian + 后续 rank-1 Broyden 更新（含对称化） |

---

## 3. 结果

### 3.1 完整 Fe₂ SCF（纯 dense-λ 路径，无 ADMM 循环）

```text
!FINAL_ETOT_IS -6777.700957408696 eV
Total Magnetism: Fe  +2.000070 / -1.999986 uB
TOTAL Time: 40 s
```

- 典型外步 Newton（Broyden）：
  ```text
  nit=1 qres=0.2035 lam=[0.03269,-0.03294]
  nit=2 qres=0.0976 lam=[0.01740,-0.01728]
  nit=3 qres=0.0328 lam=[0.02224,-0.02236]
  nit=4 qres=0.0138 lam=[0.02488,-0.02501]
  nit=5 qres=0.00115 lam=[0.02411,-0.02422]
  nit=6 qres=7.01e-5 lam=[0.02416,-0.02428] Q=[2.00007,-1.99999]
  ```
- 对照 BFGS 基线：
  - BFGS：`FINAL_ETOT ≈ -6777.7010`（历史/多次运行 -6777.7010～-6777.7011），
    `Mi=±2.0000`，26–32 s；
  - dense-λ：`-6777.700957 eV`（差 ~`4e-5`–`1e-4 eV`），`Mi=±2.0000`，40 s；
  - 最终 `λ=[0.02416,-0.02428] Ry/uB`（与 BFGS ~±0.024 一致），每外步 `qres~7e-5`。
- 与 D5l 相比：去掉了 ADMM 占位；Broyden 后每外步 6 次 Newton 评估（首次含有限
  差分探针）；总时间从 43s 略降至 40s（主要耗时仍在 Hamilton/网格/HSolver 的外层流程）。

### 3.2 回归

- `tools/dassp_solver_test.cpp`：51 PASS / 0 FAIL，`-Wall -Wextra` 干净。
- 主程序增量构建 EXIT=0；未设 `ABA_DASSP_*` 时默认路径不变。

---

## 4. 分析

1. **dense-λ 路径成为可用内层**：自洽占据 + Hilbert–Schmidt KKT/Newton 求解在真实
   非共线 Fe₂ 上稳定收敛到 BFGS 同一物理结果（能量/磁矩/λ 一致），不再依赖
   ADMM 占位；DASSP 的 tilde 空间、`W_k` 约束、k 权重归一化与配对继续复用。
2. **Broyden 更新有效**：仅首步有限差分，后续秩-1 更新即可在 6 步内达 `qres~7e-5`；
   若后续需要更严格 `sc_thr`，可加入收敛后一次有限差分修正或减小残差线搜索容差。
3. **仍存边界**：
   - 仅支持串行稠密、nspin=4/npol=2、z-only 约束；
   - 每外步重复折叠 `pre_hr` 构建 `W_k`，可缓存/复用；
   - 最终 SCF 仍打印 `!!SCF IS NOT CONVERGED!!`（与 legacy 相同怪癖：drho 停留在
     ~1e-3，但 ETOT/Mi 已收敛到 BFGS 结果）。

---

## 5. 下一步（D5n）

1. **推广约束分量**：构造 `W_{a,x/y/z}=σ_α⊗P_a`（交错自旋子布局 + 复相位/赝自旋
   验证），在 `28_LCAO_DS_S4_XY` / `26_LCAO_DS_S4_XYZ` 上验证 dense-λ 完整 SCF。
2. **推广 nspin=2（共线）**：使用 `double`/自旋相关 tilde 变换与 `cal_mw` 的
   `±λ_z` 约定；在 `24_LCAO_DS_S2_Z` 对照 BFGS。
3. **性能/缓存**：缓存折叠的 `W_k`/Cholesky `Linv`（仅当 DFT 密度变化时重建 `H_k`），
   用解析 χ₀ 或更少探针加速 Newton；大体系/多 k 采用分布式/子空间方案。
4. **产品化**：把 `ABA_DASSP_LOOP`/`DENSE_LAMBDA` 提升为正式 INPUT 策略分支
   （默认 `bfgs` 不变，失败回退），补 `tests/17_DS_DFTU` 回归（27/28/26/24）与文档。

---

## 6. 本轮文件

- 修改：`source/source_lcao/module_deltaspin/dassp_loop.cpp`。
- 新增：本文件。
- 更新：`docs/superpowers/specs/deltap-development-log.md`（S6.148）。
