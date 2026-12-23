# 2026-12-17 DASSP D5k：KKT 收敛判据与固定-H 稠密 λ Newton（冻结占据局限）

- 分支：`dassp`（跟踪 `zdy/dassp`）
- 承接：`2026-12-17-dassp-d5j-kkt-multiplier-extraction.md` §5。
- 目标：
  1. 确认 `align` 不足以判定 KKT 收敛，提出用 KKT 残差 `res_kkt` 判停；
  2. 尝试固定-H 稠密对角化 + 阻尼 Newton 直接从 `H+λW` 求物理 λ（`ABA_DASSP_DENSE_LAMBDA=1`），
     观察冻结占据权重对可解性的影响。

---

## 1. 测试计划

1. **KKT 判据复查**：运行 `ABA_DASSP_KKT_LAMBDA=1`，记录 `align` 与 `res_kkt`
   随 exact-Y 迭代变化，验证 `align` 假收敛。
2. **稠密固定-H λ Newton**（`ABA_DASSP_DENSE_LAMBDA=1`）：
   - 在 tilde 基空间对每个 k 对角化 `H_eff(λ)=H_k+Σλ_aW_a`；
   - 把冻结占据权重 `occw`（降序）分配给最低 p 个本征态，构造 `D(λ)`，计算
     `Q_a(λ)=Tr(W_aD)`；
   - 以有限差分 Jacobian + 阻尼回溯 Newton 求 `Q(λ)=b`；
   - 支持可选 `ABA_DASSP_DENSE_WARM=1`（从 ADMM μhat 热启动）。
3. 真实 Fe₂（`scf_nmax=2`，outer=1，ADMM iters=1）比较：
   - `qres`、`λ`、最终 KS `Mi`、direct-write `Mi`；
4. 回归：默认路径/单测不变；构建通过。

---

## 2. 测试设置

- 构建：`cmake --build build_fix_cpu --target abacus_basic_para -j8`（EXIT=0）。
- 用例：`/tmp/dassp_loop_fe2`（`sc_lambda_strategy dassp`，`scf_nmax 2`）；
  `ABA_DASSP_LOOP=1 ABA_DASSP_YSTEP=exact ABA_DASSP_DENSE_LAMBDA=1
  ABA_DASSP_WRITE_DM=1`。

### 2.1 本轮代码改动

| 文件 | 改动 |
|---|---|
| `dassp_loop.cpp` | 新增 `ABA_DASSP_DENSE_LAMBDA`：固定-H 稠密对角化 + 残差阻尼 Newton（`occw` 冻结权重、支撑/权重分配、有限差分 Jacobian、回溯线搜索）；新增 `ABA_DASSP_DENSE_WARM`；最终 λ 优先使用 dense Newton 结果（opt-in） |

---

## 3. 结果

### 3.1 KKT 残差判据（from D5j 复查）

```text
it60  align=9.96e-5  res_kkt=0.0829
it200 align=3.33e-5 res_kkt=0.0379
it500 align=2.32e-5 res_kkt=0.0235
```

- `align<1e-4` 很早就满足，但 `res_kkt` 仍 O(0.1)→O(0.02)；确认 **align 不是
  KKT 收敛判据**，停止条件必须加入 `res_kkt`（或等价 λ/步长稳定）。

### 3.2 稠密固定-H λ Newton（从 λ=0，ADMM 仅 1 步）

```text
nit=0  qres=0.4938  lam=[0,0]            Q=[2.282,-2.494]
nit=1  qres=0.1967  lam=[0.0083,-0.0589] Q=[2.197,-1.832]
nit=2  qres=0.1746  lam=[0.0503,-0.0187] Q=[1.825,-2.165]
nit=3  qres=0.0878  lam=[0.0311,-0.0377] Q=[2.088,-2.036]
nit=4  qres=0.0701  lam=[0.0361,-0.0369] Q=[2.019,-2.070]
nit=9  qres=0.0355  lam=[0.0395,-0.0413] Q=[2.036,-1.995]
nit=14 qres=0.0301  lam=[0.0404,-0.0423] Q=[1.982,-2.030]
final KS Mi=[1.759,-2.004]
```

- 阻尼 Newton 把 `λ` 恢复到**近似对称**的 `[0.0404,-0.0422]`（ADMM μhat 为
  `[0.083,-0.146]` 不对称）；
- `qres` 从 0.49 降到 ~0.03 后停滞（残差在 ±0.03 间交替；`Q0+Q1≈-0.048≠0`），
  **这是冻结占据权重/固定谱导致的**：金属分数占据下，要同时满足 `M0=+2,M1=-2`
  必须允许占据随 λ 自洽重排（BFGS 正是通过 smearing/占据重排达到目标）；
- `direct-write Mi` 仍精确 =±2（ADMM 仿射投影允许谱变化），但对角化冻结谱的
  `D(λ)` 无法完全复现该密度 → 最终 KS 解仍有偏差。

---

## 4. 分析

1. **收敛判据**：`align<tol` 只代表 `Y` 与当前 X 步投影对齐，不代表 KKT；必须用
   `res_kkt`（或 `λ`/密度步长变化）作为 inner 收敛判据，否则会假收敛。
2. **λ 提取**：KKT-LS 与 dense fixed-H Newton 都能得到物理量级的 λ，且 dense 方法
   给出近似对称解；但冻结 `occw` 限制了可满足的矩组合（`Q0+Q1` 不可调），
   导致 qres 平台 ~0.03。
3. **下一步本质**：固定-H 约束求解必须让占据权重自洽更新（Fermi/展宽权重由
   `H_eff` 本征值重新计算，或多 k 全局化学势），或采用不含冻结谱的密度投影
   ADMM（当前 direct-write 路径）+ KKT 收敛判据/加速。

---

## 5. 下一步（D5l）

1. **占据自洽**：在 dense fixed-H 求解中用 `H_eff` 本征值 + smearing 重新计算
   占据权重（跨 k 全局归一 `N_e`，可用 `elecstate::calculate_weights`/Occupy 或
   简化 Fermi 函数），再做 λ Newton；验证 `qres→<1e-4` 且 `Mi→±2`。
2. **ADMM 加速**：若保留当前 `occw` 训练路径，需用 Anderson/DIIS 或 KKT-Newton
   对 Λ 加速，并将停止判据换为 `res_kkt`。
3. **完整 SCF**：λ/密度自洽后去掉 `scf_nmax 2`，启用 `ABA_DASSP_LOOP` 跑完整 Fe₂
   对照 BFGS `FINAL_ETOT/Mi`；最后 INPUT 化/回退。

---

## 6. 本轮文件

- 修改：`source/source_lcao/module_deltaspin/dassp_loop.cpp`。
- 新增：本文件。
- 更新：`docs/superpowers/specs/deltap-development-log.md`（S6.146）。
