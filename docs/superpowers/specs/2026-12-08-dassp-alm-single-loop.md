# 2026-12-08 — DASSP 约束单环的工程化替代：ALM 单环（sc_lambda_strategy=alm）

对应：`2026-12-08-dassp-scf-single-loop-refactor-design.md`、`2026-12-08-dassp-s2b-e2e-skeleton-validation.md`。
提交：本文件随 ALM 实现一起入档。

## 1. 测试计划
1. 在 `module_deltaspin` 落地"约束嵌入 SCF 的 ALM 单环"：每 SCF 迭代注入
   `v_con=Σ_a[μ_a+k(Q_a−t_a)]W_a`、更新 `μ_a+=(k/(1+k))(Q_a−t_a)`、`update_lambda()` 让 H 生效、
   SCF 照常 solve（无嵌套 λ 循环）。新增 `sc_lambda_strategy=alm` + INPUT `sc_alm_k`。
2. 在非共线 Bcc-Fe₂（`27_LCAO_DS_S4_Z`，目标 ±2.0）上扫描 k，与 BFGS 基线对照：
   收敛轨迹 maxres、FINAL_ETOT、绝对磁矩。

## 2. 测试设置
- 构建：`cmake --build build --target abacus_basic_para -j14`，EXIT=0。
- 用例：`tests/17_DS_DFTU/alm_fe2_s4`（27_Z 的 alm 版，`sc_lambda_strategy alm`）。
- 运行：`OMP_NUM_THREADS=4 mpirun -np 1 abacus_basic_para`；k 用 `sc_alm_k` 或 env `ABA_ALM_K`。
- BFGS 基线：legacy 27_Z `FINAL_ETOT=-6777.701043903311 eV`。

## 3. 结果

| k | maxres 轨迹 | FINAL_ETOT (eV) | 绝对磁矩（目标 4.0） |
|---|---|---|---|
| **0.05** | 2 → 0.52(10) → 0.065(30) → ~0.01–0.09（振荡） | **-6777.6998 / -6777.7019** | 4.18（每原子 ~2.09） |
| 0.15 | 2 → 0.63 → 0.51（平台） | -6777.580 | 4.18 |
| 1.0 | 2 → 2.8 → 4.7 → 发散 | -6768 | 8.9 |

- k=0.05：maxres 单调下降到 ~0.01–0.09 区间振荡；ETOT 与 BFGS 差 ≤ ~1.3e-3 eV；
  绝对磁矩 4.18（每原子 ~2.09，目标 2.0，偏 ~0.09 μB）。
- k≥0.15 变刚（平台）；k=1 发散。固定 k 的对偶上升对刚度敏感。
- 说明：legacy 27_Z 也打印 `!!SCF IS NOT CONVERGED!!`（既有 DeltaSpin/autotest 怪癖）。

## 4. 分析
- **ALM 单环可行**：在正常 SCF 内完成（无外层重复 SCF），能量与 BFGS 一致到 ~1e-3 eV
  表明收敛到同一约束解；这是"DASSP 单环目标"的**工程化实现**（度量交给 SCF 混合），
  规避了忠实 DASSP 密度梯度移植的 Fock↔密度度量失配（见 §S6.123）。
- **限制**：固定 k 的对偶上升不把力矩压到严格阈值 `sc_thr=1e-4`（振荡 ~0.01–0.09），
  且对 k 敏感。需 **χ 自适应 k（复用 `mu_solver` secant/信赖域）** 以在保持稳定的同时收紧收敛。
- 能量一致而磁矩略偏：约束极小附近能量平稳，故 ETOT 对 ~0.1 μB 的力矩误差不敏感。

## 5. 下一步
1. 把固定 k 换成 χ 自适应：`k_a = kappa_target/|dQ_a/dμ_a|`（secant 测 χ）+ 信赖域，
   目标把 maxres 压到 < sc_thr 且 SCF 稳定。
2. 与 BFGS 对照"收敛所需 SCF 步数 / 每原子 M 轨迹 / ETOT"，给出效率对比。
3. 扩展到 28_XY / 26_XYZ（横向/全矢量）与 nspin=2；回归保障 bfgs 路径字节一致。

---

## 6. 自适应 k 尝试（2026-12-08，负结果，已撤回）

目标：把固定 k 换成 `k_a=κ/|dQ_a/dλ_a|`（逐迭代 secant 估 χ）+ 阻尼 `α=1/(1+k|χ|)`，把 maxres 压到 `< sc_thr`。
实现（未提交，已回退）：在 `run_alm_scf_step` 里用相邻两步 `(v,Q)` 差商估 χ，反推 k，带阻尼对偶步。

实测 `alm_fe2_s4`（非共线 Bcc-Fe₂，目标 ±2.0）：
- κ=0.5：发散（maxres→11.8，|M|→18.7，ETOT −6122）。
- κ=0.2：发散（maxres→15.8，|M|→19.5）。
- κ=0.1：振荡不收敛（maxres 0.21→0.057→0.27→0.065，|M| 5.23，ETOT −6777.79）。

根因：**SCF 反馈下逐迭代 `(v,Q)` 差商估 χ 噪声大/符号翻动**，`k=κ/|χ|` 过冲 → 对偶步失稳。
固定小 k（0.05）反而稳定（在 SCF 混合半径内）。

处置：回退到**固定 k=0.05**（已提交 `81ee8ce19`，maxres ~0.01–0.09、ETOT 与 BFGS Δ≤1.3e-3 eV）。
结论：可靠的 χ 自适应**不能**用逐迭代 secant，需要像 `mu_solver` 那样用**专门 probe 测 χ + 信赖域/rollback**，
或在**外层（SCF 收敛帧）**更新 μ 与 k，而非每 SCF 迭代。
