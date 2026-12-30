# 2026-12-23: PW DASSP 改为子空间响应预条件的同步单外环实现

## 结论摘要

按“nbands 子空间用于局部响应、全 PW HSolver 负责真实波函数/密度更新”的建议修改后，
此前 PW ensemble 难以收敛的 6 个代表算例（含 nspin2/nspin4、xyz 约束、DFT+U）
**6/6 全部 SCF 收敛**：

- 能量与旧 PW DeltaSpin BFGS 基本重合（5/6 |ΔETOT| ≤ 0.033 meV，最大 0.318 meV）；
- 新方法的最终磁矩满足更严格的逐分量最大误差 `< sc_thr = 1e-4 μB`；
- 5/6 算例墙钟仅为旧方法的 `1.05–1.33x`，最慢的 xyz 三方向目标算例 14 为 `2.84x`；
- 所有新算例的 `HSolverPW::solve` 调用次数都等于 SCF 迭代步数，证明**每个外层只做一次
  全空间 HSolver，没有内层 λ BFGS 循环**；
- 子空间有限差分雅可比的小矩阵对角化总耗时仅 `0.04–0.56 s/全程`，不是主要耗时；
- LCAO `28_XY` ensemble 回归通过（OMP4 约 27 s，ETOT `-6777.7010311 eV` 不变）。

## 代码改动

### 新增同步 PW DASSP 步：`dassp_pw_step.cpp`
新增 `SpinConstrain<std::complex<double>>::run_dassp_pw_step(outer_step, drho)`，并在
`CMakeLists.txt` 注册、在 `spin_constrain.h` 声明。

每个外层流程：
1. 用 `cal_mi_pw()` 获取当前全空间磁矩（只用于日志和最终残差报告）；
2. 临时将 DeltaSpin λ/penalty 清零，在当前 `psi_t` 上用 `cal_hs_subspace` 构造纯
   `H0_sub`，用 `calculate_delta_hcc` 单位扰动构造 `W_sub`；随后恢复原势状态；
3. 在当前子空间内做 `Q_sub(λ)` 评估：`H_sub(λ)=H0_sub+Σ λ_a W_sub` 对角化、高斯
   展宽占据并全局二分化学势使电子数一致，再由 `Tr(W D)` 计算磁矩；
4. 对激活的约束分量用中心有限差分（`PW_DASSP_FDIFF` 默认 `2e-3 Ry/uB`）求 m×m
   雅可比 `J_sub` 并正则化求逆（`PW_DASSP_REG` 默认 `1e-2`）；
5. 以**当前 H_t 下的子空间残差** `r_step = Q_sub(λ_t) - b` 做一步预条件更新
   `Δλ = -B_eff r_step`，乘 `alpha`（`PW_DASSP_ALPHA` 默认 `1.0`）并用 `trust`
   （`PW_DASSP_SCCUT` 默认 `0.2 Ry/uB`）限制最大分量步长；可选跨外层 Broyden 修正
   `PW_DASSP_BROYDEN`（默认关闭 `0.0`）；
6. 更新 `lambda_`、清空 penalty，**返回 `true` 使正常全 PW HSolver 执行**。

### 入口与单外环语义：`deltaspin_pw.cpp`
- `sc_lambda_strategy=dassp` 时默认进入同步 λ 步；调用成功后返回 `false`，因此
  `skip_solve` 保持 `false`，在 `esolver_ks_pw.cpp` 下方执行正常 `HSolverPW`。
- 旧的固定子空间 matrix-ensemble 原型保留为显式对照模式：仅在 `ABA_ENSEMBLE=1`
  或 `PW_DASSP_MODE=ensemble` 时启用。
- `sc_scf_thr_mode=off` 或 threshold 未到阈值时不更新 λ，仍执行正常 HSolver。

### 收敛门：`chgmixing.cpp`
- 对 PW `sc_lambda_strategy=dassp` 的同步模式（非 legacy ensemble）扩展联合门控：
  在当前 SCF 外层 `conv_esolver` 初判为 true 时，重新调用 `cal_mi_pw()` 从**刚解出的
  全空间 ψ/wg** 计算磁矩，检查所有受约束分量的最大误差 `qres < sc_thr`；
  不满足时强制 `conv_esolver=false` 并记录 `qres` 后继续 SCF。
- 修复了只用前一次 HSolver 的滞后残差可能误判的问题。

## 调试过程中发现并修正的关键问题
- **不能拿“上一套 H 产生的 ψ 的 Mi”与“当前新 H 的 J_sub”组成牛顿步**：最初同步原型
  把 `r_full`（来自上一轮 ψ/wg）配 `J_sub`（来自当前 H_t），把密度混合导致的 H 变化
  混进了 λ 响应，导致振荡。改为在当前 H_t 的 `Q_sub(λ)` 模型上求牛顿步，并让随后的
  全空间 HSolver 在同一 H_t 上解新 λ；最终收敛再由刚解出的全空间 Mi 门控确认。
- **单步 trust 上限影响明显**：默认 `trust=0.05, alpha=0.8` 时 DFT+U 算例收敛慢/振荡；
  参数试扫后默认改为 `trust=0.2, alpha=1.0`，DFT+U nspin4 从未收敛降到约 12 个 DASSP
  步即收敛。

## 干净顺序基准（kpar=1, OMP=4, scf_nmax=100）

| 算例 | 状态（旧/新） | SCF 步数（旧/新） | wall（旧/新） | 加速比 wall | q_max 最终磁矩误差（旧/新） | ΔETOT（新-旧） |
|---|---|---:|---:|---:|---:|---:|
| 12_PW_DS_S2_Z | CONV / CONV | 13 / 16 | 3.68 / 4.23 s | 1.15x | 3.20e-5 / 1.23e-5 | -0.0034 meV |
| 15_PW_DS_S4_Z | CONV / CONV | 13 / 18 | 6.73 / 8.94 s | 1.33x | 3.03e-5 / 1.32e-5 | +0.0082 meV |
| 16_PW_DS_S4_XY | CONV / CONV | 13 / 14 | 6.84 / 7.19 s | 1.05x | 2.88e-5 / 4.00e-5 | +0.0270 meV |
| 14_PW_DS_S4_XYZ | CONV / CONV | 12 / 37 | 6.58 / 18.67 s | 2.84x | 4.28e-5 / 2.13e-5 | +0.0088 meV |
| 18_PW_DFTU_DS_S2_Z | CONV / CONV | 11 / 13 | 3.27 / 3.68 s | 1.12x | 1.87e-4 / 2.40e-5 | -0.3179 meV |
| 21_PW_DFTU_DS_S4_Z | CONV / CONV | 12 / 13 | 6.64 / 7.09 s | 1.07x | 7.45e-5 / 4.87e-5 | +0.0327 meV |

## 全空间 HSolver 与开销核对

| 算例 | 新 SCF 步数 | 新 `HSolverPW::solve` 调用次数 | 子空间 FD 小矩阵对角化总耗时 | 子空间步骤数（`pw_dassp.tsv`） |
|---|---:|---:|---:|---:|
| 12 | 16 | 16 | 0.05 s | 15 |
| 15 | 18 | 18 | 0.27 s | 17 |
| 16 | 14 | 14 | 0.20 s | 13 |
| 14 | 37 | 37 | 0.56 s | 36 |
| 18 | 13 | 13 | 0.04 s | 12 |
| 21 | 13 | 13 | 0.21 s | 12 |

`HSolver` 调用数与 SCF 步数逐一相等；第 1 个 SCF 做初始全空间解，之后每个外层做
一次同步 λ 步再加一次全空间解（因此 `pw_dassp` 行数为 SCF 步数减一）。第 14 号算例
效率差主要来自外层 SCF 步数偏多（37 vs 12），而不是子空间线性代数慢。

## 测试记录位置与看板

- 基准原始运行目录：`/tmp/pw_sync_v1_{12,15,16,14,18,21}_{old,new}`。
- 汇总 JSON：`/tmp/pw_dassp_sync_final_summary.json`。
- 看板 `docs/superpowers/specs/2026-12-23-dassp-ensemble-dashboard.html` 顶部已新增
  “新 PW 同步 DASSP 测试结果” 6 个收敛卡片（结构与逐外层 DRHO 对比曲线、步数/时间/
  ETOT 表），旧固定子空间矩阵 ensemble 卡片保留并标明为历史失败对照。
