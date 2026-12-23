# 2026-12-17 DASSP D5d：能量尺度归一化、度量约束投影与线搜索

- 分支：`dassp`（跟踪 `zdy/dassp`）
- 承接：`2026-12-17-dassp-d5c-occupation-metric-and-diagnostics.md` §5。
- 目标：按 D5d 计划实现
  1. 以 `E_scale=max|ε̃|` 无量纲化梯度与 β；
  2. 度量约束切向投影 `dir=R(G)−Σα R(W_a)`（`K_ab=<W_a,R(W_b)>`），保证
     `<G,dir>≥0` 且 `dir` 严格满足全部仿射约束；
  3. 增广 Lagrangian 的二次模型最优步长 + 回溯线搜索；
  4. 初始 Y 先投影到约束可行集（修复“不可行当前点做线搜索”的逻辑错误）。

---

## 1. 测试计划

1. 缩放：`H_s=H̃/E_scale`、`ev_s=ev/E_scale`、`β` 无量纲；物理 λ 最后乘回
   `E_scale`。
2. 度量约束投影：预计算 `K_ab=Σ_k<W_a,R(W_b)>`（含核 `I`）与 `R(W_b)`；
   每步 `Rg=R(G)`、`Kα=<W,Rg>`、`dir=Rg−Σα R(W)`。
3. 初始可行性：构建 W/Mext 后先 `affine_project_Y(Yk)`；每步尝试
   `Ynew=Π_aff(Y−η dir)`，以缩放的增广 Lagrangian 评估回溯；初始 η 取二次模型
   最优 `dotGR/(β||dir||²)` 与信赖域 cap 的较小者。
4. 真实 Fe₂（`scf_nmax=2`，outer=1）测试：记录 `energy_scale/align/feas/normR/
   normG/dotGR/obj/objScaled/μ/ feasP(debug)`；回归单测与默认路径。

---

## 2. 测试设置

- 构建：`cmake --build build_fix_cpu --target abacus_basic_para -j8`（EXIT=0）。
- 运行：`/tmp/dassp_loop_fe2`，`ABA_DASSP_LOOP=1`，`scf_nmax 2`；
  参数扫描 β={1,3,5,20,500}、τ={0,0.2,0.5,1}、trust、eps_reg、METRIC。
- 默认回归：`/tmp/dassp_alm_fe2`（无 env）。

### 2.1 本轮代码改动

| 文件 | 改动 |
|---|---|
| `dassp_loop.cpp` | 新增 `Hsk/ev_scaled`、`e_scale` 缩放；初始 `affine_project_Y`；新增 `W_ext={W_a,I}` 的 `RWext`/`Kmetric` 与度量约束方向 `dir`；`G` 改用 `Hsk` 与缩放 μ；模型最优 η + 回溯线搜索；物理 λ 写回乘 `e_scale`；新增 `feasP/QP0` 与线搜索调试输出（`ABA_DASSP_DEBUG`） |

---

## 3. 结果

### 3.1 正确定位并修复的问题

1. **线搜索基准必须可行**：此前从不可行初始 Y（矩残差 0.199）比较 `L_trial`，
   导致所有步被拒/回退；先做初始 `affine_project_Y` 后 `feas~1e-15`。
2. **度量约束方向**：把 `R(G)` 再投影到约束切空间（`K_ab=<W_a,R(W_b)>`），
   使 `dir` 满足 `<W_a,dir>≈1e-16`，且实测 `dotGR=<G,dir>>0`；
   动力学从“非下降/振荡”转为严格下降方向。
3. **二次模型最优步长**：`eta_opt=dotGR/(β||dir||²)` 解决了固定 `trust` 下
   回溯 8 次仍找不到下降点（步长被罚项曲率限制）的问题。

### 3.2 真实 Fe₂ 结果（D5d 当前状态）

```text
[dassp-inner] outer=1 energy_scale=35.5077
it=0 align=0.00507 feas=6.7e-16 eta=0.00229 normR=0.272 normG=5.416
     dotGR=+0.00340 obj=-51.563 objScaled=-1.452 mu0=0.390 mu1=-0.473
it=9 align=0.00499 ... mu0=1.009 mu1=-1.237
it=29 align=0.00497 ... mu0=2.380 mu1=-2.933
[debug] it=0 feasP=0.142138 QP0=0.567638
        it=14 feasP=0.13513  QP0=0.566589
```

- `align` 首步被初始仿射投影设为 ~0.005，随后几乎不变（0.0049–0.0051），
  远未达到 `1e-4`；`feas` 精确、`dotGR>0`、`obj` 恒定（下降极小）。
- `μhat` 线性增长（物理值到 ~2–3 Ry/uB，远大于 BFGS 的 ~0.024 Ry/uB）；
  `P` 的矩可行性 `feasP` 从 0.142 仅缓降到 0.135，说明**对偶 Λ 在增长但 P
  的约束矩几乎不动**（固定权重 P 难以通过当前 Λ 路径到达目标），Λ 持续被
  `Y−P` 驱动而发散。
- 4000 步级联也未改善（300 步：align→0.053、μ→2.95；τ=0.2/0.5/1 与
  β=1/3/5/20 均同型）。
- 默认路径/单测未受影响；主程序构建 EXIT=0。

---

## 4. 分析

1. **下降性与可行性已修好**：现在 `dir` 严格切向、`<G,dir>≥0`、线搜索只接受
   增广 Lagrangian 下降步；`feas=1e-15`。问题不再是“步方向/尺度错误”。
2. **真正阻塞点：固定权重 P 流形与约束目标的兼容性/Λ 反馈**：
   - `feasP≈0.14` 表明初始 P 不满足目标；`P=X W X†` 用冻结 `wg` 排序作为谱;
     `Λ` 通过 `A=Y+Λ/β` 旋转子空间，但实测 P 的矩变化极慢，同时 `Y−P`
     的约束法向部分使 `Λ` 线性增长，`μhat` 被 Λ 污染而失去物理意义。
   - 可能原因：固定占据权重是金属无约束态的分数占据，目标局域矩需要不同
     占据（smearing/自旋占据重新分配），固定权重子空间的可达矩范围不足；
     或 `Wtilde`/约束符号与 Htilde 的配对需要再核对（BFGS λ 0.024 vs 我们的
     μ 增长到 >1）；或 ADMM 对偶步长/阻尼在 `Y` 单步梯度近似下不匹配
     （Y 未真正最小化，Λ 累积无界）。
3. **下一步必须先做可达性检验**：对固定权重 P，求解/采样
   `max/min Tr(W_a P)`（在 `P=X W X†` 流形上），确认目标 `±2` 是否在可达谱域内；
   若不可达，则必须让占据权重随迭代更新（如 `P` 的权重取当前 A 的谱投影或
   允许对角占据自由度），或改用 `w_k*rank-p projector` 表示；同时检查
   `H_eff` 约束项在 AO/DMK 转置约定下是否应为 `λ W^T`（BFGS 一致性校验）。

---

## 5. 下一步（D5e）

1. **P 可达性检验（优先）**：在 Fe₂ outer=1 上数值最大化 `Tr(W_a P)` 与约束
   组合，判断冻结 `wg` 谱是否无法满足 ±2；若是，引入占据权重更新或
   `rank-p`（每 k 取整数占据，按 `wk` 缩放）方案。
2. **Λ 不增长/不污染**：不在 G 投影中把 `β(Y−P)`/Λ 混入物理 μ；改为在固定 P
   下先精确解 Y 子问题（或至少做多步 Y 迭代到 KKT），再按收敛帧更新 Λ；
   或用标准 ADMM 的对偶 γ=Λ/β 与线搜索联动，防止 `μhat` 随 Λ 无界增长。
3. **一致性校验**：用 `λ=0.024 Ry/uB` 的 BFGS 解代入验证
   `H+λ W^T` 与 `H+λ W` 的差异/约束矩符号；确认 `W_D=W_AO^T` 配对与最终
   DeltaSpin 算子施加方向一致。
4. **矩阵模型复现**：构造带分数占据 + k 权重的 toy，复现“固定权重不可达/
   μ 增长”现象并验证权重更新方案；通过后再回 Fe₂。

---

## 6. 本轮文件

- 修改：`source/source_lcao/module_deltaspin/dassp_loop.cpp`。
- 新增：本文件。
- 更新：`docs/superpowers/specs/deltap-development-log.md`（S6.139）。
