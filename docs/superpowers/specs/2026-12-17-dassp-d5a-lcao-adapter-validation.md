# 2026-12-17 DASSP D5a：真实 LCAO adapter 数据通路验证（只读）

- 分支：`dassp`（跟踪 `zdy/dassp`）
- 承接：`2026-12-17-dassp-d4b-diagonal-occupation-response.md` §5 的 D5 主任务。
- 本轮定位：D5 的第一步——在真实 LCAO 非共线 Bcc-Fe₂ 数据上把 **adapter 所需的全部
  矩阵构件** 打通并做只读校验（不改写 DMK/ρ，后续仍回退 BFGS）：
  1. 稠密广义本征 X 步（`A=Y` 与 `H` 都作用在真实 `S` 上）；
  2. 旋量 `W_a(k)=σ_z⊗P_a(k)` 约束算子与目标；
  3. 多 k 全局约束 Gram、约束法向投影与乘子 `μhat`；
  4. 缓存本征基 χ₀ 度量（`response_metric_apply_s_basis`，含展宽温度项）；
  5. 含电子数约束 `W_0=S` 的全局仿射投影。

---

## 1. 测试计划

1. 在 `dassp_solver.h` 新增 `response_metric_apply_s_basis(X,ev,S,Y,G,eps_reg,T)`：
   直接使用 H 的 S-正交本征基 `X`，避免每次度量重复对角化；并在 `tools` 单测中
   与 `response_metric_apply_generalized` 交叉验证。
2. 在 `run_dassp_loop` 加 opt-in 只读块 `ABA_DASSP_ADAPTER=1`（需要
   `sc_lambda_strategy=dassp`、非共线 nspin=4、npol=2、串行稠密、z-only 约束、
   `outer_step==1`）：
   - 对每 k 读取真实 `H_k,S_k,Y_k` 并向 k 空间折叠 `pre_hr` 构造 `W_a(k)`；
   - 用 LAPACK `diag_hegvd` 解 `H X=S X ε` 与 `Y X'=S X' ε'`，校验残差与 S-正交性；
   - 计算全局 `Q_a/M_ab`、投影 `Ghat`（校验 `Tr(W_a Ghat)=0`）；
   - 用缓存 χ₀ 计算 `R_k`，校验下降量 `<Ghat,R>≥0`；
   - 对 `Y-R` 做含 `W_0=S`（目标 `N_e`）的全局仿射投影，校验投影后约束/电子数。
3. 在 `27_LCAO_DS_S4_Z`（noncolin Fe₂，目标 M=±2.0，`sc_lambda_strategy=dassp`）e2e：
   - 确认只读诊断不影响能量/收敛（与 BFGS 基线一致）；
   - 检查 `[dassp-adapter]` 各项残差量级。
4. 回归：`tools/dassp_solver_test.cpp` 全 PASS、`-Wall -Wextra` 干净；主程序构建成功。

---

## 2. 测试设置

- 构建：`cmake --build build_fix_cpu --target abacus_basic_para -j8`（EXIT=0）。
- 单测：`g++ -std=c++14 -O2 -Wall -Wextra -I source tools/dassp_solver_test.cpp`
  → `/tmp/dassp_solver_test`。
- e2e：临时目录复制 `27_LCAO_DS_S4_Z`，INPUT 追加 `sc_lambda_strategy dassp`；
  `ABA_DASSP_ADAPTER=1 OMP_NUM_THREADS=4 mpirun -np 1 abacus_basic_para`。

### 2.1 本轮代码改动

| 文件 | 改动 |
|---|---|
| `source/source_lcao/module_deltaspin/dassp_solver.h` | 新增 `response_metric_apply_s_basis`（在已知 S-正交本征基 X 上直接算 χ₀，支持 eps_reg 与 temperature；公式与广义度量/标量一致） |
| `tools/dassp_solver_test.cpp` | 第 12 组追加 S-正交本征基缓存路径与 tilde 参考对比断言 |
| `source/source_lcao/module_deltaspin/dassp_loop.cpp` | 引入 `diago_iter_assist.h`；新增 `ABA_DASSP_ADAPTER=1` 只读校验块（真实 `A=Y,S` 广义本征、W_a(k)、全局 Gram/投影、缓存 χ₀、含 `W0=S` 的全局仿射投影） |

---

## 3. 结果

### 3.1 单测

```text
/tmp/dassp_solver_test -> ALL PASS (0 failures)
断言：51 PASS / 0 FAIL（D4b 49 + 2 条 S-basis 缓存度量交叉验证）
-Wall -Wextra 干净。
```

### 3.2 真实 LCAO e2e（`27_LCAO_DS_S4_Z`，只读 adapter）

```text
[dassp-adapter] outer=1 nk=4 nloc=108 mcon=2
  maxResH=3.21712e-14 maxOrthH=2.66768e-15
  maxResA=1.83271e-15 maxOrthA=4.2205e-15 eigA=[-9.07e-16, 2.06608]
  Qres=0.199431 gramRank=2 projRes=4.45199e-14
  descent=14359.4 normR=490.836 smearingT=0.01
  feasAfter=5.16476e-13 traceErrAfter=1.17595e-12 dYnorm=488.122
```

- 与 BFGS 基线一致性：`FINAL_ETOT=-6777.701113 eV`（BFGS 基线 `-6777.7010 eV`），
  用时 27 s；只读诊断未改变物理结果，后续正常回退 BFGS。
- 广义本征（真实 `H,S` 与 `A=Y,S`）残差与 S-正交误差均在 `1e-14–1e-15`。
- 约束 Gram `rank=2`（两原子 z 约束良态）；约束法向投影残差 `4.5e-14`。
- 仿射投影后约束残差 `5.2e-13`，电子数误差 `1.2e-12`。
- 度量下降方向 `<Ghat,R>=14359>0`（正定）。

### 3.3 诊断中发现的实现错误

- 初版校验 lambda `diag_and_check` 的残差写成 `Σ_j SX[i][j] ev[j]`（误用列 j 的
  特征值乘行），得到 `maxResH=35.7`；改为 `SX[i][a] ev[a]` 后降至 `3.2e-14`。
  矩阵对角线/布局本身正确（正交误差 ~1e-15 已交叉确认）。

---

## 4. 分析

1. **真实 LCAO 数据通路闭环**：`S` 度量下的广义本征、旋量 `W_a(k)`（交错布局 +
   σ_z 符号）、多 k 全局 Gram/乘子、缓存 χ₀（S-正交本征基）和含 `W0=S` 的全局仿射
   投影均在 `nloc=108, nk=4` 的真实 Fe₂ 数据上数值正确（残差 1e-13 以下）。
2. **缓存 χ₀ 公式验证**：`response_metric_apply_s_basis` 与广义 tilde 参考在单测中
   一致到 `<1e-9`，且真实 Fe₂ 的 `<Ghat,R> > 0`，说明 S-正交变换
   `G_eig=X^H G X`、`f_i=[X^H S Y S X]_ii`、`R_AO=X R_eig X^H` 正确。
3. **发现的关键数值问题（D5b 必须处理）**：真实 Fe₂ 上 `normR≈491`、`dYnorm≈488`
   （取 η=1 直接投影会大幅改变密度）。原因：
   - DMK 已含 k 权重/占据标度（`f_i` 数值约 0.25 而非 0.25 归一的 0/1），χ₀ 系数的
     占据标度需与 k 权重口径统一（Y_k vs 未加权 D_k 的因子 wk/wk²）；
   - 金属小能隙 + 展宽导数产生大 `1/Δε` 响应，需步长阻尼/线搜索、能隙正则或
     Kerker/响应核预条件；
   - 当前 `T=smearing_sigma=0.01` 用的是 `f(1-f)/T` 近似，尚未对应 ABACUS 实际展宽导数。
4. **X 步权重定义待定型**：本次校验了 `A=Y` 的广义本征线性代数，但 DASSP 的
   `P=X w X†` 在金属/多 k 下需要明确 `p` 与占据权重（当前 Fe₂ DMK 的 `Y_k` 为
   k-加权分数占据，非秩 p 投影）；这是 D5b 的核心公式/实现项。

---

## 5. 下一步（D5b）

1. **权重/步长口径**：明确 DMK 的 k 权重复制约定：选择
   - (a) 变量 `D_k = DMK_k / wk` + 约束带 wk，或
   - (b) 保留 `Y_k=DMK_k` 并把 χ₀ 响应乘以 `wk` 修正；
   推导对应 `P_k=X w X†` 与约束投影公式，并加矩阵模型测试。
2. **步长控制**：在 χ₀ 更新上加线搜索/信赖域（`||η R||` 限制）与近简并/金属正则
   （`eps_reg` 从 `1e-6` 调参、Kerker/χ 核），把 `normR` 压到物理步长。
3. **持久状态单环**：在 `SpinConstrain` 中维护 per-k `(Y_k,Λ_k)`；每次 SCF 外步
   执行 X/Y/Λ（或内部迭代到 fixed point），写回 DMK→DMR→`dm2rho`；
   随后接入 `H(Y)` 重建（`elecstate::update_pot` + `Hamilt` refresh）并绕过
   `chgmixing_ks_lcao`，再与 `27_Z` BFGS 对照。
4. **失败回退与默认回归**：保留 `ABA_DASSP_ADAPTER` 只读入口；真单环先在 np=1
   子集 gated；任何失败显式回退 BFGS，默认 `bfgs` 输出字节一致。

---

## 6. 本轮文件

- 修改：`source/source_lcao/module_deltaspin/dassp_solver.h`、
  `source/source_lcao/module_deltaspin/dassp_loop.cpp`、
  `tools/dassp_solver_test.cpp`。
- 新增：本文件。
- 更新：`docs/superpowers/specs/deltap-development-log.md`（S6.136）。
