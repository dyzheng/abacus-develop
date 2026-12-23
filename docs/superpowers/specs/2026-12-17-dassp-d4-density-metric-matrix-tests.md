# 2026-12-17 DASSP D4：密度响应度量 χ₀、切空间回缩与电子数约束（矩阵模型）

- 分支：`dassp`（跟踪 `zdy/dassp`）
- 承接：`2026-12-17-dassp-single-loop-remaining-dev-and-derivation.md` §4 D4。
- 目标：把推导得到的
  1. `Fock→密度` 预条件 `χ₀=(f_i−f_j)/(ε_j−ε_i)`；
  2. 非正交基 S 度量（`S=LL^H`）版本；
  3. 占据-虚切空间投影与保持谱的酉回缩（保幂等/迹/正定）；
  4. 电子数仿射约束 `W_0=I` / `W_0=S`
  落到 `dassp_solver.h` 并在矩阵模型单测中验证，为 D5 LCAO adapter 做准备。

---

## 1. 测试计划

1. 在 `dassp_solver.h` 增加通用小型矩阵工具与度量/切空间/回缩函数：
   - `response_metric_apply(H,Y,G,eps_reg)`（χ₀ 度量，正交基）；
   - `response_metric_apply_generalized(H,S,Y,G,out,eps_reg)`（S≠I）；
   - `tangent_projector_gradient`、`tangent_generator`、`unitary_exp_antihermitian`、
     `retract_unitary`；
   - `DasspProblem::precondition_gradient` 接口与 `DasspParams::use_metric`（默认 off）。
2. `ModelProblem` 提供 `set_metric(enable,eps_reg)` 并接入 `precondition_gradient`。
3. `tools/dassp_solver_test.cpp` 新增测试（第 10–15 组）：
   - χ₀ 对角化公式、迹零、下降性、同占据块零响应；
   - 近简并正则化（对称填充）；
   - S≠I 广义度量与 tilde 参考一致；
   - 切空间投影、反 Hermitian 生成元、酉回缩保幂等/保迹/降能；
   - `W_0=I` / `W_0=S` 仿射投影保电子数；
   - `ModelProblem` 度量钩子与 `DasspSolver` `use_metric` 分支最小通路。
4. 回归：主程序构建 `abacus_basic_para` 成功；既有 `dassp_solver_test` 9 组不回归。

---

## 2. 测试设置

- 独立编译（无 ABACUS 依赖）：
  `g++ -std=c++14 -O2 -Wall -Wextra -I source tools/dassp_solver_test.cpp -o /tmp/dassp_solver_test`
- 运行：`/tmp/dassp_solver_test`
- 主程序增量构建：
  `cmake --build build_fix_cpu --target abacus_basic_para -j8`

### 2.1 本轮代码改动

| 文件 | 改动 |
|---|---|
| `source/source_lcao/module_deltaspin/dassp_solver.h` | 新增 `mat_mul`、`mat_conj_transpose`、`hermitian_symmetrize`；`response_metric_apply`、`response_metric_apply_generalized`；`tangent_projector_gradient`、`tangent_generator`、`unitary_exp_antihermitian`、`retract_unitary`；`DasspProblem::precondition_gradient`（默认 identity）；`DasspParams::use_metric`；`DasspSolver::run` 可选在 Y 步用 `step=R(Ghat)`，`use_metric` 时 `eta` 初值取 1（无量纲） |
| `source/source_lcao/module_deltaspin/dassp_model_problem.h` | 新增 `set_metric(bool,eps_reg)` 与 `precondition_gradient` 重写 |
| `tools/dassp_solver_test.cpp` | 新增第 10–15 组单测（279 行） |

### 2.2 公式与实现对应

- 正交基：对 `H` 做 `herm_eigh`，`f_i=Re Ỹ_ii`（`Ỹ=V^H Y V`），
  `[R(G)]_ij=(f_i−f_j)/(ε_j−ε_i) G̃_ij`（`i≠j`，`R_ii=0`），回变换 `R=V R̃ V^H`。
  Y 步 `Y←Y−η R(Ghat)`；`R` 已含 `1/Ry`，故 `η` 无量纲。退化对用
  `|Δε|<eps_reg` 的带符号下限正则，并**按 i<j 同一系数对称填充** Hermitian 对。
- 非正交 S：`S=LL^H`，
  `H̃=L^{-1} H L^{-H}`、`G̃=L^{-1} G L^{-H}`、`Ỹ=L^H Y L`，
  `R_AO=L^{-H} R̃ L^{-1}`（H/G 用算子变换，Y/R 用密度变换）。
- 切空间与回缩：`Q=I−P`，
  `G_⊥=QGP+PGQ`，`K=PGQ−QGP`（反 Hermitian），
  `P'=e^K P e^{-K}`；`exp(K)` 通过 `iK` 的 Hermitian 本征分解计算
  `V diag(e^{-iλ}) V^H`。
- 电子数约束：正交基 `W_0=I, b_0=N_e`；非正交 `W_0=S`，因
  `herm_trace(S,Y)=ReTr(SY)=Tr(SY)`。

---

## 3. 结果

### 3.1 自测

```text
g++ -std=c++14 -O2 -Wall -Wextra -I source tools/dassp_solver_test.cpp -o /tmp/dassp_solver_test
/tmp/dassp_solver_test  -> ALL PASS (0 failures)
共 45 条断言 PASS，0 FAIL，-Wall -Wextra 干净。
```

关键断言：
- 第 10 组：χ₀ 矩阵逐值匹配（误差 0）；`Tr(R)=0`；`<G,R(G)>=4.113>0`；
  同占据 occ-occ/virt-virt 块响应为 0。
- 第 11 组：无正则零分母响应 0；`eps_reg=1e-3` 时退化对系数为 `1000`（有限且对称）。
- 第 12 组：S≠I 广义度量与 tilde 参考误差 `4.3e-17`。
- 第 13 组：切空间块残差 0；生成元反 Hermitian；回缩后 Hermitian/幂等误差 `3.4e-16`、
  `Tr(P)=1`、`<G,P>` 降低 `2.09e-1`。
- 第 14 组：`W_0=I` 同时固定 `Tr(Y)=1.5` 与 `Y00=0.4`；`W_0=S` 保持
  `Tr(SY)=N_e` 到 0。
- 第 15 组：`ModelProblem::precondition_gradient` 默认 identity；启用后与 χ₀ 一致；
  `DasspSolver` `use_metric=true` 最小通路运行并收敛。

### 3.2 主程序构建

```text
cmake --build build_fix_cpu --target abacus_basic_para -j8
[100%] Built target abacus_basic_para
```

`use_metric` 默认 `false`，既有 `DasspSolver` 轨迹（第 4、7 组）与所有 LCAO 默认路径
不受影响。

---

## 4. 分析

1. **χ₀ 度量与单位问题闭环**：`R(G)` 将 Ry 梯度的占据-虚块映射为无量纲密度响应，
   `Y←Y−ηR(G)` 的 `η` 为无量纲，修复了原实现 `η=1/β` 的量纲失配；同时对角/同占据块
   零响应保证一阶保迹、`<G,R(G)>≥0` 保证下降。
2. **单测发现并修复退化对符号 bug**：初版在 `i,j` 双循环中逐对取带符号下限，导致
   `R[i][j]=1000, R[j][i]=-1000` 被对称化抵消成 0；改为只在 `i<j` 计算同一系数并
   Hermitian 共轭填充后测试通过。该 bug 对真实近简并体系会静默丢掉响应。
3. **非正交 S 变换方向确认**：H/G 为算子协变 `L^{-1} A L^{-H}`，Y/R 为密度协变
   `L^H Y L` 与 `L^{-H}R L^{-1}`；单测交叉验证到 1e-17，为 D5 LCAO 的
   `DMR/DMK/S` 映射提供模板。
4. **Solver 集成与已知边界**：`DasspSolver::run` 已支持 `use_metric`，`ModelProblem`
   矩阵模型可运行；但纯对角占据响应（例如约束只改变 H 本征基下的占据数、梯度对角）
   不在 χ₀ 占据-虚旋转子空间内，本实现返回 0（符合当前假设）。金属/有限温度需要
   D4 后续项：对角响应 `δf_i=−∂f_i/∂ε_i(δh_ii−δμ)` 与固定 N 投影 `W_0`。
   本轮在模型验证中用 helper 钉死该公式；LCAO 端需在 D5 明确处理占据/展宽。

---

## 5. 下一步

1. **D4 延伸（金属/有限温度）**：在 `response_metric_apply` 增加可选对角占据响应项
   （Fermi-Dirac 导数 + 固定 N 投影），并补单测；用于 Fe₂（金属）。
2. **D5 LCAO adapter**：将 χ₀、S-度量、切空间/回缩、`W_0=S/N_e` 接到
   `A=Y+(1−δ)/βΛ` 广义本征 X 步与 `H(Y)` 重建；先 np=1 的 27_Z 子集，审计
   `rms/align/r1/r2/gap`，失败回退 BFGS。
3. **D3 生产化**：把固定-H ALM 的环境变量提升为 INPUT，并用解析 χ₀/子空间本征对
   替代逐分量有限差分探针以降低成本。

---

## 6. 本轮文件

- 修改：`source/source_lcao/module_deltaspin/dassp_solver.h`、
  `source/source_lcao/module_deltaspin/dassp_model_problem.h`、
  `tools/dassp_solver_test.cpp`。
- 新增：本文件。
- 更新：`docs/superpowers/specs/deltap-development-log.md`（S6.134）。
