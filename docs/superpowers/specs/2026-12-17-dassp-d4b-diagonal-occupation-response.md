# 2026-12-17 DASSP D4b：有限温度/金属对角占据响应

- 分支：`dassp`（跟踪 `zdy/dassp`）
- 承接：`2026-12-17-dassp-d4-density-metric-matrix-tests.md` §5 第 1 项。
- 目标：在 χ₀ 度量中补齐**对角占据响应**（金属/有限温度、固定电子数投影），
  使矩阵模型度量不再只含占据-虚轨道旋转响应。

---

## 1. 测试计划

1. 在 `response_metric_apply(H,Y,G,eps_reg,temperature)` 增加 `temperature>0` 分支：
   - `f_i = Re Ỹ_ii`（H 本征基占据）；
   - `g_i = f_i(1-f_i)/temperature`（Fermi-Dirac `-∂f_i/∂ε_i`）；
   - `δμ = Σ_i g_i G̃_ii / Σ_i g_i`；
   - `[R(G)]_ii = g_i (G̃_ii − δμ)`，保证 `Tr(R)=0` 与 `<G,R>≥0`。
2. 广义 S 版本透传 `temperature` 参数。
3. `ModelProblem::set_metric(enable, eps_reg, temperature)` 透传温度。
4. 新增单测：
   - 第 16 组：对角响应公式逐值、`Tr(R)=0`、下降性、`temperature<=0` 关闭对角项；
   - 第 12 组改为带温度的非整数占据，验证 S≠I 广义标量与 tilde 参考一致。
5. 回归：`tools/dassp_solver_test.cpp` 全部断言 PASS、`-Wall -Wextra` 干净；
   主程序增量构建成功。

---

## 2. 测试设置

- 独立测试编译：
  `g++ -std=c++14 -O2 -Wall -Wextra -I source tools/dassp_solver_test.cpp -o /tmp/dassp_solver_test`
- 运行：`/tmp/dassp_solver_test`
- 主程序构建：`cmake --build build_fix_cpu --target abacus_basic_para -j8`

### 2.1 本轮代码改动

| 文件 | 改动 |
|---|---|
| `source/source_lcao/module_deltaspin/dassp_solver.h` | `response_metric_apply` 新增可选 `temperature` 参数与对角占据响应/固定 N 投影；`response_metric_apply_generalized` 透传 `temperature` |
| `source/source_lcao/module_deltaspin/dassp_model_problem.h` | `set_metric` 新增 `temperature` 参数并在 `precondition_gradient` 中透传 |
| `tools/dassp_solver_test.cpp` | 第 12 组加入温度/非整数占据；新增第 16 组对角占据响应单测 |

### 2.2 公式

$$
g_i=\frac{f_i(1-f_i)}{T},\qquad
\delta\mu=\frac{\sum_j g_j \tilde G_{jj}}{\sum_j g_j},
\qquad
[R(G)]_{ii}=g_i\big(\tilde G_{ii}-\delta\mu\big),
$$

其中 `T` 为能量单位（Ry），`g_i` 因而具有 1/Ry 量纲，与占据-虚块
`(f_i−f_j)/(ε_j−ε_i)` 一致。`Tr R=0` 来自固定 N 投影；对 Hermitian 梯度
`<G,R> = Σ_{i≠j} coef |G_ij|² + Σ_i g_i (G_ii−δμ)² ≥ 0`。

---

## 3. 结果

### 3.1 自测

```text
g++ -std=c++14 -O2 -Wall -Wextra ...  -> 干净无警告
/tmp/dassp_solver_test                 -> ALL PASS (0 failures)
断言总数：49 PASS / 0 FAIL（D4 时 45，新增 4 条）
```

第 16 组关键结果（`H=diag(0,1,2)`，`f=(0.8,0.5,0.2)`，`T=0.5`，
`G=diag(1,2,0)`）：
- `R_ii = g_i(G_ii−δμ)` 误差 `0`；
- `Tr(R)=1.1e-16`；
- `<G,R>=0.791579>0`；
- `T=0` 时纯对角梯度响应为 0（与 T=0 原行为一致）。

第 12 组（S≠I，`Ỹ=diag(0.8,0.2)`，`T=0.3`）广义度量与 tilde 参考误差 `<1e-9`
（实测 `4.3e-17`）。

### 3.2 主程序构建

```text
cmake --build build_fix_cpu --target abacus_basic_para -j8  -> Built target abacus_basic_para
```

默认 `use_metric=false`，既有轨迹与 LCAO 默认路径不变。

---

## 4. 分析

1. **有限温度闭环**：对角项把金属占据数对能级移动的响应纳入同一 χ₀ 度量；
   固定 N 投影 `δμ` 使 `Tr(R)=0`，与 `W_0` 电子数约束兼容。
2. **与 T=0 兼容**：`T<=0` 时不加对角项，保留原有纯占据-虚旋转响应；所有旧测试
   与数值不变。
3. **符号/单位**：`g_i` 与 `(f_i−f_j)/(ε_j−ε_i)` 同为 1/Ry，故整个 χ₀ 使
   `Y←Y−ηR(G)` 中的 `η` 保持无量纲；`<G,R>` 正定保证下降。
4. **仍待与真实展宽对齐**：ABACUS smearing（gaussian/Fermi-Dirac/Marzari-Vanderbilt）
   下的 `-∂f/∂ε` 不一定等于 `f(1−f)/T`；D5 adapter 应从实际 smearing 函数/权重
   提供 `g_i`（或扩展接口显式传入 `diag_weights`），并处理固定化学势/固定电子数
   两种模式。

---

## 5. 下一步

1. **D5 LCAO 真单环 adapter（主任务）**：
   - 把 `Y→DMK`、`S`、`W_a(k)`、`A=Y+(1−δ)/βΛ` 广义本征 X 步、χ₀/S 度量、
     切空间/回缩、`W_0=S/N_e` 接到真实 LCAO；
   - `H(Y)` 重建并接管 `chgmixing_ks_lcao`，先 np=1 的 `27_LCAO_DS_S4_Z`；
   - 失败回退 BFGS，默认路径字节一致。
2. **D5 前置小步**：给 `response_metric_apply` 增加可选显式 `diag_response_weights`
   接口（供真实 smearing 权重注入），或由 adapter 从 `wg/eferm/smearing_sigma`
   计算 `g_i`。
3. **D3 降本/生产化**：把 `ABA_ALM_INNER` 提升为 INPUT，用解析 χ₀/子空间本征对替代
   有限差分探针。

---

## 6. 本轮文件

- 修改：`source/source_lcao/module_deltaspin/dassp_solver.h`、
  `source/source_lcao/module_deltaspin/dassp_model_problem.h`、
  `tools/dassp_solver_test.cpp`。
- 新增：本文件。
- 更新：`docs/superpowers/specs/deltap-development-log.md`（S6.135）。
