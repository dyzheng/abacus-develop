# 2026-12-08 — DASSP 求解器替代：核心 + SCF 级重构骨架（第 1 轮）

对应设计：`2026-12-08-dassp-single-loop-lcao-deltaspin-design.md`、
`2026-12-08-dassp-scf-single-loop-refactor-design.md`
实现计划：`docs/superpowers/plans/2026-12-08-dassp-single-loop-lcao-deltaspin.md`

## 1. 测试计划

1. 验证自包含 DASSP ADMM 核心（Tasks 1–6）数值正确：与 `tools/mbis_dassp_explore.py`
   的 `dassp()` 逐步对齐；X 步取**最大-p**；秩揭示 Gram；收敛分支被触发。
2. 验证 SCF 级重构骨架可编译（默认关、legacy 不变）：受影响 TU 的 `-fsyntax-only`
   + `deltaspin` 模块目标实编译。
3. （本轮不追求）LCAO 全量构建 + 非共线 Bcc-Fe₂ e2e —— 属后续会话。

## 2. 测试设置

- 系统：Linux，`g++ (GNU) -std=gnu++14`，14 核；`build/` 为 debug（Unity Makefiles）。
- 核心单测：`tools/dassp_solver_test.cpp`，命令
  `g++ -std=c++14 -O2 -I source tools/dassp_solver_test.cpp -o /tmp/dst && /tmp/dst`。
- 骨架编译检查：`cmake -S . -B build -DCMAKE_EXPORT_COMPILE_COMMANDS=ON` 生成
  `compile_commands.json`；对 5 个受影响 TU 做 `-fsyntax-only`；再
  `cmake --build build --target deltaspin -j14`。

## 3. 结果

**3.1 核心单测（Tools 1–6）—— 全 PASS（0 failures）**

| 测试 | 结果 |
|---|---|
| `herm_trace(I,I)=2` | PASS |
| model grad `G00=H00+U·Y00`、`constraint_value` | PASS |
| X 步最大-p：`A=diag(0,1,2),p=1 → P=diag(0,0,1),gap=1` | PASS |
| run 可行 + 收敛：`H=diag(0,3)` → iter=294, feas=0, align=8.66e-7, **converged** | PASS |
| 秩揭示：精确解 `\|μ0\|=1e6`；截断 `\|μ0\|=0`、`rank=1` | PASS |
| 复 Hermitian X 步：P Hermitian、trace=1、`P=v_top v_topᴴ` | PASS |
| 收敛 toy `H=diag(0,1,2,3)`：iter=449, feas=0, align=3.98e-7, **converged** | PASS |

独立 reviewer **APPROVE**；并逐值核对：C++ 与 Python 原型同问题 `‖Y_cpp−Y_proto‖_F=5.6e-6`，
同一不动点（迭代数差异来自手写 Jacobi vs LAPACK 的混沌瞬态敏感性，非 bug）。
复审 follow-up 已修复：r1 改为原型的最小二乘 KKT 残差、软化"一对一"措辞、
补分支注释（AGENTS.md）、删死代码、去冗余 gap、复测试断言 top 本征投影。

**3.2 SCF 级重构骨架 —— 编译通过（默认关）**

- 新增/改动：`dassp_solver.h`、`dassp_model_problem.h`（核心，header-only）；
  `spin_constrain.h`（`run_dassp_loop` 声明）、`dassp_loop.cpp`（complex<double>：
  显式告警 + 回退 BFGS）、`template_helpers.cpp`（double：no-op stub）、
  `input_parameter.h` + `read_input_item_other.cpp`（`sc_lambda_strategy=dassp` +
  `dassp_beta/delta/tau/max_iter`）、`esolver_ks_lcao.cpp`（dassp 分派）、
  `module_deltaspin/CMakeLists.txt`（+`dassp_loop.cpp`）。
- `-fsyntax-only`：`dassp_loop / template_helpers / spin_constrain /
  read_input_item_other / esolver_ks_lcao` **全部 OK**。
- `cmake --build build --target deltaspin -j14`：**EXIT=0**（含 `dassp_loop.cpp`；
  仅其它文件既有的 C++17 structured-binding 警告）。

## 4. 分析

- 核心算法忠实可用，且与原型逐值一致；X 步最大-p 约定是关键（计划初稿误写最低-p，
  由实现者发现并已修正）。
- 可行性结论：真正**密度矩阵、电荷自洽**的 DASSP 单环必须落到 **esolver SCF 主循环**
  （任意 AO 广义本征 `A=Y+(1-δ)/βΛ`、DMR 写回、`H(Y)` 重建、多 k/MPI）——不是 λ 内层。
  因此本轮只交付**可编译骨架**：`dassp` 显式开启时告警并回退 BFGS，绝不静默改物理；
  `dassp` 默认关，legacy 路径未改动。
- 未做全量链接/e2e：按约定本轮"不追求全通"，留待 S2+ 有完整 build/run 窗口。

## 5. 下一步（S2）

1. `DasspLcaoProblem` 只读：折叠 `W_a(k)`、读 `Y(k)`、算 `M_ab=Σ_k Re Tr(PI_a PI_b)`、
   `xstep` 用 `diag_hegvd`（先 np=1/gamma dense 子用例）；构建 + 与 `Mi_` 对照。
2. Y 步：`H(Y)` 重建 + DMR 写回 + 单环状态机；非共线 `27_LCAO_DS_S4_Z` 对照 BFGS。
3. 多 k/MPI；`28_XY`/`26_XYZ`；能量/收敛验收；legacy 回归字节一致。
4. 全量 `abacus_basic_para` 构建 + e2e 日志入档。

---

## 6. S2 增量（2026-12-08，续）：广义 Hermitian 本征 + 占据投影 helper

- 新增 `dassp::herm_eigh_generalized(A,S,ev,X)`：Cholesky `S=LL^H` 归约到标准问题，
  `X` 为 S-正交归一（`X^H S X=I`）；`cholesky_lower` 仅在枢轴非正时施加相对正则，
  保证 `S=I` 精确（修正了早期无条件正则导致的 1e-12 偏置）。
- 新增 `dassp::occupied_projector(A,S,p,X,P,gap,weights)`：中心化"最大-p / gap / 投影"
  逻辑（LCAO X 步将来直接调用），`ModelProblem::xstep` 改为 `S=I` 调用它。
- 单测新增：`test_generalized_eigh`（S-正交归一 + `A X=S X diag(ev)` 残差 2.2e-12）、
  `test_occupied_projector_generalized`（`x^H S x=1`、`Tr(S P)=p`、`P=x x^H`）。
  合计 **24 条断言全 PASS**，`-Wall -Wextra` 干净。
- 下一步：S2b 把 `DasspLcaoProblem` 接到 SpinConstrain 私有态（`dm_`/`pre_hr`/`pelec`），
  用 `occupied_projector`+`diag_hegvd` 做 X 步，`M_ab=Σ_k Re Tr(PI_a PI_b)`；需全量构建窗口。
