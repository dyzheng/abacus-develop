# DASSP 密度矩阵单环求解器（LCAO DeltaSpin）设计

- 日期：2026-12-08
- 分支：`mbis`
- 目标子系统：`source/source_lcao/module_deltaspin`（DeltaSpin / SpinConstrain），**LCAO** 路径
- 首个验收用例：`tests/17_DS_DFTU/27_LCAO_DS_S4_Z`（非共线 nspin=4，Bcc-Fe₂，约束 z，M=±2.0）
- 关系：承接 `deltap-development-log.md` S6.98–S6.108（DASSP M0–M5，此前仅诊断/投影核心），
  本设计落地"求解器替代"的忠实单环版本。

---

## 0. 背景与现状（为什么要做）

`mbis` 分支现有 DASSP 实现只有三块，且全部**只读/诊断**：

- `source/source_estate/module_mbis_alm/dassp_projection.h`：`solve_gram_symmetric`
  （Jacobi 特征分解 + 截断逆，秩揭示）、`gauge_fix`、`adapt_beta`。
- `source/source_estate/module_constraint/constraint_dassp.h`：实空间约束 Gram 构造与诊断。
- `constraint_loop.cpp`：`constraint_dassp_diag`（默认关）把 `condM/rank/dropRes/muGauge`
  追加到审计行，**从不改变 μ/能量/收敛判定**。

S6.101/S6.108 已判定：在可观测量（Q）空间 DASSP 退化为"带阻尼对偶 = 现有 ALM"，
真正的单环结构收益必须落在**密度矩阵层 X/Y 分裂**（一个新的 SCF 驱动）。本设计即实现该层，
并把第一个真实物理靶子定为 **非共线 LCAO DeltaSpin 的 Bcc-Fe₂**。

当前的 DeltaSpin 求解结构是**两层**（`source/source_esolver/esolver_ks_lcao.cpp:814-945`）：

```
SCF iteration  ->  run_lambda_loop(iter-1)      // 内层：BFGS λ 优化
                     cal_mw_from_lambda()        // 施加 λ -> 对角化 -> 算 Mi
                     BFGS 更新 λ                  // 直到 RMS(Mi-Mt) < sc_thr
                   update_psi_charge()           // 收敛后更新 DMR/电荷
                 skip_solve = true               // 跳过普通 solve
```

DASSP 单环要做的，就是在这一层用 ADMM 的三步（X/Y/Λ）**同时**推进占据子空间与约束对偶，
把内层 BFGS 与电荷自洽合并为一个循环。

---

## 1. 目标与范围

### 1.1 目标

1. 在 `module_deltaspin` 的 LCAO 路径上，实现**论文忠实**的密度矩阵单环 DASSP：
   `min E[Y]  s.t.  Tr(W_a Y) = b_a`（约束磁矩），Y = 自旋/旋量密度矩阵，X = 占据轨道系数。
2. 作为现有 `run_lambda_loop`（BFGS）的**可选替代**：新增 `sc_lambda_strategy = dassp`。
3. **默认关闭**：`sc_lambda_strategy` 非 `dassp` 时，全部输出与现有 `OUT.*` 字节一致。
4. 首个 e2e 验收：非共线 LCAO Bcc-Fe₂，`27_LCAO_DS_S4_Z`；扩展覆盖 `28_LCAO_DS_S4_XY`、`26_LCAO_DS_S4_XYZ`。

### 1.2 非目标（本轮明确不做，接口预留）

- 力 / 应力：DASSP 收敛后的 force/stress 仍走现有 `FORCE_STRESS`（不计入本轮验收）。
- DFT+U 耦合：`17_DS_DFTU` 的 DFTU 变体不在本轮验收（仅确保不破坏其 legacy 路径）。
- PW 路径：本轮只做 LCAO；PW 的 `update_psi_charge_pw_*` 不动。
- 可观测空间 DASSP 调度（路线 2）不做。

---

## 2. 数学映射（DASSP ↔ 非共线 DeltaSpin LCAO）

### 2.1 变量

| DASSP 记号 | DeltaSpin LCAO 对应 |
|---|---|
| `Y` | AO 基密度矩阵 `elecstate::DensityMatrix<TK,TR>` 的 DMR（实空间 HContainer）。非共线时是 4 分量旋量 DMR（`TK=std::complex<double>`） |
| `X` | 占据轨道系数（`psi`，每 k 点 `n_ao × nocc`） |
| `P = X w Xᵀ` | 由 X 经 `elecstate::cal_dm_psi` 构建的占据投影密度（`w` 为占据/展宽权重） |
| `W_a` | on-site 磁矩投影 `pre_hr[a]`（`hamilt::DeltaSpin` 算子），非共线时为 `P_a ⊗ σ_α` |
| `b_a` | 目标磁矩 `M_target`（STRU 的 `magmom` + `sc` 标记） |
| `grad f(Y)` | 由 Y 重建的 Fock / 有效哈密顿 `H(Y)`（电荷自洽内建于此） |
| `N` / `p` | AO 基组维数 `N` / 占据数 `p` |

约束：`Tr(W_a Y) = b_a`，`a = 1..m`。非共线按"受约束分量"展开：
- `27_LCAO_DS_S4_Z`：每原子仅 z（`sc 0 0 1`）→ m=2；
- `28_LCAO_DS_S4_XY`：x,y（`sc 1 1 0`）→ m=4；
- `26_LCAO_DS_S4_XYZ`：x,y,z（`sc 1 1 1`）→ m=6。

### 2.2 每轮三步（非共线、复 Hermitian 版本）

`DasspSolver` 维护 `(Y, Λ)`，超参 `β (penalty), δ (damping), τ (dual step)`，BB 步 `η`：

1. **X 步**（纯对角化，不耗 SCF）：
   `A = Y + (1-δ)/β · Λ`，解广义本征 `A X = S X ε`，取最低 `p` 个本征矢 → `X`；
   由 `X` 构建 `P = X w Xᵀ`（`w` 为占据权重）。记录 gap `ε_p - ε_{p-1}`（A2 量）。
2. **Y 步**（投影梯度 + 精确可行）：
   `G = H(Y) + (1-δ)Λ + β(Y - P)`；
   `c_a = Tr(W_a G)`；`M_ab = Tr(W_a W_b)`（小 m×m）；
   `μ̂ = solve_gram_symmetric(M, -c, rcond)`（秩揭示，复用 `dassp_projection.h`）；
   `Ghat = G + Σ_a μ̂_a W_a`；
   `η` 由 clipped alternate Barzilai–Borwein（BB1/BB2 交替，夹到 `[η_min, η_max]`）；
   `Y ← Y - η Ghat`；再对 `Y` 做一次仿射投影保证 `Tr(W_a Y) = b_a`（舍入防护）。
3. **Λ 步**：`Λ ← (1-δ)Λ + τ β (Y - P)`。
4. 每轮（Y 更新后）用新 Y 重建 `H(Y)`（**电荷自洽内建**：ρ = Tr_σ Y → H），供下一轮 Y 步使用。

收敛判据：可行性 `r2 = max_a |Tr(W_a Y) - b_a| < sc_thr`，且对齐 `align=||Y-P||_F` 与
KKT `r1` 达标（与 python 原型一致）。`Λ` 经 `W_a` 基提取为每原子 λ，供 `cal_escon` /
`cal_moment` / 现有输出复用。

### 2.3 与现有能量约定一致

`E_DFT = E_KS - Σ λ·M`（`cal_escon`，`spin_constrain.cpp:33-50`）沿用不变；
DASSP 收敛后 λ（由 Λ 投影得到）写回 `lambda_`，`cal_escon()` 无需改动。

---

## 3. 架构（自包含核心 + 薄适配层 + SCF 挂钩 + 验证关卡）

### 3.1 `DasspSolver`（自包含、纯 STL、可单测）— 路线 3 验证关卡

新文件 `source/source_lcao/module_deltaspin/dassp_solver.h`（header-only，仅 STL）：

- 在**抽象矩阵接口**上实现三步 ADMM：`Matrix`=稠密复 Hermitian / 实对称（模板或统一 complex）。
- 依赖并复用 `module_mbis_alm/dassp_projection.h`（`solve_gram_symmetric`、`gauge_fix`、`adapt_beta`）。
- 提供 `step()`、`converged()`、`diagnostics()`（feas/align/r1/gap/eta/β）。
- **验证关卡**：先在 `tools/` 的 M0/M1 矩阵模型（`tools/mbis_dassp_explore.py` 的 C++ 重放）
  跑通，复现原型的三步收敛与秩揭示数值（`max|μ|≈55.98, residual≈0.4999`，见 S6.101），
  **通过后才接入 LCAO**。

### 3.2 `DasspLcaoAdapter`（薄适配层）

新文件 `source/source_lcao/module_deltaspin/dassp_lcao_adapter.{h,cpp}`（`#ifdef __LCAO`）：

- 把 `DensityMatrix` 的 DMR、`pre_hr[a]`、`psi`、`S` 映射为 `DasspSolver` 的抽象矩阵；
- X 步：调用 LCAO 对角化（复用 `lcao_subspace.cpp` / `genelpa` 路径）解 `A X = S X ε`；
- Y 步：`cal_dm_psi` / `cal_DMR` 构建 `P`；`H(Y)` 由现有 `hamilt2rho` 流重建；
- Λ → `lambda_` 的提取（`cal_PI_sub` / `cal_moment` 的转置）与写回。

### 3.3 SCF 挂钩（默认关闭）

`esolver_ks_lcao.cpp` 的 `if (PARAM.inp.sc_mag_switch)` 块内新增分支：

```
// Branch: DASSP single-loop strategy replaces the nested BFGS lambda loop.
if (PARAM.inp.sc_lambda_strategy == "dassp") {
    sc.run_dassp_loop(iter - 1);   // 新增入口，内部驱动 DasspLcaoAdapter
    skip_solve = true;
}
else if (sc_lambda_strategy == "linear_scan") { ... }   // 原样
else { ... run_lambda_loop ... }                        // 原样
```

`module_deltaspin` 新增 `SpinConstrain::run_dassp_loop(int outer_step)`，与 `run_lambda_loop`
并列；legacy `bfgs` 路径**一行不改**。

### 3.4 INPUT 扩展

在 `read_input_item_other.cpp` 的 `sc_lambda_strategy` 校验里加入 `"dassp"`，并新增（仅 `dassp` 可用）：

| INPUT | 默认 | 含义 |
|---|---|---|
| `sc_lambda_strategy` | `bfgs` | 新增取值 `dassp` |
| `dassp_beta` | 20.0 | ADMM 罚参数 β（可 `adapt_beta` 自适应） |
| `dassp_delta` | 1e-10 | 阻尼 δ |
| `dassp_tau` | 0.2 | 对偶步 τ |
| `dassp_max_iter` | 100 | 单次 `run_dassp_loop` 内迭代上限 |
| `dassp_seed` | 1 | BB 初值确定性种子（可复现） |

---

## 4. 数据流、能量与安全

- 每 DASSP 迭代：`H(Y)` → X 步（解 `A X = S X ε`）→ `P=XXᵀ` → Y 步（含电荷重建）→ Λ。
- 收敛后：一次 `update_psi_charge` + `cal_escon`（沿用现有约定），λ 写回 `lambda_`。
- 失败模式（必须显式、不静默）：
  - `M_ab` 病态（`cond>1/rcond`）→ 秩揭示投影 + 审计行记录 `dropRes`；
  - BB 非正曲率 → 保留上一步 `η`（夹到区间）；
  - `dassp_max_iter` 用尽或 `r2` 停滞 → 打印原因并**回退到 legacy `run_lambda_loop`** 完成本次 SCF。
- 默认关闭时：无新增状态、无新增输出、`OUT.*` 字节一致。
- 编码规范（AGENTS.md）：每个 if/else 与非平凡分支前加注释；无 `goto`/`setjmp`；
  函数 >300 行拆 helper；`std::vector`/`std::unique_ptr` 管理内存。

---

## 5. 测试与验收

### 5.1 单元测试（先于接入）

- `DasspSolver` 在 M0 矩阵模型上：三步 ADMM 收敛到 `r2~1e-8`，eigen 计数与原型一致；
- 秩揭示 Gram：复现 S6.101 的 `max|μ|≈55.98, residual≈0.4999`（σ=60，cond≈2.1e6）；
- `gauge_fix`（PU 共同平移）、BB 步、`adapt_beta` 分支；
- 与 `tools/mbis_dassp_explore.py` 逐值对照（写入单测常量）。
- 运行方式：`g++ -std=c++14 -O2 -I source tools/dassp_solver_test.cpp`（沿用现有 tools 自测风格）。

### 5.2 e2e（LCAO，非共线 Bcc-Fe₂）

| 用例 | 约束 | 期望 |
|---|---|---|
| `27_LCAO_DS_S4_Z`（主） | z，m=2 | DASSP 收敛；M→±2.0；`FINAL_ETOT` 与 BFGS 差 < 1e-6 eV |
| `28_LCAO_DS_S4_XY` | x,y，m=4 | 横向约束收敛；align/r1 达标 |
| `26_LCAO_DS_S4_XYZ` | x,y,z，m=6 | 全矢量收敛；与 BFGS 一致性 |

每个用例：分别跑 `sc_lambda_strategy=bfgs`（基线）与 `=dassp`，比较
**收敛所需 SCF/内层步数、最终 M 与残差、`FINAL_ETOT`、总磁矩稳定性**。

### 5.3 回归

- `sc_lambda_strategy` 缺省（=bfgs）时，`tests/17_DS_DFTU` 与 `constraint_s5_parity/fe2_bcc_ds`
  全绿、`OUT.*` 字节一致；
- `sc_lambda_strategy=dassp` 仅影响被显式打开的用例。

### 5.4 文档（AGENTS.md）

- 每轮产出 `docs/superpowers/specs/YYYY-MM-DD-<topic>.md`（含测试计划/设置/结果/分析/下一步）；
- 更新 `docs/superpowers/specs/deltap-development-log.md`（追加日期段、文件清单、bug/fix、next steps）；
- 更新 `docs/superpowers/specs/mbis-development-history.md` 索引指向本设计。

---

## 6. 交付物清单

1. `docs/superpowers/specs/2026-12-08-dassp-single-loop-lcao-deltaspin-design.md`（本文件）
2. `source/source_lcao/module_deltaspin/dassp_solver.h`（自包含核心）
3. `tools/dassp_solver_test.cpp`（矩阵模型单测，验证关卡）
4. `source/source_lcao/module_deltaspin/dassp_lcao_adapter.{h,cpp}`（LCAO 适配）
5. `SpinConstrain::run_dassp_loop` + `esolver_ks_lcao.cpp` 挂钩 + INPUT 扩展
6. e2e 日志（`27/28/26`）与开发日志更新

---

## 7. 风险与缓解

| 风险 | 缓解 |
|---|---|
| 真实 KS 的 `grad f(Y)` 与 LCAO Fock 的精确对应 | 用 `H(Y)` 作为梯度；先在矩阵模型验证，再在 Fe₂ 上以 BFGS 结果为参照交叉核对 |
| 非共线 4 分量 DMR 的块结构/复 Hermitian 数值 | `DasspSolver` 统一复 Hermitian；旋量块运算经 adapter 封装；单测覆盖复矩阵 |
| 电荷 SC 与约束单环耦合导致振荡 | Y 步使用现有 mixing 语义（`mix_reset` 时机对齐）；BB 步 + `η_max` 夹紧；停顿回退 BFGS |
| 病态 Gram（多约束/横向） | 复用秩揭示投影（`dassp_projection.h`），审计记录 `dropRes` |
| 破坏 legacy DeltaSpin | `dassp` 默认关；legacy 路径零改动；回归对比 `OUT.*` 字节一致 |

---

## 8. 未来扩展（本轮不做）

PW LCAO 双路径的 PW 版；力/应力；DFT+U 耦合；`adapt_beta` 在线自校准；
与 MBIS `constraint_loop` 的统一（用同一 `DasspSolver` 核心）。
