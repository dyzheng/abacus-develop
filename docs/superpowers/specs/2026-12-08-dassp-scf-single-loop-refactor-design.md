# DASSP SCF 级单环重构设计（LCAO DeltaSpin，多会话）

- 日期：2026-12-08
- 分支：`mbis`
- 前置：`2026-12-08-dassp-single-loop-lcao-deltaspin-design.md`（总设计）、
  `docs/superpowers/plans/2026-12-08-dassp-single-loop-lcao-deltaspin.md`（实现计划）
- 已完成：Tasks 1–6（自包含 `DasspSolver` 核心 + 矩阵模型单测，review 通过）。
- 本轮目标：写出 **SCF 级单环**的重构设计 + 可编译骨架（默认关、legacy 零改动）；
  **不追求本轮功能全通**。

---

## 1. 为什么必须是 SCF 级重构（可行性结论）

深入 `module_deltaspin` 后确认：

1. 现有 moments 即 `Tr(W_a Y)`：`cal_mi_lcao`（`cal_mw.cpp:68`）由旋量 DMR
   `dm_->get_DMR_pointer(1)` 经 `DeltaSpin::cal_moment` 得到 `Mi_`。
2. DeltaSpin 的 `run_lambda_loop` 是**内层 λ 优化**；它不重建电荷自洽的 `H(ρ)`，
   仅对 `H + λ·W` 反复对角化。电荷自洽由外层 SCF 混合负责。
3. DASSP 的 X 步 `A = Y + (1-δ)/β·Λ` 是**任意 AO 矩阵**的广义本征问题（不是 KS 的 H），
   且 Y 步要求每轮用新 Y 重建 `H(Y)`（电荷自洽内建）。

因此，真正忠实的密度矩阵单环 = **把 DASSP 三步塞进 esolver SCF 主循环**，而不是塞进 λ 内层。
这是一个 SCF 级重构，需跨多个会话完成。

---

## 2. 目标与边界（本轮）

- 设计 SCF 级单环的完整数据流、状态机、接口、失败回退、能量/力记账、MPI/多 k 策略。
- 交付**可编译骨架**：
  - `sc_lambda_strategy = dassp` 的 INPUT 解析与校验；
  - `esolver_ks_lcao` 分派钩子（默认 `bfgs`，`dassp` 显式开启）；
  - `SpinConstrain::run_dassp_loop(int)` 入口（骨架：显式告警并回退 BFGS，绝不静默改物理）；
  - `DasspSolver` 核心（已完成）与骨架之间的接口占位（adapter 头）。
- **不做**（后续会话）：任意 AO 广义本征的实际调用、DMR 写回、`H(Y)` 重建、
  e2e 收敛/能量一致、多 k 真正并行。

---

## 3. 架构与数据流（目标态）

```
esolver_ks_lcao SCF iteration
  └─ sc_mag_switch 分支: sc_lambda_strategy == "dassp"
       └─ SpinConstrain::run_dassp_loop(iter)
            └─ DasspLcaoProblem (adapter)  ── 提供 ──► DasspSolver::step()
                  ├─ Y  = dm_->get_DMK_pointer(ik)            (AO 密度矩阵, 每 k)
                  ├─ S(k), H(Y)(k) = hamilt_t->matrix(h,s)    (KS 算符)
                  ├─ W_a(k) = fold(pre_hr[a] ⊗ σ_α)           (约束投影)
                  ├─ xstep: 广义本征 A X = S X ε → X (最大 p 列), P = X w Xᴴ
                  ├─ build_gradient: H(Y) 由新 Y 重建 (hamilt2rho)
                  └─ 回写: λ_a = 由 Λ 提取; update_psi_charge()
```

### 3.1 单环状态机（每 SCF 迭代一步 ADMM）

- 首次进入：建立 `(Y, Λ)`（`Y` = 当前 DMR；`Λ = 0`；`β/δ/τ` 来自 INPUT）。
- 每次 `run_dassp_loop(iter)`：执行**一次** X/Y/Λ（不是内层收敛），把新 λ 写回，
  让 SCF 继续（`skip_solve` 语义按现有 DeltaSpin 流转）。
- 收敛：可行性 `r2 = max_a|Tr(W_a Y)-b_a| < sc_thr` 且 `align` 达标（跨 SCF 迭代累计）。
- 回退：任何一步失败（AO 本征失败 / Gram 病态且 dropRes 超阈 / `dassp_max_iter` 用尽 /
  λ 发散）→ 打印原因 → 回退 `run_lambda_loop` 完成本次 SCF。

### 3.2 任意 AO 广义本征（核心 plumbing）

- `A(k)` = `Y(k) + (1-δ)/β·Λ(k)`（`Mat` dense，k 空间）。
- 复用 `hsolver::DiagoIterAssist<std::complex<double>>::diag_hegvd`（样例
  `lambda_loop.cpp:360`）：输入 dense `A(k)`、`S(k)`、维数 `n_ao(k)`；返回全部本征对。
- 取**最大 p** 列 → `X`；`P = X w Xᴴ`（`w` 来自 `pelec->wg`）。gap = `ε_{n-p}-ε_{n-p-1}`。
- 多 k：每 k 独立推进 `(Y(k), Λ(k))`；`M_ab`/`c` 用 `Σ_k w_k` 求和；`np>1` 用 ScaLAPACK
  分布式布局（`ParaV`），需 gather/scatter 到 dense 或用分布式 `pzhegvd`（后续会话细化）。

### 3.3 DMR 写回与 `H(Y)` 重建

- `Y(k)` → 写回 `dm_->get_DMK_pointer(ik)` → `dm_->cal_DMR()` → `esolver` 的
  `hamilt2rho` 流重建 `ρ` → 重建 `H` 与 `S`（下轮 `xstep`/`build_gradient` 使用）。
- 电荷混合：DASSP 单环的 Y 更新即替代 Broyden 混合；`mix_reset` 时机与新 `H` 对齐。

### 3.4 能量 / 力 / 审计

- `E_DFT = E_KS - Σ λ·M`（`cal_escon`，现有约定）。λ 由 `Λ` 经 `W_a` 基提取（`mu_gauge`）。
- 力/应力本轮不扩面；审计行追加 `dassp: iter/feas/align/r1/gap/rank/dropRes`（默认关）。

---

## 4. 接口（骨架本轮定义，后续填实）

`DasspProblem`（Task 1–6 已定义）由 `DasspLcaoProblem` 实现：

```cpp
class DasspLcaoProblem : public dassp::DasspProblem {
  public:
    DasspLcaoProblem(SpinConstrain<std::complex<double>>& sc, int ik, int nspin);
    int n() const override;                        // n_ao(k)
    int p() const override;                        // 占据带数
    const std::vector<Mat>& W() const override;    // W_a(k)，fold(pre_hr)
    const std::vector<double>& b() const override; // 目标磁矩（按 sc 分量）
    void build_gradient(const Mat& Y, Mat& G) override;   // H(Y)(k)
    void xstep(const Mat& A, Mat& X, Mat& P, double& gap) override; // diag_hegvd
};
```

`SpinConstrain::run_dassp_loop(int outer_step)`（本会话给骨架）：

```cpp
// Skeleton: DASSP SCF single loop not yet implemented -> explicit warning +
// fall back to the legacy BFGS lambda loop. Never silently changes physics.
void run_dassp_loop(int outer_step);
```

---

## 5. 分会话路线（建议）

- **S1（本会话）**：本文档 + 可编译骨架（INPUT/dispatch/entry/BFGS 回退）+ 核心（已完成）。
- **S2**：`DasspLcaoProblem` 的只读部分（`W_a(k)` 折叠、`Y` 读取、`M_ab`、`xstep` 用
  `diag_hegvd`）+ np=1/gamma 子用例；构建 + 诊断对照 `Mi_`。
- **S3**：Y 步（`H(Y)` 重建 + DMR 写回）与单环状态机；非共线 27_Z 上对照 BFGS。
- **S4**：多 k / MPI；28_XY / 26_XYZ 扩展；能量/收敛验收；回归字节一致。

---

## 6. 风险与回退

| 风险 | 回退 |
|---|---|
| 任意 AO 广义本征在分布式布局下不可直接调用 | 先 np=1/gamma dense；多 k 用 gather 到 dense |
| `H(Y)` 重建与 SCF 混合耦合振荡 | Y 步对齐 `mix_reset`；BB 夹紧；停滞回退 BFGS |
| 病态 Gram | 复用秩揭示投影 + `dropRes` 审计 |
| 破坏 legacy | `dassp` 默认关；骨架仅显式开启时告警回退；回归字节一致 |

---

## 7. 本轮交付清单

1. 本设计文档。
2. 骨架：`input_parameter.h` + `read_input_item_other.cpp`（`sc_lambda_strategy=dassp` + `dassp_*`）、
   `spin_constrain.h`（`run_dassp_loop` 声明）、`dassp_loop.cpp`（complex<double> 骨架：告警 + BFGS 回退；
   double 特化：no-op）、`esolver_ks_lcao.cpp`（分派）、`CMakeLists.txt`（编译单元）。
3. `-fsyntax-only` 校验受影响 TU（`spin_constrain.cpp`、`esolver_ks_lcao.cpp`、`read_input_item_other.cpp`、`dassp_loop.cpp`）。
4. 本轮开发文档（AGENTS.md）+ `deltap-development-log.md` + 历史索引更新。

---

## 8. S3e 集成落点（2026-12-08 调查确认，供实现）

LCAO SCF 真实数据流（`esolver_ks_lcao.cpp`）：
- `iter_init()` → `chgmixing_ks_lcao(iter, p_chgmix, ...)`（`:675`）= 每步开始对 rho/DMR 做
  Broyden 混合 —— **这就是要被 DASSP Y 更新替换的"密度更新"步**。
- `hamilt2rho_single()`：solve → `cal_DM_psi`→DMK → `cal_DMR()`（`:239`）→
  `LCAO_domain::dm2rho(...)`（`:1035`）→ `this->chr.rho` → 下步建 H。

忠实单环（`sc_lambda_strategy=dassp`）应：
1. **不跳过 solve**（X 步 = 这次对角化），得到 psi/DMK。
2. 用 **DASSP Y 步替换 Broyden 混合**：`Y←DMK`；`P`=占据投影（由 psi）；`G=H(Y)+...`；
   仿射投影（σ_z 加权、Gram，已验证）；`Y -= η Ghat`；写回 DMK；`cal_DMR`；`dm2rho`。
3. 下步直接用 `rho(Y)` 建 `H`（即电荷自洽被 Y 步吸收）。

需要新增：`SpinConstrain::run_dassp_density_step()`（per-k X/Y/affine/Λ，交错自旋子布局，
已解码）+ 在 `iter_init` 中 `dassp` 分支绕过 `chgmixing_ks_lcao`、改调该步（或先混合再投影）。
风险：β/η 调参、H(Y) 重建时序、DM 写回与 `dm2rho` 一致性——需多轮 build/run 收敛对照。

已验证可复用件（S6.119–S6.121）：广义本征 X 步、旋量 W_a/矩表示（交错、σ_z，0.6%）、
Y 步 Q/M/μ。剩余工作集中在上述 `iter_init`/`hamilt2rho_single` 的密度更新替换。
