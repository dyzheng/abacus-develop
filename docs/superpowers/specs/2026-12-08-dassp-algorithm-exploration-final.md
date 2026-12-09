# DASSP 约束求解器替代：完整算法探索文档（最终版，2026-12-08）

> 本文档是分支 `mbis` 上"DASSP 约束 DFT 求解器替代"探索的**单一权威长篇记录**：
> 公式、实现细节、全部尝试（含负结果）、实现层失败模式与根因、最终结论。
> 目标体系：非共线 LCAO Bcc-Fe₂ DeltaSpin（`27/28/26_LCAO_DS_S4_*`，目标 M=±2.0）。
> 配套分轮文档见 §11。

---

## 0. 摘要（TL;DR）

1. **忠实移植 DASSP 的"密度矩阵单环"到真实 KS：不可行**。根因是 `grad f=Y` 在真实 KS 中是
   Fock（能量量纲 Ry），而 `Y` 是无量纲密度；naive 密度梯度步 `Y-=η·Fock` 量纲失配、破坏电子数
   → 能量爆炸。需要"Fock→密度"的度量/预条件（研究级）。
2. **工程化替代 ALM 单环（约束嵌入 SCF）：稳定可用、能量与 BFGS 一致到 ~1e-3 eV**，但固定罚系数 k
   不把力矩压到严格阈值；自适应/无收敛帧/内层罚项等变体均因结构性或实现性问题失败。
3. **逐 SCF 迭代的对偶自适应在原理上不可靠**（跨迭代 H 随密度变化="移动 H"）；内层固定-H 罚项因
   污染 `lambda_save` 差量而发散。**可靠且有理论依据的位置是固定-H 的内层 λ 优化（现有 BFGS）**。
4. **结论**：对 on-site 良态约束（Gram 近对角、cond≈1），**DASSP/ALM 的结构优势不触发，BFGS 即可靠工具**；
   ALM 固定小 k 单环是可行的"近似一致"版本。已在真实体系验证所有数值构件（广义本征、旋量约束算子、
   矩表示、ALM）。

---

## 1. 问题与目标

DASSP（Su, Hu, Liu, Hu, arXiv:2608.05682）是求解**约束 DFT（CDFT）SCF** 的优化算法：把"内层 SCF +
外层乘子"的两层结构，改造成"密度矩阵 X/Y 分裂"的单环 ADMM，以获得更好的收敛（尤其小能隙/病态约束）。

本项目目标（`mbis` 分支）：在 **LCAO DeltaSpin（`module_deltaspin`）** 上实现 DASSP，
作为现有 `run_lambda_loop`（BFGS 乘子优化）的可选替代（`sc_lambda_strategy`），
在非共线 Bcc-Fe₂ 上验证"能量/磁矩与 BFGS 一致 + 效率"。

---

## 2. 约束 DFT / DeltaSpin 数学

约束问题（约束相对目标 `t_a` 的局域磁矩）：

```
min_{ρ}  E_KS[ρ]      s.t.   M_a[ρ] = t_a,   a = 1..m
```

DeltaSpin 以 Lagrange 乘子 `λ_a`（Ry/uB）把约束势注入有效哈密顿：

```
v_con(r) = Σ_a λ_a W_a(r),      H_KS → H_KS + Σ_a λ_a (σ_α ⊗ P_a)
E'       = E_KS - Σ_a λ_a·(M_a - t_a)
```

其中 `W_a = σ_α ⊗ P_a`（非共线 α=x,y,z；`P_a` 为原子 on-site 投影）。
LCAO 中磁矩由密度矩阵 `D` 得到：`M_a = Tr(W_a D)`，自旋子 DMR 存储为交错 2×2 块
（`[ρ0, ρx; ρy, ρz]`，自旋子下标 `= 2·orb + spin`），`Mz = Σ_k Tr((σ_z⊗P_a) D_k)`。

现有两层求解：外层 SCF（Pulay/Broyden 混合密度）+ 内层 BFGS 优化 `λ`（`run_lambda_loop`）。

---

## 3. DASSP 算法（三步 ADMM）

变量：`Y`（密度矩阵）、`X`（占据轨道系数）、`P = X w X^H`（占据投影）、`Λ`（对偶矩阵）。
超参：β（罚）、δ（阻尼）、τ（对偶步）、η（BB 步）。约束 `Tr(W_a Y)=b_a`。

**X 步**（纯对角化，取最大-p 本征子空间；`Y` 是占据投影，占据模为最大本征值）：

```
A = Y + (1-δ)/β · Λ
A X = S X ε            (LCAO 广义本征；S 为重叠)
X ← 最大 p 个本征矢,  P = X w X^H
gap = ε_{n-p} - ε_{n-p-1}
```

**Y 步**（投影梯度 + 精确可行）：

```
G     = grad f(Y) + (1-δ)Λ + β (Y - P)
c_a   = Tr(W_a G)
M_ab  = Tr(W_a W_b)                      (小 m×m Gram)
μ̂     = solve_gram_symmetric(M, -c, rcond)   (秩揭示：丢弃病态方向)
Ghat  = G + Σ_a μ̂_a W_a
η     ← clipped alternate Barzilai–Borwein (BB1/BB2)
Y     ← Y - η Ghat
Y     ← project_affine(Y):  M·μ = (b - Tr(W Y)),  Y += Σ μ_a W_a    (精确可行)
```

**Λ 步**：

```
Λ ← (1-δ) Λ + τ β (Y - P)
```

**收敛判据**：`r2 = max_a |Tr(W_a Y)-b_a|`（可行性）、`align = ||Y-P||_F`、
`r1 = KKT 残差`；`r2<tol_feas 且 align<tol_align`。

**广义本征实现**（LCAO，`S≠I`）：Cholesky `S=LL^H`，`C=L^{-1} A L^{-H}`，标准 Jacobi 本征，`X=L^{-H}W`；
`X` 满足 `X^H S X=I`。

**秩揭示 Gram**：`M_ab=Tr(W_a W_b)`；重叠病态时用截断 SVD（`mbis_alm::solve_gram_symmetric`），
丢弃 `|λ|<rcond·λmax` 方向，其残差记为 `dropRes`。

---

## 4. ALM / 罚项 / 对偶（工程化替代）

**增广拉格朗日（ALM）**——把约束折叠进 SCF（单环）：

```
E_ALM = E_KS + Σ_a [ μ_a (M_a - t_a) + (k_a/2)(M_a - t_a)^2 ]
v_con = Σ_a [ μ_a + k_a (M_a - t_a) ] W_a
outer: μ_a ← μ_a + k_a (M_a - t_a)
```

`k_a`（罚，Ry/uB）标定：`k_a = kappa_target / |χ_a|`，`χ_a = dM_a/dμ_a`（响应）；
注入势阻尼：`α_a = 1/(1 + k_a|χ_a|)`（避免反馈过刚）。
误差记账：`E_DFT = E_band(带约束势) - Σ λ·M = E_KS(constrained)`；收敛时 `M=t`，`E → E_KS` 物理值。

**与 DASSP 的关系**：DASSP 的 Y 步（密度分裂）在真实 KS 需"Fock→密度"度量；ALM 把度量交给
SCF 的密度混合（Pulay/Broyden 本身是密度响应预条件），因此是可行的"单环"工程化等价物。

---

## 5. 代码架构与实现细节

### 5.1 文件
| 文件 | 作用 |
|---|---|
| `source/source_lcao/module_deltaspin/dassp_solver.h` | 自包含 ADMM 核心（herm_trace/herm_eigh/广义本征/occupied_projector/DasspProblem/DasspSolver::run） |
| `source/source_lcao/module_deltaspin/dassp_model_problem.h` | 矩阵模型（单测用） |
| `source/source_lcao/module_deltaspin/dassp_loop.cpp` | `run_dassp_loop`（诊断+回退）、`run_dassp_density_step`（密度 Y 步，gated）、`run_alm_scf_step`（ALM 单环） |
| `source/source_lcao/module_deltaspin/spin_constrain.h` | 声明 + ALM/DASSP 状态成员 |
| `source/source_lcao/module_deltaspin/template_helpers.cpp` | `double` 特化 stub（链接） |
| `source/source_esolver/esolver_ks_lcao.cpp` | `sc_lambda_strategy` 分派（bfgs/linear_scan/dassp/alm） |
| `source/source_io/module_parameter/{input_parameter.h,read_input_item_other.cpp}` | INPUT：`sc_lambda_strategy`、`sc_alm_k`、`dassp_*` |
| `tools/dassp_solver_test.cpp` | 核心单测 24 断言 |
| `tests/17_DS_DFTU/{dassp_fe2_s4,alm_fe2_s4}` | 非共线 Bcc-Fe₂ 测试用例 |

### 5.2 关键既有 API（复用，不改）
- `elecstate::DensityMatrix`：`get_DMK_pointer(ik)`（自旋子 DMK）、`cal_DMR()`、`get_DMR_pointer`。
- `hamilt::Hamilt<TK>`：`updateHk(ik)`、`matrix(h,s)`（稠密 H(k),S(k)）。
- `folding_HR`：实空间 HContainer → k 空间稠密。
- `DeltaSpin` 算子：`get_pre_hr(iat)`（**自旋子维**，nbasis=nrow=2×n_ao）、`update_lambda()`、`cal_moment`。
- `cal_mw_from_lambda(istep)`：**受控响应** Q(λ)（在施加 λ 下重新对角化）；BFGS 的 Q 来源。
- `cal_mi_lcao`：从 DMR 的矩（滞后）。
- `hsolver::DiagoIterAssist::diag_hegvd`：子空间广义本征（样例 `lambda_loop.cpp:360`）。

### 5.3 自旋子布局（关键，实测解码）
- nspin=4 `pre_hr` 为**自旋子维**（`get_nbasis()==nrow==108==2×54`），非轨道维 54。
- DMK 自旋子**交错**：index `= 2·orb + spin`。
- 约束算子 `W_a=σ_z⊗P_a`：`W[2μ+s,2ν+s']=σ_z[s,s']·P[μν]`；`Mz=Σ_k Tr((σ_z⊗P_a)D_k)`，**每 k 权重 1**。
- 实测：`Qz=±2.16` vs `cal_moment` 的 `Mi_z=±2.15`（误差 **0.6%**）。

### 5.4 策略分派
- `sc_lambda_strategy=bfgs`（默认）：现有 BFGS λ 内层（可靠）。
- `=alm`：`run_alm_scf_step` 每 SCF 迭代注入罚项势、更新 μ（实验）。
- `=dassp`：默认回退 BFGS（骨架）；`ABA_DASSP_REAL=1` 才走密度 Y 步（实验，未收敛）。

---

## 6. 已验证的可复用构件（真实非共线 Bcc-Fe₂）

| 构件 | 验证结果 |
|---|---|
| 核心 ADMM `dassp_solver.h` | 24 断言全 PASS；与 python 原型 `‖Y_cpp−Y_proto‖_F=5.6e-6`（同一不动点） |
| SCF 骨架 + 回退 | 全量构建 664 对象 EXIT=0；`27_Z` bfgs `ETOT=-6777.7010`，dassp 回退一致、无回归 |
| 广义本征 X 步（真实 H,S） | `maxResidual=3.7e-13`、`maxOrthErr=2.6e-14`（nlocal=108，nk=4） |
| 旋量 W_a / 矩表示 | `Qz` vs `Mi_z` 误差 0.6%（交错+σ_z 验证） |
| Y 步数学 Q/M/μ | `Qz≈2.16, M_aa=264.4, μ_affine≈-6e-4`（良定） |
| 约束 Gram | `maxTr(WaW)=63.3`，跨原子≈0，cond≈1（**良态**） |

---

## 7. 全部尝试与负结果（数据）

BFGS 基线 `ETOT=-6777.7010 eV`，目标 M=±2.0（总 |M|=4.0）。

| # | 方案 | 做法 | 结果 | 性质 |
|---|---|---|---|---|
| 1 | 密度 ADMM（内层，冻结 H） | X=eigen(A)、Y=H+Λ+β(Y−P)、Y−=η Fock | feas=4e-15 但 **ETOT=-9519**（爆炸） | 实现错误（电子数/量纲）|
| 2 | 密度投影（单次仿射，solve 后） | 对 DMK 做精确可行投影 | ETOT=-6777.82，\|M\|≈2.22 偏离，与 Broyden 竞争 | 近似 |
| 3 | **ALM 固定 k=0.05（每 SCF 迭代推进）** | v=μ+kd(Q−t), μ+=kd(Q−t) | maxres 2→0.52→0.065→**0.01–0.09**；**ETOT −6777.70（Δ≤1.3e-3）**；\|M\|4.18 | **可行近似** |
| 4 | ALM k=0.15 / 1.0 | 加大固定 k | 平台 0.51 / 发散 \|M\|→8.9 | k 过刚 |
| 5 | ALM χ 自适应（逐迭代 secant） | k=κ/\|dQ/dλ\|+阻尼 | κ0.5/0.2 发散，κ0.1 振荡 | 结构性（χ 噪声+移动 H）|
| 6 | ALM 信赖域（逐迭代） | 残差降则接受放大 kd，否则回滚 | 卡 0.47，kd 塌 1e-4 | 结构性（滞后）|
| 7 | lagged ALM（drho 门控 μ 推进） | 只 drho<thr 推进 μ | settled=0（drho 恒~0.02–0.04），μ 不动 | 结构性（无收敛帧）|
| 8 | **受控-Q ALM（修 lagged bug）** | cal_mw 取 Q | min maxres **~4e-4**（k=0.03），但振荡回 0.15–0.19 | 修 bug 后仍受移动 H 限 |
| 9 | 受控-Q + rollback + freeze | 行搜索+冻结 | kd 塌 1e-4，卡 0.19，ETOT −6777.762 | 结构性（移动 H）|
| 10 | 内层 λ 加罚项（固定 H，正确位置） | λ += k(spin−target) 再 cal_mw | pen0.3/0.6 **发散**（\|M\|→32） | 实现错误（污染 lambda_save 差量）|

---

## 8. 实现层失败模式与根因分析

1. **量纲/度量失配（#1 爆炸）**：真实 KS `grad f=Fock`（Ry）vs `Y`（无量纲）。
   `Y-=η·Fock` 量纲不一致；且**减去 Fock 改变 `Tr(Y)`（电子数）**、破坏幂等/占据结构 → 能量爆炸。
   正确需"Fock→密度"度量/预条件（如用 SCF 混合子或密度响应 Hessian），并保持 `Tr(Y)=nelec`。
2. **移动的 H（#5/#6/#7/#8/#9）**：`run_alm_scf_step` 每次 SCF 迭代开头 `cal_mw_from_lambda`
   对角化的 `H` 由**上一密度**构造；esolver 迭代间改密度 → **每次 Q 测于不同 H**，跨迭代残差本质含噪。
   干净 `Q(λ)` 只存在于**固定 H 内的多次对角化**（内层 `run_lambda_loop`）。→ 逐 SCF 对偶**原理不可靠**。
3. **滞后 Q（#3 vs #8）**：用 `cal_mi_lcao`（上一密度）而非受控 `cal_mw` 使 min maxres 停在 ~0.05；
   改为受控后降到 ~4e-4（#8）——**证明是真实实现 bug**，但移动 H 仍限其稳定收敛。
4. **λ 差量污染（#10）**：`cal_mw_from_lambda` 用 `lambda-lambda_save` 增量构造 H；直接改 `this->lambda_`
   会把罚项当 λ 增量**逐内步累积重复施加** → 正反馈发散。正确需 DeltaSpin 算子级"绝对罚项通道"。

**结论**：负结果**部分是实现错误**（#1 电子数/量纲、#3 滞后 Q、#10 差量污染，均可定位），
**部分是结构性障碍**（#5–#9 的移动 H：真实 KS 的 H 依赖密度，无法在跨 SCF 迭代上做干净 Q(λ) 对偶）。

---

## 9. 最终结论与推荐

- **忠实 DASSP 密度单环：不可行**（量纲/度量 + 电子数，研究级）。
- **ALM 单环（固定小 k=0.05）：可行、稳定、能量与 BFGS 一致到 ~1e-3 eV**，磁矩 ~0.1 μB 内；
  但固定 k 不达严格阈值 `sc_thr`。**这是本架构下唯一稳定的单环交付**（`sc_lambda_strategy=alm`）。
- **逐 SCF 迭代的自适应对偶（secant/trust-region/受控-Q/rollback/lagged）：结构上不可靠**（移动 H）。
- **内层固定-H 罚项：需算子级绝对通道才能正确**（现有 λ 钩子会污染差量发散）；且对良态 on-site 约束收益小。
- **务实推荐**：生产用现有 **BFGS λ**（可靠收敛、收紧）；`alm` 固定 k 作为可行近似/诊断。
  DASSP/ALM 的潜在优势需在**多约束耦合/小能隙/病态**体系上才可能体现，届时可考虑：
  (a) 算子级绝对罚项通道 + 内层固定-H 的 ALM 加速；(b) 带响应预条件的密度单环。

---

## 10. 复现与文件清单

**构建/测试**
```bash
# 核心单测
g++ -std=c++14 -O2 -I source tools/dassp_solver_test.cpp -o /tmp/dst && /tmp/dst
# 全量构建
cmake --build build --target abacus_basic_para -j14
# BFGS 基线（默认）
cd tests/17_DS_DFTU/27_LCAO_DS_S4_Z && OMP_NUM_THREADS=4 mpirun --allow-run-as-root -np 1 ../../../build/abacus_basic_para
# ALM 单环（固定 k=0.05）
cd tests/17_DS_DFTU/alm_fe2_s4 && OMP_NUM_THREADS=4 mpirun --allow-run-as-root -np 1 ../../../build/abacus_basic_para
```
INPUT：`sc_lambda_strategy alm` + `sc_alm_k 0.05`（可选 env `ABA_ALM_K`）。

**关键参数**：`sc_lambda_strategy={bfgs|linear_scan|dassp|alm}`；`sc_alm_k`（默认 0.05 Ry/uB）；
`dassp_beta/delta/tau/max_iter`（实验）。

---

## 11. 关联文档与提交

分轮权威文档（`docs/superpowers/specs/`）：
- `2026-12-08-dassp-single-loop-lcao-deltaspin-design.md`（总设计）
- `2026-12-08-dassp-scf-single-loop-refactor-design.md`（SCF 级重构设计 + S3e 落点）
- `2026-12-08-dassp-s2b-e2e-skeleton-validation.md`（S3a–S3e 逐项验证）
- `2026-12-08-dassp-alm-single-loop.md`（ALM 单环 + 自适应/lagged/内层罚项负结果）
- `2026-12-08-dassp-solver-replacement-attempts-summary.md`（尝试汇总）
- `docs/superpowers/plans/2026-12-08-dassp-single-loop-lcao-deltaspin.md`（实现计划）
- `deltap-development-log.md` S6.115–S6.130

主要提交（`git log`）：核心+骨架、骨架 e2e、S3a Gram、S3b-X 广义本征、S3c 旋量 W_a、S3d Y 步、
S3e 落点、S3e 密度步(负)、ALM 单环、自适应(负)、lagged(负)、受控-Q(负)、内层罚项(负)、本文档。
