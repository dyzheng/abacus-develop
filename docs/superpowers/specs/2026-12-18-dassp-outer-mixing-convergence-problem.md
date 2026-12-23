# 2026-12-18 DASSP 外层密度混合与收敛策略：问题说明与文献调研提纲

> 目的：给出一份独立、可复用的技术问题说明，供后续文献调研和算法选型使用。
> 重点不是重述 DASSP 内层公式，而是明确 **DASSP 外层 SCF 的约束固定点问题**、
> 当前实现为什么不收敛、旧 Broyden/Pulay/Kerker 为什么不能直接复用，以及值得
> 调研和实验的算法族。

## 1. 背景与问题定义

ABACUS 的 DeltaSpin/LCAO 约束 DFT 目前有两条路径：

1. **原两层循环（legacy，`sc_lambda_strategy=bfgs`）**
   - 外层：电子密度/DMR 的 SCF 迭代 + Broyden/Pulay 类电荷混合；
   - 内层：每个外步调用 `run_lambda_loop`（`lambda_loop.cpp:454`），用
     modified Polak–Ribiere/BFGS-like 优化器更新 λ；每次 λ 试探通过
     `cal_mw_from_lambda`（`cal_mw_from_lambda.cpp:540`）做固定密度的完整
     HSolver/ELPA 对角化并计算 `Mi`；
   - 内层收敛后更新 DM/波函数，进入下一次外层密度迭代。
   - 本测试中的外层 `INPUT` 为 `mixing_type broyden`（Johnson 改进 Broyden，
     DIIS/拟牛顿类；不是显式 `diis` 关键字；`pulay` 是 Pulay/DIIS 类选项）。

2. **DASSP dense-λ 单环路径（`sc_lambda_strategy=dassp`，nspin=4）**
   - 在 `run_dassp_lcao_inner`（`dassp_loop.cpp:1335`）中，对当前外层的
     固定 H 构造正交 tilde 空间矩阵 `H_k` 和约束算符 `W_{a,k}`；
   - 对试探 λ 解固定 H 约束对角化：
     `H_eff(k;λ) = H_k + Σ_a λ_a W_{a,k}`，
     通过占据/全局化学势得到 `D(λ)` 和 `Q_a(λ)=Tr(W_a D(λ))`；
   - 用 dense Newton/Broyden（首次有限差分，后续 rank-1 更新 + 线搜索）解
     `Q_a(λ)=target_a`；
   - 把最终 λ 写回 DeltaSpin 算符，做一次 KS/psi/charge 更新（
     `cal_mw_from_lambda(0)` + `update_psi_charge`）；
   - nspin=4 时外层 `iter_init` **跳过** `chgmixing_ks_lcao`
     （`esolver_ks_lcao.cpp:680-684`），因此当前 DASSP 的外层实际上是
     “约束对角化直接更新密度”的固定点迭代，没有旧外层混合器参与。
   - 此外已实现跨外层 λ warm-start 与 dense Jacobian cache
     （`spin_constrain.h:973` 等）以降低固定 H λ 内层成本。

因此当前问题可以分成两个层次：

- **内层问题**：固定 H 下 λ/约束子问题的求解（dense Newton/Broyden）；
- **外层问题**：H 依赖密度/DMR，约束后的密度如何迭代到 Kohn–Sham 自洽点。
  **本轮要研究的核心是外层问题，但外层策略必须和内层约束投影协同设计。**

## 2. 已观察到的现象（当前仓库工作区）

### 2.1 标准约束算例：都未达到密度收敛阈值

输入来自 `tests/17_DS_DFTU/{27_LCAO_DS_S4_Z,28_LCAO_DS_S4_XY,26_LCAO_DS_S4_XYZ}`，
`scf_nmax=100`、`scf_thr=1e-6`、OMP=4 串行：

| 算例 | 方法 | 外层 SCF | λ 更新外步 | 内层优化步（总/均/最大） | 约束试探求解 | wall/s | 末 drho |
|---|---|---:|---:|---|---|---:|---:|
| 27_Z | BFGS | 100 | 99 | 227 (2.29/9) | 355 `cal_mw` / 356 HSolver（1424 ELPA） | 26.73 | 2.25e-3 |
| 27_Z | DASSP | 100 | 99 | 213 dense Newton (2.15/9) | 320 `eval_q`（1280 `diag_hegvd`） | 26.39 | 7.81e-4 |
| 28_XY | BFGS | 100 | 99 | 256 (2.59/9) | 413 `cal_mw` / 414 HSolver（1656 ELPA） | 28.04 | 2.34e-4 |
| 28_XY | DASSP | 100 | 99 | 273 (2.76/9) | 382 `eval_q`（1528 `diag_hegvd`） | 28.06 | 3.97e-3 |
| 26_XYZ | BFGS | 100 | 99 | 272 (2.75/9) | 445 `cal_mw` / 446 HSolver（1784 ELPA） | 28.34 | 1.59e-4 |
| 26_XYZ | DASSP | 100 | 99 | 240 (2.42/10) | 360 `eval_q`（1440 `diag_hegvd`） | 29.49 | 2.65e-4 |

关键事实：

- 所有标准算例都打印 `!!SCF IS NOT CONVERGED!!`（密度 `drho` 未达 `scf_thr`）；
- DASSP 的约束内层在 99/99 外步都满足 `qres<1e-4`（max 约 `1e-4`），但**外层
  density 仍未收敛**；
- 内层迭代次数并非大幅减少：DASSP dense λ 试探 (~320–382 次) 与 BFGS
  内层完整 KS 试探 (~355–445 次) 是同量级；成本只是从完整 ELPA/Hamiltonian
  更新转移到固定-H 稠密对角化 + λ 控制开销；
- 4 线程下墙钟基本持平（27_Z 略快、28_XY 持平、26_XYZ 慢约 4%）；
  OMP=1 正确性对照显示 ETOT 差为 `2.5e-6 – 3.4e-4 eV`，约束矩一致，但外层
  仍未密度收敛，且 28_XY 对 OMP 线程非确定性敏感。

### 2.2 放宽步数后仍不收敛

把 27_Z 的 `scf_nmax` 从 100 增到 300（OMP=4，其余不变）：

| 方法 | wall/s | 末 drho | 最后 20 步 drho 范围 | 状态 |
|---|---:|---:|---|---|
| DASSP | 79.78 | 5.33e-3 | 3.56e-3 – 8.56e-3 | NOT CONVERGED |
| BFGS | 85.29 | 6.97e-3 | 5.04e-3 – 1.10e-2 | NOT CONVERGED |

两者都进入密度残差平台/极限环，而不是单调下降；因此“增大 `scf_nmax` 到
自洽”不是 DASSP 的外层收敛方案。

### 2.3 病态约束场景提供了额外信号

- **重叠投影**（Fe 第二原子移到 0.05,0.05,0.05）：DASSP 约束 79/79 外步
  `qres<1e-4`，墙钟 21.26 s（BFGS 23.52 s）；外层仍远未收敛。
- **小 gap**（`smearing_sigma=1e-4`）：BFGS 内层次数爆炸到 1913 步（均
  24.2，14 个外步用满 100），ELPA 14992 次，总 wall 84.93 s；DASSP
  约束内层 568 步（均 7.19），但有 21/79 个外步 `qres>1e-4`（max 0.517，
  早期外步 Newton/线搜索瞬态失败），最后外步恢复，总 wall 49.25 s。
- **极端目标 ±2.9 uB**：DASSP 23 个外步就达到密度收敛（`scf_is_converged`），
  BFGS 跑满 80 步；wall 6.87 vs 19.90 s，ETOT 差 `1.5e-5 eV`。
- 这些结果表明：**内层约束稳定性和外层密度稳定性是两个不同问题**；
  外层还依赖混合/固定点策略，DASSP dense-λ 不自动解决外层。

## 3. 外层数学问题：约束固定点与切空间

令 `x` 表示外层迭代变量（候选：电荷密度 `ρ` / 自旋密度 / LCAO DMR/DMK；
具体变量选择本身是调研问题）。对其定义：

1. **约束流形** `M = {x : c_a(x) = t_a, a=1..m}`，其中 `c_a` 是约束矩
   `Q_a[DMK(x)]` 或等价算符投影（当前 dense 内层用固定-H 的
   `Q_a(λ)=Tr(W_a D(λ))` 来定义约束）。
2. **DASSP 约束映射** `G_DASSP: x ↦ x̃`：给定外层 `x` 构造 `H[x]`，用
   dense-λ 求解 `Q(λ)=t`，再由最终波函数/DM 产生约束后的 `x̃`；
   当前 `x_{n+1}=G_DASSP(x_n)`（无外层混合）。
3. **外层固定点条件**：
   - 密度自洽：`x* = G_DASSP(x*)`（或 `ρ*=ρ[H[DMK(x*)]]`）；
   - 约束满足：`c_a(x*)=t_a`；
   - 联合残差：`R_outer = x - G_DASSP(x)`，但必须在约束切空间上度量。

约束流形在 `x` 处的切空间和法空间：

```
T_x M = { δx : C'(x) δx = 0 }
N_x M = range( C'(x)^* )
P_t = I - P_n         （投影到 T_x M）
```

当前 DASSP 的直接迭代等效于把完整残差 `R = G_DASSP(x)-x`（含法向分量）
直接/隐式反馈回外层。普通 Broyden/Pulay/Kerker 的问题在于：

- 它们假设外层固定点残差是普通欧氏空间残差；若对完整 `x` 混合，线性组合
  会产生法向分量，导致约束 `Q_a` 偏离目标，并破坏 Broyden 割线方程；
- 约束的“正确响应”应当由 λ/约束投影吸收（法向自由度），而不是由密度混合器
  随意混合；
- Kerker 是电荷密度/G 空间预条件（`mixing_gg0` 等），不知道磁场/DMR 中
  哪些分量受约束；直接开在 nspin4 磁密度上会扭曲约束方向；
- 旧实现里外层混的是电荷/DMR（含 `mixing_dmr`、`mixing_beta_mag` 等），
  而 DASSP 同时在每个外步直接写约束 DM/rho；不先定义清晰的数据流就同时
  打开两套更新会重复混合、污染 DIIS 历史。

**因此真正的问题可以形式化为：**

> 在一个约束流形 `M` 上求解非线性固定点 `x = G(x)`，其中 `G` 的每次求值
> 可能很贵（需构建 H、做 dense-λ 约束对角化/KS 更新），且 `G` 的 Jacobian
> 在约束法向附近病态/奇异常见。需要构造一个约束感知的外层加速/混合算法，
> 在保持 `c(x)=t` 的前提下降低外层迭代次数和总成本，并对非收缩/多解情况
> 有可靠检测和回退。

## 4. 旧混合器兼容性的分层结论

### 4.1 不能直接做什么

- 不能在 DASSP nspin4 已直接写约束 DM/rho 的同时，无条件打开未修改的
  `chgmixing_ks_lcao` 外层混合；
- 不能把受约束磁矩/DMR 全分量交给普通 Broyden/Pulay；
- 不能把 Kerker 直接当作全自旋 DMR 的预条件器；
- 不能只看 `qres<sc_thr` 就宣告 SCF 收敛（当前每次外层内层都 qres 收敛，
  但密度 drho 不收敛）；
- 不能只靠增大 `scf_nmax` / 调小 `mixing_beta` 当作收敛保证。

### 4.2 可以尝试的兼容层次

1. **最小工程方案（诊断/验证用）**：
   - 保留外层 Pulay/Broyden 混合电荷 + 未约束 DMR 分量；
   - 每个外步在混合后做 DASSP dense 约束投影，恢复 `Q=t`；
   - 约束激活/λ 大幅跳变/qres 异常时 `mix_reset`；
   - 电荷用 Kerker（`mixing_gg0`），磁化/约束法向不使用普通 Kerker；
   - 需要明确 `mixing_dmr`、`mixing_beta_mag`、`mixing_gg0_mag` 只在
     什么子空间生效。
2. **约束切空间混合/加速（推荐研究主线）**：
   - 在 `T_x M` 上定义残差 `R_t = P_t(G_DASSP(x)-x)`；
   - 对 `R_t` 使用 projected Anderson/DIIS/Pulay/Broyden 或 nonlinear
     GMRES/NGMRES；
   - 混合后的 `x` 重新投影回 `M`，保证约束可行性；
   - 预条件器也投影到切空间（如电荷 Kerker + 自旋投影/分块预条件）。
3. **耦合 `(ρ, λ)` / KKT 拟牛顿**：
   - 以 `(x, λ)` 为变量写约束驻点方程，使用 DASSP 的 dense χ₀/λ Jacobian
     构造 Schur complement 或约束 Jacobian；
   - 在切空间做 Newton-Krylov/trust-region，而不是简单密度混合；
   - 可作为更昂贵但理论更完整的参考算法。

### 4.3 收敛判据与安全机制

- 联合判据：`drho < scf_thr` **且** `max_a |Q_a-target_a| < sc_thr`
  **且**（可选）`|ΔE|`/KKT 残差达标；分别打印两个状态；
- 外层监测 `drho` 平台/振荡（类似 `scf_os_*` / slope 检测），触发降级：
  damped direct fixed point、Projected DIIS、或回退 legacy BFGS；
- 内层 dense Newton 需解析 χ₀ 或 trust-region/Levenberg，避免 small-gap
  下 qres 瞬态发散（当前已观测到 max 0.517）；
- 处理 OMP 线程/ELPA 非确定性：正确性黄金回归固定 OMP=1，效率基准固定
  OMP=4 并重复/记录方差；
- 外层固定点本身可能有多个解（如 FeO+U 双稳），算法不能保证找到全局解；
  需要记录初值/分支/能量并明确区分“数值收敛”与“物理多解选择”。

## 5. 值得调研的算法族（按优先级/方向）

> 以下是调研清单，不是已定结论；重点是寻找能同时处理约束流形、昂贵映射
> 求值、非线性固定点和病态 Jacobian 的方法。

1. **约束 Anderson/DIIS/Pulay/Broyden 混合**
   - projected Anderson acceleration / constrained DIIS / manifold Anderson；
   - 线性约束切空间上的 Pulay/DIIS、Broyden 更新；
   - 带 safeguard 的 Anderson（damping、history 截断、条件数检测）；
   - 与电荷 Kerker / 自旋分块预条件的组合方式。
2. **非线性固定点/Krylov 加速**
   - Anderson acceleration、NGMRES、nonlinear GMRES、Arnoldi/Krylov 加速
     SCF；
   - Broyden/Pulay 的收敛性、Jacobian 条件数、噪声/线搜索/regression；
   - 约束 KKT 系统的 Newton-Krylov / Jacobian-free Newton-Krylov；
   - trust-region / Levenberg–Marquardt 对固定点残差的全局化。
3. **约束 DFT/SCF 专属方法**
   - constrained SCF / constrained density mixing / projected density；
   - 增广拉格朗日、罚函数、对偶/原始-对偶 SCF；
   - direct constrained minimization / constrained search；
   - 约束流形上的 quasi-Newton / Riemannian 优化；
   - 多约束、线性相关/病态约束 Gram 的 rank/投影/预处理；
   - 电荷/自旋/局域矩约束下密度混合的物理约束保持（charge sum rule、
     spin moment、DMR vs rho 一致性）。
4. **利用 DASSP 内层结构的算法**
   - 用 dense λ 的 `∂Q/∂λ`（χ₀）和约束 Gram 构造外层 Schur complement；
   - 外层只对约束切向密度做 DIIS，法向由 λ/投影精确控制；
   - 两层/单层混合：DASSP 作为约束投影器 + 外层 Anderson/DIIS；
   - 用内层 Hessian/响应信息做 preconditioner，而不是仅用标量 Kerker。
5. **收敛性与失效诊断**
   - SCF 多解/亚稳分支、假带隙、近零模（当前 27/28/26 的 drho 平台与
     Fe2 target 3.8 历史研究都指向此类）；
   - 极限环/周期检测、残差谱分析、固定点 Jacobian 估计；
   - 约束不可达/病态 Gram/强约束（λ 变大、响应变硬）的提前检测；
   - 何时应判 UNREACHABLE/切换初值/回退 BFGS，而非继续增加 `scf_nmax`。

## 6. 实验与验证协议建议

### 6.1 必做对照

1. 当前 DASSP direct fixed point（无外层混合）；
2. legacy BFGS 两层循环（统一 `mixing_type`，建议同时测 `broyden` 与 `pulay`）；
3. DASSP + 候选外层混合（projected Broyden/Pulay/Anderson 等）；
4. 候选算法与 legacy BFGS 在真正收敛的算例上比较“到收敛的迭代数/墙钟”；
5. 消融：关闭/打开 Kerker、`mixing_dmr`、`mix_reset`、warm start/J cache、
   解析 χ₀/trust region。

### 6.2 算例矩阵

- **先构造真正收敛的控制组**：当前 27/28/26 在 `scf_thr=1e-6` 下 legacy 也不收敛，
  不能作为唯一基准。可尝试更宽松/物理上可达的设置（例如适当增大 smearing、
  加密 k 网格、调整 target/mixing 参数），先用 legacy BFGS 确认能跑到
  `drho<scf_thr`，再作为“到收敛”效率对比。
- **标准算例**：27_Z、28_XY、26_XYZ（约束残差/golden ETOT/Mi 对比；OMP=1
  做确定性正确性，OMP=4 做效率）。
- **病态矩阵**：
  - 小 gap：`smearing_sigma=1e-4`（当前 DASSP 内层 Newton 瞬态失败）；
  - 重叠/近线性相关投影：Fe 原子靠近、约束 Gram 条件数/秩诊断；
  - 极端/不可达目标：±2.9 uB 或更大，观察 λ 硬化/收敛早期退出；
  - 多约束：x/y/z 全约束、多原子/更多约束；
  - DFT+U 双稳：FeO+U（`tests/deltap_feo_spin_scan`）用于区分数值不收敛
    和物理分支翻转；
  - 其他历史体系：MgO 电荷远侧（`tests/deltap_mgo_scan`）、mixing 历史
    污染（`tests/deltap_dual_iteration` noreset）。

### 6.3 每个算例记录字段

- 外层：SCF 迭代数、是否达到联合判据、`drho` 轨迹/末值/斜率、是否极限环；
- 内层：λ 更新外步数、dense Newton 步数/最大步数、`eval_q`/`diag_hegvd`、
  `qres` 轨迹/max/失败次数、最终 λ；
- 性能：wall、`updateHk`、完整 KS/ELPA、`diag_hegvd`、`dm2rho`、其他；
  OMP 线程数、重复次数/方差；
- 正确性：ETOT、Mi 各分量 vs target、与收敛 legacy 参考的差、约束可行性
  `max|Q-t|`、能量/密度一致性；
- 失败分类：慢收敛 / 平台/极限环 / 发散 / 约束内层失败 / 分支翻转 /
  线程非确定性。

## 7. 代码挂接点

- `source/source_esolver/esolver_ks_lcao.cpp:680-684`：当前 nspin4 DASSP
  跳过 `chgmixing_ks_lcao`；候选外层混合的接入点。
- `source/source_lcao/module_deltaspin/dassp_loop.cpp:1335`
  （`run_dassp_lcao_inner`）：固定-H dense-λ 约束求解及最终
  `cal_mw_from_lambda`/`update_psi_charge`；需要暴露/复用约束投影、
  `qres`、最终 `D/DMK`、约束 Gram/Jacobian。
- `source/source_lcao/module_deltaspin/dassp_loop.cpp` 中部 dense λ
  Newton 循环：当前首次有限差分 + Broyden + 线搜索 + 跨外层 Jacobian cache
  （`spin_constrain.h:973`）；可替换为解析 χ₀/trust-region 的位置。
- `source/source_lcao/module_deltaspin/cal_mw_from_lambda.cpp:540`
  （`cal_mw_from_lambda`）：legacy 完整 KS 试探/固定 λ 的 Mi 计算；
- `source/source_lcao/module_deltaspin/lambda_loop.cpp:454`
  （`run_lambda_loop`）：legacy 内层 BFGS/PR λ 优化器；
- `source/source_lcao/module_deltaspin/spin_constrain.h`：`lambda_`、
  `Mi_`、`target_mag_`、`dassp_dense_J_cache_` 等状态；
- 参数：`sc_lambda_strategy`、`mixing_type`（broyden/pulay/plain）、
  `mixing_beta`、`mixing_beta_mag`、`mixing_ndim`、`mixing_dmr`、
  `mixing_gg0`/`mixing_gg0_mag`、`mixing_restart`、`scf_thr`、`scf_nmax`、
  `sc_thr`、`sc_scf_thr_mode`。

## 8. 待文献调研回答的关键问题

1. 约束流形上最合适的变量是 `ρ`、DMR/DMK 还是 `(ρ, λ)`？投影 `P_t`
   在 AO/DMR 空间还是实空间/G 空间定义最便宜且数值稳定？
2. Anderson/DIIS 的历史量和残差应如何投影，才能保证约束 `Q=t`、避免
   历史污染，并在 λ 更新/约束切换时正确 reset？
3. 约束流形上是否存在可证明的局部收缩/拟牛顿收敛条件？对近零模、假带隙、
   多解分支如何安全检测？
4. Kerker 电荷预条件怎样和自旋约束切空间组合？是否应使用分块/投影
   Kerker 或基于 dense χ₀ 的 Schur 预条件？
5. 固定-H dense-λ 的 Jacobian/χ₀ 能否直接作为外层 Projected DIIS/Broyden
   的近似 Jacobian？如何与有限差分/Broyden 更新融合？
6. 应该保留“外层混合 + DASSP 约束投影”的两层结构，还是做真正的
   `(ρ,λ)` 单层约束拟牛顿？两者在实现量、鲁棒性和每外步成本上的权衡？
7. 对于无法达到 `scf_thr` 的物理/数值平台（如当前 standard 测试），
   正确的收敛判据是什么？何时应判为 UNREACHABLE、切换初值或回退 BFGS，
   而不是继续增大 `scf_nmax`？

## 9. 关联记录与数据位置

- `docs/superpowers/specs/2026-12-18-dassp-vs-bfgs-comparative-testing.md`：
  标准/病态对比测试、成本分解、迭代步数、扩展 300 步测试；
- `docs/superpowers/specs/2026-12-18-dassp-acceleration-warm-jacobian-pathological-stability.md`：
  warm start/Jacobian cache 加速及病态投影/小 gap/极端目标测试；
- `docs/superpowers/specs/2026-10-30-deltaspin-scf-stability-research.md`：
  LCAO DeltaSpin 近零模/假带隙/极限环的既有根因分析；
- `docs/superpowers/specs/2026-09-14-dual-iteration-inner-schedule.md`：
  inner/outer μ 调度、mixing reset 与 settle 检查；
- 测试数据目录：`/tmp/compare_standard`、`/tmp/compare_patho`、
  `/tmp/extended_27_*300`（均为本轮本地运行结果，输入来自
  `tests/17_DS_DFTU`）。

## 代码核实更正（2026-12-18 A0/A1 实施轮）

实施 `chgmixing_ks` / A0/A1 时核实到此前文档的一个事实错误：`iter_init`
中跳过的 `chgmixing_ks_lcao` 只负责混合器初始化/restart/`mixing_dmr`
分配；真正的 `Charge_Mixing::mix_rho` 仍在 `ESolver_KS::iter_finish`
执行。因此当前默认 DASSP 路径并非“无外层混合的直接固定点”，而是仍用
Broyden/Pulay `mix_rho`（nspin4 电荷+磁化四分量，默认 `mixing_beta=0.4`、
`mixing_beta_mag=1.6`），只是该混合没有约束感知投影/切空间限制。
- `ABA_DASSP_OUTER_MIX=off`（真正跳过 mix_rho，直接固定点）在 27_Z 上发散
  到 ETOT -2979 eV，说明不能简单关闭混合；
- 新增 env-gated `damped/pulay/periodic_pulay` 自定义外层混合后，Pulay
  alpha=0.2/ndim=16 使 27_Z 61 步达到 drho<1e-6 且 qres<1e-4；默认路径
  保持不变。详见 `2026-12-18-dassp-a0-a1-outer-mixing-implementation.md`。
