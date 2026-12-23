# 2026-12-18 DASSP 外层 SCF 收敛：结合代码基础的可尝试算法方案列表

> 依据：`docs/superpowers/specs/约束DFT外层SCF收敛算法综述.md`、
> `docs/superpowers/specs/2026-12-18-dassp-outer-mixing-convergence-problem.md`。
> 本文把综述中的算法族落到 ABACUS 当前代码结构，给出可执行候选方案、
> 代码挂接点、优先级和实验判据；不是要求一次实现全部，而是为后续迭代选型。

## 1. 当前代码基础与约束

### 1.1 现有主线

- `ESolver_KS_LCAO::iter_init`（`source/source_esolver/esolver_ks_lcao.cpp:680`）：
  nspin=4 且 `sc_lambda_strategy=dassp` 时跳过
  `module_charge::chgmixing_ks_lcao`，即当前 DASSP 外层没有
  Broyden/Pulay/Kerker mixing。
- `run_dassp_lcao_inner`（`source/source_lcao/module_deltaspin/dassp_loop.cpp:1335`）：
  对外层当前 H 做固定-H 约束对角化：
  `H_eff(k;λ)=H_k+Σλ_a W_{a,k}`，解 `Q_a(λ)=target_a`（dense
  Hermitian 对角化 + 自洽占据/化学势 + λ Newton/Broyden/线搜索），
  最后将 λ 写回并做一次 KS/psi/charge 更新。
- `run_dassp_lcao_inner` 内部已具备可复用的昂贵信息：
  - 约束算符 `W_{a,k}`、正交 tilde 基下的 `H_k`；
  - 每次 `eval_q` 得到的 `D(λ)`、`Q(λ)`、最终 `Dlast`、`lambda_dense`；
  - λ Jacobian/χ₀ 近似 `Jbroyd` 及跨外步 cache
    （`spin_constrain.h:973` 的 `dassp_dense_J_cache_`）；
  - `qres` 与外层 `drho` 两个独立残差。
- legacy 路径：
  - `run_lambda_loop`（`lambda_loop.cpp:454`）：modified
    Polak–Ribiere/BFGS-like 内层 λ 优化；
  - `cal_mw_from_lambda`（`cal_mw_from_lambda.cpp:540`）：完整
    HSolver/ELPA 的固定密度 KS 试探；
  - 外层用 `Charge_Mixing`（`source/source_estate/module_charge/`）：
    `mix_rho`/`mix_dmr`、Pulay/Broyden/plain、Kerker 预条件
    （`mixing_gg0`/`mixing_gg0_mag`）、`mix_reset`、`mixing_restart`；
    参数有 `mixing_beta`、`mixing_beta_mag`、`mixing_ndim`、`mixing_dmr`。
- legacy 状态：
  - `run_lambda_loop` 的 `update_psi_charge` 把最终波函数转成
    density/DM；外层 `chgmixing_ks_lcao` 负责混合。
  - DASSP 当前直接把约束后的密度写回，跳过了外层混合器；
    这是“无阻尼、无预条件、无历史加速”的直接固定点迭代。
- 必须注意的数据流问题：
  - LCAO 同时存在 `rho`（实空间电荷）、DMR/DMK（密度矩阵）和
    `pelec`/`psi`；`mixing_dmr=1` 走 `Charge_Mixing::mix_dmr`
    而非仅 `mix_rho`；改动前需确认 DASSP 每个外步写回的是
    DMK/DMR/rho 中哪些，以及 `dm2rho`/`psiToRho` 的同步顺序。
  - nspin=4 的约束同时涉及自旋/电荷通道；`Charge_Mixing` 的 Kerker
    只在平面波/G 空间作用于电荷和磁化通道（`Kerker_screen_real/recip`），
    不能自动识别任意局域投影约束的法向。

### 1.2 本轮实验暴露的关键边界

- 标准 `27_Z/28_XY/26_XYZ`（`scf_nmax=100`）：BFGS 和 DASSP 均未达到
  `scf_thr=1e-6` 的密度收敛；DASSP 约束内层 99/99 外步
  `qres<1e-4`，说明内层约束收敛不代表外层密度 SCF 收敛。
- 27_Z 扩到 `scf_nmax=300`：DASSP/BFGS 均进入密度残差平台/极限环
  （DASSP 末 drho 5.3e-3，BFGS 7.0e-3），不能靠增大步数解决。
- `smear 1e-4` 小 gap：DASSP 外层有 21/79 外步内层 `qres` 瞬态失败
  （max 0.517），说明内层也需要全局化；外层和上层需同时防护。
- `infeasible ±2.9`：DASSP 23 外步达到密度收敛、BFGS 跑满 80 步，
  说明具体目标落点/固定点稳定性强烈依赖初值与约束 landscape。
- 多解/分支问题（FeO+U、强约束）和数值不收敛必须分开处理，不能把
  约束成功当作物理解正确。

## 2. 方案总表

优先级定义：
- **P0**：低成本、直接验证问题/能作为对照基线；
- **P1**：中等改动、预期对标准体系明显改善，优先做消融；
- **P2**：需要新的数据结构/响应信息，研究性较强；
- **P3**：理论/实现成本高，作为论文级或长期备选。

| ID | 方案 | 核心机制 | 预期作用 | 代码侵入度 | 优先级 |
|---|---|---|---|---|---|
| A0 | 联合诊断/安全基线 | drho∧qres∧ΔE 判据、χ₀ 条件数、平台/振荡监测 | 防假收敛、定义所有实验的统一验收 | 低 | P0 |
| A1 | 约束感知的 Periodic Pulay/阻尼直接步 | 多数步线性混合/阻尼，每 k 步 Pulay 外推，混合后 DASSP 重投影 | 最低成本打破无防护固定点/极限环 | 低 | P0 |
| A2 | 投影 Broyden/Pulay 外层（charge + 未约束 DMR 子空间） | 复用 `Charge_Mixing`，只混切向自由度；法向由 DASSP/λ 投影 | 直接测试“旧混合器+约束投影”兼容边界 | 中 | P1 |
| A3 | 自适应阻尼线搜索 | 能量/残差接受准则、步长回溯、AA 停滞时提高 α_min | 防坏步、提升全局鲁棒性 | 中低 | P1 |
| A4 | 稳定化 Projected Anderson/Pulay | 在 T_xM 上定义残差，QR/Powell 正则化、重启、safeguard | 标准固定点加速器与约束投影结合 | 中高 | P1/P2 |
| A5 | 分通道 Kerker + 磁性切向预条件 | 电荷 Kerker/LDOS；磁化用投影/局部 χ₀ 近似，避免污染法向 | 针对金属电荷晃动/磁性软模 | 中高 | P2 |
| A6 | 内层低秩 χ₀ → 外层 Schur 预条件 | 复用 dense λ Jacobian/χ₀ 做外层切向预条件/低秩更新 | 利用 DASSP 已有结构，减少外层迭代 | 高 | P2 |
| A7 | Gonze 式约束残差分解单环化 | 残差分成约束法向+正交补，λ 每步闭式确定 | 真正与标准混合器兼容的单环框架 | 高 | P2/P3 |
| A8 | 耦合 `(ρ,λ)` KKT 拟牛顿/trust-region | 对约束驻点方程做 Schur/Newton-Krylov，局部二阶 | 理论最完整、小 gap 更稳 | 很高 | P3 |
| A9 | 混合/回退生产策略 | DASSP↔legacy BFGS、阻尼/重启、分支记录 | 保底与多解/不可达处理（非单纯加速） | 中 | P0/P1 |

## 3. 候选方案明细

### A0. 诊断、联合收敛判据与安全基线（必须先行）

**目标**：让任何“收敛/效率”结论可比较、可复现。

**内容**：
- 在外层打印/记录：
  - `drho` 滑窗斜率与振荡周期、`drho` 末值；
  - 内层 `qres_max`、`qres_median`、失败外步数、最终 `lambda`；
  - 内层 dense λ 的约束 Gram/χ₀ 条件数指标（可从 `Jbroyd`/Gram
    系统特征值或 Frobenius 条件数估计）；
  - SCF 收敛标志拆成 `constraint_converged` 与 `density_converged`。
- 联合成功判据：
  `drho < scf_thr && max_a |Q_a-target_a| < sc_thr`，另记 `|ΔE|`；
  不满足时禁止用 `FINAL_ETOT` 作为物理结论或报告“CONVERGED”。
- 平台/振荡检测：若滑窗中 `drho` 最小下降/斜率不足或出现周期，标记
  `limit_cycle`，触发后续候选的降级/重置；不能默默跑满 `scf_nmax`。
- 测试纪律：OMP=1 做确定性正确性黄金回归，OMP=4 单独做效率基准并
  重复记录方差；先建立“真正能收敛的控制组”（如调整 smearing/kmesh/
  target/mixing 使 legacy BFGS 可达到 `scf_thr`），否则固定步数比较只能
  说明单位步成本，不能说明到收敛效率。
- 抽样变分探针（参考综述 Sotoudeh 假自洽检测）：对宣称收敛的帧，
  用变分重启/冻结轨道 Janak 检查能量与哈密顿量一致性。

**代码挂接**：`esolver_ks_lcao.cpp` 外层循环日志/收敛标志；
`dassp_loop.cpp` 返回 qres/J/最终 λ；`Charge_Mixing` 或新
`DASSPOuterState` 记录 drho 历史；测试脚本解析 `running_scf.log`。

**验收**：同一算例重复运行的 drho/qres/ETOT/Mi 轨迹可复核；所有后续
方案都报告 dv 两残差和失败类型。

---

### A1. DASSP + 约束感知 Periodic Pulay / 阻尼固定点（第一实验）

**机制**（对应综述 P0：Banerjee Periodic Pulay + 阻尼基础步）：
- 对当前 DASSP 外层映射 `G_DASSP`：
  - 普通外步做阻尼/线性更新 `x_{n+1} = x_n + α (G(x_n)-x_n)`；
  - 每隔 k 步（k=2–3）做一次 Pulay/DIIS 外推；
  - 每次混合后调用 DASSP dense 投影/重算 λ，使 `Q=t` 精确恢复；
  - 电荷通道 α/Kerker 与自旋通道分开；约束法向不进入 Pulay 历史或
    在每次更新后立即投影掉。
- 初版可以先不改 `x` 的完整 DMR/rho 表示，只在外层对
  `rho/DMR` 做标量阻尼/周期外推，然后观察 drho 与 qres。

**实现方式**：
- 最小原型：在 `ESolver_KS_LCAO` DASSP 分支前/后封装 `x_old/x_new`
  与 `α`，通过 `p_chgmix` 或新增 `DASSPOuterMixer` 做带投影的线性/
  Pulay 步。
- 约束投影复用 `run_dassp_lcao_inner` 的最终投影逻辑，或把其返回的
  `Dlast/lambda_dense` 交给投影器；不要在未验证前直接操作 `dftu`/
  磁化通道。
- 需要明确是混 `rho` 还是 `DMR/DMK`：
  - `mixing_dmr=false` 初版混 `rho`（`Charge_Mixing::mix_rho`）；
  - `mixing_dmr=true` 后续测试 `mix_dmr`；两者不得混用未同步。
- `mix_reset` 触发：DASSP 激活、λ 大幅跳变、qres 失败、约束目标/初值
  变化时清空历史。

**风险**：
- Pulay 步可能升能量；重投影可能破坏预测残差；需 A3 的接受准则；
- 若 `ρ→H` 映射对约束法向极敏感，仅投影后处理可能仍导致历史污染。

**验证**：27/28/26 drho 轨迹是否脱离 5e-3 平台；ETOT/Mi 与 legacy
收敛参考；OMP=1/4 对照；记录 wall/updateHk/ELPA/diag。

---

### A2. 投影 Broyden/Pulay 外层（复用 Charge_Mixing，混合后投影）

**机制**：尽量复用现有 `Charge_Mixing` 的成熟实现，但明确约束边界：
- 只混合**电荷 + 未约束密度/DMR 分量**；受约束磁矩/DMR 法向分量由
  DASSP/λ 投影吸收；
- 外层先做 `chgmixing_ks_lcao`（broyden 或 pulay 版本对照），随后调用
  DASSP dense 约束投影（对混合后的密度重建 λ/约束 DM），再进入下一轮
  H 构建；
- 约束法向方向投影可由当前约束算符 `W_a` 和 Gram 矩阵构造
  `P_t = I - ...`；最小可行版可用“DASSP 重投影代替显式 P_t”，但需监测
  混合器历史是否被法向污染。

**代码落点**：
- 解除 `esolver_ks_lcao.cpp:680` 的无条件跳过，加入
  `if (dassp_constrained_mixing_enabled)` 分支；
- 在 `run_dassp_lcao_inner` 返回后/下一轮 iter_init 前安排混合与投影；
- `Charge_Mixing::mix_rho`/`mix_dmr` 保留，但需要新增子空间 mask 或
  在调用前后做投影；Kerker 仅应用于电荷通道，磁化通道用单独参数或关闭；
- 参考 `chgmixing_ks_lcao` 现有 `mixing_restart/mix_reset` 逻辑。

**风险/注意**：
- Broyden/Pulay 历史建立在未投影残差上时会污染；初版必须测试
  `mix_reset` 频率和 `mixing_ndim`，并记录约束紧性；
- `mixing_dmr=true` 涉及 DMR Vs rho 同步和 `mixing_beta_mag`；
  需要确保 DMR 混合后 `dm2rho`/`psiToRho` 不覆盖 DASSP 约束 DM；
- 若直接打开旧混合器就振荡，不能简单归因于“Broyden 不适用”，要比较
  混合变量/投影顺序/历史 reset。

**验证**：与 A1 对比（同 α/k），观察是否比纯阻尼更快；检查混合后
`max|Q-t|`、能量、Mi 和 λ 是否保持；对照 `broyden` vs `pulay`。

---

### A3. 自适应阻尼线搜索（全局化组件，建议与 A1/A2/A4 组合）

**机制**（Herbst–Levitt 类）：
- 外层方向由当前基础步/AA/Pulay 给出，试探步长由线搜索调整；
- 用试探步能量/残差构造二次模型：若预测可信且模型有下降取模型最优
  α，否则 α 减半；
- 接受准则允许“能量下降”或“预条件残差下降”之一（避免 AA 后期
  略升能量的小步被错误拒绝）；
- 连续成功允许增大 α；AA 停滞时提高 α_min/收紧正则化而非一味调小
  `mixing_beta`。

**实现**：
- 在 `ESolver_KS_LCAO` 外层增加 `DASSPOuterLineSearch`：
  给定 trial density/DMR → 构建 H → `run_dassp_lcao_inner`（约束投影）
  → 计算 drho/ΔE；注意每次 trial 需要一次投影/KS，需测量额外成本；
- 如果完整 trial 太贵，可先用当前 H 的二次能量模型/已有
  `dassp_dense` 响应构造预测步（类似 Herbst–Levitt 的免费能量模型）；
- 与 A1/A2 共享 `mix_reset` 与接受统计。

**风险**：LCAO 能量/密度非线性强，二次模型可能失真；需要限制最大
trial 次数与回退；不能用额外 trial 把每步成本推高到失去 DASSP 优势。

---

### A4. 稳定化 Projected Anderson / Pulay（推荐的中期主线）

**机制**：
- 定义切空间残差：
  `R_t(x) = P_t (G_DASSP(x) - x)`；
  约束法向 `C'(x)` 由 `W_a`/约束 Gram 提供，`P_t` 在密度/DMR 可行
  增广空间中构造；
- 在 `R_t` 上做 Anderson acceleration/Pulay/DIIS，历史 `m=5–10`；
- 使用 QR/Powell 正则化、线性相关/条件数超限重启、残差下降 safeguard；
- 每一步混合后重新做 DASSP 约束投影，保证 `Q=t`；λ warm-start/J cache
  可继续复用，但每次外步的 Jacobian cache 在约束/分支改变时清空；
- 对比 `P_t` 的三种实现：
  1. 仅靠 DASSP 投影隐式约束（最容易，先验证）；
  2. 由 `W_a`/Gram 构造显式法向投影（更严格，需推导 AO/DMR 表示下
     `C'` 的实现）；
  3. 变量分解：约束法向由 λ 边变量处理，只对独立密度/DMR切向坐标做 AA。

**代码落点**：
- 新 `DASSPOuterMixer` / 在 `ESolver_KS_LCAO` DASSP 分支中维护历史；
- `run_dassp_lcao_inner` 返回 `D`/DMK、λ、qres、gram；投影函数尽量放在
  `SpinConstrain<complex<double>>` 内以复用 tilde 空间矩阵；
- 历史状态建议放 `SpinConstrain` 或独立 `dassp_outer_mix` 类，避免污染
  legacy BFGS 状态；
- 允许用环境变量/INPUT 切换 `direct / damped / periodic_pulay / projected_aa`
  并记录参数（`mixing_ndim`、`alpha`、`reg`、`restart_threshold`）。

**验证**：小 gap 与 standard 27/28/26；与 A1/A2 的 drho 下降斜率、
迭代数、wall、约束误差、重启次数对比；特别检查约束残差是否始终
`<sc_thr` 而不是混合后回升。

---

### A5. 分通道预条件（电荷 Kerker/LDOS + 磁化切向预条件）

**对电荷通道**：
- 复用 `Charge_Mixing::Kerker_screen_real/recip`（`mixing_gg0`），
  只作用于电荷/标量势预条件；对金属性/大超胞可尝试 LDOS 型预条件
  （需新增 G/实空间权重，不作为首版）；
- 注意标准算例 27/28/26 的 `drho` 平台不只是电荷晃动，还包括磁化
  软模；开启 Kerker 电荷部分应作为消融而非默认万能修复。

**对磁化通道**：
- **不要**直接对 nspin4 磁化向量套 Kerker；
- 需在约束切向空间做投影后再用局部 χ₀/Stoner 型磁预条件；可参考
  Barat–Levitt–Torrent 的 χ₀^diag 思路，但非共线 XY/XYZ/反铁磁
  构型是明显盲区，需先在 Fe2 单 z 约束上验证；
- 现有 `dassp_dense_J_cache_`/内层 `Jbroyd` 可作为磁化切向响应近似，
  后续与 A6 合并。

**验证**：先只开电荷 Kerker（对 BFGS 与 DASSP 相同参数）并记录
drho；确认不改约束/不污染 qres；再逐步测试投影磁预条件；
记录预条件每步额外开销。

---

### A6. 内层低秩 χ₀ / Schur 预条件（利用 DASSP 结构）

**机制**：
- DASSP dense λ 已在固定 H 下提供约束响应 `J_λλ=∂Q/∂λ`（当前
  `Jbroyd`）；进一步把它扩展为切向密度残差的低秩 Jacobian 近似
  （类似 Das–Gavini LRDM/LRDMA 的思路：Krylov/历史方向 + Gâteaux
  响应 → 低秩 J；线性度/残差超阈值清空历史）；
- 外层切向预条件用该低秩响应 + 电荷 Kerker 分块组合，法向仍由
  DASSP λ 精确控制；
- 可选把 `(ρ,λ)` 写成 Schur 补：
  `S = J_xx - J_xλ J_λλ^{-1} J_λx`，只对切向 x 做准牛顿，
  `J_λλ^{-1} J_λx` 来自 dense 内层响应；
- 与当前 `dassp_dense_J_cache_` 跨外步 warm start 合并，增加线性度
  检测/重置。

**实现风险/成本**：
- 需要明确外层变量是 rho 还是 DMR/DMK，以及如何定义 `J_xλ`；
  需要额外矩阵乘法/低秩更新，标准小体系上可能不如直接 AA；
- 先从“复用已有 dense J 做切向标量/小矩阵预条件”做，不要一上来实现
  完整 Schur 响应。

---

### A7. Gonze 式约束残差分解 / 势基单环化

**机制**：
- 参考 Gonze 等：把自洽残差分解为约束方向分量 + 正交补空间普通
  势/密度残差；约束方向分量由乘子 λ 每步闭式确定（多约束用交叉
  Gram `W_IJ` 求逆）；正交补空间交给标准 Pulay/AA；
- 与当前 DASSP dense λ 的对应关系：当前 dense λ 本质是固定-H 的
  投影/乘子求解，外层可尝试把它改造成“约束-正交残差分离”的显式
  单环，而不是直接混合完整密度。

**难点**：
- Gonze 原始框架基于势/平面波/权函数形式；LCAO 的 DMR 非正交、
  投影定义和自旋表示不同，需要重新推导 `R_cDFT` 在 LCAO/DMR 上的
  形式；
- 文献已有 PBE 非共线不收敛反例，不能假定单环化自动鲁棒；
- 建议先在简化模型/小体系验证残差分解和 Gram 闭式 λ，再决定是否
  完整移植。

---

### A8. 耦合 `(ρ, λ)` KKT 拟牛顿 / trust-region（长期研究）

**机制**：
- 把外层约束自洽写成 KKT 残差：
  `F(ρ,λ) = [H[ρ] 自洽方程; Q[ρ]-t]`；
- 利用 DASSP dense 的 `∂Q/∂λ` + 有限差分/低秩构造约束 Jacobian，
  对切向变量做 Newton-Krylov/trust-region/Levenberg–Marquardt；
- 与 A6 的 Schur 补预条件同源，但更彻底地同时更新密度和乘子；
- 需严格监控约束可行性、能量下降、λ 范数与多解分支。

**适用**：标准算例无法解决、需要真正二阶收敛/小 gap 场景时的研究
备选；实现和验证成本高，不建议作为第一轮工程改动。

---

### A9. 生产级回退与多解/分支管理（贯穿所有方案）

- 任何 DASSP 外层方案必须有回退：
  `projected AA/Pulay → damped direct → legacy BFGS`，并记录切换原因；
- 多解/分支（FeO+U、双稳、磁性多解）不能用收敛算法“消失”：
  记录初值、最终 ETOT/磁矩/λ/分支，按目标/初值分层报告；
- 对不可达目标（λ 发散、约束 Gram 病态、qres 长期不降）给出
  `UNREACHABLE`/警告而非继续循环；
- 不要使用二次罚替代精确乘子作为最终高精度方案（综述已指出非精确
  罚和病态 Jacobian）；
- 结果输出区分 `density_converged`、`constraint_converged`、
  `branch/flip`、`limit_cycle` 四个状态。

## 4. 建议实施顺序与最小实验闭环

### 阶段 1（1–2 周）：A0 + A1 + A3 基础
1. 增加联合残差/失败分类日志与真正收敛控制算例；
2. 在 DASSP 外层加阻尼/周期 Pulay 调度（先只混 rho，不做 DMR
   mixing），每步后 DASSP 投影；
3. 加简单接受/回溯，记录 drho 平台是否打破；
4. 对照 legacy BFGS（broyden/pulay 两种外层）和当前 DASSP direct。

### 阶段 2（2–4 周）：A2 + A4
1. 在明确数据流后接入 `Charge_Mixing` 的电荷/未约束分量混合，
   分别测 `broyden` 与 `pulay`；
2. 实现 projected Anderson/Pulay（先隐式靠投影，后推导显式切空间
   投影/变量分解）；
3. 测 small-gap、overlap、standard 27/28/26；记录约束误差、迭代数、
   wall、失败类型。

### 阶段 3（研究性）：A5 + A6 + A7
1. 电荷 Kerker / 磁化切向预条件消融；
2. 用 dense J/χ₀ 做外层低秩/Schur 预条件；
3. 若 AA/Pulay 仍不足，再评估 Gonze 残差分解或 KKT 拟牛顿原型。

## 5. 建议的统一对比表（每次迭代更新）

| 方案 | 算例 | density_conv | constraint_conv | outer steps | inner steps/eval | drho | qres max | wall | 失败分类 |
|---|---|---|---:|---:|---:|---|---:|---:|---|

必需做三种对照：
1. 当前 DASSP direct（无混合）；
2. legacy BFGS 两层循环（同 `mixing_type` 和参数）；
3. 候选 DASSP 外层方案（同初值/分支/线程设置）。

OMP=1 做正确性黄金回归；OMP=4 做效率并重复（至少 2–3 次）报告
方差；不要用一次固定 `scf_nmax` 的末态能量替代“到收敛”比较。

## 6. 需要避免的误区

- 直接把 legacy Broyden/Pulay/Kerker 全量套在 DASSP 约束 DM/rho 上，
  不定义切空间/投影/reset；
- 用“调小 `mixing_beta`”作为唯一线性化手段（综述已指出 AA/线搜索
  场景下可能反向停滞）；
- 只看 `qres<sc_thr` 或 `drho<scf_thr` 单一判据，忽略另一残差、能量
  一致性和多解分支；
- 用增大 `scf_nmax` 逃避平台/极限环；
- 未确认 `rho`、DMR/DMK、`pelec` 更新的同步关系就混用
  `mix_rho`/`mix_dmr` 与 DASSP 投影。

## 7. 与综述章节/候选实现的对应关系

- 综述 §2/§3.1 Periodic Pulay → 本文 A1；
- 综述 §3.2 自适应线搜索 → A3；
- 综述 §3.3 稳定化 AA/DAAREM → A4；
- 综述 §3.5/§5 预条件/低秩 χ₀ → A5/A6；
- 综述 §4.1–4.2 cDFT 乘子/单环化/Gonze 残差 → A7；
- 综述 §4.3 罚函数边界 → A9 禁止作为高精度主方案；
- 综述 §6 联合判据/假自洽/多解 → A0/A9。

## 实施修正（2026-12-18 A0/A1 首轮）

- 当前代码实际在 `ESolver_KS::iter_finish` 仍调用 `Charge_Mixing::mix_rho`，
  默认 DASSP 使用 Broyden/Pulay（四分量，含磁化）而非无混合直接固定点；
  `chgmixing_ks_lcao` 的跳过只影响初始化/restart/DMR 分配。
- 因此 A1 应表述为“替换/增强不具约束感知的默认 Broyden/Pulay rho 混合”，
  而不是“从零加入外层混合”。首轮新增 env 控制的自定义
  `off/damped/pulay/periodic_pulay` 原型：27_Z 上 Pulay alpha=0.2、
  ndim=16 实现 61 步联合收敛；off/damped 无预条件会发散。
