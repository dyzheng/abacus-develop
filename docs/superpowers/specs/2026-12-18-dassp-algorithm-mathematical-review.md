# DASSP 外层收敛算法的数学视角 Review 与值得专门研究的数值实验

日期：2026-12-18
依据：当前工作区实现、`2026-12-18-dassp-outer-convergence-exploration-review.md`、
`DASSP外层收敛下一步算法方向分析.md` 以及 A0–A9 实测结果。
目的：从数值分析/优化/动力系统视角审查当前算法，指出尚未被实验区分的数学
问题，并给出可执行的专项数值实验清单。

## 1. 当前算法到底在解什么数学问题

### 1.1 三个不同的变量空间

当前实现同时出现三个对象，但文档/日志经常混用：

1. **实空间电荷/磁化密度** `rho`（长度为 `nspin*nrxx`）；
2. **密度矩阵** `DMK`/`DMR`（约束 `Q_a = Tr(W_a DMK)` 自然定义在此空间）；
3. **KS 哈密顿量/势** `H=H[rho]`（由 rho 通过 Hartree/XC/外势等非线性映射
   构造，LCAO 下再折叠到 AO/H_k）。

设 `y` 表示 DMK（或 DMR），`P` 表示 `y -> rho` 的线性/网格投影，
`F` 表示 KS 求解/占据构造，`C_a(y)=Tr(W_a y)-t_a`。DASSP dense-λ 实际实现
可抽象为：

```
给定外层输入 x（当前代码主要是 rho 或 DMK）
  H = H[P(x)]
  在固定 H 下解：Q_a(λ; H) = Tr(W_a D(λ,H)) = t_a
  输出 y_out = D(λ*,H) 或由最终 KS solve 得到的 DMK
  外层混合：x -> M(x, y_out)
```

约束流形为 `M = {y : C(y)=0}`。当前实现中，`x` 的混合空间可能是 rho，
而约束定义在 DMK；`P` 是多对一/非可逆的，因此在 rho 上做线性混合不等于
在 M 上做切向混合。代码中 `dmr_rho≈drho` 的实测结果正是这种不一致的直接
证据之一，但需要用独立残差审计确认它不是诊断定义/`rho_save`语义造成的假象。

### 1.2 固定-H 内层问题的数学结构

固定 H 下，dense-λ 试图解一个带线性约束的密度矩阵问题：

```
D(λ) = argmin_{D in K} Tr((H + Σ λ_a W_a) D) - Tr(λ t)
Q_a(λ) = Tr(W_a D(λ)) = t_a,
```

其中 `K` 是物理可行集（Hermitian、电子数、`0≤D≤1`/Idempotency、有限温度
occupations 等）。理想情况下：

- 对偶函数 `g(λ) = min_{D∈K} [Tr((H+λW)D)] - λ·t` 是凹函数；
- `∂g/∂λ = Q(λ)-t`，其 Hessian 理想上为
  `J_{ab}=∂Q_a/∂λ_b`，应是对称半负定（因 min over affine functions 是凹的）；
- 若 `K` 为凸集、有限温度 smearing 使占据平滑，则 `g` 可微；在 T=0/小 gap/
  占据跳变处，`Q(λ)` 可能不可微、非单调甚至多解；
- 约束线性相关/近相关时 `J` 奇异/病态，Newton 方向不唯一；Broyden/有限差分
  会引入非对称/非保守的 `J` 近似，`solve_gram_symmetric` 的 rcond 截断会
  丢弃方向而不一定被外层可见。

当前代码用 `J` 有限差分/rank-1 Broyden 对称化、线搜索、最近加入的
Levenberg fallback 和强制末步 escape；这些是工程启发式，尚无固定-H 收敛
定理/条件数分析，也没有显式检查 `J` 的符号、对称性、秩和最小特征值。

### 1.3 外层问题应是约束固定点 / KKT，而不是普通欧氏固定点

外层理想方程是：

```
x* = G(x*)   （密度自洽）
C(y*) = 0    （约束精确满足，y*=density from KS/constrained solve）
```

其局部动力学由 `DG` 在切空间 `T_x M` 上的谱决定。`DG` 依赖 H 的导数、
占据导数、约束乘子响应；不能仅由 `drho` 的大小推断收缩性。普通
Broyden/Pulay/Kerker 的理论通常假设普通欧氏仿射固定点：
`x_{k+1}=x_k+β(F(x_k)-x_k)`，其收敛判据是 `DF` 的谱半径/条件数；
在约束流形上应改为 projected residual `P_t(G(x)-x)` 与切向预条件，
当前 rho 混合既没有显式 `P_t`，也没有约束流形上的误差度量。

此外，cDFT 的约束能量在乘子方向上通常是极大/鞍点结构（原文献指出
约束 KS 态对约束势是极大且唯一条件有限）；因此在约束问题上直接做
“能量下降”线搜索需要非常小心：能量对 λ 是极大方向，对密度是极小/非凸
方向，普通能量单调性不是外层混合的自然 merit function。必须区分
`E_DFT[ρ]`、约束泛函 `E - λ(Q-t)` 和 KKT 残差的单调性。

## 2. 从数学家视角对当前算法/证据的批评

### 2.1 变量和残差定义尚未构成严格收敛证明对象

1. **r 混合 vs y 混合**：rho 与 DMK/DMR 不是同一坐标系；`P` 的非线性
   会在混合后改变约束投影、破坏割线方程。当前 DMK Pulay 已证明比 DMK damped
   稳定，也把 27_Z 压到几 e-6，但还未与 rho-space Pulay 做受控的“同一约束
   度量、同一预条件、同一收敛判据”比较；`pulay_proj` 的 OMP=4 结果也存在
   线程差异（一次 83 步收敛、另一次 100 步未收敛）。
2. **`mi_err_max` 与 `qres` 的数值相等需要审计**：E1 日志中多组
   `mi_err_max` 与 `qres` 到 6 位有效数字相同（例如 27 默认末步两者均约
   `6.13e-7`，28 默认均约 `2.49e-5`）。这可能是合理的（最终 KS solve 与
   dense solve 同一 Q），也可能是 `Mi_`/qres 使用了同一中间量或被覆盖的
   诊断伪影。必须独立计算 `Q_dense`、`Q_final=Tr(W·DMK_final)` 和
   `Mi_cal_mi_lcao` 三条路径并逐项核对，不能把它们当一个独立证据。
3. **`dmr_rho` 可能受诊断实现影响**：E1 在 `hamilt2rho_single` 开头通过
   复制 rho、调用 `dm2rho(DMR)`、再恢复 rho 计算 `dmr_rho`。应确认
   `dm2rho` 是否修改其他状态（charge/rho_save/rhog、renormalize），以及
   在 rho-only、DMK-only、无混合三种情形下 `dmr_rho` 是否仍与 `drho`
   一致；否则“变量不一致是主因”的结论可能是循环论证。
4. **标准算例/控制组的公平性不足**：
   - `scf_thr=1e-4` 的 28/26 控制组中，BFGS 用默认 Broyden、DASSP 用自定义
     Pulay（alpha0.2/n16/Kerker1），外层混合器不同，不能严格归因于
     “DASSP vs BFGS”；必须做同外层混合器（两者均 Broyden/Pulay 或同
     projected mixer）的对照；
   - 固定 `scf_nmax=100` 的 wall 是固定预算成本，不是到收敛成本；标准
     28/26 在无约束 legacy 下也不能到 1e-6，因此“不收敛是 DASSP 缺陷”
     缺少适格对照；
   - 需要报告 OMP=1 的确定性结果与 OMP≥4 的分布，不应只报单次样本。

### 2.2 内层 numerical optimization 的假设未被验证

- **非光滑/多解**：在 T=0 或小 gap 下，`Q(λ)` 是阶梯/近奇异响应；有限
  difference `dlam=1e-4` 可能跨过占据边界；Broyden 更新用的割线差分在
  小 gap 可能给出错误 Jacobian；smear σ=1e-4 已有 21/79 外步 qres 失败，
  LM 仅降到 5/79，说明“固定-H 内层总能唯一解到 target”不成立。
- **Broyden 对称化是否合法**：真实 `∂Q/∂λ` 对称（Hessian），但 Broyden
  秩-1 更新 + 人为对称化并不保持真正的多重割线条件；这可能破坏拟牛顿
  收敛性，尤其在多约束 (26_XYZ, m=6) 下。应比较精确解析 χ₀、有限差分和
  Broyden 的 Jacobian 误差/谱。
- **线搜索目标非光滑**：`max|Q-target|` 非光滑，线搜索只看 max residual；
  Levenberg fallback 用 `JᵀJ` 法方程，要求 `J` 是可靠导数；无 rank/条件数
  检查，且 `no_improve_forced` 明确接受不降残差的步，可能破坏严格收敛
  证明。应定义平滑适当 merit function（如加权 L2 KKT 残差 + 约束惩罚）
  并检查 LM/trust-region 的接受条件和全局化。
- **内/外层容差不匹配**：`sc_thr=1e-4` vs `scf_thr=1e-6`。内层 inexact
  Newton 的误差如何传播到外层密度残差没有定量关系；qres~1e-4 可能产生
  drho 噪声/平台，也可能不是（此前收紧到 1e-5 未改善，需系统实验而非
  单次）。需做 `sc_thr`、`dlam`、Broyden/解析 J、外层阈值的 2D 收敛表。

### 2.3 外层映射 G 的谱/动力学几乎未被测量

- 当前只有 drho、qres 轨迹和若干混合器成败，没有 `DG`（或有限
  difference 方向导数）的特征值、条件数、对称部分、切向/法向分量。
- 需要解释为什么同一配置 OMP4 一次收敛一次不收敛：是 `DG` 有接近 1 的
  软模、还是 ELPA 线程噪声改变了 basin、还是 `rho_save`/mixing 状态时序？
  没有谱/动力学分析无法区分。
- 28/26 的 1e-5 平台可能是：真实不稳定/极限环、外层固定点谱近零模、
  内层 qres 误差下限、网格/ELPA 噪声、约束变量不一致或输入本身收敛难度
  的叠加；当前证据无法唯一归因。

### 2.4 约束投影/物理可实现性与变分一致性

- DASSP dense `D` 来自固定-H 的特征态/占据；`ABA_DASSP_WRITE_DENSE_DM`
  将 `Dtilde` 直接转回 DMK；随后 `cal_DMR`/`dm2rho` 用于下一轮 H。
  数学上必须问：
  1. 写回的 `D` 是否仍然幂等/满足 `0≤D≤1`/N-representable？在 T=0 下
     混合不同 H 的密度矩阵通常不再是幂等纯态；
  2. `ABA_DASSP_OUTER_DMK` 线性混合不同外步的复 DMK，是否破坏 Hermitian、
     Pauli/自旋表示、电子数/幂等性？当前只是线性混合，没有投影/纯化；
  3. dense 输出与最终 KS solve 得到的 psi/eigenvalues/DMR 不一致时，
     能量、力、应力是否仍是某个变分泛函的导数？
- 需要显式验证约束矩 `Tr(W DMK)` 与 `Mi`、`Mulliken/Becke`、`rho` 自旋
  积分的度量关系；尤其 `dm2rho`/`symmetrize_rho` 是否与约束算子对易。

### 2.5 约束资格、病态与多解

- 当前只测试简单 on-site Fe₂、m=2/6；尚未系统研究：
  - `W_a` 线性相关/近相关（重叠原子、多个局部投影），Gram 秩/条件数；
  - 约束目标接近边界/不可达，KKT 乘子 λ 发散/多 λ 解；
  - 对称性/简并（自旋旋转、占据简并）下的约束流形奇异；
  - `Q(λ)` 多解/迟滞/分支翻转（FeO 双稳、强关联、AFM）。
- 数学上需要 LICQ/MFCQ 或约束 Gram 秩条件、Slater 条件、KKT 二阶条件；
  当前实现没有条件数/秩诊断和显式 `UNREACHABLE/分支` 判据（仅有日志）。

### 2.6 预条件与算法的理论依据不足

- Kerker 针对长程 Coulomb 电荷晃动；将它用于 nspin4 磁化通道或把
  custom alpha 与 `mixing_beta` 耦合，可能改变不同体系的谱但不保证
  改善；`precondition_rho_real` 在 `mixing_beta<=0.1` 时会静默不生效，
  与自定义 `alpha` 的语义耦合是设计隐患。
- A6/A8 的 Schur/χ₀ 预条件尚未有 `R_xλ` 映射；用任意标量/历史近似
  不能称为响应预条件。需要明确 preconditioner `P` 作用的变量空间、
  对称性、正定性和对约束法向的投影。
- A7 `split_pulay` 失败不是 Gonze 分解的反例，而是分解轴（实空间
  charge/magnet）与数学约束法向（`span{W_a}`）不一致；需要用严格的
  LCAO 势/密度矩阵表示重新推导。

## 3. 最值得专门讨论和设计数值实验的潜在问题

### 3.1 P0：必须先审计的“测量问题”（否则后续算法结论不可信）

1. **独立 qres/Mi/约束三路径审计**：
   - 目标：验证 `Q_dense`、`Tr(W·DMK_final)`、`cal_mi_lcao`、`Total Magnetism`
     是否一致；排查 `mi_err_max==qres` 是物理一致还是诊断依赖；
   - 实验：在 27/28 的单帧上同时输出四条路径；改变 `ABA_DASSP_WRITE_DENSE_DM`、
     DMK Pulay、不同 λ；计算差值/相关性；
   - 判据：若路径间差 >1e-6 或 `mi_err` 不是独立量，先修正诊断/约束定义，
     停止用其归因。

2. **残差定义与 `dmr_rho` 伪影审计**：
   - 目标：证明 `dmr_rho≈drho` 是否真实变量不一致，还是 `rho_save`/
     `dm2rho`/恢复逻辑造成；
   - 实验：无混合、rho-Pulay、DMK-Pulay、`WRITE_DENSE_DM`、不同迭代
     分别计算 `||rho_mix-rho_DMR||` 与 `drho`；在 `rho_mix` 后直接重建
     `DMR(DMK)`，检查 `rho_save` 生命周期；
   - 判据：两者在多种配置下独立相关且无定义依赖才可作为主因证据。

3. **同算法、同混合器、同阈值的公平对照**：
   - 目标：消除 BFGS/Broyden vs DASSP/Pulay 的混淆；
   - 实验：控制组 `scf_thr=1e-4` 上四组：
     BFGS+Broyden、BFGS+Pulay、DASSP+Broyden、DASSP+Pulay；
     固定初值/线程/目标，OMP=1 与 OMP=4 各重复；
   - 观察：到收敛迭代数、wall、ELPA/diag、ETOT/Mi、失败类型；
   - 判据：只有同混合器对照才能量化 DASSP 内层/单环贡献。

4. **物理可实现性/变分一致性审计**：
   - 目标：检查 dense写回/DMK混合后的 DMK 是否保持 Hermitian、电子数、
     幂等性/占据谱、`Tr(W·DMK)`；检查 `E_DFT`/力/应力是否对应同一状态；
   - 实验：对 27/28 单帧计算 DMK 本征值、`D^2-D`、`Tr D`、约束矩阵残差，
     比较 dense writeback、final KS solve、混合 DMK 三种状态的能量/导数；
   - 判据：若混合 DMK 不物理/能量不一致，先建立投影/纯化/重构流程，再
     讨论收敛。

### 3.2 P1：数学结构实验（决定算法方向）

5. **固定-H 内层双对偶/单调性/多解实验**：
   - 模型：2-level/一维限制模型 + Fe₂；
   - 扫描 λ 得到 `Q(λ)` 曲线，测 `∂Q/∂λ` 对称性、特征值符号、条件数、
     非光滑点（小 gap/简并）；比较解析 χ₀、有限差分 `dlam`、Broyden；
   - 目的：验证内层的凸/凹性、唯一性、Newton/LM 的全局收敛条件和
     `sc_thr` 选择；寻找多解/跳跃边界。

6. **外层 `DG` 谱与收缩性实验**：
   - 在固定外步构造有限差分方向导数/Arnoldi 低秩近似，测
     `DG` 和预条件 `P^{-1}DG` 的特征值/奇异值/对称部分；
   - 比较 rho vs DMK 变量、不同 Kerker/alpha/Pulay；将谱与 drho 轨迹
     相关性定量化；
   - 在 27/28 上做小扰动方向扫描，解释 OMP 非确定性/平台。

7. **约束流形几何与投影距离实验**：
   - 测混合后 `Q-t` 法向分量、切向分量、`P_t` 投影前后范数；
   - 比较 rho-Pulay、DMK-Pulay、projected-Pulay、dense writeback；
   - 改变原子距离/投影重叠/多约束，测 Gram 条件数/秩（LICQ 失效）。

8. **内/外层 inexactness 传播实验**：
   - 扫描 `sc_thr`（1e-2..1e-8）、`dlam`、解析 J/有限差分/LM、外层
     `scf_thr`；记录 `qres` 与 `drho` 的稳态 floor、迭代数、wall；
   - 目的：区分内层误差下限与真实外层固定点谱；确定自适应内层容差。

9. **离散化/线程噪声地板实验**：
   - OMP=1/4、OpenBLAS=1/4、不同 ecut/grid/kmesh/smearing、ELPA/不同
     diagonalization 求解器；重复并统计方差；
   - 目的：界定 `1e-5–1e-4` drho 是算法/物理还是离散化/线程噪声；
     为 28/26 设定可证明的收敛判据。

10. **多解/分支/变分稳定性实验**：
    - 对 27/28/FeO+U/强约束做目标/λ/smearing homotopy 与多初值重启；
    - 记录能量分支、Mulliken/onsite/Becke、Hessian/二阶 KKT 符号，
      用直接最小化/强阻尼探针检查假收敛；
    - 目的：区分“数值不收敛”和“物理多解/分支选择”，建立算法不能负责
      的边界。

### 3.3 P2：算法专项实验（各候选方法的判别设计）

11. **Pulay/Anderson 在约束流形上的理论与基准**：
    - 在 toy constrained quadratic/KS 模型上测 history、regularization、
      safeguard、gain θ_k、重启频率和收敛阶；再在 Fe₂ 上验证；
    - 比较 projected-AA、DMK-Pulay、rho-Pulay、Periodic Pulay 的
      方差/收敛域，而非只看单轨迹。

12. **预条件器谱实验**：
    - 对电荷/磁性/约束切向分别测 Kerker/LDOS/χ₀^diag/R_xλ-Schur
      预条件后的条件数/谱和成本；明确每种预条件作用的变量空间和法向
      投影；在 AFM/noncollinear 上验证盲区。

13. **Gonze 残差分解 / KKT/Schur 原型验证**：
    - 先在解析 toy/简化密度矩阵模型上实现约束法向+正交补残差分解，
      验证 `R_xλ`/Schur 的局部二次收敛，再接 LCAO；
    - 比较 augmented Lagrangian、Gonze、DASSP dense、projected-AA 在
      退化约束/小 gap/多约束上的可行性、λ 有界性与成本。

### 3.4 P3：工程可复现性与扩展性实验

14. **MPI/大规模/输入参数化验证**：当前所有外层实验主要 serial OMP；
    需验证 MPI 下 Gram 归约、静态状态、history 同步、DMK/DMR 并行布局；
15. **多几何/多初值/参数扫描统计**：至少 3 个体系 × 多个目标/初值/
    线程，报告置信区间，避免把 27_Z 单点调参当普遍结论。

## 4. 结论性 Review 意见

1. **DASSP dense-λ 内层目前是一个有合理数学基础的固定-H 约束对偶
   求解器**，但其收敛性依赖 `Q(λ)` 的光滑性、Jacobian 准确性与约束
   Gram 非退化；当前实验只覆盖良性 Fe₂ on-site 约束，不能据此认为
   内层对一般多约束/小 gap/强关联稳健。
2. **当前真正的瓶颈是外层变量空间/固定点/约束投影，而非单纯混合器
   参数**：`dmr_rho≈drho`、DMK damped/Pulay 对比、split_pulay 失败都
   指向这一点；但必须先完成独立残差/约束路径审计与公平对照，否则会
   把实现/诊断伪影误归因于算法。
3. **“收敛”必须是可验证的数学对象**：目前只有 drho/qres 两个启发式
   残差；必须增加 KKT 残差、约束/能量一致性、物理可实现性（幂等性/
   电子数/Hermitian）和变分稳定性检查；普通 energy line search 在
   约束鞍点问题上不能直接照搬无约束 SCF。
4. **建议的近期研究顺序**：
   - 先做 P0 的四项审计（qres/Mi 三路径、dmr_rho、公平对照、可实现性），
     不做新混合器；
   - 再做固定-H `Q(λ)` 曲线、外层 `DG` 谱、约束投影几何三项数学实验，
     确定问题属于“内层非线性/病态”“外层固定点谱”还是“变量空间错误”；
   - 根据结果选择 projected-AA/DMK-projection、自适应线搜索/磁预条件，
     或真正实现 `R_xλ`-Schur/Gonze/KKT；每次实验记录 OMP=1 确定性
     结果与 OMP=4 方差，避免由未收敛帧的 ETOT 差异下结论。

---

## 5. 建议立即落地的数学审计清单（最小版本）

- [ ] `Q_dense`, `Q_DMK=Tr(W·DMK)`, `Mi_cal_mi`, `Mi_final` 四路径同帧输出；
- [ ] 同一帧计算 DMK 的 `||D^2-D||`、`Tr D`、Hermiticity、约束残差；
- [ ] `rho_mix` vs `dm2rho(DMR(DMK))` 在无混/rho-Pulay/DMK-Pulay 下的独立对比；
- [ ] 固定-H λ 扫描（解析/有限差分/Broyden）输出 `Q(λ)`、J 特征值、条件数；
- [ ] 在 27_Z 固定帧计算 outer residual Jacobian 的有限差分/Arnoldi 谱；
- [ ] 同控制组四象限对照（BFGS/DASSP × Broyden/Pulay，OMP=1 确定性）；
- [ ] 变分/分支稳定性探针（从最终态重启、强阻尼/直接最小化、初值微扰）；
- [ ] 所有实验输出：残差轨迹、迭代/外步、wall、ELPA/diag、ETOT/Mi、失败分类、
      线程数与重复方差。
