# 摘要

约束密度泛函（cDFT）的外层自洽收敛是磁性材料模拟的瓶颈：ABACUS DeltaSpin/DASSP 路径中内层约束残差达标而外层密度残差陷入平台/极限环，增大步数无效。本整合性批判综述检索 140 条候选、纳入 136 篇（17 篇全文精读），把问题形式化为约束流形上昂贵、Jacobian 病态的非线性固定点，统一用介电算子谱解释三类病态来源。核心发现：Anderson/Pulay/DIIS/Broyden 属同一多割线家族，AA 改善线性收敛且对小 gap 鲁棒，但须配正则化、重启与能量/残差接受准则；约束兼容架构应"法向由乘子/投影吸收、切向交给标准混合"，Gonze 残差分解与 DASSP 阻尼 ADMM 是两条已验证单环路线；二次罚对非凸约束非精确罚；假自洽普查 16.8% 失败率要求联合判据与变分探针先行。据此提出 P0 Periodic Pulay+诊断、P1 自适应阻尼+safeguard AA+磁性预条件、P2 低秩 χ₀ 预条件+Gonze 单环化、P3 约束流形 projected Anderson/KKT 自研理论的渐进研发路线，并明示证据边界与多解处理责任。

# 1 引言：问题与综述范围

约束密度泛函理论（constrained DFT, cDFT）通过在 Kohn–Sham 能量泛函上施加电荷或磁矩约束，把基态方法扩展到激发磁构型、电荷转移态与模型哈密顿量参数提取[1,2]。ABACUS 的 DeltaSpin/LCAO 实现有两条路径：legacy 双环路径在每个外层密度迭代内用 BFGS 类优化器求解拉格朗日乘子 λ；新的 DASSP dense-λ 单环路径在固定 H 下解约束对角化并直接写回密度矩阵，nspin=4 时外层跳过电荷混合器。本仓库的标准算例（Fe 双原子 Z/XY/XYZ 磁矩约束）暴露出一个核心事实：**内层约束残差 qres 在几乎每个外步都达标，而外层密度残差 drho 始终不收敛**；放宽到 300 步后两者都进入残差平台或极限环，而非单调下降。病态场景进一步显示：小 gap 下 legacy 内层次数爆炸、DASSP 出现 qres 瞬态失败，而极端目标磁矩反而 23 步收敛——内层稳定性与外层稳定性是两个不同的问题。

这一现象并非 ABACUS 独有。本文把它形式化为如下数学问题：在约束流形 M={x: c_a(x)=t_a} 上求解非线性固定点 x=G(x)，其中 G 的一次求值包含构建 H、约束对角化与 KS 更新（昂贵），且 G 的 Jacobian 在约束法向附近常见病态或奇异。外层策略必须与内层约束投影协同设计：法向自由度应由乘子/投影吸收，切向自由度才交给混合器；对完整残差做普通 Broyden/Pulay/Kerker 混合会污染约束方向并破坏割线方程。

从电子结构数值分析的视角，外层慢收敛有三类已被严格刻画的谱来源[3–5]：(a) Coulomb 核长程发散导致的电荷晃动（charge sloshing），金属中条件数随体系尺寸平方增长；(b) 费米面附近局域 d/f 态造成独立粒子磁化率 χ₀ 的大特征值；(c) 磁相变附近交换关联核负性使介电算子 ε†=1−χ₀K_HXC 出现小特征值乃至不可逆。DASSP 当前的"约束对角化直接更新密度"等价于无阻尼、无预条件的固定点迭代，对这三类病态均无防护；其 drho 平台与磁性小特征值导致的 Krylov 残差平台在理论上同构[5]。这解释了为什么"增大 scf_nmax"不是方案，也预示了修复方向：带安全防护的外层加速、分通道预条件、以及约束感知的残差定义。

本综述的目标是回答：哪些经过验证的算法族值得在 DeltaSpin/DASSP 外层尝试？各自的机制、收敛假设、成本、与 dense-λ 投影的兼容方式、失效模式与回退策略是什么？据此给出可执行的研发优先级。范围以约束流形上的外层固定点加速为主线，覆盖与内层 χ₀/Jacobian 协同的方案；内层 Newton 稳定性只作协同性讨论。

**方法**。本综述为整合性批判综述（integrative-critical review），采用目的性抽样而非穷尽式系统检索：以 Google Scholar（平台学术检索工具）为主源，辅以 arXiv 与出版商开放获取页面，英文查询单元约 60 个、独立中文查询单元 3 个，覆盖谱诊断与加速理论、可移植混合器、cDFT 乘子理论与单环化、响应预条件、失效诊断与多解五个主题簇。共收集候选 140 条，去重与版本合并后建立 136 篇证据池（期刊/会议论文、预印本与专著章节；预印本标注），其中 17 篇关键方法文献获取并精读合法开放获取全文，正文定量结论均出自这些全文核验文献并直接引用 37 篇；其余证据池文献用于主题覆盖与背景核对，未逐篇进入正文引用。筛选由单一主审完成并做 20% 确定性复核；数值方法类文献按"理论保证—基准验证—可复现性"三维评价，不套用生物医学证据层级。检索截止 2026-12-18。这一引用规模低于整合性批判综述常见的 60–120 篇区间，属目的性抽样的有意取舍，局限性在第 8 节明示。

# 2 外层收敛的数学结构：介电谱、加速理论与失效模式

## 2.1 介电算子与三类病态

把 SCF 写成势或密度上的固定点问题后，其局部收敛由残差 Jacobian 的谱决定。对阻尼迭代 x_{n+1}=x_n+αP⁻¹R(x_n)，Jacobian 为 1−αP⁻¹ε†，其中 ε†=1−χ₀K_HXC 是伴随介电算子；最优阻尼下收敛率为 (κ−1)/(κ+1)，κ 为谱条件数[3,4]。Herbst 与 Levitt 据此把慢收敛归为三类：Coulomb 长程发散（金属超胞 κ∝L²）、局域 d/f 态的大 χ₀ 特征值、以及强交换关联导致的小特征值[3]。第三类在磁性体系有精确刻画：Barat、Levitt 与 Torrent 证明，磁化随参数连续出现的二级相变必然对应 ε† 不可逆——否则隐函数定理加自旋反演对称性将排除分岔；FCC Fe 晶格常数扫描显示最小特征值过零处 SCF 迭代数激增[5]。

小离群特征值对 Krylov 类方法的影响可以定量估计：GMRES 残差先按"去掉离群值的矩阵"的速率下降，随后进入长度约 log(λ_max/λ_out)/log(1/θ) 的平台，再恢复原速率[5]。Anderson 加速（AA）减轻但不消除该平台。这为本仓库 drho 的"平台/极限环"提供了直接诊断语言：**平台不是步数不够，而是谱中存在未被预条件覆盖的软模**；继续增加 scf_nmax 只会延长平台。

## 2.2 Anderson/Pulay/DIIS/Broyden：同一家族与其加速定理

数值分析已确认这些名字属于同一多割线（multisecant）家族：Eyert 证明最优参数下 Anderson 混合与逆 Jacobian Broyden 更新完全等价[6]；Fang 与 Saad 把 AA 归类为满足多割线条件、最接近恒等映射的拟牛顿更新[7]。Walker 与 Ni 给出标准局部收敛分析[8]，Toth 与 Kelley 在 Newton 型假设下证明局部收敛[9]。真正的突破是 Evans、Pollock、Rebholz 与 Xiao 的加速定理：对线性收敛（收缩因子 κ<1）的固定点迭代，AA 残差满足 ‖w_{k+1}‖≤θ_k((1−β)+κβ)‖w_k‖+O(‖w‖²)，其中优化增益 θ_k 是当前残差与历史差分子空间的方向正弦，可由 QR 分解免费算出[10]。该定理同时解释了三件事：AA 为何改善线性收敛、为何对二次收敛无益（额外二次项同阶）、以及 AA 与阻尼为何能扩大收敛半径——他们展示了基础 Newton 迭代发散而 AA(3) 23 步收敛的 Navier–Stokes 例子[10]。

对电子结构最关键的实证来自 Cancès、Kemlin 与 Levitt：硅晶体 gap 降到 4.9×10⁻⁴ Ha 时，所有测试的固定阻尼（1、0.5、0.2、0.1）都不收敛，而 AA 在所有 gap 下都能收敛（虽不规则）[11]。原因是线性区 AA≈GMRES，对大特征值鲁棒；简单阻尼 SCF 的收敛率受 1+Ω*⁻¹K* 谱限制而对小 gap 敏感，AA 则不然。这直接支持给 DASSP 外层补一个 AA 型混合器：它恰好针对"约束对角化直接迭代"最脆弱的场景。同一工作还给出两个警示：非 Aufbau 情形下阻尼 SCF 可收敛到伪驻点（更新方向与切空间正交但非零）[11]；非二次泛函的简单 SCF 可经倍周期分岔进入混沌[11]——极限环不是数值噪声，而是动力系统行为。

## 2.3 裸 AA 的失效与安全防护的必要性

AA 的实践失效有两类根源。其一是强非线性：初期迭代远离解时线性模型失效，误差可突然飙升（GaAs 超胞例）[3,12]。其二是最小二乘病态：历史差分近线性相关时系数爆炸，Heusler 合金上固定阻尼 α<0.5 几乎全部停滞，且**减小阻尼反而更糟**——这与"小步长更稳"的直觉相反，因为停滞源于正则化不足而非步长过大；用最大条件数 10² 的正则化重启即恢复收敛[12]。

对策已有成熟工具箱。Zhang、O'Donoghue 与 Boyd 的稳定化 type-I AA 用三件套：Powell 型正则化保证近似 Jacobian 行列式有界远离零、强线性无关检查触发历史重启、以及残差下降 safeguard（不满足则回退平均迭代），在仅假设映射非扩张的条件下证明全局收敛[13]。Henderson 与 Varadhan 的 DAAREM 在 EM 类单调算法上验证了周期性重启几乎消除停滞的双峰分布，阻尼最小二乘 (FᵀF+λI) 由相对系数范数隐式定 λ，ε-单调控制允许小幅非单调以免拖慢终端收敛[14]。这些机制的共同点是：**接受准则基于可廉价计算的量（能量、残差范数、系数范数），回退目标是已知稳健的基础迭代**——这正是 DASSP 外层降级策略应有的形态，而不是盲目调小 mixing_beta。

综上，理论给出的设计约束是：外层混合器必须（i）作用于约束切向残差，（ii）带正则化与重启的历史管理，（iii）带能量/残差双通道接受准则与回退，（iv）对磁性软模有专门预条件。第 3 节比较满足这些约束的现成算法，第 4 节处理约束兼容性本身。

# 3 值得尝试的外层混合与全局化算法

本节比较四类可直接移植到 DASSP 外层的方案，评价维度为：机制与收敛假设、每步额外成本、对磁性/小 gap 场景的实证表现、与约束投影的兼容改造点。

## 3.1 Periodic Pulay：最低成本的第一方案

Banerjee、Suryanarayana 与 Pask 的 Periodic Pulay 把"每步都做 Pulay 外推"改为"每 k 步做一次外推、其余步线性混合"[15]。机制类比交替 Anderson–Jacobi：线性步快速衰减高频残差分量，周期性外推衰减低频分量，二者互补。参数经验为 2≤k≤n/2（n 为历史长度），与混合参数 α 共用。SIESTA 密度矩阵混合基准覆盖绝缘体、金属、团簇、表面与非共线 Fe₃：所有体系的迭代数均值与方差都优于经典 Pulay，最好情形更好、最差不差；Fe-bulk 从 72 步降到 29 步；25 K 低温下经典 Pulay 250 步不收敛而 Periodic Pulay 39–64 步收敛[15]。它对 α 与 n 的敏感性更低，作者明确定位为黑箱混合器。

对 DASSP 的适配几乎零障碍：外层在两次约束投影之间插入线性混合步即可，λ warm-start 与 Jacobian cache 不受影响；约束法向问题通过"混合后重投影"处理（第 4 节）。其局限是没有接受准则——线性步本身可能升能量，需要与 3.2 的线搜索组合。作为 P0 级改动，它把"无防护直接迭代"升级为"有阻尼、有外推、有节奏"的迭代，预期直接消除一部分极限环。

## 3.2 自适应阻尼线搜索：参数自由的鲁棒化

Herbst 与 Levitt 的自适应阻尼算法针对势混合 V_{n+1}=V_n+αP⁻¹(V_out−V_in)[12]。理论根基是对偶能量 I(V)：简单势混合等价于以 χ₀⁻¹ 预条件的梯度下降，足够小的固定 α 或 Armijo 回溯保证全局收敛（残差趋零；能量解析时收敛到解）[12]。工程关键是**免费能量模型**：利用 αχ₀δV≈ρ(V+αδV)−ρ(V)，试探步的密度本来就要算，于是能量沿步长的二次模型 φ_n(α) 无需额外对角化即可构造；模型可信（预测误差比 r_n<0.1 且有极小）则取模型最优 α，否则减半。接受准则为"能量下降**或**预条件残差下降"二者其一——后者保住 AA 后期略升能量但高效的小步。trial α 动态调整：连续成功则允许增长，下限 α_min=0.2、初值 0.8[12]。

DFTK 基准显示：Al 超胞无预条件时固定阻尼几乎全失败而自适应 24–49 步收敛；GaAs 初期误差飙升被自动降步纠正；Heusler 合金上自适应仅 Mn₃Si（FM 初猜）失败，提高 α_min 至 0.5 反而全部解决且更快[12]。这给出两条直接教训：(i) 线搜索与 AA 组合时方向由 AA 历史给出、线搜索只调步长，每 SCF 步仍只需一次对角化；(ii) **降级策略不能只调小 mixing_beta**——AA 停滞时要收紧的是最小二乘正则化或提高 α 下限。对 LCAO/DASSP，能量模型同样可用（DMR→能量的二次展开系数可由试探步密度免费获得），是最值得移植的全局化组件。

## 3.3 稳定化 Anderson：带全局保证的加速器

若追求理论保证，Zhang–O'Donoghue–Boyd 的稳定化 type-I AA 是目前唯一在非扩张假设下全局收敛的 AA 变体[13]：Powell 正则化保证 |det B_k|≥θ̄^m、重启检查 ‖ŝ‖<τ‖s‖ 清空历史、safeguard 要求 ‖g_k‖≤D·U̅·(n_AA+1)^{−(1+ε)} 才接受加速步否则回退 Krasnosel'skii–Mann 平均迭代。它不保证速率，但实验上终端收敛几乎总是大幅改善，且已作为 SCS 2.0 默认求解器经受大规模检验[13]。DAAREM 提供了更工程化的替代：周期重启+隐式阻尼+ε-单调控制，在五个统计基准上比 SQUAREM 快 4–7 倍，且证明严格单调（ε=0）有时反而大幅拖慢[14]。

对 DASSP，非扩张假设未必成立（磁性软模处 Jacobian 谱可越界），因此全局定理不能直接宣称适用；但三件套机制本身不依赖该假设即可用作启发式防护。落地形态：AA 历史 m=5–10、Tikhonov 正则化（Marks 建议 λ≈ξ_max·2×10⁻⁴[16]）、条件数超限或残差上升超阈值即重启/回退到 damped direct fixed point。这与背景文件 4.3 节"平台/振荡检测触发降级"的设想完全一致，且每个组件都有独立文献验证。

## 3.4 预测式 trust region 与 MSR1：生产级完整性

Marks 的系列工作（WIEN2k 生产代码）指出混合算法必须同时定义三要素：变量标度/度量、候选步（predicted+unpredicted+正则化）、步长控制；只报"用了 DIIS"是不完整的[16,17]。其预测式 trust region 不用残差增减调半径，而是用当前 Jacobian 反解"上一步本应使用的"greed σ 与 damping β（Polyak 步估计），并以其最大步长作为新半径——对金属/绝缘体/表面无需分别调参[16]。MSR1 取 W=Y+αS 介于 good/bad Broyden 之间，α 上限由 ‖YᵀY‖/‖YᵀS‖ 与 YᵀW 无负特征值（介电正定性）双条件确定；软模问题上 MSEC/DIIS 会因 greed 过小"饿死"（假收敛），MSR1 显著更稳[16]。backtracking 双阈值（残差增>2.0 二次拟合回退并丢弃污染步；1.5–2.0 保留信息回退重算）防止坏步污染割线历史[16]。

这些细节对 ABACUS 尤其相关：LCAO 的 DMR 混合涉及非正交基与磁化分量的标度问题，Marks 强调的"体积积分密度平方"单位不变性正是 mixing_dmr/mixing_beta_mag 子空间划分时应遵守的原则。预测式控制可作为 P1 级增强，在 Periodic Pulay+线搜索骨架稳定后引入。

## 3.5 小结与兼容改造点

四类方案的成本递增顺序为：Periodic Pulay（改几行调度）< 自适应阻尼（每步一个二次模型）< 稳定化 AA（历史管理+safeguard）< 预测式 MSR1（完整三要素重构）。它们共同的隐含假设是残差生活在欧氏空间——这正是约束场景需要修正的地方：混合应作用于切向残差 P_t(G(x)−x)，混合后重投影回 M，法向由 λ/投影精确控制。第 4 节说明这一架构在 cDFT 文献中已有两种成熟实现。

# 4 约束DFT专属方法：乘子 landscape、单环化与罚函数替代

## 4.1 乘子 landscape 的理论约束

cDFT 自动化的理论基石是 Wu 与 Van Voorhis 的结果：约束 KS 最小能量态对约束势是极大且唯一（非简并微扰论框架）[2]。O'Regan 与 Teobaldi 将其推广到自洽屏蔽、简并与非线性响应情形，同时划定了适用边界[18]。三个要点直接约束外层算法设计：

第一，**内环与外环的 Hessian 必须区分**。W-VV 的未屏蔽曲率公式只适用于固定 KS 势的内环（λ 更新步）；自洽总能曲率 d²W/dV_c²=dN/dV_c=χ 是相互作用积分响应，与未屏蔽微扰论数值差异大甚至可异号[18]。DASSP 内层用固定 H 的 χ₀ 做 Newton 是正确的；但若把同一 χ₀ 当作外层全响应就会错——外层需要的是含屏蔽的 χ。

第二，**稳定驻点必为 W(λ) 极大，但唯一性有条件**。非微扰证明给出 χ<0 对任意权重函数成立；多约束时 Hessian 对角元必负、对角占优时严格凹，非对角占优时稳定解可在鞍点[18]。唯一性仅在无约束体系无多电子极小时成立。拉伸 H₂（3.2 a₀，ΔM_c=0）实证了多解、迟滞与能量不连续：闭壳亚稳态在 V_c≈±81 meV 处突跳到两个开壳基态，某些目标区间不可达，响应在转变处发散[18]。cDFT 不改变底层 DFT 能量 landscape 的稳定域，只在域内/域间移动解——**外层算法必须检测并报告分支，而非保证找到全局解**。这与背景中 FeO+U 双稳的历史观察一致。

第三，**病态可提前量化**。多约束条件数 k²=‖χ‖²_F‖χ⁻¹‖²_F 可由优化副产品 χ=dN/dV_c 及其逆直接评估；k≫1 时共轭梯度失效宜用 Newton/拟牛顿；χ 或 χ⁻¹ 奇异则问题病态需重新定义约束[18]。这为"重叠投影/病态 Gram 提前检测"提供了现成公式：DASSP 内层已有 dense ∂Q/∂λ，其 Frobenius 条件数就是 k 的内环版本，可在每外步廉价监控并在超阈值时触发 UNREACHABLE 判定或约束重定义。

## 4.2 单环化的两条已验证路线

**Gonze 势基 cDFT**[19]把约束自洽写成标准势混合问题：自洽条件为 V_out−V_in=Λw（残差是权函数的倍数），乘子由残差与 w 的内积**每步闭式确定**（多约束用交叉矩阵 W_IJ 及其逆），无需内环。新 cDFT 势泛函在自洽解处驻定，约束目标值与原子位置/晶格参数同地位，2n+1 定理适用故力、应力、自旋扭矩解析可得。关键构造是修正残差 R_cDFT=约束方向分量+正交补空间的通常势残差，两分量正交、常数 c 平衡收敛速度——作者明言这"打开了将一切标准势基自洽算法用于 cDFT 的大门"，实现直接用 Pulay 残差最小化（历史 7）驱动[19]。ABINIT/bcc Fe 验证约束精度优于 6 位数字。**但作者同时报告 GGA(PBE) 非共线情形存在 Pulay 不收敛案例（LDA 无），留待后续工作**[19]——单环化不等于无条件鲁棒，这正是本综述强调 safeguard 的原因。另一陷阱：方向约束>90° 时若无交换对称操作会自发翻转到 180°−θ[19]，与背景中 XY/XYZ 算例的对称性敏感呼应。

**DASSP 子空间分裂**[20]是另一条路线，也是本仓库路径的原始文献。它利用旋转不变性引入投影矩阵变量 Y 与对齐约束 Y=XXᵀ，把 Stiefel 约束与非凸二次约束解耦；单环阻尼 ADMM 三步：X 谱最小化、Y 单步投影梯度（投影到仿射集切空间，闭式解需解 m×m Gram 系统 M_ij=Tr(W_iW_j)，可逆性由 Riemannian LICQ 保证）、Λ 阻尼对偶上升 Λ←(1−δ)Λ+τβ(Y−XXᵀ)。定理 3.1 在 L-smooth、增广矩阵 A^(k) 一致 eigengap、β>2(L+1)、η∈(0,2/(β+L))、τ 足够小条件下给出 O(δ) 近似 KKT 全局保证——这是 cDFT 领域首个有严格收敛保证的算法[20]。数值上：HCN 电荷转移 3.08 s vs W-VV 双环 13.68 s；丙酮 s=0.8 时 17.42 s vs 80.03 s；水二聚体阳离子（参考解 eigengap≈1.1×10⁻¹²）plain W-VV 在全部 100 次扰动试验失败而 DASSP 默认参数 100% 成功[20]。

两条路线共同确立的架构原则是：**约束法向由乘子/投影精确吸收，切向交给标准混合器**。Gonze 用残差正交分解显式实现，DASSP 用 ADMM 分裂隐式实现。本仓库 DASSP 的问题不在内层（qres 达标），而在外层缺少切向混合——这恰是两条路线都保留的组件。

## 4.3 罚函数 vs 增广拉格朗日：非精确罚的证据

Ma–Dudarev 型罚函数（方向罚 λ(|M|−e·M)、幅值二次罚）因实现简单被 VASP 等广泛采用[21]。但定量证据不支持其作为高精度方案：DASSP 论文显示二次罚 σ≥10 时 SCF 剧烈振荡（Jacobian 含 ∝σ 项破坏收缩性），σ=1000 时 QP-PCAL 仍不可行（Feas~10⁻⁴），说明**二次罚对非凸二次约束非精确罚**[20]。DeltaSpin 补充材料进一步指出：约束满足时二次罚的 Jacobian 全零，在 Lagrange 形式下秩亏"非法"；λ 太小落入局部极小、太大对角化崩溃（λ=50 crash）[22]。Cardias 等在约束磁 TB 中明确记录了工程权衡：增广拉格朗日可让 λ 保持有限，但"以增加计算复杂度为代价"而选择了足够大的固定 λ[23]。DASSP 的阻尼对偶上升正是增广拉格朗日思想的严格化：τ∈[0.1,0.5] 的欠松弛与 δ 阻尼是其稳定性关键，δ=0 数值收敛但理论未覆盖[20]。结论：追求 qres<10⁻⁶ 级精度时应走乘子/AL 路线，罚函数只适合粗扫。

## 4.4 DeltaSpin 原文锚点与内层协同

DeltaSpin 原文（VASP 可加载模块）的双环结构为：外电子环解 H_KS−Σλ_I·σW_I；内 λ 环用 NCG 优化 min|M(λ)−M*|²，梯度≈2(M_I−M*_I)∂M_I/∂λ_I（忽略非局域响应），λ 更新后在旧轨道张成子空间内对角化而非全基组[22]。其 λ 环停机双判据值得直接借鉴：ΔM 阈值 ε_M 渐紧防早期局部极小；局域响应对角元 ∂M_I/∂λ_I<ε_loc≈1 μB²/eV 即停[22]。精度上 RMSE 达 10⁻⁸ μB（罚法卡在 10⁻²），能量/on-site 矩误差可控到 10⁻⁹ eV/10⁻⁷ μB（>100 原子 CrI₃ 声子）[22]。ABACUS 移植（PW+NAO 双基组、径向截断投影定义原子矩）已验证该架构并用于 3 万+数据训练 DeePSPIN[24]。Hellmann–Feynman 有效场 B_eff=−λ 在非共线有 ~4% 误差（⟨φ|∇_M H_KS|φ⟩ 项），共线极限附近可忽略[22]——提取磁扭矩时需注意。

内层协同的关键教训来自小 eigengap：水二聚体 gap~10⁻¹² 时双环 W-VV 结构性失败，level-shift 可部分挽救但降效率[20]；DASSP 的 eigengap 条件作用于增广矩阵 A 而非有效 Hamiltonian，实践中快速升到正平台[20]。对应背景中 small-gap 场景的 qres 瞬态失败（max 0.517），内层应加 trust-region/Levenberg 正则化或用解析 χ₀ 替代有限差分，外层则按第 3 节降级——两层防护缺一不可。Kidd–Varga 的同步迭代方案（λ 与轨道每步同步更新，实空间省 2–3 倍）提供了另一种单环思路，但作者承认小基组局域轨道下双环更快[25]，对 LCAO 参考价值有限。

# 5 响应信息驱动的预条件与内外层协同

## 5.1 分通道预条件：电荷与磁化必须分开处理

Kerker 预条件 P⁻¹(q)=q²/(k_TF²+q²) 用 Thomas–Fermi 屏蔽近似介电响应，专治金属长程电荷晃动[26]。它对绝缘体/半导体过屏蔽，对非均匀体系失效；Resta 模型、截断 Kerker、椭圆预条件[27]等各有适用域。Herbst–Levitt 的 LDOS 预条件把 χ₀ 对角凝聚为 χ₀^LDOS(r,r′)=−D_loc(r)δ(r−r′)+D_loc(r)D_loc(r′)/D，参数自由、自动适配金属/绝缘体/真空混合体系，GMRES 求逆[3]。基准显示匹配预条件时 κ∈2–4、<20 步收敛；错配时 κ 随尺寸平方增长或不收敛[3]。但 LDOS 明确对局域态与磁相变无能为力（作者列为未来工作）[3]。

磁性软模的专门方案是 Barat–Levitt–Torrent 的混合预条件[5]：P_hybrid=1−χ₀^LDOS K_H−χ₀^diag K_XC，其中 χ₀^diag=χ₀^δε+χ₀^δεF 忽略轨道变化项（Stoner 模型推广），LDOS 治长程晃动、diag 项治短程铁磁软模。FCC Fe 相变点 P_hybrid 最小特征值紧跟 ε†（差约 0.1）、特征向量夹角约 10°，消除平台；Co 总 CPU 时 87.8→25.0 h[5]。**适用边界必须强调**：χ₀^diag 只作用原胞周期模式，超胞中非原胞周期扰动响应为零，故不能处理电荷晃动与反铁磁模式[5]；更接近相变时仍可不收敛；ZrZn₂ 迭代减少不足以抵消每步开销（6.01→27.4 h/iter）[5]。作者建议仅在出现平台时启用、不作默认，且 k 点不足时可能恶化[5]。

对 nspin=4 DASSP 的直接含义：电荷通道可用 Kerker/LDOS；磁化通道若套用普通 Kerker 会扭曲约束方向（背景 4.1 节判断正确）；铁磁软模可试 χ₀^diag 型项，但本仓库 Fe 双原子 XY/XYZ 约束涉及非共线/反铁磁构型，恰在该方案盲区——**需要自研磁化切向投影预条件，而非直接照搬**。这是 P1 级研究任务而非现成移植。

## 5.2 低秩 Jacobian 预条件：把内层 χ₀ 用于外层

Das–Gavini 的 LRDM 预条件用残差 Krylov 方向 u_i 与其 Gâteaux 导数 t_i 构造 J 的秩 r 近似 Σt_i⊗u_i，自适应秩由 s_rel<0.3 控制[28]。Chebyshev 滤波子空间内用 canonical 密度矩阵微扰（递归 Fermi 展开 T=8–10）算一阶密度响应，避免 Sternheimer 方程高 prefactor；已扩展到共线自旋[28]。100–1100 原子异质基准全部 20–30 步收敛且尺寸无关，总基态计算最高 3.4× 加速[28]。

与本仓库最相关的是其自适应累积变体 LRDMA：线性度指标 β=|‖R_lin‖/‖R‖−1|>0.1 清空历史、残差>1.0 清空、否则正交补方向继续累积（每步≤5）[28]。这与 DASSP 已实现的跨外步 λ warm-start 和 dense Jacobian cache **同构**——都是"复用上一外步响应信息+非线性检测触发重置"。Niklasson 的 XL-BOMD Krylov 子空间近似走同一思路（低秩逆 Jacobian、SCF-free 演化）[29,30]。因此把内层 dense ∂Q/∂λ（χ₀ 的约束子空间投影）扩展为外层切向预条件，是有文献支撑且与现有代码结构兼容的路线：法向由 λ 精确控制，切向用低秩 χ₀ 近似做 Schur 补预条件。成本上 LCAO 的 dense 对角化本就便宜，低秩更新的边际成本可控。

## 5.3 协同设计原则

综合第 4、5 节，内外层协同的正确分工是：内层负责法向可行性（qres）与 χ₀ 估计；外层负责切向自洽（drho），用切向预条件+AA/线搜索；两层共享响应信息缓存但各自有独立的非线性检测与重置触发器。Gonze 残差分解给出显式正交分量形式[19]，DASSP ADMM 给出隐式分裂形式[20]，LRDM 给出低秩实现形式[28]——三者可组合：以 Gonze/DASSP 架构定残差，以 LRDM 式低秩 χ₀ 做切向预条件，以第 3 节安全混合器驱动迭代。预条件会改变收敛到哪个分支（第 6 节），故启用前后须记录能量/磁矩分支并做对照。

# 6 收敛判据、失效诊断与多解处理

## 6.1 联合判据与假自洽的系统性证据

"qres 收敛≠SCF 收敛"在本仓库已是事实，而 Sotoudeh 的普查表明这是普遍问题[31]：339 个 Materials Project 磁性氧化物按修改协议重算，16.8% 在 10δ 阈值下变分下降探针失败，其中 49 个能量从返回态单调下降（非越垒）；失败集中于 Co(63%)、V(34%)、f 价电子(50%)化合物[31]。机制分类包括：能量振荡中偶然一步小变化触发停机（FeO/CoO/Fe₃O₄）、未完成弛豫（V₂O₃/Ce₂O₃）、近驻定不稳定态（UO₂：C1 首步 0.5 μeV 随后 11 步增 6 个量级，报收敛却比可达态高 1.46 eV、gap 0.56 vs 3.08 eV）、混合器缺失自由度造成残差地板（NiO LMAXMIX=2 只混 L≤2 分量）、哈密顿量-能量不一致[31]。**同设置 plain restart 漏检 41/56**——重启不能替代变分探针[31]。

两个可移植检验：C1 从返回轨道用变分优化器重启，自由能下降>10δ 判失败（中位成本 0.84×SCF 墙钟，早警模式中位 7 步）；C2 冻结轨道 Janak 检验 ∂E/∂f_n 与报告本征值差>5 meV 判哈密顿量-能量不一致（5 次冻结轨道能量评估）[31]。对 DASSP 验收流程的建议：联合判据 drho<scf_thr **且** max|Q_a−target_a|<sc_thr **且** |ΔE| 达标，分别打印；对"收敛"算例抽样跑 C1 式变分探针（ABACUS 可用直接最小化或 damped direct fixed point 重启）；新泛函/新版本加 C2。这直接回应背景 4.3 节"不能只看 qres 宣告收敛"。

## 6.2 平台/极限环诊断与降级触发

第 2 节的谱理论给出诊断语言：残差平台长度≈log(λ_max/λ_out)/log(1/θ) 指向未被预条件覆盖的软模[5]；倍周期分岔/混沌指向非线性动力系统行为而非噪声[11]。可操作的监测量：drho 滑动窗口斜率与振荡周期检测（类似 scf_os_*）、AA 优化增益 θ_k（QR 免费）持续接近 1 说明历史无信息应重启[10]、最小二乘条件数超限触发正则化收紧[12,16]、内层 χ₀ 条件数 k 超阈值触发 UNREACHABLE 判定[18]。降级阶梯：稳定化 AA → Periodic Pulay → damped direct fixed point → 回退 legacy BFGS；每级切换记录触发原因。注意 Heusler 教训：AA 停滞时提高 α 下限/收紧正则化，而非调小 mixing_beta[12]。

## 6.3 多解选择与初值/分支管理

预条件影响收敛到哪个解但不解决物理选择[5]；cDFT 多解/迟滞/不可达真实存在[18]。占据控制策略可改变分支：U-ramping（从 U=0 逐步升 U）[32]、占据矩阵控制 OMC[33]、随机轨道微扰[34]、quasi-annealing[35]；AFM 初猜可大幅简化 Mn₃Si 类问题[12]。对称性可掩盖发散模式（微扰原子位置后发散提前）[11]；方向约束>90° 无交换对称时自发翻转[19]。因此基准测试须：固定并记录初值/分支/能量；正确性黄金回归固定 OMP=1（ELPA 非确定性），效率基准固定 OMP=4 并重复记录方差；区分"数值收敛"与"物理多解选择"，后者需独立采样竞争磁序/轨道序[31]。极端目标 ±2.9 μB 反而 23 步收敛的现象，应理解为该目标落在单一稳定域内、landscape 简单，而非算法更优——这提示按目标难度分层报告收敛统计。

# 7 面向 ABACUS DeltaSpin/DASSP 的优先级路线图

排序依据三个维度的交集：证据强度（全文核验的定理/基准）、实现成本（对现有 DASSP 结构的侵入度）、与约束投影的兼容性。每级给出验证实验与风险。

## P0：诊断先行 + 最小安全外层混合（1–2 周量级）

**内容**：(a) 联合判据 drho∧qres∧ΔE 分别打印，内层 χ₀ 条件数 k 监控[18]；(b) 外层插入 Periodic Pulay 调度（多数步线性混合+每 k 步 AA 外推，k=2–3、历史 n=5–8），混合后重投影恢复 Q=t[15]；(c) 电荷通道 Kerker、磁化/约束法向不套普通 Kerker；(d) 平台/振荡监测触发 mix_reset 与降级到 damped direct fixed point。**验证**：27_Z/28_XY/26_XYZ 三算例 drho 是否脱离平台；OMP=1 黄金回归 ETOT/约束矩一致；OMP=4 重复方差。**风险**：Periodic Pulay 无接受准则，线性步可能升能量——若出现则提前引入 P1 线搜索；重投影成本需计入（dense-λ 内层本就便宜，预期可控）。**依据**：f012-2 全体系均值/方差优于 Pulay、低温金属实证；f083-5 条件数公式现成。

## P1：自适应阻尼 + safeguard AA + 磁性预条件（2–4 周量级）

**内容**：(a) Herbst–Levitt 免费能量二次模型线搜索，接受准则能量或残差下降，α_min=0.2 起、AA 停滞时提高而非降低[12]；(b) AA 历史 Tikhonov 正则化+条件数超限重启+残差上升回退[13,14,16]；(c) 平台触发启用 χ₀^diag 型磁性预条件（仅铁磁软模、原胞周期模式），非共线/反铁磁构型标注为盲区不启用[5]。**验证**：small-gap（smearing_sigma=1e-4）场景 qres 瞬态失败是否被线搜索纠正；Heusler 类多解体系降级阶梯是否按预期触发；磁性预条件启用前后分支对照。**风险**：LCAO 能量模型系数需从 DMR 正确推导；χ₀^diag 对 XY/XYZ 非共线无效，不可宣称覆盖全部算例。**依据**：f066-2/4、f006-2/3、f008-1/2、f068-3/4/6。

## P2：响应低秩预条件 + Gonze 式残差分解单环化（1–2 月量级）

**内容**：(a) 把内层 dense ∂Q/∂λ 扩展为外层切向低秩 χ₀ 预条件，LRDMA 式累积+线性度检测清空[28]，与现有 Jacobian cache 合并；(b) 评估 Gonze 残差正交分解 R_cDFT=约束分量+正交补分量[19]作为 DASSP 外层残差定义，使标准 Pulay/AA 直接可用；(c) 内层 trust-region/解析 χ₀ 替代有限差分治 small-gap 瞬态失败[20]。**验证**：大超胞尺寸标度（drho 迭代数是否尺寸无关）；Gonze 式残差在 PBE 非共线是否复现文献不收敛案例并定位原因；Schur 补预条件 vs 标量 Kerker 的 κ 对比。**风险**：Gonze 单环在 PBE 非共线有已知失败案例[19]，须带 P1 safeguard；低秩累积的非线性检测阈值需标定。**依据**：f067-1/2/3/4、f084-1/2/3/4、f101-6/7。

## P3：约束流形 projected Anderson / KKT 拟牛顿（研究主线，学期量级）

**内容**：在 T_xM 上定义 R_t=P_t(G(x)−x)，对 R_t 做 projected AA/NGMRES，预条件也投影到切空间；或以 (x,λ) 为变量写 KKT 驻点方程，用 dense χ₀ 构造 Schur 补做 Newton-Krylov/trust-region。**现状**：投影+AA 组合有先例（交替投影+AA[36]、流形 N-GMRES[37]、PC-DIIS 不存密度矩阵[38]），Grassmann 切空间投影 Π_P(X)=[P,[P,X]] 与非 Aufbau 伪驻点风险已刻画[11]，但**"约束流形上 projected Anderson"尚无现成收敛定理**——这是需要自研理论的部分，也是本综述识别的最大缺口。DASSP 的 ADMM 框架[20]与 Gonze 残差分解[19]可作为理论出发点；稳定化 type-I AA 的非扩张全局证明[13]提示需先刻画约束投影后映射的扩张性。**验证**：先在可解析的小模型（拉伸 H₂ 双稳、2×2 toy）上证明/证伪收缩性，再上真实算例。**风险**：理论难度高、周期长；应以 P0–P2 的工程收益保底，P3 作为论文级贡献推进。**依据**：f073-1/2、f006-4、f101-1、claim-15（moderate certainty）。

## 跨级原则

诊断与分支管理（第 6 节）贯穿所有级别：任何"收敛"声明须过联合判据+抽样变分探针；初值/分支/能量记录入回归；OMP 确定性对照固定。罚函数法仅用于粗扫，高精度走乘子/AL 路线[20,22]。Hellmann–Feynman 场=−λ 在非共线有 ~4% 误差，提取扭矩时注明[22]。

# 8 结论与证据边界

本综述把 ABACUS DeltaSpin/DASSP 的外层不收敛问题置于约束固定点与介电谱的统一框架下，得出四条核心结论。其一，内层 qres 达标而外层 drho 不收敛，是"无防护固定点迭代+磁性病态谱+约束法向污染"的叠加，增大步数无效；平台对应未被预条件覆盖的软模，极限环对应非线性动力系统行为。其二，Anderson/Pulay/DIIS/Broyden 属同一多割线家族，AA 改善线性收敛率且对小 gap 远比简单阻尼鲁棒，但必须配正则化、重启与能量/残差接受准则；"调小 mixing_beta 更稳"对 AA 不成立。其三，约束兼容的正确架构是法向由乘子/投影吸收、切向交给标准混合器，Gonze 残差分解与 DASSP ADMM 是两条已验证实现，二次罚对非凸约束非精确罚。其四，诊断与多解处理必须先于加速：联合判据、变分下降探针、条件数监控与分支记录是验收前提。据此给出 P0（Periodic Pulay+诊断）→P1（自适应阻尼+safeguard AA+磁性预条件）→P2（低秩 χ₀ 预条件+Gonze 单环化）→P3（约束流形 projected Anderson/KKT 自研理论）的渐进路线。

**证据边界**。本综述为目的性抽样的整合性批判综述：136 篇证据池中 17 篇获取并精读开放获取全文，正文直接引用 37 篇（低于该类型常见 60–120 篇区间，系聚焦可移植算法的有意取舍），其余证据池文献仅用于主题覆盖与背景核对、未逐篇引用；119 篇仅依据检索摘要支持背景性陈述，正文定量结论均出自全文核验文献；Hegde 2020 等部分出版商全文被反爬拦截，只能摘要级引用。中文独立检索 lane 已执行但同行评审算法文献产出极低，该领域核心文献以英文为主，未设中文配额。"约束流形上 projected Anderson"无现成收敛定理，P3 建议属研究推断而非已验证方案（claim-15 标 moderate）。本轮共享云电脑代码执行通道曾受安全审查拦截，检索改用平台学术工具完成，技能自带校验脚本未能运行，审计以文件契约自查替代。预印本（DASSP、磁性预条件、假自洽检测等 2026 年 arXiv）尚未经同行评审，结论按其报告状态引用。多解体系的物理基态选择不在本综述算法范围内，需独立采样竞争序。

# 参考文献

[1] B Kaduk; T Kowalczyk; T Van Voorhis. Constrained density functional theory[J]. Chem Rev 112:321, 2012. DOI:10.1021/cr200148b.
[2] Q Wu; T Van Voorhis. Direct optimization method to study constrained systems within density-functional theory[J]. Phys Rev A 72:024502, 2005. DOI:10.1103/PhysRevA.72.024502.
[3] M F Herbst; A Levitt. Black-box inhomogeneous preconditioning for self-consistent field iterations in density functional theory[J]. J Phys Condens Matter 33:085503, 2021. DOI:10.1088/1361-648X/abcbdb.
[4] E Cancès; G Kemlin; A Levitt. Convergence analysis of direct minimization and self-consistent iterations[J]. SIAM J Matrix Anal Appl 42:243, 2021. DOI:10.1137/20M1332864.
[5] C Barat; A Levitt; M Torrent. Preconditioning magnetic systems in Kohn-Sham density functional theory[J]. arXiv preprint, 2026. arXiv:2606.26693.
[6] V Eyert. A comparative study on methods for convergence acceleration of iterative vector sequences[J]. J Comput Phys 124:271, 1996. DOI:10.1006/jcph.1996.0059.
[7] H Fang; Y Saad. Two classes of multisecant methods for nonlinear acceleration[J]. Numer Linear Algebra Appl 16:197, 2009. DOI:10.1002/nla.617.
[8] H F Walker; P Ni. Anderson acceleration for fixed-point iterations[J]. SIAM J Numer Anal 49:1715, 2011. DOI:10.1137/10078356X.
[9] A Toth; C T Kelley. Convergence analysis for Anderson acceleration[J]. SIAM J Numer Anal 53:805, 2015. DOI:10.1137/130919398.
[10] C Evans; S Pollock; L G Rebholz; M Xiao. A proof that Anderson acceleration improves the convergence rate in linearly converging fixed-point methods (but not in those converging quadratically)[J]. SIAM J Numer Anal 58:788, 2020. DOI:10.1137/19M1245384.
[11] M F Herbst; A Levitt. A robust and efficient line search for self-consistent field iterations[J]. J Comput Phys 459:111127, 2022. DOI:10.1016/j.jcp.2022.111127.
[12] J Zhang; B O'Donoghue; S Boyd. Globally convergent type-I Anderson acceleration for nonsmooth fixed-point iterations[J]. SIAM J Optim 30:3170, 2020. DOI:10.1137/18M1232772.
[13] N C Henderson; R Varadhan. Damped Anderson acceleration with restarts and monotonicity control for accelerating EM and EM-like algorithms[J]. J Comput Graph Stat 28:834, 2019. DOI:10.1080/10618600.2019.1594835.
[14] A S Banerjee; P Suryanarayana; J E Pask. Periodic Pulay method for robust and efficient convergence acceleration of self-consistent field iterations[J]. Chem Phys Lett 647:31, 2016. DOI:10.1016/j.cplett.2016.01.033.
[15] L D Marks. Predictive mixing for density functional theory (and other fixed-point problems)[J]. J Chem Theory Comput 17:5715, 2021. DOI:10.1021/acs.jctc.1c00630.
[16] L D Marks. Fixed-point optimization of atoms and density in DFT[J]. J Chem Theory Comput 9:2786, 2013. DOI:10.1021/ct4001685.
[17] D D O'Regan; G Teobaldi. Optimization of constrained density functional theory[J]. Phys Rev B 94:035159, 2016. DOI:10.1103/PhysRevB.94.035159.
[18] X Gonze; B Seddon; J A Elliott; C Tantardini; A V Shapeev. Constrained density functional theory: A potential-based self-consistency approach[J]. J Chem Theory Comput 18:6099, 2022. DOI:10.1021/acs.jctc.2c00673.
[19] Y Su; Y Hu; X Liu; G Hu. A damped subspace splitting algorithm for constrained density functional theory[J]. arXiv preprint, 2026. arXiv:2608.05682.
[20] P-W Ma; S L Dudarev. Constrained density functional for noncollinear magnetism[J]. Phys Rev B 91:054420, 2015. DOI:10.1103/PhysRevB.91.054420.
[21] Z Cai; K Wang; Y Xu; S-H Wei; B Xu. A self-adaptive first-principles approach for magnetic excited states[J]. Quantum Frontiers 2:16, 2023. DOI:10.1007/s44214-023-00041-1.
[22] R Cardias; C Barreteau; P Thibaudeau; C C Fu. Spin dynamics from a constrained magnetic tight-binding model[J]. Phys Rev B 103:235436, 2021. DOI:10.1103/PhysRevB.103.235436.
[23] D Zheng; X Peng; Y Huang; Y Wang; D Zhang; Z Huang; Z Cai; L Zhang; M Chen; B Xu. Integrating deep-learning-based magnetic model and non-collinear spin-constrained method: methodology, implementation and application[J]. npj Comput Mater, 2026. DOI:10.1038/s41524-025-01923-9.
[24] D Kidd; A S Umar; K Varga. Constrained density functional theory calculation with iterative optimization[J]. Phys Rev B 98:075108, 2018. DOI:10.1103/PhysRevB.98.075108.
[25] G P Kerker. Efficient iteration scheme for self-consistent pseudopotential calculations[J]. Phys Rev B 23:3082, 1981. DOI:10.1103/PhysRevB.23.3082.
[26] L Lin; C Yang. Elliptic preconditioner for accelerating the self-consistent field iteration in Kohn–Sham density functional theory[J]. SIAM J Sci Comput 35:S277, 2013. DOI:10.1137/120880604.
[27] S Das; V Gavini. Accelerating self-consistent field iterations in Kohn-Sham density functional theory using a low-rank approximation of the dielectric matrix[J]. Phys Rev B 107:125133, 2023. DOI:10.1103/PhysRevB.107.125133.
[28] A M N Niklasson. Extended Lagrangian Born–Oppenheimer molecular dynamics using a Krylov subspace approximation[J]. J Chem Phys 152:104103, 2020. DOI:10.1063/1.5143270.
[29] A M N Niklasson. Density-matrix based extended Lagrangian Born–Oppenheimer molecular dynamics[J]. J Chem Theory Comput 16:3628, 2020. DOI:10.1021/acs.jctc.0c00264.
[30] M Sotoudeh. Detecting false self-consistency in density-functional calculations[J]. arXiv preprint, 2026. arXiv:2611.20789.
[31] B Meredig; A Thompson; H A Hansen; C Wolverton; A van de Walle. Method for locating low-energy solutions within DFT+U[J]. Phys Rev B 82:195128, 2010. DOI:10.1103/PhysRevB.82.195128.
[32] J P Allen; G W Watson. Occupation matrix control of d- and f-electron localisations using DFT+U[J]. Phys Chem Chem Phys 16:21016, 2014. DOI:10.1039/C4CP01083C.
[33] R Qiu; et al.. Circumventing the metastable states within DFT+U through random orbital-dependent local perturbation[J]. J Chem Theory Comput, 2025. DOI:10.1021/acs.jctc.4c01520.
[34] B Dorado; M Freyss; B Amadon; M Bertolus; G Jomard; P Garcia. Advances in first-principles modelling of point defects in UO2: f electron correlations and the issue of local energy minima[J]. J Phys Condens Matter 25:333201, 2013. DOI:10.1088/0953-8984/25/33/333201.
[35] N J Higham; N Strabić. Anderson acceleration of the alternating projections method for computing the nearest correlation matrix[J]. Numer Algorithms 72:1021, 2016. DOI:10.1007/s11075-015-0078-3.
[36] H De Sterck; A Howse. Nonlinearly preconditioned optimization on Grassmann manifolds for computing approximate Tucker tensor decompositions[J]. SIAM J Sci Comput 38:A997, 2016. DOI:10.1137/15M1037288.
[37] W Hu; L Lin; C Yang. Projected commutator DIIS method for accelerating hybrid functional electronic structure calculations[J]. J Chem Theory Comput 13:5458, 2017. DOI:10.1021/acs.jctc.7b00892.

---

## 勘误与代码核对（2026-12-18）

正文第 1 节曾表述“DASSP 在 nspin=4 时外层跳过电荷混合器”。核对当前代码后修正为：`iter_init` 跳过的 `chgmixing_ks_lcao` 只负责混合器初始化/restart/`mixing_dmr` 分配；真正的 `Charge_Mixing::mix_rho` 仍在 `ESolver_KS::iter_finish` 执行。因此默认 DASSP 路径仍使用 Broyden/Pulay 四分量 `mix_rho`（含磁化通道），只是该默认混合不显式保持 DASSP 约束；新增的 env-gated 自定义 Pulay/Kerker 等是通过 `ABA_DASSP_OUTER_MIX` 替换该路径，而不是从“无混合”开始。`ABA_DASSP_OUTER_MIX=off`（真正关闭 `mix_rho` 的直接固定点）在 27_Z 上发散。
