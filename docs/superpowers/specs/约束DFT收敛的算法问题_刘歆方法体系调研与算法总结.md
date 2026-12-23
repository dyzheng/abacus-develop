# 约束 DFT 收敛的算法问题：刘歆（AMSS）优化方法体系调研与算法总结

**文档定位**　面向"电子结构前沿算法"项目的算法研发输入。回答三个问题：(1) 约束 DFT 的收敛困难在数学上究竟是什么；(2) 中国科学院数学与系统科学研究院刘歆研究员的方法体系如何逐层回应这些困难；(3) 我们应当采用什么算法骨架、以什么指标验证、在哪些地方会失败。

**证据等级**　A＝已取得全文并逐节阅读（DASSP，arXiv:2608.05682v1，30 页）；B＝已核实摘要与关键结论（期刊页／权威索引）；C＝题录级（仅确认存在与出处，不据此推断内容）。凡属本文推演而非文献结论者，标注【分析】。

**检索时间**　2026-11-29。"Xin Liu" 重名严重，本文只保留可经机构（AMSS/LSEC）、合作者与期刊三重交叉确认的条目，检索记录见附录 C。

---

## 0 核心判断

1. **约束 DFT 的收敛困难不是"混合器调参"问题。** 约束量本身就是自洽循环的反馈量，约束乘子等价于一个只作用在特定密度通道上的外势；约束因此与 SCF 的不动点映射共用同一条密度响应通道。能隙（eigengap）是这条通道的病态指标。
2. **二次罚方法在 CDFT 中不精确。** 有限罚参数下可行性误差无法压到机器精度；加大罚参数则使条件数恶化。实测：σ=1 时可行性误差 8.3×10⁻²；σ≥10 时 500 步不收敛、误差 2.9，能量偏离正确值约 10 Ha。
3. **双环法在小能隙下结构性失效。** "外层特征分解 + 内层对偶牛顿"的两层雅可比都含 1/能隙；当最低 p 维不变子空间不唯一时，外层选空间、内层解乘子同时失去意义。实测：水二聚体阳离子参考解处能隙 1.1×10⁻¹²，双环法 100 次试验全部失败，**即使从参考解出发**。
4. **DASSP 的贡献是把"约束"从原始变量里挪走。** 利用旋转不变性，把"Stiefel 流形约束 + 非凸二次约束"解耦成 X 块（流形）与 Y 块（仿射集），再用单环阻尼 ADMM 求解，据作者所知这是 CDFT 首个有严格收敛保证的算法：任一聚点是 O(δ) 精度的近似 KKT 点。
5. **对我们最有价值的是结构而非代码。** 应采纳"约束进对偶、谱求解器留在原处、去掉内层牛顿、单环 + 阻尼"这一骨架，并把 δ、β、τ 与停止准则做成可诊断的自适应策略。

---

## 1 调研边界与证据清单

刘歆，中国科学院数学与系统科学研究院研究员、博士生导师，计算数学与科学工程计算研究所副所长，数学科学全国重点实验室运筹与非线性优化研究中心主任；国家杰出青年科学基金（2021）、优秀青年科学基金（2016）；2024 年获中国工业与应用数学学会萧树铁应用数学奖。该奖的授奖说明明确把"**电子结构计算中 Kohn–Sham 总能极小化的优化算法与理论**""**强关联电子结构计算的优化算法与理论**""第一性原理晶体结构弛豫的优化算法"列为其代表成果 [R1]。这确认了：DFT 中的优化算法是他被同行认定的主线工作，而非副产物。

| 编号 | 文献 | 出处 | 等级 | 在本文中的作用 |
|---|---|---|---|---|
| [1] | Damped Subspace Splitting Algorithm for CDFT（Su, Hu, Liu, Hu） | arXiv:2608.05682，2026-08-06，30 页，投稿中 | A | 约束 DFT 的直接算法与收敛理论；全文精读 |
| [2] | On the convergence of the SCF iteration in KS-DFT | SIAM J. Matrix Anal. Appl. 35(2), 2014 | B | SCF 作为不动点映射的收敛条件 |
| [3] | On the analysis of the discretized KS-DFT | SIAM J. Numer. Anal. 53(4), 2015 | B | 能量极小 ↔ KS 方程等价性；混合格式收敛性 |
| [4] | Parallelizable algorithms for optimization with orthogonality constraints（PLAM/PCAL） | SIAM J. Sci. Comput. 41(3), 2019 | B | 流形上的增广拉格朗日；DASSP 的直系祖先 |
| [5] | A new first-order algorithmic framework for orthogonality constraints | SIAM J. Optim. 28(1), 2018 | B | 欧氏下降 + 修正步的一阶框架 |
| [6] | Dissolving constraints for Riemannian optimization | Math. Oper. Res. 49(1), 2024 | B | 约束溶解：把流形约束化为无约束问题 |
| [7] | Orthogonalization-free parallelizable framework for all-electron DFT | SIAM J. Sci. Comput. 44(3), 2022 | B | 彻底去掉正交化，BLAS-only，全局收敛 |
| [8] | 强关联电子体系的优化模型与方法（中文综述） | 计算数学 45(2), 2023, 141–159 | C | 强关联模型的算法版图（仅题录） |
| [9] | Exact penalty for L21 minimization over Stiefel manifold | SIAM J. Optim. 31(4), 2021 | C | 精确罚的技术基础 |
| [10] | Projected gradient for crystal relaxation under fixed cell volume | Phys. Rev. B 109, 224108, 2024 | C | 约束几何弛豫 |
| [11] | Force-based gradient descent for ab initio structure relaxation | Phys. Rev. B 106, 104101, 2022 | C | 物理量（力）作为下降方向 |

外部对照文献（用于说明 CDFT 算法版图，非刘歆工作）：核密度泛函中的增广拉格朗日约束自洽 [12]；CDFT 能量面优化 [13]；势基自洽 CDFT [14]；非共线磁性约束 DFT [15]。

---

## 2 问题的数学结构：约束是怎样"咬住"SCF 的

### 2.1 连续形式

对 N 电子体系，约束密度泛函问题为

$$
\inf_{\{\psi_i\}_{i=1}^{N}} \; E\big[\rho[\{\psi_i\}]\big],\qquad
\text{s.t.}\;\; \int \psi_i^\top \psi_j\,d\mathbf r=\delta_{ij},\;\;
\sum_{\sigma,\sigma'}\int w_j^{\sigma\sigma'}\rho^{\sigma\sigma'}\,[\{\psi_i\}]\,d\mathbf r=N_j,\;\; j=1,\dots,m,
$$

其中 $\rho=\sum_{i=1}^{N}\psi_i\psi_i^\top$ 为自旋密度矩阵，$\{w_j^{\sigma\sigma'}\}$ 为第 j 个约束的权重函数 [1]。

权重函数的取法决定了约束的物理含义：

- 取 $w_j^{\uparrow\uparrow}=w_j^{\downarrow\downarrow}=w_j$、$w_j^{\uparrow\downarrow}=w_j^{\downarrow\uparrow}=0$，$w_j$ 为某分片的平滑指示函数，即**分片电荷约束**（电荷转移态）；
- 用 Pauli 矩阵与原子附近的平滑指示函数组合，即**局域原子磁矩约束**（非共线磁性、能量面扫描、机器学习代理模型的数据生成）。

$m$ 通常至多与核数 $N_{\rm nuc}$ 同阶；$m=0$ 时退化为普通基态 DFT——这是一个有用的自检：任何 CDFT 实现在 $m=0$ 时必须复现基态 SCF。

### 2.2 离散形式与"约束矩阵"的来源

选定基组（如原子轨道基、经 Löwdin 正交化）后，轨道系数矩阵 $X\in\mathbb R^{n\times p}$，密度矩阵 $Y=XX^\top$，问题化为 [1]

$$
\min_{X}\; f(XX^\top)\quad
\text{s.t.}\;\; X\in \mathrm{St}_p(\mathbb R^n),\;\;
\mathrm{Tr}(X^\top W_j X)=b_j,\;\; j=1,\dots,m .
\tag{2.1}
$$

在原子轨道基下，约束矩阵由权重函数与基函数乘积的空间积分给出：

$$
[W_j]_{\mu\nu}=\int \chi_\mu(\mathbf r)\,\big(w_j^{\uparrow\uparrow}(\mathbf r)+w_j^{\downarrow\downarrow}(\mathbf r)\big)\,\chi_\nu(\mathbf r)\,d\mathbf r .
\tag{2.2}
$$

因此 $W_j$ 是**物理上可解释的对称矩阵**；当 $w_j\ge 0$ 时半正定，并具有分片局域结构（分片外权重平滑衰减到零）。这一点在后面设计投影与预条件时可以直接利用。

### 2.3 KKT 条件与"约束势"

(2.1) 的 KKT 条件为

$$
F(X,\boldsymbol\mu)\,X=X\Sigma,\qquad
F(X,\boldsymbol\mu):=\nabla f(XX^\top)+\sum_{j=1}^{m}\mu_j W_j,\qquad
\mathrm{Tr}(X^\top W_jX)=b_j,\qquad X^\top X=I_p,
\tag{2.3}
$$

$F$ 即离散有效哈密顿量，$\boldsymbol\mu\in\mathbb R^m$ 是二次约束的乘子，$\Sigma\in\mathbb S^p$ 是流形约束的乘子 [1]。

**约束势的物理解释（关键）**：$\mu_j$ 把 $W_j$ 加成外势。对电荷约束，$\mu_j$ 就是该分片的**化学势移动**；对磁矩约束，它就是**局域有效磁场**。由包络定理，约束最优值对目标值的敏感度为

$$
\frac{\partial E^\star}{\partial b_j}=-\mu_j ,
$$

即乘子就是"约束力"。这有三个直接后果：(i) $\mu$ 不是纯数值辅助量，而是可输出、可校验的物理量；(ii) 约束力可直接用于几何弛豫与可微 DFT 的反向传播；(iii) 若 $\mu$ 在迭代中无界漂移，物理上意味着约束势发散——这正是双环法与罚方法在小能隙下的失效形态。

### 2.4 三个耦合点：收敛困难的真正来源

**【分析】** 把 (2.1)–(2.3) 放在自洽循环里看，困难来自三个彼此放大的耦合点，而不是三个独立缺陷。

**耦合点 1：约束量就是反馈量。**
SCF 的反馈是 $\rho_{\rm out}=\mathcal F[\rho_{\rm in}]$。约束量 $g_j=\mathrm{Tr}(W_jY)$ 既是我们要固定的输出，又通过 $\mu_j$ 反过来改变输入势。于是约束通道与自洽通道共用同一个响应矩阵。用线性响应写：

$$
\delta g_j\approx\sum_{k=1}^{m}\chi_{jk}\,\delta\mu_k+\mathrm{Tr}\big(W_j\,\mathcal X\,\delta V_{\rm ext}\big),\qquad
\chi_{jk}:=\mathrm{Tr}\big(W_j\,\mathcal X\,W_k\big),
$$

其中 $\mathcal X$ 为密度-势响应算子（介电屏蔽），$\chi_{jk}$ 是约束通道之间的响应矩阵。**约束并不"消除"软模，它只是给软模附加一个约束力**；若 $W_j$ 与软模重叠大，约束会硬化该模（可能加速收敛）；若重叠小，约束几乎不改变软模，却额外引入一组乘子自由度（可能拖慢甚至破坏收敛）。这一判断给出一个可测的判据：计算 $W_j$ 在 $\chi$ 的软模上的投影。

**耦合点 2：能隙是子空间与特征向量的条件数。**
(2.3) 的第一式要求 $X$ 张成 $F$ 的低 p 维不变子空间。两个问题在此叠加：

- 若 $\lambda_p(F)>\lambda_{p+1}(F)$ 不成立（近简并），"最低 p 维子空间"**不唯一**，迭代会在简并子空间内振荡；
- 特征向量对 Hamiltonian 的导数含因子 $1/(\lambda_i-\lambda_j)$。能隙越小，任何"先解特征问题、再修乘子"的方案越病态。

这正是 [2][3] 中"能隙足够大"假设的来历，也是双环法内层牛顿雅可比需要 $1/\text{gap}$ 的原因 [1]。

**耦合点 3：非凸二次约束使罚方法失效。**
约束集 $\{X:\mathrm{Tr}(X^\top W_jX)=b_j\}$ 是二次曲面与 Stiefel 流形的交，非凸且曲率不定。二次罚

$$
\min_{X\in\mathrm{St}_p}\; f(XX^\top)+\sigma\sum_{j=1}^{m}\big(\mathrm{Tr}(X^\top W_jX)-b_j\big)^2
\tag{2.4}
$$

一般**不精确**：有限 $\sigma$ 下最优解不满足约束；$\sigma\to\infty$ 使 Hessian 条件数随 $\sigma$ 增长。文献 [1] 的数值结果直接证实了这一点（见 §4.4.4），而不是停留在理论担忧。

**三者如何互相放大**：小能隙（耦合点 2）使响应矩阵 $\chi$ 出现近零模，于是约束通道增益变大（耦合点 1），简单不动点迭代与罚法的外层迭代都失去收缩性；而罚法为了压可行性误差必须增大 $\sigma$（耦合点 3），进一步恶化条件数。**结论：在小能隙 + 非凸约束的交叠区，必须换算法结构，调参无效。** 这解释了为什么 CDFT 社区长期停留在"能用但不稳"的状态。

---

## 3 方法体系总览：从"诊断"到"重构"

刘歆的工作可以读成一条四层递进的链条，而不是若干篇独立论文：

| 层 | 问题 | 代表工作 | 数学机制 | 在 CDFT 中的位置 |
|---|---|---|---|---|
| 诊断层 | 为什么 SCF 会发散？ | [2] 2014；[3] 2015 | 把 SCF 写成势的固定点映射，显式求雅可比；用能隙控制谱半径 | 判定"能不能用混合类方法"，解释失败模式 |
| 流形层 | 正交约束怎么处理才可并行、可收敛？ | [5] 2018；[4] 2019（PLAM/PCAL） | 欧氏下降 + 修正步；近端线性化增广拉格朗日 + 闭式对偶 | CDFT 的 X 子问题；DASSP 的算法祖先 |
| 去约束层 | 能否彻底不投影？ | [9] 2021；[6] 2024；[7] 2022 | 精确罚 / 约束溶解 / 无正交化 | 大规模、可微、嵌入通用优化器 |
| 约束 DFT 层 | 流形 + 非凸二次约束同时存在怎么办？ | [1] 2026（DASSP） | 旋转不变性 → 子空间分裂 → 单环阻尼 ADMM | 直接可用的 CDFT 算法骨架 |
| 应用层 | 强关联、几何弛豫 | [8] 2023；[10][11] | 约束/多解优化、力驱动下降 | 多解、磁性与结构耦合场景 |

这条链条的逻辑是：**先证明"简单方法在什么条件下必然失效"（诊断层），再逐个拆掉失效的成因**——去掉"每步正交化"（流形层/去约束层），去掉"内层牛顿"（约束 DFT 层）。

---

## 4 逐条技术剖析

### 4.1 诊断层：SCF 是势的固定点映射（2014／2015）

**做法**　把 KS 方程写成势的固定点映射 $V_{\rm out}=\mathcal F(V_{\rm in})$，显式导出其雅可比；再把 KS 总能极小化与 KS 方程解的关系说清楚 [2][3]。

**结论（按摘要原文口径）**

- [2]：在"占据态与空态能隙足够大"且"交换关联泛函二阶导数一致有上界"的假设下，可证**从任意初值出发的全局收敛**，以及解附近的**局部线性收敛**；作者同时指出这些条件"非常苛刻、现实中几乎从不满足"，因此其价值是**定性预测**而非实用保证。
- [3]：在若干假设下建立 KS 总能极小化的局部/全局极小点与 KS 方程解的**等价性**；证明强局部极小点的非零电荷密度有一致正下界；把 SCF 迭代写成势的固定点映射并显式给出雅可比，得到"能隙充分大时简单混合格式全局与局部收敛"的结论，并用 KSSOLV 做了数值验证。

**为什么这一层对 CDFT 重要**　它给出了失败的**可计算归因**：不是"混合器不好"，而是固定点映射的谱半径贴近或超过 1。它同时提示：任何"只改混合参数"的方案，其改进上限受谱结构限制；要跨越小能隙区，必须改变迭代的**结构**（引入二阶信息、子空间信息或对偶变量）。

**诚实的边界**　这两篇的假设在真实材料（尤其是电荷转移态、f 电子、磁性体系）中普遍不成立，因此不能把"全局收敛"当作工程承诺。它们回答"为什么会坏"，不回答"怎样一定好"。

### 4.2 流形层：正交约束下的增广拉格朗日（2018／2019）

**[5] 一阶框架（2018）**　不再沿 Stiefel 切空间下降，而是沿**标准欧氏下降方向**做函数值下降步，再加一个**修正步**同时降低函数值并保证对偶变量对称；由此统一了梯度反射（GR）、梯度投影（GP）与按列块坐标下降（CBCD），并证明任一聚点是一阶稳定点。其意义：**"流形"不必通过切空间几何来实现**，这为后面的"去约束"与"子空间分裂"埋下伏笔。

**[4] PLAM/PCAL（2019）**　针对 $\min f(X)$ s.t. $X^\top X=I$：

- 原变量用**近端线性化**近似增广拉格朗日函数来更新（每步只需线性子问题）；
- 对偶变量用**闭式表达式**更新，且该表达式在任意一阶稳定点处成立；
- **正交化只在最后一步做一次**（若需要高精度可行性），因此主体计算可自然并行；
- 给出全局子列收敛、最坏情况复杂度与局部收敛率；PCAL（按列块最小化）降低了对罚参数的敏感性；
- 在离散化 KS 总能极小化上验证了并行可扩展性。

**它为什么是 DASSP 的直系祖先**　"原变量走可分解的近似步 + 对偶走闭式/廉价步 + 可行性只在必要时精确化"这一三段式，正是 DASSP 的骨架；DASSP 只是把"流形 + 二次约束"通过子空间分裂变成两个各自可解的子问题。

### 4.3 去约束层：把约束"溶进"目标函数（2021／2022／2024）

三条互补路线：

1. **精确罚**（[9] 及同系列）：对 Stiefel 流形上的 $\ell_{2,1}$ 型问题构造光滑精确罚，使无约束极小点即约束稳定点；
2. **约束溶解**（[6] 2024）：对由 $c(x)=0$ 定义的嵌入子流形，构造"约束溶解函数"，把 Riemannian 优化转成**无约束**极小化；其精确梯度与 Hessian **易于计算**（这是相对经典精确罚的关键优势），并证明原问题与溶解问题在可行域邻域内具有**相同的一阶/二阶稳定点、局部极小点与 Łojasiewicz 指数**，从而可直接继承无约束优化的全部收敛结果；
3. **无正交化全电子**（[7] 2022）：直接在总能极小化中让正交性"逐步自然满足"，每步只用 BLAS 级运算，给出全局收敛与预条件加速，在全电子计算上验证效率与可扩展性。

**对 CDFT 的价值与代价**

- 价值：可以直接把 X 块交给拟牛顿／信赖域／Adam 等成熟无约束优化器；对**可微 DFT** 尤其重要——无约束形式的 Hessian 易算，隐式微分不必处理流形投影的导数。
- 代价：罚参数与条件数绑定；精度上限受罚参数限制；对非凸二次约束，"精确罚"的精确性需要单独论证（CDFT 的约束正是非凸的），不能默认可用。

### 4.4 约束 DFT 层：DASSP（2026）

据作者所知，这是首个直接针对"Stiefel 流形 + 非凸二次约束"且给出严格收敛保证的算法 [1]。

#### 4.4.1 重构：用旋转不变性解耦两类约束

(2.1) 的目标与二次约束在 $X\mapsto XQ$（$Q$ 正交）下不变，即只依赖子空间 $\mathrm{span}(X)$。引入投影矩阵变量 $Y\in\mathbb S^n$，令 $Y=XX^\top$，得到

$$
\min_{X,Y}\; f(Y)\quad\text{s.t.}\;\; X\in\mathrm{St}_p(\mathbb R^n),\;\; Y\in\mathcal Y:=\{Y\in\mathbb S^n:\mathrm{Tr}(W_jY)=b_j,\ j=1,\dots,m\},\;\; Y=XX^\top .
\tag{4.1}
$$

**结构变化**：流形约束完全留在 X 块；二次约束在 Y 块中变成**线性**约束（仿射集）。这是全篇的关键一步——它把"非凸约束"的困难从算法里移走，只留下一个"对齐约束" $Y=XX^\top$。

#### 4.4.2 单环阻尼 ADMM（DASSP）

阻尼增广拉格朗日函数：

$$
\mathcal L_{\beta,\delta}(X,Y,\Lambda)=f(Y)+\big\langle (1-\delta)\Lambda,\,Y-XX^\top\big\rangle+\frac{\beta}{2}\big\|Y-XX^\top\big\|_F^2 ,
\tag{4.2}
$$

$\delta\in[0,1)$ 为阻尼参数（$\delta=0$ 退化为标准形式）。三步更新：

**X 步（谱极小化）**

$$
X^{(k+1)}=\arg\min_{X\in\mathrm{St}_p}\;-\mathrm{Tr}\big(X^\top A^{(k)}X\big),\qquad
A^{(k)}=Y^{(k)}+\frac{1-\delta}{\beta}\Lambda^{(k)} ,
\tag{4.3}
$$

即求 $A^{(k)}$ 的主 p 维子空间的正交基——**与基态 KS 求解完全同一类计算**（Davidson/Lanczos/Chebyshev 均可）。

**Y 步（仿射集上的投影梯度）**

$$
Y^{(k+1)}=Y^{(k)}-\eta_k\,\mathrm{Proj}_{\mathcal T_{\mathcal Y}}\Big(\nabla f(Y^{(k)})+(1-\delta)\Lambda^{(k)}+\beta\big(Y^{(k)}-X^{(k+1)}(X^{(k+1)})^\top\big)\Big),
\tag{4.4}
$$

其中 $\mathcal T_{\mathcal Y}=\{Z\in\mathbb S^n:\mathrm{Tr}(W_jZ)=0\}$，投影有**闭式解**

$$
\mathrm{Proj}_{\mathcal T_{\mathcal Y}}(S)=S+\sum_{j=1}^{m}\hat\mu_jW_j,\qquad
M\hat{\boldsymbol\mu}=-\boldsymbol c,\quad M_{ij}=\mathrm{Tr}(W_iW_j),\;\; c_i=\mathrm{Tr}(W_iS).
\tag{4.5}
$$

只需解一个 $m\times m$ 线性系统（$m\ll n$），代价可忽略。这一点很重要：**可行性是由投影精确维持的**（每步 $Y\in\mathcal Y$），不需要罚参数去"逼近"。

**Λ 步（阻尼对偶上升）**

$$
\Lambda^{(k+1)}=(1-\delta)\Lambda^{(k)}+\tau\beta\big(Y^{(k+1)}-X^{(k+1)}(X^{(k+1)})^\top\big),\qquad \tau\in(0,1].
\tag{4.6}
$$

阻尼的第二个作用在理论：非凸 ADMM 的核心障碍是**对偶序列无界**；$(1-\delta)$ 在对偶映射中引入压缩因子，使 $\Lambda^{(k)}$ 有界，从而可以构造辅列完成收敛证明 [1]。

#### 4.4.3 收敛结论

在假设 A1–A5 下（A1：$f$ 连续可微且 $L$-光滑；A2：$A^{(k)}$ 有**一致能隙** $\lambda_p-\lambda_{p+1}\ge\gamma>0$；A3：$\beta>2(L+1)$；A4：$\eta\in(0,2/(\beta+L))$；A5：$\tau$ 足够小，具体为 $\tau\in\big(0,\frac{\delta}{2c}\min\{\frac{1}{\beta}(\frac1\eta-\frac{\beta+L}{2}),\frac{\gamma}{n}\}\big)$，$c>2(1-\delta)(2-\delta)/\delta$），迭代序列至少有一个聚点，且对每个聚点 $(X^\star,Y^\star,\Lambda^\star)$ 存在 $\Sigma^\star,\boldsymbol\mu^\star$ 使

$$
\big\|F(X^\star,\boldsymbol\mu^\star)X^\star-X^\star\Sigma^\star\big\|_F\le \hat C_1\delta,\qquad
\max_{1\le j\le m}\big|\mathrm{Tr}(X^{\star\top}W_jX^\star)-b_j\big|\le \hat C_2\delta,
$$

$$
\hat C_1=\frac{L}{\tau\beta}\sqrt{p(n-p)}\,\|\Lambda^\star\|_F,\qquad
\hat C_2=\frac{1}{\tau\beta}\|\Lambda^\star\|_F\max_j\|W_j\|_F .
$$

**怎么读这个定理**（务必准确，避免过度承诺）：

- 它是**近似 KKT**：误差 $O(\delta)$，不是"收敛到全局最优"。$\delta\to0$ 时趋近精确 KKT，但理论只覆盖 $\delta>0$。
- 它是**聚点结论**：任一聚点都是近似 KKT 点；不保证序列收敛，也不保证找到物理上想要的电荷局域态（不同初值对应不同局域极小，这本身是物理多解性）。
- A2（一致能隙）**仍是一个能隙条件**。也就是说，DASSP 没有消除能隙，而是把它从"算法每步要除以能隙"降级为"收敛常数里有能隙"。这是本质差别：前者导致数值失败，后者只影响界。
- A3 的 $\beta>2(L+1)$ 是理论充分条件，不是实践取值（实测 $\beta=20$ 最优，且 $\beta=5$ 也能收敛）。

#### 4.4.4 数值证据：可行性、效率与鲁棒性

**(a) 罚方法不精确（HCN 电荷转移，STO-3G/PBE，$(n,p)=(22,7)$）**

| 算法 | 能量 (Eh) | 迭代 | 可行性误差 | 时间 (s) |
|---|---|---|---|---|
| QP-SCF, σ=1 | −92.03372001 | 71 | 8.286×10⁻² | 3.14 |
| QP-SCF, σ=10 | −81.72849033 | 500 | 2.917 | 21.24 |
| QP-SCF, σ=1000 | −82.13467723 | 500 | 2.917 | 29.00 |
| QP-PCAL, σ=1000 | −92.01033596 | 2085 | 1.091×10⁻⁴ | 29.58 |
| 双环（WV） | −92.01030473 | 85（内层 8.53） | 7.303×10⁻⁹ | 13.68 |
| **DASSP** | **−92.01030473** | **293** | **3.685×10⁻⁹** | **3.08** |

读法：σ≥10 时罚法不只精度差，而是**能量落到错误解**（偏高约 10 Ha）。DASSP 迭代数（293）多于 WV 的外层次数（85），但**每步成本低一个量级**（无内层牛顿、无内层特征分解），所以墙钟时间反而少 4.4 倍。**比较迭代数会得出错误结论，必须用时间 + 可行性精度双指标。**

**(b) 效率：电荷转移系列（HCN／C₂H₄／丙酮，$s=0.2\sim1.0$）**

三种分子的 15 组对比中，能量与可行性精度相当；墙钟时间 DASSP 全面占优：HCN 1.87–3.29 s vs 4.87–13.90 s；C₂H₄ 4.91–7.95 s vs 9.33–10.65 s；丙酮 13.81–18.61 s vs 21.84–80.03 s。规模越大、约束越"硬"，优势越明显。

**(c) 鲁棒性：小能隙是决定性的（水二聚体阳离子，10 Å，UPBE-D3/def2-SVP，$(n,p)=(96,19)$，$m=1$，Hirshfeld 分片）**

参考解处有效哈密顿量能隙约 **1.103×10⁻¹²**。以参考解为中心、扰动幅度 $\theta\in\{0,10^{-8},\dots,1\}$，每档 100 次独立试验：

- 双环法：**全部失败**，包括 $\theta=0$（直接以参考解为初值）也失败；
- DASSP：**100% 成功**。

这组实验的诊断价值最高：失败与初值无关，只与能隙有关；并且论文同时监测到双环法迭代初期能隙即处于 $10^{-15}\sim10^{-16}$ 量级、子空间距离不收敛，从机制上坐实了 §2.4 的耦合点 2。

#### 4.4.5 实践默认参数（论文实测，可直接复用为起点）

| 参数 | 取值 | 说明 |
|---|---|---|
| 步长 $\eta_k$ | clipped ABB（交替 Barzilai–Borwein，裁剪到 $[10^{-6},10]$） | 优于常数步长与 Armijo，最稳 |
| 阻尼 $\delta$ | **0**（实测） | $\delta=10^{-10}$ 与 $\delta=0$ 曲线几乎重合；$\delta>0$ 精度随 $\delta$ 减小而提高，符合定理；但 $\delta=0$ 无理论保证 |
| 罚参数 $\beta$ | 20 | $\beta=5$ 也能收敛；过大/过小都显著变慢 |
| 松弛 $\tau$ | 0.2 | — |
| 停止 | $r_1<10^{-8}$ 且 $r_2<10^{-8}$ | $r_1=\|(I-XX^\top)F(X,\mu)X\|_F$（驻定性），$r_2=\max_j|\mathrm{Tr}(X^\top W_jX)-b_j|$（可行性） |

**必须并用的两个残差**：只盯 $r_1$ 会被"看似收敛"骗过。双环法的外层仅以 $r_1<10^{-8}$ 终止，可行性交给内层，而内层设有步数上限（前 10 次外层至多 20 步，其后至多 50 步）；内层一旦被截断，外层仍可能判为"收敛"。因此自研实现必须把 $r_2$（以及 DASSP 的对齐残差 $\|Y-XX^\top\|_F$）单列为终止条件。

#### 4.4.6 明确的未解问题（论文自述）

1. **无阻尼情形（δ=0）无理论**：实测稳定高效，但收敛性未证；
2. **参数自适应**：δ、β、τ 目前靠实验整定，缺少通用自适应规则；
3. **扩展到更多约束场景**：非共线磁性约束下 $m$ 可达 $O(N_{\rm nuc})$，作者预期 DASSP 相对双环法的优势会更明显，但未做实验；
4. **存储与规模**：$Y,\Lambda\in\mathbb S^n$ 需 $O(n^2)$ 存储，本文实验最大 $n=96$；对 $n=10^4\sim10^5$ 的平面波/大基组体系，这是硬约束。【分析】

---

### 4.5 对照路线：把约束当作"外参"的势基自洽（Gonze 等，2022）

**这不是刘歆的工作，但必须并列**，因为它给出互补的工程解法，直接决定我们"改造现有代码"还是"新写约束层"的取舍。

Gonze、Seddon、Elliott、Tantardini、Shapeev 提出势基 cDFT：把约束目标值 $N_I$ 与原子位置、晶格参数**同等**视为外参，构造只依赖试探屏蔽势 $u$ 的 cDFT 泛函 $E^{\rm cDFT}[u]$，其梯度由两个**相互正交**的部分组成——沿约束权重 $w_I$ 方向的分量（乘子自由度）与正交分量（常规自洽残差）；乘子由跨约束矩阵 $W_{IJ}$ 的逆直接给出（其元素由权重函数与电子介电响应函数 $\epsilon_e$ 共同决定），无需 Wu–Van Voorhis 式微迭代 [14]。

三条可直接借用的结论：

1. **约束进入残差后，全部势基自洽算法（含 DIIS、预条件混合）可直接复用**——论文把这明确列为该形式的主要动机；
2. 约束与外参同构，因此**化学硬度、自旋力矩、力、应力乃至二阶交叉导数**都可由 $2n+1$ 定理系统得到，无需另行推导；
3. 该文同时指出：密度基形式**无法**把约束放到与外参同等地位（对给定试探密度不存在与之对应的波函数），这是势基路线的结构性优势。

**与 DASSP 的分工**：两者都把乘子变成可显式计算的对象，但路线相反——DASSP 在轨道/密度变量上做对偶上升并保证可行性；Gonze 在势变量上把约束吸收进泛函，保留既有 SCF 迭代结构但**不提供收敛保证**。工程含义：已有势混合 + DIIS 基础设施的代码，势基改造最快；要在小能隙、强约束下获得收敛保证与 $10^{-9}$ 级可行性，DASSP 更合适；两者可组合（势基残差作预条件，DASSP 对偶步处理多约束耦合）。

---

## 5 机理综合：三类方法为何成败分明

| 维度 | 二次罚（QP-SCF / QP-PCAL） | 双环（WV 型） | 单环阻尼 ADMM（DASSP） |
|---|---|---|---|
| 可行性 | 只近似；$\sigma$ 有限则误差常在 $10^{-2}\sim10^{-4}$ | 内层收敛则精确 | **每步由投影精确维持**（Y 块） |
| 能隙敏感性 | 通过 $\sigma$ 与条件数间接放大 | **直接病态**：外层选空间 + 内层 $1/\text{gap}$ | 仅在收敛常数中出现（A2），不进入每步运算 |
| 对偶/乘子 | 无乘子（罚参数代偿） | 内层牛顿，需乘子初值与 Jacobian | 阻尼对偶上升，**有界性可证** |
| 单步成本 | 一次 SCF 或一次流形下降 | 一次特征分解 + 多次内层牛顿 | 一次谱分解 + $O(n^2)$ 投影 + $O(n^2)$ 对偶 |
| 理论保证 | 无（且一般不精确） | 基本没有 | **有**：聚点为 $O(\delta)$ 近似 KKT |
| 典型失效 | 小 $\sigma$ 不可行，大 $\sigma$ 发散/错解 | 小能隙、近简并、强约束 | 大 $n$ 的 $O(n^2)$ 存储；$\delta=0$ 无理论 |

**"去掉内层牛顿"为什么是决定性的**　双环法把一条反馈回路拆成两层：外层固定 $\mu$ 解特征问题，内层固定 $X$ 解 $\mu$。两层都以能隙为条件数，而且外层"冻结 $f$ 的非线性、只保留线性化"与内层"用线性化子问题反解 $\mu$"之间存在**模型失配**：$(2.3)$ 的 KKT 条件并不蕴含 $X$ 张成 $F(X,\mu)$ 的最低 p 维不变子空间（[1] 引 [3] 的反例）。DASSP 把这层嵌套压平成单环：$X$ 只负责"给定 $A$ 求主子空间"，$Y$ 负责"精确可行"，$\Lambda$ 负责"把两者拉齐"。每步都只做一件事，且每件事都有闭式或成熟解法，误差不会跨层放大。

**与 DIIS 的关系（实践上最易混淆）**　DIIS 是**对不动点残差的外推**，它不改变 KKT 结构、不引入乘子、不保证可行性。在 CDFT 中它可以加速外层，但：(i) 它无法修复 $r_2$；(ii) 当残差映射的雅可比谱半径 $>1$ 时，外推只是把发散"推迟"；(iii) 与对偶变量耦合时，DIIS 的历史向量若混入不同 $\mu$ 的迭代，外推方向可能无物理意义。【分析】因此合理的分工是：**DASSP/ALM 负责结构与可行性，DIIS 仅在固定 $\mu$ 的谱求解内层做加速**。

---

## 6 面向本项目的算法设计建议

### 6.1 选型矩阵

| 场景 | 建议骨架 | 理由 |
|---|---|---|
| 基态 DFT（$m=0$） | 现有 SCF + DIIS/Anderson；大体系用 [7] 的无正交化框架 | 约束不存在，无需引入对偶 |
| 单约束 CDFT（分片电荷、单磁矩，$m=1\sim2$） | **DASSP 单环**；X 步复用现有 Davidson | 可行性精确、无内层牛顿、小能隙鲁棒 |
| 多约束 CDFT（多分片电荷 + 磁矩，$m\sim O(N_{\rm nuc})$） | DASSP + 结构化投影（利用 $W_j$ 的分片局域结构）；必要时合并近线性相关约束 | $m\times m$ 系统与 $O(mn^2)$ 投影是瓶颈 |
| 强关联/多解（DFT+U、模型哈密顿量） | 先用 DASSP 求约束稳定点，再多初值扫描局域极小 | 多解是物理属性，算法只保证"某个"稳定点 |
| 已有势混合/DIIS 代码，重在力、应力、化学硬度等响应量 | 势基 cDFT（残差法，[14]） | 约束与外参同构，改造量最小，响应量解析可得，但无收敛保证 |
| 小能隙、强电荷转移，要求可行性精度与收敛保证 | DASSP（[1]） | 单环、投影精确可行、$O(\delta)$ 近似 KKT |
| 可微 DFT / 隐式层 | KKT 隐式微分；或采用 [6] 的约束溶解获得易算 Hessian | 避免对投影算子求导 |

### 6.2 推荐实现骨架（可直接映射到 ABACUS 类代码）

```
输入：基组、泛函、约束 (W_j, b_j)、初猜 X0（minao / 上一帧）
初始化：Y0 = Proj_Y(X0 X0^T)；Λ0 = 0；β=20；δ=0；τ=0.2
for k = 0,1,2,...:
    A_k = Y_k + ((1-δ)/β) Λ_k
    X_{k+1} = 主 p 维子空间(A_k)          # 复用 Davidson/Lanczos，热启动
    G_k = ∇f(Y_k) + (1-δ)Λ_k + β(Y_k - X_{k+1}X_{k+1}^T)
    Ĝ_k = G_k + Σ_j μ̂_j W_j,  解 M μ̂ = -c    # m×m
    Y_{k+1} = Y_k - η_k Ĝ_k                  # η_k 用 clipped ABB
    Λ_{k+1} = (1-δ)Λ_k + τβ(Y_{k+1} - X_{k+1}X_{k+1}^T)
    监控 r1, r2, 能隙 γ_k, ‖Y-XX^T‖_F
    if r1<1e-8 and r2<1e-8: break
输出：X, μ = μ̂（物理上即约束力 / 分片化学势）
```

**三个必须保留的接口**

1. **$\nabla f(Y)$ 只需矩阵形式**：$f$ 是 KS 总能，$\nabla f$ 即有效哈密顿量（Fock/Kohn–Sham 矩阵），已有代码可直接产出；
2. **X 步必须热启动**：相邻迭代的主子空间高度重叠，热启动能把谱求解成本压到最低（这是 DASSP 时间优势的一半来源）；
3. **$\hat\mu$ 必须输出并记录**：它既是 $\partial E/\partial b$ 的负值，也是判断"约束是否与软模重叠"的观测量。

### 6.3 工程要点与坑

- **$W_j$ 的构造与条件数**：分片电荷用 meta-Löwdin 局域轨道构造 $W_A=\sum_{\ell\in I_A}c_\ell c_\ell^\top$；磁矩用 Pauli 矩阵 × Hirshfeld 权重。$M_{ij}=\mathrm{Tr}(W_iW_j)$ 在分片重叠、或 $m$ 很大时会近奇异——这正是论文假设 1.1(A2)（Riemannian LICQ）失效的数值表现。对策：对 $\{W_j\}$ 做正交化/合并，或对 $M$ 做截断 SVD 正则化；**不要**简单加对角扰动了事（会破坏可行性的精确性）。
- **停止准则必须双残差**：$r_1$ 与 $r_2$ 同时达标；建议额外记录 $\|Y-XX^\top\|_F$（对齐残差），它是 DASSP 特有的健康指标。
- **$\beta$ 自适应而非固定**：$r_2$ 停滞而 $r_1$ 下降 → 增大 $\beta$；$r_1$ 停滞而 $r_2$ 已达标 → 减小 $\beta$。理论条件 $\beta>2(L+1)$ 仅作下界参考。
- **能隙监控**：每步记录 $\gamma_k=\lambda_p(A_k)-\lambda_{p+1}(A_k)$。若 $\gamma_k$ 长期 $<10^{-10}$，即使 DASSP 能收敛，解的子空间归属也需用物理判据（占据数、局域磁矩）复核，而不是只看能量。
- **存储**：$Y,\Lambda$ 为 $n\times n$ 稠密；$n>5000$ 时【分析】应改为低秩/分块或 matrix-free 的 $Y=XX^\top$ 表示，并把投影写成对 $X$ 的操作（$\mathrm{Tr}(W_jXX^\top)=\|W_j^{1/2}X\|_F^2$ 型）。
- **并行**：X 步的谱求解与 Y 步的矩阵运算都是 BLAS-3 级；[4][7] 的并行结论可直接借用。

### 6.4 分阶段验证方案（建议直接采用）

**阶段 1：复现与正确性（1–2 天）**
HCN 电荷转移（STO-3G/PBE，$(n,p)=(22,7)$）。判据：$m=0$ 时复现基态能量；$m>0$ 时与 QP-SCF（小 $\sigma$）和双环法能量一致到 $10^{-6}$ Ha，$r_2<10^{-8}$。

**阶段 2：效率与失效模式（3–5 天）**
C₂H₄、丙酮；扫描移动量 $s=0.2\sim1.0$。判据：墙钟时间不劣于双环法；在 $\sigma=10,100,1000$ 的罚法对照中复现"能量错解"，确认罚法不可用。

**阶段 3：鲁棒性压力测试（1 周）**
水二聚体阳离子（10 Å，def2-SVP），先测参考解能隙；若 $\gamma<10^{-10}$，做 $\theta$ 扫描的 100 次试验。判据：成功率 ≥95%，且失败案例的 $\gamma$ 与 $\|Y-XX^\top\|$ 轨迹可解释。

**阶段 4：扩展（按项目需要）**
非共线磁矩约束（$m$ 增至 $O(N_{\rm nuc})$）；与几何弛豫耦合（用 $-\mu_j$ 作为约束力）；可微 DFT 的隐式微分。

### 6.5 风险与负结果预判

1. **$O(n^2)$ 存储会先于算法失效**：这是 DASSP 走向大体系的第一个硬墙，而不是收敛性。
2. **$m$ 大时 $M$ 病态**：非共线磁性场景下 $W_j$ 高度重叠，$M$ 近奇异；需要结构化约束选择，否则投影会放大噪声。
3. **$\delta=0$ 是工程默认但无理论**：若在强非线性泛函（meta-GGA、杂化）上出现对偶漂移，应回退到 $\delta=10^{-8}\sim10^{-10}$。
4. **多解性不会消失**：CDFT 的电荷局域态本就是多个局域极小；算法只保证"找到一个稳定点"，不保证是目标物理态。必须配合初猜策略（片段轨道、$\Delta$SCF 初猜）与占据数检查。

---

## 7 与项目其他方向的接口

**7.1 可微 DFT**　KKT 系统 (2.3) 就是隐式微分的自然对象：$\partial E/\partial b_j=-\mu_j$ 给出约束通道的梯度；而对 $\mu$ 的隐式层稳定性，正比于对偶映射的压缩性——DASSP 的阻尼 $(1-\delta)$ 恰好提供了这一性质。若要让约束层嵌入 PyTorch/JAX 式反向传播，[6] 的约束溶解形式（Hessian 易算）比投影形式更友好。

**7.2 ML 力场数据生成**　电荷转移态与电荷局域构型是 ML 势训练中最稀缺、也最容易"算崩"的数据。DASSP 在小能隙下的 100% 成功率直接决定这类数据能否批量产出；建议把 $r_1,r_2,\gamma$ 作为数据质量标签一并存储。

**7.3 DeltaQ／约束电荷**　本项目已有的"化学势约束原子电荷"方向与本报告的形式完全同构：约束 $\mathrm{Tr}(W_jY)=b_j$ 的乘子 $\mu_j$ **就是**分片化学势 [14]；对偶上升就是对化学势的迭代。这带来两个可直接利用的结论：(i) $\mu$ 的收敛历史是物理可观测量，可用于校验约束是否"过强"；(ii) $-\mu_j=\partial E^\star/\partial b_j$ 给出电荷-能量响应，可作为 Δ-学习的标签。

**7.4 SCF 收敛算法研究**　把 [2][3] 的"谱半径诊断"与 DASSP 的"结构改造"并列，可以得到一条清晰的研究路线：**先诊断（能隙/软模/约束重叠），再选结构（混合 / 子空间 / 对偶 / 去约束）**。这与"把数学界前沿优化算法移植到 SCF"的既定意图一致，但补上了约束这一维度。

---

## 8 结论

1. 约束 DFT 的收敛问题有明确的数学归因：**约束通道与自洽通道共用密度响应，能隙是共同的条件数**。把失败归因于"混合器不好"会误导研发方向。
2. 罚方法与双环法各自有**结构性**缺陷（前者不精确、后者双层病态），不是实现细节问题；数值证据充分（σ≥10 错解；能隙 1e-12 时 100% 失败）。
3. DASSP 给出了一个结构上正确的解法：**旋转不变性 → 子空间分裂 → 单环阻尼 ADMM**，把可行性交给投影、把流形交给谱求解器、把耦合交给阻尼对偶；收敛到 $O(\delta)$ 近似 KKT，且在小能隙基准上鲁棒。另有一条互补路线（势基 cDFT [14]）：把约束当作外参可直接复用既有 SCF 迭代，但无收敛保证；两条路线应按代码基础与精度需求分工，而非二选一。
4. 对我们的落地建议是**采纳结构、复用求解器、放弃内层牛顿**，并用双残差 + 能隙 + 对齐残差三指标监控；第一阶段只需复现 HCN 与水二聚体阳离子两个基准，即可判定实现是否正确。
5. 尚未解决且会先遇到的是**规模**（$O(n^2)$ 存储）与**多约束条件数**（$M$ 近奇异），应在算法设计早期就纳入，而不是留到工程后期。

---

## 附录 A 符号表

| 符号 | 含义 |
|---|---|
| $n,p$ | 基函数个数、占据轨道数 |
| $X\in\mathbb R^{n\times p}$ | 轨道系数矩阵；$X^\top X=I_p$ |
| $Y=XX^\top$ | 离散一维密度矩阵／投影算子 |
| $f(Y)$ | 离散 KS 总能 |
| $W_j,b_j$ | 第 j 个约束的矩阵与目标值 |
| $\mu_j$ | 二次约束乘子（约束势／分片化学势） |
| $\Sigma$ | 流形约束乘子（$\in\mathbb S^p$） |
| $F(X,\mu)$ | 有效哈密顿量 $\nabla f(XX^\top)+\sum_j\mu_jW_j$ |
| $\Lambda$ | 对齐约束 $Y=XX^\top$ 的乘子（矩阵） |
| $\beta,\delta,\tau,\eta$ | 罚参数、阻尼、松弛、步长 |
| $\gamma_k$ | $A^{(k)}$ 的第 p/p+1 特征值间隙 |
| $r_1,r_2$ | 驻定性残差、可行性残差 |

## 附录 B 关键公式速查

- 原始问题：$\min f(XX^\top)$ s.t. $X\in\mathrm{St}_p$，$\mathrm{Tr}(X^\top W_jX)=b_j$。
- 分裂重构：$\min f(Y)$ s.t. $X\in\mathrm{St}_p$，$Y\in\mathcal Y$，$Y=XX^\top$。
- X 步：主 p 维子空间 of $A=Y+\frac{1-\delta}{\beta}\Lambda$。
- Y 步：$\mathrm{Proj}_{\mathcal T_{\mathcal Y}}(S)=S+\sum_j\hat\mu_jW_j$，$M\hat\mu=-c$。
- Λ 步：$\Lambda\leftarrow(1-\delta)\Lambda+\tau\beta(Y-XX^\top)$。
- 收敛界：$\|F X-X\Sigma\|_F\le\hat C_1\delta$，$|{\rm Tr}(X^\top W_jX)-b_j|\le\hat C_2\delta$。

## 附录 C 检索记录（2026-11-29）

| 检索源 | 查询 | 用途 |
|---|---|---|
| Google Scholar | Xin Liu Kohn-Sham density functional theory optimization algorithm | 定位 [2][3][4][7] 与 DASSP |
| Google Scholar | Xin Liu augmented Lagrangian method nonlinear constrained optimization convergence | 区分同名作者；定位 [4][6] |
| Google Scholar | constrained density functional theory self-consistent field convergence augmented Lagrangian | 建立 CDFT 算法版图 [12]–[15] |
| 官方主页 | lsec.cc.ac.cn/~liuxin/bioC.html；/paper.html | 履历、完整论文目录（核对作者身份） |
| AMSS 新闻 | 2024 萧树铁应用数学奖公告 | 代表成果的官方表述 [R1] |
| arXiv | 2608.05682（摘要页 + HTML 全文 + PDF 全文） | DASSP 的问题、算法、定理、数值 |
| Semantic Scholar API | DOI:10.1137/20M1355884 | 核实 [7] 摘要与作者 |
| 期刊页（受限） | SIAM epubs、计算数学（验证码） | [2][3] 摘要经 Scholar 索引核实；[8] 仅题录 |

**局限说明**　[8] 为中文综述，期刊站点设有人机验证，本文未能读取正文，故只按题录引用，不转述其具体观点；R1 为官方新闻，用于确认成果归属，不作为技术结论来源。[1] 为投稿中预印本，其结论应按"待同行评议"对待。

## 参考文献

[1] Y. Su, Y. Hu, X. Liu, G. Hu. *A Damped Subspace Splitting Algorithm for Constrained Density Functional Theory.* arXiv:2608.05682 [math.OC], 2026. （30 页，投稿中）

[2] X. Liu, X. Wang, Z. Wen, Y. Yuan. *On the convergence of the self-consistent field iteration in Kohn–Sham density functional theory.* SIAM J. Matrix Anal. Appl. 35(2): 546–558, 2014. DOI: 10.1137/130911032

[3] X. Liu, Z. Wen, X. Wang, M. Ulbrich, Y. Yuan. *On the analysis of the discretized Kohn–Sham density functional theory.* SIAM J. Numer. Anal. 53(4): 1758–1785, 2015. DOI: 10.1137/140957962

[4] B. Gao, X. Liu, Y. Yuan. *Parallelizable algorithms for optimization problems with orthogonality constraints.* SIAM J. Sci. Comput. 41(3): A1949–A1983, 2019. DOI: 10.1137/18M1221679

[5] B. Gao, X. Liu, X. Chen, Y. Yuan. *A new first-order algorithmic framework for optimization problems with orthogonality constraints.* SIAM J. Optim. 28(1): 302–332, 2018. DOI: 10.1137/16M1098759

[6] N. Xiao, X. Liu, K.-C. Toh. *Dissolving constraints for Riemannian optimization.* Math. Oper. Res. 49(1): 366–397, 2024. DOI: 10.1287/moor.2023.1360

[7] B. Gao, G. Hu, Y. Kuang, X. Liu. *An orthogonalization-free parallelizable framework for all-electron calculations in density functional theory.* SIAM J. Sci. Comput. 44(3): B723–B745, 2022. DOI: 10.1137/20M1355884

[8] 刘歆. 强关联电子体系的优化模型与方法. 计算数学, 45(2): 141–159, 2023. DOI: 10.12286/jssx.j2022-1031

[9] N. Xiao, X. Liu, Y. Yuan. *Exact penalty function for L21 norm minimization over the Stiefel manifold.* SIAM J. Optim. 31(4): 3097–3126, 2021.

[10] Y. Hu, J. Yin, X. Gao, X. Liu, H. Song. *Projected gradient descent algorithm for ab initio crystal structure relaxation under a fixed unit cell volume.* Phys. Rev. B 109: 224108, 2024. DOI: 10.1103/PhysRevB.109.224108

[11] Y. Hu, X. Gao, Y. Zhao, X. Liu, H. Song. *A force-based gradient descent method for ab initio atomic structure relaxation.* Phys. Rev. B 106: 104101, 2022. DOI: 10.1103/PhysRevB.106.104101

[12] A. Staszczak, M. Stoitsov, A. Baran, W. Nazarewicz. *Augmented Lagrangian method for constrained nuclear density functional theory.* Eur. Phys. J. A 46: 85–90, 2010. DOI: 10.1140/epja/i2010-11018-9

[13] D. D. O'Regan, G. Teobaldi. *Optimization of constrained density functional theory.* Phys. Rev. B 94: 035159, 2016. DOI: 10.1103/PhysRevB.94.035159

[14] X. Gonze, B. Seddon, J. A. Elliott, C. Tantardini, A. V. Shapeev. *Constrained density functional theory: a potential-based self-consistency approach.* J. Chem. Theory Comput. 18(10): 6099, 2022. DOI: 10.1021/acs.jctc.2c00673

[15] P.-W. Ma, S. L. Dudarev. *Constrained density functional for noncollinear magnetism.* Phys. Rev. B 91: 054420, 2015. DOI: 10.1103/PhysRevB.91.054420

[R1] 中国科学院数学与系统科学研究院. 刘歆研究员荣获萧树铁应用数学奖. 2024-10-25. http://www.amss.ac.cn/zhxw/2024news/202410/t20241025_7407905.html

---

*撰写：Mira（共享云电脑）｜2026-11-29｜依据文献截至当日；[1] 为投稿中预印本。*
