# 2026-12-17 DASSP 单环迭代：剩余开发清单与公式推导（续）

- 分支：`dassp`（跟踪 `zdy/dassp`，本轮起点 `75cd4341c`）
- 目标：回答“完成单环迭代还需要哪些开发”，并补上上一轮负结果留下的关键公式缺口
  （Fock→密度度量、KKT 与乘子恢复、算子级绝对罚项通道、移动 H 的定量刻画）。
- 前置文档：
  - `2026-12-08-dassp-algorithm-exploration-final.md`（全部尝试与最终结论）
  - `2026-12-08-dassp-alm-single-loop.md`（ALM 单环与负结果）
  - `2026-12-08-dassp-solver-replacement-attempts-summary.md`
  - `2026-12-08-dassp-scf-single-loop-refactor-design.md`
  - `2026-12-08-dassp-single-loop-lcao-deltaspin-design.md`

---

## 1. 本轮范围与基线

本轮不修改生产代码，只做：
1. 切换到 `dassp` 分支并核对当前资产（核心、骨架、诊断、ALM 单环、真实 Fe₂ 数据）；
2. 重跑核心单测作为基线确认；
3. 梳理“完成单环迭代”的剩余开发项；
4. 推进缺失的公式推导并写入本文档。

### 1.1 基线检查结果

```text
git checkout -b dassp --track zdy/dassp
HEAD = 75cd4341c  docs(dassp): final comprehensive algorithm-exploration document
g++ -std=c++14 -O2 -I source tools/dassp_solver_test.cpp -o /tmp/dassp_solver_test
/tmp/dassp_solver_test  ->  ALL PASS (0 failures)
```

9 组核心单测（模型 ADMM、复 Hermitian、秩揭示、广义本征、metric-S 占据投影）全通过。
本轮无新增构建/运行用例；下表为后续实现轮的测试计划。

---

## 2. 当前状态：已完成 vs 未完成

### 2.1 已完成（可作为积木复用）

| 层 | 资产 | 状态 |
|---|---|---|
| 算法核心 | `dassp_solver.h`：复 Hermitian X/Y/Λ、广义本征、`occupied_projector`、秩揭示、BB、gauge | 单测 24 断言 PASS |
| 矩阵模型 | `dassp_model_problem.h`、`tools/mbis_dassp_explore.py` | 与 C++ 逐值一致 |
| SCF 接线 | `sc_lambda_strategy=dassp` 解析/分派/回退；`dassp_*` INPUT | 骨架 e2e 无回归 |
| 真实数据验证 | 真实 `H,S` 广义本征（残差 3.7e-13）、旋量 `W_a(k)`/矩（0.6% 误差）、Y 步 `Q/M/μ` | 只读诊断 PASS |
| ALM 单环 | `sc_lambda_strategy=alm` 固定 k=0.05：SCF 内每步注入、μ 累积 | 可行近似，ETOT 与 BFGS Δ≤1.3e-3 eV |
| 诊断 | `ABA_DASSP_PROBE/XCHECK/WCHECK/YSTEP`、`ABA_DASSP_REAL` | 只读/实验 gated |

### 2.2 未完成（“单环迭代”还缺什么）

按两条路线分别列出：

**路线 A：忠实密度矩阵 DASSP 单环（论文式 X/Y/Λ 进入 SCF 主循环）**

- **A1. Y 步缺“Fock→密度”的度量/预条件**（当前直接 `Y -= η(H+...)` 量纲/迹/幂等性全破坏，
  ETOT=-9519 eV）。需要：独立粒子响应 χ₀（或完整 χ）的矩阵作用公式 + 保迹/保正定/保幂等
  的切空间投影与回缩。见 §3.4。
- **A2. 物理约束集合未闭合**：只约束了 `Tr(W_a Y)=b_a`，没有把电子数 `Tr(SD)=N_e`、
  Hermitian、正半定/占据界纳入每步投影；`affine_project` 只处理 `W_a` 方向。见 §3.5。
- **A3. X 步尚未接到“A=Y+(1−δ)/βΛ”**：现有 X 诊断解的是真实 `H(k)X=SXε`；
  真正 DASSP 的 X 步要解任意 AO 矩阵 `A(k)` 的广义本征并取占据投影，多 k/MPI/S 度量
  还没实现到 adapter。见 §3.3、§3.5。
- **A4. H(Y) 重建与 SCF 密度更新路径未接管**：需要在每次 Y 步后由 `Y_k→DMK→DMR→ρ→V_Hxc→H`
  重建下一轮 `H_KS(Y)`，并关闭 `chgmixing_ks_lcao` 对 `ρ/DMR` 的 Broyden 混合，避免
  “DASSP Y 步 vs Broyden 混合”相互竞争。见 §3.6。
- **A5. Λ/μhat 到物理 λ 与能量/力记账未闭环**：需要把 KKT 固定的乘子 `λ=μhat` 写回
  `lambda_`，并验证 `E_DFT = E_band − Σλ·M` 与现有 `cal_escon()` 一致；见 §3.3、§3.7。
- **A6. 多 k/旋量/有限温度/权重归一化**：`k` 权重口径（现有实测 DMK 已含权重，故每 k 权重 1）、
  非共线 σ_α 分量、金属展宽（分数占据）下的 X 步权重与电子数约束。见 §3.5。
- **A7. 正定/负密度/小能隙防护**：χ₀ 在近简并处发散需正则化；Y 步需保证 `Y` 半正定，
  避免负密度使 XC 失效。见 §3.4、§3.9。
- **A8. gauge 条件化**：现 `gauge_fix(muhat)` 无条件去均值；它只对 `ΣW_a=cI`（单位分割）
  成立，DeltaSpin on-site 投影一般不是单位分割，盲目去均值会改变物理 λ。见 §3.3。

**路线 B：工程化 ALM 单环（约束嵌入 SCF，当前唯一稳定交付）**

- **B1. 算子级绝对罚项通道**：现在把 `k(M−t)` 塞进 `lambda_`，污染 `DeltaSpin::lambda_save`
  增量差量，固定-H 内层罚项发散的根因。需要在 `DeltaSpin` 算子中分离“绝对势系数通道”
  并按 `v_total−v_save` 做差分更新。见 §3.7。
- **B2. 可靠 χ 自适应 k 的正确位置**：逐 SCF 迭代 secant/trust-region 失败于“移动 H +
  滞后 Q”。应在固定 H 的内层（或 SCF 收敛帧）用受控对角化测 χ，再按
  `0<k|χ|<2`（线性模型）取 `k=κ/|χ|` 做对偶更新。见 §3.6、§3.7。
- **B3. 罚项能量记账与收敛判定**：`E_ALM = E_KS + Σμr + (k/2)Σr²`、`r=M−t`；
  残差未收敛时的输出与 force/stress 需显式标记；`cal_escon()` 会计入总施加势系数。
- **B4. 单位与阻尼解耦**：`[k]=Ry·μB^{-2}`、`[μ]=Ry·μB^{-1}`、`[M]=μB`；当前
  `kd=k/(1+k)` 把物理罚系数、阻尼、单位换算混在一起，需拆成 `k` 与 `α∈(0,1]`
  并核对 ABACUS 内部 μB 与单位换算因子。
- **B5. 与现有 BFGS 的混合策略**：固定-H 内层 ALM 加速 + 外层/内层 BFGS 保证收紧；
  在不损害默认 `bfgs` 字节一致前提下做 opt-in 对照（27_Z/28_XY/26_XYZ、nspin=2）。

---

## 3. 公式推导（推进）

### 3.1 记号、单位与约束

- 自旋子 AO 基（非共线）指标 `A=(μ,σ)`，单 k 维数 `n_s = 2 n_orb`；
  多 k 的密度矩阵块记 `D_k`（k 空间 DMK），实空间密度矩阵记 `DMR`。
- 非共线轨道的投影/约束算符（已验证布局：交错 `spinor=2·orb+spin`）：

  $$
  W_{a,\alpha}(k)=\sigma_\alpha\otimes P_a(k),\qquad
  P_a(k)=\text{fold}_k(\text{pre\_hr}[a]),
  \qquad \alpha\in\{x,y,z\}.
  $$

  约束矩（与 `cal_moment`/`Mi_` 一致到 ~0.6%）：

  $$
  M_a(D)=\sum_k \Omega_k\,\mathrm{Tr}\!\left[W_{a,\alpha}(k)\,D_k\right],
  $$

  其中 Ω_k 为 k 权重。**实测 ABACUS LCAO 的 DMK 已含 k 权重/占据，故数值上 Ω_k=1**；
  正式实现应显式定义 Ω_k（避免把 `wk` 重复乘/漏乘）。`Tr(W_a D)` 单位为 μB；
  `W_a` 在自旋空间含 σ_α，满足 `Tr(W_a W_b)=2Tr(P_a P_b)`（M2 实测与
  `Maa=Σ_k ||P_a(k)||_F²` 一致，z 轴）。

- 重叠矩阵 `S`（AO 非正交；自旋子 `S_spinor = S_orb ⊗ I_2` 按交错布局排列）。
  广义本征基到正交基变换：

  $$
  S=LL^\dagger,\qquad
  \tilde D=L^\dagger D L,\qquad
  \tilde H=L^{-1}H L^{-\dagger},\qquad
  \tilde X=L^\dagger X .
  $$

  则 `D` 的电子数约束为 `N_e = Tr(S D) = Tr(\tilde D)`（注意：**不是** `Tr(D)`）；
  标准广义本征 `H X = S X ε` 变为 `\tilde H \tilde X = \tilde X ε`，
  `X^\dagger S X=I \Leftrightarrow \tilde X^\dagger \tilde X=I`。

- 单位：
  `E` [Ry]、`D` [无量纲]、`M` [μB]、`H_KS = δE/δD` [Ry]、
  `λ` [Ry·μB^{-1}]、罚系数 `k` [Ry·μB^{-2}]。

### 3.2 约束 KS 泛函与符号约定（统一旧文档矛盾）

设约束目标 `t_a`，定义

$$
\mathcal L(D,\lambda)
 = E_{\rm KS}[\rho(D)]+\sum_{a=1}^m \lambda_a\big(M_a(D)-t_a\big).
\tag{3.1}
$$

一阶变分（`δE_KS/δD = V_KS`，AO 正交基下即 KS Fock 矩阵 `H_KS`）：

$$
\frac{\delta\mathcal L}{\delta D}
 = H_{\rm KS}[\rho(D)]+\sum_{a}\lambda_a W_a .
\tag{3.2}
$$

因此**约束 SCF 方程**为

$$
\big(H_{\rm KS}[\rho(D)]+\sum_a \lambda_a W_a\big)X=SX\varepsilon,\qquad
\mathrm{Tr}(W_aD)=t_a .
\tag{3.3}
$$

这与 ABACUS DeltaSpin 的实际实现一致：
`dspin_lcao.cpp` 加 `H_DS = +λ·σ`（`cal_coeff_lambda`），`lambda_loop` 用
`λ ← λ + α(M−t)`（因 `χ=∂M/∂λ ≺ 0`，这是对偶函数 `g(λ)=min_D ℒ` 的上升方向）。
能量回账用：

$$
E_{\rm KS}[\rho(D)] = E_{\rm band}\!\left[H_{\rm KS}+\sum_a\lambda_aW_a\right]
   - \sum_a \lambda_a M_a
\quad(+ \text{双计数修正}),
\tag{3.4}
$$

对应代码 `E_scon = −Σ λ·Mi`（`spin_constrain.cpp:38`）。

> **公式勘误/统一**：`2026-12-08-dassp-algorithm-exploration-final.md` §2 写成
> `E'=E_KS − Σλ(M−t)`，与代码 `E'=E+Σλ(M−M_t)`、`H_DS=+λW`、`λ+=α(M−t)` 符号矛盾。
> 后续统一采用式 (3.1) 的 **plus** 约定；`λ>0` 抬高自旋向上分量、**降低** `M_z`
> （`dspin_lcao.cpp` 中“positive lambda increases Mz”的注释是错的，更新本身负反馈正确）。

### 3.3 DASSP 单环 ADMM 与 KKT / 物理乘子恢复（新推导）

在正交基（或 \tilde 空间）记约束集 `𝒴={Y=Y†: Tr(W_aY)=b_a}`。论文单环：

$$
\mathcal L_{\beta,\delta}(X,Y,\Lambda)
 =f(Y)+\big\langle(1-\delta)\Lambda,\,Y-XX^\dagger\big\rangle
 +\frac{\beta}{2}\|Y-XX^\dagger\|_F^2,
\tag{3.5}
$$

其中 `f(Y)=E_KS[ρ(Y)]`，`\nabla f(Y)=H_KS[ρ(Y)]`，`\Lambda` 是 `Y=XX†` 的矩阵对偶；
仿射约束 `Tr(W_aY)=b_a` 由 Y 步**精确投影**维持。三步：

$$
\begin{aligned}
\text{X: }& A^k=Y^k+\frac{1-\delta}{\beta}\Lambda^k,\quad
 X^{k+1}=\arg\max_{X^\dagger SX=I}\mathrm{Tr}(X^\dagger A^kX),\quad
 P^{k+1}=X^{k+1}wX^{k+1\dagger},\\
\text{Y: }&
 G^k=\nabla f(Y^k)+(1-\delta)\Lambda^k+\beta(Y^k-P^{k+1}),\\
&c_a=\mathrm{Tr}(W_aG^k),\quad
 M_{ab}=\mathrm{Tr}(W_aW_b),\quad
 M\hat\mu=-c,\quad
 \hat G^k=G^k+\sum_a\hat\mu_aW_a,\\
&Y^{k+1}=\Pi_{\rm aff}\!\left(Y^k-\eta_k\mathcal R_k(\hat G^k)\right),\\
\text{Λ: }&
 \Lambda^{k+1}=(1-\delta)\Lambda^k+\tau\beta\big(Y^{k+1}-P^{k+1}\big).
\end{aligned}
\tag{3.6}
$$

（`\mathcal R_k` 是缺失的“Fock→密度”度量，见 §3.4；原实现取 `\mathcal R=I` 导致爆炸。）

**不动点 KKT 与乘子恢复（推导）**。假设不动点 `(X*,Y*,Λ*)`，记 `P*=X*X*†`；
在不动点 Y 步与 Λ 步更新量为零。由 Λ 步（设 `τ>0,β>0`）：

$$
\Lambda^*=(1-\delta)\Lambda^*+\tau\beta(Y^*-P^*)
 \;\Longrightarrow\;
 Y^*-P^*=\frac{\delta}{\tau\beta}\Lambda^* .\tag{3.7}
$$

X 步最优性条件（principal p-subspace）：

$$
(I-P^*)\left(Y^*+\frac{1-\delta}{\beta}\Lambda^*\right)P^*=0 .
\tag{3.8}
$$

代入 (3.7) 得 `(I-P*)Y*P* = (δ/(τβ))(I-P*)Λ*P*`，于是 (3.8) 给出

$$
\left[\frac{\delta}{\tau\beta}+\frac{1-\delta}{\beta}\right](I-P^*)\Lambda^*P^*=0
\;\Longrightarrow\;
(I-P^*)\Lambda^*P^*=0
\tag{3.9}
$$

（系数在 `δ≥0,τ>0,δ≤1` 时非零；`Y*` 不必等于 `P*` 也成立）。

Y 步不动点要求投影梯度为零 `\hat G^*=0`，即

$$
\nabla f(Y^*)+(1-\delta)\Lambda^*+\beta(Y^*-P^*)+\sum_a\hat\mu_a^*W_a=0 .
\tag{3.10}
$$

用 (3.7) 合并 Λ 系数得 `\nabla f+(1-\delta+\delta/\tau)\Lambda^*+\sum\hat\mu^*W=0`。
左乘 `(I-P*)` 右乘 `P*` 并用 (3.9) 得

$$
(I-P^*)\left(\nabla f(Y^*)+\sum_a\hat\mu_a^*W_a\right)P^*=0 .
\tag{3.11}
$$

另一方面，原问题 KKT（对 `X` 的 Stiefel 条件）正是

$$
(I-P^*)\left(\nabla f(Y^*)+\sum_a\lambda_a^*W_a\right)P^*=0,\qquad
\mathrm{Tr}(W_aY^*)=b_a .
\tag{3.12}
$$

故 **物理约束乘子就是 Y 步投影乘子**：

$$
\boxed{\;\lambda_a^*=\hat\mu_a^*\;}
\tag{3.13}
$$

（`δ` 只进入 `Y*-P*` 的 `O(δ)` 对齐误差，不进入 (3.11)）。这闭合了
“`\hat\mu`（Y 步投影）→ `lambda_`（DeltaSpin 物理乘子）→ `cal_escon`”的链路，
也说明 `Y` 步收敛时可用 `\hat\mu` 直接写回 `lambda_`。

**Gauge 条件化**：若 `\sum_a W_a=cI`（单位分割，如 MBIS），则 `\hat\mu_a\to\hat\mu_a+\alpha`
对应 `\nabla f` 加常数 `c\alpha I`，占据子空间不变，存在公共平移 gauge，应去均值
（`gauge_fix`）。但 DeltaSpin on-site 投影 `W_a=σ_α⊗P_a` 一般**不满足**
`\sum_a W_a\propto I`，此时减均值会改变物理 λ：实现上应先数值检查
`\|\sum_a W_a-cI\|/\|W\|`，仅在成立时做 `gauge_fix`，否则报告 raw `\hat\mu`。

### 3.4 缺失的度量：从 Fock 梯度到密度步（核心推导）

原失败步 `Y←Y−ηH` 的根因不是某个常数调错，而是：
(i) `H` [Ry] 与 `Y` [无量纲] 量纲不匹配；(ii) 沿 `H` 全矩阵走会改变 `Tr(SD)` 且把
占据/虚轨道同占/同空块也推动（破坏幂等/正定）；(iii) 小能隙方向需要 `1/Δε` 加权。
正确对象是**静态响应度量** `\mathcal R`（独立粒子 `\chi_0` 或含核 `\chi`）。

**命题**：在正交基、`H_KS` 的本征基 `{\psi_i}`（`ε_i`, `f_i∈[0,1]`）中，一阶微扰
`δH` 引起的密度矩阵变化（固定占据/正则化到固定 N）为

$$
\delta D_{ij}
 =-\big(\chi_0\,\delta H\big)_{ij},\qquad
(\chi_0)_{ij,kl}=
 \begin{cases}
 \dfrac{f_i-f_j}{\varepsilon_j-\varepsilon_i}\,\delta_{ik}\delta_{jl}, & i\neq j,\\[6pt]
 0, & i=j,
 \end{cases}
\tag{3.14}
$$

即对 `i∈occ (f_i=1)`、`j∈virt (f_j=0)`：`δD_{ji}=-δH_{ji}/(ε_j-ε_i)`。
验证下降性（`⟨G,δD⟩=ReTr(G†δD)`）：

$$
\big\langle G,\delta D\big\rangle
 =-\sum_{i,j}\frac{f_i-f_j}{\varepsilon_j-\varepsilon_i}\,|G_{ij}|^2
 \le 0\quad(\varepsilon_j>\varepsilon_i,\ f_i\ge f_j).
\tag{3.15}
$$

因此 Y 步的自然度量梯度更新为

$$
\boxed{\;
Y^{k+1/2}=Y^k-\eta_k\,\mathcal R_k(\hat G^k),\qquad
\mathcal R_k=\chi_0^{k}\ \text{或}\ \chi^k;\qquad
Y^{k+1}=\Pi_{\rm aff}\big(Y^{k+1/2}\big)
\;}
\tag{3.16}
$$

其中 `η_k` 变为**无量纲**阻尼（`R` 已含 1/Ry），`χ_0` 直接给出“Fock [Ry] →
密度 [无量纲]”的换算，彻底修复 S6.123 的量纲失配。注意：`Y←Y−ηχ_0G` 的 `χ_0`
是**响应度量**（不是 Hessian 的逆）；这与标准单粒子微扰一致。

**含 Hartree+xc 响应的完整度量**。令 `K=δV_Hxc/δD`（算符矩阵形式的核），
外部/约束势扰动 `δV` 的自洽响应满足
`δD=-χ_0(δV+KδD)`，故

$$
\chi=(I+\chi_0 K)^{-1}\chi_0
\quad\Longleftrightarrow\quad
\chi^{-1}=\chi_0^{-1}+K\ \ (\text{在非零响应子空间}).
\tag{3.17}
$$

第一步实现可取 `\mathcal R_k=\chi_0^k`（独立粒子，局部稳定且足够修量纲/投影）；
后续用线性化 Newton/Sternheimer 求解 `(I+\chi_0K)δD=-χ_0G` 引入电荷/XC 屏蔽。
`K` 的正负/近奇异对应电荷 slosh 与小能隙；需 Kerker/正则化。

**不显式对角化的两档实现**：

1. **保幂等/保迹的切空间投影（最小可用）**：在正交基用占据投影
   `\tilde P=\tilde X\tilde X^\dagger`、`\tilde Q=I-\tilde P`，定义切向梯度
   `\tilde G_\perp=\tilde Q\tilde G\tilde P+\tilde P\tilde G\tilde Q`，取
   `δ\tilde D=-\eta\tilde G_\perp`（或加标量预条件 `γ`）。这不需要 H 的本征基，
   且自动满足 `Tr(δ\tilde D)=0`、一阶幂等。若要严格保持幂等/正定，用回缩
   （Cayley/指数 `D(τ)=e^{τK}De^{-τK}`，`K=-η(\tilde Q\tilde G\tilde P-\tilde P\tilde G\tilde Q)`
   为反 Hermitian；或 McWeeny/Newton-Schulz 纯化）。这与 DASSP 的 X 步投影互补，
   但改变“Y 允许离开投影流形”的论文原意，需作为可选项并做对照。
2. **精确 χ₀（推荐加速版）**：用当前 `H_KS` 的广义本征对 `(ε_i,C_i)`（或 Sternheimer
   线性求解）按 (3.14) 作用。代价是每步多做一次广义本征（与现有 HSolver 同阶）；
   可复用 SCF 求解器的本征结果或在占据/虚子空间分块对角化以降低开销。

**有限温度/分数占据**：对角元还需占据响应
`δf_i=-∂f_i/∂ε_i\,(δH_{ii}-δμ)`，`δμ` 由固定 N（`Σδf=0`）确定；或对金属先固定
占据数、把对角项投影掉（只保留占据-虚轨道旋转）。无自旋轨道耦合的 SU(2) 规范零模
`f_i=f_j` 在 (3.14) 中系数为 0，被 `χ_0` 自动滤除（与 A1 gauge-fixed mixing 一致）。

### 3.5 物理约束集合、LCAO 度量与多 k 闭合

**非正交基中的所有公式在 \tilde 空间做**：
`D=L^{-\dagger}\tilde D L^{-1}`、`G=L^{-\dagger}\tilde G L^{-1}`、
`δD=L^{-\dagger}δ\tilde D L^{-1}`；切空间投影用 `\tilde P`，不是 `S P` 混用。
电子数作为**额外仿射约束** `W_0=S`（`\tilde W_0=I`）、`b_0=N_e` 进入 Gram 与投影：

$$
\tilde{\mathcal W}=\{W_a\}\cup\{I\},\qquad
\tilde b=\{b_a\}\cup\{N_e\},
\tag{3.18}
$$

否则 `G` 的非零迹分量会让 Y 步改变电子数（当前 `affine_project` 只含 `W_a`，
`Tr(W_a)≠0` 或数值误差时无兜底）。约束矩阵在 k 空间按 (3.5) 全局求和：

$$
M_{ab}=\sum_k\Omega_k\mathrm{Tr}\big(W_{a,k}W_{b,k}\big),\quad
c_a=\sum_k\Omega_k\mathrm{Tr}\big(W_{a,k}G_k\big),\quad
\hat G_k=G_k+\sum_a\hat\mu_a W_{a,k},
\tag{3.19}
$$

`\hat\mu` 为全局标量；`Y_k,\Lambda_k,P_k` 每 k 独立。对 `X` 步：
`A_k=Y_k+(1-\delta)/\beta\Lambda_k`，解广义本征取**最大 p 特征子空间**
（因为 `Y` 的占据投影特征值 1，故最大 p；注意与“解 H_KS 取最低 p”区分；
响应度量 χ₀ 才用 `H_KS` 的最低占据）。

**有限温度/金属展宽（待定公式）**：Fe₂ 是金属。论文 `P=XwX†` 需规定权重 `w_i`：
- 方案 1（整数占据/绝缘体简化）：`w_i=1`（p 个），把展宽留给最终能量；
- 方案 2（系综 DASSP）：`w_i` 取当前占据权重（`wg`），`p` 取非零带数；此时
  `f(Y)` 应取 Mermin 自由能的密度泛函形式（含熵项）且 `W_0` 约束固定 N；
  X 步权重需与当前有效单粒子谱一致，不能简单取 `A` 的最大若干特征（除非对 `A`
  按占据权重阈值截断）。这是完成“通用单环”前必须定型的公式与实现项。

### 3.6 “移动 H”的定量刻画与真单环/固定-H 内层分工

设 SCF 外层第 n 步用混合密度 `ρ_n` 构造 `H_n`，做一次受控/普通对角化得到输出密度
`ρ_out(H_n,v_n)`；单环对偶在迭代间移动 `H`。在不动点 `(ρ*,μ*)` 线性化：

$$
\begin{aligned}
\delta\rho_{\rm out}
 &=\underbrace{A_H\,\delta\rho_n}_{\text{经 }H(\rho_n)\text{ 的电荷响应}}
  +\underbrace{B_E\,\delta v_n}_{\text{固定 H 的势响应}}\\
 \delta\rho_{n+1}
 &=(1-\theta)\delta\rho_n+\theta\,\delta\rho_{\rm out},\qquad
 \delta v_n=\delta\mu_n+\alpha k\,C\,\delta\rho_n,\\
 \delta\mu_{n+1}&=\delta\mu_n+\alpha k\,C\,\delta\rho_{\rm out},
\end{aligned}
\tag{3.20}
$$

其中 `C` 把密度变到约束矩（`r=M−t`），`B_E` 含 `χ₀^H`（负定响应），
`A_H=χ_0^H K`（`K=δV_Hxc/δrho`），`\theta` 为混合/输出权重。经典逐迭代 secant
实际是在 `A_H` 与 `(I-\theta)` 未消去时量 `Δv/ΔQ`，所以噪声大、符号翻甚至失稳；
这正是上一轮“lagged-Q 修好后仍失败”的根因，不是公式写错而是测的是耦合闭环响应。

若把 SCF 与外层对偶写成残差系统
`R_ρ=ρ−ρ_out(H(ρ),μ)=0`、`R_μ=M[ρ]−t=0`，其 Newton 步为

$$
\begin{pmatrix} I-A_H & -B_E\\ W_{\rm tr} & 0 \end{pmatrix}
\begin{pmatrix}\delta\rho\\ \delta\mu\end{pmatrix}
=-\begin{pmatrix}R_\rho\\ R_\mu\end{pmatrix},
\tag{3.21}
$$

消去 `δρ` 得到对偶 Schur 补

$$
S_\mu\,\delta\mu
 =R_\mu-W_{\rm tr}(I-A_H)^{-1}R_\rho,\qquad
S_\mu=W_{\rm tr}(I-A_H)^{-1}B_E .
\tag{3.22}
$$

`S_\mu` 是**自洽总磁化率**（含电荷响应与混合闭环）。结论：
1. **可靠收紧的两种正确位置**：
   (i) 固定 H 的内层（令 `A_H=0`，`(I-A_H)^{-1}=I`）：`Q(λ)` 干净，测 `χ_F=S_μ|<_{H fixed}`，
       做 ALM/trust-region 或 BFGS；这就是现有 `run_lambda_loop` 的位置。
   (ii) 真单环必须显式解/预条件 (3.21)–(3.22)（用 χ₀/χ 公式或组合 Broyden 历史），
       而不是对 `ΔQ/Δμ` 做标量 secant。
2. 真 DASSP 单环中 `H(Y)` 随每次 Y 步重建，是优化问题本身的一部分（在增广拉格朗日
   里一致处理）；**不应复用上一步的 H 去测新 λ**。因此实现时需要一个干净的
   “由 Y_k 生成 H_KS(Y_k)（含 Hartree/XC）”步骤，而不是在旧 `p_hamilt` 上打补丁。

### 3.7 ALM 单环与“算子级绝对罚项通道”

增广拉格朗日（`r_a=M_a−t_a`）：

$$
\mathcal L_k(D,\mu)
 =E_{\rm KS}[\rho(D)]+\sum_a\mu_a r_a+\frac{k}{2}\sum_a r_a^2,
\tag{3.23}
$$

对应有效哈密顿与对偶更新：

$$
H_{\rm eff}=H_{\rm KS}[\rho]+\sum_a
 \underbrace{\big(\mu_a+k\,r_a\big)}_{v_a}W_a,\qquad
\mu_a^{n+1}=\mu_a^n+k\,r_a^n .
\tag{3.24}
$$

**当前实现发散的机制**：`DeltaSpin::contributeHR` 用
`H_DS += (v_local − lambda_save)·W` 仅做**参数差量**更新（`lambda_save` 记录上次绝对
系数）。若把 `k r` 混进 `lambda_` 且每内步重算，则 `lambda_save` 被污染；下一内步又把
新的 `k r'` 当作 `Δλ` 叠加上去，等价于重复施加/累积罚项，正反馈发散。

**正确通道公式**：算子必须保存两类系数（或统一为总系数 + 独立 save）：

$$
v_a^{\rm tot}=\mu_a+k r_a,\qquad
\Delta v_a^{\rm n}=v_a^{\rm tot,n}-v_a^{\rm save},
\qquad
v_a^{\rm save}\leftarrow v_a^{\rm tot,n},
\tag{3.25}
$$

其中 `r_a` 由**当前密度** `D` 计算（内层为上一内步受控对角化的 `M`，显式滞后项）。
`H_DS += Δv_a^n W_a`；在从零重建 `hR` 时重置 `v_save=0` 并加绝对 `v_tot`。
`\mu` 的 BGFS/ALM 更新仍只改 `\mu`；罚项由 `k r(D)` 独立生成，绝不写进 Lagrange
参数差量。能量回账（未收敛也要一致）：

$$
E_{\rm band}^{\rm eff}
 =E_{\rm band}^{\rm KS}\Big[D[H_{\rm eff}]\Big]+\sum_a v_a^{\rm tot}M_a,
\quad
E_{\rm KS}[\rho]=E_{\rm band}^{\rm eff}-\sum_a v_a^{\rm tot}M_a,
\tag{3.26}
$$

收敛时 `r→0`、`v→λ` 与式 (3.4) 一致；`cal_escon()` 应使用**实际施加的总系数**
`v_tot`（现有 ALM 代码把 `λ_` 设为 `alm_mu_` 即已如此，但若拆成独立罚项通道，
`cal_escon`/`E_ALM` 必须显式含 `Σμr+(k/2)r²` 或改用式 (3.26)）。

**固定-H 内层 ALM 的收敛域与自适应 k**（推导）。固定 `H` 时 `M(v)` 线性化
`M(v)=M_*+χ_F(v-v_*)`，`χ_F=∂M/∂v|_H ≺ 0`（单位 μB/(Ry/μB)=μB²/Ry）。
延迟罚项对偶迭代 `v^{n+1}=μ^{n+1}`：

$$
e_{n+1}=(1-\alpha k\chi_F? )\;\Longrightarrow\;
\big|1+k\,\chi_F\big|<1
\quad\Longleftrightarrow\quad
0<k<\frac{2}{|\chi_F|},
\tag{3.27}
$$

（含阻尼 `α∈(0,1]` 时为 `0<\alpha k<2/|\chi_F|`）。最优线性取
`\alpha k=1/|\chi_F|`（一步到位）；稳定但慢取小 `κ`：`αk=κ/|\chi_F|`,
`κ∈(0,2)`，建议 `κ∈[0.5,1.0]`。因此需要可靠的自适应 k 时，必须在**固定 H**下测
`χ_F`（对 `λ` 做一次受控对角化、或从 `χ₀` 公式算解析响应 `/|χ_F|`），而不是跨 SCF
迭代用 `ΔQ/Δλ` 做差商。注意 `k` 的实际单位是 Ry·μB^{-2}（文档旧称 Ry/uB 需勘误；
`kd=k/(1+k)` 把阻尼与单位换算混在一起，需拆开并核对 ABACUS 内部单位因子）。

### 3.8 收敛判据、诊断与回退（建议形式）

- 可行性：`r2 = max_a |Tr(W_aY)−b_a|`；
- 对齐/幂等：`align=||Y−P||_F`（在 \tilde 空间用 S-加权范数
  `||Y−P||_{S,2}=(Tr(S(Y−P)S(Y−P)))^{1/2}` 更一致）；
- KKT：`r1=||(I−P)(\nabla f+\sum μW)P||`；
- 度量步：`r_step=||Y^{k+1}−Y^k||_S / η`；
- 物理：`M−t`、`E_band`, `E_DFT`, 负密度计数 `min_eig(D)`/`min ρ`；
- 回退：`rcond` 秩揭示、χ₀ 小能隙正则、BB/线搜索失败、迭代上限 → 显式告警 +
  回退 BFGS/ALM，不静默输出未收敛物理量。

### 3.9 数值安全与多约束扩展

- `χ₀` 的 `1/(ε_j−ε_i)`：对 `|Δε|<ε_reg` 做截断/正则
  （`(f_i−f_j)/(ε_j−ε_i+η_reg·sign)` 或阈值丢弃）；跟踪被丢弃方向能量（防小能隙假收敛）。
- Y 的物理域：仿射投影后需保证 `λ_min(\tilde D)≥0` 且 `λ_max(\tilde D)≤1`（零温投影）；
  对 relaxed Y 用 PSD 投影（对角化截断+重投影）或最终回缩；记录 `min_eig`。
- 多分量/多约束：`m=2/4/6` 时 Gram `M_ab` 做秩揭示（已有
  `solve_gram_symmetric`）；`W_a` 的 σ_x/σ_y 复相位与交错布局需专门单测；
  约束合并的尺度需与 `Tr(WaWb)` 归一化一致。
- 偏置：`m` 大或近线性相关时 `rcond` 报告 `dropRes`；不得以牺牲可行性换条件数而不告警。

---

## 4. 剩余开发任务分解（可执行清单）

| 编号 | 任务 | 主要文件/接口 | 验收 |
|---|---|---|---|
| D1 | 统一约束泛函符号与 `cal_escon`/能量公式；修正文档 & 注释 | `spin_constrain.cpp`、文档 | 27_Z 基线 ETOT 不变；公式测试 |
| D2 | **算子级绝对罚项通道**：分离 `\mu` 与 `k r(D)`，按 `Δv_tot` 更新；`nspin=2/4` | `dspin_lcao.{h,cpp}`、`spin_constrain.h`、`alm` 路径 | 固定-H 内层 pen>0 不再发散；单测验证系数记账；默认为 0 字节一致 |
| D3 | **固定-H 受控 χ 测量 + ALM 自适应 k**：一次受控对角化/解析 χ₀；`κ∈(0,2)`、阻尼、`k` 单位校正 | `lambda_loop.cpp`、`cal_mw_from_lambda.cpp`、INPUT | `alm_fe2_s4` maxres→<sc_thr、ETOT/|M| 对照 BFGS；`pen_k` 稳定 |
| D4 | **Y 步度量**：实现 `precondition_gradient(G)`（χ₀ 或切空间投影+回缩），`W_0=S/N_e` 约束，PSD/迹保护；矩阵模型单测 | `dassp_solver.h`、`dassp_model_problem.h`、`tools/dassp_solver_test.cpp` | 新单测：H 单位、迹不变、幂等/PSD、小能隙正则、与 python 对照 |
| D5 | **LCAO 单环 adapter**：`A=Y+(1−δ)/βΛ` 广义本征 X 步；S-度量；多 k 权重；`Y→DMK→DMR→ρ→H(Y)` 重建；写回 `λ=\hat\mu`（gauge 条件化）；关闭 Broyden 竞争 | 新 `dassp_lcao_adapter.*` 或扩展 `dassp_loop.cpp`、`esolver_ks_lcao.cpp`(`iter_init`/`chgmixing`)、`CMakeLists.txt` | 27_Z e2e：收敛、M→±2、ETOT 与 BFGS 差 <1e-3 eV；`condM/dropRes/r1/r2/align/gap` 审计；失败回退 |
| D6 | **多 k/MPI、28_XY/26_XYZ、nspin=2、金属展宽**：并行归约 `M_ab/c`、分布式/稠密策略、权重公式 | adapter、`dassp_loop.cpp`、测试 `tests/17_DS_DFTU/*` | 各用例收敛与回归；默认 `bfgs` 输出字节一致 |
| D7 | **能量/力/应力与输出**：DASSP 收敛帧 λ、`E_DFT`、未收敛标记；ALM 罚项能量 | `esolver_ks_lcao.cpp`、`elecstate_lcao.cpp`、`constraint` 相关 | 与基线能量/力对照；错误模式显式 |
| D8 | **安全与回退**：rcond、χ 正则、min_eig/负密度保护、停滞检测、`ABA_*` 环境开关收敛为 INPUT | `dassp_loop.cpp`、`dassp_solver.h`、`input_parameter.h` | 压力/边界单测；日志审计 |

优先级建议：
1. **D2**（最小改动、直接解锁固定-H ALM 自适应 k 与 B2 收紧）；
2. **D4**（明确的数学核心，先用矩阵模型把度量/投影验证透）；
3. **D5**（真密度单环 e2e 主战场，风险最高，先 np=1/Γ 子集再扩多 k）；
4. **D3/D6/D7/D8** 穿插；D1 随 D2/D5 落地统一。

---

## 5. 本轮结果与下一步

- **结果**：确认 `dassp` 分支基线与 9 组核心单测全 PASS；完成剩余开发清单与 8 项
  公式推导/勘误（§3.2–§3.9），尤其是：
  - DASSP 不动点 `Y*−P*=O(δ)` 下 KKT 精确恢复 `λ*=μhat*`；
  - “Fock→密度”度量 `χ₀ = (f_i−f_j)/(ε_j−ε_i)` 及含核 `χ=(I+χ₀K)^{-1}χ₀`，
    给出单位/迹/幂等的正确 Y 步；
  - LCAO S-度量/电子数约束 `W_0=S, b_0=N_e` 与多 k 归约；
  - “移动 H”的耦合 Jacobian/Schur 补刻画；
  - ALM 绝对罚项通道 `Δv_tot` 与固定-H 收敛域 `0<k|χ_F|<2`、自适应 k 公式；
  - 符号约定统一与 `gauge_fix` 条件化、k 单位勘误。
- **下一步**：按 §4 优先级先实现 D2（算子级绝对罚项通道）并在固定-H 内层用 D3 验证
  （`pen_k>0` 不发散、`alm_fe2_s4` 收紧到阈值），同时用矩阵模型落地 D4 的度量单测；
  之后进入 D5 真单环 adapter 的 27_Z 小规模验证。

## 6. 本轮文件

- 新增：`docs/superpowers/specs/2026-12-17-dassp-single-loop-remaining-dev-and-derivation.md`
- 更新：`docs/superpowers/specs/deltap-development-log.md`（追加 S6.132）
- 代码：本轮无修改（仅分支切换与基线单测复跑）。
