# DASSP 外层收敛下一阶段开发计划（基于《DASSP外层收敛下一步算法方向分析》）

> 依据：`docs/superpowers/specs/DASSP外层收敛下一步算法方向分析.md`
> （下称“方向分析”），以及 `2026-12-18-dassp-outer-convergence-exploration-review.md`
> 的 A0–A9 实测记录。
> 原则：**先让测量可信，再修基础设施，最后上算法**；不复用已被证伪的实现；
> 所有新算法必须同时报告 OMP=1 确定性轨迹和 OMP=4 重复方差。

## 0. 计划总览

原 P0–P3 路线由“方向分析”修订为 M0–M3：

| 阶段 | 时间 | 核心目标 | 关键产出 | 进入下一阶段判据 |
|---|---:|---|---|---|
| M0 诊断与验收可信化 | 3–5 天 | E1 残差分解、E3 线程非确定性、E4 变分探针、测试脚本、checkpoint | 28/26 平台归因初稿、27_Z 锚点判定、可复现测试底座 | 根因有量化归因；OMP 协议固定；27 锚点通过/否决 |
| M1 控制组 + 内层全局化 | 1–2 周 | E2 可达收敛控制组、内层 Levenberg/χ₀、三信号平台检测 | 合法对比基准；病态 qres 失败显著减少；自动 fallback 可触发 | 找到 legacy/DASSP 均可收敛的控制点；smear 瞬态失败受控 |
| M2 约束感知/鲁棒外层（按 E1 分支） | 2–4 周 | 法向污染→DMK Pulay+投影；切向磁化→自适应线搜索+磁预条件；Periodic Pulay 正规重试 | 至少一个控制组上 28/26 drho 比 legacy 最好值低一个量级，或证明输入极限 | 5.2 的分支判据达成 |
| M3 响应映射与切向预条件 | 1–2 月 | R_xλ 最小映射、LRDMA 累积、Gonze LCAO 残差分解；KKT 仅在数据流打通后启动 | 27_Z κ 下降、28/26 平台松动证据；可复现实验 | κ 估计下降且步数不增；有理论/数值闭环 |

旧计划 `2026-12-18-dassp-outer-convergence-next-phase.md` 作为历史记录保留；
本计划取代其中的 Phase 排序与验收顺序。

## 1. M0：诊断与验收可信化（本周，3–5 天，不做新混合器）

### M0.1 工作区 checkpoint 与配置冻结（0.5 天）
- 任务：
  - 整理未提交变更（当前约 5k+ 行、17 个源文件 + 多份文档），按
    “dense-λ 核心 / A0–A9 外层试验 / 文档”拆分 checkpoint；
  - 提交前需用户确认；未提交前先保存 `git diff` 与文件清单到本轮记录；
  - 冻结本轮算法默认：所有 A1–A9 实验开关继续保持 env-gated，默认
    `sc_lambda_strategy=dassp` 行为不变；
  - 固化构建命令：`cmake --build build_fix_cpu --target abacus_basic_para -j 16`。
- 交付：checkpoint 说明、未提交文件清单、可重现构建记录。

### M0.2 E1 残差分量分解诊断（1.5 天）
**目标**：区分 28/26 平台主要来自约束法向污染、磁化切向软模，还是
DMR/rho 数据流不一致。

**实现内容**（改诊断，不改算法）：
- 在 `ESolver_KS_LCAO` / `SpinConstrain` 输出 `[dassp-resid]`：
  1. `drho_charge` 与 `drho_mx,my,mz`：按 spin 分量分别计算
     `||rho[is]-rho_save[is]||`（使用 `rhopw`/`nxyz`/global 定义一致）；
  2. `drho_normal` / `drho_tangent`：用当前约束算符 `W_a` 的伴随/投影
     构造约束法向分量与切向残差（至少在 DMR/rho 可实现的近似下）；
  3. `dmr_rho_consistency`：`dm2rho(DMR(DMK_mix))` 与 `rho_mix` 的差；
  4. `constraint_ok_dense`（dense qres）与 `constraint_ok_final`（最终 KS
     输出 Mi−target 的最大值，按约束分量）双指标；注意此前二者相差
     ~3 倍（1e-4 vs 3e-5），必须分开记录；
  5. 磁漂移局部化：从全胞净磁矩改为按原子的局部投影/onsite 或分区间
     积分（至少输出 per-atom 近似），避免 AFM 净磁矩抵消掩盖局部漂移。
- 日志字段固定为可解析格式，例如：
  `[dassp-resid] iter=... drho=... charge=... mx=... my=... mz=...
  normal=... tangent=... dmr_rho=... qres=... mi_err_max=...`
- 产出 `tools/parse_dassp_resid.py`（或等价脚本）和一次 27/28/26
  默认 + Pulay 的对比表。
- **判定规则**：
  - 若 `drho` 平台主要落在 `normal` 或 `dmr_rho_consistency` 与 drho 同量级
    → 优先走 M2 的约束/投影/DMK 分支；
  - 若主要在磁化切向且 charge 较小 → 优先走自适应阻尼 + 磁预条件分支；
  - 若 `dmr_rho_consistency` 与 drho 同量级且无法由算法解释 → 先按数据流
    bug 处理，暂停新算法投入。

### M0.3 E3 OMP 非确定性隔离（1 天）
**目标**：解释 28_XY OMP=4 轮次之间 ETOT ~1e-3 eV、而 OMP=1 差 ~1e-4 eV
的来源，确定效率/正确性协议。

**实验矩阵**（28_XY，固定同一 INPUT/初始条件，重复 5 次）：
| 配置 | OMP_NUM_THREADS | OPENBLAS_NUM_THREADS | 目的 |
|---|---:|---:|---|
| C1 | 1 | 1 | 基准确定性 |
| C2 | 4 | 1 | 分离 OpenMP 调度/ELPA 线程 |
| C3 | 4 | 4 | 当前效率配置 |
| C4 | 4 | 1 + 若可配置 ELPA 线程=1 | 分离 BLAS 归约 vs ELPA 本征 |

- 指标：末步 ETOT、Mi、drho 轨迹（逐外步）标准差、首次偏差外步；
- 产出：非确定性来源结论；若 ELPA 简并子空间旋转主导，规则升级为
  “含简并/未收敛算例一律 OMP=1 做正确性，OMP=4 只做量级与重复方差”；
- 固化 OMP=1 黄金回归脚本与 OMP=4 方差记录模板。

### M0.4 E4 27_Z 收敛点变分稳定性检验（1 天）
**目标**：确认 60 步联合收敛配置是真极小还是近驻定不稳定态。

- 对 OMP=1 最佳配置（`Pulay alpha=0.2 ndim=16 Kerker=0 safeguard=0`）
  的收敛密度/波函数：
  1. 从返回轨道/密度用强阻尼/直接最小化式重启（不改变物理目标），
     记录能量下降；若下降 >10 倍判据阈值（按 Sotoudeh 建议定义）标记
     假收敛；
  2. 微扰初值/原子位置 ±1% 打破对称，观察是否落入不同分支或出现发散；
  3. 复核最终 Mi−target、qres、lambda 稳定性。
- 产出：27_Z 锚点有效性结论；若失败，必须立即加入多解/分支管理（记录
  初值/分支/能量），并重定所有以 27 为参照的对比。

### M0.5 测试底座与最小单元/集成回归（1 天）
- 固化脚本：
  - `run_dassp_standard.sh`：27/28/26 × BFGS/DASSP × 指定 env；
  - `run_dassp_mode_scan.sh`：off/damped/pulay/periodic/split/lowrank；
  - 解析脚本输出统一 CSV：`case,method,mode,wall,iters,drho_min,last,
    qres_max,cons_ok,dens_ok,conv,etot,mi_err`。
- 新增单元/集成测试：
  - `chgmixing` 自定义模式：off/damped/Pulay/Kerker/safeguard/fallback
    分支（可 mock 小 Charge 或独立函数测试）；
  - 联合门控：构造 `density_ok=1,constraint_ok=0` 断言不置 converged；
  - `tools/dassp_solver_test` 重跑并记录结果。
- 交付：可复现测试包 + 基线 CSV + 构建/测试记录。

**M0 验收**：
- E1 给出 28/26 平台主导项的初步归因（法向/切向/DMR 一致性至少一项有量化结论）；
- E3 给出线程协议；E4 给出 27_Z 锚点通过/否决；
- 上述测试脚本可在干净目录复现 27_Z OMP1 收敛和 28/26 平台。

## 2. M1：可达控制组 + 内层全局化（1–2 周）

### M1.1 E2 可达收敛控制组构造（3–5 天）
**目标**：在 28/26 上找到 legacy 与 DASSP 都能联合收敛的参数点，解决
“追 1e-6 但无约束 legacy 也到不了”的验收问题。

**参数矩阵**（每算例 OMP=1 优先，效率点再 OMP=4 重复）：
- `smearing_sigma ∈ {0.01, 0.02, 0.03, 0.05}`；
- k 网格 ∈ {2×2×2, 3×3×3, 4×4×4}（需生成对应 KPT，注意资源与 k 点对称）；
- `scf_thr ∈ {1e-6, 5e-6, 1e-5}`；
- 对比：legacy BFGS（broyden/pulay 各一点）与 DASSP 默认/Pulay；
- 记录：drho 轨迹、收敛步数、wall、ETOT/Mi、约束误差、线程配置。

**判据/输出**：
- 产出至少一个“双方联合收敛”的控制点（若 1e-6 在所有合理参数下不可达，
  则写入结论并改用相对判据：DASSP drho ≤ legacy 同参数最好值，或绝对放宽
  阈值；同时明确记录 ETOT 只可在同一参数组内比较）；
- 形成 `control_matrix.csv` 和后续算法对比的唯一基准。

### M1.2 内层 dense-λ 全局化（3–4 天）
**目标**：消除 smear 1e-4 中 21/79 外步 qres 瞬态失败（max 0.517）。

**实现**：
1. **Levenberg/trust-region**：
   - 当前 `GramSolve`/Broyden Newton 在线搜索失败/系数病态时，改用
     Levenberg 阻尼 `(J^T J + μ I)δ = J^T(-res)`（或 `J+μI`），μ 自适应；
   - 失败步回退上一次 accepted λ（warm start），不允许输出不可行 qres
     覆盖外层；
   - 记录 `[dassp-dense]` 的 μ、步长、失败原因、最终 accepted qres。
2. **解析 χ₀（第二阶段）**：
   - 在固定-H 内层用一阶微扰 W-VV 公式计算 `∂Q/∂λ`，
     替换首次有限差分（注意：仅固定-H 内环使用，外环自洽曲率不能用）；
   - 与现有跨外层 J cache 结合，验证算例 27/28/26 + smear。
3. 判据：
   - smear 1e-4 的 qres 瞬态失败外步数从 21 降到 <3 或不影响最终
     收敛；约束精度声明完整；
   - 27/28/26 的约束 `qres<sc_thr` 与 ETOT/Mi 不回归；
   - 量化额外成本（dense 内层时间占比）。

### M1.3 三信号平台/振荡检测与自动 fallback（2–3 天）
- 实现三信号检测（A9 重设计）：
  1. 滑窗 `log(drho)` 斜率（平台→斜率≈0 持续 W 步）；
  2. AA/Pulay 优化增益 θ_k（QR/Powell 系数可得，θ→1 表示历史无信息）；
  3. drho 序列滞后自相关/周期峰（极限环）。
- 触发动作：调用已验证的 `forced fallback` 通道切回 default/legacy；
  记录 `[dassp-mix] plateau/oscillation fallback`（信号值、iter、drho）。
- 验收：
  - 在 28/26 平台与主观测振荡上能触发；正常收敛 27_Z OMP1 不误触发；
  - forced fallback 后行为与已有记录一致（不破坏后续输出/ETOT）。

**M1 验收**：有合法控制组；smear qres 瞬态失败受控；自动平台检测可在
真实平台算例触发且不误杀 27_Z 收敛路径。

## 3. M2：约束感知/鲁棒外层（2–4 周，按 E1 分支）

### 3.1 决策门（M0 E1 后确定）
- **分支 A（法向污染 / DMR-rho 不一致主导）**：优先 A2 正规版。
- **分支 B（磁化切向软模主导）**：优先 A3 自适应线搜索 + 磁预条件。
- 分支 C（若 E1 显示输入不可达/平台为底层网格噪声）：先按 E2 控制组和
  验收判据修正目标，不应继续优化混合器追不可达阈值。
- 无论哪支，Periodic Pulay 正规版作为低成本并行备选（见 3.3）。

### 3.2 分支 A：DMK-space Pulay/Anderson + 约束投影（正规版）
前置基础设施（必须先做，避免 DMK damped 式假失败）：
1. **补齐 DMR/DMK 混合基础设施**：
   - DASSP nspin4 下正确初始化 `mixing_dmr` 所需元数据（当前
     `chgmixing_ks_lcao` 被跳过）；
   - 明确 `DMK -> DMR -> rho` 的同步顺序：混合 DMK 后 `cal_DMR`、
     `dm2rho`、rhog 同步；下一外步 `save_rho_before_sum_band` 在混合后执行；
   - 保证 DMK 的 k-weight/转置/Hermitian 约定与 DASSP final write 一致。
2. **多割线 + 预条件 + 投影**：
   - 对 DMK（或约束切向 DMR 坐标）实现 Pulay/Anderson，历史 ndim 8–16、
     α=0.2 初值，复用 rho-Pulay 的 Gram 正则化/系数上限/重启逻辑；
   - 混合后调用 DASSP dense 约束投影（或由 `W_a` 显式切向投影）恢复
     `Q=t`；输出双指标 qres + final Mi−target；
   - 电荷与磁通道的预条件分开：先测试 Kerker charge；磁通道用约束子空间
     投影/预条件，不直接套普通 Kerker。
3. **实验与验收**：
   - 在 M1 控制组（至少 28/26 一个）比较：rho-Pulay vs DMK-Pulay，
     drho 轨迹/磁漂移/mi_err/ETOT/成本；
   - 目标：drho 稳定低于 legacy 同参数最好值一个量级，或明确证明 DMK/rho
     线性化后无额外收益并记录负结果；
   - 任何未收敛/发散必须记录失败类型与 λ 轨迹，不只看 ETOT。

### 3.3 分支 B：自适应阻尼线搜索 + 磁化通道预条件
1. **Herbst–Levitt 类线搜索**：
   - 由当前外步试探密度/能量免费构造二次模型（LCAO 下从 DMR/rho 能量
     展开；先在小算例验证模型系数）；
   - 接受准则：能量下降或预条件残差下降；步长 α 动态（下限/上限），
     拒绝则回溯但不轻易清 Pulay 历史；
   - 与 Pulay/Kerker 组合，攻击 α 敏感（0.1/0.2/0.4/0.6/1.0 曲线）与
     OMP 路径敏感问题；
   - 验收：27/28/26 与 smear 上减少手动 α 调参依赖；不破坏 27_Z 收敛。
2. **磁化通道专用预条件**：
   - 先评估 `χ₀^diag`（Stoner/LDOS 类）在原胞周期铁磁模式上的可行性，
     明确标注 AFM/非共线是盲区；
   - 更现实的实现：用 DASSP 内层 dense `∂Q/∂λ` 构造约束子空间内的磁化
     预条件块，与 A6/M3 的响应映射共享数据结构；
   - 验收：26_XYZ（疑似磁软模主导）drho 平台是否下降；无证据则不默认启用。

### 3.4 并行小成本：Periodic Pulay 正规重试
- 严格按文献调度重写：
  - 线性步不写入 Pulay 历史（或使用独立历史），周期步才用完整历史外推；
  - alpha=0.2 量级，线性步后加约束重投影或收紧内层 `sc_thr`；
  - 记录方差（多次 OMP=4）与 qres 保持。
- 验收：正规版在 28/26 平台是否比连续 Pulay 更低方差/更稳；若仍差，
  记录负结果并降级。

**M2 验收**：
- 分支 A/B 各自在控制组上达到既定 drho/约束/成本判据，或给出机制闭环的
  否定证据（例如证明平台为输入极限/底层噪声）；
- 所有方案保持默认路径不变，新增模式可 INPUT 化/至少完整 env 文档化。

## 4. M3：响应映射、切向预条件与 Gonze/KKT（1–2 月）

### M3.1 R_xλ 最小映射与 Schur 预条件
1. 暴露 DASSP 内层响应数据：
   - 在 `SpinConstrain`/outer state 暴露 tilde `D`、`Linv`、`W_a` 以及
     `∂Q/∂λ`/J cache；
   - 计算约束残差对少量外层密度/DMR 方向的响应 `R_xλ δx`：
     可用有限差分（少量方向）或一阶微扰公式；先不做完整矩阵。
2. LRDMA 式低秩累积：
   - 外层残差方向 + Gâteaux 响应 → 低秩 J 近似；
   - 复用现有 `dassp_dense_J_cache_` 的线性度/残差检测重置机制；
   - 在 27_Z（已知可收敛）验证预条件后谱/κ 估计下降、迭代数不增；
   - 再上 28/26 控制组看 drho 平台是否松动；若 27 都不降 κ，先查映射/
     实现而非归因算法。
3. Schur 补原型：
   - `S = R_xx - R_xλ R_λλ^{-1} R_λx` 的低秩/块近似；
   - 先做 Jacobian-free/小体系验证，再接入外层 Pulay/AA；
   - 完整 `(ρ,λ)` KKT 拟牛顿作为研究级（原 P3），在 R_xλ 数据流打通前不启动。

### M3.2 Gonze LCAO 残差分解推导与原型
- 在势/权函数或 DMR 表示中推导 LCAO 版残差正交分解：
  - 约束方向 `span{w_a}` 与正交补空间分离；
  - 多约束用交叉矩阵 `W_IJ` 正确处理；λ 每步闭式/投影更新；
  - 注意 PBE 非共线已有失败反例，必须带 M2 safeguard/控制组；
- 先在小体系/固定密度验证分解正确性，再作为外层混合残差定义替换 rho
  空间 split_pulay（当前已证伪）。

### M3.3 验收与风险管理
- 验收：
  - 27_Z 上 R_xλ/预条件 κ 估计下降且步数不增；
  - 28/26 控制组上至少一个 drho 平台下降证据；
  - Gonze 分解原型与现有 Pulay 在可收敛控制组上对照；
- 风险控制：
  - 每个新算法都保留 env 开关、失败回退和默认路径回归；
  - 所有结果用 OMP=1 正确性 + OMP=4 重复方差 + 未收敛 ETOT 不作优劣；
  - 理论（projected Anderson 收敛证明）与工程分离，不把研究推断当保证。

## 5. 近期（本周）立即执行清单

按依赖顺序，M0 具体任务可直接开始：

1. **M0.1** 保存 `git status`/`git diff --stat`、拆 checkpoint（提交前确认）；
2. **M0.2** 实现 `[dassp-resid]` 分量/法向切向/DMR-rho/Mi-qres 双指标，
   跑 27/28/26 默认与 Pulay，输出归因表；
3. **M0.3** 跑 28_XY OMP/OpenBLAS/ELPA 线程矩阵 5 次，固化非确定性结论；
4. **M0.4** 27_Z 收敛点变分探针 + ±1% 微扰重启，判定锚点；
5. **M0.5** 固化测试脚本/CSV 解析、补最小单元/集成测试、重跑
   `tools/dassp_solver_test`；
6. 每日/每任务更新 `deltap-development-log.md` 与本阶段记录；M0 结束开
   E1/E3/E4 评审会，按 E1 结果启动 M1/M2 分支。
