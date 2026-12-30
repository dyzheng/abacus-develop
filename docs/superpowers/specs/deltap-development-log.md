# DeltaP Development Log

> **Compressed state index for long-context development.**

---

## Key Techniques & Conclusions (anti-repetition)

1. **HK correction sign**: `F = -(i/2)*w_eff*SC` not `+(i/2)`. Negative drives gamma toward more negative target. **Do not flip.**

2. **SMO + Löwdin**: `S^{-1/2}·S·S^{-1/2} = I` confirms S^{-1/2} numerically perfect. Do not remove Löwdin — raw weights amplify gamma noise 100×.

3. **Wilson loop unitary projection**: Newton-Schulz iteration (deterministic) with SVD fallback. Scaling MUST use `1/sqrt(frob2)` (not `1/sqrt(frob2/n_dim)`) to guarantee ‖X‖₂ ≤ 1 < √3 convergence.

4. **Eigenvalue matching**: Hungarian global optimal (Kuhn-Munkres O(n³)) replaces greedy nearest-neighbor. Deterministic even with near-degenerate eigenphases.

5. **Branch spacing**: Per-atom branch jump = ±2π·w_In (per-band weight), NOT uniform 2π·scale.

6. **Zeta rescaling**: Reference should be Σγ_unwrapped (branch-free), NOT arg(det W) (bounded to (-π,π]).

7. **Gauge anchor switch**: phase_corrections_ must be applied retroactively to all previous gauge_phase_[jj][n].

8. **BFGS class**: Actually implements Fletcher-Reeves CG, not BFGS. Renamed to FletcherReevesCG.

9. **SMO overlap**: max_asym=6.7e-17 → symmetric to machine precision. D_I conj convention harmless (double-conj in gauge fixing cancels).

10. **unkOverlap_lcao bottleneck**: `berryphase_overlap` takes ~30s per k-pair. Not in modified code. Blocks SCF integration test.

11. **非正交基算符记账必须走全迹**：H_HK 期望在非正交基下是 T·Π 全迹而非对角
    T_pp 迹（h2o1 差 18%）；T2 修正后 E'(λ) 斜率 224 → −13.3 → −0.013 eV/Ry
    （三数量级压平、±0.001 八位对称、λ² 抛物、变分下界恢复）。
12. **target-aware 分支选择的 γ 报告是靶点跟随的**，不能作为任何收敛判据或 FD
    可观测量；operator 模式下 γ 只做外循环读数，且必须连续性锚定（branch.dat
    缺失时 Stage-B 回退 target-aware = 自证循环，T4a/T3' 两案同款）。
13. **力一致性是记账性质，残差大小是 λ*(R) 路径性质**：escon=−λΓ 恒等式与驱动
    信号无关（一行定理成立），但 FD 残差 ∝ λ*² 且 λ* 依赖驱动信号——弱耦合
    驱动（γ：dγ/dλ≈−0.3）强制 λ* 大 → 泄漏大；强耦合驱动（Γ：dΓ/dλ≈−4.2）
    保持 λ*~1e-3。驻点 FD 选驱动可观测量的标准 = 耦合强度，不是"直测直钉"。
14. **锚定三形态 + 冻结纪律（T-7'/T-7''，2026-08-13）**——"分支移位只在
    建立物理参考的时刻评估一次；任何响应测量期间（内循环 trial、FD 位移、
    secant 步）shift 必须冻结"：
    | 锚定方式 | 失败形态 | 出处 |
    |---|---|---|
    | target-aware | 读数钉在靶点上 → 假收敛 | T4a |
    | 连续性锚（跨测量重评估） | 读数钉在前值上 → 吞掉 <半量子的物理响应 | T-7'（内循环 trial） |
    | 冻结 shift | 正确：raw 平滑移动、report 跟随 | T-1 / T-7'' 入口冻结 |
    T-4a 与 T-7' 是同一规则的两处违反；T-7'' 验证入口冻结后 report=raw
    精确跟随（shift0=0，检查点 1/2 全过）。
15. **γ-drive 冻密度内循环不可行——响应为负且符号跨几何不稳定（T-7''，
    2026-08-13）**：解锚后内循环残差 = 真实靶点差，但冻密度 dγ_O/dλ_O
    = −1.28 rad/Ry（负，两臂 trial-0 孤立测量一致），且非对角耦合≈对角
    （λ_O1 驱动同时推开 H 的 γ）——scalar-CG 翻号、对角 Jacobian 2-循环
    极限环，结构性不可收敛。SCF 级响应本几何 −0.62、T-18 几何 +0.059：
    符号不稳定。T-6' 开放问题（测量通道 vs 算符控制权限）裁定为**算符
    控制权限问题**；γ-hold 若要成立须改自洽驱动（iter_finish 每密度
    重驱动），生产路径维持 proxy 驱动。
16. **算符力通道与 μ 通道的隐含场不必一致（F-2b，2026-08-13）**：链接算符
    （H_HK）是合格*极化算符*（μ/能量通道已闭合），但其*力通道*（B 项
    −λ∂Γ^HK/∂R）不是真实场力——实测力/μ 隐含场杠杆比 **17.7×（hk）/
    15.7×（proxy）**；**移除 H_HR 后总力变化 ≤0.6%**，力失配是 H_HK 内禀
    而非 τ·P̂ 代理的"荷错位"（F-2 归因证伪）。正确场算符要求 L_F=L_μ；
    力级 EFC 修正量 = λ·(L_μ·Z*−L_F)（Z* 取 efield 通道实测）。
17. **T3 与 F-2b 双命题并存（评审 2026-08-13 定稿）**："B 项 = E_HK(R) 的
    内部精确梯度"（T3，记账自洽）与"E_HK(R) 的 R 依赖不服从 −E·P 场物理"
    （F-2b，力/极化 Maxwell 失配 17.7×）是两个不同命题，都成立。物理本质：
    H_HK 能量的 R 依赖走极化通道（∂γ/∂R=Born 电荷）+ 基组几何通道
    （S_dk/SMO 投影位置导数）双通道，真实场力只允许前者——**"有力无极化"**。
    Ô_θ/EFC 的算符期望即 γ，其 R 导数构造上纯极化通道（Maxwell 一致性白来）
    → EFC 是场模式力/应力的唯一第一性解法。应力版同族（压电 Maxwell：
    ∂σ/∂λ vs ∂P/∂ε）是 F-8 验收判据，不是可选项。
18. **分布式算符修正的本地块必须走 GEMM，观测可走 Allreduce（F-6，2026-08-13）**：
    LCAO 2D 块循环下，H 的本地块 (nrow×ncol) 的行/列是不同轨道集合
    （`nrow==ncol` 只保证尺寸巧合，不保证索引语义）——任何"用本地行当列
    索引"的算符修正（H_sym、H_ow）在 MPI 下都是错的。修正矩阵本地块的正确
    求法是分布式 GEMM（`H_sym = 0.5·(F·C_L† + C_L·F†)`，pzgemm 'T'+预共轭）；
    全局标量观测（Γ^HK = Tr[ρ·H_sym] 的 T·Π 迹）则只需"本地行×本地带部分和
    + 均匀计数 Allreduce"（A' 族）。同一函数的两条路径可以共存：串行分支
    逐字节保留（硬约束），MPI 分支走 GEMM。默认参数陷阱：`deltap_observable`
    默认 operator——"legacy gamma 模式"测试可能实际走 Γ 路径，验收设计必须
    先核对默认值。
19. **跨进程列的带对必须行组 gather，A' 本地带归约在 dim1>1 下不完整；
    Allgatherv 搬 complex 计数要 ×2（2026-08-13，Q2/3.2）**：带空间矩阵
    （T/Π/U）的"本地行×本地带部分和 + 全 comm Allreduce"只在每个带对都落在
    某个 rank 的本地带集内时才完整——进程列把带集切成不相交块后，跨列带对
    无人填充（F-6 的 A' 诊断即此；h2o 系 14 带 / 2 列网格下旧代码只差 ~1e-3
    小项，F_HK 留 ~1e-5 痕迹）。正确做法：行组（同 coord[0]）内 Allgatherv
    全带列 → 本地行×全带对循环 → 一行组贡献一次（coord[1]!=0 清空）→ 单次
    Allreduce。**配套陷阱**：gather 用 MPI_DOUBLE 搬运 complex<double>，
    发送/接收计数必须是 `2·nrow·ncol_b`——按复数元素数填会每 rank 只发一半，
    缓冲区列间交叠+后半零（h2o_asym Γ^HK 6.671→5.180，22% 偏差；h2o1 恰好
    占据带全在进程列 0 的干净区而不触发）。F_HK 力 MPI（compute_hk_force）
    与守卫收窄（非方本地块 nproc==1 外合法）同轮落地；h2o1/h2o_asym 4-rank
    与 2-rank 的 Γ/γ/λ/F_HK vs 串行逐位一致，co（NBANDS=15）4-rank F_HK 与
    串行一致，mpi_smoke 4/4。F-6 文档"h2o1/h2o_asym=529 轨道/265×264"系笔误
    ——实为 23 轨道，2×2 网格下本地块 12×12/12×11/11×12/11×11。

---

## 流程教训（2026-08-04 复盘锐评，来自提交记录的事实）

> 背景：力代码 07-09 提交，首次 FD 验证 08-02 才做（隔 3 周），当天暴露
> B-6（τ 单位 16 倍）与 B-7（H_HK 力缺失）。以下为流程约束，后续开发必须遵守：

1. **最便宜的判决性实验最先跑**。1 小时的单分子 FD 优先于 1 周的测试基建。
   反例：FD 脚本 07-29 建好（e629523a6/5d7b9867b），08-02 才首跑。
2. **物理未验证的子系统不做保真重构**。反例：R1-R5 对 τ 单位错 16 倍的对象做
   逐字节保真，锚点在 B-6 修复后全部返工（1b2625fdd 重建）。验证物理 → 再重构。
3. **"跑通/不崩/逐字节一致"不算验证**。每个 PASS 必须注明独立参照物
   （FD / 实验值 / 解析解）。六周内唯一与独立参照物对比的验证
   （H2O 偶极 1.838 vs 1.855 D）恰好是最有说服力的结果。
4. **验收用例必须包含"恰好会失败"的设计**：奇数 NBANDS、非对称分子、
   非整除进程网格。反例：MPI 四轮修复（07-28 五连补丁 → 590ff7861 → T1/T3 →
   D1-D6 → D_I 混带）每轮都用恰好不暴露问题的用例验收（BN NBANDS 整除、
   Σγ 巧合守恒），四轮都漏。
5. **"声明不支持"不是修复的替代品**。07-29 文档写下"relax/MD 无效"后，
   修复优先级反而被压低两周。写 limitation 的同时必须挂 TODO 和 owner。
6. **单体系/单方向证据不作数**。力的全部 FD 证据曾长期只有 h2o1 的 O1-z；
   x/y 的 PASS 多为对称性零力。最少三体系：1 非对称分子 + 1 对称分子 + 1 固体。

---

## Active Bugs

| ID | Bug | Status |
|----|-----|--------|
| C-01~C-20 | 07-29 评审新发现（dp_escon rank0、力不自洽、PW λ 混淆、gdir≠3 错配、MPI 越界、PW 过冲、分支晶格口径等） | **Open — 见 `2026-07-29-deltap-risk-assessment-review.md` §3/§4** |
| C-21 | LCAO `deltap_init` 三个 raw `new` 无 delete（每次运行泄漏 DeltaP/unkOverlap_lcao/cal_r_overlap_R） | **Fixed (R1 07-31：改 unique_ptr + 前向声明)** |
| C-22 | `deltap_constraint_lambda_` 回退路径维度错（应为 m 却 assign nat，约束矩阵加载失败时触发） | **Fixed (R2 08-01：状态机 `lambda_cstr` 按矩阵模式 m 维初始化，连带修复)** |
| C-23 | target/约束矩阵每 MPI rank 各自读文件，无 rank0 读 + Bcast 收敛路径 | **Fixed (R4 08-01：`DeltapScfSolver::init` rank0 解析 + `Parallel_Common` Bcast；尺寸不匹配改 WARNING_QUIT)** |
| C-24 | PW 死代码：`run_deltap_lambda_loop` no-op、`s_hamilt`/`set_deltap_pw_hamilt`、`inner_nmax>0` 死分支、`compute_per_atom_gamma_from_becp` | **Fixed (R1 07-31：全部删除；SCF 周期重置改名 `reset_deltap_pw_scf_cycle` 保留)** |
| C-25 | `deltap_solver.h` 全仓库 0 引用；`deltap_common.h` 4 函数仅 1 个被用 | **Fixed (R1 07-31：删文件 + 删 3 个未用函数)** |
| C-26 | real 实例每 SCF 迭代重复 WARNING；`iter_finish` DeltaP 块 ~140 行职责混杂 | **Partial（R2 08-01：块已缩至 22 行，状态机接管；WARNING 收口留 R4）** |
| C-27 | PW 无 target 时 `targets[iat]` 对空 vector 越界读（UB，实际按 0 约束 γ→0） | **Fixed (R3 08-01：`deltap_init` 显式把空 target 填 0 向量，行为不变)** |
| C-28 | PW 无 MPI λ 同步 + 打印无 rank 守卫（S-09：多 rank 时 λ/escon 不一致、重复输出） | **Fixed (R4 08-01：backend `sync_lambda` Bcast + `s_lambda` 全 rank 刷新；init/report 打印 rank0 守卫)** |
| B16 | Branch unwrapping inconsistent across λ | Fixed (P0 Hungarian matching)（注：match 文件 MPI 写竞争 C-10 削弱其跨 run 可靠性） |
| C-29 | **约束 LCAO 堆破坏**（范围已于 2026-09-14 扩展）：MgO δ=−2.0 e 在外步 56 约束 SCF 于 `scf_nmax=800` 内不收敛后，四 rank 报 `corrupted size vs. prev_size` / `free(): invalid next size` 并 abort，信号处理器打印后不退 → 进程空转挂死。父提交二进制 `ee7ac0b4c` 逐位复现 ⇒ 预存在，与 on-site 仪器无关 | **Fixed（2026-09-14 定位 + 修复，工作区待提交）**：根因 = `ModuleIO::read_rhog`（`rhog_io.cpp:166`）缺 `ig < 0` 守卫——当重启文件是用**更大的平面波基组**写的，文件里"在 FFT 盒内、但在当前球外"的平面波映射为 `fftixyz2ig == -1`，`rhog[is][-1]` 把 16 字节写进 malloc chunk 头 ⇒ 直到收尾 `Charge::destroy` 释放相邻数组才报 `free(): invalid next size` / `corrupted size vs. prev_size`。ASAN 首报仅 2.6 s（`WRITE of size 16 at 16 bytes before` a 125904-byte region，栈顶 `read_rhog`）；**关掉 `constraint` 同样复现 ⇒ 与约束框架无关**，此前"MgO/约束专属"只是跨基组热启动的巧合。修复 = `if (ig < 0) continue;` + 哨兵回归单测；详见 `2026-09-14-c29-localization.md` |

## Closed Bugs

| ID | Bug | Fix | Round |
|----|-----|-----|-------|
| B14 | k-string indices out of range | symmetry=-1 workaround | R-1 |
| B15 | Wilson loop eigenvalues collapse | SVD U·V† → NS projection | R-1 |
| B17 | n_dim=4 too small | mitigated by SVD/NS | R-1 |
| C2 | Zeta rescaling wrong reference | γ_unw_sum / γ_raw_sum | R-2 |
| H3 | Branch selection wrong spacing | per-band w_In spacing | R-2 |
| H4 | phase_corrections_ never applied | retroactive loop on anchor switch | R-2 |
| H1 | SMO overlap asymmetry | verified max_asym=6.7e-17 | R-3 |
| H2 | D_I conj convention suspect | verified harmless (double-conj cancels) | R-3 |
| M5 | Wrong S^{-1/2} diagnostic checks | replaced with correct identity | R-3 |
| C3 | psi-lambda inconsistency | downgraded to Medium | R-0 |
| H5 | fmod loses accumulated phase | downgraded to Low | R-0 |
| C-30 | INNER 调度 settle 反弹分支只 `settle_armed_=false; ++settle_fail_`，**未把 `status_` 从 `CONVERGED` 撤回** → 判决已撤、run 继续跑，但对外仍报 CONVERGED（判决/状态不一致的静默错误面） | Fixed (2026-09-14：Branch S2 增 `status_=MuStatus::RUNNING`；由 `loop::InnerSettleCheck` 红灯暴露) | 双迭代 Q0 |
| Z01 | unkOverlap_lcao 性能瓶颈 | 07-20 快速 O_kpair 路径上线（~30000×），07-29 核实 | R-6 |

---

## File Map

| File | Purpose | Last modified |
|------|---------|---------------|
| `deltap_wannier.cpp` | Wilson loop + NS + Hungarian + HK correction | 2026-07-13 |
| `deltap_gauge.cpp` | Gauge fixing + H4 anchor correction | 2026-07-13 |
| `deltap_overlap.cpp` | SMO overlap S^{-1/2} computation | 2026-07-09 |
| `deltap.h` | DeltaP class, FletcherReevesCG, branch state | 2026-07-13 |
| `deltap_lcao.cpp` | DeltaPOperator (HR + HK) | 2026-07-09 |
| `esolver_ks_lcao.cpp` | Inner loop + iter_finish（R2 已瘦身为接线层：init + backend 绑定） | 2026-08-01 |
| `bfgs.h` | FletcherReevesCG optimizer | 2026-07-13 |
| `deltap_common.h` | 纯函数库（R2 起 6 个函数全部被 DeltapScfSolver 使用） | 2026-08-01 |
| `deltap_solver.h` | deprecated 死文件，全仓库 0 引用，计划删除 | 2026-07-31 |
| `deltap_pw.cpp` | PW 数值 + 状态机实例（R3 起：7 全局 → 2 算子状态 + DeltapScfSolver 实例 + PW backend） | 2026-08-01 |
| `esolver_ks_pw.cpp` | PW esolver 接线；allocation 力在 `cal_force()` 前构造 `rho_c` 与完整目标导数，仅保留 `bndpar > 1` 守卫 | 2026-10-27 |
| `deltap_scf.h/.cpp`（新增） | DeltapScfSolver 状态机（basis-independent 控制流，LCAO + PW 均已接入；含 unwrap_branch_2pi / gamma_report） | 2026-08-01 |
| `source_esolver/test/deltap_common_test.cpp`（新增） | deltap_common 纯函数单测（10 用例） | 2026-08-01 |
| `source/source_estate/module_constraint/`（M1–M8） | 统一实空间权重约束框架（权重网格/读数/注入/秒差求解/记账/力/总控） | 2026-09-14 |
| `constraint_loop.cpp` | M8 总控状态机 + 双迭代调度 + allocation 冻结网格力/目标导数叠加 | 2026-10-27 |
| `source_estate/module_constraint/{alloc_linalg,alloc_pw}.{h,cpp}` | PW allocation 复数 Hermitian overlap、rank-truncated `S^{-1/2}` 及其 Fréchet 导数 | 2026-10-27 |
| `source_pw/module_pwdft/{onsite_proj_tools,op_pw_alloc}.{h,cpp}` | projector 几何导数 custom GEMM、PW allocation 目标力、跨 k-pool 互补密度 | 2026-10-27 |
| `constraint_io.{h,cpp}` | M7 配置 + 语义守卫（含 `constraint_mu_schedule`/`inner_thr`/`inner_nmax` 三条新守卫） | 2026-09-14 |
| `esolver_ks_pw.cpp` / `esolver_ks_lcao.cpp` | 约束钩子接线（`observe → set_scf_energy → [on_iteration+mix_reset] → on_scf_converged`） | 2026-09-14 |
| `source_io/module_chgpot/rhog_io.cpp` | 重启电荷读取（C-29 修复：补 `ig < 0` 守卫，防跨基组重启越界写） | 2026-09-14 |
| `source_io/test/read_rhog_test.cpp` | 新增 `ReadRhogTest.LargerBasisInFileDoesNotWriteBeforeBuffer`（C-29 哨兵回归） | 2026-09-14 |
| `source_io/test/read_input_ptest.cpp`、`source_io/test_serial/read_input_item_test.cpp` | 同步陈旧 `sc_scf_thr`/`sc_scf_thr_mode` 默认期望（`10`/`"immediate"`，测试卫生） | 2026-09-14 |
| `source_io/module_parameter/read_input_item_other.cpp`、`spin_constrain.h`、`esolver_ks_lcao.cpp` | spin-constrain **元数据/注释**默认值同步到结构体真值（`10`/`"immediate"`/`1e-3`，无逻辑改动） | 2026-09-14 |
| `tests/constraint_ct_dimer/`（新增） | III-1 电荷转移对（H₂O 二聚体 + CT 扫描 runner + 提取器 + 结果） | 2026-09-14 |

---

## Spec Index

| Date | Document | Key finding |
|------|----------|-------------|
| 2026-07-13 | `2026-07-13-deltap-progress-and-plan.md` | **总览: P0/P1 完成, P3 基本完成, SCF 测试受阻** |
| 2026-07-13 | `2026-07-13-deltap-risk-review-evaluation.md` | Rebuttal 评估: 共识 + 分歧 + 盲区 |
| 2026-07-13 | `2026-07-13-deltap-risk-review-rebuttal.md` | C1/C3 降级, B16 为实际阻滞 |
| 2026-07-13 | `2026-07-13-deltap-ppt-content-v2.json` | 领导层 PPT (13页) |
| 2026-07-13 | `2026-07-13-deltap-presentation-script.md` | 配套讲稿 (含知识点+领导提问) |
| 2026-07-13 | `2026-07-13-deltap-test-data.md` | 真实测试数据汇总 (7 表) |
| 2026-07-31 | `2026-07-31-deltap-esolver-refactor-design.md` | esolver 侧重构设计：死代码/重复实现/双状态机清理，DeltapScfSolver 方案，4 轮迁移 |
| 2026-08-01 | `2026-08-01-deltap-esolver-refactor-r2.md` | R2 实施：DeltapScfSolver 状态机上线，同步路径 A/B 逐字节全等，内循环冒烟通过 |
| 2026-08-01 | `2026-08-01-deltap-esolver-refactor-r3.md` | R3 实施：PW 接入同一状态机（7 全局 → 状态机实例），PW A/B 逐字节全等 + LCAO/内循环回归 |
| 2026-08-01 | `2026-08-01-deltap-esolver-refactor-r4.md` | R4 实施：MPI rank0+Bcast（C-23）、PW λ 同步/rank 守卫（S-09/C-28）、打印/WARNING 收口、deltap_common 单测 10 例 |
| 2026-09-11 | `2026-09-11-i1-mgo-charge-scan.md` | **I-1 MgO 宽电荷扫描（R4 判决）：线性区 ≥ ±0.8 e ≈ 2.7× H₂O，离子体系适用域论断成立；sum rule bulk 首证；μ*=−dE/dδ 恒等式 <0.8%；Mg³⁺ 化未熔断（计划预期被推翻）** |
| 2026-09-11 | `2026-09-11-ii1-feo-spin-scan.md` | **II-1 FeO 自旋约束：DFT+U+约束同开首测通过；δ=0 空操作逐位恒等；**根因 = 继承基线 `50_FeO` 的参考态是亚稳态（另一条 AFM 解低 0.612 eV）**；计划扫描窗口不成立；`step_max=0.05 Ry` 硬编码首步 + 无分支守卫 = 框架侧两条待修项** |
| 2026-09-11 | `2026-09-11-ii1b-baseline-triage-and-step-cap.md` | **II-1 续：S1T 分诊证明 Γ-only `50_FeO` 多解且 k 未收敛（模 4.0 冷启动直达低解；2×2×2 → ±1.48 μB / 低 2.1 eV；4×4×4 → ±3.10 μB / 再低 0.56 eV）；框架 `step_max`/`step_probe` INPUT 化落地（默认逐位不变 + 单测）；重锚定后仅 ±0.1 μB 可测，±0.3 处**固定 μ 双稳**；能量口径判定 E_tot = E[ρ]；仍缺在线分支守卫** |
| 2026-09-11 | `2026-09-11-online-branch-guard.md` | **在线能量分支守卫落地（`constraint_branch_tol`，默认 0=关）：能量判据 `E_tot<E_ref−tol` → 第四态 `MuStatus::BRANCH_FLIP` 熔断不静默；单测 12→18、4 发 sabotage 全恰中；H₂O 端到端无假触发（能升 +0.0087 Ry ≫ tol 1e-3）；FeO 换态点外步 2 即熔断（−0.643 eV），旧流程要到外步 6 才误报 CONVERGED** |
| 2026-09-11 | `2026-09-11-onsite-moment-audit.md` | **审计行 on-site 投影矩（DFT+U 迹差，无对角化，与 `atomic mag` 同量到 1e-8）：FeO δ=+0.1 μB 良态点 q 与 d 矩同向但仅 74% 幅值，与 II-1b 塌陷点反向脱钩合起来给出"同向跟随 → 反向脱钩"图景；单测 18→19 / 4→5，无 DFT+U 输出逐位不变；半径敏感性(4b)顺延** |
| 2026-09-11 | `2026-09-11-capability-boundary-decoupling.md` | **能力边界表补 L14（Becke 矩 ≠ on-site d 局域矩，附反向脱钩/74% 跟随两实测点）+ L15（在线分支守卫两条盲区：只抓能量向下换态、只在收敛点判）+ F9/F10 诊断项 + §5 适用域"自旋约束观测量缺口"** |
| 2026-09-10 | `2026-09-10-taskV1-spin-force-fd.md` | **V1 单自旋通道力 FD：G-V1 闭合（2026-09-14 补跑）**——LCAO 全 9 轴 PASS（max \|d\|=1.781e-4 = 判据 1/72）+ PW 冒烟 2 轴 PASS（O-z 3.1× / H1-x 107×，净力指纹无异常）；fixed-μ vs 重优化等价性在自旋通道成立（F_FD 差 2.35e-4 eV/Å，成本 1.9× 省）；前置归档修复（`RESDIR`）+ LCAO spin 载体入库 `62819bd46`，41 个证据文件；**成本更正**：dav_subspace 在本载体上约 1.2× 慢（'2–5×'未获实测），真杠杆 = LCAO 载体（全 18 腿 27m36s）** |
| 2026-09-14 | `2026-09-14-completed-tests-and-results-summary.md` | **已闭合测试与结果总览（阶段 B 立项 / merge-readiness 输入基线）：14 组测试逐条给判据+实测+证据；**已验收包络** = charge 约束（PW 9/9 + LCAO 双轴力 FD、力矩 54× 富余）、混合 charge+spin（μ 耦合 Δμ_c −0.004819 / Δμ_s −0.009206）、双迭代调度（μ* ≤0.17% / E_tot ≤8.5e-7 eV）、在线分支守卫、C-29、III-1；**三道闸门** = V1 自旋力 FD（1/9 轴）、II-1b 脱钩/4b 半径、V6 Au:Si；阶段 B 四类立项数据齐备；附 4 条流程纪律（归档/OMP/raw-E 口径/元数据=契约）** |
| 2026-09-15 | `2026-09-15-mixed-channel-force-fd.md` | **混合通道（charge+spin 同原子）力 FD，LCAO 全轴：进行中 6/9 轴**——已测 6 轴全 PASS（max \|d\|=1.554e-3 O-z / 8.3×；H1-z 8776×），base Σ 补偿前 = −0.0016 eV/Å ≈ 0（无 μw-Pulay 特征）；**协议限制**：`ABA_CONSTRAINT_FIXED_MU` 是标量 ⇒ v2 强制重优化 μ（每腿 16–27 min，全轴 ~3 h）；runner v2 多约束支持 + `SCF_NMAX`（入库 `1fd4fe35b`）；**本地停止，交接另一台机器续跑 3 轴（§5 交接清单）** |
| 2026-09-14 | `2026-09-14-summary-and-v1-review.md` | **评审：总览/V1 对账三项改动获批入库（`74eff461b`）；核实 V1 仅 O-z 1/9 轴、18 腿随 /tmp 丢失、base 跨二进制可复现；**更正评审链成本估计**——release 实测仅 1.14×（BLAS/FFT 厂商库与 -O0/-O3 无关），修订杠杆排序 LCAO 载体 > 求解器 > fixed-μ > 网格 > 构建类型；V1 补跑（fixed-μ + LCAO 全轴 + PW 冒烟）入近期队列** |
| 2026-09-14 | `2026-09-14-dual-iteration-inner-schedule.md` | **双迭代调度 Q0–Q4 全落地：`constraint_mu_schedule=outer|inner` + `inner_thr`(1e-3) + `inner_nmax`(20)；SCF 内 μ 更新 + `mix_reset` + settle 检查；单测 loop 19→25，sabotage 3 发恰中且 OUTER 回归三发全绿；OUTER 211 对照二进制逐位一致；**Q1–Q3 实测：μ* 差 ≤0.17% / E_tot 差 ≤8.5e-7 eV 全部命中，成本 211 +14% / 212 +4.8% / 213 −46% / MgO −75%，mixing 不复位则 2.2× 慢或不收敛（`mix_reset` 是刚需），settle 抓到 3 次假收敛；决策表入手册 §5.9**；顺带修 C-30、扩 C-29 范围（收敛后收尾路径）、记录 OMP 线程数导致算例不可复现** |
| 2026-09-14 | `2026-09-14-c29-localization.md` | **C-29 定位完成（**非**约束 bug）：`ModuleIO::read_rhog` 缺 `ig<0` 守卫——读取"更大平面波基组"写的 `-CHARGE-DENSITY.restart` 时，盒内/球外平面波映射为 −1，`rhog[is][-1]` 写坏 malloc chunk 头（ASAN 2.6 s 首报；关 constraint 同样复现）；收尾 `Charge::destroy` 只是**检测点**（写入发生在 run 开头的 `before_all_runners`）；修复 = `if (ig<0) continue;` + 哨兵回归单测 `ReadRhogTest.LargerBasisInFileDoesNotWriteBeforeBuffer`（拆守卫必红）** |
| 2026-09-14 | `2026-09-14-inner-thr-calibration.md` | **`constraint_inner_thr` 三档标定（212/213，补充 MgO）：门控是**纯成本旋钮**（三体系 μ* 散布 ≤0.34%、|ΔE_tot| ≤4.2e-7 eV）；成本效应**符号随体系翻转**——212 +4.8%→−9.5%、213 −46%→−47%（平）、MgO −75%→−72%→−66%（收紧变差）⇒ **默认保持 1e-3**，定位为逐体系旋钮；settle 检查在三档下都仍在触发，非松门控产物** |
| 2026-09-14 | `2026-09-14-moduleio-test-hygiene.md` | **MODULE_IO 测试卫生：3 个长期红灯目标（`sc_scf_thr=1e-3`/`"threshold"`）同步为结构体默认 `10`/`"immediate"`（`5735ea673` 遗留不同步）⇒ 3/3 转绿、`MODULE_IO|constraint` 56/56；零行为改动；发现未改的文档元数据同族漂移（`item.default_value` + `input-main.md`）** |
| 2026-09-14 | `2026-09-14-spinconstrain-metadata-sync.md` | **spin-constrain 元数据/注释同步：`sc_scf_thr` `1.0e-3`→`10`、`sc_scf_thr_mode` `threshold`→`immediate`（含描述默认标注与 `spin_constrain.h`/`esolver_ks_lcao.cpp` 注释，并顺带修正 `sc_drop_thr` `1.0e-2`→`1e-3`）；`--help` 实证前后对比、单测 56/56 不变；**生成文档链路待裁定**：`docs/parameters.yaml` 自 2026-05 起未重建，重建将首次公开 48 个参数（28 `deltap_*` + 12 `constraint_*`）** |
| 2026-09-14 | `2026-09-14-iii1-h2o-dimer-ct.md` | **III-1 电荷转移对首轮（H₂O 二聚体，SCF 级、零资源门槛）：双片段 charge 约束同 run 9/9 CONVERGED；`total_charge = nelec` 每点成立（~5.6e-16）、μ_acc = −μ_don 严格反对称（0）、δ=0 点为能量极小且 μ=0；能量恒等式 −dE/dδ ↔ (μ_acc−μ_don) 在 |δ|≥0.05 偏差 ≤2.34%；**强非线性/角色不对称：分支 κ −1.12 vs −0.30 Ry/e（≈3.7×）**；δ≈0 邻域恒等式偏差跳到 22.3% ⇒ 需加密扫描后再谈重组能；全扫 ~15 min** |
| 2026-09-11 | `2026-09-11-i1-mgo-farside-fuse-attempt.md` | **I-1 继续：Mg³⁺ 远侧熔断用例尝试 BLOCKED——δ=−2.0 e 在外步 55（q=10.2651 / μ=2.75 Ry）后约束 SCF 不收敛，非收敛收尾路径触发四 rank 堆破坏（`free(): invalid next size`）并挂死；父提交二进制逐位复现 ⇒ 预存在 bug C-29；κ 随位移变硬，约束先崩于 SCF 而非 μ 顶限 ⇒ 计划设想的顶限熔断在本体系不可达；设计文档 §1.4 写回 + S1 判据改判完成** |
| 2026-07-12 | `2026-07-12-deltap-risk-points-and-solutions.md` | 18 项风险点 + 解决方案 |
| 2026-07-12 | `2026-07-12-deltap-root-cause-analysis.md` | B14+B15 found+fixed |
| 2026-07-12 | `2026-07-12-deltap-algorithm-technical-review.md` | 完整算法推导 + 21 项风险 |
| 2026-07-10/11 | earlier specs | HK sign, parallel, B13, Löwdin |

---

## Next Steps (Priority)

> 2026-07-29 起以 `2026-07-29-deltap-risk-assessment-review.md` §9 的 P0/P1/P2 清单为准。以下旧条目保留备查。

**当前主线（统一实空间权重约束框架，2026-09-14）**：
  1. **已闭合**：C-29（定位 + 修复 + 哨兵回归，入库 `098091b4d`；非约束 bug）、双迭代调度
     Q0–Q4（入库 `afb97690d`/`a95014bd9`，决策表入用户手册 §5.9）、`inner_thr` 三档标定
     （入库 `39146832e`，默认保持 1e-3）、MODULE_IO 测试卫生（本轮，3 目标转绿）。
  2. **V1 补跑 ✅ 闭合（2026-09-14）**：LCAO 全轴 9/9 + PW 冒烟 2/2 PASS，G-V1 过闸门（归档修复 + LCAO spin 载体入库 `62819bd46`；证据 `tests/constraint_fd_force/results/`）。
     **下一项（力 FD 同族最后一环）：混合通道（charge+spin 同原子）力 FD** —— **进行中：LCAO 全轴 6/9 轴已 PASS（`2026-09-15-mixed-channel-force-fd.md`），本机停止、另一台机器续跑剩余 3 轴**；随后 PW 混合冒烟 2 轴 → 约束 relax 单步冒烟。
  3. **开放项**：4b 半径敏感性（待锚点）、II-1 重锚定（(a)+(c)）、**阶段 B 立项评审**
     （输入数据已齐：A6 μ 耦合表、47/15 步收敛数据、INNER 收益曲线与交叉点、
     inner_thr 标定结论）；FeO 双稳体系对照**维持暂缓**（用户批复）。
  4. **待裁定（文档面）**：① 是否重建 `docs/parameters.yaml` + `input-main.md`
     （会**首次公开 48 个参数**：28 `deltap_*` + 12 `constraint_*` + `sc_strategy`/
     `sc_acceleration_*` 等，属发布范围决定）；② 刷新手写指南
     `docs/advanced/scf/spin.md`（≥6 处陈旧行，含已删除的 `sc_scf_nmin` 与失效的
     `sc_lambda_strategy` 选项）。元数据/注释面**已完成**（`2026-09-14-spinconstrain-metadata-sync.md`）。
  5. 能力边界文档（`2026-08-13-deltap-capability-boundaries.md`）持续补条目。

0. **R0 esolver 重构（R1/R2/R3/R4 全部完成）** — 按 `2026-07-31-deltap-esolver-refactor-design.md` 4 轮迁移：~~R1 删死代码~~ → ~~R2 LCAO 抽 `DeltapScfSolver`~~ → ~~R3 PW 接入同一状态机~~ → ~~R4 MPI rank0+Bcast（C-23）、PW λ 同步（C-28）、打印/WARNING 收口、deltap_common 单测~~；设计文档状态已改"已实施"
1. ~~**Fix Z01**~~ — 07-20 快速 O_kpair 路径已上线（本文档此前状态滞后，07-29 核实）
2. **B16 diagnostics** — add runtime diagnostic output to verify Hungarian algorithm eliminates non-determinism
3. **Run regression** — SCF smoke test (λ=0 baseline, λ=0.05 constraint, 3-run determinism, inner loop)
4. **C1** — `compute_S_dk_link` for O(dk²) precision (deferred P3)（07-29 确认：函数已写但从未被调用，为死代码）
5. **BTO W90** — full Wannier90 validation (after Stage 3 passes)

---

## 2026-07-29 (round 2): 第二阶段修复 — C-05, C-11, C-02 Step1, C-07

### What was done
Executed TODO-1 through TODO-4 from the Phase-2 review/todo document:
- **C-05 + S-01**: Fixed gdir≠3 direction mismatch in compute_hk_correction.
  Added kstring_gdir_/kstring_string_ tracking members; on stale detection,
  rebuilds kstring_data_ (setup_kstring + compute_S_k/D_I + MPI Allreduce) for
  string 0 and input gdir.  gdir=3 single-string meshes incur no extra work.
- **C-11**: Unified branch shift lattice to per-band normalized amplitudes.
  Added current_zeta_scale tracking; Step-3 uses per-band normalized shifts ×
  zeta scale; all three global search locations (constraint matrix, total,
  per_atom) now use `current_zeta_scale * 2π·w_In(n,I) / Σ_i w_In(n,i)` from
  `w_In_first_string_` instead of the inconsistent per-atom normalization.
- **C-02 Step 1**: Force/stress corrections:
  1. lambda multiplied by tau_alpha (atomic fractional coordinate)
  2. Removed unjustified `force = force * 2.0`
  3. Fixed stress: integer r_vector → Cartesian coordinates via a1/a2/a3
  4. Added documentation header noting H_HK + dtau/dR terms not yet implemented
- **C-07**: compute_resta_z now skips with WARNING under MPI (2D block-cyclic
  indexing bug; function is experimental).

### Files modified
- `deltap.h`: +2 members (kstring_gdir_, kstring_string_)
- `deltap_wannier.cpp`: C-05 rebuild logic, C-11 lattice unification (3 sites),
  C-07 MPI guard
- `deltap_force_stress.hpp`: tau_alpha factor, removed ×2, Cartesian stress,
  limitations header

### Test plan (TODO-3b, deferred)
FD force validation requires coordinated ABACUS runs with frozen λ — planned
as a separate round.  See `2026-07-29-deltap-phase2-review-todo.md` §TODO-3b.

### Validation status (2026-07-29 end-of-day)
- [x] Main binary compiles and links (`abacus_basic_para`)
- [x] FD validation test script prepared (`tests/deltap_fd_force/run_fd.sh`)
- [x] H2O test inputs prepared (`tests/deltap_fd_force/h2o/`)
- [x] **Serial smoke test**: Si 2×2×2 SCF + nscf DeltaP — converges, produces deltap_results.dat
- [x] **MPI smoke test**: np=2 Si 2×2×2 nscf — no crash, produces results (exit 0)
- [x] **Unit tests (gauge)**: 4/4 passed
- [x] **Unit tests (math)**: 3/3 passed
- [x] **Unit tests (BFGS)**: 21/21 passed
- [x] **Unit tests (smoothness)**: 4/8 passed (same 4 pre-existing failures as original HEAD)
- [x] **BN 收敛性诊断**: SCF 在 deltap_inner_nmax=20 时收敛，确认内循环解决 BN 不收敛问题
- [ ] **TODO-3b FD力验证**: 需在 HPC 集群上运行
- [ ] **MPI np=2 segfault（报告发现）**: 此环境未复现，需在报告测试环境中获取 stack trace
- [ ] **现有 CI 测试重新生成 reference**: deltap_results.dat 会因口径修正而变化

### BN convergence findings (2026-07-29)
- BN (2×2×2) with scf_nmax=50/deltap_inner_nmax=0 → SCF NOT CONVERGED (physical: γ(λ) nearly flat)
- BN with scf_nmax=100/deltap_inner_nmax=0 → SCF NOT CONVERGED (two-phase mode insufficient)
- BN with scf_nmax=100/deltap_inner_nmax=20 → **SCF CONVERGED** (inner loop works)
- Constraint residual |γ−t| large (~5.8 rad) even after convergence → BN electronic stiffness < 1e-6 Ry/rad² (confirmed zero, matches 07-21 doc)
- Recommendation for BN: use `deltap_inner_nmax >= 10` and accept that |γ−t| will be large due to physics

Full validation status report: `docs/superpowers/specs/2026-07-29-deltap-phase2-validation.md`

---

## 2026-07-29: 全面风险评审（理论+实现）

### What was done
对 feat/deltap 分支（merge-base b9669d37..HEAD 93a0d782）做系统静态风险评审：19 份设计文档 + 30 余源文件（deltap_wannier.cpp 2205 行全量、deltap_lcao、deltap_force_stress、esolver_ks_lcao/PW、deltap_pw、op_pw_proj、bfgs.h、deltap_common 及共享文件 diff）。产出 `2026-07-29-deltap-risk-assessment-review.md`，登记 61 项风险。

### Key new findings (不在 07-12/13 评审覆盖内)
- **C-01 (Critical)**：`dp_escon` 在 rank0 守卫内赋值（esolver_ks_lcao.cpp:793）→ MPI etot 跨 rank 不一致。
- **C-02 (Critical)**：力/应力与 H 不自洽——HR 算符含 τ_α（deltap_lcao.cpp:81）但力无 τ_α（deltap_force_stress.hpp:255）且比 dspin 模板多 ×2（:180）；HK 部分无力贡献；应力用整数晶格矢量量纲错。→ relax/MD 结果无效。
- **C-03/04 (Critical, PW)**：PW 初始 λ=目标 γ 值（deltap_pw.cpp:33）；has_deltap 误传 deltap_switch（hamilt_pw.cpp:127）→ corr=0 也被微扰。
- **C-05 (Critical)**：gdir≠3 时 hk_correction 的 k-string 方向（恒 z）与 S_dk 方向（输入 gdir）错配（deltap_wannier.cpp:1627 + 340-344）。
- **C-06 (Critical, MPI)**：hk_correction 假设 nrow==ncol，非方形 2D 网格越界写——np>1 crash 系列提交未根治。
- **C-08 (Critical, PW)**：PW 内循环不重解 psi，λ 线性过冲 inner_nmax 倍（deltap_pw.cpp:191-208）。
- **C-11 (Critical)**：分支平移晶格三种口径不一致（γ 定义 per-band 归一 vs 搜索 per-atom 归一 vs Step-3 未归一），与 dev log 第 5 条自相矛盾。
- **C-12/13 (relax/MD 失效)**：deltap_lambda_set_ 跨离子步不重置；hR 重建时不补加已有 λ（dspin 有处理，dp 没有）。
- **T-13 确认**：E_eff 换算漏 Ry→Ha 因子 2（esolver_ks_lcao.cpp:804），07-27 R8 怀疑属实。

### Bug list updates
| ID | 内容 | 状态 |
|----|------|------|
| C-01~C-20 | 见评审报告 §3/§4 | **Open（全部新建）** |
| S-01~S-17 | 疑似/脆弱点 | Open（需测试裁决） |
| Z01 | unkOverlap_lcao 性能 | **Closed**（07-20 快速路径已上线，本文档状态滞后已更正） |

### Files modified this round
- 新增 `docs/superpowers/specs/2026-07-29-deltap-risk-assessment-review.md`（本报告）；更新本文档。源码未动。

### Next steps
按评审报告 §9：P0 = C-01/C-03/C-04/C-06/C-02(+声明不支持 relax/MD)/C-12/C-13/R-2 回归；每项配可复现测试（MPI np=2 smoke、FD 力验证、gdir=1 约束、PW STRU-target 启动）。

---

## 2026-07-21: BN PES Sampling (γ Directional Stiffness)

---

## 2026-07-21: BN PES Sampling (γ Directional Stiffness)

### What was done
Ran 9-point PES scan of BN in (γ_B, γ_N) constraint space with Δ=0.02 and Δ=0.10:
- 4 directions: ±axis, ±diagonal, ±anti-diagonal + center
- 2 independent runs (Δ=0.02, Δ=0.10)

### Key Findings
1. **Electronic polarization stiffness**: < 1e-6 Ry/rad² (= 3e-5 eV/rad²) — essentially zero. BN's Berry phase is an almost free degree of freedom at the electronic level.
2. **Energy at noise floor**: All E_tot values collapse to -338.713359 or -338.713360. Hessian fitting gives negative eigenvalues (numerical artifact).
3. **Branch selection bug**: diag_minus (3.90, 3.40) diverged at iter 44 after 33 stable iterations. Per-string branch flipped due to small SCF density fluctuation.
4. **λ quantization**: Only 3-4 discrete λ levels (two-phase mode sets λ once). Center point has non-zero λ (-1.15e-5, -8.13e-6).

### Bug: Branch Divergence in P3
At diag_minus iter 44, γ jumped from (3.90, 3.40) → (-4.59, 15.12) → (-0.81, 8.95). Root cause: small SCF density change caused one Wilson loop string to cross ±π boundary, flipping its branch selection. The multi-band exhaustive search (K=3) evaluates each string independently — no cross-iteration continuity check.

**Proposed fix**: Per-string branch continuity tracking (compare raw per-string gamma across iterations), outlier rejection if total gamma jumps > threshold.

### Files
- `tests/deltap_bn_sampling/` — 9-point sampling dirs + run_all.sh
- `tests/deltap_bn_sampling/results.csv` — extracted data
- `docs/superpowers/specs/2026-07-21-deltap-bn-pes-sampling.md` — full analysis

---

## 2026-07-30: P 系列算例构建 A 组（P01/P02/P08/P09）

### What was done
按 `2026-07-30-pseries-test-cases-design.md` 为 4 个 P0 旗舰测试构建自包含算例目录（README/run.sh/cases），未运行 ABACUS。`bash -n` 4/4 通过。提取键（rawG/E_KohnSham/TOTAL-FORCE/DeltaP-PW γ_total）与既有测试输出样例逐一比对一致。

### Files modified this round
- 新增 `可靠性测试设计集/P01-H2O极化率三步裁决/{README.md,run.sh,cases/h2o/{STRU,KPT}}`
- 新增 `可靠性测试设计集/P02-H2O平衡偶极四方对标/{README.md,run.sh,cases/h2o/{STRU,KPT}}`
- 新增 `可靠性测试设计集/P08-约束线性与对称性/{README.md,run.sh,cases/h2o/{STRU,KPT}}`
- 新增 `可靠性测试设计集/P09-无缓存确定性B16复测/{README.md,run.sh,cases/h2o/{STRU,KPT},cases/hbn/{STRU,KPT}}`
- 新增 `docs/superpowers/specs/2026-07-30-pseries-groupA-cases-built.md`（含假设/偏差清单 7 条）

### Key decisions
- P01 α_ref 按任务字面公式实现后取绝对值进判据（dip_cor 记账符号属 F1/F2 阻塞）
- P02 PW 通道 ks_solver=cg（genelpa 仅 LCAO）
- P09 仅 LCAO 通道（PW wrapped γ 比较口径待定），E 判据按 Ry→Ha 换算后 1e-8 Ha

### Next steps
冒烟运行 P02 LCAO 通道与 P09 H₂O 单次；构建 B/C/D 组其余 14 个测试。

---

## 2026-07-30: P 系列算例构建 B 组（P03/P04/P05/P15）

### What was done
按 `2026-07-30-pseries-test-cases-design.md` 为 4 个分子响应测试构建自包含算例目录（README/run.sh/cases），未运行 ABACUS。`bash -n` 4/4 通过；awk 拟合/提取/位移生成逻辑用样例数据冒烟通过；提取键与真实输出样例比对一致。

### Files modified this round
- 新增 `可靠性测试设计集/P03-H2O-Born有效电荷/{README.md,run.sh,cases/h2o/{STRU,KPT},cases/INPUT_lcao_force.tmpl,cases/INPUT_pw_berry.tmpl}`
- 新增 `可靠性测试设计集/P04-小分子偶极组/{README.md,run.sh,cases/{ch4,co,nh3,hf,h2s}/{STRU,KPT},cases/INPUT_lcao.tmpl,cases/INPUT_pw.tmpl}`
- 新增 `可靠性测试设计集/P05-小分子极化率组/{README.md,run.sh,cases/{tzdp,dzp}/{h2o,nh3,ch4,co,hf}/{STRU,KPT},cases/INPUT_efield.tmpl,cases/INPUT_deltap.tmpl}`
- 新增 `可靠性测试设计集/P15-极化率张量各向异性/{README.md,run.sh,cases/{h2o,nh3,co}/{STRU,KPT},cases/INPUT_efield.tmpl,cases/INPUT_deltap.tmpl}`
- 新增 `docs/superpowers/specs/2026-07-30-pseries-groupB-cases-built.md`（含假设/偏差清单 8 条）

### Key decisions
- P15 DeltaP 窗口加 λ=0 点（R² 判据需 ≥3 点）
- P04 CO 符号按任务书"O 端为负"约定（CO_EXPECT_SIGN=-1，README 说明与文献 C⁻O⁺ 冲突）
- P05 dzp 层级轨道缺失 → 运行时自动 SKIP；α 换算链系数集中常量区待 F1/F2 定稿
- awk 数值重建 STRU 需同时设 OFMT/CONVFMT 保 7 位精度

### Next steps
冒烟运行 P04 验证端到端；F1/F2 定稿后回填 P03/P05/P15 常量区；构建 C/D 组。

---

## 2026-07-30: P 系列算例构建 D 组（P11/P12/P13/P14 固体）

### What was done
按 `2026-07-30-pseries-test-cases-design.md` 为 4 个固体测试构建自包含算例目录（README/run.sh/cases），未运行真实 ABACUS。`bash -n` 4/4 通过；用 stub 二进制端到端干跑 4/4（提取/判据/计数/退出码/阻塞 WARNING 全部验证）；P14 的 `wannier90.x -pp` 用真实程序验证 seed.win 模板合法（seed.nnkp 正常生成）。

### Files modified this round
- 新增 `可靠性测试设计集/P11-hBN介电常数/{README.md,run.sh,cases/{STRU,KPT_664,KPT_996,INPUT_lcao.tmpl,INPUT_pw.tmpl}}`
- 新增 `可靠性测试设计集/P12-NaCl-Si-Born有效电荷/{README.md,run.sh,cases/{STRU_NaCl,STRU_Si,KPT,INPUT_lcao.tmpl,INPUT_pw.tmpl}}`
- 新增 `可靠性测试设计集/P13-BaTiO3自发极化/{README.md,run.sh,cases/{STRU.tmpl,KPT,INPUT_lcao.tmpl,INPUT_lcao_target.tmpl,INPUT_pw.tmpl}}`
- 新增 `可靠性测试设计集/P14-wannier90交叉验证/{README.md,run.sh,cases/{STRU_H2O,STRU_NH3,STRU_CH4,STRU_Si,KPT_GAMMA,KPT_SI,INPUT_lcao.tmpl,INPUT_pw.tmpl,INPUT_nscf.tmpl}}`
- 新增 `docs/superpowers/specs/2026-07-30-pseries-groupD-cases-built.md`（含假设/偏差清单 10 条）

### Key decisions
- P11 通道② 选 Z* 路径（周期 PW 无宏观场）；ε 两通道判据随 F1/F2 挂起
- P12 fcc 初基胞 F1 有效盒长取 a/√3（常量区标注待备忘录）；阳离子位移分数化 (δ/a,δ/a,−δ/a)
- P13 PW wrapped γ 用 LCAO Δγ 做 2π 预测-校正；w90 通道仅检测+模板
- P14 w90 管线 scf→-pp→nscf(towannier90)→wannier90 全脚手架，mmn 用 find 通配收集；Si 不进 w90 循环

### Next steps
首次实跑 D 组核对提取正则；F1/F2 定稿后回填 P11/P12 常量区；C 组（P06/P07/P10/P16/P17/P18）构建。

---

## 2026-07-30: P 系列算例构建 C 组（P06/P07/P10/P16/P17/P18）

### What was done
按 `2026-07-30-pseries-test-cases-design.md` 为 6 个收敛/等效测试构建自包含算例目录（README/run.sh/cases），未运行 ABACUS。`bash -n` 6/6 通过；内嵌 awk 全部编译通过；P18 cube 分析双路径（python3/awk）、P17 STRU_ION_D 几何解析、P06 拟合 awk 用合成数据冒烟通过；提取键与真实输出样例逐一比对一致。

### Files modified this round
- 新增 `可靠性测试设计集/P06-盒尺寸收敛/{README.md,run.sh,.gitignore,cases/{KPT,STRU_L12,STRU_L15,STRU_L18,STRU_L21,STRU_L24,INPUT.deltap.tmpl,INPUT.efield.tmpl}}`
- 新增 `可靠性测试设计集/P07-基组与截断双收敛/{README.md,run.sh,.gitignore,cases/{KPT,basis_dzp/STRU,basis_tzdp/STRU,basis_qzdp/STRU,INPUT.deltap.tmpl,INPUT.efield.tmpl,INPUT.pw.tmpl,INPUT.pw_efield.tmpl}}`
- 新增 `可靠性测试设计集/P10-ED曲线约束vs外场/{README.md,run.sh,.gitignore,cases/{KPT,STRU,INPUT.deltap.tmpl,INPUT.efield.tmpl}}`
- 新增 `可靠性测试设计集/P16-PW约束核整改验证/{README.md,run.sh,.gitignore,cases/{KPT,STRU_15BOHR,STRU_30BOHR,INPUT.pw.tmpl,INPUT.lcao.tmpl}}`
- 新增 `可靠性测试设计集/P17-场致几何弛豫对照/{README.md,run.sh,.gitignore,cases/{KPT,STRU,INPUT.relax.deltap.tmpl,INPUT.relax.efield.tmpl}}`
- 新增 `可靠性测试设计集/P18-实空间密度对照/{README.md,run.sh,.gitignore,cases/{KPT,STRU,INPUT.deltap.tmpl,INPUT.efield.tmpl,INPUT.pw.tmpl}}`
- 新增 `docs/superpowers/specs/2026-07-30-pseries-groupC-cases-built.md`（含假设/偏差清单 10 条）

### Key decisions
- P17 弛豫末帧解析 OUT.*/STRU_ION_D（STRU.cif 经源码核实为初始结构不可用）
- P17 的 E 对应值按任务书 F1=−πλ/(2a)（与设计文档 ±0.002/±0.004 不一致，属 F1 阻塞项，常量区单点可改）
- P10 κ 三方量纲不同，输出各自 α 等价量比对；P18 判据在 z 平面平均剖面上计算
- P07 J3 跨通道 μ 比较在 γ 域 mod 2π 最小差后换算；PW 通道显式 nbands 8
- P16 覆盖率无直接输出键（留 TODO），判据只依赖 dγ/dλ 响应

### Next steps
冒烟运行 P07 验证端到端；F1/F2 定稿后回填 P06/P10/P17/P18 常量区；P07 dzp/qzdp 层级轨道待用户补充。

---

## 2026-07-30: P 系列整体验证 + 冒烟修复（KPT/gamma_only/F2）

### What was done
18/18 run.sh `bash -n` 复核通过；真实 ABACUS 冒烟（H₂O 30 Bohr LCAO）发现三个系统性问题并全部修复：
1. **KPT 沿 gdir 需 ≥2 k 点**（Wilson 环 k-string）：分子算例 KPT 全部 `1 1 1`→`1 1 2`；P02/P05/P15 多方向测试 run.sh 改按 gdir 动态生成 KPT。
2. **gamma_only 必须为 0**（源码 `esolver_ks_lcao.cpp:832`：deltap_corr 仅支持 multi-k）：确认全部 39 处 INPUT 模板已为 0。
3. **F2 自旋因子实测 = 2**（nspin=1）：Σγ_raw=−12.718 rad → unwrap(−π,π]=−0.1514 → ÷2 → μ=1.838 D vs 实验 1.855 D（差 0.017 D，判据 0.05 内）。F2 写入 P01/P02/P04/P05/P06/P10/P11/P14/P15 常量区并附证据注释；raw γ→μ 一律先 unwrap。F1 公式同步经源码（`esolver_ks_lcao.cpp:823` E=−πλ/(2a) Ha）确认。
另加 `可靠性测试设计集/.gitignore`（runs/）。

### Files modified this round
- `可靠性测试设计集/P*/cases/**/KPT*`（30 个分子 KPT 改 1 1 2）
- `可靠性测试设计集/{P02,P05,P15}*/run.sh`（per-gdir KPT 生成）
- `可靠性测试设计集/{P01,P02,P04,P05,P06,P10,P11,P14,P15}*/run.sh`（F2 常量区 + unwrap）
- 新增 `可靠性测试设计集/.gitignore`、`docs/superpowers/specs/2026-07-30-pseries-cases-build-round.md`

### Key decisions
- F1/F2 常量区工作值从"占位"升级为"实测依据值"（F2=2、F1=−πλ/(2a)），保留"待备忘录定稿"WARNING 与单点修改机制
- 本机算力不足以跑完整测试矩阵（ecut100+thr 1e-8 单点 >15 min），冒烟用降级设置（ecut50/thr 1e-6，50 s 收敛），生产设置留给 HPC

### Bug/fix list update
- 修复：分子算例 KPT 缺 gdir 方向 k-string（致命，所有分子 DeltaP 算例跑不出 γ）
- 修复：偶极换算缺 unwrap + 自旋因子（不修复则 P02/P04 数值必 FAIL）

### Next steps
1. HPC 完整跑 P02（四通道）与 P09（确定性）两个无前置 P0
2. P08 九点扫描定 λ 窗口 → 喂 P01
3. F3（frozen-λ 能量记账）核实后备忘录定稿
4. PW 通道小成本冒烟（验证 γ_total 提取端到端）
5. groupA–D 文档假设/偏差清单逐条复核关闭

---

## 2026-07-31: esolver 侧重构设计评审（只审不改）

### What was done
完整审查 DeltaP 的 esolver 相关文件（LCAO/PW 两路径 + 公共头 + operator），输出重构设计方案 `2026-07-31-deltap-esolver-refactor-design.md`。**本轮未改任何运行时代码**。

审查结论（详见设计文档 §1）：
- 死代码：`deltap_solver.h` 0 引用；`deltap_common.h` 4 函数仅 1 个被用；PW `run_deltap_lambda_loop` no-op、`s_hamilt`/`set_deltap_pw_hamilt` 整组死代码、`inner_nmax>0` 后死分支（WARNING_QUIT 使其不可达）、`compute_per_atom_gamma_from_becp` 无调用者；LCAO `deltap_init` 三个 raw `new` 无 delete。
- 重复实现：残差（4+ 处）、λ_eff=Cᵀλ（3+ 处）、梯度下降+mixing（LCAO/PW 各一）、2π 分支跟踪（LCAO/PW 各一）、escon（两处）。
- 双状态机：LCAO 类成员 + flags vs PW 文件级全局单例，P1→P2→P3 门控细节不一致（drho>0 vs drho<=0 边界），离子步重置时机不一致。
- 结构：`iter_finish`（esolver_ks_lcao.cpp:695-835）~140 行混 6 种职责；`if constexpr` 的 else 分支对 real 实例每迭代重复 WARNING。
- 潜伏 bug：`deltap_constraint_lambda_` 回退维度 nat→m（C-22）；约束矩阵尺寸不匹配仅 cerr；target/矩阵每 rank 各读文件（C-23）。

设计方案核心：抽 `deltap_scf::DeltapScfSolver` 状态机（basis-independent 控制流 + Backend 回调注入基组操作），`deltap_common.h` 收拢为纯函数唯一实现，PW 全局单例改实例，ESolver 只留 ≤10 行接线。迁移分 4 轮（R1 删死代码 → R2 LCAO 抽状态机 → R3 PW 接入 → R4 MPI 收敛 + 修 bug），每轮独立可编译可回归，stdout 逐字符保真（测试解析依赖）。

### Files modified this round
- 新增 `docs/superpowers/specs/2026-07-31-deltap-esolver-refactor-design.md`（审查 + 目标架构 + 4 轮迁移 + 风险验收）
- 更新 `docs/superpowers/specs/deltap-development-log.md`（File Map / Spec Index / Active Bugs C-21~C-26 / Next Steps）

### Key decisions
- 数值核心 `module_deltap`（Wilson loop/gauge/branch/HK correction）不进入本次重构范围，降低回归风险
- `DeltapScfSolver` 以回调注入基组差异（set_lambda/set_hk_correction/compute_gamma/solve_frozen/sync_rho_from_dm/reset_charge_mixing），控制流一份，LCAO/PW 共用
- `select_branch_set`（多带权重版）保留在 module_deltap，只把"跨 SCF 步最近分支"统一为 `unwrap_2pi`
- 输出格式是测试解析锚点，重构全程逐字符保真迁移

### Bug/fix list update
- 新增 Active Bugs：C-21（LCAO raw new 泄漏）、C-22（constraint_lambda 回退维度错）、C-23（target/矩阵每 rank 各自读文件）、C-24（PW 死代码组）、C-25（deltap_solver.h/deltap_common.h 死代码）、C-26（iter_finish 巨型块 + 重复 WARNING）

### Next steps
1. R1：删死代码 + common 唯一化（零行为变化，P01 冒烟 + stdout diff 验收）
2. R2：LCAO 抽取 `DeltapScfSolver`（esolver_ks_lcao.cpp 净删 ≥350 行目标）
3. R3：PW 接入同一状态机（deltap_pw.cpp 净删 ≥150 行目标）
4. R4：MPI rank0+Bcast 读文件、修 C-22、real 实例 WARNING 收口

---

## 2026-07-31: 重构 R1 实施完成（删死代码 + 修泄漏，零行为变化）

### What was done
按设计文档 Round 1 实施 esolver 侧 DeltaP 清理，7 个文件 **+53/−388**：

1. 删 `source/source_esolver/deltap_solver.h`（全仓库 0 引用）。
2. `deltap_common.h` 155→19 行：删未用函数 `update_lambda`/`to_effective_lambda`/`compute_max_residual`，仅保留 `compute_dp_escon`。
3. PW `deltap_pw.cpp/.h` −169 行：删 `run_deltap_lambda_loop`（no-op）、`s_active`/`set_deltap_pw_active`/`is_deltap_pw_active`（只写不读）、`s_hamilt`/`set_deltap_pw_hamilt`、`inner_nmax>0` 后不可达 inner-loop 死分支、`compute_per_atom_gamma_from_becp`（无调用者）。
4. **行为保留**：`set_deltap_pw_hamilt` 内含的"每 SCF 周期重置"重命名为 `reset_deltap_pw_scf_cycle()` 并在原调用点保留；`inner_nmax>0` 的 `WARNING_QUIT` 拒绝语义保留。
5. LCAO 修 C-21 泄漏：`void* dp_scf_/berry_ovl_scf_/r_overlap_scf_` + raw `new` → `std::unique_ptr` + 头文件前向声明，所有 `static_cast` 改 `.get()`。

### Test setup
本机 Release + MPI1 进程；LCAO 冒烟（H₂O 30 Bohr，ecut50/thr1e-6，deltap 开，λ=0）与 PW 冒烟（ecut30，berry_phase=1，total 模式）各跑新旧两版二进制采集 A/B 日志。

### Results
- 编译：esolver / module_pwdft / abacus_basic_para 全 PASS（仅既有 if constexpr 警告）。
- LCAO 冒烟 48 s 收敛，PW 冒烟 40 s 收敛，exit=0。
- A/B diff：DeltaP 行（`[DeltaP P1]`/`[rawG]`/`[E-field]`/`[DeltaPOp]`/`[DeltaP-PW]`）逐字节 **IDENTICAL**；全日志仅日期/计时列差异（非确定项）。

### Files modified this round
- `source/source_esolver/deltap_solver.h`（删除）
- `source/source_esolver/deltap_common.h`（精简 155→19）
- `source/source_pw/module_pwdft/deltap_pw.{h,cpp}`（删死代码）
- `source/source_esolver/esolver_ks_pw.cpp`（删 2 个调用 + 改名 reset）
- `source/source_esolver/esolver_ks_lcao.{h,cpp}`（unique_ptr 化）
- 新增 `docs/superpowers/specs/2026-07-31-deltap-esolver-refactor-r1.md`

### Bug/fix list update
- Fixed：C-21（泄漏）、C-24（PW 死代码组）、C-25（deltap_solver.h + common 未用函数）
- Open 保留：C-22（constraint_lambda 维度）、C-23（MPI 读文件）、C-26（iter_finish 巨型块，R2 处理）

### Next steps
1. R2：新增 `deltap_scf.{h,cpp}`（DeltapScfSolver 状态机），挂 CMakeLists/Makefile.Objects；迁入 `deltap_init`/`deltap_compute_gamma`/`deltap_inner_loop`/`deltap_update_lambda`；iter_finish 收缩
2. R3：PW 接入同一状态机
3. R4：MPI rank0+Bcast、修 C-22、WARNING 收口

---

## 2026-08-01: 重构 R2 实施完成（DeltapScfSolver 状态机上线）

### What was done
把 LCAO esolver 的 DeltaP SCF 控制流抽到新组件 `source/source_esolver/deltap_scf.{h,cpp}`：

1. **`DeltapScfSolver` 状态机**（~470 行）：持有 `DeltapParams`（INPUT 快照 + target/C/t）与
   `DeltapState`（λ_eff/λ_cstr/γ/flags/escon），实现 `init` / `reset_ionic_step` /
   `inner_loop`（BFGS 冻结密度）/ `iter_finish`（γ 测量 → P2 梯度下降 → escon/HK → 报告）。
  基组差异经 `Backend` 回调注入：set_lambda / get_lambda / apply_hk_correction /
  compute_gamma / solve_frozen / sync_lambda / on_phase2 / get_optimizer /
  compute_gamma_raw / lattice_period。
2. **`deltap_common.h` 重建为纯函数库**：`compute_residual` / `max_norm` / `gd_update` /
   `gd_update_total` / `to_effective_lambda` / `compute_dp_escon`，全部有调用者。
3. **ESolver 瘦身**：8 成员 + 3 flags → 1 个 `unique_ptr<DeltapScfSolver>`；4 个 helper →
   `deltap_init`（基建 + 参数快照 + backend 绑定）+ `deltap_make_backend`（10 个一行回调）；
   `iter_finish` DeltaP 块 ~140 行 → 22 行接线；`hamilt2rho_single` 改
   `skip_solve = deltap_scf_solver_->inner_loop(drho)`。
4. 挂载：`source/source_esolver/CMakeLists.txt` 加 `deltap_scf.cpp`（Makefile.Objects 目录 glob 自动覆盖）。

### Test setup
本机 Release + MPI1；同步路径（h2o_lcao，nscf=0，λ=0）R2 vs R1 二进制 A/B diff；
内循环路径（h2o_inner，nscf=4 + target.dat）R2 功能冒烟。

### Results
- 编译 PASS（含 `if constexpr` 保护 complex-only 回调，double 实例正常实例化）。
- 同步路径：DeltaP 行（[DeltaP P1]/[rawG]/[E-field]/[DeltaPOp]）**IDENTICAL**；
  全日志仅日期/计时列差异。
- 内循环：`inner loop start: nscf=4` → `inner loop done: final l0=-1.30e-2 ...`，SCF 收敛。
- `iter_finish` 块 140→22 行；`esolver_ks_lcao.cpp` 净删 ~430 行。

### Key decisions
- 复刻悬空 else 打印语义（has_any_target=false 不打印；true 且非 rank0 打印 "No targets"），
  保 A/B 全等，R4 清理。
- BFGS 对象仍归 `DeltaP` 持有，状态机经 `get_optimizer` 回调驱动；`solve_frozen` 每 inner
  迭代新建 HSolverLCAO（无状态依赖，等价）。
- `lambda_cstr` 初始化按矩阵模式 m 维（连带修 C-22）；内循环 per-atom 残差空 target 越界
  UB 修复（非 UB 路径不变）。

### Files modified this round
- 新增 `source/source_esolver/deltap_scf.{h,cpp}`、`source/source_esolver/CMakeLists.txt`（+1 行）
- `source/source_esolver/deltap_common.h`（纯函数库重建）
- `source/source_esolver/esolver_ks_lcao.{h,cpp}`（成员收拢 + 状态机接线）
- 新增 `docs/superpowers/specs/2026-08-01-deltap-esolver-refactor-r2.md`

### Bug/fix list update
- Fixed：C-22（lambda_cstr 维度）；C-26 Partial（iter_finish 已收缩，WARNING 收口留 R4）
- Open 保留：C-23（MPI 读文件）

### Next steps
1. R3：PW 接入 `DeltapScfSolver`（删全局单例 `s_lambda_set` 等，backend = k-string Wilson loop，`deltap_common` 增 `unwrap_2pi`）
2. R4：MPI rank0+Bcast（C-23）、悬空 else 打印清理、real 实例 WARNING 收口
3. `deltap_common` 单测（source/source_esolver/test/）

---

## 2026-08-01: 重构 R3 实施完成（PW 接入同一 DeltapScfSolver 状态机）

### What was done
把 PW 侧 DeltaP 的 SCF 控制流从文件级全局单例迁移到 R2 的 `DeltapScfSolver` 状态机：

1. **状态机泛化两点**（对 LCAO 零影响，A/B 已证）：
   - `DeltapParams::unwrap_branch_2pi` + `DeltapState::gamma_prev`：PW 的跨 SCF 最近分支
     2π unwrap 移入状态机（`deltap_common::unwrap_2pi` 纯函数），`reset_ionic_step()` 一并清空。
   - `DeltapState::gamma_report`：分支选择后的 γ 用于 max_res/escon/report；LCAO 的
     branch selection 在 `compute_gamma` 内已完成 → gamma_report == gamma_I。
2. **`deltap_pw.cpp` 重写**：7 个文件级状态（`s_lambda_set`/`s_gamma_total`/`s_dp_escon`/
   `s_gamma_prev`/`s_targets`/`s_lambda`/`s_constrain`）→ 2 个算子状态（`s_lambda`/`s_constrain`，
   forces/stress/op_pw_proj 消费）+ 匿名 namespace 唯一 `DeltapScfSolver` 实例。
   `make_backend`：set_lambda 写回 `s_lambda`、compute_gamma = `compute_per_atom_gamma_kstring`
   （折叠 gdir 的 1D per-atom γ）；`compute_total_gamma_pw`/`compute_per_atom_gamma_kstring`
   移入匿名 namespace（对外 0 引用）。
3. **`esolver_ks_pw.cpp`**：init 块 20 行 → `pw_deltap::deltap_init(ucell, inp, psi_cpu, kv, wfcpw, rhopw)` 6 行；
   `deltap_iter_finish`/`reset_deltap_pw_scf_cycle`/`get_deltap_pw_escon` 调用点原样保留。
   `deltap_pw.h` 公开面收敛：删 `set_deltap_pw_lambda/targets`/`get_deltap_pw_targets`，加 `deltap_init`。

### Test setup
本机 Release + MPI1；PW 冒烟（h2o_pw：ecut30、berry_phase=1、gdir=3、total 模式 INPUT、无 STRU target）
R3 vs R1 基线 A/B；LCAO 同步（h2o_lcao）R3 vs R2 A/B；LCAO 内循环（h2o_inner，nscf=4）功能冒烟。

### Results
- 编译 PASS（仅既有 `if constexpr` 警告）。
- PW A/B：`[DeltaP-PW]` 两行 + CG1–CG13 能量/EDiff/DRHO 逐字节 **IDENTICAL**；
  仅墙钟列差异；耗时 38.60s → 35.75s（删重复第二次 γ 测量）。
- LCAO 同步：1909 行 DeltaP/[rawG]/[E-field] **IDENTICAL**。
- LCAO 内循环：`inner loop done: final l0=-1.3039e-02 ...`（与 R2 一致），GE39 DRHO=6.4e-07 收敛。
- 运行日志：`/tmp/r3_pw.log`、`/tmp/r3_lcao.log`、`/tmp/r3_inner.log`。

### Key decisions
- PW 无 target = 约束 γ→0：历史 `targets[iat]` 空 vector 越界读（UB，实际按 0）；R3 显式填 0 向量（修 C-27，行为不变）。
- `[DeltaP-PW]` 报告逐字节保真：掩码 max_res/λ_avg/γ/atom 由 `report_pw` 按历史语义计算；
  状态机内 max_res 对 PW 不打印（target 空 → 0）。
- `inner_nmax>0` WARNING_QUIT 消息逐字保留，触发点仍在 `deltap_iter_finish`（switch&&corr 门控后），
  比历史略早（不再先算 γ）。
- PW 保持 per-atom λ 更新（`p.total_mode=false`）；INPUT total 模式被忽略的历史不一致保留，
  标注留后续统一（R4+ 可选）。
- PW 仍无 MPI λ Bcast/rank 守卫（S-09），R4 处理；状态机对 PW 不启用 sync_lambda/on_phase2/HK。

### Files modified this round
- `source/source_esolver/deltap_common.h`（+`unwrap_2pi`，含 constants.h）
- `source/source_esolver/deltap_scf.{h,cpp}`（+`unwrap_branch_2pi`/`gamma_report`/`gamma_prev`；iter_finish 顺序微调）
- `source/source_pw/module_pwdft/deltap_pw.{h,cpp}`（全局单例 → 状态机实例 + backend；公开面收敛）
- `source/source_esolver/esolver_ks_pw.cpp`（init 接线 20→6 行）
- 新增 `docs/superpowers/specs/2026-08-01-deltap-esolver-refactor-r3.md`

### Bug/fix list update
- Fixed：C-27（PW 空 target 越界 UB）；`s_gamma_total` 死状态删除；NaN-γ_total 路径不再烧 `lambda_set`（清理）
- Open 保留：C-23（MPI rank0+Bcast 读文件）；S-09（PW 无 λ Bcast/rank 守卫）；LCAO 悬空 else 打印；real WARNING 收口

### Next steps
1. R4：MPI rank0+Bcast（C-23）、PW λ Bcast/rank 守卫（S-09）、悬空 else 清理、real WARNING 收口、
   `set_deltap_pw_*` 残余接口收口（setter 已删，getter 保留给算子消费者）
2. 可选：PW 接 `deltap_target_file`/`deltap_constraint_matrix`；PW total 模式统一；`deltap_common` 单测
3. 总设计文档（`2026-07-31-deltap-esolver-refactor-design.md`）状态改为"已实施"

---

## 2026-08-01: 重构 R4 实施完成（MPI 收敛 + 收口 + 单测）

### What was done
1. **C-23：`DeltapScfSolver::init` rank0 读 + Bcast**。target 文件与约束矩阵文件改为
   rank0 解析后经 `Parallel_Common::bcast_*`（MPI_COMM_WORLD）广播：target 广播 loaded/total/向量；
   矩阵广播 file_open/loaded/m/n + C/t 数据，各 rank 重建同一 `params_`。文件缺失仍静默保留 STRU 目标。
2. **约束矩阵尺寸不匹配 → `WARNING_QUIT`**（rank0，文案保留；历史为 cerr 后静默丢弃约束）。
3. **S-09/C-28：PW λ Bcast + rank 守卫**。backend 增 `sync_lambda`（`NPROC>1` 时 Bcast rank0 值，
   随后 `s_lambda = lam` 刷新全 rank 算子存储 → escon 一致）；`deltap_init` 消息与 `report_pw` 打印
   加 `MY_RANK==0` 守卫（消除多 rank 重复输出）。
4. **LCAO 打印/WARNING 收口**：悬空 else 清理（STRU target 打印改 `has_any_target && MY_RANK==0` 一条）；
   real 实例 WARNING 从 `iter_finish` 每迭代重复 → `before_all_runners` 一次性（rank0）。
5. **`deltap_common` 单测**：新增 `source/source_esolver/test/deltap_common_test.cpp`（10 用例），
   挂 `MODULE_ESOLVER_deltap_common_test`（LIBS parameter/math_libs/base/device），全部 PASSED。

### Test setup
本机 Release + MPI1；三条冒烟（h2o_pw / h2o_lcao / h2o_inner）R4 二进制 vs 既有基线；
单测 `MODULE_ESOLVER_deltap_common_test`。

### Results
- 编译 PASS（仅既有 `if constexpr` 警告）。
- PW A/B：`[DeltaP-PW]` 两行 + CG1–13 能量/EDiff/DRHO 一致（仅墙钟列不同）。
- LCAO 同步：DeltaP/[rawG]/[E-field] IDENTICAL；内循环：`final l0=-1.3039e-02` 一致，GE39 收敛。
- 单测：10/10 PASSED。
- 日志：`/tmp/r4_pw.log`、`/tmp/r4_lcao.log`、`/tmp/r4_inner.log`。

### Key decisions
- 文件 Bcast 用 `Parallel_Common`（MPI_COMM_WORLD），与 LCAO λ Bcast 同通信域；
  无 MPI 构建走纯 rank0 路径（单进程）。
- PW `sync_lambda` 在 Bcast 后写回 `s_lambda`，使 `get_lambda`/escon 全 rank 一致
  （LCAO 的 sync_lambda 只改局部副本，属既有模式，未动）。
- γ 测量（Wilson loop）跨 rank 一致性未在本轮核对（单进程环境），文档标注留后续。

### Files modified this round
- `source/source_esolver/deltap_scf.cpp`（init rank0+Bcast；矩阵尺寸错 WARNING_QUIT）
- `source/source_pw/module_pwdft/deltap_pw.cpp`（sync_lambda + rank 守卫）
- `source/source_esolver/esolver_ks_lcao.cpp`（悬空 else 清理；real WARNING 收口到 before_all_runners）
- 新增 `source/source_esolver/test/deltap_common_test.cpp` + `test/CMakeLists.txt`（+1 AddTest）
- 新增 `docs/superpowers/specs/2026-08-01-deltap-esolver-refactor-r4.md`
- `2026-07-31-deltap-esolver-refactor-design.md` 状态 → 已实施

### Bug/fix list update
- Fixed：C-23（rank0+Bcast）、C-28（PW λ 同步/rank 守卫，即 S-09）、约束矩阵尺寸错→WARNING_QUIT、
  悬空 else 打印、real WARNING 每迭代重复
- Open 保留：PW γ 测量跨 rank 一致性核对（新）；PW 接 target/约束矩阵文件、PW total 模式统一（可选增强）

### Next steps
1. 4 轮重构全部完成；设计文档已标"已实施"。总验收核对：esolver_ks_lcao DeltaP 净删 ~430 行、
   deltap_pw 净删 ~150 行、deltap_solver.h 消失、deltap_common 全函数被调用且有 10 例单测 — 满足。
2. 可选：2-rank MPI 冒烟（C-23/S-09 实跑验证）；PW 文件 target/矩阵接线；PW total 模式统一。

---

## 2026-08-01: 重构 R5 补算例 + 补文档 + 全量测试验证

### What was done
1. **复验既有算例**（新二进制）：test_C_I / test_C_total / test_stru_target / center /
   deltap_pw_h2o / deltap_bn_test（MPI 4-rank）全部跑通；test_C_I 在约束矩阵模式下
   GE14–16 能量/DRHO 与旧日志逐字节一致（重构未改变 SCF 物理）。
2. **新增算例（入库，验证通过）**：
   - `tests/deltap_bn_sampling/test_mask/`：STRU `dp_constrain 0/1` 混合掩码
     → P3 起 λ=(2.58e-03, 0.0e+00)，N 原子 λ 恒 0（掩码端到端生效）。
   - `tests/deltap_bn_sampling/test_gdir2/`：`deltap_gdir 2` → γ 收敛到 target
     （|γ-t|≤2.8e-4），GE50 DRHO=3.4e-08。
   - `tests/deltap_relax/`：relax 多离子步复现器（force 路径既有 double-free）。
3. **修复既有空指针 bug**：`DeltaPOperator` 构造函数对 `hR=nullptr` 无守卫
   （`FORCE_STRESS.cpp` 力计算路径必崩）→ 加 `hR ? hR->get_paraV() : nullptr`。
4. **MPI 实跑**：LCAO 4-rank（方阵）通过（C-23 rank0+Bcast）；PW 2-rank 通过
   （C-28 rank 守卫：`[DeltaP-PW]` 仅打印一次，λ Bcast 后各 rank escon 一致）。
5. **单测回归**：`deltap_common` 10/10、`esolver_dp` 6/6。
6. 文档：新增 R5 dated 文档（含完整功能矩阵 21 项）。

### Test setup
本机 Release + MPI；`build/abacus_basic_para`（含 R5 空指针守卫）。
运行目录 `/tmp/deltap_r5/`；BN 用例 ecutwfc=100、KPT 2×2×2、scf_thr 1e-8、scf_nmax 50。

### Results
- 通过：test_C_I（GE16 收敛）、test_C_total（GE16）、test_stru_target（内循环跑通）、
  center（P1→P3 完整）、test_mask、test_gdir2、deltap_bn_test（MPI4）、
  deltap_pw_h2o（1/2-rank，FINAL_ETOT -442.02440453 eV）、单测 16/16。
- total 模式（total_0.0）补跑通过：λ 更新数学与 6beb70bc3 逐行一致（非回归）；
  旧 total_0.0.log 基线早于 total 提交 `8e73e0f82`（目标均分语义变更），无法 A/B。
- 失败（既有 bug，非回归）：deltap_relax 在 force 路径 double-free；
  LCAO 2-rank 被既有方阵网格限制拦截（改用 4-rank）。
- 旧日志 A/B 结论：仓库旧 `.log` 与当前 INPUT 参数不一致（旧 run 用 step=0.5/
  mixing=0.5/inner_nmax=20）+ `deltap_branch.dat` 状态漂移 → 不可逐字节对比；
  以物理判据 + 能量锚点验收（test_C_I GE14–16 逐字节一致作为最强证据）。

### Files modified this round
- `source/source_lcao/module_operator_lcao/deltap_lcao.cpp`（+空指针守卫，7 行）
- 新增 `tests/deltap_bn_sampling/test_mask/{INPUT,KPT,STRU,target.dat,README.md}`
- 新增 `tests/deltap_bn_sampling/test_gdir2/{INPUT,KPT,STRU,target.dat,README.md}`
- 新增 `tests/deltap_relax/{INPUT,KPT,STRU,README.md}`
- 新增 `docs/superpowers/specs/2026-08-01-deltap-esolver-refactor-r5-test-coverage.md`
- 刷新各用例目录 `.log` 基线（gitignore，不入库）

### Bug/fix list update
- Fixed（R5）：DeltaPOperator 构造空指针守卫（force/relax 路径首个必崩点）。
- Open：relax force 路径 double-free（`cal_force_stress` OMP 区，混合基组 nlm 越界读，
  重构前 `85b2af322` 引入）；LCAO 2-rank 方阵网格限制（`cbb37b7ae` 引入）；
  PW 未接 target/约束矩阵文件；PW total 模式假 total（均历史已知）。

### Next steps
1. 修 `cal_force_stress` 越界读 → 复跑 deltap_relax → run_fd.sh FD 验收（C-02）。
2. 补跑 gdir=1（deltap_compare）新二进制基线（total_0.0 已在 R5 完成）。
3. PW 接 target/约束矩阵文件 + total 模式统一（F13/F14）。
4. P01–P18 用例（6beb70bc3）纳入 CI 脚本。

---

## 2026-08-01: 最新两 commit 评审 + 后续 TODO 汇总

### What was done
评审 `b825fed52`（R1-R4 重构主体）与 `139380f64`（R5 测试+修崩），输出完整评审意见与
分级 TODO 清单（P0 修 bug / P1 功能补齐 / P2 测试验证 / P3 增强），见
`2026-08-01-deltap-commit-review-and-todo.md`。源码未动。

### 评审结论
- 两 commit 均可合入：A/B 逐字节保真证据充分（每轮 diff + test_C_I 能量锚点），
  既有 bug 与回归划分清晰，文档符合规范。
- 遗留观察项（非阻塞）：total 模式无旧基线可 A/B（仅靠逐行比对）；PW γ 跨 rank
  一致性未核对。

### TODO 汇总（详见评审文档 §2）
- **P0**：① `cal_force_stress` nlm 越界读 → relax → FD 力验收（C-02）；
  ② C-01~C-20 未关闭项逐条核对（C-01 dp_escon rank0、C-12/13 relax λ 重置等）
- **P1**：③ PW 接 target/约束矩阵文件；④ PW total 模式统一；⑤ PW γ 跨 rank
  一致性核对；⑥ LCAO 2-rank 方阵网格限制（C-06）
- **P2**：⑦ P01–P18 纳入 CI；⑧ gdir=1 / total 新基线；⑨ B16 Hungarian 确定性
  运行时诊断；⑩ HPC 跑 P02/P09 + F3 备忘录定稿
- **P3**：⑪ `compute_S_dk_link` 接线或删除；⑫ BTO W90 全量验证

### Files modified this round
- 新增 `docs/superpowers/specs/2026-08-01-deltap-commit-review-and-todo.md`；更新本文档。

---

## 2026-08-01: 提交评审（b825fed52 + 139380f64）与 TODO 分级

### What was done
对 R1–R4 重构 commit（`b825fed52`）与 R5 commit（`139380f64`）做完整评审：
逐文件 diff + 与重构前基线（`6beb70bc3`/`aeb9a0f9c`）行为比对 + MPI/边界路径推演。
完整评审意见见 `2026-08-01-deltap-commit-review-and-todo.md`。

### 评审结论
- 总体：方向正确、实现质量良好，**无 P0**；净删 ~850 行、单测 16/16、A/B 冒烟一致。
- 主要发现（均非回归，多为既有行为或遗留）：
  1. LCAO `sync_lambda` Bcast 后未写回 operator（与 PW R4 修复不一致）→ 非 rank0 λ/escon 可能不一致。
  2. PW `deltap_init` 每离子步在 `before_all_runners` 重复执行 → 状态重置、λ 归 `lambda_init`，
     与 LCAO（惰性 init + reset）语义不一致。
  3. PW γ 测量跨 rank 一致性未核对（R4 遗留）。
  4. force 路径双释放（既有，R5 已记录）为 P1 专项。
  5. `DeltapState::lambda_eff` 死字段；target 文件 EOF 不校验；PW 无 on_phase2（均 P2/P3）。

### TODO 汇总（详见评审文档 §3）
- P0：无。
- P1（4 项）：T1 LCAO sync_lambda 写回；T2 PW init 惰性化；T3 PW γ 跨 rank 核对；
  T7 force 路径双释放修复（C-02 专项）。
- P2（4 项）：T4 lambda_eff 死字段；T5 PW on_phase2 统一；T6 target EOF 校验；T8 PW 文件/约束/total 接线。
- P3（5 项）：T9 注释修正；T10/T11 空 vector 防御；T12 注释规则；T13 用例断言/CI。

### Files modified this round
- 新增 `docs/superpowers/specs/2026-08-01-deltap-commit-review-and-todo.md`
- 本 dev-log 追加本节

### Next steps
1. T1（LCAO sync_lambda 写回）+ T3（PW γ 跨 rank 核对）可合成一次 MPI 一致性小迭代，
   2-rank/4-rank 实跑验收。
2. T2（PW init 惰性化）随 relax/多离子步支持一起做。
3. T7（force 路径）为最大专项：nlm 布局统一 + 长度守卫 + H_HK/∂τ/∂R 力项 + run_fd.sh 验收。
4. T4–T6、T9–T13 为清理项，可随日常迭代顺手合入。

---

## 2026-08-01: MPI 一致性迭代（T1 LCAO λ 写回 + T3 PW γ 同步）

### What was done
执行评审 TODO 第一轮：T1（LCAO `sync_lambda` Bcast 后写回 `dp_op` λ）与 T3
（PW `compute_gamma` 后按 rank0 Bcast γ），合成一次 MPI 一致性小迭代。源码改动
2 文件，详见 `2026-08-01-deltap-mpi-consistency-t1-t3.md`。

### 验收结果
- 单测 16/16；PW 1-rank 与 R5 基线逐字节一致（T3 对 NPROC=1 no-op）。
- PW 2-rank：per-rank 诊断证明两 rank escon/γ 完全一致；rank0 输出与 1-rank 基线
  浮点噪声内一致；最终无诊断复跑与带诊断复跑逐字节一致（确定性）。
- LCAO 4-rank（deltap_bn_test 方阵网格）：per-rank 诊断证明四 rank λ 完全一致
  `(3.262e-06, -3.501e-06)`；P2 iter=11 drho=6.92e-06 与 R5 记录一致；P1 轨迹比
  旧日志更平滑（消除旧 rank 间 λ 不一致导致的 iter=2 扰动）。
- h2o_lcao 4-rank 崩溃排查：stash 掉改动后旧二进制同样在进程 1 静默 exit=1 →
  **既有问题**（非本次引入），与 LCAO 2-rank 方阵限制（`cbb37b7ae`）同族。

### TODO 状态更新
- **T1 ✅ 完成**（LCAO sync_lambda 写回）；**T3 ✅ 完成**（PW γ rank0 Bcast）。
- T2（PW init 惰性化）、T7（force 路径专项）待做；T4–T6、T9–T13 为清理项。

### Files modified this round
- `source/source_esolver/esolver_ks_lcao.cpp`（T1）
- `source/source_pw/module_pwdft/deltap_pw.cpp`（T3）
- 新增 `docs/superpowers/specs/2026-08-01-deltap-mpi-consistency-t1-t3.md`；本 dev-log 追加本节

### Next steps
1. T2（PW init 惰性化 + 每离子步 reset）随 relax/多离子步支持推进。
2. T7（force 路径）最大专项：nlm 布局统一 + 长度守卫 + H_HK/∂τ/∂R 力项 + run_fd.sh 验收。
3. 观察项：PW γ 测量 nproc 敏感性（~0.02%）如影响数值基线再评估。
4. 清理项 T4–T6、T9–T13 随日常迭代合入。

---

## 2026-08-02: T1+T3 迭代（d983206a1）严格评审 + TODO 修订

### What was done
对 T1+T3 MPI 一致性迭代做批判性评审，输出 `2026-08-02-deltap-mpi-consistency-review.md`。
源码未动。

### 评审结论（五条批评）
1. **T3 验收同义反复**：Bcast 后各 rank γ 必然一致，缺 pre-fix 不一致证据；
   `unkdotp_G` 本有 POOL_WORLD Allreduce，T3 可能修的是不存在的 bug。
2. **KPAR>1 未分析（真风险）**：`bcast_double` 硬编码 MPI_COMM_WORLD root=0；
   pool 分 k 时 pool0 的 γ 完整性未验证，若无完整 γ 则 T3 传播错值；无守卫。
3. **T1 因果归因弱**：旧日志 iter=2 扰动跨重构，变量不唯一；缺 pre-fix LAMDBG。
4. **nproc 敏感性被回避**：并行基线=rank0 值后不复现串行基线，CI 策略未定。
5. **h2o_lcao 4-rank 崩溃分类不充分**：无 backtrace 即归入 `cbb37b7ae` 同族。
正面：stash 对照规范、单测 16/16、1-rank 逐字节保真、文档合规。

### TODO 修订（D 系列，替代 T2/T7 二选一）
| # | 事项 | 优先级 |
|---|------|--------|
| D1 | KPAR>1 守卫或 γ 完整性分析 | P0（最优先） |
| D2 | h2o_lcao 4-rank 崩溃 backtrace 分类 | P0 |
| D3 | T1/T3 补 pre-fix 证据或改措辞为"防御性加固" | P1 |
| D4 | nproc 基线策略定稿（CI 固定 nproc；escon 差异定性） | P1 |
| D5 | T7 force 专项三步：(a) nlm 修复→relax 不崩；(b) FD 验收；(c) H_HK/∂τ/∂R 力项（C-02 收尾） | P0（欠账后启动） |
| D6 | T2 PW 惰性 init 并入 D5(a)（无 T7 无消费方） | — |

### Files modified this round
- 新增 `docs/superpowers/specs/2026-08-02-deltap-mpi-consistency-review.md`；本文档追加本节。

---

## 2026-08-02: MPI 一致性 commit（d983206a1）评审 + D1–D6 修订

### What was done
评审 `d983206a1`（T1 LCAO λ 写回 + T3 PW γ 同步）：逐行 diff + 调用链推演 +
与上轮验证记录交叉核对。完整评审意见见
`2026-08-02-deltap-mpi-consistency-review.md`。源码未动。

### 评审结论
- 总体：可保留，无回归（PW 1-rank 逐字节一致、单测 16/16、跨 rank 一致经实跑证明）。
- 正面：T1 写回幂等语义正确；rank0-wins 事实源契约两端统一；验证方法学扎实
  （临时诊断→证明→移除、确定性复跑、stash 对照归因）；文档规范。
- 五条批评：
  1. C1 PW γ Bcast 用 MPI_COMM_WORLD、LCAO 用 POOL，通信域不统一；`unkdotp`
     的 KPAR=1 注释与 2-rank(KPAR=2) 实跑矛盾，约束未固化。
  2. C2 `sync_lambda` 只覆盖同步模式；内循环 `inner_loop` 的 `set_lambda`
     （deltap_scf.cpp:210,235）不走同步，多 rank 内循环从未验证。
  3. C3 LCAO 侧只验 λ 未验 escon/γ_report（依赖 module_deltap 内部 Bcast，
     缺实跑断言）。
  4. C4 2-rank PW 数值基线未固化（γ 差 0.02%、escon 差 7e-6 Ry），nproc 敏感
     性未立项追根因。
  5. C5 临时诊断已删，无持久化跨 rank 一致性校验，MPI 冒烟未入 CI。

### D1–D6 修订 TODO
| ID | 级别 | 事项 | 状态 |
|---|---|---|---|
| D1 | P1 | 统一 PW/LCAO 同步通信域（POOL）+ 显式化 KPAR/psi 布局约束（修正 `unkdotp` 陈旧注释） | 待做 |
| D2 | P1 | 内循环路径 λ 同步下沉（`inner_loop` 的 `set_lambda` 后接 `sync_lambda`） | 待做 |
| D3 | P2 | LCAO 4-rank 补 escon/γ_report per-rank 断言（闭环 T1 验收） | 待做 |
| D4 | P2 | 固化 2-rank PW 参考值 + nproc 敏感性根因专项 | 待做 |
| D5 | P2 | 跨 rank 一致性校验沉淀为可复用诊断 + MPI 冒烟入 CI | 待做 |
| D6 | P3 | `f_en.dp_escon` rank 守卫/注释 + 空 λ vector 防御统一 | 待做 |

### Files modified this round
- 新增 `docs/superpowers/specs/2026-08-02-deltap-mpi-consistency-review.md`；本 dev-log 追加本节

### Next steps
1. D1+D2+D3 合成一次 MPI 迭代：通信域统一 + 内循环同步 + LCAO escon/γ 断言。
2. D4/D5 随测试轮推进（2-rank 参考值、一致性诊断、CI 冒烟）。
3. D6 清理项随日常迭代合入。

---

## 2026-08-02: D1–D6 修订实施（按 2026-08-02 评审 TODO）

### What was done
按 `2026-08-02-deltap-mpi-consistency-review.md` 的 D1–D6 全部落地：
- D1 PW KPAR=1 守卫（`GlobalV::KPAR>1` → WARNING_QUIT）+ 通信域注释统一
  （KPAR=1 时 POOL_WORLD==MPI_COMM_WORLD）+ `unk_overlap_pw.cpp`/`deltap_pw.h`
  注释修正（顺带闭合 T9）。
- D2 `DeltapScfSolver::apply_lambda` 统一同步出口，覆盖内循环 trial/final λ。
- D3 LCAO 4-rank escon/γ per-rank 断言（临时诊断实跑后移除）。
- D4 固化 2-rank PW 参考值 + nproc 敏感性定性（浮点噪声，非缺陷）。
- D5 PW Bcast 前一致性回归守卫 + `tests/deltap_mpi_smoke/run.sh` 冒烟。
- D6 两处 `sync_lambda` 空 λ 防御 + 两处 `f_en.dp_escon` 契约注释。
详见 `2026-08-02-deltap-d1-d6-revision.md`。

### 验收结果
- 单测 16/16；PW 1-rank 与 R5 基线逐字节一致；PW 2-rank 0 divergence 告警、
  与上轮输出逐字节一致；LCAO 4-rank P2 iter=11 锚点不变、40 个 escon 值每
  个恰出现 4 次（4 rank 每迭代全一致）。
- KPAR 负向测试：`kpar 2` → WARNING_QUIT（exit=1）。
- MPI 冒烟脚本端到端 PASS（PW 2-rank + LCAO 4-rank）。

### TODO 状态更新
- D1 ✅ / D2 ✅ / D3 ✅ / D4 ✅（定性 + 参考值）/ D5 ✅（守卫 + 脚本，CI 接线
  待 runner 环境）/ D6 ✅。
- 后续：T2（PW init 惰性化）、T7（force 路径专项）、D4 根因（可选）、冒烟入 CI。

### Files modified this round
- `source/source_pw/module_pwdft/deltap_pw.{cpp,h}`、`source/source_esolver/deltap_scf.{cpp,h}`、
  `source/source_esolver/esolver_ks_lcao.cpp`、`source/source_esolver/esolver_ks_pw.cpp`、
  `source/source_io/module_unk/unk_overlap_pw.cpp`
- 新增 `tests/deltap_mpi_smoke/run.sh`
- 新增 `docs/superpowers/specs/2026-08-02-deltap-d1-d6-revision.md`；本 dev-log 追加本节

### Next steps
1. 提交本轮改动；`center/INPUT` 与杂散 `STRU.cif` 不提交。
2. 冒烟脚本接 CI（需 MPI+赝势 runner）。
3. T2（PW init 惰性化，随 relax 支持）、T7（force 路径）继续推进。

---

## 2026-08-02: D1–D6 提交前评审反馈处理

### What was done
按提交前评审修正 2 个阻塞项 + 闭合 1 个覆盖缺口：
- 阻塞项 1：`deltap_pw.h` 注释恢复 "Called once"（核实 `before_all_runners`
  在 `driver_run.cpp:67`、离子步循环外，每 run 一次；此前按 T9 改为 per
  ionic step 属错误推断）。
- 阻塞项 2：`tests/deltap_mpi_smoke/run.sh` 的 `set -e` 缺陷——`run_case`
  失败时提前终止脚本，改调用处 `|| true` 累计失败；负向测试验证两个用例与
  FAILED 摘要均执行。
- 缺口 3：D2 内循环路径补 4-rank 实跑（`test_stru_target`，inner_nmax=3，
  临时副本运行），`inner loop done` 出现、无 divergence 告警；该用例已入
  冒烟脚本（三用例全 PASS，repo 无污染）。
- 小观察记录：D5 守卫每次 γ 测量多一次 world Allreduce，被守护路径实测
  不发散——可接受现状，降级 debug-only 列为 TODO。

### 验收
- 冒烟脚本三用例 PASS：PW 2-rank、BN 4-rank、内循环 4-rank；负向（错 marker）
  FAIL 摘要与 exit=1 正确。
- 单测 16/16、PW 1-rank A/B 逐字节一致（此前已验证，注释/脚本改动不影响）。

### Files modified this round
- `source/source_pw/module_pwdft/deltap_pw.h`（注释纠正）
- `tests/deltap_mpi_smoke/run.sh`（set -e 修复 + 内循环用例）
- `docs/superpowers/specs/2026-08-02-deltap-d1-d6-revision.md`（评审反馈处理记录）
- 本 dev-log 追加本节

### Next steps
1. 提交：7 源码文件 + 两份 2026-08-02 文档 + `tests/deltap_mpi_smoke/` +
   dev-log；排除 `center/INPUT` 与杂散 `STRU.cif`。
2. D5 守卫降级 debug-only（可选）；冒烟脚本接 CI（需 MPI+赝势 runner）。
3. T2（PW init 惰性化）、T7（force 路径）继续推进。

---

## 2026-08-02: Force/Stress 开发指导文档（公式推导 + 代码审查）

### What was done
源码只读审查（deltap_lcao、deltap_force_stress、FORCE_STRESS、forces_onsite、
compute_hk_correction、deltap_common）+ 约束力/应力公式推导，输出
`2026-08-02-deltap-force-stress-dev-guide.md`。未改运行时代码。

### 核心结论
1. **实现矩阵**：LCAO 有 A1（SMO Pulay）力 + S1 应力（未验证、必崩）；
   A2（∂τ/∂R HF 项）、B（H_HK 力/应力）、C（escon λdγ/dR 记账）均未实现；
   PW 只有 onsite Pulay 力、无应力。
2. **公式分解**：F = F_KS − ρ·∂H_HR/∂R − ρ·∂H_HK/∂R + λ·dγ/dR；B/C 响应项
   仅在 H_c=λδγ/δρ 时相消（H_HK 近似满足，H_HR 不满足）→ FD 为最终裁判。
3. **B-1 根因推断**：`cal_force_stress` nlm_target 按 (nwl+1)² 分配但提取循环
   按全部 nw（多 ζ 逐一计数）→ 越界写，即 relax 崩溃/double-free 根因
   （静态分析，待 T7-a ASAN 实证）。`cal_pre_HR` 同模式多 ζ 覆盖语义丢轨道（O3）。
4. **T7 三步计划**：a) 修 B-1 + 核 C-12/13 → b) FD 验证（微分对象=E_tot+escon，
   残差即 A2 独立测量）→ c) 补 A2 + 定量 B/C → 关闭 C-02。

### Files modified this round
- 新增 `docs/superpowers/specs/2026-08-02-deltap-force-stress-dev-guide.md`；本文档追加本节。

### 2026-08-02（v2 修订）: dspin 比对修正
- 依据 DeltaSpin 源码比对（spin_constrain/cal_mw/dspin_force_stress）修订
  force/stress 指导文档为 v2：
  1. §2.3 重写：dspin Pulay-only 精确性三条件（观测量=算符 expectation/能量相消/
     约束激活）→ DeltaP ①②不满足、③可满足；
  2. A2（∂τ/∂R）提为最高优先：Born 电荷型主导力（电场焓 −E·P 类比）；
  3. FD 改双组协议：组① frozen λ（残差≈λ·dγ/dR+A2）+ 组②每位移点 λ 重收敛
     （relax 可用性判决）；
  4. 新增 §7 公式集（F1-F10）、§8 check-list、§9 TODO（T7-a→b→c→d）；
  5. 附带：建议仿 dspin magnetic-force 打印 ∂E'/∂γ=λ 诊断；dspin 自身 FD 文档
     本仓库未查到，"与 dspin 同构"不构成 FD 豁免。

---

## 2026-08-02: T7-a 实证 — B-1 nlm 越界 / B-5 跨步 UAF / B-3 λ 轨迹

### What was done
按 force-stress 指导文档 §9-T7-a 执行首轮实证修复；详见
`2026-08-02-deltap-force-stress-t7a.md`。三条独立缺陷一次修完。

### 关键结论
1. **B-1**：`snap()` ket 平铺索引 == 原子全局 `iw`（L→N→m 同构，m 为
   0,1,−1,2,−2… 序）；旧提取循环把每个 L 的非首 iw 写入块外，最后一个 L 越界
   （单 ζ 也崩，channel=3 必然 `index+3·length ≥ 4·length`）。修复 = 提取端
   对齐消费端 l²+m 协议，保持 first-ζ 通道集。
2. **O3 裁定**：`deltap_overlap.cpp:91` "Select first zeta of each l, same as
   DeltaSpin" + `nproj_per_atom_=(nwl+1)²` ⇒ γ/SMO/H_HR 全链都是 first-ζ 投影基，
   多 ζ 的 N>0 轨道不进约束投影是**设计语义**，从 bug 列表移除（记 LIMITATION）。
3. **B-5（新）**：`before_scf` 每离子步重建 p_hamilt，backend 捕获的 dp_op 悬垂
   ⇒ step2 `get_lambda()` UAF（bad_alloc/bad_array_new_length，gdb 实证）。
   修复：lambda 动态解析 + `state_.lambda_eff` 持久化（`apply_lambda`）+ 重建后播种。
4. **B-3 关闭**：λ 跨步连续（−5.5e-3 → −1.10e-2 → −1.65e-2，每步一次 GD），
   无重复/无丢失。
5. **顺带**：`cal_stress_IJR` 9→6 元越界写修复；消费端补 npol=2 DM 行尾步进。

### 验证
- relax 3 步 exit=0；ASAN relax 3 步 + cell-relax 1 步 **0 错误**；
- 单测 16/16；MPI 冒烟三用例 PASS；test_C_I 锚点能量逐字节一致。

### Files modified
- `deltap_force_stress.hpp`（B-1/stress/npol）
- `esolver_ks_lcao.cpp`（B-5/B-3）
- `deltap_scf.cpp`（lambda_eff 持久化）
- 新增 `2026-08-02-deltap-force-stress-t7a.md`；本文档追加本节。

### Next steps
- T7-b：FD 双组协议（frozen-λ + λ 重收敛；判据 5e-4 Ry/Bohr）；run_fd.sh 补 escon。
- T7-c：实现 A2（∂τ/∂R HF 项）+ λ 诊断打印 + 应力 FD。
- T7-d：P17 relax vs efield 对照。
- 记录：O3 first-ζ 为设计语义；A1 符号待 FD 实证（未验证状态维持）。

---

## 2026-08-03: T7-b 收尾 + T7-c B-7（H_HK 解析力）实现与排查

### What was done
按 `2026-08-02-deltap-force-stress-dev-guide.md` 继续 force/stress 开发。
详见 `2026-08-02-deltap-force-stress-t7b.md`（收尾）与
`2026-08-03-deltap-force-stress-t7c-b7.md`（B-7 实现与排查）。

### T7-b 收尾
1. 组② 完整 3×3 位移矩阵跑通（`run_fd.sh h2o1 0.005 1 2`）：5/9 FAIL，
   失败模式与组① 一致（x/z 大残差、y 对称零力 PASS），`script_exit=1`；
2. `tests/deltap_fd_force/README.md` 重写为双组协议文档；
3. 已补 escon 记账验证、`deltap_lambda_init_file`、h2o1 算例（T7-b 交付项）。

### T7-c B-7：H_HK 解析力（进行中，核心发现）
1. **公式**：E_HK = Re[(i/2)Σ_j Σ_n f_n W_n (C_L† S_dk C_R)_{nn}]，冻结 C 的
   HF 力 = −Re[(i/2)Σ f(W·∂T + ∂W·T)]；∂S_dk/∂R（含 bra 侧相位导数
   −2πi dk/lat0）、∂S_k/∂R（first-ζ 投影集导数块）均用 snap(cal_deri=1)；
2. **实现**：`DeltaP::compute_hk_force`（串行守卫 nproc==1+nrow==ncol）+
   静态存储（`s_stored_hk_force`）+ FORCE_STRESS fcs 汇总块并入（使
   TOTAL-FORCE 打印含 F_HK）；
3. **E_HK 交叉验证通过**：base λ* 下 E_HK=+2.5838e-3 Ry；组① O1-z ±δ
   FD 得 ∂E_HK/∂R ≈ +2.86 eV/Å，与 T7-b 隔离推断 B≈2.64 吻合；
4. **接入排错两处**：① F_HK 不进打印（getForceStress 内部打印）→ 静态存储
   + FORCE_STRESS 并入；② store 时机太晚（static 空）→ compute+store 移
   到 getForceStress 之前；
5. **未决（排查中）**：z 方向 uniform −2.24e-3 Ry/Bohr 偏移（x/y 精确吻合
   f_hk，z 不吻合；∑F_z 不守恒）——需对比 with/disabled 运行的
   force_deltap 与标准力分量定位。

### Files modified
- `deltap.h`/`deltap_wannier.cpp`（compute_hk_force 实现，含临时 hkdbg 打印）
- `deltap_lcao.h/.cpp`（s_stored_hk_force/e_hk 静态）
- `esolver_ks_lcao.cpp`（cal_force 接入 + [DeltaP HK-force] 诊断）
- `FORCE_STRESS.cpp`（fcs 并入 f_hk；临时 fsdbg 打印与 `if (false)` 待清理）
- `tests/deltap_fd_force/README.md`（T7-b 双组协议文档）
- 新增 `2026-08-03-deltap-force-stress-t7c-b7.md`；`t7b.md` 补 §3.5

### Next steps
- 定位并修复 z uniform 偏移（见 t7c-b7 文档 §3.3/§6）；
- 清理临时调试代码；组① O1-z FD 复验（期望残差降 B 项量级）；
- A2（∂τ/∂R）+ τ 单位决策（B-6 BLOCKER）；应力 S1；MPI 串行-only 记录。

### 2026-08-03（续）：z-shift 根因定位 —— ABACUS 净力修正 vs f_hk 不守恒
- **定位**：`FORCE_STRESS.cpp` 力汇总末尾 `fcs(iat,i) -= sum/nat`（gate/
  efield 关闭时）对总力做均匀修正；Σ_z f_hk = +6.728e-3 → sum/nat =
  +2.2427e-3 恰为观察到的 uniform z 偏移；x/y Σ=0 故精确吻合。
- **证据链**：启用/禁用两版 f_hk 与 force_deltap 逐位一致、同二进制两次
  运行逐位一致、禁用 compute_hk_force 后回基线、ASAN 0 错误。
- **真问题**：f_hk z 分量不满足平移不变性（Σ_J F_Jz ≠ 0）。候选：
  (a) S_dk 相位项 ∂phase/∂R_bra 缺补偿；(b) E_HK 定义本身非平移不变。
  需整体平移数值实验区分。详见 `2026-08-03-deltap-force-stress-t7c-b7.md`
  §3.3/§6。

### 2026-08-03（续2）：判据实验①② + 相位链 g==0 缺陷修复（T7-c B-7 闭环）
- **判据①（整体平移 z，gdir=3）**：∂E_HK/∂Δ_z = −0.115 Ry/Bohr vs
  −∂escon/∂Δ_z = +0.0074 Ry/Bohr —— 差 15.5× 且异号 → **解读 (b)（C 项
  补偿）证伪 → (a)（实现漏项）成立**。E_HK uniform 敏感性被精确量化 =
  π·dk/lat0·Re(Σ f W T)（两处实验均精确吻合）。
- **判据②（gdir=1，KPT 2×1×1，平移 x）**：∂E_HK/∂Δ_x = −0.100 Ry/Bohr，
  ΣF_HK,x ≈ +0.103 —— 机制沿 dk 方向跟随，无 z 专属 bug。
- **缺陷定位**：`compute_hk_force` 的 `if (g == 0.0) continue;` 把 g=0
  配对（自配对、s 通道等）的相位导数整体跳过（逐对 tacc/phaseacc/实际 U
  累积打印证实：phaseacc 总和 = −2πi·dk/lat0·T，实际 ΣU 缺失一大块）。
- **修复**：相位项与轨道导数解耦、无条件累积。修复后 ΣF_HK,z = +0.1147
  ≈ −∂E_HK/∂Δ（FD 0.1150）✓；O1-z FD 残差 5.33 → 3.35 eV/Å（SCF 侧逐位
  不变，残差变化全来自 F_HK）。
- **残差分解**：3.35 = 均值扣除摊平项（0.99，ΣF_HK,z=+2.96 ÷ 3）+ 缺项
  A2/C（≈2.37 eV/Å，O1-z）。
- **设计决策点**（待用户确认）：D-A E_HK loop 约定（+dk 位置型 vs signed
  闭合环 E_HK≡0）；D-B FD 对比协议用未扣除力；D-C 实现 A2（∂τ/∂R）与 C
  （λ·dγ/dR）；D-D 高精度验收（ecutwfc=100/ecutrho≥400）。
- 详见 `2026-08-03-deltap-force-stress-t7c-b7-continued.md`。

### Files modified（本轮）
- `deltap_wannier.cpp`：g==0 相位项修复（`compute_hk_force`）+ 临时
  hkchk/hkpair 打印（hkpair 已 `#if 0`）
- 新增 `2026-08-03-deltap-force-stress-t7c-b7-continued.md`

### Next steps
- 用户确认 D-A/D-B 后：run_fd.sh 对比协议改未扣除力；实现 A2（∂τ/∂R，
  含 B-6 τ 单位决策）与 C（λ·dγ/dR）；
- 清理临时调试打印；高精度重跑组① O1-z；MPI/ASAN 回归。

### 2026-08-03（续3）：相位 τ 单位修复（B-6 确认）+ 判据①复跑（用户评审复核）
- **用户评审**：《评审：T7-c continued 实现思路》—— 15.5× 失配 = 晶胞
  尺寸 15.87（2.4% 内吻合）= B-6 τ 单位 bug 在 `compute_S_dk` 相位里的
  体现（`tau0=get_tau()` 为 lat0 单位 ≈Å 数值，与分数步长 dkv 混用，
  相位放大 L 倍）；解读 (b) 应平反；§7-4 "trace 结构性属性"与 D-A
  （signed-dk）撤回；先做相位单位验证，再谈 A2/C。
- **实施**（`deltap_wannier.cpp`）：`compute_S_dk` / `compute_hk_force`
  相位 τ 改用 Direct 分数坐标 `taud`；相位导数因子改
  `−2πi·(latvec⁻¹·dkv)_α/lat0`（正交晶胞 = −2πi·dkv_α/(L_α·lat0)，与
  处方一致）；g==0 修复保留。与 ABACUS 参考 `unk_overlap_lcao.cpp:529`
  （`kRn = 2π(kvec_c·R − dk·tau1)`）数值等价 ✓。
- **判据①复跑（gdir=3）**：E_HK 由 +2.58e-3 → −8.63e-2 Ry（S_dk 虚数
  主导，Im(T)→−0.999）；ΣF_HK,z = +0.1147 → **−1.4e-4 ≈ 0**（冻结 C 下
  E_HK 平移不变）；∂E_HK/∂Δ_z（FD，弛豫）= −5.75e-3，∂escon/∂Δ_z =
  −7.4e-3 —— 同号、比值 0.78，"E' 原点不变"补偿未复现。
- **15.87× 预言不成立的机理**：单位修复改变 S_dk 相位本身（O 自相位
  ≈+1 → −i），Re(T_00) 塌缩 +0.743 → −0.022；相位导数 ∝ dkv_eff·Re(T)
  收缩 ~530×（含 Re(T) 额外 33×）并翻转符号。"15.5×≈15.87"是 O 恰在
  τ_lat0≈8 处的几何巧合。
- **撤回**：解读 (b) 证伪结论、§7-4 trace 结构性属性、D-A（signed-dk）。
  **保留**：g==0 修复（仍自洽）、D-B、D-D、残差分解方法论。
- **残差预算作废重排**：§6.3 "0.99 摊平 + 2.37 缺项"前提（ΣF_HK,z=
  +2.958）已不存在；O1-z 单原子在 ecutwfc=50 下 FD 仍 ~4.3 eV/Å，
  噪声+弛豫+缺项混合，不作验收依据。
- 详见 `2026-08-03-deltap-force-stress-t7c-b7-continued.md` §10。

### Files modified（本轮）
- `deltap_wannier.cpp`：`compute_S_dk` / `compute_hk_force` 相位 τ 单位
  修复（taud + latvec⁻¹ 导数因子）+ 注释更新
- `2026-08-03-deltap-force-stress-t7c-b7-continued.md`：追加 §10 复核 +
  撤回标记

### Next steps（更新）
- ecutwfc=100 + ecutrho≥400 + scf_thr 1e-8 重跑判据①与 O1-z（D-D），
  重建 A2/C 残差预算（摊平项已消失）；
- 实现 C（λ·dγ/dR，escon FD −7.4e-3 同号响应 → E' 原点敏感性主要候选）
  与 A2（∂τ/∂R）；
- 回归面重建：test_C_I 类锚点（H_c/SCF/E_HK 随相位修复全面变化）；
- 审查 compute_S_dk_link（未使用）与参考实现位置修正项是否需要补；
- 清理调试打印；MPI/ASAN 回归。

### 2026-08-03（续4）：相位修复轮评审处理 + 正确版判据①（冻结 λ 总 E' FD）
- **用户评审**：修复正确、ΣF_HK,z≈0 是核心结果；两处结论性错误需回改：
  (1) "15.87× 预言不成立"→ 应表述为"数值巧合叠加在真实单位 bug 上"
  （dkv_eff 恰按 L=15.87 收缩已确认；530× = 15.87×（单位）× 33×
  （Re(T) 塌缩），与预言机制完全一致）；(2) "E' 补偿未复现"比较对象错
  （弛豫 FD 混入 H_HR 的 ψ 响应），正确检验 = 冻结 λ 总 E' 均匀平移 FD，
  分离 ∂(TrρH_HR)/∂Δ（A2）与 ∂escon/∂Δ（C）；"C 是主要候选"是错误
  比较的推论，优先级改为先做正确版判据①，A2/C 成对定量。
- **实施**：(a) §10.2/§10.3 结论措辞回改；(b) `compute_S_dk` 相位处加
  B-6 族防护注释（τ 必须 Direct 坐标，勿混入 lat0 单位 H_HR τ）；
  (c) `deltap_force_stress.hpp` 加临时 `[hhrdbg] E_H_HR =
  Σ_I λ_I·τ_α(I)·⟨P̂_I⟩` 打印（cal_force_IJR 值块累积，与 SCF 的
  H_HR=λτP̂ 定义一致）。
- **冻结 λ 判据①结果**（组①，λ=base 收敛值，step 0.0，gdir=3）：
  ∂E'/∂Δ = **−3.254e-2 Ry/Bohr** = ∂E_H_HR/∂Δ（−2.926e-2，A2 内容）
  + ∂escon/∂Δ（−3.70e-3，C 内容），1.5% 内恒等；∂E0/∂Δ + ∂E_HK/∂Δ ≈
  +2.9e-4 ≈ 0；冻结 λ 下 E_HK FD = +1.22e-4 ≈ 解析 −ΣF_HK,z=+1.36e-4
  （10% 闭合）—— 上轮组②的 −5.75e-3 确认是 λ 漂移污染。
- **A2/C 预算**：A2 均匀力 = +2.93e-2（lat0 τ）→ B-6 分数 τ 后 +1.84e-3；
  C 均匀力 = +3.70e-3（冻结 λ，组② +7.4e-3 是 λ 漂移虚高约 2×）。
  **H_HR 与 escon 同号相加，"−E·P 对偶补偿"未在数据中复现**（用户预言
  与实测不符，如实记录）；E' 均匀分量由均值扣除消去，relax 不受影响，
  真正要验证的是逐原子 A2/C（留 ecutwfc=100 高精度轮）。
- 详见 `2026-08-03-deltap-force-stress-t7c-b7-continued.md` §10.8。

### Files modified（本轮）
- `deltap_wannier.cpp`：B-6 族防护注释（compute_S_dk / compute_hk_force
  相位处）
- `deltap_force_stress.hpp` + `deltap_lcao.h`：临时 hhrdbg E_H_HR/⟨P̂⟩
  打印（cal_force_IJR 增加可选 p_hat 参数）
- `2026-08-03-deltap-force-stress-t7c-b7-continued.md`：§10.2/§10.3 回改
  + §10.7 优先级重排 + §10.8 冻结 λ 正确版判据①

### Next steps（更新）
- A2（∂τ/∂R）与 C（λ·dγ/dR）成对实现/成对验证（§10.8 已定量均匀预算；
  逐原子预算留 ecutwfc=100 + ecutrho≥400 + scf_thr 1e-8 高精度轮，
  先重建 test_C_I 锚点再做 D-D 验收）；
- 清理调试打印（hkdbg/hkchk/fsdbg/hhrdbg）；MPI/ASAN 回归。

### 2026-08-03（续5）：B-6 修复轮（H_HR τ 单位 → 分数坐标）+ A/B 验证
- **用户评审**：A2/C 都不要先做，插入 B-6（H_HR τ → 分数坐标），顺序
  B-6 → 锚点 → A2/C → D-D；连带项（E-field 等效、bn_sampling 标定）为
  B-6 包一部分；§10.8"补偿未复现"改写为 O5 代理差距定量化。
- **实施**：三处 λτ 改 `taud`（deltap_force_stress.hpp:63/:226 +
  deltap_lcao.cpp:125，均加 B-6 防护注释）；PW 无 τ 不受影响。
- **A/B 验证**（h2o base L=15.8753、BN center L=3.615，1-rank）：
  E_H_HR **精确缩小 L 倍**（−0.4471→−0.0281，15.90×，0.15% 吻合）；
  E' 位移 = TrρH_HR 位移（99.8% 闭合）；**同步模式 λ 单步冻结 → λ 不重
  收敛**（update_lambda_gd 只做一次 GD），escon/γ 不变，E_HK 0.2% 漂移。
- **机制澄清**：λ 只依赖 λ=0 的 γ（B-6 前后相同）；内循环 BFGS 模式
  预期 λ ×L 重收敛（算符不变），未验证 = D2 缺口实测内容。
- **E-field 重推导**：F1 公式 E=−πλ/(2a)（λ Ry、a Bohr）**只在分数 τ
  下成立**；旧代码等效场强 L 倍（h2o 2L/π≈10.1×）；公式与工作值不变，
  π/2 因子仍归 F1 备忘录。
- **锚点影响**：test_C_I（λ≡0）不受影响；λ≠0 用例 E' 位移 ≈ TrρH_HR
  位移（BN center +2.7e-3 Ry、h2o +0.418 Ry），γ 轨迹可能分支翻转。
- 详见 `2026-08-03-deltap-b6-tau-unit-fix.md`；§10.8 均匀预算已回改为
  A2=+1.85e-3 / C=+3.70e-3（B-6 后冻结 λ）。

### Files modified（本轮）
- `deltap_lcao.cpp`、`deltap_force_stress.hpp`：B-6 τ → taud + 注释
- `2026-08-03-deltap-force-stress-t7c-b7-continued.md`：§10.8 回改
  （O5 定量 + B-6 后预算）
- `2026-08-03-deltap-b6-tau-unit-fix.md`：新增 B-6 轮文档
- `deltap-development-log.md`：本段

### Next steps（更新）
- 重建 λ≠0 锚点：bn_sampling 9-label results.csv、deltap_bn_test、
  relax（ecutwfc=100；test_C_I 跳过）；
- 补 D2：4-rank inner_nmax>0 冒烟，实测内循环 λ ×L 重收敛；
- A2/C 成对实现 + 成对验证（冻结 λ FD，新预算 A2=1.85e-3/C=3.70e-3）；
- D-D 高精度轮；清理调试打印；MPI/ASAN 回归。

### 2026-08-03（续6）：锚点重建轮（B-6 后生产设置）+ D2 内循环 λ×L 核实
- **执行**：commit `53f94042d`（相位修复 + B-6 + 调试打印 #if 0 包裹）；
  全部 λ≠0 锚点用例 INPUT 显式加 ecutrho 400（relax 还 ecutwfc 50→100），
  重建 bn_sampling 9-label + deltap_bn_test + deltap_relax +
  test_stru_target（4-rank 内循环）。
- **锚点内容**：E'（FINAL_ETOT_IS）+ 逐 iter λ/γ 轨迹（工件
  deltap_lambda_gamma.dat，*.dat 被 .gitignore 排除不提交）+ 分支选择
  deltap_branch.dat；results.csv 已更新（9-label 新值）。
- **轨迹要点**：λ 冻结于 iter≈11；γ 分支翻转 18–41 次/50 iter（5/9 末态
  |γ−t|≈2.6–5.8）——B-6 后同步模式约束驱动弱 L 倍，γ 目标常不可达
  （预期，非回归 bug；λ_step ×L 重标定归 F1 备忘录）。
- **D2 核实（center+inner_nmax=5）**：BFGS 内循环 λ 按 L=3.615 重收敛
  （N 原子 3.66×，1.2% 吻合；τ=0 的 B 原子不受影响）——算符不变性在
  收敛 λ 模式确认；同步模式 λ 不重收敛（B-6 轮）。test_stru_target 的
  λ 符号对 SCF 噪声敏感（±5e-3 皆可），不作 λ 量级判据。
- **relax 锚点**：3 离子步未收敛（grad 0.67 eV/Å），λ 逐步增长
  （−5.5e-3→−1.66e-2），E_HK 随 λ 增大；无崩溃（B-1 回归面 OK）。
- 详见 `2026-08-03-deltap-b6-anchor-rebuild.md`。

### Files modified（本轮）
- bn_sampling 9-label / deltap_bn_test / test_stru_target / deltap_relax
  INPUT：显式 ecutrho 400（relax 另 ecutwfc 100）
- `tests/deltap_bn_sampling/results.csv`：9-label 新锚点
- `2026-08-03-deltap-b6-anchor-rebuild.md`：新增锚点轮文档
- `deltap-development-log.md`：本段

### Next steps（更新）
- A2/C 成对实现 + 成对验证（hhrdbg 翻回 #if 1；冻结 λ FD，
  预算 A2=1.85e-3 / C=3.70e-3）；
- D-D 高精度验收（run_fd.sh 支持 ECUTWFC/ECUTRHO/SCF_THR 覆盖）；
- F1 备忘录 λ_step ×L 决策；A2/C 后清理调试打印 + MPI/ASAN。

### 2026-08-03（续7）：A2 实现验证 + 组②激活约束 FD 判决轮
- **A2 实现**（`deltap_force_stress.hpp`）：p_hat 累积转正（cal_force_IJR
  值块×DM 对角收缩），逐原子对角力 `F_Jβ −= λ_J⟨P̂_J⟩(L⁻¹)_{αβ}/lat0`
  reduce_all 前加入；应力无对应项（固定分数坐标 ∂τ/∂ε=0，F8）。
- **A2 验证（PASS，4 ppm）**：h2o1 base（λ*≠0）A2 前后 SCF 逐位不变，
  z 力差 == 公式（含均值扣除）；x/y 逐位一致。
- **组② FD（target=γ*(base)，ecutwfc=100/ecutrho=400/scf_thr=1e-8，
  全 3×3 矩阵）**：残差 0.02–0.32 eV/Å（判据 0.0129）。完整归因 =
  **O·dλ/dR（λ 响应项）**：ΔE_deltap=E_HK+E_H_HR+escon ∝ λ(R)，
  λ(R)=0.001(γ(R)−t) 随几何重导出，±δ 间 λ 变 ~1.5e-5；E' 对 λ 极敏感
  （dE'/dλ ≈ 405 eV/Ry 含 ψ 响应）。**dspin 定理前提（λ 于约束驻点，
  γ≡t）未被同步单步 GD 满足** → 残差是"代理差距×协议 dλ/dR"，非干净
  O5 定量，不能判决 A1+A2+B。
- **纯 DFT 对照（PASS）**：H1-x/O1-z FD vs 解析力残差 3e-4 eV/Å——
  标准 LCAO 力与 E 曲面一致，残差无标准力成分。
- **组① 参考（冻结 λ*，O1-z）**：残差 +0.615 eV/Å = C + ψ 响应
  （O1 自身 C≈+0.12，余为跨原子+响应）——与"组① 不严格闭合"理论一致。
- **内循环（deltap_inner_nmax>0）可用性**：bn 测试 SCF 呈极限环
  （drho 6e-4–1e-3 振荡）、位移点分支翻转、1-rank vs 4-rank 结果不同
  （E' 差 0.85 eV）——内循环判决 FD 前必须先修稳定性。
- **判决**：A1+A2+B 无直接错误证据（各分量已单独验证）；组② 现协议
  无法作 relax 判决；下一步修内循环稳定性 → 内循环组② 判决 FD。
- 详见 `2026-08-03-deltap-force-stress-t7c-a2-group2-fd.md`。

### Files modified（本轮）
- `source/source_lcao/module_operator_lcao/deltap_force_stress.hpp`：
  A2 实现（未提交，待清理 hhrdbg 后提交）
- `2026-08-03-deltap-force-stress-t7c-a2-group2-fd.md`：新增本轮文档
- `deltap-development-log.md`：本段
- `tests/deltap_fd_force/h2o1/target.dat`：临时改为 γ*(base)（工作区，
  提交时还原或说明）

### Next steps（更新）
- **修内循环 SCF 稳定性**（bn 极限环）：λ 更新与密度混合解耦/λ 阻尼，
  使 deltap_inner_nmax>0 在 ±δ 位移点可复现收敛（新阻塞，优先级最高）；
- 内循环组② 判决 FD（bn 或 h2o1+非平凡 target）：残差≈0（定理）则 C
  降级为可选增强；显著则为 O5 定量 → 决定补 C 或回算符形式；
- 组① 残差重测（C+响应预算）；清理调试打印；MPI/ASAN 回归；提交。
- **回归面**：MPI 冒烟 3/3 PASS；单测 math/gauge/common PASS；
  **smoothness 4/8 FAIL（B-6 相位约定改动致单测参考约定过期，预先存在，
  非 A2 引入，P1 TODO 待更新测试参考）**。

---

## 2026-08-03: 力求解知识更新总结文档

### What was done
沉淀 T7 专项全部认知，输出 `2026-08-03-deltap-force-knowledge-update.md`：
力求解严格分解（A1/A2/B/C/R 六项，前三项已实现验证）、九大算法难点
（D-1 观测量/算符二元性、D-2 τ 单位、D-3 H_HK 构造、D-4 dspin 定理前提、
D-5 分支离散、D-6 均值扣除、D-7 FD 噪声预算、D-8 内循环极限环、D-9 响应项）、
验证状态总表、修正后公式集 F1-F10、认知更新 7 条、剩余路线。
### 核心结论索引
- relax 正确性只需 A1+A2+B（dspin 定理，约束激活时 C+R≡0）；判决需驻点 λ 协议。
- E' 原点敏感性 = 代理差距定量（H_HR 比真 γ 大 ~8×，O5）。
- FD 判据级验收必须 ecutwfc=100/ecutrho≥400/scf_thr=1e-8。

### 2026-08-03（v2 重写）: 知识文档可读性修订
- 应反馈重写 `2026-08-03-deltap-force-knowledge-update.md` 为 v2 详解版：
  补全部名词解释（γ/Wilson loop/SMO/λ/escon/H_HR/H_HK/原点敏感性/平移不变性/
  均值扣除/驻点/组①②/egg-box/A1-R 代号/锚点）；
  状态改 ✅/❌/⏳ 三档醒目表（第 0 部分一图看懂）；
  九大难点每条按"问题/影响/对策/状态"四要素重写。无代码改动。

---

## 2026-08-03: 组② 驻点协议判决 FD —— O5 代理差距定量（结构性 FAIL）

### What was done
执行知识文档路线第 1 项（脚本级驻点 λ 组② 判决 FD，最小判决矩阵 h2o1 O1-z）：
- 验证 λ 注入路径：`deltap_lambda_init_file` + `deltap_lambda_step 0.0` 可冻结 λ（PASS，无代码改动）；
- 实测 E'(λ) 响应：∂E'/∂λ_O1 ≈ 222–224 eV/Ry（λ∈[−0.01,+0.01] 线性非零）；
  base 全分量弦斜率 404–518 eV/Ry；
- 实测 γ(λ) 响应：[rawG] 原始 γ 单调（∂γ_O1/∂λ_O1≈+0.30 base、+0.6–0.95 disp_plus），
  P3 报告 γ（target-aware 分支选择）为阶梯非单调（移位步长 >1e-3 容差）；
- 组② 驻点 FD：base/minus/plus 三几何均 |γ_report−t|<1e-3 后
  F_FD(O1-z)=−85.56 eV/Å（分支 A，λ_st(plus)=+0.002）或 −419.8（分支 B，λ_st=+0.01）
  vs F_ana=−0.7473 → **残差 84.8–419 eV/Å，判据 0.0129，FAIL 6600–32000 倍**；
- λ-leakage 闭合：残差 84.8164 = ∂E'/∂λ_O1(224.4 eV/Ry) × Δλ_st/2δ(0.3780 Ry/Å)，
  **5 位有效数字闭合**。
### 核心结论索引
- **dspin 定理 DeltaP 版前提被证伪**：λ 在约束驻点时 ∂E'/∂λ ≈ 222–224 eV/Ry ≠ 0
  （escon 观测量 γ_Wilson ≠ H_c 算符期望 ⟨Ô⟩_proxy），λ-leakage 完全主导组② 残差；
- **任何"约束激活（γ≡t）"的 relax 力都不一致**（84.8–419 eV/Å），补 C 不解决
  （约束路径 C+R≡0），出路是 O5（算符/记账形式）；
- 附带：|γ_report−t|<1e-3 停止判据不适定（分支阶梯 → 多解，E' 差 1.77 eV），
  对 γ_raw 判据结论不变（仍 FAIL）。
### 修改文件
- 新增 `2026-08-03-deltap-force-stationary-group2-fd.md`（本轮 dated 文档，177 行）。
- `deltap-development-log.md` 追加本段。
- 无源码改动（纯实验轮）；排除 `STRU.cif`。
### 回归面
- HEAD=4c446b950 不变；MPI 冒烟 3/3、单测 PASS、smoothness 4/8 FAIL（B-6 参考过期，
  P1 TODO 维持）。
### Next steps（更新）
- 路线第 1 项状态：**已执行，结构性 FAIL，O5 触发**（不是"残差≈0 则 A1+A2+B 精确"）。
- O5 决策（用户）：(a) 算符重构使 ⟨Ô⟩→γ（加强 H_HK/改 H_HR）；(b) 记账重构 escon 用
  ⟨Ô⟩（约束变为 ⟨Ô⟩=t）。下一步低配实验：临时开 hhrdbg 打印逐原子 ⟨P̂⟩/E_H_HR/λ、
  E_HK/λ vs γ_report，分解差距来源（H_HR vs H_HK）。
- D-D 正式验收暂停（约束激活场景力结构性不一致，验收无意义）；smoothness 参考更新
  等 O5 决策后与锚点重建一并处理。

---

## 2026-08-03: Tier-1 判据体系算例构建（hf / co / h2o_asym）

### What was done
按"正确性归非对称小分子"的决策，在 `tests/deltap_fd_force/` 新建三个 Tier-1
算例骨架（仅构建，未运行）：
- `hf/`：HF 沿 z 轴（键长 0.9168 Å，15.873 Å 盒中心）——非对称双原子，无分支简并；
- `co/`：CO 沿 z 轴（键长 1.128 Å）——第二候选（π 空间更重）；
- `h2o_asym/`：h2o1 的 H2 预畸变（+0.03 x, +0.05 z Å）破 C2v——3 原子覆盖的备选。
三者与 h2o1 同盒同 KPT（Gamma 1×1×2，gdir=3）；不入库 INPUT（run_fd.sh 生成，
生产设置走 ECUTWFC=100/ECUTRHO=400/SCF_THR=1e-8 环境变量覆盖）。
`tests/deltap_fd_force/README.md` 追加 Tier-1 一节（体系表 + 三项筛选协议：
γ(λ) 平滑性 / ±δ 分支零翻转 / 同步模式收敛）。

### Files modified this round
- 新增 `tests/deltap_fd_force/{hf,co,h2o_asym}/{STRU,KPT,target.dat}`
- `tests/deltap_fd_force/README.md` 追加 Tier-1 节

### Next steps
1. 运行三项筛选协议，选定判决体系（预期 hf 首选）
2. 用选定体系跑分支分解方案 B（连续性-only 重跑）终局确认

---

## 2026-08-04: Tier-1 筛选执行状态 + MPI D_I 混带 bug 定位（中断恢复快照）

### What was done
- 执行 Tier-1 三体系（hf/co/h2o_asym）筛选 3（同步收敛 base）——串行全部 PASS
  （hf 37 iter / co / h2o_asym，均 scf_nmax 内收敛，λ*≈−γ(base)）。
- 定位 **MPI 阻塞级 bug**：co/h2o_asym 4-rank 崩溃于 D_I Allreduce（MPI_ERR_TRUNCATE）。
  根因：MPI 下 `psi->get_nbands()` 返回本地带数（ncol_bands，nb=1 交错分布），
  D_I 尺寸 rank 相关（NBANDS=15 → 8/7）；shim/gdb/插桩三重证据闭合。
- 定位 **MPI 数值错误**：D_I Allreduce 交错混带，逐原子 γ 被污染但 Σγ 守恒——
  hf 4-rank γ=(−5.107,−6.831) vs 串行 (−5.909,−6.031)，Σγ −11.938 vs −11.940；
  hf MPI base 还因混带 γ 使 SCF 跑到 iter=100 未收敛。
- 定位 **串行 FFTW-OMP 卡死**（环境）：atomic_rho→recip2real 全线程屏障自旋，
  `OMP_NUM_THREADS=1` 绕过。
- **数据损失**：两次系统崩溃清空 /tmp/dp_screen（串行 base 三体系数据 +
  9 个冻结 λ 扫描运行 + shim/gdb 分析产物全丢）；仓库侧 hf MPI base（对照用）幸存。
- 状态快照落 `2026-08-04-deltap-tier1-screening-status.md`（含 P0–P3 TODO）。

### 修改文件
- 新增 `docs/superpowers/specs/2026-08-04-deltap-tier1-screening-status.md`
- `deltap-development-log.md` 追加本段
- 无源码改动（临时插桩已回退，工作树干净）

### 下一步（摘要）
1. **P0**：修 D_I MPI 路径（全局带数 + 列复制/行通信子归约），回归 = hf 4-rank γ 与串行逐原子一致；
   MPI smoke 补 NBANDS 非均匀整除用例。
2. **P1**：重跑筛选 1/2/3（串行，OMP_NUM_THREADS=1，工作区用仓库侧 gitignored 目录）。
3. **P2**：hf MPI-vs-串行 γ 对照正式化为回归锚点。
4. **P3**：run_fd.sh/README 注明 OMP_NUM_THREADS=1；结果正式落 dated 文档。

---

## 2026-08-04: 总览文档更新（取代 07-13 版）

### What was done
新建 `2026-08-04-deltap-progress-and-plan.md` 作为最新总览入口：
状态仪表盘（✅/❌/⏳ 三档）、功能可用性矩阵（标注 LCAO 多 rank 在 D_I 修复前
不可信）、07-13 后进展时间线、关键技术结论（dspin 定理/三件套归因/FD 处方/
均值扣除陷阱/B-6）、P0-P3 TODO（P0=D_I 方案 A' 修复 + 同族审计）、文档索引。
无代码改动。

---

## 2026-08-04: 力测试结果可画图数据包

### What was done
汇总 T7 专项全部力测试数据为 `2026-08-04-deltap-force-test-results-plotting.md`：
总结论表（8 项测试 PASS/FAIL 标注）+ 12 个 CSV 数据集（D1-D12，含测试体系
结构描述、两档精度标注、判据 0.01286 eV/Å）+ 8 张建议图的图型与图注 +
数据使用注意事项（精度档位/均值扣除/协议伪差 vs 结构性 FAIL 的区分）。
核心图：D9 生产场景对比（log）、D7 E'(λ) 线性非零（∂E'/∂λ≈222-224 eV/Ry）、
D8 驻点判决（84.8-419 eV/Å，λ-leakage 5 位闭合）。无代码改动。

### 2026-08-04（v2）: 可画图数据包按读者分层重写
- `2026-08-04-deltap-force-test-results-plotting.md` v2：第 1 部分面向材料应用
  用户（图 U1 场景力误差/U2 H2O 偶极 vs 实验 1.838 vs 1.855 D/U3 BN 零刚度
  物理发现/U4 可用性矩阵 + 3 条 FAQ：能量可用力不可用、旧 λ 重标定、KPAR=1 限制）；
  原 12 数据集移入第 2 部分开发者附录（D1-D11 + 图清单 + 注意事项）。

---

## 2026-08-04: 六周开发复盘锐评 → 流程教训入库

### What was done
基于提交记录（~85 commit，06-26→08-04）做优先级倒挂复盘，六条流程教训
写入 dev log 顶部"流程教训"区（技术结论区之后）：判决性实验最先跑 /
物理未验证不保真重构 / PASS 必须注明独立参照物 / 验收用例要"恰好会失败" /
limitation 声明必须挂 TODO / 单体系证据不作数。无代码改动。

---

## 2026-08-04: 力问题解决方案与 TODO 重规划

### What was done
输出 `2026-08-04-deltap-force-resolution-plan.md`（唯一权威路线，取代分散计划）：
- 理论收拢：F_path = F_Pulay + (Γ_op−t)·(∂γ/∂R)/(∂γ/∂λ)；Γ_op=γ 时修正项
  恒零（dspin 条件正确表述）；84.8 eV/Å 残差与该式兼容。
- 三路线：A（escon 改 ⟨Ô⟩ 记账，1-2 天，预言残差 ~0.05 eV/Å）；
  B（解析 ∂γ/∂R，~1 周，严格解，副产品 C/Born 电荷）；C（弱约束产品化，兜底）。
- TODO 三阶段：Phase 0 可信面（D_I MPI / 分支判别+连续性 / smoothness /
  内循环极限环）→ Phase 1 Route A 原型 + 决策点 → Phase 2 实施验收。
- 可证伪的残差路线图：84.8 →(分支) 0.4 →(A) 0.05 →(B) <0.0129。
- 不做清单：单独补 C / 分支修复前驻点判决 / D_I 修复前用 LCAO 多 rank 数据 /
  路线定案前 D-D 验收。

---

## 2026-08-04: Route A+ 设计审阅稿

### What was done
输出 `2026-08-04-deltap-route-a-plus-design.md`（待审阅，未实施）：
三组件同改（escon=−ΣλΓ / SCF 约束变量改 Γ / 外循环 secant 校准 t_Γ 使 γ→t_γ）；
完整公式（Γ 逐原子定义、E'≡E_KS 恒等式、Pulay 代表恢复、λ-leakage 变 O(λ)）；
代码清单（module_deltap Γ 计算、deltap_scf 模式开关、外循环挂钩）；
测试计划 T0–T7 带可证伪预言（驻点残差 84.8 → ≤0.02 eV/Å）；
附带收益：分支阶梯与 SCF 解耦（分支连续性降级为外循环读数需求）。

---

## 2026-08-04: Route A+ 联动重推导（8 项）

### What was done
输出 `2026-08-04-deltap-route-a-plus-derivations.md`（待审阅）：
D1 E_eff 重推导（算符斜坡定义 E_eff=λ/(2a)，**π 消失**——旧公式的 π/2 悬案
疑似错配共轭对象所致；焓斜率口径作交叉验证）；D2 力公式全集（残差改写为
λ·dΓ/dR，驻点预言 ≤0.02 eV/Å）；D3 应力同构推导（S1 地位确认，H_HK 应力
仍缺）；D4 PES 口径修复（E'=E_KS(ψ*) 干净约束能量面）；D5 极化率链两口径
α 公式 + P10 改 E₀(μ) 曲线重合判据；D6 P17 改极化匹配协议；D7 secant 外循环
公式（含保护/兜底）；D8 不变项确认（F2/total/BFGS/力实现/FD 对象）。
验证锚点 V1-V4 + T0-T7。无代码改动。

---

## 2026-08-04: 执行 TODO 指导文档（当前唯一权威执行清单）

### What was done
输出 `2026-08-04-deltap-execution-todo.md`：Stage 0 收尾（commit D_I/S_k 修复、
co f0 归因、锚点重建#2）→ Stage 1 Route A+ 串行实现（Γ 计算/状态机切换/外循环，
带文件锚点）→ Stage 2 串行判决 T1-T5（T3 驻点残差 ≤0.02 eV/Å 为判决点）
→ Stage 3 hk_correction MPI 修复（插在 T3 后，串行逐字节为硬约束）
→ Stage 4 锚点#3 + Tier-1 全矩阵 + D-D → Stage 5 文档清理。
含依赖图、阻塞规则、不做清单。无代码改动。

---

## 2026-08-04: D_I/S_k A' 修复验证 + co/hf MPI 逐原子 γ 对照 + 相位配对 sort bug 修复

### What was done
- **D_I/S_k A' 修复**（此前未提交的工作区改动）验证通过：
  `deltap_berry.cpp` D_I 改全局带槽位（local2global_col 映射，Allreduce 计数统一）、
  `deltap_overlap.cpp` nlm 键改全局轨道索引（iat2iwt 偏移）、5 处
  `psi->get_nbands()` → `paraV_->get_wfc_global_nbands()`。
  回归：单测 16/16（10 deltap_common + 6 esolver_dp）；MPI smoke 4/4
  （PW 2-rank、BN 4-rank、**co 4-rank 奇数 NBANDS=15**、inner-loop 4-rank）。
- **co smoke 路径修复**：`tests/deltap_mpi_smoke/run.sh` 中 co 用例路径
  `deltap_co_lcao` → `deltap_mpi_smoke/deltap_co_lcao`（原路径不存在导致 4 例全 FAIL）。
- **Stage 0.2 对照（λ=0，ecutwfc=100/ecutrho=400/scf_thr=1e-8）**：
  - hf：串行 γ=(-9.173,-2.767) == 4-rank 逐原子一致（六位）。
  - co：修复前串行 (-6.711,-9.209) vs 4-rank (-6.731,-9.189)，Δ=±0.020 rad 且
    Σγ 守恒（-15.920）——"总和守恒+逐原子漂移"模式复发，量级比 D_I 混带小 40 倍。
- **定位并修复残余 bug：相位配对贪心 sort 的负距离缺陷**（deltap_wannier.cpp
  "Reorder evals to match gamma_unwrapped"）：
  `min(|a-g|, 2π-|a-g|)` 在 |a-g|>2π 时给出**负**距离，贪心匹配优先选错带。
  co 的 gamma 跟踪在近简并带（-3.2573 两带差 1e-12）处 Hungarian 平局，
  串行/MPI 以 ~1e-13 输入噪声落入不同槽位 → sort 把权重配到错误的 γ 上
  （两运行 perm 相同但 γ 槽位交换）→ 逐原子 γ 差 0.02 rad。
  修复：`diff = |remainder(arg(eval) − fmod(γ,2π), 2π)|`（正确圆周距离）。
  **注意**：该 bug 在串行也存在（串行配对同样错），co 串行 γ 从
  (-6.711,-9.209) 修正为 (-6.702,-9.219) → 锚点需重建（Stage 0.3 已计划）。
- **修复后 Stage 0.2 对照**：co 串行 (-6.702,-9.219) == 4-rank 完全一致；
  hf 仍一致 (-9.173,-2.767)。逐轮 γ 轨迹也逐字节一致。

### Files modified this round
- `source/source_lcao/module_deltap/deltap_wannier.cpp`（sort 相位距离修复）
- `tests/deltap_mpi_smoke/run.sh`（co 路径 + 用例）
- 提交内容含此前 D_I/S_k A' 修复与 Tier-1 骨架/文档

### Next steps
1. Stage 0.3：锚点重建 #2（S_k 修复 + sort 修复驱动，12 用例 rc=0）。
2. Stage 1：Route A+ 串行实现（Γ 计算 / 状态机切换 / 外循环 secant）。

---

## 2026-08-04: Stage 0.3 锚点重建 #2 完成（S_k 键修复 + 相位 sort 修复驱动）

### What was done
- 12 用例全部 rc=0：bn_sampling 9-label（1-rank）+ deltap_bn_test（4-rank）+
  test_stru_target（4-rank, inner loop 3 步）+ deltap_relax（1-rank, 3 离子步）。
- 归档 `/tmp/deltap_anchor2/`：run.log + deltap_lambda_gamma.dat +
  deltap_branch.dat（12 用例）。`deltap_lambda_gamma.dat` 为 B-6 轮临时补丁
  产物（当前二进制不写），本轮从 run.log `[DeltaP P*]` 行重新提取轨迹替换。
- `tests/deltap_bn_sampling/results.csv` 重新生成（9-label 新锚点）。
- **关键差异（vs B-6 时代锚点）**：修复后 9-label 末态 |γ−t| 全部 <0.13 rad
  （B-6 时代 5/9 为 2.6–5.8 rad），λ 衰减到 ~1e-6（B-6 时代 ±2.2–2.7e-3），
  E_tot label 间差 <1e-3 eV（B-6 时代 ~0.21 eV）。约束自洽恢复——相位配对
  sort 负距离 bug 使近简并带权重配错带、残差方向错，修复后 λ→0、γ→target。
- bn_test 4-rank γ=(4.016,3.515)/λ=(8.4e-7,7.2e-6)；test_stru_target
  内循环末 λ=(1.50e-2,1.31e-2)、|γ−t|=6.7e-3；relax 3 离子步 E 单调降
  −483.57→−485.40→−487.31 eV，λ 增长到 −2.38e-2，γ 恒 ~(−7.95,−2.38)。

### Files modified this round
- `tests/deltap_bn_sampling/results.csv`（9-label 新锚点）
- `docs/superpowers/specs/2026-08-04-deltap-anchor2-s-k-rebuild.md`（本轮 dated 文档）
- 仓库内 9-label `deltap_lambda_gamma.dat` 陈旧轨迹已用新鲜提取替换（gitignored）

### Next steps
1. Stage 1.1a/b：`deltap.h` 加 `gamma_op_` + `compute_operator_observable()`；
   `compute_gamma_scf` 顺带累加 Γ_I^HR。
2. Stage 1.1c/d：`compute_hk_correction` 按原子拆 Γ_I^HK；T0 对照
   （per-k vs 实空间 p_hat <1e-10，不一致即停）。
3. Stage 1.2/1.3：observable 状态机切换 + 外循环 secant。

---

## 2026-08-04: Stage 1 Route A+ 串行实现完成（Γ 计算 + 状态机 + 外循环 secant）

### What was done
- **1.1 Γ 计算（module_deltap）**：
  - `deltap.h`：成员 `gamma_op_`/`gamma_op_hk_`，`compute_operator_observable()`
    （返回 Γ_HR+Γ_HK 组合向量）、`gamma_op_hk()`、`compute_gamma_op_hk()`；
    `compute_hk_correction` 签名加 `const elecstate::ElecState* pelec`。
  - `deltap_wannier.cpp`：Γ_I^HR = τ_α(I)·Σ_kw Σ_n f_n·w_In（物理 k 点，
    `j < nppstr_-1` 排除包裹副本）；Γ_I^HK 按原子拆出（−0.5·Im[Σ_j Σ_p
    f_p·w_IJ[p][iat]·T_diag[p]]）。
  - **T0 通过**：per-k ⟨P̂⟩ == 实空间 hhrdbg，12 位全同
    （7.199716499951 2.140887285468 2.140887285237）；Γ_I^HK 与 E_HK 自洽。
- **1.2 状态机（deltap_scf）**：`observable_mode`（operator/gamma，默认 operator）；
  `scf_observable()/scf_target()` 选择 Γ/t_Γ 或 γ/t_γ；INPUT `deltap_observable`
  + 非法值检查；PW 固定 gamma 模式（无 Γ 实现）。
- **1.3 外循环 secant**：`t_Γ^(k+1)=t_Γ^(k)+κ·(t_γ−γ)`；κ 首轮 1、
  后续 Δt_Γ/Δγ clamp [0.3,3]；|Δt_Γ| 限幅 0.5 rad；连续 2 步发散 κ 减半、
  3 步 WARNING 保持。relax 走 `reset_ionic_step`，单点走 `iter_finish`
  （conv_esolver 由 LCAO 侧 `drho < scf_thr` 本地判定 + 每 SCF 一次守卫）。
- 打印：P3 加 Γ 列；E-field 换 `E_eff=λ/(2a)`（operator-ramp，无 π，V1 钉符号）；
  init 标注 t_Γ 初始化。

### Results
- **gamma 模式零回归**：relax 3 离子步 3044 行 DeltaP 输出逐字节一致（0 diff）；
  bn_test 4-rank P 行轨迹逐字节一致（19 行 diff 全为分支文件加载状态 + 计时）；
  center 两次独立运行逐字节一致（确定性）。
- **operator 冒烟**（h2o1/base，1-rank）：rc=0；Γ 列=Γ_HR+Γ_HK
  （7.195=3.600+3.596）；单点收敛 secant 触发一次 κ=1；E-field operator-ramp；
  首轮 |Γ−t_Γ|=12.7（t_Γ=t_γ 粗假设，预期，T4 判决）。
- 单测：deltap_common 11/11（新增 operator escon 用例）、esolver_dp 6/6。

### 关键 bug 修复（本轮）
- 单点 secant 不触发：DeltaP 块先于 `ESolver_KS::iter_finish` 执行，conv_esolver
  是过期值 → LCAO 侧本地 `drho < scf_thr` 判定。
- `compute_operator_observable()` 最初只返回 HR 部分，与注释（combined Γ）不符
  → 改为按位相加返回。

### Files modified this round（未提交）
- `source/source_lcao/module_deltap/deltap.h`、`deltap_wannier.cpp`
- `source/source_esolver/deltap_scf.h`、`deltap_scf.cpp`、`esolver_ks_lcao.cpp`
- `source/source_io/module_parameter/input_parameter.h`、`read_input_item_other.cpp`
- `source/source_pw/module_pwdft/deltap_pw.cpp`
- `source/source_esolver/test/deltap_common_test.cpp`
- `source/source_lcao/module_operator_lcao/deltap_force_stress.hpp`（hhrdbg 已 #if 0）
- 文档：`2026-08-04-deltap-stage1-route-a-plus.md`

### Next steps
1. Stage 2 判决：T1（E' 恒等式）→ T2（∂E'/∂λ）→ **T3（驻点组② 复判，判决点）**。
2. Stage 1 改动保持未提交，T3 通过后统一提交。

---

## 2026-08-04/05（凌晨）：Stage 2 T2 判定 + Γ^HK 记账修复（Route A+ 硬信号 PASS）

### 做了什么
- T2 首测：h2o1/base λ 扫描（±0.01/±0.001/0 Ry，1-rank 串行），E'(λ) 斜率
  **−13.3 eV/Ry**（O(1)）→ 按 TODO 偏离动作回 1.1。
- 归因：escon 的 Γ^HK 用 E_HK-split 对角约定，非正交 LCAO 基下实际施加的
  H_HK 算符期望需全 T·Π Gram 迹；对角约定高估 ~18%
  （探针：E_HK_conv=0.0574 vs E_HK_actual=0.0470 Ry @ λ=+0.01）。
- 修复：`compute_hk_correction`/`compute_gamma_op_hk` 的 Γ_I^HK 改为
  −0.5·Im[Σ f_p·Σ_{p'} w_IJ[p'][I]·T_{pp'}·Π_{p'p}]（逐原子实际期望）；
  escon ≡ −⟨H_c⟩ 精确，E' ≡ E_KS(ψ*) 恒等式恢复。
- T2 复测：斜率 **−0.013 eV/Ry**（判据 ≲1 的 1/80；±0.001 两点 8 位对称；
  E'(±0.01) 抛物 +1.5/+1.3 meV；变分下界恢复）。**PASS（硬信号）**。
- T1 判定：构造性恒等式（T0 12 位 + 探针），PASS。
- 回归：deltap_common 11/11、esolver_dp 6/6。

### Files modified this round（未提交）
- `source/source_lcao/module_deltap/deltap_wannier.cpp`（Γ^HK T·Π 全迹修复）
- 文档：`2026-08-04-deltap-t2-escon-hk-trace-fix.md`、TODO Stage 2 进展

### 关键 bug/修复
- **Γ^HK 记账 vs H_c 不一致（T2 首轮 FAIL 根因）**：对角 T_pp 约定 ≠ 实际
  Tr[ρ·H_sym]；非正交基 Gram 因子 Π=C_L†C_L ≠ I。修复后 E'(λ) 斜率
  −13.3 → −0.013 eV/Ry。

### Next steps
- T3（判决点）：三几何驻点 FD（冻结 t_Γ* 协议已接线：`deltap_proxy_target_file`
  + `deltap_secant off`）；预言残差 84.8 → ≤0.02 eV/Å。
- T4（外循环）：Q1 数据 dγ/dt_Γ≈0.07 → 首轮 κ=1 不足，实测 Δγ/Δt_Γ 更新 κ。

---

## 2026-08-05：F_HK 全迹对齐 + 双闭合 + T3 判决（Stage 2 判决点 PASS）

### 做了什么
- **F_HK 全迹对齐（按用户评审：先对齐再跑 T3）**：`compute_hk_force` 的
  E_HK/F_HK/U 累加从对角约定（T_pp、Π=I）扩到全迹（T_full·Π 双循环，
  Π=C_L†C_L 冻结 C 下为常数，导数链不动）。E_HK 0.05732 → **0.0471550682 Ry**
  （−17.75%，与 Gram 修正 ~18% 吻合）；FINAL_ETOT_IS 逐位不变；Γ 末态与
  T2 能量侧表逐位一致 → **力侧≡能量侧全迹**。
- **双闭合（B-7 范式，λ=+0.01 冻结）**：
  - 均匀平移 z：E_HK-FD −9.0e-5 ↔ −ΣF_HK,z −9e-5 Ry/Bohr ✓；
  - escon 总量：F_FD +0.432 ↔ −(force_deltap+f_hk) +0.4252 eV/Å（1.6%）✓；
  - 单原子 E_HK 单独 FD ✗ 4.7×——**C-响应项**（重收敛 FD = 冻结-C 解析力 +
    ∂E_HK/∂C·∂C/∂R）；B-7 的 4% 闭合是 B-6 前 τ 单位 bug（16×）掩盖的假象。
  - 总残差 ∝λ 严格线性（0.213@λ=0.01 → 0.0420@λ=0.002，比值 0.197≈0.2）。
- **修复 T3 接线断点（新发现）**：`DeltapScfSolver::inner_loop` 的 BFGS 残差
  用了 `params_.t`（per-atom 模式为空 → r=Γ−0，把 Γ 驱动到 0 而非 t_Γ*）；
  改为 operator 模式用 `scf_target`（=t_proxy=冻结 t_Γ*），gamma 模式用
  `params_.target`，矩阵模式保留 `params_.t`。
- **T3 判决 PASS**：t_Γ*=(6.698,1.977,1.977) 冻结，三几何内循环 BFGS 重收敛
  λ 使 |Γ−t_Γ*|<1e-3：F_FD(O1z)=−0.76102 ↔ F_ana=−0.7472648965 eV/Å →
  **残差 −0.0138 eV/Å ≤ 0.02 判据（84.8 → 0.0138，6100×）**。
  λ-leakage 结构 F_FD,KS=−92.92 + F_FD,escon=+92.16 相消至 −0.76（T2 平直性
  收益实证）；disp± E'(λ) 平直性复测 ✓（≤5.4e-5 eV）；λ*(R) 无分支阶梯 ✓。
- 回归：deltap_common 11/11、esolver_dp 6/6、deltap_math 3/3 PASS；
  smoothness 4/8 FAIL 为**预先存在**（B-6 参考过期，2026-08-03 已记录）。

### Files modified this round（未提交）
- `source/source_lcao/module_deltap/deltap_wannier.cpp`（compute_hk_force 全迹；
  debug 块已翻回 #if 0）
- `source/source_esolver/deltap_scf.cpp`（inner_loop 残差改 scf_target；
  FORCE_STRESS debug 块已翻回 #if 0）
- 文档：`2026-08-05-deltap-fhk-fulltrace-t3.md`（含全部数据）、TODO Stage 2 进展

### 关键 bug/修复
- **F_HK 力侧仍用对角约定（T2 修复只覆盖能量侧）**：力侧与能量侧约定错位
  ~18% ≈ 0.5 eV/Å ≈ T3 判据的 40 倍，会让 T3 残差被已知项污染 → 改为
  T·Π 全迹后双闭合与 T3 残差同时干净。
- **inner_loop 残差用 params_.t 而非 scf_target**：per-atom 模式 t 为空，
  BFGS 把 Γ 驱动到 0，T3 冻结协议下 base 几何根本不收敛到 t_Γ* → 改用
  scf_target 后 base 收敛 λ=(0,0,0)、Γ=t_Γ* 到 4.5e-4。
- **非正交基记账通用教训**：算符期望必须走 Tr[ρ·H_sym]=T·Π 全迹，对角
  T_pp 高估 ~18%（T2 能量侧 + 本轮力侧同一教训）。

### Next steps
1. **T4（外循环）**：t_γ=0.9γ_natural，secant ≤5 步 |γ−t_γ|<1e-2；
   Q1 dγ/dt_Γ≈0.07 → 首轮 κ=1 不足，须实测 Δγ/Δt_Γ 更新 κ；Q2 翻号逻辑已在实现中。
2. smoothness 单测参考值更新（B-6 约定，~0.5h）。
3. Stage 1+2 改动保持未提交，T4 通过后统一评审提交。

---

## 2026-08-05（晚）：T3 评审闭合计算 + 统一提交 + T4a/T4b 计划

### 评审结论与落实
- **T3 判决成立但需诚实标注**：残差 0.0138 eV/Å > 严格闭合判据 0.0129（超 7%）。
  判决成立（预言带 ≤0.02 内、6100× 改善），但 PASS 必须注明参照物：
  残差 = O(λ) 驻点泄漏（λ*≠0 下 F_FD 与 F_ana(λ=0) 的系统差）。
- **闭合计算（§3.7，评审公式 + 实测数据）**：
  `leak = −λ*·(dΓ/dλ)·Δλ*/(2δ) = −(−1.09e-3)(−4.15)(−1.09e-3)/0.01 = +0.0127 eV/Å`
  （λ*=1.1e-3 取整 → 0.0129 = 严格判据）。闭合率 0.0138/0.0129 ≈ 1.07 →
  **残差 ~100% 归因为 O(λ) 驻点泄漏，无未识别项**；7% 缺口 = λ* 三位小数精度
  + ΣΓ 斜率代单分量斜率的估计误差。与"λ-leakage 84.8"轮归因同族。
- **生产验收判据形式（顺带产出）**：残差 ∝ |λ*|（§3.3 实证 ∝λ 严格线性）→
  **"在 |λ*|≤λ₀ 工作窗内残差 ≤X"**，λ→0（t_Γ*=自然 Γ）残差→0 线性。
- **评审确认的优点记录**：λ-leakage 结构实证（KS −92.92/escon +92.16 相消）；
  BFGS 接线 bug 抓得准（空 target 模式经典坑）；单原子 E_HK 4.7× 失配的 C-响应
  定性 + λ 线性验证（0.213→0.042，ratio 5.13）；FINAL_ETOT_IS 逐位不变证明
  F_HK 对齐纯力侧。

### T4 修正（评审）
- **修正 1**：不直接上 t_γ=0.9γ_natural（Δλ≈1.9 Ry 暴力微扰区）。分两步：
  T4a 机制验证（0.98·γ_natural，Δγ≈0.11/ΔΓ≈1.6/Δλ≈0.4 Ry，固定几何 scf
  外循环，验证 secant 步数预言 2–4 步、κ 更新、翻号逻辑）；
  T4b 窗口测绘（0.95→0.9 逐步，记录 (t_Γ, λ*, γ, E')，终点冻结 λ FD，
  画"力残差 vs |λ*|"曲线）。
- **修正 2**：t_Γ 单步限幅 0.5 → 1.0 rad；κ 实测后改用割线预测步长
  （实测 κ≈14 超出原 clamp 上限 3，否则 ≤5 步结构性不可能）；
  需新增 scf 模式固定几何外循环驱动（secant 更新后未达 tol 则继续 SCF）。

### 行政项
- **统一提交（本条目执行）**：Stage 1 + Γ^HK Gram 修正 + F_HK 全迹 + BFGS
  接线修复 + T2/T3 文档。commit 消息："约束激活力从 84.8 → 0.0138 eV/Å，机制闭合"。

### Files modified this round
- 文档：`2026-08-05-deltap-fhk-fulltrace-t3.md`（§3.7 诚实标注+闭合计算、§5 计划）
- TODO：Stage 2 T3 诚实标注、T4 行更新（T4a/T4b + 限幅修正）

### Next steps
1. T4a（评审修正后）：secant 限幅 1.0 + κ 割线预测 + 固定几何外循环驱动 → 跑 0.98 靶点。
2. T4b：窗口测绘 + 力残差 vs |λ*| 曲线。
3. smoothness 参考值更新。

---

## 2026-08-05（深夜）：T4a 执行——外循环被"分支锚定"阻塞（判决性发现）

### 做了什么
- **T4a 前置代码**（评审修正 2，未提交）：secant 单步限幅 0.5→1.0 rad；κ 实测后
  割线预测（clamp [0.3,3]→[0.3,20]，实测 κ≈14 必须放行，否则"≤5 步"结构性
  不可能）；新增固定几何外循环驱动：`deltap_outer_nmax`/`deltap_outer_thr`
  INPUT（scf 模式首轮 λ=0 自由测量自然 (Γ_nat,γ_nat)，secant 从自然点起步；
  |γ−t_γ| 未达标则 `outer_redrive` 请求 SCF 循环继续而非终止，重武装内循环
  λ BFGS）。编译干净，单测 11/11、6/6 PASS。
- **T4a 运行**（h2o1，t_γ=0.98×γ_natural，2-k 点，串行）：**协议无效**。
  λ=0 自由跑已报告 γ≈(−5.415,−3.529,−3.529)=t_γ 分支，|γ−t_γ|=5.09e-3<1e-2，
  外循环 1 步"收敛"且 λ 全程为 0——测量伪迹，非物理响应。
- **对照实验**：同 build 同 INPUT，仅 target 换回自然值 → γ 收敛 (−5.521,−3.601,
  −3.601)（与 T2/T3/冒烟一致）。两运行波函数相同（λ=0），报告 γ 差 0.105≈靶点差
  0.110（1:1 跟随）→ **per-atom γ 报告值被靶点分支锚定**（global target-aware
  branch selection 每次重锚到离 t_γ 最近的分支，量子 ~0.07–0.105 rad @ 2-k 网格）。
  原始 Wilson 总量不变（6.169556）。

### 根因与结论
- **分支锚定伪迹吞没了 0.98 靶点**（Δγ=0.11 ≈ 分支量子 0.105，低于可观测分辨率）；
  0.9 靶点在量子之上但 λ*≈1.9 Ry 暴力区（评审已排除）。**设计文档 Phase 0.3
  （分支连续性）从"T4 之后收尾"升格为"外循环可验证性的硬前置"**——读数连续性
  是 Route A+ 外循环的前提，不是后处理。

### 建议修复（Phase 0.3-lite，待评审）
1. 分支参考与 t_γ 解耦：报告 γ 锚定到上次测量值（跨步连续，W_prev_ 机制已有），
   t_γ 仅在无参考分支时初始化分支。
2. 自然参考分支：外循环前 λ=0 自由跑/加载 branch.dat 钉住自然分支；
   γ(t_Γ)=自然 γ+物理响应（斜率 ~0.07），0.98 靶点需 0.11 rad 物理移动（预言 2–4 步）。
3. 回归安全性：t_γ=自然 的运行（T2/T3/gamma 锚点）两锚一致 → 改动应为 no-op，
   需 natural-target 对照 + gamma 零回归验证。

### Files modified this round
- 代码（未提交）：`deltap_scf.h/.cpp`（outer_nmax/outer_thr/outer_redrive/
  first_pass_done/κ 割线/限幅）、`esolver_ks_lcao.cpp`（conv_esolver 重驱动）、
  `input_parameter.h`、`read_input_item_other.cpp`
- 文档：`2026-08-05-deltap-t4a-branch-anchor.md`（T4a 发现全记录）

### Next steps（待评审）
1. 批准/修改 Phase 0.3-lite 方案 → 实现 → 回归（natural-target 对照 + gamma 零回归）。
2. 重跑 T4a（0.98）→ T4b（0.95→0.9 窗口测绘，力残差 vs |λ*| 曲线）。
3. smoothness 单测参考值更新。

---

## 2026-08-05: Route A+ 版算法完整推导合并文档

### What was done
输出 `2026-08-05-deltap-algorithm-derivation-route-a-plus.md`——当前开发版本
（escon=−λΓ + Gram 全迹 + 完整力求解）的唯一完整算法文档：γ 定义与测量链、
H_c=H_HR+H_HK 定义、Γ 逐原子定义（含 Π 全迹）、E'≡E_KS(ψ*) 恒等式、
力公式全集（A1/A2/B + O(λ) 残余）、应力同构、三级 λ 调节、E_eff=λ/(2a) 新公式、
测量纪律（target-aware 不可作判据/连续性锚/未扣除力/高精度处方）、
验证状态表与 LIMITATION 5 条、历史版本数值换算。
07-12 主文档自此标记为"历史骨架"。无代码改动。

---

## 2026-08-07: Route A++ 文档评审与执行方案三层调整

### What was done
评审 `DeltaP-RouteA++混合规范严格推导与改进设计.md`，输出
`2026-08-07-deltap-route-a-plus-plus-review-and-plan.md`：
- 采纳：§1.4 定理（H_HR 是 θ_n→τ_α 代理，误差 ∝ λ·spread_I——A+ 适用域
  可计算判据）、H_HK 应力推导、PW 记账统一、⟨η⟩ 审计；
- 修正：η→1/λ*≥5× 降调为实测记录（Cauchy–Schwarz 仅给弱下界）；
  Tr[ρ·Ô_θ]=0 齐次性需数值验证（新增 V-H0）；
  **新增风险：θ_n 进哈密顿量使分支跳变改变势本身**（D2 设计约束：初始化
  锚定连续值 + 跳变冻结，新增 V-H8 SCF 稳定性测试）；
- 执行三层：基线 Route A+（T4b 并入 V-H3）/ L1 本周（PW 记账、⟨η⟩、spread）
  / L2（应力）/ L3 研究轨道（Ô_w 先行，编译开关可回退）；
- 锚点第 4 次重建推迟到 L3 全绿后一次；执行纪律 D1-D7 + 测试点 V-H0~V-H8。

### 2026-08-07（补）: 执行 TODO 落地为 T-1~T-10
- `2026-08-04-deltap-execution-todo.md` 顶部插入"当前 TODO（2026-08-07 调整后）"
  权威节：T-1 Phase 0.3-lite 分支锚定门控（先做）→ T-2 T4a' → T-3 commit →
  T-4 PW Γ 记账 → T-5 ⟨η⟩ 输出 → T-6 spread_I 输出 → T-7 V-H2/V-H5+A+ 适用域
  文档 → T-8 hk MPI → T-9 应力+V-H7 → T-10 Ô_w（开关隔离+D2 约束）。

---

## 2026-08-09: Phase 0.3-lite 冻结位移实现 + T4a' 重跑（外循环机制判决失败，根因钉死）

### What was done
- **Phase 0.3-lite 补完（frozen branch shift）**：continuity 模式 Stage B 读数从
  "最近格点→锚"改为 `avg_raw + frozen_shift`（`branch_shift_` 在 SCF 收敛时由
  `freeze_branch_ref()` 冻结自 `last_shift_`）——修复"最近格点把读数钉在锚
  ~0.005 内、吞掉物理响应"的缺陷。三 Stage-B 路径（约束/总量/逐原子）均记录
  `last_shift_`；首轮无 shift 时 fallback 到 ref_gamma_ 锚；Stage A 继续用冻结
  ref_gamma_（不随计算漂移）。gamma 模式锁定 target 锚（零回归门控不变）。
- **T4a' 重跑两轮（单任务 MPI，均到 nmax=8 自然结束）**：
  - 实验 A（内循环 max_step=0.005 原值）：λ=0 自由首测报告自然 γ ✓；frozen
    读数跟随 raw ✓（bdist 1e-3–1e-2）；物理斜率恢复 κ_O=12.3（dγ/dt_Γ=0.081）
    ✓；但外循环发散（|γ−t|∞ 0.110→0.225，WARNING×3）。
  - 实验 B（max_step=0.1 加速实验）：内循环失控（Γ_O 到 8.6、λ 到 Ry 量级、
    两个 H 报告分裂），**改动已回退**。
- 文档：`2026-08-09-deltap-t4a-frozen-shift.md`（完整数据表 + 三层根因分析）。

### Root cause（T4a' 外循环发散，三层钉死）
1. 内循环 BFGS `max_step=0.005 Ry` 限制 λ 预算 = 0.1 Ry/外循环步，0.98 靶点需
   Δλ≈0.2–1.0 Ry → Γ 追不上 t_Γ（|Γ−t_Γ| 卡 0.8–0.9）→ secant 在非松弛点
   测量，κ 翻号振荡（+12.3→−20→+10）。
2. 加速实验：单 α 线搜索无法同时驱动反号分量（O 需 λ 负、H 需 λ 正）；
   H 的 Γ_H(λ_H) 非单调（U 形，λ<−0.1 悬崖）。
3. **H 原子 Γ-proxy 退化（物理层，关键发现）**：dΓ_H/dλ_H≈0（U 形底）但
   dγ_H/dλ_H≈+0.27 强——Γ 旋钮对 H 的 γ 几乎无控制力，secant 的 t_Γ_H 代理
   结构性失效。Route A+ 外驱动合法工作区 |Δγ|≲0.03–0.05/原子（线性窗），
   0.98 靶点（Δγ≈0.11）超出。

### 验证状态
- 单测：math 3/3、gauge 4/4 PASS（smoothness 4 FAIL 既有，与本改动无关）。
- 参考 ref2（target=自然）：31 迭代收敛 γ=(−5.521,−3.601,−3.601)、λ=0，
  外循环 |γ−t_γ|∞=2.12e-3 < 1e-2 正常终止——冻结位移路径零回归。
- T-1 验收：③ λ=0 自由首测自然 γ ✓；gamma 零回归门控保持（未跑 BN 对照，
  基线存档无效，见交接记录）；② natural-target no-op 由 ref2 覆盖 ✓。

### File list（本轮新增/修改）
- `source/source_lcao/module_deltap/deltap.h`：branch_shift_/last_shift_/
  has_branch_shift_ 成员 + load_branch_ref/freeze_branch_ref/set_branch_anchor
- `source/source_lcao/module_deltap/deltap_wannier.cpp`：Stage A/B continuity
  门控、Stage B 冻结位移读数 + last_shift_ 记录、freeze_branch_ref 冻结 shift、
  SAdbg/SBdbg 取证打印
- `source/source_esolver/deltap_scf.{h,cpp}`、`esolver_ks_lcao.cpp`、
  `input_parameter.h`、`read_input_item_other.cpp`：T4a 外循环驱动
  （outer_nmax/thr、λ=0 自由首测、secant 从自然起点、κ 上限 20、限幅 1.0）
- 文档：`2026-08-09-deltap-t4a-frozen-shift.md`

### Next steps
1. **T-3 commit**：Phase 0.3-lite + T4a 前置代码 + 本轮文档（max_step=0.1 已回退）。
2. T4a' 重设计（评审 3 方案）：小靶点线性窗验证 / per-atom 内循环解耦 /
   外循环直接 γ 残差驱动。
3. 每轮 T4a 重跑后从 ref2 恢复 branch.dat（save_branch 覆盖锚）。

## 2026-08-11: T-4' γ 直驱实现 + T3' 复判（FAIL，结构性）+ T-9' branch 守卫

### What was done
- **deltap_drive 开关（T-4'）**：INPUT `deltap_drive=proxy|gamma`（operator 模式）。
  gamma 直驱 = λ 残差直接驱动报告 γ→t_γ，secant/t_Γ 翻译层退役
  （`secant_update_proxy` 短路、first-pass 门控排除、proxy_target_file 跳过）；
  **escon 记账永远 −λ·Γ**（与驱动信号无关，一行定理落点）。legacy gamma 模式
  锁定 gamma（与 branch_anchor 锁定同模式，零回归）。
- **T-9' branch.dat 写入守卫**：INPUT `deltap_branch_write`（默认 true 保持跨
  运行行为；FD/多几何设 false 防参考静默覆盖——07-30 A/B、T4a 参考被毁两案）。
- **T3' 复判（γ 驱动驻点 FD）**：三几何跑完，残差 −0.502 eV/Å = 判据 25× /
  严格闭合 39× / T3 代理版 36× 差 → **FAIL（结构性）**。
- 回归：单测 11/11 + 3/3 + 4/4 PASS（smoothness 4 FAIL 既有）；MPI smoke 4/4。
- 文档：`2026-08-11-deltap-gamma-drive-t3prime.md`。

### T3' FAIL 根因（三层，定量）
1. **γ↔λ 弱耦合（评审 Q1 数据自证）**：dγ/dλ≈−0.3 vs dΓ/dλ≈−4.2 → γ 驱动 FD
   腿需 λ* ~14× 于代理驱动 → O(λ)² 泄漏 ~200×（leak∝λ*²·dΓdλ/δ：
   代理版 0.0127 eV/Å@λ*=1.1e-3 vs γ 驱动 ~1.3 eV/Å@λ*=0.011）。
   "T3' 更干净"的前提（λ* 小）被弱耦合破坏——力一致性是记账性质，但残差
   大小是 λ*(R) 路径性质。
2. **冻结-自洽响应符号分裂**：+δ 腿内循环在冻结密度下 |γ−t|→6e-4（λ=−0.021），
   密度再平衡后自洽残差回 4.9e-3（λ 推反了）。冻结 λ 验证：dγ0/dλ0=+0.5@λ0=−0.01
   vs −0.38@λ0=−0.021——γ(λ) 非单调，与 Γ 的线性 −4.2 对比鲜明。
3. **装置教训**：首轮缺 branch.dat → 连续性锚无参考 → Stage-B 回退 target-aware
   → 报告 γ 钉在靶点（自证循环，T4a 同款）→ 伪残差驱动 λ=6.4e-3。补参考后
   base 干净（|γ−t_γ*|→9e-16、λ*=0、E' 与 T3 base 逐位一致）。
   规则：**用 γ 报告做任何判据前必须确认连续性锚已激活**。

### 历史印证
08-03 组② 驻点实验（旧记账 γ 驱动）残差 84.8 eV/Å（λ-leakage 5 位闭合）；
Route A+ 换 Γ 代理记账才到 0.0138。T3' = 08-03 换新记账重跑——新记账修 escon
恒等式，没修 γ↔λ 弱耦合本身，失败继承。驻点 FD 唯一合法协议 = Γ 代理驱动
（T3 PASS 成立）。

### File list（本轮新增/修改）
- `source/source_esolver/deltap_scf.{h,cpp}`：drive 门控（observable/target/
  init/inner_loop/update_lambda_gd/escon/secant 全路径）
- `source/source_esolver/esolver_ks_lcao.cpp`：drive plumbing + gamma 锁定 +
  branch_write plumbing
- `source/source_io/module_parameter/input_parameter.h`、
  `read_input_item_other.cpp`：`deltap_drive`、`deltap_branch_write` INPUT
- `source/source_lcao/module_deltap/deltap.{h,cpp}`：`set_branch_write` +
  `save_branch()` 守卫
- 文档：`2026-08-11-deltap-gamma-drive-t3prime.md`

### Next steps
1. **commit 本轮**（T-4' 实现 + T3' 判决文档 + T-9' 守卫）。
2. T3' 不入生产协议；T-7'（per-atom Jacobian / 自洽 λ 重触发）获新前置证据。
3. T-5' 窗口测绘改用 proxy 驱动；T-6' Ô_w 提前（评审已裁，H γ 可达性同源）。

---

## 2026-08-12: 公式重推导 + 代码评审 + 风险提示（T-6' 工作区）

### What was done
重推导当前算法完整公式链（测量/H_c 两模式/Γ 记账恒等式/驱动/力/应力/E_eff），
评审 HEAD + 未提交 T-6'（Ô_w）实现，输出
`2026-08-12-deltap-formula-review-risks.md`。核心发现：
- **R1（阻塞）**：ow 模式 F_ow 完全缺失，且 force_stress.hpp 注释谎称存在
  "compute_hk_force 'ow' branch"（实际没有）——ow 模式 H 含 H_ow 但 Pulay 力缺席；
- **R2/R3（高）**：H_ow/θ 只覆盖 string-0——多 string 网格（BN 2×2×2）仅 2/8 k
  点拿到算符；Ô_w 是 k 局域算符，应移出 link 循环按 nks 逐 k 构建
  （顺带解除方阵限制）；
- **R4（中）**：D2 跳变冻结无恢复路径（prev 不更新则永久冻结）、与 gamma
  驱动存在失配窗口、首轮裸 θ 未定锚；
- **R5（中）**：ow 模式 T2 类 E'(λ) 平直性验证未做（地基，~10 min）；
- R6（ow+应力静默缺失，建议 WARNING_QUIT）/ R8（e_w_I 取实部建议加断言）。
处置顺序：R5 → R1 → R2/R3 → R4 → V-H8/V-H3'。R1+R2 修复前 ow 数据不作证据。

### 2026-08-12（补）: T-6' 修复 TODO 落地（T-11~T-18）
- 执行 TODO 文档新增 T-6' 修复节：T-11 ow 模式 E'(λ) 平直性（R5）→ T-12
  F_ow 实现（R1 阻塞，含 force_stress.hpp 虚假注释修正）→ T-13 H_ow/θ k 局域化
  （R2/R3，顺带解除方阵限制）→ T-14 D2 冻结恢复+首轮定锚（R4）→ T-15/T-16
  （应力 WARNING_QUIT、虚部断言，并入 T-12 commit）→ T-17 V-H8 → T-18 V-H3'
  Ô_w 判决（dγ/dλ≥3 rad/Ry + γ-hold FD < 0.02 eV/Å，判决点）。

### 2026-08-12（补 2）: T-6' 实现轮收尾——R5 平直性首测 PASS 信号 + V-H8 极限环定位

#### What was done
- 落地 R1–R6/R8（见 `2026-08-12-deltap-ow-t6mode.md` §4.3）：F_ow 实现接线、
  H_ow/θ 全 string k 局域化、D2 冻结恢复 + 首轮锚定、ow+应力 WARNING_QUIT、
  Im(Γ^w) rank-0 软告警；提交前补 `compute_ow_force` MPI 防御守卫。
- **R5 首测（ow λ 扫描 ±0.01，冻结 λ）**：±0.001 收敛窗斜率
  [−0.001,0]=−0.361、[0,+0.001]=+0.395 eV/Ry，对称 λ² 抛物，
  线性系数 a≈+0.017 eV/Ry（T2 参照 −0.013 同量级，判据 ≲1 的 ~1/60）→
  **ow 记账恒等式在收敛窗成立（R5 PASS 信号）**。诚实标注：±0.003/±0.01
  四点在 50 iter 内 SCF 未收敛，只作稳定性判据不作记账判据。
- **V-H8（ow λ=+0.01 长跑 150 iter）**：未收敛（极限环，Γ/escon 稳定但
  drho 不降），**D2 跳变冻结零触发** → 不稳定性是状态依赖 H_ow 自身
  （非 2π 分支跳变）；同参数 proxy 27 iter 收敛 → ow 特有实锤。
- **λ=0 零回归**：ow vs proxy E 逐位同（−481.6973727147502 eV）、γ 自然值
  同、escon=0 同；Γ 不同为预期（不同算符自然值）。
- 回归：编译 ✅；`ctest -R deltap` 3/4 ✅（smoothness 4/8 = R9 预先存在）。

#### Key conclusions
1. **ow 记账恒等式**在收敛窗内成立（Γ^w 全 Gram 迹 + Γ^HK 记账与施加的
   H_ow/H_HK 一致）——"非正交基记账走全迹"在 Ô_w 上第二次独立复现。
2. **V-H8 判定**：H_ow 极限环不是分支跳变问题（R4 已排除），是状态依赖
   哈密顿量刚度问题——T-6' 下一主线 = H_ow SCF 稳定化（内循环冻 θ /
   混合 / θ 限幅），否则 V-H3' 在 λ*~2e-3 之外无法执行。
3. ow 的 Γ 自然值 (−19.1,−4.6,−4.6) 与 proxy (4.4,1.4,1.4) 不同是算符语义
   差异，λ=0 时 H_c=0 不受影响（E/γ/escon 全同）。

#### File list
- `source/source_lcao/module_deltap/deltap.h`、`deltap_wannier.cpp`：
  Ô_w θ 捕获（per-k）/fill_kstring/H_ow 构建/Γ^w/anchoring/D2 冻结恢复/
  compute_ow_force/R8 告警/MPI 防御守卫
- `source/source_lcao/module_operator_lcao/deltap_force_stress.hpp`：
  ow 门控（cal_stress→QUIT、力清零）+ 虚假注释修正
- `source/source_lcao/module_operator_lcao/deltap_lcao.cpp`：ow 模式
  contributeHR 门控（H_HR 不重复计入）
- `source/source_esolver/esolver_ks_lcao.cpp`、`deltap_scf.h`：
  operator_mode plumbing
- `source/source_io/module_parameter/input_parameter.h`、
  `read_input_item_other.cpp`：`deltap_operator_mode` INPUT
- 文档：`2026-08-12-deltap-formula-review-risks.md`（评审）、
  `2026-08-12-deltap-ow-t6mode.md`（本轮）

#### Next steps
1. **commit 本轮**（R1–R6/R8 + R5 首测 + V-H8 定位 + 评审文档入树）。
2. **H_ow SCF 稳定化**（V-H8 主线，T-6' 继续）：内循环冻 θ / 混合 / θ 限幅
   → λ=±0.01 收敛 → 重跑 R5 全窗做满"斜率 vs |λ|"。
3. **V-H3' 判决**（γ-hold FD < 0.02 eV/Å @ 0.98 靶点，须先过 2）。
4. R1 F_ow 闭合计算（单原子 E_ow FD ↔ 解析 F_ow，进 T-7' 前）。

---

## 2026-08-12（晚）：T-17 V-H8 SCF 稳定化（S1 冻结核）— h2o1 极限环消除

> 轮文档：`2026-08-12-deltap-ow-scf-stab-t17.md`。S0 诊断（前轮）：周期 2 极限环
> = 活算符（每 iter_finish 用活 C 重建 H_ow）在双近邻自洽解间往返（Γ_O1
> −20.304↔−20.359 @ λ=+0.01；β 只选盆）。

### 修改（T-17，S1）

- **`deltap_wannier.cpp`/`deltap.h`**：ow 算符核拆分 + 冻结。
  - 新 `compute_ow_kernel()`：渡边处从当前 ψ 构建冻结核（per-atom
    K_I[μ][n]=Σ_lm S_k·D_I 无 λ、C 快照、T_I[m][n]=Σ_lm D*·D、θ 快照），
    并缓存已施加算符 Γ^w（`ow_gamma_w_frozen_`，全 Gram 迹）；
  - `compute_hk_correction` ow 块：kernel 有效 → 冻结路径（A_C(λ)=Σλ_I·K_I
    精确缩放，无 fill_kstring/ψ 访问）；kernel 无效 → 原 live 路径（防御）；
  - `compute_gamma_op_hk` ow 块：渡边（stale||invalid）→ 重建核；否则返回
    缓存 Γ^w（记账 = 已施加算符，HG-2）；γ 报告两种 drive 均 live；
  - 渡边触发：首次测量、P2 `on_phase2`（esolver `mark_ow_kernel_stale`）、
    `freeze_branch_ref`；**D2 恢复不再重建核**（冻结 λ 扫描下算符应固定；
    否则近简并体系每 ~50 冻结步被踢 0.004→0.08）。

### 结果（h2o1，R5 全窗全部收敛）

| λ (Ry) | E' (eV) | Γ_O1 | iter |
|---|---|---|---|
| −0.01 | −481.6753785535242 | −18.534 | 39 ✓ |
| −0.003 | −481.6951438739899 | −18.926 | 36 ✓ |
| −0.001 | −481.6971248710081 | −19.036 | 36 ✓ |
| 0 | −481.6973727147502（逐位同旧） | −19.111 | 26 ✓ |
| +0.001 | −481.6971250754233 | −19.175 | 34 ✓ |
| +0.003 | −481.6951654681053 | −19.307 | 36 ✓ |
| +0.01 | −481.6752569479165 | −19.772 | 41 ✓ |

- R5 斜率：±0.001 两弦 +0.2478/−0.2476 eV/Ry → 线性系数 **a=0.000 eV/Ry**
  （旧 a=0.017；判据 ≲1，对照 T2 −0.013），λ² 曲率 b≈247.6 eV/Ry²；
- **极限环消除**：41 iter 收敛、Γ 单解逐位稳定、无 150 iter 翻跳；β=0.1 vs
  0.4 收敛到冻结解（ΔE=0.19 meV，旧盆选择 3.2 meV）；
- 零回归：ow λ=0 与 proxy λ=+0.01 均逐位一致；ctest 3/4（smoothness R9 预
  先存在）。

### BN 定位（T-17 两体系验收的诚实标注）

- BN ow λ=+0.003：S1 后 P1 达 drho<1e-3、P2 渡边正常、D2 踢消除，但 P3 密度
  在 ~0.003–0.013 小幅振荡不达 1e-8；
- **BN proxy（pre-S1 等价路径，S1 零介入）同型不收敛**（~0.003–0.007）→
  BN 不收敛 = 活 H_HK + 近简并能带（E_gap≈0.02 eV）的既有刚性，非 Ô_w/S1
  回归（gamma 模式无 H_c 16 iter 收敛，定位在 H_c）。残余问题归 S2 矩阵阻尼。

### Key conclusions
1. **S1 冻结核 = 消除 H_ow C 依赖极限环的充分条件**：渡边之间 SCF 见固定
   H_ow(λ)，λ 依赖经 per-atom 核精确缩放（内循环 BFGS 可复用）；
2. **记账一致性 HG-2 由构造满足**：Γ^w 报告 = 已施加算符（Γ^w_applied ≡
   Γ^w_measured），escon = −λ·Γ 逐点精确；
3. **γ 报告保持 live**：S1 只冻结算符构造，不触碰 drive 机制（λ 更新信号）；
4. 实测偏差（相对 S1 手记 point 5）：扫描 INPUT 全部 γ-drive，冻结不 gate
   drive（否则 T-17 验收对象不受任何影响）；γ-drive 下冻结已由 h2o1 全窗证实。
5. 通用教训：**"状态文件/算子冻结的恢复阈值若在固定约束协议下触发，会周期性
   踢回系统"**——D2 恢复只更新读数、不重建冻结算符（近简并体系实测证据）。

### File list
- `source/source_lcao/module_deltap/deltap.h`：`mark_ow_kernel_stale`、
  `compute_ow_kernel` 声明 + 冻结核成员（ow_K_I_k_/ow_C_k_/ow_T_I_k_/
  ow_theta_frozen_k_/ow_gamma_w_frozen_/valid/stale）
- `source/source_lcao/module_deltap/deltap_wannier.cpp`：`compute_ow_kernel`
  实现；`compute_hk_correction`/`compute_gamma_op_hk` ow 块冻结路径；
  `freeze_branch_ref` 标 stale
- `source/source_esolver/esolver_ks_lcao.cpp`：`on_phase2` 标 stale（P2 渡边）
- 文档：`2026-08-12-deltap-ow-scf-stab-t17.md`（本轮）

### Next steps
1. **commit 本轮**（T-17 S1 + R5 全窗 + BN 定位 + 轮文档）。
2. **T-18（V-H3' Ô_w 判决）**：h2o1 ow 全窗收敛已解锁——dγ/dλ 实测（预言
   ≥3 rad/Ry，对照 proxy 0.3）+ γ 直驱驻点 FD @ 0.98 靶点，残差 <0.02 eV/Å。
3. **BN**：S2 矩阵阻尼 / H_HK 冻结（近简并体系，ow/proxy 共同受益，独立立项）。
4. 内循环（nscf>0）+ ow 的 BFGS 残差读数冻结问题记录在案（当前无用例）。

---

## 2026-08-12 深夜——T-18（V-H3' Ô_w 判决）FAIL：dγ/dλ 实测未达预言，γ-hold 路径仍不可用

### Round summary
T-17（S1 冻结核）commit 后立即进入 T-18 判决点。本轮**零代码改动**（纯测量）：
（1）从 T-17 R5 全窗扫描提取高精度收敛态 γ（`[SBdbg]` best，9 位小数）；
（2）两次 γ-drive 驱动探针（自然靶点验证 + O1 靶点 +0.02 rad 负结果）。
结论：**预言 dγ/dλ ≥ 3 rad/Ry 未达（实测 ~0.26 大尺度、~1 量级局部且符号
翻转）→ T-18 FAIL by prediction → 0.98 靶点 FD 不执行（已知会偏离），
按 TODO 纪律回来评审，不评估 Ô_θ（L3.2）、T-7' 不提前。**

### Key results（全部收敛态、S1 冻结核）
- R5 全窗 γ(λ)：O 原子大尺度 dγ₀/dλ ≈ +0.26 rad/Ry（[−0.01,+0.01] 窗）；
  局部弦斜率 ±0.8~±1.4 且符号多次翻转 → 非单调（V-H8 必查项 FAIL）；
  H 原子 ≈ +0.17。与 proxy 的 0.3–0.5 同量级 → Ô_w 耦合增强至多 ~2×，
  远非所需 10×。
- 驱动探针 a2（O1 靶点 +0.02 rad）：内循环 BFGS（冻密度）20 步 rms 平台
  9.8e-3~1.47e-2、α 翻号，**不收敛**；λ* 停在 −0.0156（末次试验点）；
  密度弛豫后自洽 γ0=−6.400316 vs 靶 −6.379392，|γ−t|∞=2.09e-2（21× conv_thr）
  ——γ-hold 连 0.02 rad 靶点都钉不住。冻结-自洽响应分裂在 ow 模式重现且更极端
  （自洽 dγ₀/dλ ≈ +0.06，方向与靶点相反）。
- a1（自然靶点）验证通过：λ*=(0,0,0)、|γ−t|→5e-11、E' 与 t17e2 十三位一致。

### Analysis
- 预测条件未实现：θ_n·P̂_I 直接微分相位通道的 10× 耦合增强被实测否定；
  γ(Wilson 相位)对 H_ow 的响应被密度弛豫抵消，Ô_w 未改变 γ↔λ 弱耦合值域。
- 强跑 0.98 FD 的可预言残差：λ*≥0.1 Ry（乐观外推）→ leak ≥5× T3' 的 0.502
  ≥ 2.5 eV/Å（判据 125×）——已知会偏离，不跑。
- 非 S1 伪影：R5 是 S1 后唯一可收敛 ow 数据；a2 驱动探针（独立协议）交叉确认。
- 给评审的开放问题：γ 弱耦合+非单调是测量通道问题还是算符控制权限问题；
  Ô_θ 变体若仍基于 γ 报告则需先在"密度-相位响应"层面重新设计。

### File list
- `docs/superpowers/specs/2026-08-12-deltap-ow-vh3-t18.md`（本轮轮文档）
- `docs/superpowers/specs/2026-08-04-deltap-execution-todo.md`（T-18 状态更新）

### Next steps
1. T-18 FAIL 归档，等评审裁定（Ô_w 之后的路：换算符设计 / γ 报告通道重构）。
2. T-5'（窗口测绘，proxy 驱动）与 BN S2（矩阵阻尼）不受影响，可并行。
3. T-7'（per-atom Jacobian）维持原序，不因本轮提前。

---

## 2026-08-12: "物理刚度"假说与 D1–D3 判决实验设计

### What was done
针对 T-18 FAIL 的开放问题（测量通道 vs 算符权限），提出第三假说并成文
`2026-08-12-deltap-physical-stiffness-hypothesis.md`：
- **假说**：h2o1 的 γ 刚度 κ≈20-30 Ry/rad² 由极化率决定（κ_phys=(eL/π)²/α≈18.6），
  响应 0.26 rad/Ry 已贴近物理上限，proxy 与 Ô_w 同量级即证据；
- 定量链：G↔μ（F2 校准）→ κ_phys 估计 → T2 抛物线+T-18 响应联合估 κ≈30；
  三条 E_eff 候选公式张力表（(a) λ/2a 低估、(b) πλ/L、实测值更靠近 (b)）；
- 判决实验：D1（E(G) 直接拟合 κ，复用+4 个补充 λ 点）、D2（锯齿场交叉）、
  D3（γ 噪声底——T-18 非单调可能只是噪声主导的前置检查）；
- 决策树：κ∈[10,40] → 叙事修正+EFC 换锚"路径泄漏消除"+A+ 窗口产品化；
  κ≲2 → 算符权限成立，Ô_θ 重评。
无代码改动。

---

## 2026-08-13——T-5' 窗口测绘完成：0.995/1.005 双向不可达，可达域量化

### Round summary
零代码改动（纯测量 + 文档）。原协议（proxy 驱动 + secant 外循环）两向均发散
（t0995/t1005：κ=1 首轮方向错误、修正 κ 超调、λ 顶预算 0.1、SCF 破坏），
改走 T3 式冻结 t_Γ 协议（`deltap_proxy_target_file` + secant off + 内循环），
12 点全部 SCF 收敛，测得干净的可达域曲线。

### Key results（全部收敛态、连续性锚、proxy 模式）
- O 通道可达域：Δγ_O ∈ [−0.004, +0.013] rad（λ∈[−0.1,+0.1]，预算封顶）；
  0.995 侧（+0.013）比 1.005 侧（−0.004）宽 ~3×，但都达不到 0.995 靶（+0.0276）。
- H 通道死：λ_H=±0.1 下 γ_H 仅 ±0.001 rad（Γ_H U 形退化 dΓ_H/dλ≈−0.35；
  dγ_H/dλ≈±0.01）——"单侧可达域"不存在，双侧均不可达。
- 约束松弛失效：|t_Γ−Γ_nat|≳0.1 时 |Γ−t_Γ| 残差 0.08–0.55（判据 100–500×）。
- secant 外循环（proxy）对任何非自然 t_γ 发散（与 T-2 0.98 靶同族）。
- 交叉印证：ow dγ/dλ≈0.26（T-18）与 proxy 可达域 ±0.01（T-5'）一致——
  γ↔算符耦合 ~0.1 rad/Ry 量级是物理强度；换算符未改变值域。

### Analysis
γ-hold 约束的可达域问题是"算符-观测量耦合物理强度"，不是协议选择：
两条独立路径（secant 外循环 / Ô_w 换算符）均已实证关闭。LIMITATION 更新：
合法工作窗 |Δγ|≲0.01 rad/原子（O），H 通道不可用。

### File list
- `docs/superpowers/specs/2026-08-13-deltap-t5-window-sweep.md`（本轮轮文档）
- `docs/superpowers/specs/2026-08-05-deltap-algorithm-derivation-route-a-plus.md`
  §8 LIMITATION 项 1 更新（量化可达域 + Ô_w 未扩窗）
- `docs/superpowers/specs/2026-08-04-deltap-execution-todo.md`（T-5' 状态）

### Next steps
1. T-5' 完成归档；等评审裁定 T-6''/T-7' 序（开放问题偏向"算符控制权限"，
   T-5' 数据支持）。
2. T-8'（L1 三件：PW Γ 记账 / ⟨η⟩ / spread_I）可穿插。
3. Stage 3 hk MPI、L2 应力生产面顺序不变。

---

## 2026-08-13——D1+D2：κ 拟合病态判定 + 锯齿场交叉验证（物理刚度假说执行完毕）

### Round summary
纯测量轮（9 次串行 SCF ~25 min，零代码改动）：D1 冻结 λ 五点（−0.05/−0.02/0/
+0.02/+0.05，proxy）+ D2 锯齿场四点（±0.001/±0.002 a.u.，λ=0 冻结、dip_cor=1）。
结论：**D1 的 E'(G) κ 拟合病态（判据作废）；D2 直接测量 dG/dE=0.316 rad/a.u.
（低预言 3.3×，超 2× 判据）→ 物理刚度坐实且更强（α_LCAO=3.02 Bohr³、
κ_phys=60.4 Ry/rad²）；E_eff 公式 (b) πλ/L 胜出（低估 1.6–3.1×），
代码 (a) 低估 5–10×。**

### Key results
- D1：E'(λ) 曲率 b≈15–30 eV/Ry² 被 escon/Γ 通道主导（γ 通道 ~2%），E'(G) 非单值
  抛物线 → κ 拟合判据不可执行；dΣγ/dλ=+0.056 rad/Ry（线性良好）→ dG/dλ=+0.028
  rad/Ry（proxy）。
- D2：dΣγ/dE=+0.632 rad/a.u.（5 点 LSQ 残差 σ=9.3e-5 rad，线性干净）→
  dG/dE=+0.316；逐原子 O−1.58/H+1.11 rad/a.u.（反号电荷重排）；
  E'(E) 线性项 μ₀=1.94 D（实验 1.85 D，5% 吻合——偶极记账自洽）；
  E'(E) 二次项正曲率（+3.6 meV @|E|=0.001）——约束态污染，α 只能从 γ(E) 取。
- E_eff 裁决：实测 0.177 a.u./Ha（proxy ΣG）/ 0.329（ow O）；(a) 0.0333 出局，
  (b) 0.1047 胜出。代码 `E_eff` 打印待换 (b)。
- 对 T-18 的重新解读：ow 0.26 rad/Ry 相对 D2 物理上限 1/κ≈0.017 rad/Ry 已放大
  ~15×——弱耦合=体系物理（基组极化率），无算符提升空间；EFC 价值重锚"路径泄漏
  消除"（假说 §4.1 路线 2）。

### Analysis
物理刚度假说在数值体系层面成立且更强：真实场也只能以 0.32 rad/a.u. 移动 G，
推 0.1 rad 需 E≈15 V/Å（暴力）。假说与实验 α 的差距（3.0 vs 9.8）是 LCAO 紧缩
基局限，非算符失配。γ-hold 工作窗按泄漏预算反解（评审修正）：|λ*|_max≈0.4–1.6e-3
  Ry → |ΔG|_max≈1e-5–5e-5 rad——生产只允许靶点≈自然值（T-5' ±0.013 rad 仅是
  SCF 可达域）。

### File list
- `docs/superpowers/specs/2026-08-13-deltap-d1-d2-kappa-field.md`（本轮轮文档）
- `docs/superpowers/specs/2026-08-12-deltap-physical-stiffness-hypothesis.md`
  （§6 执行结果 + §2/§4 数字修正）
- `docs/superpowers/specs/2026-08-04-deltap-execution-todo.md`（状态更新）

### Next steps
1. ✅ 代码 `E_eff` 打印已换 (b)（`deltap_scf.cpp` report()，operator 模式
   `π·λ_avg/(2·a_alpha)`，gamma legacy 原样）——lamm002 重跑 E_eff
   −1.714e-2 → −5.386e-2 V/Å，FINAL_ETOT_IS 逐位一致（纯打印零回归），未提交；
2. ✅ LIMITATION §8：已按泄漏预算重写工作窗（|λ*|_max≈0.4–1.6e-3 Ry、|ΔG|_max≈
   1e-5–5e-5 rad；可达域 ±0.013 rad 仅 SCF 口径）+ E_eff 换算写死（print 已带
   响应校准注释）；
3. T-9'（branch 写守卫）随下个 commit 落地；然后 T-7'（per-atom Jacobian）；
4. D3 不再单独跑（D2 残差 σ=9.3e-5 rad ≪ 1e-3 已覆盖噪声判据）。

---

## 2026-08-13: 新旧方案通俗对比文档

### What was done
输出 `2026-08-13-deltap-scheme-comparison-plain.md`：面向材料背景读者的
通俗解说——共同测量链（Wilson 环）→ 旧方案（约束 γ、记账 −λγ，账算不符
导致能量斜/力错 84.8/靶点跟随假收敛）→ 新方案 Route A+（约束 Γ、记账 −λΓ、
E'≡E_KS 恒等式、力残差 0.0138）→ 诚实代价清单（翻译层、弱耦合窗口=物理
刚度 κ≈60、H 死通道、E_eff 换公式）→ 后续方向（Ô_w 已否、EFC 换锚泄漏消除）。
含关键数字速查表。无代码改动。

---

## 2026-08-13（补）——评审修正轮：口径对照表 + E_eff 校准注释 + 泄漏预算工作窗

### Round summary
响应评审四项要求（D1/D2 提交前）：Q1 口径对照表、Q2 E_eff 响应校准、
工作窗改按泄漏预算反解、P 系列基组重定标警示。零物理改动（E_eff 打印注释
一行，已重跑逐位零回归）。

### Key results
- **Q1 口径对照表**（写入 `2026-08-12-deltap-ow-vh3-t18.md` §1.5 与主算法文档
  §8 LIMITATION #1）：五个响应口径（ow-R5-大尺度 0.26 / ow-a2-自洽 0.06 /
  ow-D2反推 0.052 / proxy-D1-自洽 0.028 / 物理上限 1/κ≈0.017，rad/Ry）。
  "T-18 与 proxy 同量级" 仅成立在 R5-大尺度 vs 旧 proxy 混合口径；按自洽总 G
  口径 ow(0.052)=1.9× proxy(0.028)，proxy 已贴 1/κ 上限 1.6×——"无算符提升
  空间"结论明确建立在自洽总 G 口径上。密度弛豫屏蔽 80–95%（ow 冻结 0.8–1.4
  vs 自洽 0.06–0.26）。
- **Q2 E_eff 打印**：operator 模式行尾加 `[formula (b) πλ/(2a); D2
  response-calibrated ×~1.6 (proxy) / ×~3.1 (ow O), see ...]`；用户手册 §8
  输出说明同步。lamm002 重跑 E_eff −5.386e-2 V/Å（同前）+ 注释，FINAL_ETOT_IS
  逐位一致（−481.6909131438185）。
- **工作窗（泄漏预算反解，取代拍脑袋的 0.005 rad）**：T3 锚 0.0138 eV/Å @
  λ*=1.09e-3 → 斜率 12.7 eV/Å/Ry；T3' 0.502 @ 1.05e-2 → 斜率 ~48。按 0.02
  eV/Å 预算：**|λ*|_max ≈ 0.4–1.6e-3 Ry → |ΔG|_max ≈ 1e-5–5e-5 rad
  （0.01–0.1 mrad）**；评审 dλ*/dR 模型更严（~2e-6 rad）。ΔG=0.005 rad →
  λ*=0.18 Ry → leak≈2.3（T3 线性）–8.6（T3' 线性）eV/Å ≫ 0.02。**生产 γ-hold 只允许靶点≈自然值**；
  T-5' 的 ±0.013 rad 仅是 SCF 可达域。EFC（E_phys=E_tot+λ(G−t)）是大 λ 场景
  恢复力精度的唯一路径。
- **P 系列**：`2026-07-30-pseries-test-cases-design.md` §3.3 加 LCAO 极化率
  基组重定标警示（α_LCAO=3.02 vs 实验 9.8，3.3×；P01/P05 判据须用同基组参考）。

### File list
- `docs/superpowers/specs/2026-08-12-deltap-ow-vh3-t18.md`（§1.5 口径表 + §1/§5 重标）
- `docs/superpowers/specs/2026-08-05-deltap-algorithm-derivation-route-a-plus.md`
  （§8 LIMITATION #1：双口径窗口 + 口径表）
- `source/source_esolver/deltap_scf.cpp`（E_eff 打印注释，~15 行）
- `docs/deltap_user_manual.md`（§8 E_eff 公式/校准 + LCAO α 警示）
- `docs/superpowers/specs/2026-07-30-pseries-test-cases-design.md`（§3.3 警示）
- `docs/superpowers/specs/2026-08-13-deltap-d1-d2-kappa-field.md`（§5.4 窗口修正）
- `docs/superpowers/specs/2026-08-12-deltap-physical-stiffness-hypothesis.md`
  （§4.1/§6 窗口与 E_eff 状态）

### Next steps
1. 本轮（D1/D2 + E_eff + 评审修正）统一提交，commit 消息含"物理刚度假说执行
   完毕：α_LCAO=3.02、κ=60.4 Ry/rad²、E_eff 换 (b)"。
2. T-9'（branch 写守卫）随下个 commit；然后 T-7'（per-atom Jacobian，
   顺带实测 γ-hold 的 dλ*/dR 验证泄漏模型）。
3. EFC（路径泄漏消除）若立项：以本窗为基线做"大 λ 恢复力精度"判决实验。

## 2026-08-13——T-7' per-atom Jacobian：单元层 PASS，集成层 FAIL（报告 γ 锚定量化钉死内循环）

### Round summary
实现 componentwise secant（对角 Jacobian）内循环更新 + INPUT
`deltap_inner_scheme=cg|jacobi` 开关；ow a2 集成对照（cg/jacobi 两臂）。
单元层 8/8 PASS；集成层两臂内循环均不收敛——jacobi 消除 α 翻号但驱动
可观测量（连续性锚定的报告 γ）被钉在自然值附近，残差退化为常数。
顺带修复：空字符串 INPUT 值（如 `deltap_target_file  `）导致的解析期
段错误（read_sync_string 空 str_values UB）。

### Key results
- **单元层**：反号对角系统 r₁=2λ₁−1、r₂=−3λ₂+1，jacobi 1 步收敛 vs
  scalar-α 60 步不收敛（cw_ok=1 steps=1 vs sc_ok=0 steps=60）。bfgs 8/8。
- **集成层（ow γ-drive a2，O1 靶=自然+0.02 rad，inner_nmax=20）**：
  cg 复现 T-18 a2 失败签名（α 翻号 −2.35e-2→+1.17e-2→…，rms 1.13↔1.55e-2
  平台，|γ−t|=1.80e-2）；jacobi α 稳定 +0.25（max_step 钳位）**不翻号**，
  但 rms 恒 ~1.13e-2、λ_O1 爬至 +9.7e-3、**|γ−t|=2.14e-2≈靶点全量（零进展）**。
- **机制（[SBdbg] O1 轨迹）**：内循环 trial 中 raw 相位对 λ 有响应
  （−7.958…−7.977 振荡，Δraw 达 ±0.019 rad），但报告 γ 被连续性锚
  （ref_gamma_=branch.dat 自然值）钉死 −7.958±0.001——branch shift 逐
  trial 吸收 raw 移动（0→4.9e-3→1.26e-2→1.89e-2→…）。残差 r=γ_report−t
  恒 ≈−0.020±1e-3 → 任何光滑优化器不可收敛。这是 T4a 教训（锚定 γ 报告
  不可作收敛判据）在内循环的新形态，也是 T3' 评审"γ(λ) 非光滑不可逆"
  预言在冻密度层的定量确认。
- **T-7' 判定**：优化器基建 ✅（两套驱动通用）；ow γ-drive 内循环 ❌
  （可观测量解锚前不可收敛）。按"偏离即停"落档，不扩大使命。
- **空值 INPUT 守卫**：`read_sync_string` 空 str_values 时保留默认值
  （原为 UB/段错误）。验证 `deltap_target_file  ` 不再崩。

### File list
- `source/module_optimizer/bfgs.h`（componentwise 模式：per-component
  secant/max_step/自适应 γ，~100 行）
- `source/module_optimizer/test/bfgs_test.cpp`（+2 测试）
- `source/source_esolver/deltap_scf.{h,cpp}`（DeltapParams::inner_scheme + 接线）
- `source/source_esolver/esolver_ks_lcao.cpp`（p.inner_scheme 填充）
- `source/source_io/module_parameter/input_parameter.h`、`read_input_item_other.cpp`
  （`deltap_inner_scheme` INPUT）
- `source/source_io/module_parameter/read_input_tool.h`（空值守卫）
- `docs/superpowers/specs/2026-08-13-deltap-t7p-per-atom-jacobi.md`（本轮轮文档）

### Next steps
1. commit T-7'（代码 + 守卫 + 轮文档）。
2. **T-7'' 立项（机制级）**：ow γ-drive 内循环驱动可观测量改 raw γ
   （compute_gamma_raw 已接线）或冻结 branch-shift 读数；落地后重跑
   ow a2 两臂验证内循环收敛。T-18 0.98 判决仍受 |λ*|_max≈0.4–1.6e-3 Ry
   工作窗限制。
3. T-8'（L1 三件）可穿插。

## 2026-08-13——T-7'' ow γ-drive 内循环解锚：机制 PASS，收敛 FAIL（冻密度响应为负 + 强交叉耦合）

### Round summary
按评审重设验收（0.005 rad 靶点 + 检查点 1/2）实现 T-7''：内循环入口冻结
Stage-B branch shift（`freeze_branch_shift()`，不动 ref_gamma_/θ），报告从
锚钉切换为 raw 精确跟随。解锚机制验证通过；两臂内循环均不收敛，根因为
物理层——冻密度 γ(λ) 响应为负且交叉耦合强。

### Key results
- **检查点 1（raw↔shift 记账）✅**：入口 shift0 = report0 − raw0 = 0；
  全部 trial mode=frozen、best=raw（shift=0）；残差 = 真实靶点差
  （rms 初值 2.9024e-3 = 0.005/√3 精确）；退出报告 = raw + frozen_shift
  一致无跳变。
- **检查点 2（θ/Π 冻结）✅**：两臂 0 次 D2 jump；trial 只调 compute_gamma，
  不扰 compute_gamma_op。
- **收敛 ❌**：cg 翻号 rms 1.8–5.4e-3 振荡；jacobi 2-循环极限环
  3.7↔6.4e-3。SCF 级：cg |γ−t|=2.69e-3（半达成，E=−481.72649）、
  jacobi 5.93e-3（未达成，E=−481.69087）；ow_nat 自然 E=−481.69777。
- **决定性测量**：trial 0（仅 O1 λ≠0）两臂一致 dγ_O/dλ_O(frozen) =
  −1.28 rad/Ry（负）；非对角耦合≈对角（trial 0 后 H1 残差 −0.0018≈O1）。
  SCF 级本几何 −0.62 vs T-18 几何 +0.059——符号跨几何不稳定。
- **裁定**：T-6' 开放问题 → 算符控制权限问题（非测量通道）。γ-hold 冻
  密度内循环不可行；下一步 a（自洽驱动，iter_finish 每密度重驱动）或
  b（生产维持 proxy 驱动 + LIMITATION）。

### File list
- `source/source_lcao/module_deltap/deltap.h`、`deltap_wannier.cpp`
  （`freeze_branch_shift()`：仅冻 branch_shift_，~10 行）
- `source/source_esolver/deltap_scf.h`（Backend 钩子）、`deltap_scf.cpp`
  （内循环入口冻结 + shift0 记账打印，门控 operator+gamma）、
  `esolver_ks_lcao.cpp`（钩子接线）
- `docs/superpowers/specs/2026-08-13-deltap-t7pp-deanchor.md`（本轮轮文档）
- dev log Key Conclusions 条目 14 升级为"锚定三形态表 + 冻结纪律"，新增条目 15

### Next steps
1. commit T-7''（解锚 + 轮文档 + dev log）。
2. γ-hold 自洽驱动（iter_finish λ 更新，用 SCF 级残差）立项评估；验收
   T-18 同款 γ-hold FD < 0.02 eV/Å @ 小靶点。
3. 生产路径维持 proxy 驱动；LIMITATION 补 γ-drive 不可达域（T-7'/T-7''）。

## 2026-08-13——F-1 均匀 λ 冒烟：E'(λ) 平直性复跑（场模式基线，零代码）

### Round summary
场模式 P0 三件套第一件（纯测量）：h2o1 全原子 λ_I≡λ 均匀
（`deltap_lambda_init <λ>` 标量冻结），λ ∈ ±0.01/±0.003/±0.001/0 扫描，
proxy 模式复跑 T2 平直性判据。F-1 PASS，为 F-2（锯齿场对拍）建立能量基线。

### Key results
- E'(λ) 端点弦斜率 **−0.0127 eV/Ry**（判据 ≲1 的 1/80；T2 修复后 −0.013
  逐点复现）；分解线性 a=−0.0127 eV/Ry + 曲率 b=+14.3 eV/Ry²（escon 通道
  主导，D1 的 15–30 同量级）。
- 变分下界恢复：λ=0 严格极小，E'(±0.01)−E'(0)=+1.55/+1.30 meV（T2 逐位
  一致）；±0.001 八位对称（−481.6977557 = −481.6977557；13 位差 5.7e-8 eV）。
- 记账恒等式逐点精确：escon=−ΣλΓ；dΣΓ/dλ=−4.15 Ry/Ry（T2 的 −4.2 ✓）；
  dΣγ_raw/dλ=+0.053 rad/Ry（D1 proxy 自洽 +0.056 ✓）。
- E_eff 打印（formula (b)）线性：±2.693e-2 V/Å @ |λ|=0.01 ✓。
- 锚定约定：无 branch.dat 种子自由跑自然 γ=(−7.958,−2.380,−2.380)，与
  base_clean（−5.515,−3.601,−3.601）差分支量子约定，E' 12 位一致
  （7e-13 eV），不影响 F-1 判据。

### File list
- `docs/superpowers/specs/2026-08-13-deltap-f1-uniform-lambda.md`（本轮轮文档）
- `docs/superpowers/specs/2026-08-04-deltap-execution-todo.md`（F-1 状态 → ✅）
- dev log 本条

### Next steps
1. commit F-1（纯文档，轮文档 + dev log + TODO 状态）。
2. **F-2（判决点）**：h2o1 DeltaP 均匀 λ vs 锯齿场 efield 双通道 E₀(μ) 对拍；
   DeltaP 通道改用 base_clean 分支锚（与 efield 通道同锚），判据曲线偏差
   <1e-3 eV、力偏差 <1–2%。
3. F-2 通过 → 场模式进用户文档主推；不通过 → 残差分解闭合后评审。

## 2026-08-13——F-2（场模式判决点）对拍：严格判据不通过，残差 100% 闭合（零代码）

### Round summary
h2o1 双通道 E₀(μ) 对拍：DeltaP 均匀 λ（F-1 批）vs 锯齿场 efield（D2 大场点 +
本轮 ±0.0003/±0.0005/±0.0007 小场点 + amp=0 基线 + no-dip_cor 力对照，11+3 点
串行）。§5.3 P10 协议（DeltaP 直接 E'(λ)=E₀(μ)；efield Legendre 变换；matched-μ）。

### Key results
- **能量 E₀(μ)**：重叠窗 max|dev|=1.55 meV（@|λ|=0.01）；|λ|≤0.007 Ry 内 <1e-3 eV ✓。
  dev 全部来自 DeltaP 侧 escon/Γ 曲率（b=14.3 eV/Ry²，D1 已知）；efield 侧
  Legendre 变换后平坦到 ±0.003 meV（μ(E) 与 F(E) 自洽，零污染）。
- **力（matched-μ）**：0.00%@λ=0 → 2.6%@|λ|=0.001 → 21%@|λ|=0.01。根因 =
  约束反作用项（∂E₀/∂μ=−λ·杠杆≠0 → F_DP 含 F_PES 之外的项）。
  **力-隐含杠杆 1.31 a.u./Ry vs μ-杠杆 0.084 a.u./Ry：15.6× 不一致** —— 算符
  力/极化杠杆不匹配，量化解释了 D2 的 1.6–3.1× 校准为何不能同时用于能量与力。
- **设置层发现**：dip_cor 开起常数 +3.70 meV（=½·4πμ₀²/Ω 镜像自能，μ₀=0.76316
  精确吻合）；efield 基线必须是 efield-on amp=0（不能用 base_clean）。力对比用
  no-dip_cor 系列（与 DeltaP 同静电口径，E=0 锚点 0.003% 一致）。
- ΣF=0：DeltaP 全 λ 精确零 ✓；efield ~6e-5（已知同族）。

### 裁定
F-2 严格判据不通过 → 按用户规定"残差分解闭合后回评审"。场模式定位：能量/响应
用途在 |λ|≤0.007 Ry 窗口内可用（<1e-3 eV）；力侧 relax 不可用（约束反作用项，
对齐需 EFC——P3 Ô_θ/EFC 立项动机补 F-2 力杠杆 15.6× 实测）。

### File list
- `docs/superpowers/specs/2026-08-13-deltap-f2-field-comparison.md`（本轮轮文档）
- `docs/superpowers/specs/2026-08-04-deltap-execution-todo.md`（F-2 → 已执行/判决）
- dev log 本条

### Next steps
1. commit F-2（轮文档 + dev log + TODO）。
2. 评审点：F-2 判决的窗口表述（能量 |λ|≤0.007 可用、力侧 EFC 依赖）是否接受；
   EFC 优先级是否上调（P3 动机已实测）。
3. 若评审通过：F-3（ow 处置）→ F-5（LIMITATION 补 F-2 窗口/杠杆表）→ F-4/F-6 按序。

## 2026-08-13——F-2b（HK-only 场模式对拍）：可证伪预言 FAIL，根因从 H_HR 重定位到 H_HK 力通道

### Round summary
评审"EFC 之前先做 HK-only 场模式"：新 INPUT 值 `deltap_operator_mode hk`
（H_HR off + A1/A2 力 off + escon=−λΓ^HK，5 文件门控），h2o1 λ 均匀冻结
扫描 7 点 vs efield no-dip 系列。目标：分离"链接算符力通道"与"H_HR 代理力
通道"对 F-2 力失配的贡献。串行 7 点全 rc=0。

### Key results
- **可证伪预言 FAIL**：matched-μ 力偏差 @|λ|=0.01 仍 −26.1/+26.2%（hk），
  未塌缩到百分之几（同批 proxy −26.2/+26.7；F-2 文档 −35.6/+21.0 为
  dev/F_DP 口径）。杠杆比 L_F/L_μ = 17.7×（hk）/15.7×（proxy）。
- **H_HR 对力失配可忽略（F-2 根因证伪）**：hk vs proxy 总力差 ≤0.6%
  （@+0.01 为 6.1 meV/Å，偏差 200 meV/Å 的 3%）——"τ·P̂ 打在原始布居
  （7.2/2.14）→ 15.6×"不成立。
- **失配内禀于 H_HK ∂Γ^HK/∂R 力通道**：B 项力杠杆 −30.1 eV/Å/Ry
  （∂Γ^HK(O1)/∂R_z≈+1.17 rad/Bohr），F_std 密度响应 +9.4 抵消 ~31%。
- **E'(λ) 曲率未随 H_HR 移除缩小**：b(hk)=14.66 ≈ b(proxy)=14.26 eV/Ry²
  （max|res| 34 μeV）；hk 与 proxy E'(λ) 差 ≤34 μeV——能量侧窗口结论不变
  （|λ|≤0.007 Ry <1e-3 eV）。
- **γ 响应 hk(0.046) < proxy(0.053) rad/Ry**（批内 Σγ 口径）——τ·P̂ 对 γ 是
  加性正贡献，移除后略降；与 T-18/D2 冻结口径的差异是协议差（冻结 vs
  自洽 5–10×，同族已知）。
- 记账自洽：escon=−λΣΓ^HK 逐点精确、E_HK=λΣΓ、λ=0 与 base_clean 逐位
  一致、ΣF=0 全点。

### 裁定
F-2b FAIL（判决性，闭合）：场模式力侧不可交付，需**力级 EFC**（目标
L_F=L_μ；修正量 λ·(L_μ·Z*−L_F)）；能量侧可交付（窗口不变）。EFC 立项
保留，目标函数从"荷错位修正"更新为"∂Γ/∂R 力杠杆修正"；能量侧 EFC 动机
不再成立。开放项：b 与朴素 −½Γ₁ 预测差因子 2（29.3 vs 14.7 eV/Ry²），
escon/总能抵消的精确二次结构待查（不影响判决）。

### File list
- `source/source_io/module_parameter/read_input_item_other.cpp`（hk 校验+注解+experimental）
- `source/source_io/module_parameter/input_parameter.h`（hk 注释）
- `source/source_lcao/module_operator_lcao/deltap_lcao.cpp`（contributeHR 门控 ow||hk）
- `source/source_lcao/module_operator_lcao/deltap_force_stress.hpp`（A1/A2 门控 ow||hk + 应力 WARNING_QUIT + 虚假注释修正）
- `source/source_lcao/module_deltap/deltap.h`（operator 模式返回 Γ^HK 单独）
- `docs/superpowers/specs/2026-08-13-deltap-f2b-hk-field-mode.md`（本轮轮文档）
- `docs/superpowers/specs/2026-08-05-deltap-algorithm-derivation-route-a-plus.md`（§8 LIMITATION：场模式双行 + α_LCAO 声明 + E_eff 校准）
- `docs/superpowers/specs/2026-08-04-deltap-execution-todo.md`（F-2b 判决 + F-3 完成标记）
- dev log 本条 + 关键结论区 #16

### Next steps
1. commit（F-2b + F-3 + F-5 一并）。
2. 力级 EFC 设计（目标函数：L_F=L_μ；输入：hk 批杠杆表 + efield Z* 通道）。
3. F-4（T-7'' 内循环解锚，约束模式最后机制件）→ F-6/F-7/F-8 按序。

## 2026-08-13——F-2b 评审裁定落地（文档轮）：双命题并存定稿 + F-4 封口 + F-8 Maxwell 判据

### Round summary
评审接受 F-2b 负结果（并认领其"H_HR 荷错位"根因被证伪），裁定：
① T3/F-2b 双命题并存（记账自洽 vs 场物理失配）须写明防误读，物理本质 =
"H_HK 能量 R 依赖走极化+基组几何双通道，有力无极化"；② EFC 定位为场模式
力/应力的唯一第一性解法（Ô_θ 的 R 导数纯极化通道，Maxwell 白来）；
③ L_F=L_μ 公式降级为半经验补丁（empirical, not ab-initio；Z* 需 2–3 几何
可迁移验证）；④ F-4 不做（三理由：冻密度 γ 响应符号反转死亡 / γ-hold 力
泄漏 0.5 eV/Å / 场模式无泄漏有消费者），约束模式封口；⑤ F-8 验收加
"应力-极化 Maxwell 一致性"判据（∂σ/∂λ vs ∂P/∂ε）。

### Key results
- F-2b 文档新增 §5.6 双命题并存 + §6 EFC 定位/半经验标注。
- TODO：F-4 → ❌ 封口（三理由）；F-8 验收加 Maxwell 判据；序 = F-6 → F-7 → F-8。
- 08-05 主算法文档 §8 LIMITATION：力侧条目补双通道物理 + 半经验补丁纪律 +
  约束模式封口声明。
- 注：评审引用的物理 ∂γ/∂R≈0.9 rad/Bohr 为估计——T3 时代 disp± 目录
  （tests/deltap_fd_force/h2o1/）的 λ 设置与现协议不同（γ 靶点非自然值），
  不可直接提取；量化留给 F-8 Maxwell 哨兵 / 专门位移实测。

### 裁定
纯文档轮（零代码），已按评审四条裁定全部落地。场模式能量/响应侧具备写
用户文档条件（力侧挂起 + 半经验 Z* 补丁可选标注）。

### File list
- `docs/superpowers/specs/2026-08-13-deltap-f2b-hk-field-mode.md`（§5.6 + §6 更新）
- `docs/superpowers/specs/2026-08-04-deltap-execution-todo.md`（F-4 封口 + F-8 判据）
- `docs/superpowers/specs/2026-08-05-deltap-algorithm-derivation-route-a-plus.md`（§8 LIMITATION）
- dev log 本条 + 关键结论区 #17

### Next steps
1. commit（文档轮）。
2. F-6（hk MPI）→ F-7（L1 三件）→ F-8（应力，含 Maxwell 判据）按序。
3. 场模式用户文档（能量/响应侧可交付；力侧挂起 + 半经验标注）可与 F-6 并行起草。

## 2026-08-13——F-6（TODO 3.1）：hk_correction MPI 修复 PASS

### Round summary
TODO 3.1（F-6）：`compute_hk_correction` 的 MPI 语义修复。根因两层——
① psi 带索引按全局 nocc_use 遍历本地带（部分和/越读）；② H_sym 的
（α,β）两个下标都用本地行轨道，而 H 本地块 (nrow×ncol) 的列应是本地列轨道
（nrow==ncol 守卫只保证尺寸巧合相等，不保证索引语义）。2×2 网格下 nwfc
偶数（hf=18/co=10）跑通但 Γ/E' 错（hf E' 差 2.33 eV）；nwfc 奇数
（h2o1/h2o_asym=529）非对角 rank 265×264 触发 WARNING_QUIT（gdb catch
exit_group 实证）。附带发现 `deltap_observable` 默认 operator——hf/co 走
Γ 路径，3.1 验收必须连带修 `compute_gamma_op_hk`（同族 A' 方案直接适用）。

### Key results
- **修复方案**：nproc==1 原循环逐字节保留（硬约束）；nproc>1 走 pzgemm
  分布式 GEMM——`SC = S_dk·C_R`（desc×desc_wfc→desc_wfc）、
  `F=(i/2)·w_eff[g]·SC`、`H_sym = 0.5·(F·C_L† + C_L·F†)`（'T'+预共轭约定，
  同 cal_dm_psi，精确 Hermitian 本地块）；Γ^HK 的 T/Π 走本地行×本地带部分和
  + 均匀计数 Allreduce（A' 族）。
- **串行 A/B 硬约束 PASS**：h2o1 FINAL_ETOT_IS −481.6964709588435 eV 逐位
  一致；全部 DeltaP 诊断行/GE 能量列(md5)/TOTAL-FORCE 逐位一致（仅 TIME 变）。
- **hf/co corr=1 4-rank PASS**：hf E' Δ=2.7e-6 eV、co Δ=2.5e-5 eV（串行
  参考 −687.094383147832 / −612.0598717620463）；rawG 逐原子 γ 全精度一致；
  P3 行（γ/λ/Γ/escon 打印精度）一致。co 的 λ[0] 第七位漂移（4.644467 vs
  4.644466）直接解释 escon Δ。
- **h2o_asym 4-rank 仍被方阵守卫拦**：rc=1，gdb 确认 WARNING_QUIT
  （compute_hk_correction nrow≠ncol 守卫）✓。
- **deltap_mpi_smoke 4/4 PASS**：PW 2-rank / BN 4-rank / CO(NBANDS=15) 4-rank
  / BN inner-loop 4-rank。
- **ΔE' 归因（诚实标注）**：pzgemm 块循环求和顺序 vs 串行稠密循环的固有 FP
  差异（~1e-14/元素），经 30+ 迭代 SCF 反馈与 λ 累积放大——远低于一切判据
  （fd_force 0.0129 eV/Å、T 系列 1e-3 eV），非可消除偏差。
- **范围裁定**：h2o1/h2o_asym（529 轨道奇数）4-rank 仍被拦（3.2/3.3 前置：
  非方本地块 + compute_hk_force MPI）；F_HK 力保持既有 MPI 跳过（LIMITATION）。
  TODO 3.1 原文验收（hf/co γ+E' + h2o_asym 拦）全部满足。

### 裁定
3.1 PASS。H_sym 本地块必须走分布式 GEMM（A' 带映射对观测充分、对本地块不
充分——行/列块语义是硬需求）；Γ^HK 观测走 A' Allreduce。ow 分支 MPI 门控
跳过（TODO 3.2/3.3）。

### File list
- `source/source_lcao/module_deltap/deltap_wannier.cpp`（compute_hk_correction
  + compute_gamma_op_hk 的 MPI 路径；守卫消息更新；ow MPI 门控）
- `docs/superpowers/specs/2026-08-13-deltap-f6-hk-mpi.md`（本轮轮文档）
- `docs/superpowers/specs/2026-08-04-deltap-execution-todo.md`（3.1 → ✅）
- dev log 本条 + 关键结论区 #18

### Next steps
1. commit（F-6 全部文件，消息按 TODO 纪律）。
2. 3.2（operator 4-rank Γ/γ 跨 rank 一致性专项）→ 3.3（非方本地块 + F_HK
   力 MPI 后 co/h2o_asym 4-rank 收敛复测）。
3. F-7（L1 三件）→ F-8（应力，含压电 Maxwell 判据）。

## 2026-08-13——Q1/Q2 + TODO 3.2/3.3：F_HK 力 MPI + 非方本地块解锁 + F-6 带对计数修复

### Round summary
评审裁定执行：Q1（nrow≠ncol 守卫收窄到 nproc==1，非方本地块 MPI 合法）+
Q2（compute_hk_force 的 F_HK 力 MPI 化，场模式生产化前置）。过程中抓到并修掉
一个 F-6 遗留的隐藏 bug：`gather_band_columns` 的 `MPI_Allgatherv` 用
MPI_DOUBLE 搬运 complex 时计数没 ×2，每 rank 只发一半数据。3.2（跨 rank
Γ/γ 一致性）与 3.3（co/h2o_asym 4-rank 收敛复测）随同验收 PASS。

### Key results
- **Q1 守卫收窄**：`compute_hk_correction` / `compute_gamma_op_hk` /
  `compute_hk_force` 的 `nrow != ncol` 检查只对 `nproc==1` 生效；h2o_asym
  4-rank（12×11 非方本地块）rc=0 解锁。
- **Q2 F_HK 力 MPI**：SC 走 pzgemm；T/Pi/U 走行组 gather + 全带对循环 +
  单次 Allreduce（coord[1]!=0 清空）；dW 走 A' 全 rank 归约；归约后与串行
  相同力度 kernel 累加。串行块逐字节保留。
- **隐藏 bug（F-6 带对计数的实际形式）**：Allgatherv 计数应为
  `2·nrow·ncol_b`（complex = 2 double）。症状：h2o_asym 4-rank Γ^HK 6.671→
  5.180（~22%，奇数占据带整列归零）；h2o1 恰好不受影响（占据带全在进程列 0
  干净区）。修复后 h2o_asym F_HK 与串行逐分量一致。
- **串行 A/B 硬约束 PASS**：h2o1 5271 行中仅墙钟 + 单条 profile 计时 4 行差。
- **3.2 PASS**：h2o_asym 4-rank / 2-rank（1×2 网格）vs 串行——λ、
  Γ=(6.660,1.987,1.857)、escon=−0.051842、E_HK=0.0237007424、F_HK 9 分量
  逐位一致；h2o1 4-rank 大分量逐位、湮没分量 ~1e-12 FP。
- **3.3 PASS**：co（NBANDS=15 奇数）4-rank 收敛，λ=(4.644466,6.623731)e-3、
  escon=−0.065207、E_HK=0.0289416363、F_HK 与串行一致。
- **deltap_mpi_smoke 4/4 PASS**：PW 2-rank / BN 4-rank / CO 4-rank /
  BN inner-loop 4-rank。

### 裁定
Q1+Q2+3.2+3.3 PASS。F_HK 力从"L2 遗留"升级为场模式多 rank 可用。遗留：
Ô_w（H_ow/Γ^w）MPI 门控跳过（L3.1 立项时做）。

### File list
- `source/source_lcao/module_deltap/deltap_wannier.cpp`（gather_band_columns
  辅助 + ×2 计数；三函数行组 gather 全带对 T/Pi/U；守卫收窄）
- `source/source_lcao/module_deltap/deltap.h`（compute_hk_force 注释）
- `docs/superpowers/specs/2026-08-13-deltap-q1-q2-hk-force-mpi.md`（本轮）
- `docs/superpowers/specs/2026-08-04-deltap-execution-todo.md`（3.2/3.3 → ✅）
- dev log 本条 + 关键结论区 #19

### Next steps
1. commit（消息含"F_HK 力 MPI + 非方本地块解锁 + F-6 带对计数修复"）。
2. F-7（L1 三件：PW Γ 记账 / ⟨η⟩ / spread_I）→ F-8（应力，含应力-极化
   Maxwell 判据 ∂σ/∂λ ↔ ∂P/∂ε）。
3. Ô_w MPI（H_ow 本地块 + Γ^w 行组 gather）待 L3.1 立项。

---

## 2026-08-13: 适用范围与能力边界权威文档

### What was done
新建 `2026-08-13-deltap-capability-boundaries.md`（取代主算法文档 §8，后者已加
重定向）：一句话定位（小窗口精密约束 + 场模式能量/响应；relax/MD、大靶点、
LCAO 多 rank 力路径不可用）；三模式能力矩阵（约束/场/实验性）；定量边界
（Γ 路径 0.0138、γ-hold 0.502、可达域 O[−0.004,+0.013]/H 双侧死、场能量窗
|λ|≤0.007、E_eff 校准 ×1.6、κ≈60、FD 高精度处方）；LIMITATION 全表 L1-L10；
失效模式诊断表 F1-F8；物理适用域与生态位（bulk 周期场 = EFC 前置）。
无代码改动。

## 2026-08-13 (2): 能力边界文档同步（3.2/3.3 落地后）

L2（方阵网格守卫）、L3（F_HK 力串行-only）标记已解除（656a2a59d：非方本地块
pzgemm 解锁 + F_HK 力行组 gather Allreduce）；F2 诊断行改为"复现=回归"；
能力矩阵 LCAO 多 rank 行刷新。注：3.2/3.3 顺带修掉 Allgatherv complex 计数
×2 bug（h2o_asym Γ 22% 偏差根因）。

---

## 2026-08-17: F-7（L1 三件）— PW Γ 记账 + ⟨η⟩ + spread_I

### What was done
- **L1.1 PW Γ 记账**（RouteA++ §5 最小补丁）：`deltap_pw.cpp` 新增
  `compute_gamma_op_pw`（Γ^PW_I = ⟨P̂_I^onsite⟩ = Σ_k Σ_ib wg(k,ib)·Σ_{ih∈I}|becp|²，
  becp 布局 ib·npol·nkb+ispin·nkb+ih，pool-reduce 后 rank 一致）；
  backend 接 `compute_gamma_op`；`deltap_init` 传 `pelec->wg`；
  `observable_mode="operator"` + `drive="gamma"`（PW λ 驱动保持 γ 残差不变，
  只换 escon 记账，与 LCAO γ-drive 同构）。`report_pw` 行尾加 Γ/atom 诊断。
- **L1.2 ⟨η⟩ 输出**：`deltap_wannier.cpp` p_hat_accum 循环（per-k per-band raw
  D_I 投影）累加 η_n(k)=max(0,1−Σ_I w_In)，INPUT gdir 单次计数；
  SCF 收敛时 esolver 打印 `[DeltaP L1] <eta>=... (max ...)`。
- **L1.3 spread_I 输出**：per-string w_In_matrix（Löwdin tilde）+ gamma_unwrapped
  加权 std-dev；公式提取为 `deltap_common::compute_theta_spread` /
  `compute_smo_leakage`（可单测）。新增 `deltap_l1_test.cpp` 单测。
- 文件：deltap_pw.{h,cpp}、esolver_ks_pw.cpp、deltap_wannier.cpp、deltap.h、
  deltap_common.h、esolver_ks_lcao.cpp、test/CMakeLists.txt + deltap_l1_test.cpp。

### Results
- L1.1：escon≡−λΓ 逐点恒等（7/7）；E'(λ) slope −0.187 eV/Ry（ecut=20）、
  −0.178（ecut=40）；旧 γ 记账 ~109 eV/Ry → 改善 ~600×，≪F-1 判据 1 eV/Ry。
- L1.2：H2O ⟨η⟩=0.000（<1% ✓，SMO 完备）；CO 1.67%（单带 max 8.4%，机制非恒零）。
- L1.3：H2O spread_I=(0.112,0.121,0.121)；CO=(0.257,0.197)；单测 4/4
  （均匀 θ spread=0、加权 std-dev 核对、退化零权重、η clamp）。
- 回归：MPI smoke 4/4（PW 2-rank + LCAO 4-rank×3）；h2o 重构前后逐位一致。

### Next steps
- F-8（L2 应力）开工前写 Maxwell 判据协议（应变 FD + matched-μ + ∂σ/∂λ vs
  ∂P/∂ε 双口径判据）。
- Stage 4：4.1 锚点重建在 F-7/F-8 之后（PW Γ 锚点用例纳入套件）。
- 能力边界文档 L5 已更新（PW 记账统一；target 文件/约束矩阵接线未立项）。

## 2026-08-17 (2): F-7b 立项（评审裁定：先复测后开发）

用户指出 ecutwfc=20 验收不足（LCAO 100 / PW ≥80）。TODO 新增 F-7b：L1.1 生产档
复测（ecutwfc=80/ecutrho=320/scf_thr=1e-8 七点恒等 + E'(λ) 平直性）+ ⟨H_c⟩/λ
vs Γ^PW 逐点对比归因（(a) 噪声销案 / (b) 结构性记 LIMITATION）。~0.5 天机时。
F-8 顺延至 F-7b 与 Maxwell 协议评审后开工。

## 2026-08-17 (3): F-7 评审交接文档

`2026-08-17-deltap-f7-review-handoff.md`：F-7 评审定稿（L1.1 有条件通过→F-7b；
L1.2/L1.3 通过；CO ⟨η⟩ 关联检查入 4.2 验收项）+ F-7b/F-8 完整任务规格 +
Stage 4 衔接（4.1 含 PW Γ 锚点）。执行顺序：F-7b ∥ F-8 协议 → F-8 → Stage 4。

## 2026-08-17 (4): F-7b 生产档复测 + 归因（结构性失配假说被证伪）

`2026-08-17-deltap-f7b-l1-retest.md`（五段式，含原始数据表）。按 F-7 评审
handoff 的 F-7b 规格执行（真 ecut=80 七点恒等 + E'(λ) 平直性 + 判决性归因）。

### 发现 0（过程层）：原"F-7b ecut=80"实为 ecut=40
scan.py 的 `ecutwfc` 替换嵌套在 `if re.search(deltap_lambda_init)` 分支内，
而 base INPUT 无该行 → 替换永不执行（npwx=97373=ecut=40 档，真 ecut=80
npwx=275340）。原 1.784× 数据全部是 ecut=40 + inner_thr=1e-3 的产物。
扫描脚本已修正（run_scan3/4.py）。

### 测量 1（真 ecut=80 + inner_thr=1e-6，七点）
- escon≡−λΣΓ 恒等 7/7（代数恒等）；ΣΓ 漂移 dΓ/dλ ≈ −2.0 Ry/Ry。
- **E'(λ) 线性项（中心差）：±0.001→+0.00014、±0.003→+0.00007、
  ±0.01→+0.00018 Ry/Ry（全部 ≤0.0002 Ry/Ry ≈ 0.0025 eV/Ry）——平坦。**

### 测量 2（1.784× 归因：判据选错，非算符失配）
dE_band/dλ = +14.17 Ry/Ry vs ΣΓ = 7.94：差 6.23 = 密度响应。能量分量闭合
（ecut=40，λ=±0.001）：E_band +193.00 + deband −158.06 + E_H +89.37 +
E_xc −16.06 + dp_escon −108.06 = **+0.19 ≈ 实测 +0.179 eV/Ry ✓**。
E_band 对 λ 非变分（HF 只适用于总能量），1.784× 是判据选错的伪影。

### 测量 3（stale-escon 机制判决）
| 配置 | escon 测量态 | 线性项 |
|------|--------------|--------|
| ecut=40, inner_thr=1e-3（原数据） | drho≈7.4e-4 | +0.0131 Ry/Ry |
| ecut=80, inner_thr=1e-3 | drho≈5.7e-4 | −0.0214 Ry/Ry |
| ecut=80, inner_thr=1e-6 | drho≈3.7e-7 | +0.00014 Ry/Ry |

⇒ 线性项 = escon/Γ 测量态伪影：PW 同步两相模式每周期只测一次 Γ（首个
drho<inner_thr 迭代，默认 1e-3 时 drho≈7e-4 未收敛态），该陈旧 Γ 进入
FINAL_ETOT 的 escon，而本征值用收敛 ψ。符号随 ecut 反转（+0.16%@40、
−0.27%@80）进一步排除算符失配。

### 结论与动作
- **L1.1 条件解除，F-7 完全 PASS**：真生产档 E'(λ) 线性项 0.0025 eV/Ry
  ≪ F-1 判据 1 eV/Ry（400×），优于 ecut=40 旧数据 ~100×。
- 能力边界：L5 行更新（escon 恒等精确 + F-7b 归因）；新增 L11（escon
  一次性测量伪影，escon 精度判据须 inner_thr≤1e-6）。
- F-8 协议文档补 §7 评审精化（A/B 侧 H_c 构成一致性、∂E'/∂λ 口径注释）。
- 可选代码级修复（收敛末迭代刷新 escon）留 Stage 4，本轮不扩使命。

## 2026-08-17 (4): 开发进展总结文档

`2026-08-17-deltap-progress-summary.md`：全项目进展定稿——Route A+ 算法核心
（记账恒等式/力分解/双路径分野/锚定纪律）、六个关键技术点子标题（弱耦合窗口、
场模式、MPI 修复链、PW 记账与伪影、内循环/算符轨道否定结论、诊断输出）、
十二个测试点子标题（T0/T2/T3/T3'/T-5'/D1/D2/T-18/T-7'/F-1/F-2/F-2b/MPI 矩阵/
F-7/F-7b/锚点套件/FD 协议纪律）、当前状态与 F-8→Stage 4→Stage 5 路线、文档索引。

## 2026-08-17 (5): F-7b 闭环 — Q1 escon 代码修复 + Q2 scan.py 审计 + F-8 协议签核

`2026-08-17-deltap-f7b-escon-refresh.md`：
- **Q1（修代码，非留文档）**：PW escon 测量时机从"首个 drho<inner_thr 迭代
  一次性测量"改为"每 SCF iter_finish 在当前 ψ 上刷新"——新增
  `pw_deltap::refresh_pw_escon`（deltap_pw.h/.cpp，复用 compute_gamma_op_pw +
  compute_dp_escon）、`DeltapScfSolver::set_escon`（deltap_scf.h）、
  `esolver_ks_pw.cpp::iter_finish` 开头调用并同步 f_en.dp_escon。
  验证：ecut=80 + 默认 inner_thr=1e-3 下 E'(λ) 中心差 **−0.0214 → −2.5e-5
  Ry/Ry**（改善 ~850×）；MPI smoke 4/4。L11 降级为历史注记。
- **Q2**：scan.py 嵌套 if bug 影响面 = 仅 F-7b 复测（/tmp 全盘 find 唯一
  scan.py 在 /tmp/deltap_l1_1_pw/）；F-1/F-2/F-2b/F-6 不经该脚本，无重跑。
- **F-8 协议签核修正已并入**：§5 PASS 行只证明内部自洽 + 记账一致（对
  17.7× 零信息量）；efield 压电对照升级必测项。

## 2026-08-17 (5): 进展总结文档重写（物理导向版）

`2026-08-17-deltap-progress-summary.md` 按评审意见重写：从工程日志风格转为
物理能力导向——§1 DeltaP 是什么（约束/场模式物理图像）、§2 已能做什么
（SCF 约束/小窗口力/场模式能量响应/BN 零刚度发现）、§3 定量边界的物理归因、
§4 在研项（F-8 应力/Stage 4/场模式力挂起原因）、§5 使用注意事项（设置/解读/
明确不要做的）、§6 正确性保障方法论（恒等式探针/独立参照物/逐字节硬约束/
否定结论落档/文档纪律）、§7 路线一瞥。

## 2026-08-17 (6): F-8 H_HK 应力实现 + V-H7/Maxwell + efield 压电必测项

- **实现**：`compute_hk_force` 增 H_HK 应变导数核（串行；bra-only × 全分离
  矢量 d_β，相位应变不变）；σ^HK = +0.5·Im(Σkern)/Ω。两个修正：σ 符号
  （力侧 F=+0.5·Im 的 ε 版镜像，σ=+0.5 非 −0.5）与 ÷2 double-visit 因子
  （pair 双向访问 d/g 同翻 ⇒ 每对同号双计）。
- **V-H7**（λ=−0.005，ε=±0.5%/±1% 四点）：dE_HK/dε=+0.0054507 Ry →
  σ_FD=−2.020e-7 vs σ_ana=−2.156e-7 → **6.8%**；内部 Maxwell
  V·∂σ/∂λ=+1.1664 vs −∂Γ/∂ε=+1.0901 → **7.0%**。严格 5% 线上未过，
  残差 100% 归因 C 响应（(∂E_HK/∂C)(dC/dε)，E_HK 非变分；与 T3 力侧
  7% 同源同量级），机制一致性成立。
- **efield 必测项**（dip_cor=0、amp=0 基线、matched-γ）：dσ/dE=−67.79
  kbar/a.u.（严格线性）、dΣγ/dE=+0.484 rad/a.u.。**同体系杠杆**：应力侧
  L_σ/L_μ=1.78×（总应力）/2.68×（σ^HK 分量）；力侧 L_F/L_μ=52.5×
  （h2o 17.7× 同族）⇒ **17.7× 类失配是力路径特有，非几何导数普适**——
  F-8 前瞻警告（压电 Maxwell 同族问题）未兑现，EFC 不需要为压电路径立项。
- **回归**：单测 11/11（math/gauge/l1；smoothness 4/8 为既有 L9 参考过期）、
  MPI smoke 4/4、lam_m005 σ 清理后逐位一致；E'(λ) λ² 抛物零线性项。
- 文件：`2026-08-17-deltap-f8-stress.md`；INPUT 文档 hk 应力注释同步。

## 2026-08-17 (7): Stage 4.1 锚点重建 #3 + PW Γ 锚点 + L9 smoothness 修复

- **LCAO 锚点 #3**（12 用例，全串行 OMP=1）：9 标签位移系 + bn_test（4-rank）+
  test_stru_target（4-rank inner loop）+ relax（1-rank）全部 rc=0；λ 收敛、
  E' 带内平滑；bn_center 重跑与 P3 逐位一致（确定性验证）。operator 模式
  下 B 原子 τ=0 ⇒ Γ_B 结构性 ≈0.01（约束作用在 Γ 非 γ），|γ−t|≈4 rad 为
  预期，锚点 #2（gamma 模式）不可比——非回归。结果入
  `tests/deltap_bn_sampling/results.csv`（新表头 Gamma_B,Gamma_N）。
- **PW Γ 锚点生产档** `tests/deltap_pw_h2o_anchor/`：λ=0 Γ/atom=
  (5.236100,1.348236,1.348093) FINAL=−466.94573912497 eV；λ=−0.01 冻结
  escon=+0.079529=λΣΓ 恒等 ✓。KPT 须写 `Monkhorst-Pack`。
- **L9 修复（smoothness 8/8）**：根因三层——① 生成器独立随机相位使 Wilson
  乘积 |prod|≈0（arg 无定义，任何 seed 都过不了 dP∝eps 判据；"seed 188
  良态"系相邻比≈1 的错误判据）；② T5 用逐元素随机相位冒充规范变换（非
  波函数规范，破坏带结构）；③ T8 用均匀全局相位旋转冒充结构位移（与
  C/dS_k 不一致）。修复：D_I 正交归一 2×2 块 + T5 周期逐带规范 +
  T8 perturb_D_I 结构扰动。重建后单测 5/5（math/gauge/smoothness/l1/common）
  全 PASS，复现器 seed 1–200 全 PASS（T4 最小裕度 1.67）。
- 文件：`2026-08-17-deltap-anchor3-rebuild.md`；TODO 4.1 ✅；
  progress-summary Stage 4 行更新。

## 2026-08-17 (8): Stage 4.2 三体系驻点 FD 全矩阵（hf/co/h2o_asym 21/21 PASS）

- **协议**：T3 扩展（t_Γ*=自然 Γ 冻结 → 位移腿内循环 λ 重收敛 →
  中心差 FD vs 解析力）；新脚本 `tests/deltap_fd_force/tools/run_stationary4.sh`
  （串行、OMP=1、一次一任务）。判据 |Δ|<0.0128555 eV/Å（5e-4 Ry/Bohr）。
- **结果**：hf 6/6、co 6/6、h2o_asym 9/9 全部 PASS；最大残差 0.00658
  eV/Å（h2o_asym atom1 x），判据 1.95× 裕度。x/y 平移对称分量
  ~1e-7–1e-5（噪声级），z/链轴与原子位移分量 ~3e-3–7e-3（O(λ) 响应族，
  与 T3 0.0138 同族同量级，λ*≈1e-3–2e-2 Ry）。无新未解释项。
- **⟨η⟩ 关联检查（首次兑现检验）：阴性**。co（⟨η⟩=1.67%，超 1% 经验线）
  最大残差 0.00541 与 hf/h2o_asym（⟨η⟩=0）0.00542/0.00658 同量级；
  驻点 FD 层面 ⟨η⟩ 不预测力残差偏大，残差主导为 O(λ) 项而非完备性。
- **诚实标注**：位移腿 |Γ−t_Γ*|∞≈1.7–2.7e-3，略高于名义 1e-3（内循环
  inner_nmax=20 触顶平台，λ 连续三轮不变）；残差仍以 1.95× 裕度通过。
- 文件：`2026-08-17-deltap-stage42-stationary-fd.md`；TODO 4.2 ✅；
  progress-summary Stage 4 行更新。提交含脚本（s4 产物不入库）。

## 2026-08-17 (9): Stage 4.3 deltap_relax 端到端 + 无 target 语义缺口根因修复

- **D-D 验收**：驻点力正式验收已由 4.2 交付（三体系 21/21 腿，判据
  0.0128555 eV/Å）；4.3 完成 relax 端到端。
- **Γ-path relax（t_Γ\*=自然 Γ 冻结，h2o1，relax_nmax=5）**：4 离子步
  收敛（力 0.747→2.061→0.074→0.025 eV/Å < 阈值 0.0257），与纯 DFT
  基线逐点一致——每步能量差 ≤1.4e-4 eV、力差 ≤1.2e-3 eV/Å；λ 全程
  1e-5–1e-4 Ry（合法小 λ 工作区），escon ≤ −7.2e-3 eV。
- **判据裁定**：严格逐步能量单调在纯 DFT 基线即不成立（BFGS 过冲 +
  人工短键 0.586 Å O–H 几何，步 1→2 +54 meV）——4.1 "F_H1z 限制"
  归因修正：非 HK 力项，本征优化器行为；按生产语义（≥3 步、收敛、
  终值下降、与 DFT 一致）PASS。
- **根因修复**（`esolver_ks_lcao.cpp`，13+/4−）：无 target 时
  `p.target = get_dp_target()` 返回全零非空向量 → 隐式 t_Γ=0（Γ→0
  约束）驱动 λ≠0，污染 relax 力（4.1 无 target 跑 λ→1.7e-2 的真实
  成因）。修复：无任何 target 时 `p.target.clear()`（与代码注释意图
  一致）；PW 路径保持文档化的"无 target=约束 γ→0"语义（deltap_pw.cpp
  显式注释，不改）。
- **验证/回归**：修复后无 target relax λ≡0、能量/力与纯 DFT 一致到
  1e-13 eV/1e-6 eV/Å；center 目标驱动用例与锚点 #3 逐位一致
  （λ=−4.000592e-3/−2.262259e-3、E'=−338.7136166249902）；deltap
  单测 5/5。影响面：仅 tests/deltap_relax（无 target）——bn_sampling
  全用 target 文件/λ 冻结，不受影响。
- 文件：`2026-08-17-deltap-stage43-relax-e2e.md`；TODO 4.3 ✅；
  4.1 文档归因更正；capability/progress-summary 同步。

## 2026-08-17 (10): Stage 4.4 V1（E_eff 对拍）+ V3（BN 新记账刚度复核）

- **V1（当前 HEAD 全新双通道测量）**：ΔΣγ/Δλ=+0.0529 rad/Ry（Σ3 原子、
  raw、冻结）、ΔΣγ/ΔE=+0.6303 rad/a.u.、μ₀=−dE'/dE=0.763 e·Bohr=1.940 D
  （实验 1.855 D，5%——与 D2 逐位互证）。**符号钉死**：两通道 Σγ 响应同号，
  公式 (b) 正号正确。**因子**：E_eff(μ-lever)=0.1678 a.u./Ha = 公式 (b)
  0.1047 的 **1.60×**（与 D2 ×1.6 打印标注互证）；"10% 内"预言不成立 =
  V1 条款"误差=代理差距"（F-2b 非极化几何通道）。
- **V3（新记账 γ-drive 重采样）**：BN 9 点 γ 直接约束 + escon=−λ·Γ：
  E' span **1.72 μRy**（旧轮 2.0）、λ~1e-5 Ry、κ 拟合 13 μRy/rad²（SCF
  能量量化噪声级）→ **BN 零刚度结论在新记账下不变**（对照 h2o1 60
  Ry/rad² 差 6 个量级）。口径说明：锚点 #3 proxy-drive 数据（λ~4e-3 Ry、
  E' span 536 μRy）是 κ=1 t_Γ 猜值的 Γ-约束 λ-work 伪曲率，非 γ-PES；
  物理刚度测量必须 γ-drive（或先校准 t_Γ*）。
- Stage 4 全部完成（4.1–4.4）；文件 `2026-08-17-deltap-stage44-v1-v3.md`；
  TODO 4.4 ✅；进入 Stage 5（dev-guide v3/文档/清理）。

## 2026-08-17 (11): Stage 5 文档与清理（dev-guide v3 + INPUT 手册 + #if 0 清理）

- **清理**（`95639fcb0`，249 行纯删除 0 新增）：`FORCE_STRESS.cpp` 3 块
  fsdbg、`deltap_wannier.cpp` 12 块 T0/hkdbg/hkstr/hkforce 全部 `#if 0`
  移除（含 kern_zz_u/dw、U_phase，引用全在被删块内）；增量构建 +
  `ctest -R deltap` 5/5 PASS；bn center 回归逐位一致
  （E'=−338.7136166249902 eV，锚点 #3 口径）——纯清理无行为变化。
- **dev-guide v3**（`2026-08-02-deltap-force-stress-dev-guide.md` 重写）：
  Status 矩阵刷新（v2 的"未实现/必崩"全关闭）；三种记账推导（proxy/hk/ow/
  PW + 非正交全迹 T·Π 教训）；dspin 恒等式三条件落点（v2"①②不满足"被
  Route A+ 推翻）；双路径分层并存表述（**T3 PASS=数学自洽 / T3' FAIL=物理
  不可用**）；FD 协议更新为 stationary4；公式集 F1–F12；Γ-path relax 生产
  用法（§10）。
- **INPUT 用户手册**（`docs/deltap_user_manual.md`）：头部双路径说明 +
  §1.3 Route A+ 快速入门（约束/场模式）+ §2.8 Route A+ 控制表——12 个缺失
  关键词全部补齐（observable/drive/operator_mode/secant/proxy_target_file/
  outer_nmax/outer_thr/branch_anchor/branch_write/inner_scheme/
  lambda_init_file/dk_fd），语义对齐 `deltap_scf.h` DeltapParams 注释；
  新增 §7.5 Γ-path relax 模板。
- 文件：`2026-08-17-deltap-stage5-docs-cleanup.md`；TODO Stage 5 ✅；
  progress-and-plan 总览刷新（Stage 1–4 ✅、力/应力/relax 行更新）。

## 2026-08-17 (12): 评审收尾两条文档修订（⟨η⟩ 使用建议 + LCAO/PW 无 target 语义分歧）

- **⟨η⟩ 使用建议按 4.2 阴性结果修订**：progress-summary §5 与能力边界
  LIMITATION 新增 L13——⟨η⟩ 保留为 SMO 完备性结构指标；其 1% 经验线
  **不预测力残差**（CO 1.67% 最大残差 0.00541 vs ⟨η⟩=0 体系
  0.00542/0.00658 eV/Å，同量级），不作为力精度预警依据。
- **LCAO/PW 无 target 语义分歧用户可见**：用户手册 §2.7 新增警告行——
  LCAO 无 target = 自由跑（λ≡0，4.3 修复后）；PW 无 target = 约束 γ→0
  （历史语义保留，`deltap_pw.cpp` 显式文档化）；跨基组对比/迁移前务必
  确认。PW 对齐 LCAO 语义属破坏性变更，挂起另议。§7.5 禁止项同步交叉
  引用。
- 无代码改动；Stage 1–5 闭合确认，分支进入收尾决策。

## 2026-08-17 (6): progress-summary 更新为 Stage 1–5 闭合版

§2 新增 2.3（Γ-path relax 端到端验收，4.3）与 2.4（应力交付，F-8：内部
Maxwell 6.8–7.0% = L12 冻结-C 隙、压电杠杆 ~2× vs 力侧 17–52×）；2.2 力
精度刷新为 4.2 正式验收数字（21/21，≤0.0066 eV/Å）。§4 改为"未完成的
开放项"（场模式力 EFC 挂起 / ow 力未立项 / P 系列入 CI）。§5：删除
inner_thr≤1e-6 注意事项（L11 已代码级修复，escon 每 SCF 刷新）；新增
L12 冻结-C 隙 ~7% 说明与 LCAO/PW 无 target 语义分歧警告；γ-hold 禁止项
与 Γ-path 可用性区分澄清。§6 补 Stage 4 证据（无 target 语义缺口、
判据治理两例）。§7 路线更新为闭合版（分支已推 zdy fork 待 PR 决策）。

## 2026-08-18: 算符谱系分析文档

`2026-08-18-deltap-operator-lineage-analysis.md`：澄清"Route A+ 换了算符"
的误解——引入三角色框架（(a) 驱动观测量=γ / (b) 哈密顿量算符=Ô /
(c) 记账观测量=γ→Γ），Route A+ 只改 (c)、(b) 从未变。逐一分析 γ（非算符
测量）/ Ô（现行线性化代理，R 依赖含非极化几何通道=场模式力问题住所）/
Ô_w（增量改良，T-18 FAIL 挂起）/ Ô_θ（EFC 提案，⟨Ô_θ⟩≡γ 构造恒等，
唯一第一性解法）+ PW Γ^PW 旁支；总对照表 + 结论：场模式需换 (b) 角色
算符，Ô_θ 是三代代理中唯一从 γ 本身出发的构造。

## 2026-08-18 (2): Route A+ 测试设计（能力展示 + 边界暴露）

`2026-08-18-deltap-route-a-plus-test-design.md`：零新代码测试套件设计——
A 组能力展示 8 项（约束 SCF/驻点力/relax/场能量/应力/物理链/MPI/诊断，
全部带既往验收预言值）+ B 组边界暴露 7 项（γ-hold 泄漏/场模式力 Maxwell
失配/可达域窗口/基组低估/冻结-C 隙/守卫行为/内循环失效）；汇总表 15 项
预言全录；纪律：A 组 FAIL=回归，B 组意外 PASS=边界移动需归因。

## 2026-08-26: 实空间权重约束框架设计方案评审（无代码改动）

- 评审对象：仓库根目录《实空间权重约束框架设计方案.md》（Hirshfeld/Becke
  实空间权重替代 SMO 投影，统一 DeltaQ/DeltaSpin/偶极约束）。
- 结论：**方向正确、值得尝试，按三期推进**。方案核心结构（观测量=注入
  算符、冻结权重、网格读数消 PW/LCAO 口径分裂、熔断）与 DeltaP 历史教训
  逐一吻合（dspin 恒等式三条件、T-17 活算符极限环、λ 预算熔断先例）；
  实空间权重在本项目历史中为未探索空白区。
- 主要风险披露（详见评审文档 R1–R12）：(a) 方案引用的 μ→−1244 Ry 与
  H₂O ΣN_I≈11.48 两个激励数字全库查无出处（外部"原文档"，仓库无 DeltaQ
  实现）；(b) secant 缺 κ 限幅/翻号检测（T-4a'/T-5' 发散实录）；(c) 换权重
  只移除算符假饱和，物理可达域仍由体系刚度封顶（T-18 教训）且不可跨体系
  外推；(d) 偶极约束↔efield 对偶的数值交叉验证（V4）属历史最高危类型
  （屏蔽因子 ~250×、盒子淬火、协议陷阱）；(e) 应力"无贡献"说法存疑且
  V1–V7 无应力验收；(f) veff 注入是全新接线非改造；(g) 一期建议：PW+Becke
  +逐分量 secant+判决性 V1/V2/V3+反假收敛检验，物理可达域过窄即止损。
- 文件：`2026-08-26-realspace-weight-framework-evaluation.md`。

## 2026-08-26 (2): 权重框架 vs SMO 完整方法的计算复杂度对比评审（无代码改动）

- 问题：统一电荷/自旋/极化约束目标下，实空间权重框架的运行时与工程实现
  复杂度，对比当前 SMO 投影完整方法（deltaspin ~8630 行双路径 + DeltaP）。
- 运行时结论：**全面 ≤ SMO 现状**。PW 路径势注入从 per-Hψ 非局域投影算符
  （O(N_band×N_proj×N_pw)×对角化迭代）降为 per-迭代网格标量加
  （O(N_g×N_α)），显著受益；LCAO 打平（W^α_μν=∫α_μ w_α α_ν 对 μ 线性，
  每几何经 Gint 预积分一次 ≈ 一次局域势矩阵构建，与 pre_hr 同频）；读数
  O(N_g×N_α) 更便宜且两基组同码；力无投影子导数链/无新增 Pulay 项；
  外环收敛性预期更好（电荷经局域势强耦合 Hartree，无 DeltaP 弱耦合 λ
  泄漏机制）。
- 工程结论：一期净新增 = 自包含 weight_grid（1–2k 行）+ PW 小接线 +
  LCAO Gint 新通道（gint/gint_dvlocal 基建现成，按新建估算）；低于
  DeltaSpin 双路径历史成本，长期单口径维护面显著下降；迁移期双口径并存
  需设旧口径下线时间表。
- 统一目标修正：电荷/自旋/分子偶极统一成立（增量成本≈零）；**体相周期
  极化不可统一**（PBC 位置算子无定义，Berry/Wilson 机制不可绕过，DeltaP
  栈保留）；可选协同：DeltaP per-atom γ 分解换 ⟨ψ|w_I|ψ⟩ 实空间权重，
  低成本修复 2026-07-11 诊断的 partition of unity 失败（二期后选项）。
- 无新否决项；前轮 R6（应力待证）/R8（LCAO 新建通道）维持。
- 文件：`2026-08-26-realspace-weight-complexity-comparison.md`。

## 2026-08-26 (3): 权重框架技术点清点——ABACUS/DeltaP 已实现验证的部分（无代码改动）

- 清点结论：方案承重结构几乎全部有已验证支点。关键源码事实：
  (a) **Becke 权重原语已在仓库**——`module_grid/partition.h` 的
  `w_becke`/`s_becke` 即方案 §3.2.1 的 3 阶迭代多项式 f_3，附 Stratmann
  屏蔽变体（解 O(N_at²) 顾虑），有单测但生产未接线；缺口=异核半径修正
  χ_ij 与位置导数 ∂w/∂R；
  (b) veff 注入先例 = module_pot/efield+gatefield（F-2 对拍验证过）；
  (c) LCAO 承重墙 = module_gint（含 gint_dvlocal 力导数核）；
  (d) Hirshfeld 数据源 = charge_init.cpp atomic_rho；
  (e) 外环/护栏/自旋 ±μ/片段约束/delta 模式/驻点 FD 协议/记账恒等式均
  有 DeltaSpin/DeltaP 生产或实测背书。
- 负向验证（历史实验已否决、方案排除正确）：活算符权重（T-17 极限环）、
  同步 GD μ 更新、冻密度内环 BFGS（T-7''）、斜投影约束。
- 一期真正的新写代码仅 4 点：Becke 扩展（χ_ij+导数）、Hirshfeld 构造、
  约束势进 SCF 环（LCAO 侧按新建）、网格读数反馈环；风险最高未实现项
  仍是偶极对偶验证（V4）与应力。
- 文件：`2026-08-26-realspace-weight-tech-inventory.md`。

## 2026-08-26 (4): 权重框架可靠性机制与电荷划分 benchmark 对标（无代码改动）

- 可靠性四层清点：测量层（逐点 sum rule 断言 + 永久审计行 + 观测量=注入
  算符）最强、三层有历史背书；物理可达层只能诊断不能保证（μ 量级表无定标、
  窗口不可外推）；数值层缺反假收敛检验与 secant κ 护栏；验证层 V4/应力未闭环。
- benchmark 定位：方案划分 = Hirshfeld(1977)/Becke(1988) 成熟布局分析；
  框架本体 = Wu–Van Voorhis CDFT 标准形态，Q-Chem/NWChem/CP2K CDFT 实现
  是最直接对标（同权重同约束形式，对拍 Q(μ) 曲线/约束能/Marcus 重组能）。
- 可执行 benchmark 组合 B1–B8：文献 Hirshfeld 电荷、Multiwfn 同密度对拍
  （消电子结构差异纯对拍分账）、PW≡LCAO 自对拍（实空间权重独有的护城河）、
  CDFT 文献重组能、DeltaSpin 同靶点、efield 对偶（高危）、Bader/DDEC 定性
  趋势、Berry 相位交叉核对。坑：Hirshfeld 电荷系统性偏小，绝对值对标必须
  同泛函同基组同 promolecule。
- 文件：`2026-08-26-realspace-weight-reliability-benchmark.md`。

## 2026-08-26 (5): 权重框架创新性定位（无代码改动）

- 纠正理解偏差："之前没有投影到原子上并约束的算法"仅对 ABACUS 电荷约束
  成立；文献层面 Wu–Van Voorhis CDFT 即原子/片段权重约束（Q-Chem/CP2K
  生产实现），ABACUS 内部亦有 DFT+U 与 DeltaSpin 先例。
- 创新性收敛为四点：① PW≡LCAO 逐位同口径（双基组码独佔，文献空白的
  benchmark 数据）；② 可审计性工程体系（sum rule 审计行/熔断/机器可读
  证书，文献软件无对应物）；③ 统一框架扩展面（偶极通道内建路由，回应
  单极子模型层不适配诊断）；④ ABACUS 生态协同（修 DeltaSpin 病态口径、
  可选修 DeltaP per-atom 分解、μ 升格为物理观测量输出）。
- 定位建议：叙事="基组一致、可审计的 CDFT 实现"，非"新约束算法"；
  生产立项不依赖创新性判据，结论与前四轮"值得尝试"一致。
- 文件：`2026-08-26-realspace-weight-novelty-analysis.md`。

## 2026-08-30: 实空间权重框架一期开发计划（无代码改动）

- 基于 `plan-architecture.md`（五层解耦 M0–M7）+ 前四轮评审，产出一期
  （判决性）开发计划：`docs/superpowers/plans/2026-08-30-realspace-weight-constraint-phase1.md`。
- 一期范围：M0 Becke 扩展（χ_ij+导数）/M1 网格权重/M2 读数/M3a PW 注入/
  M4 逐分量 secant（补 κ clamp+翻号检测+联合熔断，R2/R3 缺口）/M5 记账/
  M7 最小 IO（含 absolute 模式 WARNING 守卫，R12）+ PW esolver 接线 +
  判决性 V1/V2/V3+反假收敛；12 个 Task，TDD 步骤化。
- 关键接线先例已核实：`esolver_ks_pw.cpp:226` 的 deltaspin lambda_loop
  钩子、`module_pot/efield.cpp` 的 veff 注入模式、`module_dipole` 网格归约、
  `module_deltaspin/test/` 单测基建。
- 止损门：V3 物理可达域过窄（R4 κ 封顶）即归档止损；通过则开二期
  （M3b LCAO Gint + M6 力/力矩 + 自旋通道）。
- 文件：`docs/superpowers/plans/2026-08-30-realspace-weight-constraint-phase1.md`。

## 2026-08-31 (2): 一期完成报告实证 Review（无代码改动）

- 两路独立核实（不采信报告文本）：(a) 测试实跑——constraint 9/9、
  partition 1/1、read_input 2/2、elecstate_pw 1/1、weight_grid_mpi 2/2
  全绿；constraint_pw_h2o 集成用例复跑逐项吻合（μ=−0.1765 Ry、6 外步
  CONVERGED、V1 sum rule 机器精度）；(b) 8 commit 代码评审——M4 七护栏
  真实且测试覆盖、观测量==注入算符为数值恒等式验证、三处 bug 修复均有
  回归测试、AGENTS.md 纪律合规。
- 裁定：**通过，可开二期**。发现问题：P1 ❌ 计划 Task 10 (V2) 勾选失信
  （V2 阻塞却标完成，须修正）；P2 ⚠️ inject() 返回值被丢违反自身头文件
  WARNING_QUIT 契约（constraint_loop.cpp:88-89）；P3 ⚠️ deltaspin
  "从未生成"表述不准（实际 2/4 未构建）；P4 ⚠️ 集成用例未注册 ctest；
  轻微：constraint_loop.cpp:113 注释与分支错位、esolver 钩子规模超计划
  口径、M7 自研 JSON 未复用 sc_parse_json（技术债登记）。
- T12 判决成立但附债务：V2（Multiwfn 对拍）未闭环，转入二期前置项；
  "基组无关/口径正确"对外声明在 V2 补拍前不得作出。
- 文件：`2026-08-31-phase1-review.md`。

## 2026-08-31 (3): V2 阻塞消解——重定义为仓库内闭环验证（无代码改动）

- 用户质疑"验证不应依赖外部工具"，成立。V2 风险三层拆解：权重构造 bug
  （单测已覆盖）、FFT 网格积分误差（网格收敛测试内部可验）、文献约定一致性
  （唯一受益于外部参照的层，判据本就宽松 ~0.05 e）。
- V2 重定义：V2a 网格收敛三档（ecutrho 80/160/320，相邻档差 <1e-4）零新
  代码；V2b tools/ 下 numpy 独立参考实现（从 Becke 1988 原始公式重写，
  ~100 行，读 cube 对拍 1e-4，cube_manipulator.py 先例、numpy 可用）；
  V2c 文献带宽核对（宽松）；Multiwfn 降级为可选 V2c'。可选 V2b' 双网格
  内对拍（module_grid 已有 Delley 原子中心网格）。
- 影响：V2 从"外部阻塞"转为"一期内可立即清掉的债务"；phase1-review P1
  的 Task 10 勾选在 V2a+V2b 通过后勾回。
- 文件：`2026-08-31-v2-redefinition.md`。

## 2026-08-31 (4): 二期开发计划（无代码改动）

- 产出 `docs/superpowers/plans/2026-08-31-realspace-weight-constraint-phase2.md`：
  7 个 Task（2.1 债务清零 P1/P2/P4+V2a/V2b 落地；2.2 M3b LCAO Gint 核；
  2.3 LCAO 薄钩子接线+一期 before_scf 技术债下移；2.4 自旋通道 ±μ；
  2.5 M6 力核——纯网格公式双基组同码，绕开矩阵元导数链；2.6 三判决验证
  PW≡LCAO 逐位一致/力 FD stationary4 处方/力矩 FD 对标 DeltaSpin
  0.006 eV/μB；2.7 判决门）。
- 硬约束合规：零新组件/新算法/外部依赖——合规检查表逐项映射现成基建
  （module_gint gamma/k 双变体、M0 已交付导数核、spinconstrain 钩子先例）；
  显式禁止清单：Hirshfeld/Broyden/偶极/应力/Hirshfeld-I/第三方工具/新积分
  框架/新 JSON 库。V2b 改用 C++ 内测独立参考（不用 numpy）。
- 判决门纪律：PW≡LCAO 不一致或力 FD 超判据时**不降低判据**（一致性是
  架构核心卖点，放水即否决架构）。
- 文件：`docs/superpowers/plans/2026-08-31-realspace-weight-constraint-phase2.md`。

## 2026-08-31 (5): Task 2.3 实证 Review（无代码改动）

- 两路核实通过：LCAO 冒烟复跑逐项吻合（6 外步 CONVERGED、μ*=−0.219303873、
  FINAL_ETOT vs ref 偏差 2.4e-11 eV）；MPI 4-rank 与串行差 3.4e-11 eV
  （报告称 ~1e-11，同量级）；PW 回归 4.1e-9 eV；constraint ctest 10/10；
  MODULE_LCAO 2 FAIL 确为既有 CWD 问题（commit 与相关目录零交集）。
- 代码评审：四钩子薄且与 PW 逐行同构、P2 契约双通道完好、配置块下移
  行为等价。补审了漏审的 2.1/2.2：V2a/V2b 真实交付且口径偏差诚实登记、
  ΣW≡S 审计测试 2.0e-15。
- 待办：① phase2 计划 Task 2.1 Step 6 补勾；② M3b（W^α HContainer）生产
  零调用=审计仪器非死代码，头注需补"生产走 v_eff 网格注入"声明，Task 2.6
  升格运行时审计（Tr[W^α·DM] vs ∫w_αρ）或二期收尾评估删除。
- 认可 v_eff 网格注入设计决策（生产路径零新积分代码、k 点自动同构）。
- 裁定：通过，批准继续 Task 2.4 自旋通道。
- 文件：`2026-08-31-task23-review.md`。

## 2026-08-31 (6): Task 2.4 实证 Review（无代码改动）

- 亲自复跑核实（未派代理）：自旋用例 3 外步 CONVERGED、μ*=−0.07233853426、
  q=0.09998 vs t=0.100006、maxdev=2.2e-16、FINAL_ETOT 差 9.5e-10 eV；
  负响应轨迹独立验证（μ=−0.05→q=0.0691，斜率 −1.38）；守卫
  nspin=1+spin → EXIT=1 精确报错；反假收敛成立（m_ref=5.9e-6）；ctest
  constraint 10/10；PW 211 回归 4.1e-9 eV、LCAO 212 回归 2.4e-11 eV。
- 符号修正判定为**正当的实测驱动修正**：物理独立推导自洽（响应函数对角
  元为负、μ>0 排斥自旋上）；diff 为参数泛化（response_sign 默认 −1）非
  改判据；三道 sabotage 验证守卫真实判别；μ=−λ 换算已为 2.6 预案。
- 上轮遗留待办全闭环：Task 2.1 Step 6 补勾、M3b 头注生产旁路声明已补。
- 未独立复核项（低风险登记）：037_PW_FM 回归、sabotage 重做。
- 裁定：通过，批准继续 Task 2.5（M6 力核）。
- 文件：`2026-08-31-task24-review.md`。

## 2026-08-31 (7): Task 2.5（M6 力核）详细实施 Todo（无代码改动）

- 产出 `docs/superpowers/plans/2026-08-31-task25-m6-force-detail.md`：
  2.5.1 权重导数网格（平移不变性自检 Σ_J ∂w/∂R_J + ∂w/∂r ≡ 0）→
  2.5.2 力核（合成密度解析对拍 1e-8 + 牛顿第三定律 1e-10 + 力对 μ 线性）→
  2.5.3 PW 接线（仿 forces_onsite dspin 先例 + 驻点 WARNING 守卫）→
  2.5.4 LCAO 接线（同一力核，验证双基组同码架构声明）→ 2.5.5 出口判据
  （FD 留给 2.6，不在低网格抢跑，R7）。
- 接线落点已核实：PW `Forces::cal_force` 编排 + `forces_onsite.cpp:62`
  dspin 先例；LCAO `source_lcao/FORCE.h`。力核纯网格、双基组同码——
  "权重与基组解耦"的架构红利在力路径兑现。
- 2.6 附加议程登记：M3b 命运判决（升格运行时审计 Tr[W^α·DM] vs ∫w_αρ
  或收尾删除）；力矩 FD 严格 μ=−λ 换算。

## 2026-08-30 (2): M0 Becke 异核修正 + 解析位置导数（T1 完成）

- `partition.h/.cpp`：新增 `w_becke_adjusted`（异核半径比修正 μ'_ij）与
  `w_becke_adjusted_deriv`（∂w_c/∂R_J 解析导数，链式经 drR/dRR 几何导数 +
  s_becke 解析导数）。旧接口 w_becke/s_becke/w_stratmann 未动。
- `test_partition.cpp`：新增 `BeckeHeteronuclearMidpoint`（中点大原子权重
  > 0.5、Σw≡1、半径交换符号反转）与 `BeckeDerivFD`（解析 vs δ=1e-5 中心
  差分 < 1e-6；不在 iR 的中心导数为零）。4/4 PASS，原有测试不回归。
- 修复 1 个实现缺陷：距离变量 `d` 与分量循环变量 `d` 同名遮蔽 → comp0 NaN；
  循环变量改名 `dd` 后解析 vs FD 最大偏差 5.5e-11。
- 文件：`source/source_base/module_grid/partition.h/.cpp`、
  `source/source_base/module_grid/test/test_partition.cpp`、
  `docs/superpowers/specs/2026-08-30-m0-becke-heteronuclear-deriv.md`。

## 2026-08-31: M1 网格权重构造 + 单位分解审计（T2 完成）

- 新建 `source/source_estate/module_constraint/weight_grid.h/.cpp`（Layer 1）：
  每几何一次 `build()`（纯几何、禁密度依赖），每约束一权重数组
  `cw_[alpha][ir_local]`；默认每原子一约束，`set_constraint_atoms` 支持片段
  （原子权重求和同一函数）；近邻表结构 + 可配置 `screening_radius`
  （默认 0 = 全原子参与，空邻居集回退全原子保单位分解）；最小镜像距离处理
  周期性；`max_partition_deviation()` 全局 allreduce 审计。
- 串行单测 5/5 PASS（单位分解 <1e-10、镜像对称 1e-12、确定性重建、截断
  筛选鲁棒、片段约束恒等）；MPI 单测（test_mpi，1/2/4 rank）分布式 vs
  序列参考逐点 <1e-12，非方网格 24×16×20。
- 基准：8000 点 × 3 原子 8.85e-4 s（每点 1.1e-7 s），~1e6 点外推 0.11 s
  ≪ 一步 SCF。
- 文件：`source/source_estate/module_constraint/weight_grid.h/.cpp`、
  `module_constraint/test/weight_grid_test.cpp`、
  `test_mpi/weight_grid_mpi_test.cpp`、
  `source/source_estate/CMakeLists.txt`（模块接入 elecstate objects + 测试）、
  `docs/superpowers/specs/2026-08-31-m1-weight-grid.md`。

## 2026-08-31 (2): M2 约束读数 Q_α=∫w_α ρ dr（T3 完成）

- 新建 `module_constraint/constraint_observe.h/.cpp`：Q_α=Σ_g w_α(g)ρ(g)dV
  （dV=ω/nxyz），nspin==2 取电荷通道 ρ↑+ρ↓（自旋通道预留）；`reduce_pool`
  归约（串行 no-op）。读数侧与注入侧共享同一 WeightGrid（观测量=注入算符）。
- 测试：原子叠加高斯密度对拍（sum rule 1e-8 + 逐原子有界分账 + 收敛性）、
  单点 δ 读数精确钉（1e-12）、ρ≡1 盒体积；MPI reduce 一致性（4 rank
  位一致 + ΣQ==ω）。
- 关键发现：Becke 分账是网格求积量，逐原子"精确 N_I"不成立（误差
  ~(h/σ)²）；sum rule 需要密度在盒边界可忽略（10 Bohr 盒 + σ=1.0 时
  2.1e-4 泄漏 → 20 Bohr 盒后回 FP 地板）。
- 文件：`module_constraint/constraint_observe.h/.cpp`、
  `module_constraint/test/constraint_observe_test.cpp`、
  `module_constraint/test/constraint_test_utils.h`（共享测试夹具）、
  `test_mpi/weight_grid_mpi_test.cpp`（+ObserveReduceConsistent）、
  `docs/superpowers/specs/2026-08-31-m2-constraint-observe.md`。

## 2026-08-31 (3): M4 外环 μ 求解器（T4 完成）

- 新建 `module_constraint/mu_solver.h/.cpp`：逐分量 secant，κ clamp
  [0.3,20]（符号强制负）+ 翻号回退 + 单步限幅 step_max + μ 硬顶限
  mu_max + 平台窗熔断（残差改进 <1% → UNREACHABLE）+ 反假收敛
  （收敛检查先于更新）。熔断附 Q(mu) 端点报告。
- 测试 7/7 PASS（合成 mock，无 SCF）：已知根收敛（单/双通道）、翻号
  护栏+熔断、平通道死通道熔断、软通道顶限熔断、反假收敛、硬通道有界
  极限环。修复历史记录缺陷（观测点 μ 误存为更新后值 → 翻号检测失效）。
- 文件：`module_constraint/mu_solver.h/.cpp`、
  `module_constraint/test/mu_solver_test.cpp`、
  `docs/superpowers/specs/2026-08-31-m4-mu-solver.md`。

## 2026-08-31 (4): M7 最小输入解析 + 语义守卫（T5 完成）

- 新建 `module_constraint/constraint_io.h/.cpp`：ConstraintConfig（type/
  weight_type/target_mode/mu_max/thr/targets）+ configure_constraint 语义
  守卫 + read_target_file + 最小 JSON 子集解析器（"targets" 数组 +
  "atoms" 嵌套/平铺，缺省 fragment i=原子 i）。
- 守卫：weight_type!=becke → ERROR（一期未实现不静默跑）；type!=charge
  → ERROR；无 target → ERROR（禁隐式约束）；mode 非法 → ERROR；
  fragment 数不匹配/下标越界 → ERROR；absolute 模式 WARNING 放行
  （口径差异 ~0.2-0.3 e vs ~e）。
- INPUT 参数注册（`input_parameter.h` + `read_input_item_other.cpp`，
  category=Constraint，availability 门控）：constraint（bool）、
  constraint_type、constraint_weight_type、constraint_target_file、
  constraint_target_mode、constraint_mu_max（缺省 5.0 Ry）、
  constraint_thr（缺省 1e-4 e）。
- 测试 6/6 PASS（constraint_io）+ read_input_item_test 2/2 PASS
  （5 个参数默认值断言）。
- 文件：`module_constraint/constraint_io.h/.cpp`、
  `module_constraint/test/constraint_io_test.cpp`、
  `module_constraint/test/CMakeLists.txt`、
  `source/source_io/module_parameter/input_parameter.h`、
  `source/source_io/module_parameter/read_input_item_other.cpp`、
  `source/source_io/test_serial/read_input_item_test.cpp`、
  `docs/superpowers/specs/2026-08-31-m7-constraint-io.md`。

## 2026-08-31 (5): M3a PW 约束势注入（T6 完成）

- 新建 `module_constraint/constraint_inject_pw.h/.cpp`：veff(ispin,ir) +=
  Σ_α μ_α w_α(ir)；nspin=1 单通道、nspin=2 两通道同加 +dV（charge 耦合，
  自旋差 ±μ 属二期，测试锁定其不出现）；μ 长度≠nconstraint 返回 false
  （外环须 WARNING_QUIT），veff 不动。
- 测试 4/4 PASS：逐点注入（nspin=1 机器精度）、charge-only nspin=2、
  观测量==注入算符（∫ρ·dV/μ 对拍 Q，1e-10）、尺寸守卫。
- 修复 1 个鲁棒性缺陷：`WeightGrid::set_constraint_atoms` build() 前调用
  越界（w_ 空）→ 防御分支；M1 新增 `SetAtomsBeforeBuild` 测试锁定
  两种调用顺序逐点一致（6/6 PASS）。
- 文件：`module_constraint/constraint_inject_pw.h/.cpp`、
  `module_constraint/test/constraint_inject_pw_test.cpp`、
  `module_constraint/weight_grid.cpp`（防御分支）、
  `module_constraint/test/weight_grid_test.cpp`（+1 测试）、
  `module_constraint/test/CMakeLists.txt`、
  `docs/superpowers/specs/2026-08-31-m3a-constraint-inject-pw.md`。

## 2026-08-31 (6): M5 记账 E_con + 审计行（T7 完成）

- 新建 `module_constraint/constraint_accounting.h/.cpp`：
  ConstraintAudit（e_con/max_residual/total_charge/nelec/maxdev/逐约束
  Q/t/mu/res）+ audit() + audit_line()（key=value 机器可读，V1/V2/V3
  脚本可直接解析）。
- 测试 4/4 PASS：单/双约束 E_con 已知值、收敛态归零、审计行令牌断言。
  首跑 2 项失败为 FP 表示差异 → EXPECT_NEAR 1e-12。
- E_con 汇入电子总能量由 Task 8 外环完成（仿 f_en.dp_escon 先例）。
- 文件：`module_constraint/constraint_accounting.h/.cpp`、
  `module_constraint/test/constraint_accounting_test.cpp`、
  `module_constraint/test/CMakeLists.txt`、
  `docs/superpowers/specs/2026-08-31-m5-constraint-accounting.md`。

## 2026-08-31 (7): M8 外环编排 + PW esolver 接线（T8 完成）+ V1/V3 验证（T9/T11）

- 新建 `module_constraint/constraint_loop.h/.cpp`：ConstraintLoop 单例状态机
  （两阶段门控）：REFERENCE 相 μ=0 首个 SCF 收敛记 Q_ref、构建 target
  （delta: Q_ref+delta；absolute: 文件值）并跑首步 secant；CONSTRAINED 相
  每 SCF 收敛执行 M4.step，RUNNING 时强制 conv_esolver=false 续跑，
  CONVERGED/UNREACHABLE 时正常结束；未收敛 SCF 不推进外步。
- esolver_ks_pw.cpp 三处钩子（~40 行，全部受 `PARAM.inp.constraint` 门控）：
  before_scf 建 M1（pw_rhod 网格 + CovalentRadius Å→Bohr）+ 守卫
  （double/CPU/非 double_grid 否则 WARNING_QUIT）；hamilt2rho_single 注入
  get_eff_v()+get_veff_smooth()（仿 run_deltaspin_lambda_loop 先例）；
  iter_finish observe + on_scf_converged + cc_escon 汇入 etot；after_scf
  终审计。
- `fenergy` 新增 cc_escon（calculate_etot 含入；clear_all 顺带补零
  dp_escon/cc_escon）；`base` 库补入 module_grid/partition.cpp（M0 原语
  主二进制需要）。
- 单测 6/6 PASS（loop，含门控/熔断/共享实例）；修 1 个设计缺陷
  （on_scf_converged 缺 conv 门控 → 外步追混合噪声）+ 1 个解析缺陷
  （嵌套 fragments 逗号后空白 → "unterminated atoms array"；
  `NestedSingleElementFragments` 单测锁定）。
- 集成冒烟 PASS：H₂O delta=+0.1 e → 参考 SCF 14 步、约束相 6 个外步
  CONVERGED（res=3.06e-5），FINAL_ETOT=−441.9708 eV。
- V1 PASS：全原子约束 delta=0 → total_charge=8==nelec=8，
  O=6.2555/H=0.87227，maxdev=2.2e-16。
- V3 PASS：±0.05/0.1/0.2/0.3 全可达无封顶（μ*≈−1.7·delta，
  |μ*|max=0.56 Ry）；不可达靶（+5.0 e，mu_max=0.5）熔断 UNREACHABLE 附
  Q(μ) 端点；反假收敛全程成立。T12 判决：可达域宽，开二期。
- V2 阻塞：本环境无 Multiwfn（协议已备：out_chg cube → Multiwfn Becke
  对拍 1e-4 e；内部由 M2 高斯基准覆盖）。
- 文件：`module_constraint/constraint_loop.h/.cpp`、
  `module_constraint/test/constraint_loop_test.cpp`、
  `module_constraint/constraint_io.cpp`（解析修复）、
  `module_constraint/test/constraint_io_test.cpp`（+1）、
  `source_estate/CMakeLists.txt`、`source_estate/fp_energy.h/.cpp`、
  `source_base/CMakeLists.txt`（+partition.cpp）、
  `source/source_esolver/esolver_ks_pw.cpp`、
  `tests/01_PW/211_PW_constraint_h2o/`（INPUT/STRU/KPT/constraint_target.json/README，评审 P4 后由 tests/constraint_pw_h2o 迁入并注册 ctest）、
  `docs/superpowers/specs/2026-08-31-m8-constraint-loop-integration.md`、
  `docs/superpowers/specs/2026-08-31-v1-v3-validation.md`。

## 2026-08-31 (8): 一期评审修复轮（P1–P4 + 轻微项登记）

- P1（勾选失信）：计划 Task 10 (V2) 改回 `[ ]` + 阻塞标注；V2 作为未清
  债务转二期前置（Multiwfn 补拍或 V2a/V2b 仓库内闭环，见
  `2026-08-31-v2-redefinition.md`）；补拍完成前不作"基组无关/口径正确"
  对外声明。
- P2（inject 契约）：`constraint_loop.cpp` inject_potential 检查
  `ConstraintInjectPW::inject()` 两路返回值，任一失败 WARNING_QUIT——
  头文件"must WARNING_QUIT"契约兑现；顺带修正 outer_step Branch A/B
  注释与 `if (absolute)` 分支错位。
- P4（ctest 注册）：`tests/constraint_pw_h2o` → `tests/01_PW/211_PW_
  constraint_h2o`（git mv），INPUT 相对路径化 + `suffix autotest`，
  `CASES_CPU.txt` 注册；`Autotest.sh -g` 生成 result.ref
  （etotref=−441.9708338609649），非 -g 比对 2/2 OK；运行日志复核
  μ=−0.17655、第 6 外步 CONVERGED、audit total_charge=6.3555 nelec=8
  maxdev=2.2e-16。旧 README.md 详细说明由 v1-v3/m8 spec 覆盖，删除，
  保留 1 行式 autotest README。
- P3（措辞）：实测 deltaspin 4 目标注册、#165/#168 PASS、#166/#167
  Not Run——文档已按"2/4 未构建"表述，无残留"从未生成"措辞。
- 回归：constraint 相关 13/13 PASS；deltaspin 2 PASS + 2 Not Run（既有）。
- 轻微项登记（转二期）：esolver 钩子 ~90 行/4 挂载点 vs 计划口径
  "~10 行"（before_scf 配置块下移列入二期）；M7 自研 JSON 解析器未
  复用 sc_parse_json（技术债）。
- 文件：`source_estate/module_constraint/constraint_loop.cpp`、
  `tests/01_PW/211_PW_constraint_h2o/`（INPUT/STRU/KPT/
  constraint_target.json/README/result.ref）、`tests/01_PW/CASES_CPU.txt`、
  `docs/superpowers/plans/2026-08-30-realspace-weight-constraint-phase1.md`、
  `docs/superpowers/specs/2026-08-31-m8-constraint-loop-integration.md`（路径
  同步）、`docs/superpowers/specs/2026-08-31-phase1-review-fix.md`、
  `docs/superpowers/specs/2026-08-31-phase1-review.md`（补修复回执）。

## 2026-08-31 (9): 二期 Task 2.1 债务清零收尾——V2a 网格收敛 + V2b 独立参考 + P1 勾回

- V2a（零新代码，纯跑）：H₂O 参考态三档 ecutrho=80/160/320（显式
  nx=ny=nz=81/120/162，波函数基组三档相同 34457-G，密度为同一 40 Ry
  带限场更细采样）→ Q(O)=6.2554680/6.2554378/6.2555199，相邻档差
  max 8.2e-5 <1e-4 ✓；FINAL_ETOT 变分单调下降 ✓。
- V2a 解耦复核（临时工具 /tmp/v2a_decoupled，链接生产 partition.cpp，
  不提交）：单次 162³ 密度（out_chg cube）在 54³/81³/162³ 整数比子采样
  上重算——81-vs-162 差 ~5e-5 <1e-4 ✓，54³ 过粗 ~1e-3（确认误差随 h
  增大）；**严格单调不成立**（Becke 切换面网格对齐振荡 ~1e-4 量级），
  登记口径偏差：操作判据=收敛带宽 <1e-4 e。
- V2b（提交）：`constraint_observe_test.cpp` 新增 `IndependentReferenceBecke`
  ——测试内从 Becke 1988 原始公式独立重写权重（p(x) 迭代 3 次、s(mu)、
  连乘归一化，不调生产 w_becke*），同核半径（生产 adjusted≡纯 Becke）
  合成密度对拍逐原子 Q_I <1e-8 PASS。
- P1 勾回：phase-1 计划 Task 10 改注"V2=V2a+V2b 替代完成（Multiwfn 降级
  可选 V2c'）"并勾回 [x]；phase-2 计划 Task 2.1 Step 1-5 全部 [x]。
- 回归：constraint 相关 9/9 PASS（含新测试）；deltaspin 2 PASS + 2 Not
  Run（既有）。
- 文件：`module_constraint/test/constraint_observe_test.cpp`（+1 测试）、
  `docs/superpowers/specs/2026-08-31-v2a-grid-convergence.md`、
  phase-1 计划（Task 10 勾回）、phase-2 计划（Task 2.1 勾选）。

## 2026-08-31 (10): 二期 Task 2.2 M3b——LCAO 约束矩阵 W^α_μν（Gint 核）

- 交付：`constraint_inject_lcao.h/.cpp`（新）+ `test/constraint_inject_lcao_test.cpp`（新）。
  `build(cw, gint_info)` 每约束经**生产** `ModuleGint::cal_gint_vl`（权重场扮演
  局域势）预积分 W^α_μν=∫φ_μ w_α φ_ν dr 到与 LCAO 哈密顿同型的
  `HContainer<double>`（每几何一次，对 μ 线性）；`add_weighted` 每 SCF 迭代
  H += Σ_α μ_α W^α（μ=0 跳过，按值 no-op）。零新积分框架——纯复用
  module_gint vlocal 核；gamma/k 共用实空间核（k 点由 esolver H(R)→H(k)
  变换处理，与 Veff 完全同构）。
- 测试（TDD：先写测试→跑通→反向破坏验证）：4/4 PASS。
  - `MatrixElementVsDirectGrid`：2-H 二聚体玩具（每原子 1 归一化高斯 s 轨道，
    40³ 网格、rcut=5 Bohr），解析权重 w1=0.5(1+x/L)、w2=1−w1；Gint 核 vs
    同网格直接求积（测试内从插值表独立重建 Hermite 求值）逐矩阵元相对差
    实测 **3.4e-15**（判据 1e-10）。
  - `PartitionSumRuleEqualsOverlap`：Σ_α W^α == S 实测 **2.0e-15**（机器精度，
    单位分解矩阵元级审计；W1[0,0]+W2[0,0]=0.7075+0.2925=1.0000=S[0,0] 自检）。
  - `AddWeightedMatchesLinearCombination` / `ZeroMuIsNoOp`：位相等。
  - 反向验证：移除 build() 内核调用 → 恰两个核相关测试 FAIL，恢复 4/4 PASS。
- 测试侧脚手架经验（3 处首跑失败均非实现缺陷）：① pw_basis_big.h 需先包含
  pw_basis.h/pw_basis_sup.h；② PARAM.globalv 是 const 引用，须写 PARAM.sys
  （private，靠测试 private/public 展开）；③ GintInfo 依赖 iat2it/iat2ia/
  itia2iat 索引表，UcellTestPrepare 不填充——按 module_hcontainer/test
  prepare_unitcell.h 脚手架模式手工填充。
- 回归：constraint 全量 ctest 10/10 PASS（含新目标）；deltaspin 2 PASS +
  2 Not Run（既有）。
- 文件：`source_estate/module_constraint/constraint_inject_lcao.h/.cpp`（新）、
  `source_estate/module_constraint/test/constraint_inject_lcao_test.cpp`（新）、
  `source_estate/module_constraint/test/CMakeLists.txt`（新目标
  MODULE_ESTATE_constraint_inject_lcao，显式编译 module_gint/hcontainer/ao
  源文件——这些对象库按 __MPI 编译，与串行测试不兼容）、
  `docs/superpowers/specs/2026-08-31-m3b-constraint-inject-lcao.md`（新）。
- Next：Task 2.3 LCAO esolver 薄钩子（before_scf 配置+W^α 预建 / hamilt2rho
  H+=ΣμW / iter_finish 读数+外步）+ PW/LCAO 共用配置块下移 + H₂O LCAO 冒烟。

## 2026-08-31 (11): 二期 Task 2.3——LCAO esolver 接线 + 一期技术债下移

- 交付（LCAO 四钩子，全部薄钩子，镜像 PW 通道）：
  - `before_scf`：`constraint::configure_from_inputs`（共享配置）+ 
    `ConstraintLoop::init(ucell, pw_rhod, cfg, radii, nelec)`——权重场建在
    密集网格 pw_rhod（与 v_eff/chr.rho 同分布）。
  - `hamilt2rho_single`（HSolver 前）：`inject_potential_lcao(iter, v_eff)`——
    **网格注入**决策：把 μ·w 加到密集网格 v_eff，由 Veff::contributeHR 的
    **生产 cal_gint_vl** 积分进 H(R)（Gint 线性性 ⇒ H += Σμ_α W^α），
    与 PW 逐项同构；参考相 μ=0 按值 no-op；内环迭代跳过。
  - `iter_finish`（ESolver_KS::iter_finish 后）：observe + on_scf_converged
    + cc_escon + calculate_etot，与 PW 同款两段式门控。
  - `after_scf`：final_report。
- 一期技术债：PW before_scf ~50 行配置块（守卫/读靶文件/configure/
  共价半径表）下沉为 `constraint_io::configure_from_inputs`，PW/LCAO 共用
  同一守卫、默认、半径表；esolver 侧各留 ~12 行薄钩子。
- `constraint_loop.h/.cpp`：新增 `inject_potential_lcao(iter, v_eff)`
  （只注入 v_eff，不碰 veff_smooth——LCAO 的 veff_smooth 在 FFT 网格上，
  LCAO 哈密顿不读它；P2 契约保留：长度不匹配 WARNING_QUIT）。
- 测试（TDD：先集成用例失败→实现→通过）：
  - 新集成用例 `tests/02_NAO_Gamma/212_NAO_constraint_h2o/`（已注册
    CASES_CPU.txt，照 P4 先例迁入标准用例树）。基线旧二进制 0 条
    `[constraint]` 行（静默忽略，失败态确认）；实现后串行 6 外步
    CONVERGED（Q_ref=6.407956559、μ*=−0.219303873 Ry、maxdev=
    2.220446049e-16）；MPI 4 rank 同 6 步 CONVERGED（q/μ/能量与串行
    一致到 1e-11）；经 `Autotest.sh -r` 对拍 result.ref PASS。
  - PW 回归：211 用例重跑 Q_ref=6.255467998、6 外步 CONVERGED、
    FINAL_ETOT 与 result.ref 偏差 4e-9 eV——配置块下移零回归。
  - 单测：`ConstraintIOTest.ConfigureFromInputsShared`（DISABLED/ERROR×3/
    OK 五分支 + 共价半径表 Bohr 换算）。
- 回归：constraint ctest 10/10 PASS；`ctest -R MODULE_LCAO` 29/33 PASS，
  2 FAIL + 2 Not Run 均为既有环境问题（parallel_*.sh 未拷入构建树、
  deltaspin 未构建），非本次回归。
- 文件：`esolver_ks_lcao.cpp`（+4 钩子）、`esolver_ks_pw.cpp`（配置块
  下沉）、`module_constraint/constraint_io.h/.cpp`（+configure_from_inputs）、
  `module_constraint/constraint_loop.h/.cpp`（+inject_potential_lcao）、
  `module_constraint/test/constraint_io_test.cpp`（+1 测试）、
  `tests/02_NAO_Gamma/212_NAO_constraint_h2o/`（新用例）、
  `docs/superpowers/specs/2026-08-31-lcao-esolver-wiring.md`（新）。
- Next：Task 2.4 自旋通道（±μ 拆分注入、m 通道读数、nspin 守卫）。

## 2026-08-31 (12): 二期 Task 2.4——自旋通道（±μ 拆分注入 + m 通道读数 + nspin 守卫）

- 实现：`constraint_observe.h/.cpp`（DensityChannel 枚举 + spin 读数
  m=ρ↑−ρ↓ + nspin≠2 → WARNING_QUIT）、`constraint_inject_pw.h/.cpp`
  （channel 参数 + V_up += μw / V_dn −= μw 拆分注入 + 单通道缓冲
  return false）、`constraint_io.h/.cpp`（configure nspin 参数 +
  type=spin && nspin≠2 → ERROR）、`mu_solver.h/.cpp`（response_sign
  通用参数，默认 −1）、`constraint_loop.cpp`（channel 接线 +
  response_sign=−1）。
- 关键实证（推翻实现期假设，如实登记）：集成用例实测自旋响应为负
  （dQ_m/dμ≈−1.38 e/Ry）——"V_up += μw 吸引自旋上"的推理是错的（正势
  排斥）。自旋与电荷同为负响应（密度响应函数对角元为负）；本框架 μ 与
  DeltaSpin λ 符号相反（μ=−λ），2.6 对标时按此换算。response_sign 的
  spin=+1 覆写已移除。
- 失败测试先行 + 三道反向破坏验证各恰中目标 FAIL（nspin 守卫移除→2
  FAIL；注入符号翻转→SplitInjectionSpin FAIL；response_sign=+1→
  SpinChannelConvergesOnLinearResponse FAIL）。
- 自旋集成用例 `tests/01_PW/212_PW_constraint_h2o_spin/`（nspin=2、
  delta=+0.1 μB on O）：参考相 μ=0 → m=5.9e-6（反假收敛：自由跑不得
  收敛到 0.1）；3 外步 CONVERGED，μ*=−0.07234 Ry，q=0.09998，
  maxdev=2.2e-16；etotref=−442.0408674948625 eV 对拍 OK。
- 守卫集成：nspin=1 + spin → before_scf WARNING_QUIT（EXIT=1，精确
  错误信息）。
- 回归：constraint ctest 10/10；PW 211（电荷 μ*=−0.1765）OK；
  037_PW_FM（nspin=2）OK；LCAO 212_NAO_constraint_h2o OK。
- 文件：`docs/superpowers/specs/2026-08-31-spin-channel.md`（新）。
- Next：Task 2.5 M6 力核（F_J=−Σμ∫ρ∂w/∂R_J，纯网格，PW/LCAO 同一核）。

## 2026-08-31 (13): Task 2.5.1——M1 扩充：权重位置导数网格 ∂w_α/∂R_J

- 实现：`weight_grid.h/.cpp` 新增 `build_derivatives()`（每几何一次，缓存
  `wat_deriv_`/`dw_`，布局 `[alpha][(J*3+d)*nrxx_+ir]`）、
  `weight_derivative(alpha,J,d,ir)`、`derivatives_built()`；
  `set_constraint_atoms` 分支 B 同步重导 dw_。
- 失败测试先行（TDD）：`DerivGridAnalytic`（组装网格 vs M0 核逐点一致 1e-12）、
  `DerivGridCoincidentPointZero`、`DerivGridTranslationInvariance`
  （Σ_J ∂w/∂R_J + ∂w/∂r ≡ 0，1e-10）、`DerivFragmentConstraint`；
  MPI 侧 `DerivGridMPI`（4 rank vs 串行逐点一致 1e-12）。
- 修复 3 处 bug：
  1. eR 方向：`min_image_displacement` 返回 原子→网格点，M0 核约定
     网格点→原子，取反（实现已改对）。
  2. 测试 helper `eval_geom` 的 wrap 平局边界：须用 `−wrap(rfrac−taud)`
     与生产完全同构（±0.5 处两取像不同）。
  3. `partition.cpp` M0 核 s=0 的 0/0 NaN：μ=±1（网格点在原子连线延长线）
     时 `sp/s` 除零；该因子导数为 0，加 `s!=0`/`1−s!=0` 守卫跳过精确。
- 关键认知（如实登记）：tie-break 边界（原子恰在 ±0.5 分数坐标）处 `w(R)`
  不可微——中心差分给"平均导数"、解析链式给"解析侧"值（grid=0.893 vs
  fd=0.000）。测度零、对力积分无影响；测试跳过图像不稳定探针
  （`|wrap_frac|≥0.49`），实现不改。调试测试 `DbgTieBreak` 已删除。
- CMake 修复（既有问题）：`partition.cpp` 自 M8 入 `base` OBJECT 库后，
  `weight_grid_mpi` 测试目标直编它导致 multiple definition（本构建树从未
  链成过该目标）；按串行 `weight_grid` 模式移除直编行，由 `base` 提供。
- 回归：weight_grid 10/10、MPI 3/3（4np）、partition 4/4、
  `ctest -R constraint` 10/10 全绿。
- 文件：`weight_grid.h/.cpp`（+build_derivatives）、`weight_grid_test.cpp`
  （+4 测试）、`weight_grid_mpi_test.cpp`（+DerivGridMPI）、
  `partition.cpp`（s=0 守卫）、`test_mpi/CMakeLists.txt`（去重）、
  `docs/superpowers/specs/2026-08-31-m6-deriv-grid.md`（新）。
- Next：Task 2.5.2 M6 力核 `constraint_deriv`（F_J=−Σμ∫ρ∂w/∂R_J，
  charge/spin 双通道 + reduce_pool 归约；合成密度解析对拍 / 牛顿第三定律 /
  μ 线性三失败测试）。

## 2026-08-31 (14): Task 2.5.2——M6 力核 constraint_deriv

- 实现：`constraint_deriv.h/.cpp` 新增 `constraint_force(wg, rho, nspin,
  channel, mu, force)`：F_J^d = −Σ_α μ_α Σ_g ρ(g)·∂w_α/∂R_J^d·ΔV；
  通道折叠（spin=m / charge nspin1+2 三分支）、μ 零乘子短路、reduce_pool
  池归约 + 累加语义；守卫（导数网格未构建 / spin 需 nspin=2 / μ 长度 /
  force 形状）WARNING_QUIT。
- 失败测试先行：`ForceOnSyntheticDensity`（合成高斯密度 vs M0 核固定点求积
  1e-8 + Q 求积 5 点差分 1e-8，实测 2.2e-10/2.4e-10）、`NewtonThirdLaw`
  （刚性平移恒等式，observer 平移 FD 参考，1e-9，实测 7e-13）、
  `ForceLinearInMu`（1e-12 + μ=0 恒零）、`SpinChannelReadsMagnetization`
  （m 通道读数 1e-12）。
- 关键认知（如实登记）：
  1. 参考求积必须复刻 min-image 周期约定——直接距离在越胞/跨 tie-break 平面
     处是错误分支，导致 H 分量导数积分符号翻转（三路参考对拍暴露）。
  2. 多中心一中心式求积每中心覆盖全空间，叠加 nat 次——力参考改固定单中心。
  3. 计划"Σ_J F_J ≡ 0"仅对常密度成立，且常密度网格和受 tie-break 尖点
     O(Δx) 污染；改断言精确恒等式 Σ_J F_J = −Σ_α μ_α dQ_α/dt，参考 =
     网格 observer 刚性平移 5 点 FD（同网格、无导数核，7e-13 一致）。
     连续求积 ∫w_α∇ρ 对尖 H 权重不收敛（nrad 140→300 仍漂 1.8e-6）。
- 回归：constraint ctest 12/12（含新目标 MODULE_ESTATE_constraint_deriv）、
  partition 4/4 全绿。
- 文件：`constraint_deriv.h/.cpp`（新）、`test/constraint_deriv_test.cpp`（新）、
  `test/CMakeLists.txt`（+1 目标）、`docs/superpowers/specs/2026-08-31-m6-force-kernel.md`（新）。
- Next：Task 2.5.3 PW 力接线（Forces::cal_force + 驻点 WARNING 守卫）。

## 2026-08-31 (15): Task 2.5.3——PW 力接线（cal_force_constraint + 驻点守卫）

- 实现：`constraint_loop.h/.cpp` 新增 `compute_force(rho, nspin, forcecon)`
  ——懒建导数网格（每几何一次）、驻点守卫（mu_norm>0 且未 CONVERGED →
  WARNING"residual O(|Q−t|)"，不阻断）、未启用 no-op、调 2.5.2 核。
  `forces.h/.cpp` 新增 `cal_force_constraint` 编排（cal_force_cc 前调用，
  仿 dspin 先例位置）；总力 `if (PARAM.inp.constraint) force += forcecon`；
  `test_force` 下独立打印 `#CONSTRAINT  FORCE (Ry/Bohr)#` 块。
  `source_estate/CMakeLists.txt` 主库 + `constraint_deriv.cpp`；constraint_loop
  测试目标同步 + 该源。
- 失败测试先行：`ComputeForceZeroWhenDisabled`（no-op 不碰缓冲）、
  `ComputeForceConvergedMatchesKernel`（环输出 vs 直调核**逐位一致** +
  力非零）、`ComputeForceZeroWhenMuZero`（target==Q_ref → μ*=0 → 力精确零）。
- 集成冒烟（211_PW_constraint_h2o，relax_nmax 1 触发 cal_force，mpirun -np 2）：
  μ≠0 相 6 外步 CONVERGED、μ=−0.17655（README −0.1765 吻合）、力块非零
  （O z=+0.0993、H1/H2 x=∓0.0963 z=+0.0722 Ry/Bohr）；μ=0 参考相力块恒零。
  驻点守卫两相均未触发（收敛），warning.log 无守卫记录。
- 测试期修复：`ComputeForceConvergedMatchesKernel` 直调核前补
  `wg->build_derivatives()`（fixture 网格未建导数缓存触发核 WARNING_QUIT，
  反向证明守卫真实；环路径在 compute_force 内懒建不受影响）。
- 回归：constraint ctest 12/12、partition 4/4；主库 forces.cpp/elecstate
  （含新源）编译无警告。
- 文件：`constraint_loop.h/.cpp`、`forces.h/.cpp`、`source_estate/CMakeLists.txt`、
  `test/CMakeLists.txt`、`test/constraint_loop_test.cpp`、
  `docs/superpowers/specs/2026-08-31-m6-force-pw-wiring.md`（新）。
- Next：Task 2.5.4 LCAO 力接线（FORCE.h/.cpp，调同一 constraint_force 核，
  ρ 走 pw_rhod——"双基组同一核"验证点）。

## 2026-08-31 (16): Task 2.5.4——LCAO 力接线（FORCE_STRESS 调同一核）

- 实现：`FORCE_STRESS.cpp`（Force_Stress_LCAO::getForceStress）新增
  forcecon 分量——`ConstraintLoop::instance().compute_force(
  pelec->charge->rho, nspin, forcecon)`（与 PW 完全同一代码路径，仅密度
  指针不同；NCPP 下 pw_rhod≡pw_rho，chr.rho 与共享权重场同网格）；总力
  累加 `if (PARAM.inp.constraint) fcs += forcecon`（H_HK 块后）；test_force
  下打印 `#CONSTRAINT  FORCE (Ry/Bohr)#`（与 PW 块同名同单位）。零新
  依赖；无第二份力代码。
- 集成冒烟（212_NAO_constraint_h2o，relax_nmax 1 + test_force 1，
  mpirun -np 2）：μ≠0 相 6 外步 CONVERGED、μ*=−0.2193、Q_ref=6.407956559
  （与二期评审实测吻合）、力块非零（O z=+0.1090、H1/H2 x=∓0.1072
  z=+0.0830 Ry/Bohr）；μ=0 参考相力块精确全零。驻点守卫未触发。
- 回归：主库 abacus_basic_para 重链无警告；212_NAO 冒烟 EXIT=0；既有
  constraint ctest 12/12（本 Task 未触碰核与环，仅加 LCAO 编排钩子）。
- 文件：`source/source_lcao/FORCE_STRESS.cpp`、
  `docs/superpowers/specs/2026-08-31-m6-force-lcao-wiring.md`（新）。
- Next：2.5.5 出口判据汇总；Task 2.6 三判决（PW≡LCAO 逐位、力 FD
  stationary4、力矩 FD；FD 网格前提写死 ecutwfc=100/ecutrho≥400）。

## 2026-08-31 (8): 进展总结文档（无代码改动）

- 产出 `2026-08-31-constraint-framework-progress-summary.md`：截至 HEAD
  3351ff6d3 的全景总结（18 commit），重点为测试总览——12 个 ctest 目标
  全绿（当前 HEAD 实测复核 12/12）、3 个集成用例对拍偏差
  （4.1e-9/9.5e-10/2.4e-11 eV）、判决性验证 V1/V2a/V2b/V3 全表、三道
  sabotage 验证、MPI 一致性、评审链 4 轮问题闭环表。
- 边界登记：力未过 stationary4 FD（2.6 前不可生产用）；M3b 悬置资产命运
  留 2.6；V2c' 可选；037 回归与 sabotage 重做属低风险未复核项。
- 备注：Task 2.5 全部四个子步（含 2.5.4 LCAO 力接线 52aa1e436）已完成，
  该 Task 整体尚未经过评审——列入下轮评审议程。

## 2026-08-31 (9): Task 2.5（M6 力核）实证 Review + 总结文档并入（无代码改动）

- 亲自复跑核实：PW 211（test_force=1）CONSTRAINT FORCE 块 O z=+0.09929、
  H x=∓0.0963、z=+0.0722 Ry/Bohr 与 spec 逐项吻合；**总力平移不变性**
  ΣF≈4e-5 eV/Å≈0（含约束块；约束块自身不求和为零属预期——KS 块在约束
  密度处补偿）；μ=0（delta=0 变体）约束块精确全零（零乘子短路实证）；
  LCAO 212_NAO 力块 O z=+0.10902 与 spec 吻合，FORCE_STRESS.cpp:468 与 PW
  同调一个 constraint_force 核（无双份力代码）。
- 守卫实证：compute_force 懒建导数网格 + 驻点守卫（外环未收敛 WARNING
  "residual O(|Q−t|)"）；核对未建导数网格的直调 WARNING_QUIT（开发期
  "修复 1 处"声称的核守卫真实）。ctest 12/12 在 HEAD 3351ff6d3 复核全绿。
- 裁定：**通过**。边界不变——本轮验证管线正确性，力的物理精度（FD 对拍）
  属 Task 2.6，此前力不可用于生产。评审结果已并入总结文档 §3.7/§3.8。
- 文件：`2026-08-31-constraint-framework-progress-summary.md`（§3.7 表 +
  §3.8 实录）。

## 2026-08-31 (10): 术语词汇表（无代码改动）

- 应协作者问答产出 `deltap-constraint-glossary.md`：SMO 展开式（仓库唯一
  记录=Smoothed Maximum Overlap，非 Symmetrized Mulliken Orbitals）、SMO
  简单投影 vs SMO/Löwdin 两口径边界、raw_sum/tilde_sum 精确定义、escon
  词源（fp_energy.h:48 "spin constraint energy"）、stationary4=第 4 代
  驻点 FD 协议（仓库仅存 v4）、T-/F-系列高频编号索引、γ/Γ/t_Γ* 定义、
  −1244 Ry/11.48 无出处记录（R1 维持）。
- 校正表述登记："修复 DeltaSpin 的 SMO 病态口径"的准确含义=修复"无度量外积和
  作约束观测量"的测量口径（非单位分解+双基组口径分裂），非修改投影轨道本身；仓库
  module_deltaspin 至今仍沿用简单外积口径，论文（npjcm 2026）描述的即此实现——"modulated NAO"
  术语以论文为准（仓库无此字样）。

## 2026-08-31 (11): 电荷+自旋同时约束可行性实测（无代码改动）

- 三组 H₂O（nspin=2）实测：
  A. 电荷双片段（O +0.1 e / HH −0.1 e）CONVERGED，μ 镜像 ±0.088 Ry——
     同类型多片段约束支持；
  B. 自旋双片段（O +0.1 / H1 −0.05 μB）CONVERGED 但 47 外步（单约束仅 3 步），
     μ_O=−0.07236（与单约束一致）、μ_H1≈0——近共线约束对对角 secant 振荡后
     自愈（T-7p 同类），可用但收敛成本高；
  C. 混合 charge+spin：**当前不支持**——constraint_type 为 run 级单值、
     channel 全局；charge_spin 输入被 before_scf WARNING_QUIT 拒绝（实证）。
- 实现混合的改动评估：JSON 逐约束 type 字段 + observe/inject/force 按分量
  取 channel（M2/M3a/M6 已参数化、M4 无关），约 1–2 天；建议立项 Task 2.4.1
  或三期，非判决门阻塞项。
- 文件：`2026-08-31-mixed-charge-spin-test.md`。

## 2026-08-31 (12): 下一步计划——Task 2.6 三判决验证（无代码改动）

- 战略裁定：不重构（无驱动信号）、不续写力代码（开发已完，缺的是验证）、
  实例测试先做判决性而非表征性——**力未过 FD 判决是最大开口风险**
  （DeltaP 84.8→0.0138 eV/Å 教训正发生在力验收环节）。
- 产出 `docs/superpowers/plans/2026-08-31-task26-judgment-validations.md`：
  2.6.0 前置评审（c984b708e M3b 升格 + 037/sabotage 复核清零）；
  2.6.1 PW≡LCAO 逐位一致（<1e-8，含 M3b 运行时审计兑现）；2.6.2 力 FD
  stationary4（判据 0.0128555 eV/Å，双基组 36 腿，算力预算 4-rank 3–6 h，
  ONLY 分批；四级失败归因链：记账恒等式→驻点泄漏→egg-box→导数符号）；
  2.6.3 力矩 FD（<0.006 eV/μB，μ=−λ 换算写死）；2.6.4 自旋补验；
  2.7 判决门（不过不降判据）。
- 二期闭合后序列登记：V6 Au:Si 本职场景、混合约束 2.4.1、三期立项
  （应力推导/偶极协议/Hirshfeld/Broyden）、多自旋约束收敛成本优化。
- 文件：`docs/superpowers/plans/2026-08-31-task26-judgment-validations.md`。

## 2026-08-31 (17): M3b 命运判决——升格运行时审计（Tr[W^α·DM] vs ∫w_αρ）

- 判决：升格（不删除）——W^α HContainer 路径成为生产运行时审计线。
- 实现：`ConstraintInjectLCAO::build` 增 paraV 参数（MPI 分布目标，修复
  transferSerials2Parallels 空 paraV 段错误——串行 hR.add 路径掩盖此缺陷）；
  `trace`（nnr+IJR 双重布局校验的平面点积）+ `audit_weighted_trace`
  （建 W → Tr[W·DM]（reduce_pool 归约）→ 对拍 q_grid，守卫返回 −1）。
  接线在 `ESolver_KS_LCAO::iter_finish`（外环 DONE 时每几何一次，标志
  before_scf 重置；charge→总 DM / spin→磁化 DM）。
- 实测：单测 5/5、ctest 11/11；212_NAO 串行与 -np 2 均出审计线
  `max |Tr[W.DM] − ∫wρ| = 1.51e-08 e`（=SCF 残差量级，矩阵/网格两路径
  生产逐位吻合）。
- 文件：`constraint_inject_lcao.h/.cpp`、`constraint_loop.h`（weight_grid/
  done/type 访问器）、`esolver_ks_lcao.h/.cpp`（标志+接线）、
  `test/constraint_inject_lcao_test.cpp`（+1 测试）、`source_estate/
  CMakeLists.txt`（主库 +constraint_inject_lcao.cpp）、spec（新）。
- Next：Task 2.6 三判决（PW≡LCAO 逐位 / 力 FD stationary4 / 力矩 FD）。

## 2026-09-07 (1): Task 2.6.0 前置评审闭环 + np=4 MPI 空目标段错误修复

- 评审 c984b708e（M3b 升格运行时审计）四项 (a)-(d)：(a) paraV MPI
  传递与 transferSerials2Parallels——**发现真实缺陷**（见下 bug 清单）；
  (b) trace() nnr+IJR 双重布局守卫评审正确；(c) 接线正确、默认零开销
  （无约束直接跳过）；(d) 单测 12/12 绿。
- 低风险复核清零：037_PW_FM 5/5；三道 sabotage 评审者亲做各恰中
  目标后恢复；PW constraint 集成 211/212 4/4。
- 修复 np=4 段错误：`ConstraintInjectLCAO::build` 增 `dm_layout` 可选
  参数，MPI 目标 W 改为生产 DM 布局的逐位孪生（永不为空 + trace 配对
  构造保证）；`audit_weighted_trace` 传入 dmr。验证：212_NAO np=1/2/4
  FINAL_ETOT 与 result.ref 一致、audit=1.5126e-08 e 三档 rank 同量级。
- 文件：`constraint_inject_lcao.h/.cpp`（+dm_layout 参数与 A1/A2 分支、
  audit 传参）、spec（新 `2026-09-07-task26-review-m3b-np4-fix.md`）。
- Bug/Fix：c984b708e 引入——np≥4 下 rank 网格域不覆盖原子时 IJR 派生
  目标容器为空，transferSerials2Parallels 解引用空 atom-pair 越界
  （生产 DM/HR 用邻接表布局因此不崩）；Fix=DM 布局孪生。
- Next：Task 2.6.1 PW≡LCAO 逐位一致（同密度同网格读数 Q_α<1e-8、
  同靶 μ*<1%、M3b 审计随跑）；随后 2.6.2 力 FD / 2.6.3 力矩 FD /
  2.6.4 自旋反假收敛 + 4-rank 逐位一致；2.7 判决门。

## 2026-09-07 (2): Task 2.6.1 准备——PW→LCAO 密度回读机制验证 + FD 冒烟启动

- 目标：2.6.1 "同一收敛密度两基组逐位一致"需要把 PW 密度喂给 LCAO 观测。
  机制验证：PW 211 用 out_chg=1 导出 chg.cube（非 gamma 81³ 实空间网格）；
  LCAO gamma（212 同几何/同网格）init_chg=file 读该 cube。二进制
  {suffix}-CHARGE-DENSITY.restart 回读被 gamma_only 标志不匹配拒绝
  （read_rhog 不实现 gamma↔非 gamma 变换），cube 路径可用
  （read_vdata_palgrid 处理 gamma 布局）。
- 结果（np=2）：LCAO 从 PW cube 起步重收敛到与原子起步**完全同一**
  约束末态——outer step 1 q=6.407956559（Q_ref 不变）、
  μ*=−0.219303885 vs 原子起步 −0.2193038793（差 6e-9）、
  FINAL_ETOT=−466.2533233606761（与 result.ref 差 ~3e-11 eV）：
  回读不扭曲观测/注入路径，机制 OK。
- 注：SCF 会重收敛密度，故"冻结同一密度逐位 Q"尚需不改变密度的观测口
  （现有能力下 2.6.1 逐位判据的严格读数待与 FD 基态结合裁定——两基组在
  R7 高网格下密度接近后比较更有意义）。
- FD 冒烟（流程验证）：低网格（ECUTWFC=50/ECUTRHO=200/SCF_THR=1e-6）
  `ONLY="0_2" run_constraint_fd.sh pw`——base 完成：E0=−465.68975284、
  t*=6.475777687、μ*=−0.19193168 Ry、解析力块抽取正常；2 腿进行中。
  R7 全量 PW FD（18 腿）在冒烟通过后启动。
- Next：冒烟判定（流程/冻结逻辑）→ 启动 R7 全量 PW FD →
  2.6.1 数据块（PW/LCAO Q_ref、μ*、M3b 审计行）→ 2.6.2 判决。

## 2026-09-07 (3): Task 2.6.2 R7 PW 力 FD 18 腿完成——判据 FAIL，进入归因

- 目标：R7 高网格（ecutwfc=100/ecutrho=400/scf_thr=1e-8，np4）PW 力 FD
  18 腿判决（stationary4：绝对冻结 t*=6.478779656，δ=0.005 Bohr，
  判据 |F_FD−F_ana|<0.0128555 eV/Å）。
- 结果（详见 `2026-09-07-task26-r7-judgments.md` §3）：18/18 腿 CONVERGED。
  判据**未过**——PASS 仅 4 轴（O-x/O-y/H1-y/H2-y，|F_ana|≲1e-5 eV/Å），
  FAIL 5 轴：O-z |d|=3.359、H1-x/H2-x |d|=2.335、H1-z/H2-z |d|=1.685 eV/Å。
  失败方向与 μ*(R) 陡变严格对应（Δμ(±腿) 0.0027–0.0055 Ry；PASS 轴 ≤6e-5 Ry）。
- plain 对照：无约束 O-z 双腿 FD=−0.6232 vs F_ana(R0)≈−0.6296 eV/Å
  （|d|=0.0064 PASS）→ FD 机制/单位/δ 排除；问题约束态特有。
- 归因定位（结论先行）：F_ana=F_plain+F_constr（M6，核单测锁定符号）与
  约束态打印能量 E_KS_phys(ρ_μ) 的 R 斜率在 ∂Q/∂R 强方向不一致，
  量级≈μ·∂Q/∂R；端点残差与镜像复现均排除数值噪声。
  两候选根因：(1) 约束相位打印能量非约束 PES 值函数（cc_escon 只补
  μ(Q−t)，缺 μ∂Q/∂R·δR 类修正；外环末段 μ 更新后仅 2–3 电子步）；
  (2) F_constr 加入总力与能量表达式不同源。下轮以"固定 μ 常数外势
  三腿"判决实验切分。
- 文件：spec（`2026-09-07-task26-r7-judgments.md` 全面回填）；
  数据 /tmp/cfd_pw_r7_legs/、/tmp/cfd_r7_repro_b1、/tmp/cfd_r7_plain、
  /tmp/plain_z_{minus,plus}；脚本 /tmp/cfd_pw_r7_run_legs.sh、
  /tmp/cfd_pw_r7_analyze.py、/tmp/cfd_plain_zpair.sh。
- Bug/Fix：待归因（力 FD FAIL；未豁免、未降判据）。力状态保持"未验收"，
  二期不闭合。
- Next：归因实验 (a) 固定 μ 常数势 R0/R0±δ 三腿对照；(b) 审阅
  esolver_ks_pw 约束相位 etot 组成（f_en.n/cc_escon 注入点）；修复后
  R7 全 18 腿重跑；其后 LCAO FD → 2.6.3 力矩 → 2.6.4 → 2.6.1 数据块 →
  2.7 判决门。

## 2026-09-08 (1): 力 FD 根因闭环——SCC 力核被约束 μw 污染，已修复

- 归因判决（承接 09-07 spec §4.1/§4.2 附加数据）：(a) 小 δ 扫描 O-z
  （0.0005/0.001 Bohr）斜率与 δ=0.005 一致到 1e-3 → 无分支/迟滞，确定性记账差；
  (b) R0 test_force 全分解：标准五项和(TOTAL−compen 关系)与 CONSTRAINT 块需代码
  审计 → 候选 2 物证。
- fixed-μ 判决实验（新开关 `ABA_CONSTRAINT_FIXED_MU`，默认关）：μ 冻结=base μ*
  在 R0/R0±δ 三腿——**修复前**打印力 O-z=+1.4772 而 E(R) FD=−1.8796 eV/Å
  （差 3.357，与 re-optimized-μ 的 R7 完全同量级）→ **候选 1（外环/能量记账）排除**；
  力/能量不一致是 fixed-μ 单态固有 → 候选 2 证实。
- 根因：`Potential::get_vnew` 的 vnew 快照含注入的 μw（hamilt2rho_single 先注入、
  cal_converged 后取快照、rebuild 不含 μw）→ vnew=v_phys(out)−[v_phys(in)+μw]；
  `cal_force_scc`（vnew×∂ρ_core/∂R）拾取伪 SCC 力 −μ∂Q_core/∂R（O-z 实测
  +7.230 eV/Å，修复后 −0.003），恰覆盖全部 FAIL 轴（∂w/∂R 强方向）；
  PASS 轴 ∂Q/∂R≈0 不受影响。能量侧因 eband(+μQ)+deband(−μQ) 收敛抵消而不炸。
- 修复：`ConstraintLoop::add_back_constraint_potential()` 把 μw 加回 vnew；
  `Forces::cal_force_scc` 约束态先修正再积分（PW/LCAO/sto 三条力路径同函数一次修齐）。
  fixed-μ R0 复验：O-z +1.4772→−1.8841（FD −1.8796，|d|=0.0045 PASS）；
  H1-x →−1.7091（FD −1.7094）；H1-z →+0.9421（FD +0.9453）。判据 0.0128555 富余。
- 单测：constraint_{loop,inject_pw,inject_lcao,accounting} 24/24 PASS。
- 文件：spec `2026-09-08-task26-r7-scc-fix.md`；改动
  source/source_estate/module_constraint/constraint_loop.{h,cpp}（fixed-mu 开关 +
  add_back）、source/source_pw/module_pwdft/forces_scc.cpp；数据 /tmp/cfd_fixedmu/
  （*.old=修复前）。R7 18 腿 + base 重跑（/tmp/cfd_r7_rerun_fix.log）进行中。
- Bug/Fix：fix 记录=「约束态 SCC 力核 vnew 含 μw → 伪力 O(eV/Å)」；
  fixed-mu 开关为归因工具（默认关），保留。
- Next：R7 PW 18 腿重跑判决表（不豁免）→ LCAO FD → 力矩 FD → 2.6.4 → 2.6.1 → 2.7。

## 2026-09-08 (2): R7 PW 力 FD 修复后重跑——9/9 轴全 PASS

- 全部 18 腿 + R0 参照以修复后二进制重跑（np4，2 并发，每腿 61–75 SCF 次）。
  FINAL_ETOT 与修复前逐位一致（例：0_0± 腿 −466.8218291598797123/
  −466.8218291841495784）→ FD 观测量不变，仅 F_ana 修正。
- 判决表（判据 0.0128555 eV/Å 不豁免，详见 `2026-09-08-task26-r7-scc-fix.md` §7）：
  **9/9 PASS**。原 FAIL 轴：O-z 3.359→0.00433、H1-x 2.335→0.00036、
  H1-z 1.685→0.00321、H2-x 0.00035、H2-z 0.00321；PASS 轴 ≤1.3e-5 不变。
- 结论：**2.6.2 PW 力 FD PASS**；约束态力与能量口径经 SCC-μw 修复后一致
  （包络定理成立，|d| ≈ SCC 残项+compen+腿-μ 差 ~0.005 量级）。
- 集成 result.ref（211/212）只含能量、不含力 → 无需更新；单测 24/24 保持绿。
- Next：2.6.2 LCAO 18 腿 FD（同协议同修复）→ 2.6.3 力矩 FD → 2.6.4 → 2.6.1 → 2.7。

## 2026-09-08 (3): LCAO 力 FD O-z 冒烟 FAIL——归因进展（plain 对照 PASS、候选收窄）

- 承接 R7 PW 9/9 PASS（同 SCC-μw 修复二进制）后启动 LCAO 力 FD。
  R7 协议 O-z 腿（np4 高网格、绝对 t*=6.505559879、μ 每腿重优化、
  自 base 密度 restart）：E(R−δ)=−466.2137612395323、
  E(R+δ)=−466.1998489632887 → F_FD=−2.629 eV/Å；F_ana(R0)=−1.3602401011
  → |d|=1.269 ≫ 判据 0.0128555 → **FAIL 未豁免**（详见 spec
  `2026-09-08-task26-lcao-force-fd-attribution.md`）。
- 归因排除链（物证）：(1) raw-E 口径已用于 PW ✓；(2) SCC-μw 修复后
  SCC 分量 −3e-7 ✓；(3) "Ewald 不随几何"系固定-μ 首批 STRU 坏数据
  （3 文件几何全同 R0）假象——正确位移腿 Ewald 102.8272/103.1329/
  103.4388 正常变化 ✓；(4) 腿内能量收敛 1e-9、系统性差 0.0067 eV/2δ
  非噪声 ✓；(5) 外环容差代价 ~1e-8 Ry ✓。
- plain LCAO 对照（同网格同 δ 无约束）：F_FD=−1.21027 vs F_ana=−1.21040，
  |d|=0.00013 **PASS** → LCAO 通用机制自洽，不一致为**约束态特有**。
- 固定-μ 判决腿（ABA_CONSTRAINT_FIXED_MU，oz_minus2/oz_plus2）：FD 同值
  −2.629、dQ/dz=−0.53 e/Å → FD 面稳健、记账性差；排除 μ(R) 路径假说。
- R0 test_force 分解自洽（分量和+COM 修正=TOTAL −1.360240）；分析力侧无
  隐藏项。剩余候选：A) LCAO μw 走 veff 网格、力侧 fvl_dphi（含 μw 的
  Pulay）+ forcecon 互补闭合在 LCAO 基下不精确；B) escon/forcecon 快照
  不同步。判别实验（O-x/H1-x 双腿，~30–40 min）已设计未跑完（用户叫停
  重测试；半成品在 /tmp/cfd_lcao_morelegs2、脚本 /tmp/ab_mkleg.py）。
- 状态：2.6.2 PW PASS / LCAO FAIL 归因中；2.6.2 残差档位、LCAO 18 腿、
  2.6.3/2.6.4/2.6.1/2.7 未动。力维持"未验收"。
- 待办：重建二进制纳入 constraint_inject_lcao np4 audit 修复（11:51 改、
  bin 11:04，audit-only）；用户批准后先跑 O-x/H1-x 判别腿再定修复。

## 2026-09-08 (4): LCAO 力 FD 归因评审——根因定案（μw Pulay 生命周期缺失）

- 评审 `2026-09-08-task26-lcao-force-fd-attribution.md`：文档质量通过；
  **不批准按原方案跑 O-x/H1-x 判别腿**——现有数据已可定案。
- 根因（证据链，零新 SCF）：(i) 分解表 COM 修正 −2.3594 ⇒ 补偿前净力
  net_z=7.078 eV/Å（约束态特有的平移违反；plain/PW 净力≈0）；(ii) R0
  CONSTRAINT 力块 Σ_z=0.275393 Ry/Bohr=7.081 eV/Å——净力=Σforcecon
  吻合 0.04% ⇒ **μw Pulay（fvl_dphi 对 μw 的导数）在力求值时完全缺失**；
  (iii) 机制：μw 在 hamilt2rho_single 内注入，而 v_eff 每轮 iter_finish
  由 update_pot 重建不含 μw，末轮后无注入 → cal_pulay_fs 读的 pot 无 μw。
  与 PW SCC-μw bug 同族（势生命周期末端丢 μw，PW 丢 vnew、LCAO 丢 v_eff）。
- 候选裁决：A 方向对但机制修正为"生命周期缺失"非"求积不精确"；B 被净力
  指纹排除（标量错位不产生平移违反）。
- 批复路径：cal_pulay_fs 用 pot 修正副本回加 μw（复用
  add_back_constraint_potential）→ 重跑 O-z 腿；**可证伪预言**：net_z≈0
  且 |d|≪判据；原 4 腿方案降为后备。文档建议：净力/补偿前力纳入 FD 归因
  标准检查项；F_ana 补偿前后两值都入档。
- 文件：`2026-09-08-task26-lcao-fd-rootcause-review.md`。

## 2026-09-08 (5): LCAO Pulay 修复实证评审 + 后续批准（无代码改动）

- 核实 `2026-09-08-task26-lcao-fd-rootcause-fix.md`：±δ 腿能量与修复前逐位
  一致（能量路径零改动属实）；独立重算 F_FD=−2.627493、|d|=0.000364
  （判据 0.0128555，35× 富余）；R0 净力 Σz≈0（修复前 +7.078）；RAII 守卫
  代码质量合规；ctest 12/12。两条可证伪预言全成立，根因链闭合。
- "势生命周期末端丢 μw"确认为同族 bug 模式（PW vnew / LCAO v_eff 两例，
  共用 add_back_constraint_potential 修复）——登记：未来任何新注入点
  （应力、偶极）必须过"注入势在力求值时刻是否存活"检查。
- 批准：18 腿全量 → 残余档位 → 2.6.3 → 2.7；**前置要求：一天未提交的
  修复（SCC/Pulay/audit+spec）先按 2–3 commit 提交，重型验收跑必须对干净
  commit**。
- 文件：`2026-09-08-lcao-pulay-fix-review.md`。

## 2026-09-08 (6): 提交整理 + 推送 + 开发者文档（无代码改动）

- 一天修复整理为 4 commit 并推 zdy：ddd485d5c（PW SCC-μw 修复）、
  d6d0e021b（LCAO Pulay RAII 守卫）、757fb1430（M3b np4 dm_layout +
  FD raw-E）、7bd4fd3ee（归因/修复/评审 spec + Task 2.6 计划 + 日志）。
- 产出 `docs/constraint_developer_guide.md`：模块地图（M 编号→文件）、
  数据格式（ConstraintConfig/靶点 JSON/网格布局/审计行）、SCF 数据流全链
  （核心事实：模块从不触碰 ψ 与哈密顿对象，唯一耦合点是 v_eff 与 ρ 网格；
  LCAO 的 H 含 ΣμW^α 靠 cal_gint_vl 线性性隐式成立）、势生命周期陷阱
  （vnew/v_eff 两案，永久检查项）、关键函数↔公式↔单测对照表、覆盖总账
  （未覆盖：response_sign=+1/inject_lcao k 点/fixed_mu）、设计评估
  （得当处 5 条 + 兼容风险分级 7 条：时序契约隐式=高危、单例/channel 全局/
  网格假设=中危）+ 扩展点指南。

## 2026-09-08 (4): LCAO 力 FD 根因修复——μw Pulay 生命周期缺失（评审定案执行）

- 评审（归档 `2026-09-08-task26-lcao-fd-rootcause-review.md`）用归因 spec
  分解表直接定案：COM 修正 −2.3594 eV/Å ⇒ 补偿前 net_z=7.078 eV/Å = Σ
  forcecon（7.081，0.04% 吻合）⇒ 分析力只有 μw 显式一半，基函数导数一半
  （μw Pulay）缺失。裁定不跑 O-x/H1-x 判别腿，改定点修复+可证伪验证。
- 机制代码级核实：收敛轮 `ElecState::cal_converged() → Potential::get_vnew()`
  内部 `update_from_charge()` 重建 v_eff（μw 被抹），SCF 在下次注入前退出
  → 力评估时 `cal_pulay_fs`(fvl_dphi) 读到的 v_eff 无 μw。与 PW SCC bug
  同族（PW 丢 vnew、已修；LCAO 丢 v_eff）。
- 修复：FORCE_STRESS.cpp 新增 `ConstraintPulayPotGuard`（RAII，快照 v_eff→
  `add_back_constraint_potential` 回加 μw→cal_pulay_fs→恢复），包裹 nspin
  1/2 与 4 两处 fvl_dphi 评估；forcecon 仍供显式 ∂w/∂R 半，两半闭合平移不变。
- 可证伪验证（固定-μ 三腿，np4，修复后二进制）：能量与修复前逐位一致
  （FD=−2.627493 eV/Å 不变）；R0 解析 O-z −1.3602401→**−2.6271286**
  （Δ=−1.26689=缺失 μw Pulay）；**|F_FD−F_ana|=0.000364 ≪ 0.0128555 PASS
  （富余 35×）**；R0 全轴净力≈0（修复前净_z=+7.078）→ 两预言均成立。
- 文件：spec `2026-09-08-task26-lcao-fd-rootcause-fix.md`；改动
  source/source_lcao/FORCE_STRESS.cpp（单文件，力路径）。legacy ftable
  （FORCE_gamma/k.cpp）为死代码未动。
- Next：R7 pinned-μ LCAO 18 腿全量重跑（中量，待批准）→ 残余∝|Q−t| 档位 →
  2.6.3 力矩 FD → 2.6.4 → 2.6.1 → 2.7（净力/补偿前力入标准检查、F_ana
  补偿前后双值入档）。

## 2026-09-08 (7): 《统一多约束框架架构重设计》评审（无代码改动）

- 裁定：方向正确、骨架评估准确（ChannelProfile 泛化成立、不变量保留、
  纪律继承完整），**修订后批准阶段 A；B/C 暂缓**。
- 问题清单：P1【内部矛盾】47 步基准=spin+spin 同 kind 近共线（Jacobian 近
  奇异），方案按 kind 分块（块内对角）解决不了其头号动机案例——须改块结构
  或单列近共线处理；P2【排序】2.6 判决门未闭合，架构改动会废验收基线，
  阶段 A 代码必须在 2.6 后启动；P3【未验证】"跨类型耦合强"无实测（偶极通道
  不存在），Broyden 改测量驱动立项；P4 松-紧 SCF 需 Q 噪声预算硬断言
  （κ 是 Q 差商）；P5 schema 迁移需含 3 旧用例 result.ref 链。
- 修订分期：前置=2.6 闭合；A=ConstraintSpec+逐约束 channel+schema 迁移
  （不含 z 权重，偶极留 C 防惰性代码）；B/C 以测量报告为立项前提。
- 文件：`2026-09-08-unified-multi-constraint-redesign-review.md`。

## 2026-09-08 (8): 阶段 A（电荷+自旋混合）分步开发验证计划（无代码改动）

- 用户决策：偶极暂缓，先实现 charge+spin 同时约束；要开发-验证稳步推进。
- 产出 `docs/superpowers/plans/2026-09-08-mixed-charge-spin-stageA.md`：
  A0 纸面决策（target_mode 保持 run 级简化；新 JSON 约束列表格式 +
  旧格式自动转换+deprecation；mu_max 逐约束保留）→ A1 M7 数据模型/守卫
  → A2 M2 逐约束 channel 读数 → A3 M3a 逐约束注入（逐通道恒等式 +
  交叉零项断言）→ A4 M8 接线+M5 kind 标签 → A5 M6 力核逐约束 channel
  → A6 H₂O 混合集成（charge+spin 同原子，注册 ctest，三旧用例逐位回归，
  μ 耦合偏移测量=阶段 B 立项依据）→ A7 文档收尾。
- 验证门 G1–G6 逐 Task 卡死；硬前置=Task 2.6 闭合；sabotage 与守卫一一
  对应；偶极/Dipole kind 守卫拒绝不开发；Broyden/松紧 SCF 不开发。
- 文件：`docs/superpowers/plans/2026-09-08-mixed-charge-spin-stageA.md`。

## 2026-09-08 (9): 阶段 A Task A0——混合约束 schema 决策定稿（纸面，无代码改动）

- 复核硬前置：**Task 2.6 判决门未闭合**——2.6.1（PW≡LCAO 对拍）、2.6.2 LCAO 18 腿全量 +
  残余∝|Q-t| 档位、2.6.3 力矩 FD、2.6.4 自旋反假收敛集成 + LCAO 4-rank、2.7 闭合文档
  均仍开放（PW 18 腿 9/9 PASS、LCAO O-z fixed-μ 三腿 |d|=0.000364 与净力≈0 已 PASS）。
  按计划"闭合前只做 A0"，本轮止于纸面，未动 A1 代码。
- 三决策定稿（记录 `2026-09-08-taskA0-schema-decisions.md`，A1 spec 并入引用）：
  D1 target_mode 保持 run 级（spec 不含 mode；偏离重设计 §1，YAGNI）；D2 新 JSON
  顶层 `constraints` 数组 `{type,target,atoms?,mu_max?}` + v1 `{"targets","atoms"}`
  自动转换 + deprecation WARNING（3 旧用例零修改，G6 逐位回归把关 WARNING 不进
  result.ref 口径；同现 constraints+targets → ERROR；v2 下 run 级 constraint_type 收窄
  v1-only，非默认时 WARNING）；D3 mu_max 逐约束保留（软/硬通道熔断上限不同，
  M4 已按分量处理）。thr 保持 run 级，与重设计偏差登记在记录 §3。
- 数据模型蓝本：ConstraintSpec{kind, atoms, chan(工厂推导,禁手填), target, mu_max}，
  charge=(+1,+1,+1,+1)/spin=(+1,-1,+1,-1)；内部顺序=JSON 顺序；审计行 c[0..N-1]
  A4 起加 kind= 标签。去掉重设计 weight_id（A 阶段仅 Becke 片段权重，atoms 即定义）。
- G1 失败测试清单已固化在记录 §1（MixedConstraintListParsing / MixedGuards），A1 起跑用。
- 文件：本日志 + 计划 `2026-09-08-mixed-charge-spin-stageA.md`（A0 四框勾选）+
  spec `2026-09-08-taskA0-schema-decisions.md`。
- Bug/Fix：无新 bug（纸面轮）。风险登记：v2 解析是自研 JSON 子集解析器首次碰"对象数组"，
  A1 需先扩解析器（白名单 schema，仍拒绝任意 JSON），结构错误路径用失败测试锁定；
  deprecation WARNING 输出流选择以 G6 三旧用例逐位复现为验收。
- Next：待用户批准 2.6 收口路径——路径 1（轻量：2.6.4 反假收敛 1 条 + LCAO 4-rank 单腿 +
  2.6.1 对拍 1 对 + 2.6.3 力矩 FD 单腿，~0.5-1 h np4）或路径 2（原判据全量：
  LCAO 18 腿 + 档位 + 4-rank，~2-4 h np4 并行）；任一闭合后写 2.7 文档 → A1 起跑。

## 2026-09-08 (10): A0 通过 + 2.6 收口路径批复（修订版路径 1）

- A0 裁定通过：D1/D2/D3 有据、偏差登记完整、G1 断言清单可执行；特别认可
  deprecation WARNING 不污染 result.ref 口径的前瞻条款。
- 2.6 收口：批准**修订版路径 1**——轻量 4 项（反假收敛 1 条 / LCAO 4-rank
  单腿 / PW≡LCAO 全 3 原子分划对拍 + M3b trace / 力矩 FD 带 DeltaSpin 同体系
  参照）+ **补强：LCAO H1-x FD 腿一对**（Pulay 修复后变化最大 ±2.2 eV/Å 的轴
  从未过 FD，净力≈0 只证求和不证逐轴）。判据全程不豁免。
- 2.7 文档要求写死：覆盖表诚实呈现（未覆盖 LCAO 轴列明+外推理由）、净力/
  补偿前力入标准检查、F_ana 双值入档、力能力声明限定已验证包络。
- 归档批复：redesign 文档移入 specs/ 并加日期前缀，同步修正评审引用。
- 文件：`2026-09-08-a0-pass-and-26-closure-decision.md`。

## 2026-09-08 (11): Task 2.6 判决门收口——修订版路径 1 五项验证（判据不豁免）

- 批复落地（decision spec `2026-09-08-a0-pass-and-26-closure-decision.md`）：A0 通过；
  2.6 收口=轻量 4 项 + LCAO H1-x 补强腿；2.7 文档要求写死；redesign 归档批准。
- 执行结果（R7 网格 np4；判据不豁免）：
  1. 自旋反假收敛（PW delta=0 集成级）：audit μ=0、res=0、q=t=自然磁矩 4.3e-6，
     **1 外步 CONVERGED**（E=-466.9510093819987）——无假收敛。PASS。
  2. LCAO 4-rank 单腿（R0 fixed-μ）：np1/np4 ETOT 差 3.7e-12 eV，audit 与 9 力分量
     逐位一致（最大差 ~2e-10）。PASS。
  3. PW≡LCAO 3 原子分划对拍（δ=[-0.1,+0.05,+0.05]，PW 211 导 cube → LCAO 读入）：
     双基组 CONVERGED、partition-of-unity maxdev=2.2e-16；LCAO M3b trace=2.54e-8 e
     （残差地板级）；跨基组端点差 Δt_O=0.0268 e、μ 差 ~15% 归因基组自由密度差。
     裁定：算子口径 PASS；**严格同密度跨基组 <1e-8 需只读观测口——登记开放项**
     （现有 init_chg=file 会重收敛密度，09-07(2) 已知限制）。
  4. 力矩 FD（R7，DM=0.01，base m*=0.1000021944 μ*=-0.07193070771）：hi/lo 腿
     CONVERGED；**raw-E 口径 T_FD=0.978556 vs T_ana=0.978667，|d|=0.000111 ≪0.006
     PASS（~54×）**；μ(m) 三点线性 dμ/dm=-0.723。DeltaSpin 同体系同靶点参照
     （遗留功能 ecut20 冒烟）：O λ*≈-10.5..-10.8 eV/μB——**符号与 μ=-λ 一致**，
     量级 ~10× 差归因 on-site 投影 vs Becke 口径 + 冒烟未全收敛，记录不入判据。
     另：repo 力矩工具的 E'=E-μt 口径是伪项（T_FD'=2.94 FAIL）——与力归因同源，
     **工具缺陷登记**。
  5. **LCAO H1-x FD 补强腿**（fixed-μ，±0.005 Bohr）：F_FD=-2.2241221 vs
     F_ana=-2.2238993，|d|=0.000223 ≪0.0128555 PASS（~58×）——变化最大轴证实。
- 能力声明（2.7）：约束态解析力在限定包络可用（H₂O 类、|μ|≲0.5 Ry、res<1e-4、
  双基组 R7）；覆盖表逐轴诚实呈现（LCAO 余 7 轴未跑=外推，理由=机制级修复+双极端轴
  FD+PW 9/9 包围）；净力/补偿前力入标准检查；F_ana 补偿前后双值入档。
- 文件：closure spec `2026-09-08-task26-closure.md`；redesign 文档归档
  `docs/superpowers/specs/2026-09-08-unified-multi-constraint-redesign.md`
  （评审引用同步修正）；批复记录 + dev log 已入库。
- Bug/Fix：无代码改动；登记 2 个工具/测量开放项（力矩工具 E' 口径；
  PW≡LCAO 严格读数需只读观测口）。
- Next：提交本轮 + 批复记录 + redesign 归档（随 A1 首批推送 zdy）；
  **阶段 A1 起跑**（G1 失败测试先行：MixedConstraintListParsing / MixedGuards）。

## 2026-09-08 (12): Task 2.6/2.7 闭合严格评审——通过，A1 解锁（无代码改动）

- 独立核实：H1-x FD 重算 −2.2241221（|d|=0.0002228）与文档逐位一致；
  力矩 FD 重算 dE/dt=+0.97855623（|d|=0.00011，54× 富余）、base
  μ*=−0.07193070771 与磁盘一致、抛物线曲率自洽；np4 能量旁证一致。
- 评审意见：诚实边界处理（严格 PW≡LCAO 同密度对拍登记开放项不硬凑；
  DeltaSpin 10× 量级差归因口径不粉饰）；力矩验证实为包络恒等式
  （T_ana=−μ* vs FD）强于原设计，判据变更如实记录，接受；torque 工具
  E' 伪项与力 FD raw-E 同源，修复建议登记。
- **判决门正式闭合**，力口径"未验收"→"限定包络可用"（§3.6）；批准启动
  Task A1（按 A0 G1 断言清单失败测试先行）。
- 开放项跟踪：① 严格 PW≡LCAO 需只读观测口；② torque 脚本 E' 修复；
  ③ DeltaSpin 量级对等（阶段 B）。
- 文件：`2026-09-08-task26-closure-review.md`。

## 2026-09-08 (13): Task A1 完成——M7 混合数据模型 + v2 解析/守卫（G1 通过）

- 范围：`constraint_io.{h,cpp}` + `test/constraint_io_test.cpp`（轻量单测，无重算）。
  TDD 环：编译红 → stub 红 → 实现绿 → 3×sabotage 恰中 → spec/计划/日志入库。
- 新增数据模型：`ConstraintKind{Charge,Spin}`、`ChannelProfile{read_up,read_dn,
  inj_up,inj_dn}`、`ConstraintSpec{kind,atoms,chan,target,mu_max}`、
  `ConstraintFileFormat{V1,V2}`、`build_channel_profile(kind)` 工厂、
  `parse_constraint_file`（v1 自动转换 + v2 原生 + 逐约束守卫 + duplicate/
  deprecation WARNING）、13 参 `configure_constraint(cfg,specs,warnings,...)` 扩展核
  （legacy 11 参签名保留为薄包装，10 个既有 IO 测试原样回归）。
- 守卫落位（每处配 sabotage，恰中 `MixedGuards`）：v2 spin+nspin=1 ERROR；
  dipole/未知 type ERROR；空 constraints ERROR；atoms 越界/空片段 ERROR；
  mu_max≤0 ERROR；同现 constraints+targets ERROR；重复 (kind,atoms) WARNING；
  v2+run 级 type 非默认 WARNING supersede；v2 混合 kind configure 层阶段性 ERROR。
- **偏差登记**（spec §4）：① configure 层混合 run 拒绝至 A4（单通道 loop 会静默
  错跑 spin 靶当 charge；解析层照常出 specs，T1 断言混合 specs 正确）；②
  configure_from_inputs 签名推迟到 A4（specs 消费方 loop 届时接线，避免无人消费
  形参 + esolver 空改）。sabotage 实测与计划"恰 2 FAIL"措辞差异已在计划页登记。
- 结果：`MODULE_ESTATE_constraint_io` 11/11、全套 `MODULE_ESTATE_constraint`
  11/11 PASS；旧 v1 用例行为逐位不变（deprecation WARNING 走 ofs_warning 不进
  result.ref 口径，A6 逐位回归把关）。
- 文件：spec `2026-09-08-taskA1-mixed-schema-io.md`；计划 A1 四步勾选 + 状态横幅；
  本日志。评审轮 2 笔文档（closure-review spec + 本日志 (11)/(12)）随本批入库。
- Next：提交后推送 zdy（含前两 commit 03d43537c/bb814be57）；请求裁决；批准后
  启动 Task A2（M2 逐约束 channel 读数，G2）。开放项延续：① 严格 PW≡LCAO 需
  只读观测口；② torque E' 修复；③ DeltaSpin 量级对等（阶段 B）。

## 2026-09-08 (14): Task A1 严格评审——G1 通过，A2 解锁（无代码改动）

- 核实：14fabba2c 已推 zdy（rev-parse 一致）、工作树干净；ctest
  MODULE_ESTATE_constraint 亲测 11/11（10 旧+2 新，v1 兼容）；工厂函数、
  spin+nspin 守卫、staging guard（constraint_io.cpp:956-977 标注 removed
  at A4）在案。
- 偏差裁定：①混合阶段性 ERROR=防御性设计（防静默错跑，S3 sabotage 实证）
  非偷懒；②configure_from_inputs 签名推迟 A4 合理。
- 提醒入档：A4 移除 staging guard 须可证伪（先失败后通过+sabotage）；
  A4 改签名时 PW/LCAO 双调用点同步（勿再分叉）。
- 裁定：通过，批准 Task A2（M2 逐约束 channel 读数，G2）。
- 文件：`2026-09-08-taskA1-review.md`。

## 2026-09-09 (15): Task A2 完成——M2 逐约束 channel 读数（G2 通过）

- 范围：`constraint_observe.{h,cpp}` + `constraint_observe_test.cpp`（+2 tests）
  + test/CMakeLists（observe/deriv/inject_pw 靶补 constraint_io.cpp 源）。轻量单测。
- 实现：新增 `observe(wg,rho,nspin,vector<ChannelProfile>&,Q)` 为唯一读数核心；
  旧 DensityChannel 入口改薄适配（homogeneous profiles 委托，保留 spin+nspin=1
  前置守卫）；每条 α 按自身 chan 组合 ρ↑/ρ↓。守卫：channels 数与权重网格
  nconstraint 不匹配 → QUIT；(nspin=1 && read_dn≠read_up) → QUIT（纵深防御，
  parse 级已有）。
- 测试：observe 7/7（5 旧 + MixedChannelReading/MixedChannelConservation 新）、
  全套 MODULE_ESTATE_constraint 11/11、elecstate 生产库编译通过。
- G2 覆盖：δ 探针逐 α 1e-12（charge 读和、spin 读差，单调用内混合，含同原子
  双类型片段重叠形状=A6 场景）；charge 分量（partition-of-unity）平滑自旋密度
  Σ=N_el 1e-8 + 逐分量对拍 reference_charges；常数密度 spin=0（1e-12）/
  charge Σ=2Ω。原拟"spin 片段≈原子磁矩和"因 Becke 盆地漏磁非干净恒等式而弃用
  （诚实边界，见 spec §4）。
- sabotage S1（逐 α channel 选择恒用 channels[0]）恰中 2 个新测试，5 旧全绿。
- 文件：spec `2026-09-09-taskA2-observe-channel-read.md`；计划 A2 勾选；本日志。
  评审轮 2 笔文档随本批入库（A1-review spec；dev-log 评审条目编号 (13)→(14) 顺延）。
- Next：提交后推送 zdy；请求裁决；批准后启动 Task A3（M3a 逐约束注入，G3）。
  开放项延续：① PW≡LCAO 只读观测口；② torque E' 修复；③ DeltaSpin 量级对等（B）。

## 2026-09-09 (16): Task A2 严格评审——G2 通过，A3 解锁（无代码改动）

- 核实：2ba46981e 已推 zdy、工作树干净；ctest 11/11 亲测；observe 7 tests
  （5 旧+2 新 MixedChannelReading/MixedChannelConservation）；纵深守卫
  （channels.size 错配/nspin=1 spin profile → WARNING_QUIT，observe.cpp:51/67）；
  单一求积实现+薄适配成立；sabotage 恰中 2 新测试。
- 诚实边界认可：Becke 盆地漏磁使"spin 片段≈原子磁矩和"非恒等式，弃用改
  三条干净断言（防假验收）。
- 给 A3 提醒入档：交叉零项逐点断言是混合"观测量==注入算符"最后一块构造性
  保证；注入侧应有同型 channels.size 守卫且与 false-return 契约一致。
- 裁定：通过，批准 Task A3（M3a 逐约束注入，G3）。
- 文件：`2026-09-09-taskA2-review.md`。

## 2026-09-09 (17): Task A3 完成——M3a 逐约束 channel 注入（G3 通过）

- 范围：`constraint_inject_pw.{h,cpp}` + `constraint_inject_pw_test.cpp`（+2 tests）。
  轻量单测，无重算。
- 实现：新增 `inject(wg,mu,vector<ChannelProfile>&,veff)` 为唯一注入实现
  （nspin=2 逐 α up/dn 符号；nspin=1 仅 charge 放行）；旧 DensityChannel 入口
  改薄适配（homogeneous profiles 委托）。守卫 return-false 不动 buffer：
  mu/channels 与 nconstraint 不匹配、spin profile 落 nspin=1。
- 测试：inject_pw 7/7（5 旧 + MixedChannelCrossZeroPointwise /
  MixedObservableEqualsInjection）、全套 MODULE_ESTATE_constraint 11/11、
  elecstate 生产库编译通过。
- G3 覆盖：交叉零项逐点 1e-12（charge μ 不进差势、spin μ 不进总势）；全局恒等式
  E=∫(ρ↑V↑+ρ↓V↓)≡Σμ_αQ_α（observable==injection operator，δ 探针 1e-12 +
  平滑自旋密度 1e-10）——与 A2 读数同 (w, chan) 闭环。
- sabotage S1（逐 α channel 选择恒用 channels[0]）恰中 2 个新测试，5 旧全绿。
- 文件：spec `2026-09-09-taskA3-inject-channel.md`；计划 A3 勾选；本日志。
- Next：提交后推送 zdy；请求裁决；批准后启动 Task A4（M8 接线 + M5 kind 标签，
  G4）。A4 必做（评审提醒入档）：staging guard 移除可证伪（G4 混合收敛测试先失败
  后通过 + 恢复守卫 sabotage 恰中）；configure_from_inputs 签名改时 PW/LCAO 双调用
  点同步。开放项延续：① PW≡LCAO 只读观测口；② torque E' 修复；③ DeltaSpin 对等（B）。

## 2026-09-09 (18): Task A3 严格评审——G3 通过，A4 解锁（无代码改动）

- 核实：9c540f104 已推 zdy、工作树干净；ctest 11/11 亲测；inject_pw 7 tests
  （5 旧+2 新）；注入侧 4 条 false-return 守卫（错配/spin 落单通道 buffer）
  符合契约；完整混合恒等式 E=∫(ρ↑V↑+ρ↓V↓)≡Σμ_αQ_α（1e-12/1e-10）与 A2
  读数闭环——混合"观测量==注入算符"构造性保证闭合；sabotage 恰中 2 新测试。
- A4 验收项重申：staging guard 移除可证伪（先败后绿+sabotage）；
  configure_from_inputs 签名改造 PW/LCAO 双调用点同步。
- 裁定：通过，批准 Task A4（M8 接线 + M5 kind 标签，G4）。
- 文件：`2026-09-09-taskA3-review.md`。


## 2026-09-09 (19): Task A4 完成——M8 总控接线 + M5 kind 标签（G4 通过）

- 范围：`constraint_loop.{h,cpp}`、`constraint_io.{h,cpp}`、`constraint_accounting.{h,cpp}`、
  `mu_solver.{h,cpp}`、`esolver_ks_{pw,lcao}.cpp`（双调用点同步）、loop/io 测试 + CMake。
  轻量单测，无重算；生产库 esolver/elecstate 编译通过（ENABLE_LCAO=ON）。
- 实现：
  - loop 双 init 收敛到唯一 `specs_`（legacy 从 cfg 推导 homogeneous specs；A4 specs 直入），
    observe/inject/add_back/audit/force 全改读 `specs_` 派生的
    `kinds_/channels_/mu_caps_` 平行数组（无第二读数/注入路径）；
  - MuSolverParams 增 `mu_max_per_component`（A0 D3 逐约束 cap 落位，pin/fuse 按 cap_i）；
  - audit 增 kinds 重载，审计行 c[i] 加 `kind=charge|spin`；`kind_to_type_string` 公开
    （审计与 cfg.type 词汇同源）；legacy 5 参 audit 空 kinds、输出逐位不变；
  - `configure_from_inputs(cfg, specs, ucell, radii, error)` specs 出参（A1 偏差 2 兑现），
    PW/LCAO 双 esolver 调用点同步 + 新 loop init；
  - staging guard（mixed + 异构 cap 拒绝）从扩展核移入 **legacy 11 参入口**
    （该入口丢弃 specs 无法表达混合，防静默错跑；specs 出参生产入口不受限）；
  - compute_force 混合按 kind 两趟掩码组合（A5 换力核签名前的诚实中间态；同构场景
    与历史单调用逐位一致）。
- 测试：全套 MODULE_ESTATE_constraint 11/11；loop +2 新测试
  （MixedConvergesOnLinearResponse = G4 收敛+反假收敛+kind= 审计；经扩展 configure
  核取 specs = 守卫移除的可证伪锚点；MixedFuseHonorsPerComponentCap = 异构 cap 判别）；
  io MixedGuards 扩展（扩展核 mixed/异构 cap OK + legacy 入口仍 ERROR）。
- 守卫移除可证伪链：新 API 编译红 → 守卫在位时 G4/io 扩展断言红 → 移除后绿 →
  sabotage A（恢复 core mixed 守卫）恰中 2 测试（loop MixedConverges + io MixedGuards）；
  sabotage B2（cap 退化标量首 cap）恰中 1 测试（MixedFuse），legacy FuseUnreachable 绿
  （判别力实证）。
- 文件：spec `2026-09-09-taskA4-loop-wiring.md`；计划 A4 勾选；本日志。评审轮 2 笔
  随本批入库：A3-review spec；dev-log A3 评审条目顺延 (2)→(18) 并物理移至 (17) 后
  （编号依 (13)-(17) 链式惯例：A3 评审=(18)、本 A4 完成=(19)）。
- Next：提交后推送 zdy；请求裁决；批准后启动 Task A5（M6 力核逐约束 channel，G5；
  A4 两趟掩码组合届时由 per-α 力核签名收回）。开放项延续：① PW≡LCAO 只读观测口；
  ② torque E' 修复；③ DeltaSpin 对等（B）。

## 2026-09-09 (20): Task A4 严格评审——G4 通过，A5 解锁（无代码改动）

- 核实：f268a2cfc 已推 zdy、工作树干净；ctest 11/11 亲测；
  MixedConvergesOnLinearResponse（含 kind= 审计标签断言）与
  MixedFuseHonorsPerComponentCap（逐分量熔断）在案；mu_max_per_component
  落位；configure_from_inputs 双调用点同步（PW:204/LCAO:267）；staging
  guard 移除的可证伪链完整（编译红→守卫红→移除绿→双 sabotage 恰中）——
  两条评审纪律项均兑现。
- 诚实中间态登记：compute_force 两趟掩码为 A5 前过渡态，同构场景逐位一致
  已锁定。
- A5 验收提醒：G5 判据（解析对拍+牛三 1e-10+零乘子短路）+ 同构回归不漂移 +
  混合力 FD 不抢跑。
- 裁定：通过，批准 Task A5（M6 力核逐约束 channel）。
- 文件：`2026-09-09-taskA4-review.md`。


## 2026-09-09 (21): Task A5 完成——M6 逐约束力核（G5 通过）

- 范围：`constraint_deriv.{h,cpp}`（per-α 力核）、`constraint_loop.cpp`（compute_force
  单趟 per-α 调用收回 A4 两趟掩码）、`constraint_deriv_test.cpp`（+2 测试）。轻量单测，
  无重算；生产库 esolver/elecstate 编译通过（ENABLE_LCAO=ON，PW/LCAO 调用点未动）。
- 实现：新增 per-α `constraint_force(wg, rho, nspin, vector<ChannelProfile>&, mu, force)`
  为唯一内核实现（每 α 按自身 read_up/read_dn 折叠 d_α：charge=ρ↑+ρ↓、spin=ρ↑-ρ↓，
  至多建两个 canonical 密度 buffer，无 O(nalpha×nrxx) 中间量）；旧 DensityChannel 入口
  改薄适配（homogeneous profiles 委托同一内核，杜绝第二路径漂移）。守卫：mu/channels
  与 nconstraint 错配 abort、spin profile 落 nspin=1 abort（与 observer/injector 同契约）、
  force buffer 尺寸、零乘子逐 α 短路保留、`#ifdef __MPI` pool 归约保留。
- 测试（constraint_deriv 6/6，全模块 ctest 11/11）：
  - `MixedChannelForce`：μ 分量短路 F(μ_c,μ_s)=F(μ_c,0)+F(0,μ_s) @1e-12；
    混合调用≡legacy 单通道叠加 @1e-12（同构回归不漂移）；逐分量独立 M0 积分 quadrature
    锚（charge 用 ρ↑+ρ↓={8,1,1}、spin 用 m={4,0.6,0.8} 撒到 {1,2}）@1e-8；全零 μ 精确 0。
  - `MixedForceNewtonThirdLaw`：混合原生牛三 Σ_J F_J = -Σ_α μ_α dQ_α/dt，RHS 用混合
    observer（observe.cpp 独立折叠路径）5-point FD @1e-9——G5 的折叠可证伪器。
- sabotage（混合列表 spin α 误读 charge buffer）恰中 2 个新测试 FAIL、legacy 4 测试全绿
  （同构列表路径不被触发）；还原后 6/6 绿。判据容差如实：逐轴 quadrature 锚 1e-8（沿用
  既有 ForceOnSyntheticDensity 惯例）、牛三 1e-9；A4 评审文本里的"牛三 1e-10"按
  既有测试实测量 7e-13 富余执行（1e-9 断言，实测 <1e-10）。
- 文件：spec `2026-09-09-taskA5-deriv-channel-force.md`；计划 A5 勾选；本日志
  （(20)=A4 评审草稿 (3) 重编号并移至 (19) 后，随本批入库）。
- Next：提交后推送 zdy；请求裁决；批准后启动 Task A6（H₂O 混合集成用例 213，G6；
  需记录混合 μ 偏移 vs 单约束 μ_c=-0.1765/μ_s=-0.07234，即阶段 B Broyden 立项实测）。
  开放项延续：① PW≡LCAO 只读观测口；② torque E' 修复；③ DeltaSpin 对等（B）。

## 2026-09-09 (22): Task A5 严格评审——G5 通过，A6 解锁（无代码改动）

- 核实：3bf9f4c7d 已推 zdy、工作树干净；ctest 11/11 亲测；两新测试
  （MixedChannelForce/MixedForceNewtonThirdLaw）在案；力核 per-α channels
  签名落位、A4 两趟掩码收回、驻点守卫原样；混合力 FD 未抢跑；sabotage 恰中。
- 物理审查：混合牛三用非平凡恒等式 Σ_J F_J=−Σ_α μ_α dQ_α/dδ（约束块单独
  不必为零——7.08 eV/Å 净力案正是此性质），RHS 独立 5 点 FD 折叠=可证伪器，
  表述正确且把净力现象变成永久回归锚。
- 裁定：通过，批准 Task A6（H₂O 混合集成 + 三旧用例逐位回归 + μ 耦合实测）。
  阶段 A 代码层（读数/注入/编排/力）全部单一实现+薄适配，无第二路径残留。
- 文件：`2026-09-09-taskA5-review.md`。

## 2026-09-09 (5): Task A6 严格评审——G6 通过，A7 解锁（无代码改动）

- 亲自复跑 213 混合用例：双通道 CONVERGED（res_c=−1.38e-5/res_s=−7.86e-5）、
  μ_c=−0.1811730734/μ_s=−0.08154434822 逐位一致、15 外步、maxdev=2.2e-16、
  FINAL_ETOT 与 result.ref **逐位相等**；ctest 11/11；注册 CASES_CPU.txt:131。
- **P3 悬案结案**：跨类型耦实测非可忽略（μ 偏移 −0.0048/−0.0092 Ry 同向变负
  =互致刚化，外环 3→15 步退化），阶段 B 立项数据到手；nspin 效应 +1.9e-4
  排除法干净。
- 卫生项：用例目录运行残留（OUT.autotest/log.txt 未入库）应清理；A7 文档
  改动已在工作树（内容准确）随 A7 入库。
- 裁定：通过，阶段 A 工程任务 7/8 完成，批准 A7 文档收尾。
- 文件：`2026-09-09-taskA6-review.md`。

## 2026-09-09 (23): Task A6 完成——H₂O 混合集成 + 三旧回归 + μ 耦合实测（G6 通过）

- 新集成用例 `tests/01_PW/213_PW_constraint_h2o_mixed/`（已注册 CASES_CPU.txt）：
  nspin=2、v2 JSON `[charge +0.1e @O, spin +0.1μB @O]`（同原子双类型——最直接用户
  场景），INPUT 同 212（charge run 级 type 不触发 supersede）；result.ref 入库
  （etot −441.9159885324229）。
- 实测（np1，本机 build/abacus_basic_para）：双通道 CONVERGED（外步 15、SCF 迭代
  117，res_c=−1.38e-5、res_s=−7.86e-5 均 <1e-4）；审计行带 kind=charge/spin 标签；
  maxdev=2.220446049e-16；总电荷守恒（total_charge=6.455283 = q_c+q_s、nelec=8）。
- μ 耦合实测（P3 数据，阶段 B 立项依据）：
  - 单约束参考：211（nspin1 charge+0.1e）μ_c=−0.176548；212（spin+0.1μB）μ_s=−0.072339；
  - nspin2 charge-only 基线（spin target 0 休眠）：μ_c=−0.176354（nspin 效应仅 +1.9e-4）；
  - 混合 213：μ_c=−0.181173（耦合偏移 −0.004819 vs nspin2 基线）、μ_s=−0.081544
    （耦合偏移 −0.009206 vs 212）——两分量同向变负（互致刚化），耦合非可加。
- 三旧用例逐位回归（旧 v1 格式兼容路径，np1）：211 Δetot=4.1e-9 a.u.、212
  Δetot=9.5e-11 a.u.、212_NAO Δetot=2.4e-11 a.u.，均 CONVERGED、μ 值与历史记录一致。
- sabotage 复验（临时恢复 A1 staging mixed 守卫于扩展 configure 核）恰中 3 测试
  （io MixedGuards + loop MixedConverges/MixedFuse），还原后模块 ctest 11/11 全绿。
- 文件：spec `2026-09-09-taskA6-mixed-integration.md`；计划 A6 勾选；本日志
  （(22)=A5 评审草稿 (4) 重编号并移至 (21) 后，随本批入库；A5-review spec 入库）。
- Next：提交后推送 zdy；请求裁决；批准后启动 Task A7（收尾文档：用户手册/开发者
  指南/进展总结 + 评审申请）。开放项延续：① PW≡LCAO 只读观测口（A 工具补件）；
  ② torque E' 修复；③ DeltaSpin 对等（B）。
## 2026-09-09 (24): Task A7 完成——收尾文档 + 阶段 A 闭合（A0–A7 全部交付）

- 用户手册 `docs/constraint_user_manual.md`：版本基线更新至 fc93bac1e；§2 澄清
  constraint_type 只对 v1 生效；§3 重写为 v2（逐约束 type/target/atoms/mu_max，可混合）
  + v1 deprecated + 文件级规则（混用 ERROR / supersede WARNING / 空文件 ERROR）；
  §4 审计示例带 kind= 标签并修正 total_charge 语义（混合 run 为 ΣQ_α 信息性总和）；
  §5 边界更新（力=限定包络、relax/MD 未接线、混合已实现、偶极守卫拒绝、外环退化提示）；
  §6 增 213 用例；§7 增阶段 A 汇总引用。
- 开发者指南 `docs/constraint_developer_guide.md`：版本基线更新；模块地图 M2/M3a/M5/M6/M7
  职责补逐约束通道；"单一实现+薄适配"事实声明；§2.2 重写为 ConstraintSpec 数据模型
  （v2+v1，工厂契约，守卫清单）；§2.4 kind= 审计；§3 数据流补 A4 平行数组 + A5 单趟
  per-α 力调用；§4 函数表补混合测试；§5 覆盖 11 ctest 全绿 + A2–A6  sabotage 链 +
  混合 stationary4 FD 弱覆盖登记；§6 风险表 run 级 channel 全局项移除、改 v1/v2 双格式项，
  时序契约回归网扩到 213；§6.3 扩展点/Broyden 基准更新；§7 资产索引更新。
- 进展总结 `docs/superpowers/specs/2026-09-09-stageA-progress-summary.md`（新）：判决门闭合 +
  A0–A6 交付/测试/sabotage/μ 耦合实测/力口径包络/风险清单/下一步，衔接 08-31 总结。
- 计划 A7 勾选 + 状态 note；**阶段 A（A0–A7）完成**。
- Next：提交后推送 zdy；请求裁决（A6 已由"继续"批准；本批无新评审文档产生——
  如评审补充 A6/A7 意见将随下一批归档）。后续开放项：混合 stationary4 FD 验收轮、
  阶段 B（Broyden 立项数据 §3.4 已齐）；① PW≡LCAO 只读观测口；② torque E' 修复；
  ③ DeltaSpin 对等（B）。

## 2026-09-09 (6): Task A7 + 阶段 A 收口评审——阶段 A 正式闭合（8/8）

- 核实：d1a246fc6 已推 zdy；手册/开发者指南/总结文档 diff 与实测行为逐条
  一致；计划 A7 勾选如实；卫生项闭环（评审者清理 213 用例目录未跟踪运行
  残留）。
- 阶段 A 整体评估：范围纪律满分（偶极/Broyden/松紧 SCF 零抢跑）；G1–G6
  无带病前进；五评审修订（P1–P5）全部落实；诚实文化保持（偏差/中间态/
  弃用恒等式均如实登记）。
- 开放项在案：混合力 FD 验收轮（下一个重型验证）/只读观测口/torque E'/
  DeltaSpin 对等/阶段 B 立项评审。
- 文件：`2026-09-09-stageA-closure-review.md`。

## 2026-09-09 (25): 下一阶段计划——混合力 FD 验收轮 + 工具补件 + 阶段 B 立项（无代码改动；原临时编号 (7)，按链式惯例顺延至 (24) 之后）

- 战略排序（先验后开发）：V1 单自旋通道力 FD（212 体系，从未过 FD 的
  缺口）→ V2 混合力 FD（213 体系，双通道冻结 t*；脚本混合适配 ~30 行，
  raw-E 红利：多约束无需逐分量修正）→ V3 工具补件（torque E' 修复 /
  只读观测口——一口两用：严格 PW≡LCAO 对拍 + DeltaSpin 密度 Becke 矩
  测量/两个开放项结案）→ V4 阶段 B 立项评审（数据已齐：A6 μ 耦合表 +
  47 步/15 步；P1 修正=不按 kind 分块，改动态分组或近奇异检测）。
- 判决门 G-V1..G-V4；纪律：判据不豁免、raw-E 口径、净力/补偿前力标准
  检查、重型跑对干净 commit。时间线约 4 天（含机时）。
- 文件：`docs/superpowers/plans/2026-09-09-mixed-force-fd-and-stageB.md`。

## 2026-09-09 (8): V1 中期评审——裁定"全量跑完"（默认路径）

- V1 Step 1/2 核实：脚本支持 commit e46b75673 在案（CASE 继承 nspin/type、
  TEST_FORCE、std_checks 自动化=2.7 纪律项制度化、legacy 字节级回滚自测）；
  O-z 冒烟 |d|=0.0034698 PASS（3.7× 富余，与 PW 电荷通道 O-z 0.00433 同噪声
  族）；净力 +0.0154 vs 修复前指纹 +11.62——自旋通道无 missing-μw 签名；
  打印力 Σz≈0 补偿后闭合（评审抽查）。
- **路径裁定：默认（全量 18 腿跑完），不批 trim**。理由：自旋通道首次力 FD
  应享全轴覆盖（先例：电荷通道首验全 18 腿；减轴只在接受机制级根因+最坏轴
  后用于 LCAO）；trim 不产 PASS 只省机时，人机成本不变；冒烟富余 3.7× 非
  豪华，全轴数据巩固包络。
- 效率发现入档（V2 用）：每腿 2 外步因 step_max=0.05<|μ*|≈0.072 无热启动——
  **fixed-μ 腿与重优化-μ 腿的 FD 已证逐位同值（SCC 修复文档，PW/LCAO 双证）**，
  V2 混合 FD（nspin=2 成本×2）建议用 fixed-μ 协议 + 1 条对照腿验证，省 ~50%
  机时；V1 中途不换协议（与冒烟可比性）。

## 2026-09-09 (9): FD 计算成本分析——非算例非算法缺陷（无代码改动）

- 成本结构实测（V1 冒烟 base，R7 nspin=2）：HSolver 对角化占 **99.9%**
  （106×11.1 s），约束注入/读数 <1%（计时表不出现）——算法缺陷排除。
- 三因素：A）**全部验证跑在 debug -O0 二进制上**（CMakeCache 实测：
  CMAKE_BUILD_TYPE=debug）——BLAS 密集对角化 -O0 vs -O3 差 3–10×，单项
  收益最大（18 腿 8.7 h → 1.5–3 h），此前无人指出（评审同责）；B）R7 网格
  是刻意验证成本（npwx 96k vs 生产 8.6k），可用网格-噪声标定降档省 3–4×；
  C）FD 腿无热启动，fixed-μ 已证逐位同值，省 50%。
- 行动：V1 本批 debug 跑完（腿间可比性）；V2 起 release（-O3）+ fixed-μ +
  噪声标定，混合 FD 预估 ~16 h → ~1–2 h；纪律新增：重型跑 spec 记构建类型，
  评审加"构建匹配"检查项。
- 文件：`2026-09-09-fd-cost-analysis.md`。

## 2026-09-09 (10): FD 验证算例重设计（纸面，零计算提交）

- 用户三点修正成立（LCAO 快/bulk PW 快/dav_subspace 快），前版成本分析
  补三维度：基组（LCAO vs PW，~10–20×）、体系（bulk 无真空，~10–30×）、
  求解器（dav_subspace vs CG，~2–5× 估计未经实测）。
- 核心设计：验证对象×最便宜载体匹配——通道级全轴 FD 放 **LCAO H₂O**
  （整腿 ~2 min 实测基准，18 腿 40–70 min）；PW 嵌入路径只要冒烟 2 轴
  （bug 模式已根因，净力指纹兜底）；bulk 的正确位置=V6 生产表征不挤进
  FD 轮。总成本 ~17 h → ~2.5–4 h 覆盖不降。
- 当前 V1 PW 18 腿处置建议：跑完 wave 3（H1-x）后停（4 轴已超冒烟集，
  余 wave 属冗余，处置权在用户）。
- 诚实标注：dav_subspace 收益未实测（首批标定腿）；冒烟充分性依赖净力
  指纹判别力，见签名即升全轴不豁免；release 切换需同构建重生成 ref。
- 流程教训：先批准再跑（前一轮误启动 benchmark 被叫停）。
- 文件：`2026-09-09-fd-case-redesign.md`。

## 2026-09-09 (11): 真实体系验证算例集设计（纸面，零计算提交）

- 用户澄清：要 H₂O 之外的物理场景算例（离子型/过渡金属氧化物等）。
- 资源摸底：FeO 与 Fe 基 DeltaSpin 用例在库（17_DS_DFTU/11/12，自旋对照
  零搭建）；Fe/Ni/Ti/Pt/Na/Cl/Mg 赝势在库；缺口=Au（V6）、Mn、C-PBE。
- 算例集四组：I 离子型（MgO/NaCl 体相宽 q 扫描=R4 可达域体系依赖的判决
  实验 + NaCl 离子对电离极限熔断）；II TM 氧化物（FeO 自旋约束 +
  DeltaSpin 同体系同靶点对照=开放项④正确结案方式，NiO 缓）；III CT 体系
  （H₂O 二聚体起步的混合约束 + Marcus 重组能 CDFT 对标，资源前提 C-PBE）；
  IV V6 bulk（Au 赝势缺口，换体系或外部引入待裁定）。
- 执行顺序 P0=II-1 FeO + I-1 MgO；每算例独立参照物必备；力 FD 不每体系
  重复 18 腿（选 1 便宜体系做增量）。
- 文件：`2026-09-09-validation-case-suite-design.md`。

## 2026-09-09 (12): P0 算例逐步实施计划（纸面，零计算提交）

- 产出 `docs/superpowers/plans/2026-09-09-p0-cases-feomgo.md`：
  I-1 MgO 宽电荷扫描（R4 判决：离子体系线性可达域是否 ≥2× 于 H₂O；
  LCAO 8 原子晶胞、网格标定先行、O 片段 8 点+Mg 片段 ±1.0 物理熔断；
  1–2 h 预估）与 II-1 FeO 自旋约束（继承 17_DS_DFTU/11 基线最小改动；
  DFT+U+约束同开兼容性首测；S5 DeltaSpin 同靶点对照；II-1b 口径测量
  依赖 V3b 只读观测口，拆出不阻塞；2–4 h 预估）。
- 顺序：先 I-1（零资源缺口、问题最核心）后 II-1；μ/κ 数据汇总进阶段 B。
- 批准前不提交任何计算。
- 文件：`docs/superpowers/plans/2026-09-09-p0-cases-feomgo.md`。

## 2026-09-10 (26): Task V1 单自旋通道力 FD——脚本自旋支持 + O-z 冒烟 PASS（PW 18 腿进行中）

- 缺口确认：2.6 的 18 腿力 FD **全部是电荷通道**，自旋通道力（M6 spin 折叠）
  只有单测覆盖，从未过 FD；本轮为 G-V1 补上判决。
- 脚本改动（唯一代码改动，`tests/constraint_fd_force/tools/run_constraint_fd.sh`）：
  `CASE=` 选例；nspin/constraint_type/nelec 由测试例 INPUT 数据驱动（自旋例→
  nspin 2 + spin）；`TEST_FORCE=1` 追加 `test_force 1`；新增 `std_checks()`
  把 2.7 标准检查（Σ CONSTRAINT 力、Σ 补偿前力、compen、分项/总力自洽）自动化。
  **回退自测：`write_input()` 改动前后在 delta/absolute 两模式下 INPUT 逐字节相同。**
- 冒烟（ONLY=0_2，np4，10:39:51→11:44:45）：t\*=0.09999858905 μB、
  μ\*=−0.07188979607 Ry（212 例 ecut=20 参考 −0.07234，同量级同符号）、
  E0=−466.9021000194886710 eV；**O-z：F_FD=−0.72247438 vs F_ana=−0.72594423，
  |d|=0.0034698 < 0.0128555 → PASS**（3.7× 富余）。
- 标准检查：Σ 补偿前净力 z=+0.0154 eV/Å（电荷通道修复后参考 +0.0089、修复前
  +11.62）→ 自旋通道无 μw-Pulay 缺失特征；Σ CONSTRAINT 力 z=−0.024 eV/Å
  （电荷通道同项 +6.19，本身非平移不变量，记录为诊断量）；分项/总力自洽
  max|pre−compen−printed|=1.75e-07 eV/Å。
- 状态：PW 18 腿（MAXJOBS=3）北京时间 11:5x 起跑，预期 ~5 h；结果待补。
- 文件：`docs/superpowers/specs/2026-09-10-taskV1-spin-force-fd.md`；commit e46b75673。

## 2026-09-11 (27): I-1 MgO 宽电荷扫描——R4 判决实验通过（线性区 ≥ ±0.8 e ≈ 2.7× H₂O）

- 计划：`docs/superpowers/plans/2026-09-09-p0-cases-feomgo.md` 算例 I-1；
  本轮 S1–S5 全跑完，实盘目录 `tests/deltap_mgo_scan/`
  （driver `run_mgo_scan.sh` + `results/summary.txt` + 13 份 `running_scf.log`）。
- **判决（核心）**：MgO 单 O 电荷约束的**线性区 = −1.0 … +0.8 e**（负侧局部
  斜率全程偏离参考 κ 仅 −4.0%，正侧到 +0.8 e 为 +12.2%，仅 +0.8→+1.0 段
  越 20% 到 +23.0%）→ **≥ ±0.8 e ≈ 2.7× H₂O 的 ±0.3 e**，满足立项的
  "≥2×" 判据。设计方案 §1.4 "DeltaQ 正当适用域 = 离子/缺陷体系" 得到判决
  实验支持（**正向**结论，非否定）。
- 机制修正（比原假设更精确）：宽可达域**不是**因为离子体系更软——O in MgO
  的 |dμ/dδ| = 1.9–2.3 Ry/e 与 H₂O 的 1.7 Ry/e 同量级且**更硬**；真正原因
  是离子体系在大扰动下**能量曲面保持近二次**（共价体系 ±0.3 e 外即偏线）。
  且有强不对称：O 减电荷（1.90）比增电荷（2.53）软 ~25%。
- **bulk 分区首证**：双完整子晶格（O 4 + Mg 4）覆盖下 `total_charge = 64
  = nelec` 逐位成立、maxdev = 6.66e-16；Becke 电荷 Mg +1.4427 / O −1.4427 e
  落在文献带 ±1.0–1.5 e 内。片段可加性（单原子 vs 子晶格/4）一致到 1.3e-8 e。
- **独立校验**：网格交叉点（δ=+0.8 e：60/240 vs 80/320）μ* 差 **0.018%**；
  能量恒等式 μ*(中点) = −dE_tot/dδ 在全部 8 个区间偏差 **<0.8%**；δ=+0.5
  两次独立运行 μ* 逐位相同（−1.049024359）。
- **计划预期被推翻**：Mg 片段 −1.0 e（Mg³⁺ 化）**未熔断**（μ*=+2.115 Ry
  ≪ 5.0 Ry 顶限，Q 精确达标）→ 本算例没有产生物理熔断用例；若需熔断语义应
  推到 −2…−3 e（下一轮可选）。
- **协议/成本成果（II-1 可直接复用）**：① LCAO 下 `ecutrho` 必须 = 4×`ecutwfc`
  （ABACUS 硬校验）→ 网格标定只有一个旋钮；② 网格标定判据不能用"Q_ref 绝对
  稳定 <thr/3"（bulk 最优仅 ~3e-4 e，200/800 还因内存被杀），改用"μ/κ 网格
  稳定性 <1%"；③ 外环 `MuSolverParams::step_max = 0.05 Ry` 硬编码 → 外步数
  = |μ*|/0.05，`scf_nmax` 必须 ≥ 数百（计划原值 200 不够，δ=+1.0 e 用了
  788 迭代）；④ Release 二进制与 debug 在 60/240 与 160/640 上**逐位一致**
  （可安全切换，但只快 ~1.3×——真正杠杆是网格 11 s vs 57 s/自由 SCF）；
  ⑤ 热启动链（`init_chg file` + `read_file_dir`）生效且不污染参考态。
- 成本：S1–S4 ≈ 2.5 h（np4，含并行；生产网格 60/240 后单点 3–8 min）。
- 文件：`docs/superpowers/specs/2026-09-11-i1-mgo-charge-scan.md`（本轮 spec）、
  `tests/deltap_mgo_scan/{INPUT 生成器,STRU,KPT,README.md,run_mgo_scan.sh,results/}`（新增）。
- 下一轮：II-1 FeO 自旋约束（协议已就绪）；可选把 `step_max` INPUT 化
  （需批准，属代码改动）以解除宽 δ 扫描的外步瓶颈。

## 2026-09-11 (28): II-1 FeO 自旋约束——DFT+U 同开通过，但继承基线是亚稳态

- 计划：`docs/superpowers/plans/2026-09-09-p0-cases-feomgo.md` 算例 II-1；
  本轮做 II-1a（能力验证），II-1b（μ vs λ 口径）按计划仍等 V3b。
  实盘目录 `tests/deltap_feo_spin_scan/`（driver `run_feo_spin_scan.sh`
  + `results/summary.txt` + `results/audit/` 25 份摘录）。
- **体系修正（计划笔误）**：计划点名的 `17_DS_DFTU/11_PW_DFTU_S2_FeO` 的 STRU
  只有 2 个 Fe、**没有 O**（是 rocksalt 原胞的 Fe 子晶格，不是 FeO）。
  真正的 FeO 是 `50_FeO_O_first_Fe_second`（O 2 + Fe 2，ecutwfc 50，
  `orbital_corr -1 2`）。本算例改继承 50 号，11 号作旁证。
- **根因（本轮最重要发现）**：`50_FeO` 在它自己的 Γ-only k 网格上至少有
  两条 AFM 自洽解——harness 参考态（Fe ±3.4850 μB，E = −7652.3958756613 eV）
  与一条**低 0.612 eV** 的解（Fe ±3.7148 μB，E = −7653.0079614903 eV，
  drho 3.4e-9，两条都是无约束 SCF）。**`result.ref` 记录的是高的那一条。**
  于是任何扰动（包括一个正确的小 μ）都可能把 SCF 推进低解，而外环只测
  `|Q − target| < thr`，无法分辨「达标」与「换了状态」。此前被归因于
  「框架 SCF 震荡」的现象，主因在此。
- **通过的判据**：① S1 基线复现 |dE| = 4.0e-12 eV；② **S2R（δ=0 走完整约束
  路径）E_tot 与无约束基线逐位相同（−7652.3958756612619254 eV，16 位）**，
  1 外步 CONVERGED；③ S2 δ=+0.1 μB 冷启动 **CONVERGED**，μ* =
  −0.0735952 Ry，Q 3.137543567 → 3.237604506 μB，E 比参考态**高** 0.0511 eV
  （= 在参考分支上，唯一点）；④ 两次独立运行 μ* 差 1.8e-7，mixing 0.4 vs
  0.2 差 8.3e-4；⑤ 旁证体系 11 号（Fe 子晶格）δ=+0.1 **CONVERGED**，
  μ* = −0.008107256492 Ry、maxdev = 0 —— **DFT+U + 约束两条势通道同开首测
  通过，两个独立体系**。
- **不成立的计划假设**：±0.1/±0.3/±0.5 μB 不是「温和扰动」。冷启动只有
  +0.1 可信；热启动 +0.3/+0.5「CONVERGED」但落在低 0.60/0.32 eV 的另一条
  分支（E 低于参考态 ⇒ 必非同一能量面），μ* = −0.0343 / −0.1666 非单调；
  负侧六次尝试（冷/热 × 400/900 迭代）全败，Fe 2 磁矩被翻转到 −4.12。
- **协议成果（可复用）**：① 约束 ON 时 SCF 可达 drho 比 OFF 时高两个数量级
  （1e-8 下 400 迭代不收敛，1e-7 下 90 迭代收敛）→ DFT+U 体系生产用
  `scf_thr 1e-7`，I-1 的 1e-8 不可外推；② **单侧一点的 μ\* vs dE/dQ 校核会
  稳定差 2 倍**（无约束态是驻点，λ(Q_ref)=0 ⇒ 割线 = λ(Q\*)/2），必须用
  I-1 的中点口径；③ 热启动需要 `out_chg 1` 才会写 DFT+U `onsite.dm`，
  否则 `Plus_U::read_occup_m` 直接终止；④ 参考观测量 Q_ref 冷启动六点九位
  一致（3.137543567 μB），是唯一与协议无关的量。
- **框架侧待修（阻塞 stage B）**：① `MuSolverParams::step_max = 0.05 Ry`
  硬编码 + 首步无历史回落 `kappa_min` ⇒ 首步永远满量程；软响应通道
  （FeO 负侧 dQ/dμ ≈ +24 μB/Ry）需要小一个量级的首步（建议 INPUT 化 +
  试探步）；② **无分支守卫**：Q 突变（实测跳 0.33）无拒绝/回退机制，
  分支解会被记成 CONVERGED（建议加第四态「状态跳变」）；③ Becke 加权矩与
  目标物理量（d 局域矩）脱钩：掉分支后 Becke 读数 1.5–1.9 μB 而 on-site
  矩仍 ±3.7 μB —— 这是 II-1b 的核心，且已证明它决定约束可用性。
- 未跑：S4 熔断（δ=+3.0 μB）、S5 DeltaSpin 对照——在基线与分支守卫修好前
  跑没有归因意义（spec §3.7）。
- 成本：约 3 h（np4），含 12 点扫描 + 6 次诊断。
- 文件：`docs/superpowers/specs/2026-09-11-ii1-feo-spin-scan.md`（本轮 spec）、
  `tests/deltap_feo_spin_scan/`（新增：STRU/KPT/INPUT.production/README.md/
  run_feo_spin_scan.sh/tools/{summarize,extract_results,make_deltaspin_stru}.py/
  results/{summary.txt,audit/}）。
- 下一轮：先修基线（S1 判据加「参考态须为最低解」，候选 2×2×2 MP 或 51 号
  交叉校验），再落框架侧两条改动，然后复跑 II-1 的 S3/S4/S5。

## 2026-09-11 (29): II-1 续——基线分诊 + 外环步长上限 INPUT 化

- 计划：续做 II-1a 的两条阻塞项（基线该锚哪条解 / `step_max` 首步过冲）。
  spec `docs/superpowers/specs/2026-09-11-ii1b-baseline-triage-and-step-cap.md`。
- **S1T 分诊（9 次无约束 SCF，全部收敛）**：
  ① Γ-only `50_FeO` 至少两条 AFM 自洽解——`mag 2.0/1.0/0.2` 冷启动全部落到
  harness 参考态（Fe ±3.4850 μB，−7652.3958757 eV），**`mag 4.0` 冷启动
  直接落到低解（Fe ±3.7149 μB，−7653.0079658 eV，低 0.612 eV）**；
  两盆地热重入各自自洽（T5/T6，偏差 ≤1e-8 eV 量级）⇒ 多解是真盆地，
  初始磁矩猜测选盆地，不是扰动假象。
  ② **Γ-only 网格本身没收敛**：2×2×2 两种猜测都塌到 ±1.477 μB、
  −7655.1237/−7655.1251 eV（互差 1.5 meV）；4×4×4 又回到 ±3.097 μB、
  −7655.6855 eV。E 随 k 网格降 3.3 eV、矩 3.48→1.48→3.10 摆动 ⇒ **该算例
  不能作为约束扫描的锚**（I-1 MgO 之所以干净，正因为参考态唯一且平滑）。
- **框架改动（本轮落地）**：`constraint_step_max`（默认 0.05 Ry）与
  `constraint_step_probe`（默认 0，语义 = 退回 `step_max`）INPUT 化；
  probe **只作用于无历史的首步**（首步无割线斜率 ⇒ 恒为 cap 的"固定过冲"）。
  守卫 `step_max>0`、`0≤probe≤step_max`。默认路径逐位不变。
  单测：mu_solver 9/9（新 `StepProbeCapsOnlyTheFirstStep`）、
  constraint_io 12/12（新 `OuterStepCapGuards`）、constraint_loop 12/12。
  `ctest -R constraint` 9/11；2 项失败为**既有、与本轮无关**：
  `MODULE_ESTATE_constraint_weight_grid_mpi` 链接失败
  （`undefined reference to constraint::build_channel_profile`——该 MPI 目标
  SOURCES 未列 `constraint_io.cpp`）。端到端确认首步精确等于 probe
  （probe 0.004 ⇒ audit `mu = -0.004`）。
- **重锚定扫描 S3L（锚 = 低解，Q_ref = 3.384107449 μB）**：
  δ=0 走完整约束路径与无约束锚点逐位一致（`res=0`、`mu=0`、`e_con=0`）。
  **只有 ±0.1 μB 可测**：μ* = −0.0655152 / +0.0594118 Ry，
  ΔE = +0.04392 / +0.04139 eV，与线性响应预言 ½δ|μ*| = 0.04456 / 0.04042
  eV 吻合到 1.4%/2.4% ⇒ **判定打印的 E_tot 就是 E[ρ]**（约束项双计数已被
  标准 KS 公式抵消），B1/B2/B3 三条分支判据全过。
  ±0.3/±0.5 全败，两种形态：① 链 A（step_max=0.05）δ=+0.3 前 5 外步完全
  绝热（Q 3.3839→3.6121，斜率稳定 −1.45 μB/Ry），第 6 步 SCF 用 240 迭代
  后整块跳到 Q=4.2248（换态）；② 链 B（step_max=0.01，1/5）δ=+0.3 在
  μ≈−0.17 Ry 处 **Q 在 3.61↔4.08 反复跳**（固定 μ 下 SCF 自身双稳），
  δ=−0.3 则 Q 塌到 2.07 后外环把 μ 收到 +0.004 也回不来（困在低 Q 盆地）。
  **步长压到 1/5 后 δ=+0.1 的 μ* 只变 0.1%** ⇒ 0.05 Ry 首步过冲确实存在
  且已修好，但它不是本轮扫描上限的唯一原因：地貌本身在 ±0.2 μB 外就多稳。
- **Becke 矩 vs on-site d 矩脱钩（本轮升级为阻塞级）**：δ=−0.3 的塌陷点
  Becke Q = 2.1012 μB 而 on-site 矩仍 +3.5180 / −3.6585 μB（锚点 3.7149）
  —— 一个 −0.3 μB 的靶点把 Becke 读数压掉 1.28 μB，物理 d 局域矩几乎没动。
  本条使 II-1b 从"口径归因"变成 II-1 能力结论的前提；最小可行做法是直接在
  约束收敛点打印同原子的 on-site 投影矩（ABACUS 已算，只是没进 audit 行）。
- 未跑：S4 熔断、S5 DeltaSpin——锚点与分支守卫定死前无归因意义。
- 成本：约 2.5 h（np4）。
- 文件：`docs/superpowers/specs/2026-09-11-ii1b-baseline-triage-and-step-cap.md`
  （本轮 spec）；`tests/deltap_feo_spin_scan/{run_feo_baseline_triage.sh,
  tools/make_stru_mag.py,tools/summarize_low_scan.py,results/triage/}`（新增），
  `run_feo_spin_scan.sh`（新增 S3L 步 + MAG2/MAG3/STEP_MAX/STEP_PROBE 旋钮）；
  源码 `source_estate/module_constraint/{mu_solver.{h,cpp},constraint_io.{h,cpp},
  constraint_loop.cpp}`、`source_io/module_parameter/{input_parameter.h,
  read_input_item_other.cpp}` + 3 个单测文件。
- 下一轮（优先级）：① **在线分支守卫按能量式落地**（`on_scf_converged` 增传
  `etot` + `constraint_branch_tol` + 第四态 `MuStatus::BRANCH_FLIP` + 单测；
  本轮已补齐能量口径的经验依据）；② II-1 换锚（同体系换 k 网格 + 多猜测搜索，
  或换 TM 氧化物）与「只报 ±0.1 窗口」并行；③ audit 行加 on-site 矩打印；
  ④ 顺手：`MODULE_ESTATE_constraint_weight_grid_mpi` 的 SOURCES 补
  `constraint_io.cpp`。

## 2026-09-11 (2): II-1 分诊+步长修复轮 严格评审（含评审者修复 MPI 链接）

- 裁定通过。核查：MPI 测试失败确为 A2 埋的缺源（observe.cpp 引入
  build_channel_profile 依赖而 test_mpi 目标未列 constraint_io.cpp），
  此后各轮 11/11 均系陈旧二进制掩盖（含评审者自己的复核）——教训：
  **ctest 复核必须在触发全量重链后运行**。评审者修复 CMake 一行补源，
  重建后亲测 11/11。
- 三发现评估：① FeO 继承基线亚稳+未 k 收敛，解集分诊应入磁体系 SOP；
  ② 步长过冲已修（INPUT 化纪律合规）但 ±0.3 固定-μ 双稳是体系地貌非外环；
  ③ **Becke 加权矩与 d 局域矩脱钩**（塌陷点 Becke −1.28 μB vs d 矩 −0.20）——
  非 bug 是观测量定义边界：CDFT 共轭关系仍合法，但"约束 Fe 自旋"≠"控制 d 矩"；
  基组无关卖点在此付真实代价（on-site 投影才贴 d 矩）。处理链：audit 打印
  on-site 矩 → 半径敏感性 → 能力边界条目 → on-site 权重类型留阶段 C 明示权衡。
- 批复顺序：手册补两 INPUT → 在线分支守卫（能量式 BRANCH_FLIP，同 L10
  族）→ 最小 II-1b + 半径敏感性 → I-1 MgO 继续 → S4/S5 暂缓。
- 遗留：constraint_step_max/step_probe 未进用户手册（列入下轮文档）。
- 文件：`2026-09-11-ii1-triage-review.md`。

## 2026-09-11 (3): DFT+U 与统一约束框架算法冲突评估（无代码改动）

- 结论：**无正确性层面冲突**——势通道共存（FeO 实证）与自洽结构均无冲突；
  真正的冲突在观测量语义层：约束共轭于 Becke 加权矩，U 校正 on-site d 占据，
  体系存在"廉价尾部通道"绕过 U 的校正目标（本轮数据：良态跟随 74%、换态
  反向脱钩）——CDFT 观测量选择的固有权衡，非 bug。
- 处置链在案：onsite= 仪器（1c1199987）+ L14 边界（04f6b8482）+ 半径敏感性
  （4b 待锚点）+ on-site 权重类型只能阶段 C 明示权衡（基组口径分裂回归代价，
  不得静默引入）。
- C-29 揭示的更一般缺口：外环熔断假设"外步=收敛 SCF"，SCF 不收敛时 μ 顶限
  熔断实际不可达且收尾路径堆破坏（预存在）——除 C-29 定位外，必须补
  "SCF 不收敛→熔断/降级"路径（即 L15 盲区②解法）。优先级：C-29 定位 >
  SCF 不收敛熔断 > 4b > S4/S5（继续暂缓）。
- 文件：`2026-09-11-dftu-constraint-conflict-evaluation.md`。

## 2026-09-11 (4): 实空间权重实现 DFT+U 的公式级再分析（无代码改动）

- 应要求做算符级推导（`2026-09-11-realspace-dftu-derivation.md`）：
  推广式 $E_U^{(w)}=\frac U2\sum_\sigma[\mathrm{Tr}(\hat w\hat n)-\mathrm{Tr}((\hat w\hat n)^2)]$
  在幂等极限精确退回 Dudarev（结构验证）；能带形式只需求带矩阵
  $W_{ij}=\langle\psi_i|\hat w|\psi_j\rangle$（对角元=框架已有的逐带加权布居）；
  势 $V_{ij}=U[\frac12W_{ij}-\sum_k f_kW_{ik}W_{kj}]$ 与 Dudarev 逐项同构。
- 三个物理警告：①模糊窗使完全占据态也读"分数"→$W\to1$ 的盆地内压驱动，
  相对标准 U 可能过度局域化、U 值必须重定标；②共价区幂等冲突（键合电子
  固有分数占据）→适用域不宽于标准 DFT+U；③相关子空间从 d 壳变模糊盆地，
  是不同有效模型；双计数问题照旧。
- 协同（真实吸引力）：U 校正量与约束控制量同观测量（廉价尾部通道消失）、
  PW≡LCAO 投影子依赖消除、外环 Jacobian 即 Cococcioni 线性响应定 U 机器。
- 裁定：研究方向成立（阶段 C/D），**不是 DFT+U 替代品、也不解决 II-1b**
  （观测量选择问题）；先做 V-d 文献核查（防重复造轮子）+ V-a 诊断量
  $\mathrm{Tr}((\hat w\hat n)^2)$ 趋势对照（低成本），再定原型投入。

## 2026-09-11 (5): 双迭代策略（λ 外环-SCF 内环 vs SCF 外环-λ 内环）计划（纸面）

- 用户需求：两种 μ 更新调度并存 + 定量对比；聚焦统一约束框架，DFT+U 算例
  暂缓。
- 计划 `docs/superpowers/plans/2026-09-11-dual-iteration-strategy.md`：
  OUTER（现状默认逐位不变）+ INNER（DeltaSpin lambda_loop 式：drho 门控
  内环更新 + mix_reset + inner_nmax）+ **Settle check**（防"内环收敛而弛豫
  反弹"历史陷阱，2026-07-20 教训）+ 反假收敛 T4a 纪律。
- 历史裁量：DeltaSpin 内环生产先例支持用户假设；T-7″ 否决是 γ 观测量
  特有（电荷/自旋冻密度响应=χ₀ 负且单调，不适用）；mixing 破坏（用户
  担心点）不测不判——mix_reset 默认开 + 复位代价列为测量对象。
- 定量研究：6 体系×2 策略对照矩阵（H₂O 三例基线/MgO/FeO 双稳/Mg 远侧），
  主指标=总对角化次数，正确性等价判据（μ* 1%、E 1e-6），mixing 机制专项
  Q3，产出"何时用哪个策略"决策表入手册。
- 工期 ~3–4 天；M4 求解器不动（仅调度，Broyden 属独立后续）。

## 2026-09-11 (30): 在线能量分支守卫落地（`BRANCH_FLIP`）——批复顺序第 3 项

- 动机（评审 §三.3）：外环只判 `|Q−t|<thr`，无法区分"达标"与"SCF 换了自洽解"；
  II-1a 已出现"Q 突变被记成 CONVERGED"，II-1b 出现固定 μ 双稳。要求：能量式、
  触发即熔断不静默、默认关、单测 + sabotage。
- 落地：新 INPUT `constraint_branch_tol`（Ry，默认 0.0 = 关；负值 ERROR）；
  `MuStatus::BRANCH_FLIP`（第四态）；`ConstraintLoop::set_scf_energy(etot_ks)`；
  守卫在 `on_scf_converged` 内、`outer_step` **之前**判
  `E_tot = E_KS + Σμ(Q−t)` vs `E_ref`（μ=0 参考相记录一次，两侧同口径）。
  触发 → `status_ = BRANCH_FLIP` + `phase_ = DONE` + 响亮的 ofs_running 三行
  （判据值 / 熔断声明 / final_report）；`conv_esolver` 保持 true，与 UNREACHABLE
  同族（熔断在状态 token，不在退出码——手册 §5.7 已写成"脚本必须查 final status"）。
  接线守卫两处 WARNING_QUIT：开守卫但无能量输入；与 `ABA_CONSTRAINT_FIXED_MU` 同开。
  两个 esolver（PW `esolver_ks_pw.cpp` / LCAO `esolver_ks_lcao.cpp`）都按
  `observe → set_scf_energy(etot − cc_escon) → on_scf_converged` 接线（必须减掉上一
  外步残留的 `cc_escon`，否则传入的不是纯 E_KS）。
- 证据：① 单测 11 目标全绿（loop 12→18 用例，含 2 个死亡测试）；② sabotage 4 发
  全恰中（整块停用→3 红；比较置假→恰 1 红；缺能量守卫置假→恰 1 红；fixed-μ 守卫
  置假→恰 1 红），默认关用例在任何破坏下都保持绿；③ H₂O 211 端到端：缺省无任何新
  输出、etot 落在三次"关"运行的固有抖动带（5.9e-8 eV）内；开守卫后 e_ref=−32.493 Ry，
  五步 de 全为正（+0.0043…+0.0087 Ry）→ CONVERGED，无假触发；④ FeO 换态点
  （δ=+0.3 μB 热启动自 S0B 亚稳锚，tol 1e-3）：外步 1 的 de=+0.181 eV 通过，
  外步 2 的 de=−0.643 eV 触发 BRANCH_FLIP——而旧流程同设置跑到外步 6 报 CONVERGED
  （相对锚 −0.600 eV）⇒ 守卫不仅改结论，还提前 4 个外步停止在错误分支上"跟踪靶点"。
- 文件：`docs/superpowers/specs/2026-09-11-online-branch-guard.md`（本轮 spec）；
  源码 `source_estate/module_constraint/{mu_solver.h, constraint_io.{h,cpp},
  constraint_loop.{h,cpp}}`、`source_io/module_parameter/{input_parameter.h,
  read_input_item_other.cpp}`、`source_esolver/{esolver_ks_pw.cpp,
  esolver_ks_lcao.cpp}`；单测 `module_constraint/test/{constraint_loop_test.cpp,
  constraint_io_test.cpp}`；脚本/工件 `tests/deltap_feo_spin_scan/{run_feo_spin_scan.sh,
  README.md, results/guard/GUARD_fe2_p03_hot.audit}`；文档
  `docs/constraint_user_manual.md`、`docs/constraint_developer_guide.md`。
- Bug/fix list：新增框架能力（非 bug 修复）——F-BG1「收敛判据无分支感知」关闭。
  预存在未修（本轮核实与改动无关）：`build/` 的 `MODULE_ESTATE_charge_test` /
  `MODULE_ESTATE_elecstate_energy` / `MODULE_ESTATE_elecstate_print` 三个测试目标
  链接/编译失败（缺 `InfoNonlocal`、`ElecState::get_dftu_energy` mock 符号）；
  `git stash` 复核确认预存在。
- 下一轮（用户批复顺序）：④ 审计行打印 on-site 投影矩 + Fe 半径敏感性 →
  ⑤ 能力边界文档补 Becke 矩/d 矩脱钩（含本守卫两条盲区）→ ⑥ I-1 MgO 继续；
  FeO S4/S5 暂缓；框架内待议：FeO 扫描开 `BRANCH_TOL` 重测 + B1 是否升为框架默认。

## 2026-09-11 (31): 审计行 on-site 投影矩落地（II-1b 最小仪器）——批复顺序第 4 项前半

- 动机（评审 §三.4）：II-1 证明 Becke 加权矩与 d 局域矩可脱钩（塌陷点 Becke
  −1.28 μB vs d 矩 −0.20），"约束 Fe 自旋"≠"控制 d 矩"。要让这份基组无关代价
  可定量归因，先把 on-site 投影矩读进审计行；半径敏感性（4b）因依赖"定死的参考
  态锚点"（下一轮 II-1 重锚定才定）而显式顺延。
- 落地：
  ① `Plus_U::onsite_moment(ucell, iat)`（`module_dftu/dftu_io.cpp`）=
  `Tr[locale[iat][lc][0][↑]] − Tr[locale[iat][lc][0][↓]]`，与 DFT+U `atomic mag`
  行同量（迹 = 本征值之和恒等式，实测 1e-8 一致）但省掉每次迭代的 5×5 对角化；
  未初始化 / 无关联轨道 / nspin≠2 → 0。
  ② `ConstraintAudit.onsite` + `audit(...)` 重载接收 `onsite_per_atom`，按
  `wg.constraint_atoms()` 片段求和（与 Q_α 同片段，故差值只来自投影子）；`audit_line`
  仅在 `onsite.size()==Q.size()` 时追加 ` onsite=`，越界索引 → 整个 token 丢弃
  （不部分求和）。
  ③ `ConstraintLoop::set_onsite_moments / onsite_moments`（纯信息，`reset()` 清空，
  不进注入/求解/力任何路径）；两个 esolver（PW/LCAO）在 `dft_plus_u` 时逐原子喂入。
- 证据：① `ctest -R constraint` 11/11（accounting 4→5、loop 18→19）；② FeO
  δ=+0.1 μB（S3L 设置，CONVERGED，μ*=−0.06549837621 Ry）：参考相 q=3.384107449 /
  onsite=3.714721308，收敛点 q=3.484068604 / onsite=3.788478732 ⇒ Δq=+0.09996 vs
  Δonsite=+0.07376（on-site 只跟上 74%）；③ H₂O 211（无 DFT+U）`onsite=` 出现
  **0 次**、其余 token 逐位同格式；④ 收敛点 onsite=3.788478732 与同迭代
  `atomic mag: 2 3.78847873` 一致到 1e-8，与**上一**迭代差 ~4.5e-5 μB
  （`locale` 是上一迭代占据，陈旧度写进开发者文档，避免误当 bug）。
- 文件：本轮 spec `docs/superpowers/specs/2026-09-11-onsite-moment-audit.md`；
  源码 `source_lcao/module_dftu/{dftu.h,dftu_io.cpp}`、
  `source_estate/module_constraint/{constraint_accounting.{h,cpp},
  constraint_loop.{h,cpp}}`、`source_esolver/{esolver_ks_pw.cpp,esolver_ks_lcao.cpp}`；
  单测 `module_constraint/test/{constraint_accounting_test.cpp,constraint_loop_test.cpp}`；
  工件 `tests/deltap_feo_spin_scan/results/onsite/ONSITE_fe2_p01.audit`；文档
  `docs/constraint_user_manual.md`（§4 token + §5.8 边界）、
  `docs/constraint_developer_guide.md`（§2.1 / §3.3 / §4）。
- Bug/fix list：新增仪器（非 bug 修复），无新增 bug；预存在未修三项
  （`MODULE_ESTATE_charge_test` / `_elecstate_energy` / `_elecstate_print`）与上轮同。
- 下一轮：④b 半径敏感性 + II-1 重锚定合批（新增半径覆写 INPUT，在定死的锚点上跑）
  → ⑤ 能力边界文档补脱钩条目（含守卫两条盲区）→ ⑥ I-1 MgO 继续；FeO S4/S5 暂缓。

## 2026-09-11 (32): 能力边界表补 L14/L15——Becke 矩/d 矩脱钩 + 守卫盲区（批复顺序第 5 项）

- 动机：L10 是"分支纪律"流程教训，II-1 的两类事故（换态被记成 CONVERGED、约束
  动的是 Becke 矩而非 d 矩）分别暴露"读数可能是另一个解"与"读到的不是那个量"。
  按批复把这两条登记为能力边界，供阶段 B 立项评审的适用范围声明引用。
- 落地（纯文档，`2026-08-13-deltap-capability-boundaries.md`）：
  **L14** Becke 加权矩 ≠ on-site d 局域矩（CDFT 共轭仍严格，但"约束 TM 自旋"≠
  "控制 d 矩"；盆地含尾部/间隙磁化）；**L15** 在线分支守卫两条盲区（① 只抓能量
  向下换态、② 只在 SCF 收敛点判，固定 μ 不收敛 → RUNNING）+ 容差选择题；
  §4 诊断表补 **F9**（CONVERGED 但 d 矩没动/反向 → 并读 `onsite=`）/**F10**
  （换态被静默接受 → 开 `constraint_branch_tol` 查 `final status`）；§5 适用域补
  "自旋约束的观测量缺口"段落（"驱动 TM d 矩"仅在良态点 + 事后能量核对下成立，
  幅值需并读 `onsite=`/`onsite_radius`）。
- 证据：引用 II-1b 实测（反向脱钩 −1.28 vs −0.20 μB）、本轮 on-site 仪器
  （良态点 74% 跟随）、守卫 spec §4.6（FeO −0.643 eV 被抓 / H₂O 无假触发）。
- 文件：`docs/superpowers/specs/2026-08-13-deltap-capability-boundaries.md`（L14/L15/
  F9/F10/§5/本轮记录）、本轮 spec `docs/superpowers/specs/2026-09-11-capability-boundary-decoupling.md`。
- Bug/fix list：无（纯边界登记，非 bug 修复）；预存在未修三项与上轮同。
- 下一轮：⑥ I-1 MgO 继续（写回设计文档 §1.4 的适用域修正）；4b 半径敏感性 +
  II-1 重锚定合批；FeO S4/S5 暂缓。

## 2026-09-11 (33): I-1 MgO 继续——Mg³⁺ 远侧熔断尝试 BLOCKED（预存在堆破坏 C-29）+ 设计文档写回

- 动机（批复顺序第 6 项）：I-1 主扫描已给正向判决（线性区 ≥±0.8 e ≈ 2.7× H₂O），
  但其"下一步"第 2 条指出 ±1.0 e 处预测的物理熔断**没有发生**（Mg³⁺ 侧 μ*=+2.12
  Ry ≪ 5.0 Ry 顶限），要真熔断用例需把 Mg 推到 −2…−3 e；另完成其第 1、5 条
  （设计文档写回 + S1 判据改判）。
- 落地：
  ① **设计文档写回**（`实空间权重约束框架设计方案.md` §1.4）：追加"2026-09-11 修正"
  块——线性区 −1.0…+0.8 e、**机制=离子体系在大扰动下保持近二次能量面（κ 反而更硬：
  1.90–2.53 vs H₂O ≈1.7 Ry/e）**、Mg/O 位点与增/减电荷不对称、自旋侧 L14 不随此外推；
  §4.1 V3 行与 §4.2 风险 5 同步补注。
  ② **S1 判据改判**（MgO runner README）：绝对 `<3e-5 e` 标注 superseded，正式改为
  "μ/κ 网格稳定 <1%"（实测 0.018%）。
  ③ **远侧熔断尝试**（δ=−2.0 e，S4 路径、60/240、np4）：外步 1…55 正常，外步 55
  读数 `q=10.26511135 / μ=2.75 Ry / res=0.822451932`（Δq=−1.1775 e；累计
  κ_eff≈0.428 e/Ry，末段局部 |dμ/dδ|≈3.5 Ry/e——硬化）；外步 56（μ=2.80）约束 SCF 在 `scf_nmax=800` 内
  **不收敛**（drho ~1.1e-3 平台、能量锯齿 ~0.1 eV）→ `!!SCF IS NOT CONVERGED!!` +
  约束环 `final status: RUNNING`，**随后四 rank 全部堆破坏 abort**
  （`corrupted size vs. prev_size` ×2 / `free(): invalid next size` ×2）并空转挂死。
- 归因（**预存在**）：用**父提交 `ee7ac0b4c` 二进制**（`nm` 验证 0 个 `onsite_moment`
  符号）跑同一 δ=−2.0 用例，在**同一外步 55、同一读数、同一崩溃点**逐位复现 ⇒ 与
  本轮 on-site 仪器无关（MgO 无 DFT+U，`set_onsite_moments` 从未调用）。新 bug 记
  **C-29（Open，未定位）**：非收敛收尾路径，四 rank 同中 ⇒ 指向集合/全局缓冲或收尾
  代码；定位手段 = 崩溃密度热启动 + ASAN（首次非法写即报含栈）或 gdb 捕获 free 栈。
- 物理结论：κ 随 |δ| 硬化（−1.0 e 累计 2.115 → 末段局部 ≈3.5 Ry/e），按该斜率
  外推 5.0 Ry 顶限约在 δ≈−1.8 e 被触及，即 δ=−2.0 e **本应**触发顶限熔断
  （外推 μ*≈5.6–5.7 Ry > 顶限）——但约束 SCF 在 δ≈−1.19 e（μ=2.80）先崩，故
  "顶限熔断"在本体系**实际不可达**；熔断机制实例需另寻（II-1 S4 或金属/强关联通道）。
  I-1 判决（只用已收敛点）不受影响，仅把 Mg³⁺ 远侧边界由"μ 顶限"改写为"SCF 收敛极限"。
- 文件：本轮 spec `docs/superpowers/specs/2026-09-11-i1-mgo-farside-fuse-attempt.md`；
  证据 `tests/deltap_mgo_scan/results/farside/{S4_Mg_m2p0.audit, S4_Mg_m2p0.crash.log}`
  + `results/summary.txt`（新增远侧段）；文档 `实空间权重约束框架设计方案.md`、
  `tests/deltap_mgo_scan/README.md`；规格外恢复：`build_rel/abacus_basic_para` 已回到
  HEAD（`onsite_moment` 符号 2 个，父提交试验二进制未留存）。
- Bug/fix list：**新增 Active Bug C-29**（约束 LCAO 非收敛路径堆破坏，预存在，未定位/
  未修——超出本轮授权范围）；顺带记录远侧扫描纪律：mpirun 必须 `timeout` 包裹、崩溃
  现场立即入库、归因先用父提交二进制。预存在未修三项测试目标与上轮同。
- 下一轮：C-29 专项定位轮（ASAN/gdb）→ 修后重跑 F1/F2/F3；II-1 重锚定 (a)+(c) 与
  4b 半径敏感性合批；FeO S4/S5 仍暂缓。

## 2026-09-14 (34): 双迭代调度 Q0——INNER（SCF 内环 μ 更新）+ 守卫 + OUTER 逐位回归

- 动机：计划 `2026-09-11-dual-iteration-strategy.md` §2。把 μ 更新调度做成显式
  二值开关，为"内环 λ 是否改善难收敛 SCF"的定量对照（§3）提供可证伪载体；同时
  保证默认 OUTER 零回归。
- 落地（M7/M8 + 两个 esolver + 3 个 INPUT）：
  ① **输入**：`constraint_mu_schedule`（`outer` 默认 / `inner`）、
  `constraint_inner_thr`（1e-3，drho 门控）、`constraint_inner_nmax`（20，预算）；
  守卫：未知 schedule / `inner`+thr≤0 / `inner`+nmax≤0 → WARNING_QUIT（不静默回退）。
  ② **M8**：新钩子 `on_iteration(iter, drho)`（门控**严格** `<`，返回真=μ 真变）；
  `take_inner_step()` 复用同一 M4 秒差求解器（只改调度不改求解器）；预算耗尽
  `degrade_to_outer("constraint_inner_nmax exhausted")`；**Settle check**（Branch S）：
  冻结 μ + 密度松弛后复核 `|Q−t|`，通过→CONVERGED，反弹→撤回重入内环，二次反弹
  →降级 OUTER；`print_audit → print_audit_line(label)` 重构（`outer` 文本逐位不变）。
  ③ **esolver**（PW/LCAO 对称）：在 `on_scf_converged` **前**接线
  `if (cloop.on_iteration(iter, this->drho)) this->p_chgmix->mix_reset();`
  （DeltaP `mix_reset` 先例；日志 `MIX_RESET` + `mixing recovered after K …` 作
  复位代价读数）。
- 验证：
  - `ctest -R constraint` **11/11**；loop 测试 **19→25**（+`InnerScheduleGating`/
    `InnerMixResetOnUpdate`/`InnerSettleCheck`/`InnerAntiFakeConvergence`/
    `OuterLegacyBitIdentical`/`InnerGuards`）；
  - **sabotage 3 发**（门控 `≤` / 恒真 / 恒假）：分别恰中 1 / 3 / 5 个 INNER 测试，
    `OuterLegacyBitIdentical` **三发全绿**；
  - **OUTER 逐位回归**：改动前源码重建对照二进制，`np=4` + `OMP_NUM_THREADS=1`
    跑 211 PW 电荷：前/后均 `-441.9708337535537 eV`、外步 7、7 条审计行迭代号全等；
    LCAO 212 NAO `-466.2533233603508 eV`（差参考 9.8e-12）连跑两次一致。
- 归因/新发现：
  - **修 C-30**（真实缺陷，本轮唯一代码 bug）：settle 反弹未撤回 `status_` →
    继续运行的 run 对外仍报 CONVERGED。由新单测红灯暴露并修复。
  - **工程发现（非本任务引入）**：不设 `OMP_NUM_THREADS` 时 211 连跑两次不可复现
    （ETOT 差 ~6e-8 eV、外步 7 vs 6，OpenMP 归约次序）；固定 `OMP_NUM_THREADS=1`
    后逐位可复现。`Autotest.sh` 阈值 1e-7 eV 与该噪声同量级 ⇒ 约束算例复跑建议
    显式固定线程数（改动前后皆然，非回归）。
- 文件：`constraint_io.{h,cpp}`、`constraint_loop.{h,cpp}`、
  `esolver_ks_pw.cpp`/`esolver_ks_lcao.cpp`、`input_parameter.h`/
  `read_input_item_other.cpp`、`test/constraint_loop_test.cpp`；
  文档 `docs/constraint_user_manual.md`（§2 三行 + §4 审计行 + §5.9 + §7）、
  `docs/constraint_developer_guide.md`（§3.4 + §4 表 + §5 sabotage 账）；
  spec `docs/superpowers/specs/2026-09-14-dual-iteration-inner-schedule.md`。
- Bug/fix list：**新增 Closed Bug C-30**（settle 状态撤回，已修）；Active Bug C-29
  （约束非收敛路径堆破坏）仍 Open；预存在未修三项测试目标与上轮同。
- **Q1–Q3 定量对照（同轮完成）**（证据 `tests/deltap_dual_iteration/`，`np=4` +
  `OMP_NUM_THREADS=1`）：

| 体系 | OUTER 迭代（外步） | INNER 迭代（内步/复位） | settle | 变化 |
|---|---|---|---|---|
| 211 PW 电荷 δ=+0.1 e | 63（7） | 72（28/26） | 反弹×2→降级 | +14% |
| 212 PW 自旋 δ=+0.1 μB | 42（3） | 44（27/26） | 通过×1 | +4.8% |
| 213 PW 混合 | 117（15） | 63（28/26） | 反弹×1→通过×1 | **−46%** |
| MgO 体相电荷 δ=+0.5 e | 381（23） | 94（31/30） | 通过×1 | **−75%** |

  正确性等价全部命中（μ* 相对差 ≤0.17% < 1%；`E_tot` 差 ≤8.5e-7 eV < 1e-6）；
  规律 = **INNER 收益 ≈ 省掉的"每外步一次 SCF 重收敛"**，交叉点在外步 ~10。
  **Q3 mixing 对照**（`ABA_CONSTRAINT_INNER_NO_RESET=1` 诊断开关，新增）：
  不复位时 211 迭代 72→161、213 用满 `scf_nmax` 仍不收敛、MgO 145 内步后 settle
  连败降级 ⇒ **mixing 历史腐败是真机制，`mix_reset` 是刚需**；复位代价本身
  仅 1–2 SCF 迭代（日志 `mixing recovered after K`）。**settle 检查实测抓到 3 次
  假收敛**（内环 CONVERGED 后密度一松弛靶点即破：211 残差 1.4e-3 / 1.65e-4 ≫ thr）。
  **Q4**：决策表已回填用户手册 §5.9 + 开发者文档 §3.4。
- **C-29 范围扩展（重要）**：MgO δ=+0.5 的 OUTER **与** INNER 长跑都在写完
  `!FINAL_ETOT_IS` 后于收尾阶段堆破坏（`free(): invalid next size` /
  `corrupted size vs. prev_size`，四 rank 同中）；**父提交二进制跑同一输入逐位复现**
  ⇒ 与双迭代改动无关。C-29 的已知范围由"非收敛路径"扩展为
  **"MgO 电荷约束 LCAO 的收敛后收尾路径"**；崩溃前 μ*/`E_tot`/审计行完整，故
  Q2 结论可用。未修前 MgO 类长跑必须 `timeout` 且只信已落盘输出。
- 下一轮：**C-29 定位（ASAN/gdb）升为最高优先级**（它同时阻塞 MgO 长跑收尾与远侧扫描）；
  其余留待：FeO 双稳体系 OUTER/INNER 对照（用户令 S4/S5 暂缓 + II-1b 锚定未收口）、
  `inner_thr` vs `scf_thr` 三档扫描（低成本、价值中等）。

## 2026-09-14 (2): 双迭代策略严格评审——通过，批准提交（无代码改动）

- 核实：ctest 亲测 11/11（loop 19→25）；OUTER 对照二进制 211 逐位一致；
  证据链算术一致性全部成立（"内步−复位=CONVERGED 步数"契约四组全对：
  28−26=2↔settle_fail=2、27−26=1↔pass、31−30=1↔pass）；复位代价实测
  K=1–2 迭代；C-30（settle 反弹不撤 status）修复正确。
- 两关切问题证据评价：①INNER 收益边界清晰（MgO −75%、213 −46%、
  211/212 +14%/+4.8%，交叉点≈外步 10，机制=省外步重收敛 vs 复位重启）；
  ②mixing 腐败证实为真（不复位：211 慢 2.2×、213 用满 scf_nmax 不收敛），
  mix_reset 刚需且廉价——用户担心点的最好结局（机制真实、对策内建）。
  settle 抓 3 次假收敛，硬设计非过度。
- 提交批复：2 个 commit（feat 代码+单测 / test 证据+文档）；入库前裁剪
  证据目录中的大型运行产物。
- 后续排序：C-29 定位（最高优先；新事实=崩溃在 !FINAL_ETOT_IS 之后，
  范围收窄到决算后清理路径）→ inner_thr 标定 → FeO 继续暂缓；
  OMP=1 可复现性纪律入 SOP（autotest 1e-7 阈值与该噪声同量级）。
- 文件：`2026-09-14-dual-iteration-review.md`。

## 2026-09-14 (3): 双迭代提交 + C-29 定位修复 严格评审（无代码改动）

- 两 commit 入库合规（证据裁剪、OMP=1 纪律入指南 §3.5）。
- C-29 根因亲验：rhog_io.cpp 的 fftixyz2ig=−1（FFT 盒内基组外平面波）越界
  写 rhog[is][−1]（缓冲区前 16 字节 malloc 头）；**评审者"决算后清理路径"
  框架被更正并接受**——破坏在 run 开头（读大基组电荷文件重启）、检测在退出
  （free 触发），解释了收尾崩溃+父提交复现+数据完整三现象。修复
  （ig<0 continue + 金丝雀回归测试）最小且语义正确；ASAN 清零+端到端验证在案。
- 3 项 MODULE_IO 失败亲验为陈旧 sc_scf_thr_mode 期望值（threshold vs
  immediate，无关遗留）——登记新待办：更新三目标期望值（测试卫生）。
- 批复：commit 3（fix(io)）落地 → 优先级 2（inner_thr 三档扫描）。
- 文件：`2026-09-14-c29-fix-review.md`。

## 2026-09-14 (4): commit 3 + inner_thr 三档标定 严格评审（无代码改动）

- commit 3（098091b4d C-29 修复）在案合规。
- inner_thr 扫描核实：数据表逐项一致；正确性等价（μ* 0.34%、E 4.2e-7）
  →门控是纯成本旋钮；"1e-4 甜点"被 MgO 实测证伪（1e-3=94/1e-4=107/
  1e-5=129，收紧变差）→如实降级为按体系调参（测量驱动纪律样板）；
  MgO 三点全部走跨基组热启动且 corrupt=0——C-29 修复二次独立确认。
- 批复：test(constraint) 提交（证据 120 KB 合规+文档写回）；MODULE_IO
  陈旧 sc_scf_thr_mode 期望值建议**单独小 commit**（域不同便于回溯）。
- 开放项刷新：MODULE_IO 测试卫生（已批）/FeO 暂缓/4b 半径敏感性/
  II-1 重锚定/阶段 B 立项评审（数据已齐）。
- 文件：`2026-09-14-c29commit-innerthr-review.md`。

## 2026-09-14 (5): MODULE_IO 测试卫生评审 + 元数据漂移新发现批复（无代码改动）

- 两 item 通过：39146832e/0625f8a87 在案；ctest 亲测 56/56（前 53/56）；
  item 2 仅 3 断言、零运行时行为变化、根因链属实（5735ea673 改默认值未
  同步断言）。
- 新发现批准修复（独立小 commit `fix(input)`）：sc_scf_thr/sc_scf_thr_mode
  的 metadata default_value 与描述文本陈旧（--help 与生成文档持续打印错误
  默认值=用户可见错误文档，非纯注释）；spin_constrain.h 注释块、sc_drop_thr
  metadata 同族一并修。
- 开放队列：4b/II-1 重锚定/阶段 B 评审（输入齐）；FeO 暂缓。
- 文件：`2026-09-14-moduleio-hygiene-review.md`。

## 2026-09-14 (6): 元数据修复评审 + 物理测试就绪性评估（无代码改动）

- 31322f2fa 通过（范围纪律正确、--help 验证、56/56）。
- 两待裁定项批复：①parameters.yaml 重建**不授权**——对外契约不应在
  28+12 个开发态参数语义未冻结时发布，正确时点=merge-readiness 评审；
  ②spin.md DeltaSpin 参数表刷新批准（独立 docs 小 commit）。
- **物理测试就绪性裁定：可开始 SCF 级物理（不依赖力）**——起步组合：
  III-1 H₂O 二聚体 CT+Marcus（旗舰 CDFT 接口）+ I-1 扩展 + Fe 基 DeltaSpin
  交叉验证；两道闸门：力相关物理需补完 V1（**日志核查发现自旋力 FD
  18 腿自 09-10 开跑后无完成记录=未闭合**，建议按重设计处方 ~1–2 h 补完），
  TM d 矩解读需 II-1b/4b 收口（此前只能按 Becke 加权矩口径报告）。
- 文件：`2026-09-14-metadata-fix-and-physics-readiness.md`。

## 2026-09-14 (7): 测试结果总览 + V1 对账 评审（无代码改动）

- 三项改动批准入库：总览文档（状态表+三道闸门口径与评审一致）、V1 对账
  （**18 腿随 /tmp 清理全部丢失**，有效结果只剩 O-z 冒烟=1/9 轴；base 跨
  二进制对账 μ* 4e-11 Ry 证明 base 可复现）、dev-log 对账。
- **评审链更正登记**：V1 实测 release 仅提速 **1.14×**（1422→1247 s），否决
  成本分析中"debug 构建是最大因素（3–10×）"的估计——DiagoCG 耗时主体在
  BLAS/FFT 厂商库（与 -O0/-O3 无关）。真实杠杆重排：LCAO 载体 > dav_subspace
  > fixed-μ > 网格标定 > 构建类型。成本分析文档待补更正注记。
- 4 条流程纪律认可（跑批归档/OMP=1/raw-E/元数据=契约）；"跑批归档"正是
  针对本次数据丢失的正确对策。
- V1 补跑（fixed-μ+LCAO 全轴+PW 冒烟）列入近期队列=力相关物理唯一闸门。
- 文件：`2026-09-14-summary-and-v1-review.md`。


## 2026-09-14 (3): OMP 可复现性纪律入 SOP（纯文档，无代码改动）

- 依据：本轮发现不设 `OMP_NUM_THREADS` 时 211 连跑两次不可复现（ETOT 差 ~6e-8 eV、
  外步 7 vs 6）；而约束验收的两条判据都贴着阈值——OUTER 逐位 bit-identical 回归、
  autotest `1e-7 eV` 能量阈值——与 OpenMP 归约次序噪声同量级（`E_tot` 差 8.5e-7 eV）。
- 落点：`docs/constraint_developer_guide.md` 新增 **§3.5 可复现性纪律**：
  ①对照/验收跑一律 `OMP_NUM_THREADS=1`；②性能测量可多线程但须记录线程数、不得与
  单线程数值混判；③任何"贴阈值通过/失败"先单线程复跑排除线程噪声；④证据目录审计行
  均为单线程产出。
- 文件：`docs/constraint_developer_guide.md`（§3.5 新增；§3.4 实测表沿用）。
- 下一轮：C-29 定位（最高优先）。

## 2026-09-14 (4): C-29 定位完成——重启电荷文件的平面波基组不匹配（非约束 bug）+ 修复 + 回归测试

- 用户令：后续优先级第 1 项「C-29 定位（最高优先）」，新事实把范围指向"`!FINAL_ETOT_IS`
  之后的清理路径"。本轮结论**修正**该方向：那是**检测点**，写入点在 run 开头。
- 手段：`build/` 调试构建 + gdb（检测点栈）→ `ENABLE_ASAN=ON` 新构建（首次非法写即报）
  → 对照实验（无热启动 / 同基组热启动 / 更大基组热启动 / 关 constraint）。
- 定位结果：
  - **检测点**：`Charge::destroy`（`charge.cpp:79-80`，`delete[] rhog_core` /
    `delete[] _space_rho`），在 `!FINAL_ETOT_IS` 之后、`ESolver_KS_LCAO` 析构里 abort；
  - **写入点**：`ModuleIO::read_rhog`（`rhog_io.cpp:166`）`rhog[is][ig] = rhog_in[i]`，
    `ig = fftixyz2ig[fftixyz] == -1`（文件 Miller 下标在 FFT 盒内、但在当前平面波球外）；
    ASAN：`heap-buffer-overflow WRITE of size 16 at 16 bytes before` 一个 125904 字节区域
    （= `Charge::allocate` 的 `_space_rhog`，`charge.cpp:126`），即 `rhog[is][-1]`；
  - **触发条件**：重启文件用**更大的 `ecutwfc`/基组**写（本 campaign 里 `read_file_dir`
    指向 9-11 的 160/640 旧扫描，运行却在 60/240）；文件对 `npwtot_in > npwtot` 只发
    WARNING，故静默继续；
  - **与约束无关**：关掉 `constraint` 同一输入同样复现（ASAN 报告完全相同）；
    9-11 那批 160/640 扫描内部互相热启动（基组一致）从不崩 → 之前误读为"MgO/约束特性"。
- 最小复现（δ=+0.1 e，只改 `read_file_dir`）：无热启动 `rc=0`/`TOTAL 177`/0 条破坏；
  160/640 热启动 → SCF 收敛、`CONVERGED`，随后四 rank 堆破坏 abort；60/240 同基组热启动
  → ASAN 干净正常结束。
- 修复（**工作区，未提交**）：`rhog_io.cpp` 加 `if (ig < 0) { continue; }`（基组外平面波
  本就用不上）；ASAN 复跑原崩溃输入 = **0 报告 / 0 破坏 / `TOTAL Time 83`**，收敛与
  `settle check PASSED` 正常。
- 回归测试：`ReadRhogTest.LargerBasisInFileDoesNotWriteBeforeBuffer`（缓冲区前留哨兵槽，
  不依赖 ASAN 判红/绿）。有守卫 PASS；`git stash` 拆守卫重建 → **FAIL**，哨兵 imag 被写成
  `-2.6e-14`（正是 `ig == -1` 那个文件系数）→ 证明越界写的就是它。
- 验证：`ctest -R read_rhog` 1/1；`ctest -R "MODULE_IO|constraint"` 56 项中 53 通过。
- Bug/fix list：**C-29 由 Open 转 Fixed（定位 + 修复 + 回归测试，待入库）**；C-30 已修。
  新记录（**预存在、与本轮无关**，不修）：`MODULE_IO_input_test_para` /
  `MODULE_IO_input_test_para_4` / `MODULE_IO_read_item_serial` 因
  `read_input_ptest.cpp` 期望 `sc_scf_thr=1e-3`/`sc_scf_thr_mode="threshold"` 而
  `input_parameter.h` 默认已是 `10`/`"immediate"`（另一 deltaspin 提交的遗留不同步）而红；
  加上此前的 `MODULE_ESTATE_{charge_test,elecstate_energy,elecstate_print}` 三个构建失败项。
- 文件：`source/source_io/module_chgpot/rhog_io.cpp`、
  `source/source_io/test/read_rhog_test.cpp`；spec `2026-09-14-c29-localization.md`；
  证据 `tests/deltap_c29/`（README + results/*.report/*.txt）。
- 下一轮：等用户批复后把修复作为第 3 个 commit（`fix(io)`）入库；随后回到用户优先级
  第 2 项 `inner_thr` 三档标定（212/213）；FeO 对照继续暂缓。

## 2026-09-14 (5): `constraint_inner_thr` 三档标定（优先级 2）——门控效应符号体系相关，默认保持 1e-3

- 用户令：优先级 2「inner_thr 三档扫描（1e-3/1e-4/1e-5 on 212/213）」。本轮完成，
  并加做 MgO 体相/LCAO 的 1e-4、1e-5 两点作补充对照（该体系是 INNER 收益最大处，
  单靠两个 20 Ry 小 PW 体系不足以支撑"改默认值"的判断）。
- 口径：同二进制（Release `build_rel`，当前 HEAD）、同网格/靶点/初猜，只变门控；
  `np=4` + `OMP_NUM_THREADS=1`。**`thr=1e-3` 复现已入库 Q1–Q3 数字精确一致**
  （212：44 SCF / inn 27 / MIX 26；213：63 / 28 / 26）——顺带验证了单线程可复现纪律。
- 结果（SCF 迭代数，括号为相对 OUTER）：
  - 212 PW 自旋：OUTER 42 → 1e-3: **44 (+4.8%)**、1e-4: **38 (−9.5%)**、1e-5: 39 (−7.1%)；
  - 213 PW 混合：OUTER 117 → 63 (−46.2%)、62 (−47.0%)、64 (−45.3%)；
  - MgO 体相电荷：OUTER 381 → **94 (−75%)**、107 (−72%)、129 (−66%)。
- 正确性：全部 CONVERGED；以各体系 1e-3 为参照 μ* 相对差 ≤ 0.34%（判据 <1%）、
  `|ΔE_tot|` ≤ 4.2e-7 eV（判据 <1e-6 eV）⇒ **门控是纯成本旋钮**。
- 机制：门控收紧 ⇒ 内环 μ 更新单调减少（27→11→10 / 28→25→24 / 31→22→22）、MIX_RESET
  同降；"省 mixing churn" vs "拉长逼近段"孰大孰小**体系相关**（小 PW 省、LCAO 大位移亏）。
- settle 检查在**三档门控下都仍在触发**（212 1e-5 抓 1 次反弹、213 三档各 1 次）⇒
  它不是"门控太松"的补丁，应无条件保留。
- 决策：**默认保持 1e-3**；`constraint_inner_thr` 定位为逐体系旋钮（"INNER 打不过
  OUTER 时先试 1e-4"是启发式，必须实测——MgO 上收紧反而更差）。
- 顺带：MgO 补充点热启动的正是原 C-29 跨基组模式，含守卫的 Release 二进制
  `rc=0`、0 条堆破坏、CONVERGED ⇒ C-29 修复在 Release 上二次确认。
- 文件：新增 `tests/deltap_inner_thr/{README.md,run_inner_thr_scan.sh,tools/{extract_scan.py,
  summarize.py},results/{2{12,13}_thr1e{3,4,5}.audit,summary.txt,mgo_crosscheck.txt}}`；
  spec `docs/superpowers/specs/2026-09-14-inner-thr-calibration.md`。
- Bug/fix list：无新增 bug（C-29 Fixed、C-30 Fixed 不变）；预存在测试卫生项
  （`MODULE_IO_input_test_para{,_4}`/`read_item_serial` 陈旧 `sc_scf_thr_mode` 期望）
  仍待修，已登记。
- 下一轮：① 把三档结论回填用户手册 §5.9 决策表 + 开发者文档 §3.4 成本画像；
  ② 登记项的测试卫生修复（可并入任一 docs/test commit）；③ FeO 对照仍暂缓。

## 2026-09-14 (6): MODULE_IO 测试卫生——同步陈旧 `sc_scf_thr`/`sc_scf_thr_mode` 期望（3 目标转绿，独立小 commit）

- 用户令：优先级队列开放项「MODULE_IO 测试卫生（已批）」，要求**单独小 commit**（域不同：
  deltaspin 默认值 vs 约束工作），消息 `fix(test): update stale sc_scf_thr_mode expectations`。
- 根因（亲验）：`5735ea673`（2026-05-27，`sc_strategy` 简化）**有意**把结构体默认值改为
  `sc_scf_thr: 1e-3 → 10`、`sc_scf_thr_mode: threshold → immediate`（commit message 明列），
  但未同步测试期望 ⇒ 自那时起 3 个目标长期红灯。以结构体默认为真值，修测试。
- 改动（2 文件 3 行断言，**零行为改动**）：`read_input_ptest.cpp:436-437`（`1e-3`→`10.0`、
  `"threshold"`→`"immediate"`）、`read_input_item_test.cpp:1701`（`"threshold"`→`"immediate"`）。
  证据链：`git log -L 602,603:input_parameter.h` + `support/INPUT` 无这两条标签（读完即默认值）。
- 验证：`MODULE_IO_input_test_para`（#241）、`_para_4`（#242）、`MODULE_IO_read_item_serial`（#281）
  3/3 转绿；`ctest -R "MODULE_IO|constraint"` **56/56**（此前 53/56，唯一红项即这 3 个）；
  全仓库排查无第 4 处同类断言。
- 发现但**本轮未改**（同族、需单独裁定）：`read_input_item_other.cpp` 文档元数据仍为旧值
  （`sc_scf_thr` `"1.0e-3"` L174、`sc_scf_thr_mode` `"threshold"` L193；`5735ea673` 只同步了
  `nsc` 的元数据）⇒ `--help`/`input-main.md` 会继续显示旧默认值；同族还有 `sc_drop_thr`
  元数据（`"1.0e-2"` vs 结构体 `1e-3`）与 `spin_constrain.h:52` 注释。已登记为可选小件。
- 文件：`source/source_io/test/read_input_ptest.cpp`、
  `source/source_io/test_serial/read_input_item_test.cpp`；
  spec `docs/superpowers/specs/2026-09-14-moduleio-test-hygiene.md`。
- Bug/fix list：无新增 bug；测试卫生项**登记转闭合**（C-29/C-30 状态不变）。
- 下一轮：开放项回到 4b 半径敏感性 / II-1 重锚定 / 阶段 B 立项评审；FeO 对照仍暂缓。

## 2026-09-14 (7): spin-constrain 元数据/注释默认值同步（`fix(input)` 小件，用户批复）

- 用户令：批复上一轮发现项（元数据漂移）——"批准修复，独立小 commit"，
  消息 `fix(input): sync spin-constrain metadata defaults with struct defaults`；
  "只动 metadata/注释/生成文档，零运行时行为变化"。
- 亲验：四处漂移全部属实（`read_input_item_other.cpp:174/193`、`spin_constrain.h:47-53`、
  `sc_drop_thr` metadata），另排查追加 `esolver_ks_lcao.cpp:583` 同一 "(default)" 陈述。
  根因 = `5735ea673` 只同步了 `nsc` 的元数据/注释，漏了 `sc_scf_thr`/`sc_scf_thr_mode`。
- 改动（3 文件，纯元数据/注释）：`sc_drop_thr` `"1.0e-2"`→`"1.0e-3"`；`sc_scf_thr`
  `"1.0e-3"`→`"10"`；`sc_scf_thr_mode` `"threshold"`→`"immediate"`（描述里的默认标注同步
  移到 immediate）；`spin_constrain.h` 注释块（含 `nsc (default 50)`→`5`）；
  `esolver_ks_lcao.cpp` 注释块。
- 验证：`--help` 前后对比（1.0e-3→10 / threshold→immediate / 1.0e-2→1.0e-3）；
  元数据扫描 spin-constrain 块 0 条真漂移；`ctest -R "MODULE_IO|constraint"` 56/56 不变
  （零行为改动）。
- **未动 `parameters.yaml`/`input-main.md`（本轮关键裁定点）**：修正链路是
  `abacus --generate-parameters-yaml` → `generate_input_main.py`，而 `docs/parameters.yaml`
  自 2026-05 起未重建；用当前 HEAD 重建是**纯增量、但会首次公开 48 个参数**（28 `deltap_*`
  + 12 `constraint_*` + `sc_strategy`/`sc_acceleration_*` 等），其中 `constraint_*` 仍在开发中
  ⇒ 属"发布哪些未公开参数"的项目级决定，不并入本小件；该文件头部亦声明
  "Do not edit manually"，不能手工局部改。重建结果留在 `/tmp` 备查，待用户裁定。
- 另一发现（上报未改）：手写指南 `docs/advanced/scf/spin.md` 参数表 ≥6 处陈旧
  （`nsc`=100、已删除的 `sc_scf_nmin`、`sc_scf_thr`=1.0e-4、`sc_drop_thr`=1.0e-2、
  `sc_lambda_strategy` 失效选项），需独立刷新。
- 文件：`source/source_io/module_parameter/read_input_item_other.cpp`、
  `source/source_lcao/module_deltaspin/spin_constrain.h`、`source/source_esolver/esolver_ks_lcao.cpp`；
  spec `docs/superpowers/specs/2026-09-14-spinconstrain-metadata-sync.md`。
- Bug/fix list：无新增 bug；本轮为文档面修复（C-29/C-30 状态不变）。
- 下一轮：等用户裁定文档面两项（生成文档重建 / `spin.md` 刷新）；开放队列回到
  4b 半径敏感性、II-1 重锚定、阶段 B 立项评审；FeO 继续暂缓。

## 2026-09-14 (8): III-1 电荷转移对首轮（H₂O 二聚体，SCF 级）——旗舰 CDFT 接口可用

- 用户令：批复"可开始不依赖力的 SCF 级物理"，起步组合 = III-1（H₂O 二聚体 CT+Marcus）
  + 并行补完 V1；FeO 继续暂缓；参数文档重建推迟到 merge-readiness。
- 前置（同轮）：`spin.md` 刷新入库 `c7fe70472`；评审件 + 日志入库 `d600ff63c`。
- 新建算例 `tests/constraint_ct_dimer/`（设计文档 §3 的零资源起步版）：H₂O 二聚体，
  受体片段 `[0,2,3]`(=O1+2H) 取 +δ、给体片段 `[1,4,5]`(=O2+2H) 取 −δ（O2–H···O1
  氢键，O1···H = 2.02 Å），v2 靶文件 + delta 模式，LCAO/gamma-only/ecut 60/240。
  产物：`run_ct_scan.sh` + `tools/extract_scan.py` + `results/d_*.audit` + `summary.txt`。
- **结果（9 点 δ = 0, ±0.05, ±0.10, ±0.15, ±0.20 e，全部 CONVERGED）**：
  - 双片段同 run 混合约束可用（A6 真实场景复用）；`total_charge = 20 = nelec` 每点成立
    （maxdev ~5.6e-16）；**μ_acc = −μ_don 严格反对称**（max|和| = 0）；δ=0 点 μ=0 且
    E_tot 最低 ⇒ 自由态是 CT 坐标的极小；
  - 能量恒等式（本轮修正了单位坑：E 是 eV、μ 是 Ry）：−dE_tot/dδ 与 (μ_acc − μ_don)
    在 8 个区间偏差 +0.00%…+2.34%（仅 δ≈0 邻域跳到 +22.3%）；
  - **主要物理发现 = 强非线性 + 角色不对称**：分支平均 κ = **−1.12 Ry/e**（受体失电子）
    vs **−0.30 Ry/e**（受体得电子，δ>+0.05 后稳定），差 ≈3.7×；正侧斜率在 +0.05…+0.10
    间有 4× 突变 ⇒ 单一全局 κ 无意义，且 δ≈0 邻域必须加密才能谈重组能；
  - 量级登记（不外推）：正反向 μ 差 @ q=0.1 e = 0.2308 Ry ≈ 3.14 eV；CT 垂直能
    δ=+0.10 → 0.154 eV、δ=−0.10 → 0.216 eV；W = ΣμᵢΔQᵢ 每点输出（δ=+0.10 为 −0.01616 Ry）；
  - 成本：单点 21–189 s，全扫 ~15 min（III 组算例最廉价，可反复加密）。
- 未完成（如实登记）：Marcus 重组能的**定义式 + 文献对照**未做（需先加密 δ≈0）；
  III-1 判据② 暂记"口径级待定"。
- 文件：`tests/constraint_ct_dimer/{README.md,run_ct_scan.sh,h2o_dimer/*,tools/extract_scan.py,results/*}`；
  spec `docs/superpowers/specs/2026-09-14-iii1-h2o-dimer-ct.md`。
- Bug/fix list：无新增 bug（C-29/C-30 不变）；新增**工具坑**：能量恒等式跨单位（eV vs Ry）
  比较会给出 ~1260% 的假偏差，`extract_scan.py` 已内置换算。
- 下一轮：① 加密 δ ∈ [−0.05, +0.10]（0.01–0.02 e）判定 δ≈0 拐点性质；② V1 自旋力 FD
  18 腿（本轮已用 release 二进制重启，结果待补）；③ 之后 I-1 扩展 / 阶段 B 评审。

## 2026-09-14 (9): V1 自旋力 FD 重跑对账 + 已闭合测试结果归档（用户令"先总结当前完成的测试和结果到文档"）

- 用户令：把当前已完成的测试/结果落进文档；本轮 = V1 spec 补全 + 开发日志对账。
- 归档范围（截至 09-14 已闭合测试的确认）：III-1（spec + 日志 (8)，入库 `abff67d34`）、
  `inner_thr` 三档标定（`39146832e`）、C-29 守卫（`098091b4d`）、MODULE_IO 卫生（`0625f8a87`）、
  spin-constrain 元数据同步（`31322f2fa`）、`spin.md` 刷新（`c7fe70472`）——以上均已有 spec + 日志；
  本轮补齐唯一未落文档的 **V1**。
- **V1（单自旋通道力 FD，PW `212_PW_constraint_h2o_spin`）本轮实测**：
  - base（R0）用 release 二进制（`build_rel/abacus_basic_para`）复跑完成：
    μ\* = **−0.07188979603 Ry**（vs debug −0.07188979607，一致到 **4e-11**）、
    F_ana(O-z) = **−0.72595136860 eV/Å**（差 7.2e-6）、std-check max\|pre−compen−printed\| = **1.750e-07**、
    base 墙钟 **1247 s**（debug 1422 s）。
  - **release 提速仅 1.14×**——`2026-09-09-fd-cost-analysis.md` 的"3–10×"是按对角化密集的 LCAO
    载体估的，在本 PW/ecut=100 载体上不成立 ⇒ "换 release 即可把 18 腿压到 1–2 h"被实测推翻。
  - 18 腿 14:54 起跑**未完成**；工作目录是 `mktemp -d /tmp/cfd_pw_XXXX`，**随会话环境清理全部丢失，
    仓库内无归档** ⇒ 本轮无 leg 级结果，需重跑（与 09-10 那次"无完成记录"是同一个坑）。
  - O-z 轴沿用 09-10 判决：**PASS**（F_FD −0.72247438 vs F_ana −0.72594423 eV/Å，
    \|d\|=0.00347 < 判据 0.0128555，**3.7× 富余**；Σ 补偿前 z = +0.0154 ≈ 0，
    自旋通道**无 μw-Pulay 缺失特征**）。
- **G-V1 状态**：仍**未闭合**（9 轴只完成 1 轴 + 两次 18 腿都无归档）⇒ 力相关物理（约束 relax/MD）
  维持锁定；TM d 矩解读仍需 II-1b/4b 先收口。
- **流程教训（不是物理）**：`tests/constraint_fd_force/tools/run_constraint_fd.sh:70` 用
  `mktemp -d /tmp/cfd_${BASIS}_XXXX` 作工作目录，且**不像新脚本**（`run_inner_thr_scan.sh`/
  `run_ct_scan.sh`）把 leg 级 audit/力分量/时间归档进 `results/` ⇒ 长跑一中断/环境一清理，
  18 腿计算全部作废。修复优先级最高（1 行级 `RESDIR`），修完再重跑。
- **本轮主交付：新建 `2026-09-14-completed-tests-and-results-summary.md`**（314 行）——把 09-07…09-14
  全部已跑完并有归档的测试轮汇总成一张状态表（14 组：单测/sabotage、电荷力 FD、阶段 A 混合、I-1、
  II-1/II-1b、分支守卫、on-site 审计、双迭代、inner_thr、C-29、III-1、V1、文档卫生），
  逐条给『判据 + 实测 + 证据 spec』；§4 明确**已验收包络 / 三道闸门 / 阶段 B 四类立项数据**，
  §5 给下一步顺序。这是用户令『总结当前完成的测试和结果到文档』的主产出。
- 文件：`docs/superpowers/specs/2026-09-10-taskV1-spin-force-fd.md`（更新至 202 行：§2.2 计时、
  §3.3 O-z PASS 记录、§3.4 base 跨二进制对账 + 1.14× + 腿丢失、§4 分析、§5 下一步）；
  `docs/superpowers/specs/2026-09-14-completed-tests-and-results-summary.md`（新建，314 行）。
- Bug/fix list：无新增物理 bug；新增**流程项**（V1 runner 无归档）；C-29/C-30 状态不变。
- 下一轮：① V1 runner 加 `RESDIR` 归档；② 重跑 18 腿（建议 LCAO 载体，PW base 已有）；
  ③ III-1 δ≈0 加密；④ 阶段 B 立项评审（输入数据已齐）。

## 2026-09-14 (10): 总览/V1 对账入库 + 成本分析更正注记 + V1 补跑入近期队列

- 用户批复（评审件 `2026-09-14-summary-and-v1-review.md`）三项：
  1. 三项改动入库 → **`74eff461b docs(constraint): summarize completed tests and results`**；
  2. 成本分析更正注记（小件，并入后续 docs commit）；
  3. **V1 补跑**（重设计处方：fixed-μ + LCAO 载体全轴 + PW 冒烟）列入近期队列——
     它是"力相关物理测试"的**唯一闸门**。
- 评审核实（与我的总览口径一致）：状态表覆盖 09-07…09-14 全部已归档轮；抽查数据
  （μ 耦合 Δμ_c −0.004819/Δμ_s −0.009206、双迭代数值、C-29、力 FD 判据）与历轮记录一致；
  V1 有效结果只剩 O-z 1/9 轴；base 跨二进制对账证明 base 可复现；4 条流程纪律与评审链一致。
- **成本分析更正**（`2026-09-09-fd-cost-analysis.md`：文首指针 + 新增 §5）：
  - V1 对账实测 release vs debug 同 base = **1422 s → 1247 s（1.14×）**，
    §2 因素 A 的"3–10×"预测被**否决**；
  - 根因：DiagoCG 耗时主体在 **BLAS/FFT 厂商库**（-O0/-O3 都是优化编译），
    `-O0` 只影响占比很小的非库代码 ⇒ "debug 构建是最大成本因素"的判断不成立；
  - 修订杠杆排序（实测/半实测）：**LCAO 载体（~10–20×）> 求解器（`dav_subspace`）>
    fixed-μ（2×）> 网格标定（3–4×）> 构建类型（1.14×）**；
    §4 建议行动改为 "V1 补跑 = fixed-μ + LCAO 全轴 + PW 冒烟"。
- **队列更新**：V1 补跑升为**近期队列第 1 项**；前置 = 给 `run_constraint_fd.sh` 加 `RESDIR`
  归档（否则重蹈 `/tmp` 丢失）；4b/II-1/阶段 B 顺延。
- 文件：`docs/superpowers/specs/2026-09-09-fd-cost-analysis.md`（§5 + 文首指针）、
  本文档（Spec Index 行 + 队列重排 + 本条）；入库 `docs(review): fold summary/V1 review + cost-analysis correction`。
- 同轮（V1 补跑前置）：runner 归档修复 + LCAO spin 载体，入库
  `test(constraint): archive V1 FD leg results + LCAO spin carrier + basis-agnostic std checks`。
- Bug/fix list：无新增物理 bug；C-29/C-30 状态不变。
- 下一轮：① V1 runner 加 `RESDIR`；② V1 补跑（fixed-μ + LCAO 全轴 + PW 冒烟）；
  ③ III-1 δ≈0 加密；④ II-1 重锚定 + 4b；⑤ 阶段 B 立项评审。

## 2026-09-14 (11): V1 补跑完成——G-V1 闭合（LCAO 全轴 9/9 + PW 冒烟 2/2）

- 用户令："先归档再开始 V1"（归档修复 → 重跑）。
- **前置（入库 `62819bd46`）**：`run_constraint_fd.sh` 加 `RESDIR`/`TAG` 归档（base/腿的 audit +
  力块 + 计时 + FD 表逐条落 `tests/constraint_fd_force/results/<TAG>/`）、`FIXED_MU`
  （默认 1 = 腿冻结 μ=base μ*）+ `KS_SOLVER` 开关、`std_checks` **块名自动发现**
  （PW 打 LOCAL/NONLOCAL/NLCC/ION/SCC，LCAO 打 OVERLAP/T_VNL/VL_dPHI/VL_dVL/EWALD/NLCC/SCC；
  PW 求和块集与修复前逐字相同）、新载体 `cases/212_NAO_constraint_h2o_spin`（212 几何 + nspin 2）；
  回归自证：电荷/自旋两路径 base INPUT 与修复前**逐字节一致**（`ABACUS=/bin/true` 对比）+ README。
- **协议等价性（自旋通道首发）**：LCAO O-z，fixed-μ vs 重优化-μ 的 F_FD 差 **2.35e-4 eV/Å**
  （判据 0.0128555 的 1.8%）⇒ 等价；成本 fixed 8m28s vs 重优化 16m20s ≈ **1.9×** 省。
- **结果 A：LCAO spin 全轴 9/9 PASS**（fixed-μ + R7 + release，np4/MAXJOBS=2，**27m36s**）：
  base `t*=0.1` / `μ*=−0.08212212424 Ry` / `E0=−466.2989480199703394 eV`，
  Σ 补偿前 z = **+0.000490 eV/Å ≈ 0**，一致自证 1.286e-07；**max \|d\| = 1.781e-4（O-z）= 1/72 判据**，
  其余轴 2.59e-5…1.36e-4（94×–496×）。
- **结果 B：PW 冒烟 2 轴 PASS**（dav_subspace + release + fixed-μ）：base `t*=0.1000010364` /
  `μ*=−0.07189321089 Ry` / `E0=−466.9020975520369348 eV`；O-z \|d\|=4.199e-3（3.1×）、
  H1-x \|d\|=1.1969e-4（107×）；净力指纹 ≈ +0.014 eV/Å（与修复后电荷通道同量级）⇒ 无新的力签名。
- **G-V1 判决：闭合**（覆盖包络 = LCAO 全轴 + PW 2 轴；机制与电荷共用 M6 折叠核、最坏轴已验、
  净力指纹兜底）⇒ **力相关物理（约束 relax/MD）过闸门**；包络外仍须按同协议补验。
- **成本更正第 2 条**：`dav_subspace` 每轴 ~28 min，比 debug+DiagoCG 的 23m42s 还慢 ~1.2×
  ⇒ 重设计 §1 的 "dav_subspace 2–5×" 在本 PW/ecut=100 小分子载体上**未被实测支持**；
  真杠杆是载体（LCAO 全 18 腿 27m36s vs PW 单轴 28 min）。跨求解器 base 差异仅 3.4e-6 Ry（0.005%）。
- 证据：`tests/constraint_fd_force/results/{v1_lcao_fullaxis_fixedmu, v1_lcao_oz_fixedmu,
  v1_lcao_oz_reopt, v1_pw_oz_davsub, v1_pw_h1x_davsub}`（41 文件，≤88 KB/组）；
  spec `2026-09-10-taskV1-spin-force-fd.md`（§3.5–3.8 新增、§4/§5 重写）。
- Bug/fix list：无新增 bug；**流程项闭合**（V1 runner 归档已修并生效）。
- 下一轮：① **混合通道力 FD**（LCAO 全轴 + PW 冒烟，213 几何）；② 约束 relax 单步冒烟；
  ③ III-1 δ≈0 加密；④ 4b + II-1 重锚定；⑤ 阶段 B 立项评审。

## 2026-09-15 (12): 混合通道力 FD 首轮（LCAO 全轴，6/9 轴 PASS）+ 交接另一台机器

- 用户令："继续测试" → 开混合通道（charge+spin 同原子）力 FD；随后"记录当前测试任务与已有结果、
  commit + push 到 dyzheng 仓库，另一台机器续跑"。
- **runner 扩展（入库 `1fd4fe35b`）**：
  1. **v2 多约束支持**——base 逐分量取 `t*`；腿把每个分量 target 改写为冻结值（absolute），
     保留 kind/atoms；`legs.tsv` 记 `mu_c/mu_s`；v1 路径逐字不变（base INPUT 逐字节回归通过）；
  2. `SCF_NMAX`（默认 300 = 历史逐字节不变）——混合通道外环每步重跑 SCF，默认 300 会让 base
     以 `RUNNING (SCF ended before the outer loop converged)` 收尾（本轮实测，必须放大到 1200）；
  3. **`ABA_CONSTRAINT_FIXED_MU` 是标量** ⇒ v2 强制 `FIXED_MU=0`（重优化 μ）并打印 notice；
  4. 新载体 `cases/213_NAO_constraint_h2o_mixed`（213 几何 + v2 charge/spin 列表）。
- **结果（部分：12/18 腿 = 6/9 轴，全 PASS）**：base `E0=−466.1435161607209920 eV`、
  `t*=6.505555755 / 0.1`、`μ*=−0.2256411084 / −0.0936213988 Ry`；Σ 补偿前 z = −0.001633 eV/Å ≈ 0
  （无 μw-Pulay 特征），一致自证 2.154e-06。已测轴：O-x 404× / O-y 402× / **O-z 8.3×（max |d| 1.554e-3）**/
  **H1-x 11.3×** / H1-y 566× / H1-z **8776×**；未跑：H2-x / H2-y / H2-z。
- **分析**：混合通道残差（~1.5e-3）比自旋通道（1.8e-4）大一个量级，但仍留 8–11× 富余；
  与"腿内重优化 μ + 腿收敛噪声"一致，非力核缺陷。**成本**：每腿 16–27 min，全 18 腿 ~3 h
  （重设计 §3 的"1–1.5 h"基于 fixed-μ，对混合通道不适用）⇒ 真杠杆仍是载体/协议。
- **交接**（本机已停止，产物归档 `tests/constraint_fd_force/results/v1_lcao_mixed_fullaxis/`
  + `STATUS.md`）：§5 给出续跑两条路径（整轮重跑 TAG 覆盖 ~3 h / 补 3 轴 `ONLY=2_0/2_1/2_2`）
  与 PW 混合冒烟命令。
- 文件：`docs/superpowers/specs/2026-09-15-mixed-channel-force-fd.md`（新建）；
  `tests/constraint_fd_force/{README.md,tools/run_constraint_fd.sh,cases/213_*,results/v1_lcao_mixed_fullaxis/*}`。
- Bug/fix list：无新增 bug；工具限制登记（fixed-μ 标量 → v2 不可用）。
- 下一轮（另一台机器）：① 补 3 轴 → 混合通道 9/9；② PW 混合冒烟 2 轴；③ 约束 relax 单步冒烟。

## 2026-10-20 (13): 约束方法改进设计立项（偶极口径 + 高效求解）

- 用户令："根据性质1-4 四个测试报告计划电荷约束方法改进；诉求：电荷估计要有物理意义、
  和偶极矩对应；两层循环效率太低，需要高效方案"。
- **设计文档**：`docs/superpowers/specs/2026-10-20-constraint-improvement-design.md`
  （brainstorming 流程，用户逐节确认）。
- **问题清单**（报告证据）：P1 Becke 片段电荷分区敏感（性质1 §5.3，Li 2.50-3.26 e）；
  P2 物理电荷转移权威口径是偶极（性质1 §5.2，6.87 D / 0.71 e）；P3 外层可翻磁分支崩溃
  （性质2 §5.2，APNS 自旋 psi_norm<=0）；P4 step_max=0.05 Ry 默认太小（性质3 批次 C）；
  P5 陡段外推失效（性质3 §6.4，-0.8 低估 53%）；P6 MD 每步重跑自由相+从零割线
  （性质4，52.5 SCF/步）；P7 inner schedule 有害（性质4）；P8 UNREACHABLE 语义易误读（性质3 §6.2）。
- **决策**：定 Q+定 μ 两系综都要；偶极分两步走（报告先行、约束坐标第二阶段）；
  效率=保守路线（热启动/信赖域/渐进SCF/定μ产品化）+ALM 单层循环深水区；
  偶极约束周期界面优先（saw 通道）；推进顺序 A→C→D→B。
- **里程碑**：M1 偶极报告（低风险）→ M2 热启动+定μ → M3 信赖域+渐进SCF+鲁棒性 →
  M4 ALM 单层循环（需重过性质2/4 判据）→ M5 偶极约束坐标（saw 优先）。
- 文件：`docs/superpowers/specs/2026-10-20-constraint-improvement-design.md`（新建）。
- Bug/fix list：无代码改动；设计期修正一处 χ 数值引用（LiCl 0.075-0.65 e/Ry、
  LiNiO2 电荷 ~2.5 e/Ry、自旋 ~12 μB/Ry）。
- 下一轮：用户审阅设计文档 → writing-plans 生成 M1 实施计划。

## 2026-10-20 (13b): M1 实施计划完成

- **计划文档**：`docs/superpowers/plans/2026-10-20-m1-dipole-report.md`（M1 偶极报告口径，
  6 个 Task：INPUT 管道 / DipoleObserver 分子通道 / saw 通道+ΔV / ConstraintLoop 集成 /
  全量回归 / h2o_dimer+LiCl 集成验证）。M2-M5 各自独立成计划，在前序里程碑合入后编写。
- 关键实现事实（探明）：偶极报告走 ConstraintLoop::observe/final_report 钩子，
  **不需要改 esolver**；p_ref 快照点 constraint_loop.cpp:322（Q_ref_ 同点）；
  fixed_mu 早退分支之前必须布防 dipole init；saw 语义镜像 efield.cpp:234-251。
- 下一轮：执行 M1（subagent-driven 或 inline），完成后开 M2 计划。

## 2026-10-20 (14): M1 偶极报告实现 + 单元/集成验证

- **完成内容（plan `2026-10-20-m1-dipole-report.md` Task 1-6）**：
  1. 新增 4 个 INPUT：`constraint_dipole_report/frame/saw_pos_max/saw_pos_dec`
     及 `ConstraintConfig` 管道与守卫（未知 frame、saw 参数、非 z 正交晶胞、nspin=4）；
  2. 新增 `constraint_dipole.{h,cpp}`：`DipoleObserver` 分子偶极、saw 偶极、ΔV、
     q_dip、离子中心、自动选面、跳变面距离；
  3. `ConstraintLoop`：`observe()` 被动更新、REFERENCE→CONSTRAINED 时 p_ref 随 Q_ref
     同点快照、`final_report()` 偶极块、`q_dip(bool&)`；
  4. 新增 `MODULE_ESTATE_constraint_dipole`（8 测试）+ io/loop 级新用例；
  5. CMake 接线（estate 库、test 目标、loop 测试 SOURCES）。
- **验证**：
  - 单元：dipole 8/8、io、loop 全部 PASS；`ctest -R constraint` 10/12
    （2 个 MPI 测试因本机 OpenMPI daemon 无法启动而失败，环境性）。
  - h2o_dimer（LCAO，`scf_nmax 100`）：默认关闭无 dipole block；开启 molecular/saw
    均输出正确块；三种运行 drho 轨迹逐位相同（纯观测）。
  - 100 步内 reference 在 iter 30 收敛（7.7e-8），但约束相只完成 2 次 outer step，
    iter 100 drho=1.27e-2 未收敛；旧 400 步归档需 318 步（既有约束收敛成本，
    M2/M3 目标）。
  - LiCl（PW，18 步）：|p|=6.8702 D vs 性质1 6.8665 D（+0.054%），q_dip=0，
    Li Becke q=3.095941178（回归不变）。
- **文件**：`source/source_estate/module_constraint/constraint_dipole.{h,cpp}`（新建）；
  `test/constraint_dipole_test.cpp`（新建）；`constraint_io.{h,cpp}`、
  `constraint_loop.{h,cpp}`、`input_parameter.h`、`read_input_item_other.cpp`、
  `source_estate/CMakeLists.txt`、`test/CMakeLists.txt`、
  `test/constraint_io_test.cpp`、`test/constraint_loop_test.cpp`；
  `docs/superpowers/specs/2026-10-20-m1-dipole-report-test.md`（新建）。
- **Bug/fix list**：无新增物理 bug。实现期修正两处计划笔误：
  ① `ModuleBase::Matrix3` 无 `operator()`，改 `latvec.e13/e23/e31/e32/e33`；
  ② 测试目标未定义 `__MPI` 时仍需避免 `MPI_Allreduce`，reduce 调用按既有
  `constraint_observe.cpp` 风格加 `#ifdef __MPI`。
- **下一轮**：编写并执行 M2 计划（C1 热启动 + C4 定 μ 产品化）；`MODULE_ESTATE_charge_mixing`
  的 mock 链接问题另行处理。

## 2026-10-20 (15): M1 评审闭合（With fixes → 可合入）

- **评审结论**：独立子代理复核 diff/计划/AGENTS.md 并重跑测试；物理公式、网格约定、
  MPI 归约、p_ref 与 Q_ref 同点快照、fixed_mu 早退前布防、默认关闭回归、真实对拍
  与分支注释均无 Critical 问题。合入前需修 1 个 Important + 5 个 Minor。
- **修复**：
  1. Important：saw frame 的 q_dip 只取 z 分量。`init` 在 saw frame 下把两片段中心
     投影到 z 轴（x,y=0），并加 `|Δz|<1e-6 → frag_valid_=false` 守卫；h2o_dimer saw
     的 R 从 5.4801→5.46192 Bohr、q_dip 从 -0.182055→-0.183269 e，drho 轨迹逐位不变。
  2. `min_atom_decay_distance` 头注释改为"窗口内 0，否则到最近边的周期距离"。
  3. auto 选面解析后补跑 1 Bohr 跳变面警告（显式 pos_max 仍由 init 检查）。
  4. 设计文档 §3.1 回写：参考点=全胞离子电荷中心；q_dip 由 p−p_ref 消去原点；
     saw 的 d 为 z 投影并带 Δz→0 守卫。
  5. 新增打印串 em-dash → `--`（只改本轮新增串）。
  6. 新增 loop 测试 `SawQdipProjectsLateralOffset`（dx=-4,dz=-5 时验证 25/41 稀释
     被消除）与 `SawQdipRequiresZSeparation`（Δz=0 → q_dip invalid）。
- **验证**：`MODULE_ESTATE_constraint_{dipole,io,loop}` 3/3 通过；saw 集成重跑完成，
  轨迹与默认关闭运行逐位一致；测试报告 §3.7 记录修复前后数值。
- **文件**：`constraint_loop.cpp`、`constraint_dipole.h`、`constraint_loop_test.cpp`、
  设计文档、测试报告、本日志。
- **下一步**：按 Task 粒度拆分 commit；随后开 M2 计划（μ 跨离子步热启动 +
  FIXED_MU 产品化，设计文档 §5.1/5.4）。

## 2026-10-20 (16): M2 热启动 + 定 μ 实现与验证

- **完成内容（plan `2026-10-20-m2-warmstart-fixedmu.md` Task 1-5）**：
  1. INPUT 管道 + v2 `fixed_mu` schema（all-or-none、`|fixed_mu| <= mu_max`、
     与 `branch_tol` 互斥）；`constraint_warm_start` 默认 true。
  2. `MuSolver::rebind()/slope()`：跨几何把 secant 历史锚到新几何首收敛点，
     保留上一几何 κ，清除陈旧 Q 历史与 fuse 状态。
  3. `ConstraintLoop::init(..., istep)` 冷/热双路径：暖几何重建 `WeightGrid`/偶极，
     保留 μ、clamp 后 κ 与 `CONSTRAINED` phase；首收敛点 rebind（absolute/delta
     两模式）；delta 反推 `Q_ref = Q_obs - slope*mu_prev` 并重建 target。
  4. 暖几何 `dipole_ref_valid_=false`，能量分支守卫跳过并每冷几何提示一次；
     esolver 传入 `istep`。
  5. v2 `fixed_mu` 产品模式：全 fixed 列表每帧一次 SCF，优先级高于暖启动与 env；
     最终输出 `FIXED_MU (mu fixed by the v2 target file; targets are labels, not enforced)`；
     env 旧字符串逐字节保留。
- **提交**：`a52e1fe2f`（INPUT/schema）、`68ca41094`（MuSolver rebind/slope）、
  `1869beb40`（冷/暖 init + istep）、`10278cae3`（delta Q_ref 反推）、
  `548c8017f`（fixed_mu v2）、`e2a591316`（暖启动 INNER 状态清理 + 日志区分）。
- **单元验证**：`ctest -j 32 -R constraint` **12/12 PASS**，45.71 s；
  `MODULE_ESTATE_constraint_loop` 35 个用例全过；`abacus_basic_para` 构建成功。
  全量 `cmake --build build` 仍被既有无关测试目标阻断（charge test/mixing/extra 链接、
  `InfoNonlocal` 类型缺失）。
- **absolute 冷/热对比**（h2o_dimer，0.001 e，CG，`scf_nmax 100`，np8）：
  warm 第 2 帧 46 iter / `q=9.993850881` / `mu=-0.002530262458 Ry` / 176 s；
  cold 77 iter / `q=9.993852985` / `mu=-0.002533935749 Ry` / 204 s。
  迭代减少 **40.3%**、墙钟减少 **13.7%**，q 差 `2.1e-6 e`、μ 差 **0.145%**；
  **计划判据 `warm <= cold/3` 未达到**（46 > 25.67），原因是几何变化后最优 μ
  移动，warm 仍需 2 个外层步（cold 3 个），首个约束 SCF 本身约 20 步。
- **delta 冒烟**：暖日志出现 `Q_ref re-derived`；target 从 `9.993852052` 更新为
  `9.993386406`，carried μ 不变，首约束收敛点 residual 0；总墙钟 157 s。
- **fixed_mu 冒烟**：`fixed_mu = ∓0.002533935749 Ry`（来源：cold 收敛 μ）；
  两帧分别 30/19 个 SCF 迭代，`FIXED_MU`；第 2 帧 Q 与 cold 同 μ 值差 `4.66e-7 e`
  （判据 1e-2），总墙钟 102 s。fixed audit 仍复用 `outer step 1` 标签，实际无外层迭代。
- **100 步失败诊断**（按要求不提高上限）：
  - 0.01 e / BFGS 第 2 帧：warm 末 res `-1.1128e-2 e`、cold `9.6146e-2 e`，均 RUNNING；
    drho 呈锯齿（warm 40:6.45e-8 → 50:9.78e-3 → 100:2.73e-4；
    cold 80:1.40e-7 → 90:1.89e-2 → 100:2.14e-3）。
  - 0.05 e / BFGS 首帧：GE100 drho `1.5735e-2`，末 res `-2.1086e-2 e`，未收敛。
  - 结论：瓶颈是每次 μ 更新后的约束相 SCF 重建（两层循环签名），不是热启动接线。
- **Bug/fix list**：
  1. v2 fixed 分支初版漏 `targets_.resize(specs_.size())`，fixed 帧审计/输出会越界
     segfault；已在 `548c8017f` 修复。
  2. 暖启动复用 INNER 状态：`settle_armed_`/`settle_fail_`/`inner_steps_`/
     `inner_step_this_iter_`/`last_reset_iter_` 属于上一几何，若不清理会让新几何首个
     SCF 被旧 settle 结论误判并记录伪 bounce。`warm_reinit()` 已清零；
     新增 `WarmStartClearsInnerSettleState`，移除清理时稳定失败（`inner_steps=2`、
     `settle_failures=1`），恢复后通过（`e2a591316`）。
  3. 暖启动日志原按 `warm_pending_` 分支，absolute 模式不打印 rebind 信息；改为按
     `target_mode` 区分 delta/absolute（同一提交）。
- **文件**：`constraint_io.{h,cpp}`、`mu_solver.{h,cpp}`、`constraint_loop.{h,cpp}`、
  `input_parameter.h`、`read_input_item_other.cpp`、esolver init 调用点、
  `test/constraint_{io,mu_solver,loop}_test.cpp`；
  `docs/superpowers/specs/2026-10-20-m2-warmstart-fixedmu-test.md`（新建）。
- **下一步**：M2 关闭；开 M3 计划（设计 §5.2/§5.3 信赖域/自适应 SCF），
  以本轮 drho 锯齿与 SCF 重建成本为目标；warm-start 状态持久化作为 M3/M4 基础。

## 2026-10-20 (17): M3 信赖域 + 渐进 SCF + 鲁棒性实现与验证

- **完成内容（plan `2026-10-20-m3-trustregion-progressive-robustness.md` Task 1-6）**：
  1. INPUT/Config：`constraint_trust_region`、`constraint_progressive_scf`、
     `constraint_mag_anchor`、`constraint_mag_tol`；`constraint_branch_tol=-1`
     auto（spin 非 fixed -> 1e-3 Ry，charge/全 fixed -> 0）；
     `mag_anchor` 需要 trust、正 tol、nspin=2 的互斥守卫。
  2. `MuSolver`：独立 trust-region/Broyden/reject 路径；旧分量 secant 原样保留；
     ρ=实际/预测最大残差下降，好步半径×2、坏步×0.5 并回退 μ；reduced active set
     + 部分主元求解；奇异 J 回退对角 secant；连续 20 次拒绝永久回退旧路径；
     `rebind()` 重置 J/pending/radius。
  3. `ConstraintLoop`：trust 参数映射、`consume_trust_rollback()`、
     审计行 opt-in 追加 `trust_radius/trust_rej`；PW/LCAO 在回退后 `mix_reset()`。
  4. C3：`scf_threshold(strict)` 在 OUTER 探针期返回 `max(1e-5,100*strict)`；
     残差 `<10*constraint_thr` 时冻结 μ、强制严格 final SCF；REFERENCE/INNER/
     fixed/warm probe 保持严格；μ 实际变化后重新进入探针期。
  5. E1：REFERENCE 与暖几何首收敛记录 TMAG，约束相超过 `mag_tol` 时
     `MuSolver::reject()` 回退重走；E3：UNREACHABLE 文案改为 protocol cap。
  6. 测试：mu_solver 16 例、constraint_loop 43 例；新增 C2/C3/E1 专项用例。
- **提交**：`07bafb861`（INPUT/Config 管道）、`6a8919c71`（MuSolver + Loop +
  esolver 接线 + 测试）；测试报告见 `2026-10-20-m3-trustregion-test.md`。
- **单元验证**：`ctest -j 16 -R constraint` **12/12 PASS**，47.73 s；
  `abacus_basic_para` 构建成功。
- **C2 根因修复（集成中发现）**：首版坏 rho 拒绝后沿用旧 J 重走，若原步长小于
  trust radius，会重复完全相同的 μ；0.001 e 用例在 SCF 58/59/60/61 连续拒绝 4 次，
  帧 1 到 100 步仍 RUNNING。修正为“拒绝的 trial 仍是已收敛观测，先更新
  Broyden/对角模型再重走”，并加响应符号守卫；新增
  `BadRhoUpdatesModelInsteadOfRepeatingTheStep`。修复后同一用例只拒绝 1 次。
- **集成结果（h2o_dimer LCAO，np8，scf_nmax=100）**：
  - C2 0.001 e：帧迭代 75/46、154 s、两帧 CONVERGED（M2 基线 88/46、176 s）；
    帧 1 减少 13 步（-14.8%），总墙钟 -12.5%。
  - C3 0.001 e：帧迭代 92/46、165 s、两帧 CONVERGED；探针阈值 1e-5 与严格
    1e-7 只差两个数量级，帧 1 多 4 步。**C3 单独无迭代收益**，按实测记录。
  - C2 0.01 e：帧迭代 84/100、212 s；帧 1 CONVERGED，帧 2 RUNNING
    （末 drho 2.4034e-4、末 res +3.265e-4 e）。M2 基线为 97/100、230 s、
    末 res -1.1128e-2 e，C2 把末 residual 改善约 34 倍。
  - C2+C3 0.01 e：帧迭代 78/100、201 s；帧 2 末 drho 3.7018e-5、末 res
    +3.263e-4 e，仍差 target 1e-4。按要求未提高 scf_nmax。
- **Bug/fix list**：
  1. C2 坏步重复重走（见上），`6a8919c71` 修复。
  2. C3 对 `scf_thr=1e-7` 的收敛尾部收益有限；不关闭开关，但在报告中明确记录
     “本用例无收益”，避免把墙钟波动当算法收益。
  3. 0.01 e 帧 2 的最后一次 μ 更新发生在 iter 96，仅余 4 步 SCF；瓶颈转为外层
     调度/预算，留待 M4 ALM 处理。
- **文件**：`mu_solver.{h,cpp}`、`constraint_loop.{h,cpp}`、
  `esolver_ks.cpp`、`esolver_ks_pw.cpp`、`esolver_ks_lcao.cpp`、
  `test/constraint_{mu_solver,loop}_test.cpp`、
  `docs/superpowers/specs/2026-10-20-m3-trustregion-test.md`（新建）。
- **下一步**：M3 关闭；M4 按设计 §5.1/5.4 的 ALM/外层调度推进，目标是在不提高
  `scf_nmax` 的前提下给最后一次 μ 更新留足完整 SCF 预算，并继续使用 C2 的
  Broyden 模型与 warm-start 状态。

## 2026-10-21 (18): M4 ALM + 调度包实现与验证

- **完成内容（plan `2026-10-21-m4-alm-scheduling.md` Task 1-8）**：
  1. INPUT/Config：`constraint_mu_schedule=alm`、`constraint_alm_k`，
     以及调度包参数 `constraint_trust_carry_jacobian`、
     `constraint_budget_freeze`、`constraint_warm_start_running`。
  2. `AlmController`：`arm`（k=kappa/|chi|，clamp）、`mu_eff`、
     `energy_correction`、`update`、`damping`、`fuse_component`。
  3. `ConstraintLoop`：冷探针 -> arm -> Newton μ0 -> fixed-mu settle ->
     adjudicate -> 必要时罚势；暖几何二段割线；`mu_eff_` 统一注入/力/能量口径。
  4. 调度包 A/B：J 跨几何携带、残差自适应探针、预算冻结、
     RUNNING 帧暖启动、μ 移动时 `mix_reset()`。
- **本轮稳定性修复（集成中发现，均为实测驱动）**：
  1. **差分探针**：互补电荷片段的均匀探针是常数势平移，`dQ≈0`；改为零和
     模式 `+1, -1/(n-1)`。R1 的 `chi` 从退化值恢复到 -0.58。
  2. **滞后反馈增益**：单层每 SCF 迭代反馈密度滞后一拍；`K=k|chi|=7.5` 的
     模长 0.94，100 步内不收敛。自动增益改为 0.5，并加 `alpha=1/(1+K)` 阻尼。
     旧增益的失败签名：R1 帧 2 drho 0.1945 -> 1.033 -> 0.3339，k 被 dampen 到
     0.1 仍 RUNNING。
  3. **两阶段罚势**：探针/暖启后先跑 fixed-mu settle；残差仍超阈值才开罚势；
     罚势在 `max(10*thr,1e-8)` 以下退出，避免追逐密度噪声。
  4. **暖启动二段割线**：携带斜率可过期（R2 帧 2：0.58 vs 1.49），改为有帽
     Newton + 本几何二段割线，重新 arm k。
  5. **mixing reset**：每次 μ 移动置 `trust_rollback_pending_`；R2 无 reset 时
     出现 0.25 drho 瞬态。
  6. **冻结尾审计**：`final_report()` 重放 `last_audit_line_`；预算冻结未刷新时
     末审计是上一次 outer step 的旧 residual（0.0111），与冻结判据 3.265e-4
     不一致。冻结路径补 `print_audit(iter)`。
  7. **探针幅度**：0.02 -> 0.005 Ry；探针+settle 必须在 R2 的 100 步内留出
     μ 修正余量，0.005 的 dQ~3e-3 e 仍远高于 SCF 噪声。
  8. **收敛后 μ 标签**：两阶段 settle 可能关掉罚势，最后 `observe()` 的
     `mu_eff_` 是裸 μ；CONVERGED 分支现重算 `mu + k(Q-t)`，否则 final report
     和力核漏掉罚势项。新增 `AlmConvergedLabelIncludesPenaltyTerm`；R3 的 FD
     差从 0.002673 降到 0.001414 eV/e。
- **提交**：计划 `625dfbf10`；Task 1-6 分别 `7e6dc4714`、`c7826049d`、
  `f4a8ed494`、`ab9aae081`、`39fac3739`；本轮稳定性修复、测试和文档按
  Task 粒度追加提交。
- **单元验证**：`ctest -R constraint` **13/13 PASS**，62.92 s；
  `abacus_basic_para` 构建成功。新增 `LaggedPotentialMapRate`、
  `DampingIdentityWhenUnarmed`、`AlmDifferentialProbeMeasuresRelativeResponse`、
  `AlmConvergedLabelIncludesPenaltyTerm`。
- **集成结果（h2o_dimer LCAO，np8，scf_nmax=100，未提高上限）**：

  | 运行 | 帧 SCF | 状态 | `mu_phys` / Ry | 备注 |
  |---|---|---|---|---|
  | R1 0.001 e CG | 68 / 37 | CONVERGED / CONVERGED | -0.00172379 / -0.00253023 | M3 基线 75/46；μ 偏差 0.150% / 0.0127% |
  | R2 0.01 e BFGS | 71 / 97 | CONVERGED / CONVERGED | -0.0172658 / -0.0152072 | M3 帧 2 RUNNING（84/100，res 3.265e-4）；M4 帧 2 res 7.691e-5 |
  | R3 三点 FD | 68 / 71 / 87 | 全部 CONVERGED | -1.64e-8 / -0.0172658 / -0.0346012 | FD 0.471239 eV/e vs -2μ 0.469825，差 0.001414 < 0.02 |
  | R4 spin 0.1 μB | 90 | CONVERGED | -0.0830393 | MAG_ANCHOR 拒绝 0；res 7.430e-5 |
  | R5 outer+包 B | 84 / 96 / 57 | CONVERGED / RUNNING(budget) / CONVERGED | carried 0.03466 / 0.03016 | 帧 2 冻结 residual 3.265e-4；帧 3 RUNNING 暖启 |
  | R6 progressive | 59 / 41 | CONVERGED / CONVERGED | -- | M3 C3 92/46；总 SCF -27.5% |

  R5 帧 2 的 SCF 本身已收敛（drho 7.31e-8，`#SCF IS CONVERGED#`），RUNNING 仅表示
  外层靶值未验证；没有出现 SCF 未收敛的帧。
- **Bug/fix list**：
  1. 均匀探针在互补片段上 `dQ≈0` -> 零和差分探针（含 loop 级解析 mock 回归）。
  2. 单层滞后反馈 K=7.5 不收敛 -> K=0.5 + `alpha=1/(1+K)` 阻尼；测试注释同步
     修正“raw alpha=1 的放大率是每两步 K，不是每步 6.5”。
  3. 旧探针密度上立刻开罚势会 5 倍过冲 -> 两阶段 settle/adjudicate。
  4. 跨几何携带斜率过期 -> 有帽 Newton + 本几何二段割线。
  5. μ 移动后 Broyden 历史跨势外推 -> `mix_reset()`。
  6. 预算冻结尾审计重放旧行 -> 冻结时 `print_audit(iter)`。
  7. R4 scratch INPUT 的 `PP_ORB` 相对路径少一级，首跑报错；修正为
     `../../../PP_ORB`，这不是代码问题。
  8. 两阶段 settle 关罚势后收敛标签是裸 μ -> CONVERGED 分支重算
     `mu + k(Q-t)`；新增 `AlmConvergedLabelIncludesPenaltyTerm`。
- **文件**：`source/source_estate/module_constraint/constraint_alm.{h,cpp}`、
  `constraint_io.h`、`constraint_loop.{h,cpp}`、
  `test/constraint_{alm,io,loop}_test.cpp`；
  `docs/superpowers/plans/2026-10-21-m4-alm-scheduling.md`；
  `docs/superpowers/specs/2026-10-21-m4-alm-test.md`（新建）；
  本日志。
- **Bohrium 移交清单**：
  1. 性质 2 重验（ALM）：LiCl PW 约束力 FD（13 点，FD 腿用重优化协议）+
     LiNiO₂ 电荷/自旋力矩 FD（APNS）；判据 <0.0129 eV/Å、<0.02 eV/e、
     <0.006 eV/μB；参考成本 ~5 元。
  2. 性质 2 补账：E1+E2+信赖域下重跑 APNS 自旋三点，closure 16/19 -> 19/19；
     `constraint_thr 5e-5` 预案保留。
  3. 性质 4 重验（ALM）：LiCl 500 fs 约束 MD（δ=+0.1）测 `<mu_phys>`，
     与静态值对照（5% 判据）；先跑 50 fs 冒烟，再决定 68 元/14 h 全量。
- **下一步**：M4 关闭；进入性质 2/4 的 Bohrium 重验与 M5
  （ALM μ 时序预测 + MD warm-state 持久化）。

## 2026-10-21 (19): M5 偶极约束坐标（saw 优先）

- **完成内容（plan `2026-10-21-m5-dipole-constraint.md` Task 1-6）**：
  1. `ConstraintKind::Dipole` 与 JSON v2 frame/axis/saw_pos/saw_pos_dec/unit
     解析；支持 `unit:"V"` 在 configure 阶段按 cell area 换算到 e*Bohr。
  2. 守卫：dipole 必须是唯一全局约束、禁止 atoms；与 `efield_amp` /
     `dip_cor_flag` 互斥；拒绝 nspin=4；fixed_mu/warm start 禁止自动 saw 平面；
     saw 仅支持 z 对齐正交盒。
  3. `WeightGrid` 新增 saw/molecular 权重源：saw `w=-Lz*saw(x)`、offset
     `Lz*sum Z*saw(x_I)`；molecular `w=-r_axis`、offset `sum Z*R_axis`。
  4. 观测器加离子偏移；力核在 MPI allreduce 后加 `-mu*d(offset)/dR`。
  5. `ConstraintLoop` 支持 dipole 专属几何、自动 saw 平面 reference-first
     解析、ALM/热启动参数兼容、`e*Bohr` 状态单位和最终 frame/deltaV 报告。
- **本轮实测修复**：
  1. **MPI 偏移重复计数（Critical）**：offset 原先在 pool allreduce 前加入，
     np8 下被累加 8 次，审计 Q 与被动 `p_z` 相差 `7*offset`。改为先归约密度
     积分、后加一次 offset；新增 4-rank `DipoleObserveReducesOffsetOnce`。
  2. **M3b 审计口径**：`Tr[W.DM]` 不含 dipole 离子偏移，直接对含 offset 的 Q
     会得到假偏差 21.0188 e。审计前减去 `observable_offset` 后为 1.3663e-6 e。
  3. **MPI 测试依赖**：`test_mpi` 目标补 `constraint_dipole.cpp`，否则干净构建
     会缺失 `DipoleObserver::saw*` 符号。
  4. **100 步预算证据**：0.05 e*Bohr 目标在 ALM 下 iter 77 residual
     1.4739e-4，末段反向振荡，100 步 RUNNING；按纪律未提高 scf_nmax。
     0.01 e*Bohr 目标在 77 步 CONVERGED，residual 2.201e-5。
- **验证**：
  - 首轮 `ctest -R constraint` 13/13 PASS（61.67 s）；
  - 最终 MPI 修复后 `weight_grid_mpi`、`_4np`、`observe` 3/3 PASS；
    最终全量回归在用户要求提交时中止，主程序构建成功。
  - 集成最终验收：h2o dimer，np8，`scf_nmax=100`，显式 saw_pos=0.9，
    delta 0.01 e*Bohr，iter 77 CONVERGED；Q=-6.72088832,
    target=-6.7209103342, res=2.201e-5 e*Bohr；被动 p_z=-6.7208883204；
    deltaV=-2.8602705391 V；TOTAL-FORCE 有限；墙钟 71 s。
- **文件**：`constraint_io.{h,cpp}`、`constraint_dipole.{h,cpp}`、
  `weight_grid.{h,cpp}`、`constraint_observe.cpp`、`constraint_deriv.cpp`、
  `constraint_loop.{h,cpp}`、`esolver_ks_lcao.cpp`；
  `module_constraint/test/{CMakeLists.txt,constraint_io_test.cpp,
  constraint_dipole_test.cpp,weight_grid_test.cpp,constraint_observe_test.cpp,
  constraint_deriv_test.cpp,constraint_loop_test.cpp}`；
  `test_mpi/{CMakeLists.txt,weight_grid_mpi_test.cpp}`；
  `tests/constraint_ct_dimer/m5_dipole/{INPUT,STRU,KPT,constraint_target.json}`；
  plan、`2026-10-21-m5-dipole-test.md`（新建）、设计 §4 与本日志。
- **遗留风险/下一步**：补跑最终全量 constraint 回归；0.05 e*Bohr 单点如仍需
  闭合，优先改 ALM 末段阻尼/初值，不提高 100 步预算；继续覆盖界面场景的
  saw 平面真空区与 warm/fixed 限制。

## 2026-10-26 (S0): 统一分配基线审计

- **完成内容**：按 `2026-10-21-unified-allocation-execution.md` 完成 S0。
  修正对比文档 Becke 公式为
  `mu_IJ=(|r-R_I|-|r-R_J|)/|R_I-R_J|`、显式归一化
  `w_I=p_I/sum_J p_J`，补充等边三中心 `sum p=3/4` 反例；新增
  `ThreeCentrePartitionOfUnity` 与 `DerivativeSumRule`。
- **验证**：`ctest --test-dir build -R '^MODULE_ESTATE_constraint_weight_grid$'`
  14/14 PASS。三中心 `maxdev<1e-12`；未归一化反例 `sum_raw=0.75`；
  导数求和 `max_dsum=8.882e-16`、违约点 0。
- **首轮问题**：原水分子三原子共线，不能实现到三点等距的 `3/4` 反例；改用
  等边三角形构型后通过。该修正只影响测试几何，不改生产权重代码。
- **文件**：`source/source_estate/module_constraint/test/weight_grid_test.cpp`、
  `docs/superpowers/specs/2026-10-21-local-moment-algorithms-comparison.md`、
  `docs/superpowers/specs/2026-10-21-s0-baseline-audit-test.md`（新建）、本日志。
- **下一步**：S1.1 Jacobi 特征分解；随后 S1.2 分配算子与 S1.3 网格观测。

## 2026-10-26 (S1): 统一分配算子核心与网格观测

- **完成内容**：按执行方案完成 S1.1–S1.3。
  1. `alloc_linalg.{h,cpp}`：无 Eigen 的 cyclic Jacobi 对称特征分解、
     R×R 对称逆平方根与秩截断。
  2. `alloc_operator.{h,cpp}`：网格目标轨道正交化，`A_i=Q_i+Qc W_i Qc`、
     `P/Qc/Qi` 应用、条件数审计；空目标集退化为 `diag(w_i)`。
  3. `alloc_observe.{h,cpp}`：逐带投影残差三量分解，输出 `n_T/m_T/n_c/m_c/
     n_tot/m_tot/n_c_grid/cond`；残差范数直接累加保证 `n_c>=0`。
- **验证**：
  - 新目标 `alloc_linalg` 4/4、`alloc_operator` 3/3、`alloc_observe` 2/2 PASS。
  - `max_sum_error=3.109e-15`；`cond=5.615422`；2-target `24^3` 构建
    0.551 ms；`Σn` 与参考相等，`Σm` 差 `2.34e-16`；toys state
    `m_c=(-2.093e-3,-7.297e-4,-5.969e-3)`。
  - `ctest -R constraint` 16/16 PASS（49.45 s）；`abacus_basic_para` 构建/链接
    PASS。
- **设计口径**：S1 网格原型要求 `WeightGrid` 为每原子 singleton 约束映射；
  片段/重叠映射显式拒绝，避免静默使用错误权重。
- **文件**：`module_constraint/alloc_{linalg,operator,observe}.{h,cpp}`；
  `test/alloc_{linalg,operator,observe}_test.cpp`；
  `source_estate/CMakeLists.txt`、`module_constraint/test/CMakeLists.txt`；
  `2026-10-21-s1-allocation-core-test.md`（新建）；本日志。
- **下一步**：S2.1 LCAO 目标轨道/重叠子块与 DMR 对拍；S2.2 默认关闭的
  `constraint_alloc_report` 与 h2o_dimer 三量对照。S2 闸门未过不进入 S3。

## 2026-10-26 (S2): LCAO 只读分配读数与 ALLOC 审计

- **完成内容**：按执行方案完成 S2.1–S2.2。
  1. `alloc_lcao.{h,cpp}`：稠密 `S_T=C^TSC`、秩截断
     `C'=CS_T^{-1/2}`、`n_T/m_T` 投影，以及与逐态求和的对拍接口。
  2. `alloc_lcao_report.{h,cpp}`：生产 `S(R)`/DMR 的 Gamma-only 适配；
     按 `constraint_alloc_target_l` 选取每个原子的 NAO shell，输出
     `n_T/n_c/n/m_T/m_c/m` 与求和审计；多 k、非共线、复数 TR、dipole
     权重显式 skip。
  3. `esolver_ks_lcao.cpp::after_scf` 默认关闭的只读钩子；
     新增 INPUT `constraint_alloc_report=False`、
     `constraint_alloc_target_l=2`。
  4. `WeightGrid::atom_weight()` 暴露物理原子 Becke 权重，供片段/偶极
     约束下仍按原子读取 `n/m`。
- **验证**：
  - `MODULE_ESTATE_constraint_alloc_lcao` 3/3 PASS；
    `ctest -R constraint` 17/17 PASS（51.28 s）；`abacus_basic_para` 构建 PASS。
  - h2o_dimer 非磁单帧：`ntarget=10, cond=1.0579, rank=10`，
    `dsum_n=-1.98e-12`、`dsum_m=0`。
  - 两帧 warm relax 均 CONVERGED，`FINAL_ETOT=-903.9374066604 eV`；
    两帧 `dsum_n` 为 `-2.19e-12/-2.49e-12`，`dsum_m=0`。
  - 自旋 O onsite `delta=0.02/0.1`：总矩达到目标；`m_T` 分别为
    `-0.002963/-0.014765`，与总矩反向、幅值约 15%。两例 100 步内
    RUNNING，按纪律未提高上限。
  - 默认关闭时 `ALLOC` 行数 0，SCF 数值与开启算例一致。
- **文件**：`module_constraint/alloc_lcao.{h,cpp}`、
  `alloc_lcao_report.{h,cpp}`、`test/alloc_lcao_test.cpp`、
  `weight_grid.h`、`esolver_ks_lcao.cpp`、`input_parameter.h`、
  `read_input_item_other.cpp`、两个 `CMakeLists.txt`、
  `2026-10-26-s2-lcao-alloc-report-test.md`（新建）、执行方案、本日志。
- **关键结论**：现有 onsite 约束约束的是原子总自旋矩，不能把其目标值
  当作 `m_T`；S3 必须直接约束 S2 的 `d` 子空间投影矩。
- **下一步**：S3.1 `ΔH` 注入与 ALM；S3.2 冻结力与 FD 验收。

## 2026-10-26 (S3 基础层): 统一分配约束核

- **完成内容**：
  1. `alloc_constraint.{h,cpp}`：稠密低秩核
     `K_i=W_i-PS^{-1}W_i-W_iS^{-1}P+PS^{-1}W_iS^{-1}P+Q_i`，
     用 `PS^{-1}=SBB^T` 避免显式逆矩阵；含 `sum_i K_i=S` 与零乘子测试。
  2. `alloc_lcao_report.{h,cpp}`：抽出生产级
     `build_lcao_target_from_container` 与
     `observe_lcao_target_from_container`，S2 报告和 S3 共用同一目标空间。
  3. `alloc_constraint_lcao.{h,cpp}`：由 Gamma-only `S(R)`、权重场和
     Hamiltonian 布局预计算每个约束的 `K_i` HContainer，并按 DMR 投影
     `m_T`；尚未接 Hamiltonian operator 与 `ConstraintLoop`。
- **验证**：`abacus_basic_para` 构建/链接 PASS；
  `MODULE_ESTATE_constraint_alloc_constraint` 1/1 PASS（内部 3 项）、
  `MODULE_ESTATE_constraint_alloc_lcao` 1/1 PASS；`git diff --check` PASS。
- **文件**：`alloc_constraint.{h,cpp}`、`alloc_constraint_lcao.{h,cpp}`、
  `alloc_lcao_report.{h,cpp}`、`test/alloc_constraint_test.cpp`、
  `source_estate/CMakeLists.txt`、`module_constraint/test/CMakeLists.txt`、
  `2026-10-26-s3-allocation-constraint-test.md`（新建）、本日志。
- **下一步**：新增 LCAO 分配算子与 INPUT 开关，接入 `ConstraintLoop` 的
  `m_T` 观测/ALM 和互补密度冻结力，再执行 S3 闸门测试。

## 2026-10-26 (S3 集成): 分配约束算子、ALM 与冻结力验收

- **完成内容**：
  1. 新增 `AllocConstraintLcaoOperator`，在 Gamma-only `HamiltLCAO`
     构造函数中注册 `Σ_i μ_i sign_{i,σ} K_i`；multi-k/复数 TR 在配置期
     拒绝，避免静默退回网格势。
  2. 新增 `constraint_alloc_switch`，并完成 Gamma-only、共线
     `nspin=1/2`、非 dipole 的配置期守卫。
  3. `ConstraintLoop::observe_allocation()` 改为读取完整分配量
     `n_i=Tr[(D_up+D_dn)K_i]`、`m_i=Tr[(D_up-D_dn)K_i]`；`n_T/m_T` 仅作
     诊断，不再驱动 ALM。
  4. 冻结力在 `ESolver_KS_LCAO::cal_force()` 中构造
     `Q_c D Q_c` 并交给现有权重导数核；allocation 模式下旧 M3b 审计
     显式打印 `SKIPPED`。
  5. 自旋状态行与 ALM 增益单位改为 `mu_B`、`Ry/mu_B`。
- **验证**：
  - `abacus_basic_para` 构建/链接 PASS；`ctest -R constraint` 18/18 PASS
    （51.50 s）；`git diff --check` PASS。
  - 0.01 μB 单帧第 63 步 CONVERGED，末残差 `5.3605e-7`，μ
    `-0.01221724227 Ry`。
  - 两帧 relax 均 CONVERGED；帧 2 残差 `1.7711e-11`，末能量
    `-466.4054020750246 eV`。
  - 位置 FD：`F_FD=-1.1990159004 eV/A` vs 解析
    `-1.2069823210 eV/A`，差 `0.0079664206 <0.0129`。
  - 目标 FD：`dE*/dt=0.1662241087 eV/μB` vs `-μ=0.1662240491`，差
    `5.96e-8 <0.02`。
  - 三自旋约束全原子求和（细网格 `60/240`）：
    `|ΣQ-M_tot|=8.33e-10 <1e-8`；粗网格差 `2.18e-8`，为 `W_i` 求积误差。
  - Becke 对照：μ `-0.0082825615 Ry`、k `0.4141280767 Ry/μB`；
    allocation 的 μ/k 分别约 1.47 倍；耗时 42.1 s vs 40.4 s。
- **文件**：
  `source_esolver/esolver_ks_lcao.cpp`、
  `module_constraint/alloc_constraint_lcao.{h,cpp}`、
  `module_constraint/constraint_{io.h,loop.h,loop.cpp}`、
  `module_operator_lcao/alloc_constraint_lcao_operator.{h,cpp}`、
  `module_operator_lcao/operator_lcao.cpp`、`source_lcao/hamilt_lcao.cpp`、
  `source_hamilt/operator.h`、`input_parameter.h`、
  `read_input_item_other.cpp`、三个 `CMakeLists.txt`、
  `2026-10-26-s3-allocation-constraint-test.md`、
  `2026-10-26-s3-allocation-integration-test.md`（新建）、执行方案、本日志。
- **Bug/fix list**：
  1. 分配算子误注册在 multi-k 分支 -> 移到 Gamma-only 主链。
  2. ALM 误读 `n_T/m_T` -> 改为完整分配迹 `Tr(K_i DMR)`。
  3. 冻结力缺互补密度接线 -> `cal_force()` 生成 `Q_c D Q_c` 后注入。
  4. 自旋单位混用 `e`/`Ry/e` -> 状态与增益改为 `mu_B`/`Ry/mu_B`。
  5. 固定 μ FD 的 `constraint_branch_tol=1e-3` 会拒绝运行 -> FD INPUT 显式
     设 0，并在文档记录协议。
  6. 全原子求和粗网格超差 -> 细网格复核为求积误差，不是 `ΣK_i=S` 失败。
- **下一步**：
  1. 进入 S4.1：实现完整 `∂Q̂`，与 S3 冻结力比较，目标 `<0.005 eV/A`。
  2. S4.2 做应力 FD（相对 `<5%`）；S4.3 补非共线通道。
  3. 后续求和审计固定细网格或改进 `W_i` 矩阵积分口径，避免粗网格误判。

## 2026-10-26 (S4.1): 完整目标轨道导数与约束力

- **完成内容**：
  1. `alloc_constraint.{h,cpp}` 新增固定 `W_i` 下的 `K_i(S)` 反向模式
     伴随：`Tr(D∂K_i)=<E_i,∂S>`。`S_T^{-1/2}` 的导数用 `R×R` 谱分解
     Fréchet 公式，目标空间仍走同一秩截断规则。
  2. `AllocConstraintLcao` 缓存 `S_dense_/W_dense_`，新增
     `s_derivative_force_density()`；按约束通道组合
     `read_up D_up + read_dn D_dn`，返回 `E=Σμ_iE_i`。
  3. `cal_alloc_constraint_dS_force()` 把 `E` 填成与 DMR 同布局的
     HContainer，复用 `hamilt::Overlap::cal_force_stress()` 得到
     `-Tr(E∂S)`；S3 的 `Q_cDQ_c∂W` 冻结力保持不变，避免重复计数。
  4. `FORCE_STRESS` 在 allocation 模式把该项累加进 `forcecon`。
- **验证**：
  - 新增 `SAdjointMatchesKernelFiniteDifference`：`K_i(S±δS)` 中心差分
    与伴随收缩一致（阈值 `2e-7`）。
  - `abacus_basic_para` 构建/链接 PASS；`ctest -R constraint` 18/18
    PASS（52.48 s）；`git diff --check` PASS。
  - 固定 `μ=-0.01221724241 Ry` 三点位置 FD：
    `F_FD=-1.1990158728 eV/A`，S4 解析 `-1.2071200771 eV/A`，
    差 `8.104e-3 < 0.0129 eV/A` PASS。
  - S3 解析 O-z `-1.2069823210 eV/A`；S4 与其最大分量差
    `1.378e-4 < 0.005 eV/A` PASS。
  - 固定 μ JSON v2 的 plus/minus 总能与 S3 记录差 `<5e-11 eV`，
    证明本轮只改力路径。
- **Bug/fix list**：
  1. 首次位置 FD 误用 ALM 重跑，几何变化后 μ 漂移，FD 数据无效；
     改用 JSON v2 `fixed_mu` 后通过。
  2. `s_derivative_force_density` 若使用注入符号与观测符号不同会错配；
     当前 charge/spin 工厂的两组符号一致，代码按注入符号组合并在头文件
     明确该前提，S4.3 非共线时需改为显式通道表。
  3. 伴随目标空间必须保留 `target.orbital` 选择形式；已在入口加守卫，
     防止显式 C 构建时静默产生错误 `∂S`。
- **文件**：
  `source_estate/module_constraint/alloc_constraint.{h,cpp}`、
  `alloc_constraint_lcao.{h,cpp}`、`test/alloc_constraint_test.cpp`、
  `source_lcao/module_operator_lcao/alloc_constraint_lcao_operator.{h,cpp}`、
  `source_lcao/FORCE_STRESS.cpp`、
  `2026-10-26-s4-full-derivative-test.md`（新建）、执行方案、本日志。
- **下一步**：
  1. S4.2：实现 eq. (6.5) 应力，复用 `E_i`/overlap 应力核，做三档应变 FD
     与张量对称性检查（相对 `<5%`）。
  2. S4.3：补非共线 `λ_i·σ` 与无 SOC 整体自旋旋转不变性。
  3. S4 全闸门通过后再进入 S5 PW 平价。

## 2026-10-26 (S4.2): 统一分配约束应力

- **完成内容**：
  1. 修复周期镜像下的原子对方向：`w_becke_adjusted_deriv()` 显式接收
     `pair_dir=(R_I-R_K)/dRR`，不再从网格最近的 `drR/eR` 重建；新增
     `w_becke_adjusted_strain_deriv()`，直接传播 `drR e_a e_b` 与
     `dRR q_a q_b`。
  2. `WeightGrid` 新增 `dwe_[alpha][(a*3+b)*nrxx+ir]` 应变导数缓存和
     `weight_strain_derivative()`；片段约束按原子归属累加。
  3. `constraint_stress()` 实现权重应变项、通道/自旋组合、体积 Jacobian
     `-mu Q delta_ab`、MPI pool 归约与张量对称化；dipole 权重显式拒绝。
  4. `ConstraintLoop::compute_stress()` 复用 S3 的互补密度
     `Q_c D Q_c`；`FORCE_STRESS` 加 `stresscon`、allocation `dS` 应力核和
     `CONSTRAINT STRESS` 输出；esolver 在只算应力时也构造互补密度。
  5. `alloc_constraint_lcao_operator` 抽出共享 `fill_alloc_energy_dm()`，
     新增 `cal_alloc_constraint_dS_stress()`，与力共用 S4.1 伴随 `E`。
- **验证**：
  - `MODULE_ESTATE_constraint_weight_grid` 16/16 PASS；新增跨镜像
    位置/应变导数回归 PASS。
  - `MODULE_ESTATE_constraint_deriv` PASS；网格观测 `Q=int rho w dV` 的
    应变 FD 对 `constraint_stress()` 在 `2e-8` 内一致。
  - 完整 constraint 回归 19/19 PASS；`abacus_basic_para` 构建 PASS；
    `git diff --check` PASS。
  - 集成 H2O，固定 `mu=-0.01221724241 Ry`，`eps=1e-4/5e-4/1e-3` 总应力
    FD 相对误差为 `1.278%/8.664%/31.240%`；无约束同构型基线为
    `1.255%/8.440%/30.871%`。三档所有 SCF 均收敛，`scf_nmax=100`。
  - `CONSTRAINT STRESS` 非对角差 `<=1e-10 kbar`；固定-mu 六次扰动中
    `q` 变化 `1e-6~1.3e-5`，`mu` 未漂移。
- **Bug/fix list**：
  1. 旧位置导数从 `drR/eR` 重建原子对向量，跨镜像点错误；改为显式
     `pair_dir` 后位置/应变两条路径同时修复。
  2. 只算 `cal_stress` 时 allocation 互补密度原先不会构造；条件改为
     `cal_force || cal_stress`。
  3. 新跨镜像应变测试首版在固定盒中缩放坐标，未一致变换周期镜像；改为
     应变晶格 + 固定分数坐标后通过。这是测试构造错误，不是生产核错误。
  4. `5e-4/1e-3` 大应变未过 `<5%`：无约束基线同样失败且误差近乎重合，
     判为 LCAO 总能/基组有限应变非线性；按纪律保留未过状态并记录。
- **文件**：
  `source_base/module_grid/{partition.h,partition.cpp,test/test_partition.cpp}`、
  `source_estate/module_constraint/{weight_grid.h,weight_grid.cpp,
  constraint_deriv.h,constraint_deriv.cpp,constraint_loop.h,
  constraint_loop.cpp,test/weight_grid_test.cpp,
  test/constraint_deriv_test.cpp}`、
  `source_lcao/{FORCE_STRESS.cpp,
  module_operator_lcao/alloc_constraint_lcao_operator.h,
  module_operator_lcao/alloc_constraint_lcao_operator.cpp}`、
  `source_esolver/esolver_ks_lcao.cpp`、
  `2026-10-26-s4-stress-test.md`（新建）、执行方案、本日志。
- **下一步**：
  1. 提交 S4.2。
  2. S4.3：非共线 `lambda_i.sigma`，覆盖观测、能量注入、力/应力与无 SOC
     整体自旋旋转不变性。
  3. S4 闸门复核时始终并列无约束基线；若需解决大应变 `<5%`，先改 LCAO
     总能应变参考质量，不在约束核中做经验补偿。

## 2026-10-26 (S4.3 core): 非共线分配三分量核心

- **完成内容**：
  1. 新增 `alloc_spin.{h,cpp}`：标量 `K_i` 到
     `K_i tensor (lambda_i.sigma)` 的 spinor 展开、Pauli 分量读数、
     直接 spinor 求迹交叉校验。
  2. `build_alloc_spin_s_adjoint()` 把三分量约束能
     `sum_i lambda_i . m_i` 的 overlap 导数逐分量归约到 S4.1 标量伴随。
  3. 新增 `MODULE_ESTATE_constraint_alloc_spin`，覆盖 Pauli/spinor 读数一致、
     无 SOC 整体旋转和 `dS` 伴随 FD。
- **验证**：
  - `SpinorAndPauliReadoutsAgree`：最大读数差 `1.776e-15`。
  - `NoSocGlobalSpinRotationInvariant`：三分量矩最大差 `4.441e-16`，
    总能量差 `0.000e+00 Ry`。
  - `SAdjointMatchesSpinFiniteDifference`：解析 `-6.154833622048`，FD
    `-6.154833619654`，差 `2.395e-09`。
  - 相关既有回归 7/7 PASS；`git diff --check` PASS。
- **边界/未完成**：
  - 尚未接 LCAO `nspin=4`。当前输入层禁止 `nspin=4 + gamma_only=1`，
    allocation target/kernel build 只接受 Gamma-only 实 `HContainer`；
    `AllocConstraintLcaoOperator<complex,complex>` 仍是 no-op。
  - `ConstraintLoop`/ALM 仍是每约束标量 multiplier；向量 residual、
    收敛与审计规则未定义。
  - 因此 SCF 级旋转不变性和位置 FD 仍未完成，S4 闸门不能提前关闭。
- **文件**：
  `source_estate/module_constraint/{alloc_spin.h,alloc_spin.cpp,
  test/alloc_spin_test.cpp}`、`source_estate/CMakeLists.txt`、
  `module_constraint/test/CMakeLists.txt`、
  `2026-10-26-s4-noncollinear-test.md`（新建）、执行方案、本日志。
- **下一步**：
  1. LCAO `nspin=4` 单 k/Gamma 生产闭环：spinor `S(R)` 标量提取、
     `Gint_vl_nspin4` 权重、complex kernel 注入、DMK 读数。
  2. 固定三分量 `lambda` 做 SCF 能量旋转与位置 FD；通过后再设计向量
     multiplier 的外部循环。
  3. 生产接线完成前保持 `constraint_alloc_switch` 对 `nspin=4` 的显式拒绝，
     避免静默走空算符。

## 2026-10-26 (S4.3 production): LCAO 非共线固定向量分配闭环

- **完成内容**：
  1. 新增 `alloc_spin_lcao.{h,cpp}`：从 spinor `S(R)` 提取标量 overlap，
     用 Gint 标量权重构建 `W_i/K_i`，再展开为
     `K_i tensor (lambda_i.sigma)` 或 `K_i tensor I` 的 complex kernel。
  2. `AllocSpinConstraintLcao` 从 `nspin=4` Pauli DMR 读取
     `rho0/rho_x/rho_y/rho_z`，复用 `observe_alloc_spin_moments()` 得到
     三分量约束观测量；Pauli 槽位与 kernel 局部映射全部改用
     `get_indexes_row/col`，支持 2D block-cyclic 的非零 spinor 起始偏移。
  3. `ConstraintLoop` 增加向量 multiplier/target/observable 工作区，
     非共线审计能量为 `sum_i lambda_i.(q_i-t_i)`；固定向量模式不做自适应
     外循环，config 层继续拒绝自适应向量调度。
  4. `AllocConstraintLcaoOperator<complex,complex>` 和 `HamiltLCAO` 的
     complex 算子链接 allocation kernel；`before_scf` 要求
     `nspin=4` 单 Γ、无 SOC、所有约束 `fixed_mu`。未设 `noncolin=1` 时只允许
     z 分量，横向 x/y 约束显式拒绝，避免注入横向核但关闭 x/y 势通道。
- **验证**：
  - 构建 `MODULE_ESTATE_constraint_alloc_spin abacus_basic_para` PASS；
    `ctest -R constraint` 19/19 PASS（82.73 s）。
  - H2O、`nspin=4`、`noncolin=1`、单 Γ、`fixed_mu=0.1`、
    `scf_thr=1e-8`、MPI 2 进程：z 方向 38 步 CONVERGED，
    `q_z=-0.1799185831`，`e_con=-0.06799185831 Ry`，
    `E_KohnSham=-34.2888147117 Ry`，`FINAL_ETOT=-467.448334436218 eV`。
  - x 方向同一构型：`q_x=-0.179919`，`E_KohnSham=-34.2888147104 Ry`，
    z/x 差 `1.3e-9 Ry <1e-6 Ry`。x 在 100 步内密度残差约 `4e-6`，
    出现混合极限环，故未标记 SCF CONVERGED。
  - MPI 1/2 的 10 步成对运行逐迭代 `E_KohnSham` 最大差 `1e-10 Ry`，
    `q` 完全相同；布局映射修复有效。
  - 早期 x/z 约 `0.093 eV` 差异归因于遗漏 `noncolin=1`：默认
    `domag_z=true` 关闭 x/y 势响应；补上后旋转能量闭合。
- **Bug/fix list**：
  1. Pauli DMR 和 kernel 旧实现把本地矩阵索引直接除以 2，假设块从
     spinor 0 对齐；改为通过 `Parallel_Orbitals` 的全局索引映射。
  2. `nspin=4, noncolin=0` 下横向约束会静默丢失 x/y 势响应；增加
     before_scf 守卫。
  3. z/x 早期冒烟使用错误输入组合；本轮把输入 `noncolin=1` 作为非共线
     旋转测试的强制设置并记录。
- **文件**：
  `source_estate/module_constraint/{alloc_spin_lcao.h,alloc_spin_lcao.cpp,
  constraint_io.h,constraint_io.cpp,constraint_loop.h,constraint_loop.cpp}`、
  `source_estate/CMakeLists.txt`、
  `source_lcao/module_operator_lcao/alloc_constraint_lcao_operator.cpp`、
  `source_lcao/hamilt_lcao.cpp`、`source_esolver/esolver_ks_lcao.cpp`、
  `2026-10-26-s4-noncollinear-production.md`（新建）、执行方案、本日志。
- **下一步**：
  1. 接 complex `TR` 的 allocation 位置导数力，完成 S4.3 位置 FD 验收。
  2. 增加 Pauli/kernel adapter 单元测试与 spin-off-diagonal overlap 测试。
  3. 调整非共线磁密度混合，消除 x 取向的 SCF 密度极限环。
  4. 自适应向量 multiplier/ALM 仍留给后续阶段；当前生产闭环只承诺固定
     `fixed_mu`。

## 2026-10-26 (S4.3 force): 非共线分配位置力闭环

- **完成内容**：
  1. `AllocSpinConstraintLcao::complement_densities()` 现在按每个周期块
     `C_R=Q_c D_R Q_c^T` 构造互补密度，并在传入 Gint 前取对称部分；
     同时调用 `Gint_fvl` 计算固定权重场下 W 权重的基函数 Pulay 力。
  2. 修正 S4.1 `dS` 力符号：overlap 核返回 `+Tr(E dS/dR)`，约束能进入
     总力的贡献必须为 `force -= force_s`。
  3. Pulay 力在全部约束累加后做一次 `Parallel_Reduce::reduce_pool`；
     通过 `ConstraintLoop::set_allocation_spin_pulay_force()` 并入
     `forcecon`，保证在 `TOTAL-FORCE` 打印和后续弛豫之前生效。
  4. 清理 `alloc_dbg_*`/`alloc_debug_*` dump 与 `ALLOC_DIAG_*` 临时输出。
- **验证**：
  - H2O、`nspin=4`、`noncolin=1`、单 Γ、`fixed_mu=[0,0,0.1]`、MPI 2：
    `F_FD(O-z)=-1.4171907516 eV/A`，解析 `-1.4205728783 eV/A`，
    差 `0.0033821267 < 0.0129 eV/A` PASS。
  - 固定 D 分解：`dS=-0.00209137`、`grid=+0.00027509`、
    `Pulay=-0.00331023 Ry/Bohr`；`grid+Pulay` 对 W-only
    `-0.00303502` 一致。
  - 总能仍为 `-467.1747301069827 eV`，与力修正前逐位一致。
  - `abacus_basic_para` 构建 PASS；完整 `ctest -R constraint`
    19/19 PASS（95.89 s）；`git diff --check` PASS。
- **Bug/fix list**：
  1. `dS` 力符号与 ABACUS overlap 核口径相反；改为减号。
  2. W 权重缺基函数 Pulay 项；补 Gint `phi_dot_dphi` 半项。
  3. Pulay 局域贡献未做 MPI pool 归约；补齐后 rank-local 伪总量消失。
  4. 单周期 `Q_c D_R Q_c^T` 可含反对称部分；Gint Hermitian 2 倍收缩前
     显式对称化。
  5. Pulay 力最初在 `getForceStress()` 返回后才加入，未进入打印总力；
     改为在 `forcecon` 汇总阶段加入。
- **文件**：
  `source_esolver/esolver_ks_lcao.cpp`、
  `source_estate/module_constraint/{alloc_spin_lcao.h,
  alloc_spin_lcao.cpp,constraint_loop.h,constraint_loop.cpp}`、
  `source_lcao/module_operator_lcao/alloc_constraint_lcao_operator.cpp`、
  `2026-10-26-s4-noncollinear-force.md`（新建）、
  `2026-10-26-s4-noncollinear-production.md`、执行方案、本日志。
- **下一步**：
  1. 补非共线约束应力的 Pulay 对应项并做应变 FD。
  2. 增加 Pauli/kernel adapter 回归（block 原点、spin-off-diagonal）。
  3. 单独处理 x 取向 `scf_thr=1e-8` 的磁密度混合极限环。
  4. 评估自适应向量 multiplier/ALM，仍不纳入当前固定 `fixed_mu` 闸门。

## 2026-10-26 (S5 core): PW allocation backend and periodic Hirshfeld

- **完成内容**：
  1. 新增 `alloc_pw.{h,cpp}`：`PwTargetSpace`、projector overlap
     `ST=<alpha|alpha>` 与 `ST^{-1/2}` 正交化、`becp` 读数、完整目标集
     电荷/磁矩求和，以及设计 §5.2 的 `apply_pw_alloc_delta_h()` 低秩修正。
  2. projector tabulation 的 overlap/becp helper 使用
     `Parallel_Reduce::reduce_pool`，新增 2/4 rank 的切片一致性测试。
  3. 新增 `WeightType::HirshfeldPeriodic`：周期高斯 promolecule 参考密度、
     倒格矢界生成的镜像表、C2 compact window、显式余量通道
     `q_rem=qfloor*(1-smoothstep5(denom/qfloor))`，以及商法则位置导数。
  4. 输入层接受 `constraint_weight_type=hirshfeld|hirshfeld_periodic`；
     `ConstraintLoop::build_geometry()` 选择 Hirshfeld 后端。未知类型仍拒绝。
  5. Hirshfeld 应变导数尚未实现；应力入口显式拒绝，避免静默报零。
- **验证**：
  - `MODULE_ESTATE_constraint_alloc_pw` 4/4 PASS：
    `max_dnT=3.553e-14`、`max_dmT=1.066e-14`、`dsum=0`、
    `apply max_diff=2.082e-17`。
  - `MODULE_ESTATE_constraint_alloc_pw_mpi{,_2np,_4np}` 3/3 PASS；
    `ST`/`becp` 与全局参考差 `<1e-12`。
  - Hirshfeld partition `maxdev=2.220e-16`，位置 FD `max_abs=1.000e-11`，
    跨边界 FD `max_abs=6.972e-08`（1393 点）。
  - `abacus_basic_para` 构建 PASS；完整 `ctest -R constraint`
    23/23 PASS（101.91 s）；`git diff --check` PASS。
- **Bug/fix list**：
  1. 本轮未发现生产数值 bug。
  2. MPI 新测试首版直接访问 `PARAM.input`，因 `Parameter::input` 为私有而
     编译失败；改为只读 `PARAM.inp`。
  3. Hirshfeld 应力路径没有可用的应变导数，新增显式守卫而非返回零。
- **文件**：
  `source_estate/module_constraint/{alloc_pw.h,alloc_pw.cpp,
  weight_grid.h,weight_grid.cpp,constraint_deriv.cpp,constraint_io.cpp,
  constraint_io.h,constraint_loop.cpp}`、
  `source_estate/module_constraint/test/{alloc_pw_test.cpp,
  weight_grid_test.cpp,constraint_io_test.cpp,constraint_loop_test.cpp}`、
  `source_estate/test_mpi/{alloc_pw_mpi_test.cpp,CMakeLists.txt}`、
  `source_estate/CMakeLists.txt`、
  `source_io/module_parameter/{input_parameter.h,read_input_item_other.cpp}`、
  `2026-10-26-s5-pw-hirshfeld-test.md`（新建）、执行方案、本日志。
- **未完成/边界**：
  - `alloc_pw` 尚未接入 PW esolver 的实际 projector/波函数/`veff` 路径。
  - 尚未生成真实 PW/LCAO 同电子态平价表、PW FD 力与 Becke/Hirshfeld
    三量对照表。
  - Hirshfeld 应力显式拒绝；应变导数留待后续。
- **下一步**：
  1. 完成 PW 生产接线并跑真实 H2O 同构型平价与 FD 力。
  2. 生成同电子态 Becke/Hirshfeld 三量对照表。
  3. 补 Hirshfeld 应变导数后移除应力守卫。

## 2026-10-26 (S5.1 production): PW allocation read-out and LCAO parity

- **完成内容**：
  1. 新增 `source_pw/module_pwdft/alloc_pw_report.{h,cpp}`：从真实
     `OnsiteProjector` 选择目标 `l` shell、读取收敛 `becp`、构建 `S_T`
     与正交目标空间，并用现有 `WeightGrid` 输出
     `n_T/m_T/n/m/n_c/m_c` 和 `ALLOC-PW` 审计块。
  2. `ESolver_KS_PW::after_scf()` 在 `constraint_alloc_report=1` 时调用
     只读适配器；PW allocation 约束算符尚未接线时，
     `constraint_alloc_switch=1` 显式拒绝，避免静默关闭网格约束势。
  3. `n_T/m_T` 增加 k-pool 间 `reduce_double_allpool` 归约。
  4. 修复 `OnsiteProjector` 的 shell 计数：`nwl` 是最大角动量，projector
     必须包含 `l=0..nwl`，即 `nwl+1` 个 shell。此前 O-d 目标得到
     `ntarget=0`。
  5. 修复 `cal_occupations()` 的 `becp` band stride：由硬编码
     `ib*2*nkb` 改为 `ib*npol*nkb`，共线通道按 spin label 组装对角密度，
     非共线 spinor 保留完整 2x2 密度；消除轨道电荷表 NaN。
- **验证**：
  - `MODULE_ESTATE_constraint_alloc_pw` 4/4 PASS；完整
    `ctest -R constraint` 23/23 PASS（109.38 s）。
  - PW `11_PW_DFTU_S2_FeO` MPI 4 集成例 2/2 PASS（3.354 s）。
  - H2O、O-d、Becke、`fixed_mu=0.01 Ry`：PW `n_T=0.124622917`、
    `m_T=0.0019057505`；LCAO `n_T=0.1224672456`、
    `m_T=0.0017863015`。`|Delta n_T|=2.156e-3 e`、
    `|Delta m_T|=1.195e-4 uB`、`|Delta M_O|=1.752e-3 uB`，后两者远低于
    S5 的 `0.02/0.01 uB` 阈值。
  - PW/LCAO 均 `#SCF IS CONVERGED#`；`sum(n)=8`，`|dsum_n|` 分别为
    `1.93e-12/9.68e-14`，`|dsum_m|` 分别为 `3.79e-15/1.06e-16`。
- **Bug/fix list**：
  1. `OnsiteProjector::init()` 将 `nwl` 错作 shell 数，漏掉最高角动量；
     改为 `nwl+1`。这也是真实 PW d-shell 读数为空的原因。
  2. `cal_occupations()` 对 `nspin=2` 使用 `2*nkb` band stride，越界读取
     并输出 NaN；改为按实际 `npol` 分派。
  3. PW `n_T/m_T` 只做 pool 内归约；补 all-pool 归约以支持 `KPAR>1`。
- **文件**：
  `source_pw/module_pwdft/{alloc_pw_report.h,alloc_pw_report.cpp,
  onsite_proj.cpp,CMakeLists.txt}`、`source_esolver/esolver_ks_pw.cpp`、
  `source_estate/module_constraint/{alloc_pw.h,alloc_pw.cpp,
  test/alloc_pw_test.cpp}`、`tests/constraint_s5_parity/`、
  `2026-10-26-s5-pw-readout-parity.md`（新建）、执行方案、本日志。
- **未完成/边界**：
  - PW allocation `DeltaH` 尚未接入 `HamiltPW`，因此 `ALLOC-PW` 仍是
    只读诊断，PW FD 力闸门未关闭。
  - PW 使用 `smoothgen(onsite_radius)` 目标轨道，LCAO 报告仍使用 NAO
    shell；`n_T` 的 `2.2e-3 e` 差异是该口径差与基组表示差的组合。
  - Becke/Hirshfeld 同电子态三量对照、Hirshfeld 应力仍未完成。
  - 旧 v1 JSON 的历史 segfault 未在本轮覆盖，测试统一使用 v2 `fixed_mu`。
- **下一步**：
  1. 接 PW `DeltaH` 到 Hamiltonian 算子链并做固定目标 SCF + 位置 FD 力。
  2. 在 `KPAR>1` 上复跑 parity，确认 all-pool 归约与目标空间指标。
  3. 生成 Becke/Hirshfeld 三量对照表，继续推进 S5.2。

## 2026-10-26 (S5.1 WIP): PW allocation operator and observable wiring

- **完成内容（仅代码与编译，未完成运行验收）**：
  1. 新增 `source_pw/module_pwdft/op_pw_alloc.{h,cpp}`，把设计 §5.2 的
     `V - P V - V P + P V P + sum_i lambda_i Q_i` 接成 PW 专用
     `AllocConstraintPW` 算子；直接修改 `H|psi>`，不再依赖 `v_eff` 网格注入。
  2. `HamiltPW` 在 `constraint_alloc_switch` 打开时注册该算子，并补齐复制
     构造路径。
  3. `ESolver_KS_PW::before_scf()` 设置 `cfg.allocation_mode`，首个闭环限制
     为 `nspin=1/2`、`calculation=scf`，拒绝 dipole 约束。
  4. `iter_finish()` 在 allocation 模式改用
     `compute_pw_alloc_observables()`，从真实波函数计算 `Tr(D K_i)`。
  5. `apply_pw_alloc_delta_h()` 的 `braw` 增加 MPI pool 归约。
- **验证**：
  - `cmake --build build --target abacus_basic_para -j 14` PASS；有一个
    C++14 下 `if constexpr` 扩展警告。
  - 固定 `fixed_mu=0.01 Ry` 的 H2O PW SCF 运行到 CG3 后被人工中断，
    无最终收敛、无 `ALLOC`/`FINAL_ETOT`。
  - 已观察到 allocation 算子改变了总能轨迹；CG1--CG3 耗时约
    `34.7/11.8/12.3 s`，只读基线约 `3.8/2.0/1.9 s`。
- **Bug/fix list**：
  1. 修正 MPI 下 `braw` 只做 rank-local 平面波点积的问题。
  2. 尚未发现新的生产数值 bug；算子正确性仍缺独立测试。
  3. 已知性能缺陷：观测量逐 SCF 迭代重复构造目标空间并做多次 FFT。
- **文件**：
  `source_pw/module_pwdft/{op_pw_alloc.h,op_pw_alloc.cpp,hamilt_pw.cpp,
  CMakeLists.txt}`、`source_esolver/esolver_ks_pw.cpp`、
  `source_estate/module_constraint/alloc_pw.cpp`、
  `2026-10-26-s5-pw-allocation-operator.md`（新建）、本日志。
- **未完成/边界**：
  - SCF 未收敛，PW allocation `DeltaH` 未验收。
  - `Tr(D K_i)` 逐迭代开销约 4--9 倍，需要缓存/收敛帧计算。
  - `KPAR>1`、FD 力、应力均未验证。
- **下一步**：
  1. 优化目标空间/观测量缓存并重跑固定 `fixed_mu` SCF 至收敛。
  2. 补 PW allocation 单测与开关关闭回归。
  3. SCF 通过后做三点位置 FD 力 `<0.0129 eV/A`。

## 2026-10-27 (S5.1 cache/MPI): PW allocation cache and rank-independent target construction

- **完成内容**：
  1. `op_pw_alloc.cpp` 增加 `AllocPwCache`：target context 按
     `(ik, weight_grid, target_l)` 缓存，products 按
     `(ik, spin, target_generation, lambda)` 缓存；缓存覆盖所有 band 和同一
     SCF 帧内的重复 Hamiltonian 作用。
  2. `alloc_pw.cpp` 增加预正交化上下文
     `phi_orth=phi G`、`vphi_orth=V phi G`、`m_orth=G^T m_raw G`，
     逐 band 路径只计算新的 band overlap 和向量组合；旧
     `apply_pw_alloc_delta_h()` 保留为兼容包装。
  3. 投影 overlap、raw overlap 和完整 `R x R` target matrix 改为一次 pool
     归约；投影 overlap 的三角矩阵在归约后取上三角镜像。
  4. `build_target_context()` 在读 `tab_atomic_` 前调用
     `overlap_proj_psi()`，显式触发 `cal_becp()` 填充 VKB workspace，修复
     allocation 作为首个 onsite consumer 时的未初始化问题。
  5. all-pool 归约的 pool 数统一为 `GlobalV::KPAR * PARAM.inp.bndpar`。
- **验证**（PW 全部 `OMP_NUM_THREADS=1`，只用 MPI 多进程）：
  - `abacus_basic_para` 构建 PASS；`alloc_pw_mpi{,_2np,_4np}` 3/3 PASS。
  - 单元测试旧路径/预准备路径：`max_diff=2.082e-17`、`0.000e+00`。
  - H2O/O-d 固定 `fixed_mu=0.01 Ry`、`np=2` 与 `np=4` 都 17 步收敛：
    总能 `-442.15878835310752/-442.15878835305523 eV`（差 `5.2e-11 eV`），
    `q=-0.009999076424/-0.009999076422`，`sum_n=8`，
    `sum_m=3.12e-15/8.70e-16 mu_B`；`np=4` 不再出现零数值秩错误。
  - `np=2` SCF 总时间 82 s，`np=4` 51 s；迭代时间 2.1--8.2 s / 1.5--3.8 s，
    相比未缓存 WIP 的 12--35 s/步显著下降。
  - `kpar=2`、`np=4`、5 步短跑无死锁；`sum_n=8.00000000`，
    `sum_m` 与 `tot_mag` 一致（`-9.98780202e-03`），`dsum_m=-3.09e-16`。
- **Bug/fix list**：
  1. `OnsiteProjector::tabulate_atomic()` 只设置 `npw_/npwx_`，不填
     `tab_atomic_`；`tab_atomic_` 实际由 `cal_becp()` 通过 VKB buffer 写入。
     修复前 `np=4` 在 allocation 是首个 onsite consumer 时读到全零目标行，
     报 `zero numerical rank (max_ST=0.000000)`。
  2. 批量投影 overlap 归约只计算上三角；归约后必须镜像伙伴元素，否则矩阵
     下半部为零、条件数和正交化都错误。该问题已修复并由 MPI 单测覆盖。
  3. 旧逐元素 collective 和逐 band 目标 FFT 造成 12--35 s/步；缓存和批量
     归约后恢复到秒级。
- **文件**：
  `source/source_estate/module_constraint/{alloc_pw.h,alloc_pw.cpp,
  test/alloc_pw_test.cpp}`、
  `source/source_pw/module_pwdft/{op_pw_alloc.h,op_pw_alloc.cpp,
  alloc_pw_report.cpp}`、
  `docs/superpowers/specs/2026-10-27-s5-pw-cache-mpi.md`（新建）、执行方案、
  本日志。
- **未完成/边界**：
  - PW allocation 位置 FD 力 `<0.0129 eV/A` 仍未完成；当前 `before_scf()`
    仍只允许 `calculation=scf`。
  - 缓存失效键尚未包含显式几何版本；启用 relax/MD 前必须补上。
  - `kpar=2` 只完成 5 步跨池短跑，完整收敛回归待补。
  - PW/LCAO 原始 shell 口径差约 `2.2e-3 e`，S5.2 Becke/Hirshfeld 三量对照
    和 Hirshfeld 应变导数/应力仍未完成。
- **下一步**：
  1. 实现 PW 冻结目标位置力并做三点 FD。
  2. 完整 `kpar=2` 回归与缓存失效的几何键。
  3. 继续 S5.2 三后端对照和 Hirshfeld 应力。

## 2026-10-27 (S5.1 force): PW 冻结目标位置力

- **完成内容**：
  1. `alloc_pw.cpp` 新增 `build_pw_alloc_orthogonal_phi()`，从共享目标空间
     生成 `phi_orth = phi G`；原预正交化 context 改为复用它。
  2. `op_pw_alloc.cpp` 新增 `compute_pw_alloc_complement_density()`：逐占据
     band 形成 `Q_c|psi>`，FFT 到实空间后累计
     `rho_c[spin] += occupation/omega * |Q_c psi|^2`。
  3. `ESolver_KS_PW::cal_force()` 在 `Forces::cal_force()` 前构造互补密度，
     并通过 `ConstraintLoop::set_allocation_force_density()` 交给共享权重
     导数核；当前显式要求 `KPAR * bndpar = 1`。
  4. MPI 单测增加分片 `phi_orth` 正交性检查。
- **验证**（PW 全部 `OMP_NUM_THREADS=1`，只用 MPI）：
  - `abacus_basic_para` 构建 PASS；`alloc_pw_mpi_2np/_4np` 2/2 PASS，
    `max_dev` 分别为 `1.554e-15/1.554e-15`。
  - `np=2` 三点总能：plus/center/minus =
    `-442.1436610734193/-442.15878837395684/-442.17365438467897 eV`；
    O-z 总力解析值中心为 `-5.6632940742 eV/A`，FD 为
    `-5.6679143851 eV/A`，差 `0.0046203 eV/A < 0.0129 eV/A`。
  - `np=4` 中心能量 `-442.158788373908 eV`，O-z 总力
    `-5.6632940745 eV/A`；与 `np=2` 一致到 `3e-10 eV/A`。
  - `e_con` 三点为 `-0.005099502584/-0.005100062102/-0.005100591061 Ry`；
    其 FD 力 `-2.7986e-3 eV/A` 与冻结约束力 `-1.2405e-4 eV/A` 相差
    `2.6745e-3 eV/A`。
- **Bug/fix list**：
  1. 正交性诊断初版使用复投影数据，`build_pw_projector_overlap()` 只保留
     实部，导致整矩阵实部正交而虚部反称非零。测试改用当前表示支持的实满秩
     投影；一般非 Gamma k 点的复数 Hermitian `ST` 列为后续缺口。
  2. 无生产数值 bug；新增力密度在 2/4 rank 一致。
- **文件**：
  `source/source_estate/module_constraint/{alloc_pw.h,alloc_pw.cpp}`、
  `source/source_pw/module_pwdft/{op_pw_alloc.h,op_pw_alloc.cpp}`、
  `source/source_esolver/esolver_ks_pw.cpp`、
  `source/source_estate/test_mpi/alloc_pw_mpi_test.cpp`、
  `2026-10-27-s5-pw-frozen-force.md`（新建）、执行方案、本日志。
- **未完成/边界**：
  - 仅实现冻结近似 `Q_c dW Q_c`；`dQ`/目标旋转项未实现。`e_con` 直接
    差分与冻结约束力差 `2.67e-3 eV/A`，说明该项必须补。
  - 总力 FD 通过但总 KS 力约 `-5.66 eV/A`，对新增小约束项不敏感；不能用
    总力误差宣称冻结约束项已精确验证。
  - `KPAR * bndpar > 1` 的力路径显式拒绝；`PwTargetSpace` 仍为实 ST。
- **下一步**：
  1. 实现 PW `dQ` 与 moving-target 项，并用 `e_con` FD 直接闭合。
  2. 补互补密度 all-pool 归约，解除 `KPAR * bndpar = 1` 守卫。
  3. 扩展复数 Hermitian `ST`、PW allocation 应力与完整 `kpar=2` 回归。

## 2026-10-27 (S5.1 target force): PW 完整目标投影几何导数

- **完成内容**：
  1. `alloc_linalg` 新增 rank-truncated `S^{-1/2}` 的 Fréchet 导数。
  2. `alloc_pw` 新增 `build_pw_target_derivative()` 与
     `orthogonalize_pw_overlaps_derivative()`，同时转动 raw overlap 及其几何导数。
  3. `onsite_proj_tools` 新增 `cal_dbecp_f_custom()`，对任意 band 向量计算
     `<d alpha|vec>`，避免显式构造平面波导数向量。
  4. `op_pw_alloc` 新增 `compute_pw_alloc_target_force()`，实现 `dP`、owner `dQ`
     与交叉项，并在 `constraint_loop` 中叠加到冻结网格力。
  5. O-z 三点总力 FD 与 `np=2/4` 一致性验证通过。
- **验证**：
  - `ctest -R 'MODULE_ESTATE_constraint_alloc_(linalg|pw)$'`：2/2 PASS。
  - `TargetDerivativeMatchesFiniteDifference`：`max_diff=6.994e-10`。
  - `AllocationOperatorDerivativeDecomposition`：两个约束的解析/FD 差分别为
    `5.971e-10`、`-3.463e-09`。
  - `np=2/4` 中心构型：总能 `-442.15878837 eV`，`e_con=-0.005100062102 Ry`，
    约束力 `-0.0003401300/-0.0003401303 Ry/Bohr`，总力
    `-5.6690414398/-5.6690414444 eV/A`。
  - 三点总力 FD：`F_FD=-5.667912284`，`F_analytic=-5.6690414444 eV/A`，
    差 `0.00112916 < 0.0129 eV/A`；冻结近似误差为 `0.0046203 eV/A`。
- **Bug/fix list**：
  1. `dP` 初版遗漏非 owner/非位移原子的目标转动；改为所有正交目标均参与。
  2. `dQ` 初版只统计位移原子上的目标；改为汇总每个约束 owner 的全部目标。
  3. 交叉项第二项初版使用 `d_orth` 而非 `conj(d_orth)`；由独立分解测试定位并修正。
  4. `cal_dbecp_f_custom()` 的 GEMM 输出是平面波分片局部量；`np=4` 目标力错误，
     在收缩前补 `reduce_pool(derivative_overlap)` 后恢复 rank 一致。
  5. 测试 `W` 的两个 6×6 块曾被当作单个 12×12 矩阵；改为块对角。
- **文件**：
  `source/source_estate/module_constraint/{alloc_linalg,alloc_pw,constraint_loop}.{h,cpp}`、
  `source/source_estate/module_constraint/test/{alloc_linalg_test,alloc_pw_test}.cpp`、
  `source/source_pw/module_pwdft/{onsite_proj_tools,op_pw_alloc}.{h,cpp}`、
  `source/source_esolver/esolver_ks_pw.cpp`、
  `docs/superpowers/specs/2026-10-27-s5-pw-target-force.md`（新建）、
  执行方案、本日志。
- **口径决定**：`e_con = mu(Q-target)` 不是完整约束总能量，且在电子自由度上不
  满足驻点条件。其上轮“直接 `e_con` FD”结论由本轮总力 FD 验收替代。
- **未完成/边界**：
  - 互补密度 `rho_c` 仍是 pool-local；力路径继续拒绝 `KPAR * bndpar > 1`。
  - `PwTargetSpace::ST` 仍为实对称投影，非 Gamma k 点需复数 Hermitian 扩展。
  - PW allocation 应力与完整 `kpar=2` 收敛回归待补。
- **下一步**：
  1. 对每个自旋通道的 `rho_c` 做 all-pool 求和/平均，移除单 pool 力守卫。
  2. 用 `kpar=2`、`np=4` 对能量、约束力和总力做跨池验收。
  3. 扩展复数 Hermitian `ST`、PW allocation 应力与完整 `kpar=2` 回归。

## 2026-10-27 (S5.1 kpar force): PW 互补密度跨 k-pool 汇总

- **完成内容**：
  1. `compute_pw_alloc_complement_density()` 在每个自旋通道累计完成后，通过
     `KP_WORLD` 对相同本地实空间片的 k-pool 贡献做 `MPI_SUM`。
  2. `ESolver_KS_PW::cal_force()` 的单 pool 守卫从 `KPAR * bndpar > 1` 收窄为
     `bndpar > 1`；能带并行尚未验证，继续显式拒绝。
  3. 相同 `1×1×2` k 网格下完成 `kpar=1/2`、`np=4` 的完整 SCF + 力对照。
- **验证**：
  - `abacus_basic_para` 构建 PASS；allocation 单测 2/2 PASS。
  - 总能：`-442.114230442330/-442.114230442402 eV`，差 `7.128e-11 eV`。
  - `e_con` 同为 `-0.005100037926 Ry`；`q` 差 `1e-14`。
  - 约束力 O-z：`-0.0005615148/-0.0005615160 Ry/Bohr`，差 `1.2e-9`。
  - 总力 O-z：`-5.6821171917/-5.6821172101 eV/A`，差 `1.84e-8`。
  - `sum_n=8`；`dsum_n` 为 `-5.17e-13/-1.06e-12`；`dsum_m` 为
    `1.48e-16/9.05e-16`。
- **Bug/fix list**：
  1. `rho_c` 是 z 方向实空间分片，不是 pool 内副本一致的标量。计划的
     `reduce_double_allpool(npool, NPROC_IN_POOL, rho, nrxx)` 会错误地混合不同
     网格片并除以 pool 大小。
  2. 修复为 `KP_WORLD` 上直接 `MPI_SUM`：该通信子只改变 k 点，保持平面波、
     能带和实空间分片索引一致。
  3. 不整除的 k-pool 划分没有 `KP_WORLD`；函数显式报错，避免静默生成错误密度。
- **文件**：
  `source/source_esolver/esolver_ks_pw.cpp`、
  `source/source_pw/module_pwdft/op_pw_alloc.cpp`、
  `docs/superpowers/specs/2026-10-27-s5-pw-kpar-force.md`（新建）、
  执行方案、本日志。
- **未完成/边界**：
  - `bndpar > 1` 的能带归属未验证，力路径继续拒绝。
  - `PwTargetSpace::ST` 仍为实对称投影，非 Gamma k 点需复数 Hermitian 扩展。
  - PW allocation 应力与完整 k 网格收敛回归待补。
- **下一步**：
  1. 扩展复数 Hermitian `ST` 并补非 Gamma k 点测试。
  2. 补 PW allocation 应力。
  3. 验证 `bndpar > 1` 后再解除剩余守卫；补完整 k 网格回归。

## 2026-10-27 (S5.1 complex ST): PW 目标 overlap 复数 Hermitian 化

- **完成内容**：
  1. `alloc_linalg` 新增复数 Hermitian 谱分解、逆平方根与 Fréchet 导数，
     底层调用 LAPACK `zheev`。
  2. `PwTargetSpace::ST/ST_inv_root` 改为复数 Hermitian；projector overlap
     保留完整虚部。
  3. 目标 overlap 的标量旋转改为 `G^H raw` 与 `dG^H raw + G^H d_raw`；
     目标向量保持 `G phi` 与 `dG phi + G d phi`。
  4. 随机复数 projector 的导数、算符分解与 MPI 分片测试全部通过。
- **验证**：
  - `ctest -R 'MODULE_ESTATE_constraint_alloc'`：10/10 PASS。
  - 复数 `S^{-1/2}` Fréchet FD PASS。
  - `TargetDerivativeMatchesFiniteDifference`：`max_diff=3.070e-10`。
  - 算符分解两个约束差：`-2.557e-09/-7.238e-09`。
  - Gamma 点 `np=4` 总能/约束力与改动前完全一致，总力差 `2.6e-9 eV/A`。
  - 非 Gamma `1×1×2`、`kpar=1`、`np=4`：总能差 `7.1e-12 eV`、约束力差
    `1.0e-9 Ry/Bohr`、总力差 `1.7e-8 eV/A`。
- **Bug/fix list**：
  1. 旧 `build_pw_projector_overlap()` 只保存 overlap 实部，非 Gamma k 点会
     破坏目标正交性；改为保存 `ST[a,b]=conj(ST[b,a])`。
  2. 旧 `build_pw_target_derivative()` 对 `D+D^H` 再取实部；改为完整 Hermitian
     Fréchet 导数。
  3. 复数 `G` 下，overlap 标量必须使用 `G^H`，目标向量使用 `G`；初版统一用
     `G` 会在虚部非零时产生错误旋转。
- **文件**：
  `source/source_estate/module_constraint/{alloc_linalg,alloc_pw}.{h,cpp}`、
  `source/source_estate/module_constraint/test/{alloc_linalg_test,alloc_pw_test}.cpp`、
  `source/source_estate/test_mpi/alloc_pw_mpi_test.cpp`、
  `source/source_pw/module_pwdft/{op_pw_alloc,alloc_pw_report}.cpp`、
  `docs/superpowers/specs/2026-10-27-s5-pw-complex-st.md`（新建）、
  执行方案、本日志。
- **未完成/边界**：
  - PW allocation 应力尚未实现。
  - `bndpar > 1` 力路径仍显式拒绝。
  - 更密 k 网格与完整 `kpar=2` 收敛回归待补。
- **下一步**：
  1. 补 PW allocation 应力。
  2. 验证 `bndpar > 1` 的能带归属后再解除守卫。
  3. 做更密 k 网格与完整 `kpar=2` 回归。

## 2026-10-27 (S5.1 PW stress): PW allocation 目标应力

- **完成内容**：
  1. `select_pw_target_shell()` 改为返回全局 onsite-projector 行号；修复
     `l=0/1` 时所有原子误读第一个原子目标、目标空间塌缩的问题。
  2. `Onsite_Proj_tools` 新增 `cal_dbecp_s_custom()`，对任意 band/target/WQ
     向量计算 projector 应变导数。
  3. `compute_pw_alloc_target_stress()` 实现 `dST`、`S^{-1/2}` Fréchet 应变
     导数、owner `dQ_T` 与目标转动交叉项；累加器最终按 `+sym(s)/Omega`
     输出物理应力。
  4. `ConstraintLoop::{set_allocation_target_stress,compute_stress}` 与
     `Stress_PW::cal_stress(extra_stress)` 接通网格应力与目标应力的合并。
  5. 清理双次 `compute_stress` 与临时 `ALLOC-TARGET-RAW` /
     `ALLOC-STRESS-SPLIT` 诊断。
- **验证**：
  - `ctest -R 'MODULE_ESTATE_constraint_alloc_(pw|operator|linalg)$'`：3/3 PASS。
  - `ctest -R 'MODULE_ESTATE_constraint_alloc'`：10/10 PASS。
  - 中心 `np=2/4`：总能差 `2.4e-11 eV`，总应力 xy 差 `1e-10 kbar`；
    `ntarget=3/rank=3/cond=4.6175`，`dsum_n=-1.05e-13`。
  - H2O/H-s 剪切 `±5e-5/±1e-4/±2e-4/±5e-4` 的两侧解析平均对总能 FD
    相对差分别为 `0.883%/0.878%/0.864%/2.110%`。
  - 等容 `±1e-4` 的总应力迹：FD `-33.324 kbar` 对中心 `-33.454 kbar`，
    相对差 `0.39%`。
  - H2O/O-d `l=2`、`np=4`：总能 `-442.1587883739077256 eV` 与符号修正前
    完全一致；约束应力符号已修正。
- **Bug/fix list**：
  1. 目标 shell 行号误用原子内局部偏移，导致 H/O 目标在 `l=0/1` 时混叠；
     改为逐原子累加全局 `row_base`。
  2. 目标应力最终符号初版为负；按 `s=-dE/d eps` 约定改为
     `+0.5*sym(s)/Omega`。
  3. `cal_dbecp_s_custom()` 的平面波分片输出在收缩前必须 `reduce_pool`，
     与目标力路径一致。
- **文件**：
  `source/source_esolver/esolver_ks_pw.cpp`、
  `source/source_estate/module_constraint/{alloc_pw,constraint_loop}.{h,cpp}`、
  `source/source_estate/module_constraint/test/alloc_pw_test.cpp`、
  `source/source_pw/module_pwdft/{onsite_proj_tools,op_pw_alloc,stress_pw}.{h,cpp}`、
  `docs/superpowers/specs/2026-10-27-s5-pw-stress.md`（新建）、
  执行方案、本日志。
- **未完成/边界**：
  - 精确零应变立方构型的解析 `sigma_xy=0.7938876 kbar` 相对 FD 偏低 `5.70%`；
    `1e-5` 应变即恢复为 `0.8344 kbar`，疑为高对称点 projector 应变导数的残余
    数值/缓存边界，尚需独立核对 `cal_dbecp_s_custom()` 与 overlap FD。
  - `bndpar > 1` 的 PW allocation 应力仍显式拒绝。
  - 更密 k 网格、完整 `kpar=2` 与非共线应力待补。
- **下一步**：
  1. 定位精确零应变点的残余偏差；优先检查轴对称 G 向量的 Ylm/径向数值导数。
  2. 做更密 k 网格与 `kpar=2` 的应力回归。
  3. 验证 `bndpar > 1` 能带归属后解除守卫。
  4. 补 `nspin=4` Pauli 收缩与目标应力。

## 2026-10-27 (S5.2 体系对照): Fe2-bcc 与 LiCl 结果比较

- **完成内容**：
  1. 新增 Fe2-bcc `nspin=2`、`2x2x2` k 网格的 unified allocation 与 native
     DeltaSpin 同靶对照。两者均约束为 Fe0 `-3.8 μB`、Fe1 `+3.8 μB`，
     `scf_thr=1e-8`。
  2. 新增 LiCl 的 Becke 空间权重与 allocation 局域电荷对照。两套输入仅差
     `constraint_alloc_switch`，且 `mu=0`，因此密度与总能严格相同。
  3. 修复参考 SCF 阶段 `targets_` 未构造时
     `constraint_energy_functional()` 访问空向量导致的崩溃。
- **验证**：
  - Fe2 allocation：`q=-3.800054394/+3.800065059 μB`，残差
    `6.51e-5 μB`，总能 `-6370.6101496879373 eV`，81 次电子迭代、84 s。
  - Fe2 native DeltaSpin：`m=-3.8000818583/+3.8000808496 μB`，RMS
    `8.60e-5 μB`，总能 `-6369.985258222084 eV`，13 次电子迭代、4 s。
  - 同靶总能差 `-0.624891466 eV`；allocation 的传统 orbital-sum 磁矩约
    `±2.93 μB`，说明两者约束的是不同算符。
  - LiCl：Becke Li `3.095906027 e`，allocation Li
    `2.947887372 e`，差 `-0.148018655 e`（`-4.78%`）；双方总能均为
    `-643.97565238003517 eV`。
  - `ctest -R MODULE_ESTATE_constraint_alloc`：10/10 PASS；
    `ctest -R constraint`：23/23 PASS。
- **Bug/fix list**：
  1. 参考 SCF 前 `targets_` 为空，`iter_finish()` 每步调用约束能泛函会
     segfault；在 `mu_` 初始化后用 spec target 预填，并在尺寸不一致时返回 0。
  2. Fe2 allocation 在 `±3.5/±3.9/±3.6` 目标附近存在陡峭分支或平台；
     普通 outer secant 不能稳定到达 `1e-4`。最终采用 trust-region，
     `±3.8 μB` 在 81 步内正式收敛。
  3. LiCl 的 allocation 局域电荷必须读 `CONSTRAINT_AUDIT q`；`ALLOC-PW n`
     是空间电荷读数，`n_T` 是目标壳层占据，二者都不能替代约束观测值。
- **文件**：
  `source/source_estate/module_constraint/constraint_loop.cpp`、
  `tests/constraint_s5_parity/{fe2_bcc_alloc,fe2_bcc_ds,licl_free,licl_alloc}`、
  `tests/PP_ORB/{Li,Cl}_APNS.upf`、
  `tests/PP_ORB/{Li_gga_9au_100Ry_4s1p,Cl_gga_6au_100Ry_2s2p1d}.orb`、
  `docs/superpowers/specs/2026-10-27-fe2-licl-comparison.md`（新建）、本日志。
- **未完成/边界**：
  - 两方法的“spin”算符定义不同，当前只能比较同靶收敛性、成本和读数，
   不能把总能差解释为同一物理态的能量误差。
  - Fe2 allocation 尚无自动 ctest 回归，当前为手工体系级对照。
  - trust-region 对 multi-k spin allocation 的必要性尚未转成默认策略。
- **下一步**：
  1. 建立 native DeltaSpin 与 allocation `q` 的可观测量映射，在同一算符下
     比较能量、力和应力。
  2. 将 Fe2 `±3.8 μB` 对照固化为自动回归，并加入残差/能量阈值。
  3. 优化 allocation 目标空间与互补密度的重建成本；当前比 native 慢约一个
     数量级。

## 2026-10-27 (S5.3 批判性评审): allocation 与 DeltaSpin 的取舍

- **完成内容**：
  1. 新增 `docs/superpowers/specs/2026-10-27-allocation-critical-review.md`，
     系统比较 unified allocation、native DeltaSpin 与 Becke。
  2. 将求和一致性拆成三层审计：代数恒等式 `ΣA_i=I`、单测 `max_sum_error`、
     真实 PW 的 `sum_n/sum_m`。
  3. 将 Fe2 的慢速分解为“迭代数增加”和“单次 hPsi 变贵”两部分，并补测
     `alloc_operator/alloc_observe` 的求和输出。
- **验证/结论**：
  - 求和：`max_sum_error=3.109e-15`；LiCl `dsum_n=-2.19e-12`；Fe2
    `dsum_n=1.33e-11`、`Σq-M_tot=1.9e-10 μB`，一致性成立。
  - 但 `ALLOC-PW` 的 `sum_n/sum_m` 主要是实空间审计，并非所有场景的
    `Σq_i`；全原子 charge q 求和仍缺集成测试。
  - Fe2：allocation 81 次电子迭代/84 s，DeltaSpin 13 次/4 s；单次 hPsi
    `20.82 ms` 对 `7.06 ms`，总墙钟约慢 `24x`。
  - LiCl：同为 19 次电子迭代，allocation `385 s` 对 Becke `169 s`；
    `mu=0` 仍进入 allocation 算符，说明缺零乘子快路径。
  - 语义：Fe2 同靶时 allocation 的传统 orbital-sum 仅约 `±2.93 μB`，
    不能与 DeltaSpin 的 `±3.80 μB` 混为一谈。
- **决策**：
  - 不直接放弃；但停止功能扩张，只做一个限时性能/语义收口冲刺。
  - 若 LiCl 额外开销不能降到 `<1.3x`、Fe2 墙钟不能降到 DeltaSpin 的
    `<3x`，或 `q` 的物理口径仍无法闭合，则放弃生产约束路径，只保留只读
    allocation 诊断；若目标仅为 Fe 自旋约束，当前直接用 DeltaSpin。
- **Bug/风险 list**：
  1. `AllocConstraintPW::act()` 无全 lambda 零快路径，只读/参考 SCF 仍付出
     allocation 成本。
  2. 观测路径仍在 `alpha × band × k` 上逐项归约；Hamiltonian 的 R×R
     目标矩阵已批量化，但每 band 的 R 维重叠与 trace 尚未跨 band 合并。
  3. `Q(mu)` 分支陡峭，普通 outer secant 不可靠，必须 trust-region。
  4. `S^{-1/2}` 目标泄漏、目标集/半径敏感性和非共线 q 求和尚未系统验证。
- **文件**：
  `docs/superpowers/specs/2026-10-27-allocation-critical-review.md`（新建）、
  本日志。
- **下一步**：
  1. 零乘子短路 + 归约批量化 + 目标乘积复用，重测 LiCl/Fe2。
  2. 复用 DeltaSpin 内层 lambda/warm-start，压缩外层重新收敛成本。
  3. 补全 `Σq=N/M_tot` 的全原子、非共线、`kpar>1` 审计。
  4. 按评审门槛做正式 go/no-go。

## 2026-10-27 (S5.4 性能空间): 外层重建、预存与冻结算符的边界

- **完成内容**：
  1. 在批判性评审中新增第 9 节，把总成本拆成“电子迭代数 × 每迭代 hPsi 数
     × 单次 hPsi 成本”，并区分可预存量、只能按波函数重算的量和不可形成的
     稠密算符。
  2. 复核“不反复重建电子态”的现有实现：`constraint_mu_schedule=inner`
     与 `alm` 均已存在，但 Fe2 allocation 直接切换后在默认参数下不能稳定
     收敛。并明确 allocation 的 `ConstraintLoop::take_inner_step()` 不是
     native DeltaSpin 的 `run_lambda_loop()` + \(nbands\times nbands\)
     子空间对角化；前者只更新 mu，不调用 `SpinConstrain` 的子空间路径。
  3. 明确“固定投影修正”的三种含义：固定 \(A_i\) 是精确的；固定 V 应按
     lambda 线性重组；固定 \(A_i\psi\)/ΔH 只能作为 lagged 近似或预条件器。
  4. 给出激进方案排序：零 lambda 快路径、按约束预存 \(W_i\phi\)、多 band
     BLAS-3 优先；联合固定点/直接约束最小化才可能进入 DeltaSpin 量级。
- **验证/结果**：
  - `/tmp` 中复制 Fe2 输入，只把 `constraint_mu_schedule` 从 `outer` 改为
    `inner` 或 `alm`，`scf_nmax=300`，4 MPI、单线程。
  - `inner`：198 次电子迭代、5261 次 hPsi、hPsi 95.04 s；残差
    `1.15e-3 μB`，trust radius 降到 `1e-8`、27 次拒绝，未收敛退出。
  - `alm`：300 次电子迭代、6820 次 hPsi、hPsi 151.44 s、墙钟 223 s；
    残差 `6.54e-2 μB`，状态 RUNNING，未达到目标。
  - 结论：直接取消外层重建不是无损加速；必须联合求解 \((\rho,\mu)\)、
    做 warm start/密度外推，并对 ALM 罚参数和全局化做专门设计。
- **文件**：
  `docs/superpowers/specs/2026-10-27-allocation-critical-review.md`、本日志。
- **未完成/边界**：
  - 尚未实现零 lambda 快路径、按约束 \(W_i\phi\) 预存和多 band BLAS-3，
    因此第 9.6 节的 5–8x 是待验证估计而非实测结论。
  - `inner/alm` 的负结果只代表当前默认参数；不能据此断言联合固定点不可行。
- **下一步**：
  1. 实现并基准测试零 lambda 快路径。
  2. 预存 \(W_i\phi\)/\(\Phi^\dagger W_i\Phi\)，换 lambda 时线性组装。
  3. 将逐 band trace 和目标重叠改为跨 band BLAS-3/单次归约。
  4. 若常数优化后仍达不到门槛，再评估联合固定点求解或停止生产路径。

## 2026-10-27 (S5.5 性能优化): 零乘子快路径、势场缓存与观测批量化

- **完成内容**：
  1. `AllocConstraintPW::act()` 在构造实空间势场前识别 `mu_eff()` 全零并
     直接返回；同时保留 `lambda=mu*sign` 全零的二次检查。
  2. 拆分 `build_mu_coefficients()` 与 `build_mu_potential()`，在
     `AllocPwCache` 中按 weight-grid 和 lambda 缓存完整 FFT 网格势场。
  3. 重写 `compute_pw_alloc_observables()`：每个 k 只构造一次 `phi_orth`，
     每个 band 用
     `q_alpha=sum_owned |<phi_a|psi>|^2 + Re<Q_c psi|W_alpha|Q_c psi>`
     一次算出全部约束，并把 alpha 合并成一次池归约。
  4. 修复首轮改写的重复归约：`Q_i` 来自已归约的 raw overlap，必须保持全局；
     只对 rank-local 的 `Q_c W_i Q_c` 做池归约。
- **验证**（全部 `OMP_NUM_THREADS=1`，只用 MPI 多进程）：
  - 构建：`abacus_basic_para`、`alloc_observe`、`alloc_operator` PASS。
  - `ctest -R MODULE_ESTATE_constraint`：23/23 PASS。
  - Fe2：84 次电子迭代、2924 次 hPsi、墙钟 59–63 s（基线 81 次、2723 次、
    84 s）；最终 `q=-3.799952058/+3.799963386 μB`，总能
    `-6370.6101511917359 eV`。单次 hPsi `15.19–16.19 ms`，基线
    `20.82 ms`。
  - LiCl：19 次电子迭代、809 次 hPsi、墙钟 183 s（原 allocation 385 s，
    Becke 169 s）；hPsi 总时间 `102.59 s`（原 allocation `291.78 s`，
    Becke `99.23 s`）。`q=2.947887372 e`、总能
    `-643.97565238003517 eV` 与优化前逐位一致。
- **Bug/fix list**：
  1. 首轮观测改写将 `build_raw_overlap()` 已做池归约的 `Q_i` 项再次归约；
     Fe2 的 2-rank k-pool 中读数约翻倍（首步约 `-7.61/+7.58 μB`），200 步
     不收敛。改为分离全局 `q_alpha` 与 rank-local `qc_alpha` 后恢复。
  2. 原零 lambda 检查位于完整势场构造之后；LiCl 的 `mu=0` 仍每次 hPsi 处理
     `192^3` 网格。提前检查 `mu_eff()` 后消除该成本。
- **文件**：`source/source_pw/module_pwdft/op_pw_alloc.cpp`、
  `docs/superpowers/specs/2026-10-27-allocation-performance-optimization.md`
  （新建）、`docs/superpowers/specs/2026-10-27-allocation-critical-review.md`、
  本日志。
- **结论**：LiCl 的只读/参考 SCF 额外成本已降至 Becke 的 `1.08x`，满足
  `<1.3x` 门槛；Fe2 单次 hPsi 从基线 `2.95x` DeltaSpin 降到 `2.2–2.3x`，
  总墙钟仍约 `17–18x`，未达到 `<3x`。继续有限优化，但不进入生产默认路径。
- **下一步**：
  1. 将 operator 的逐 band raw/`<Vphi|psi>` 归约合并为每次 `act()` 一次，
     并复用 FFT/向量 workspace。
  2. 按约束预存 `W_i phi`、`Phi^dagger W_i Phi`，换 lambda 时线性组装。
  3. 研究复用 DeltaSpin 的 `nbands x nbands` 子空间旋转和 warm start，压缩
     Fe2 的 84 次电子迭代。
  4. 以本轮为新基线做 go/no-go；若联合求解后仍高于 DeltaSpin `5x`，停止
     allocation 生产约束路径并保留只读诊断。

## 2026-10-27 (S5.6 批处理): band 归约合并与 FFT workspace 复用

- **完成内容**：
  1. 新增 `apply_pw_alloc_delta_h_orthogonal_reduced()`，接收已池归约的
     `<phi|psi>` 与 `<Vphi|psi>`，把 Hamiltonian 路径从每 band 两次归约改为
     每 8-band block 一次打包归约。
  2. 新增 `apply_local_potential_reuse()`，复用每次 `act()` 的 FFT
     work/porter 缓冲；每 band 仍做必要的局域势 FFT，但不再重复分配大数组。
  3. 按 8-band 分块，限制一次缓存的 `V|psi>` 为 `8 * npw`，避免大 nbands
     的内存线性放大。
  4. 合并 `P V P` 与 owned-\(Q_i\) 的 `phi_orth` 系数，删除每 band 的四个
     `nbasis` 临时向量，只保留一个 `delta` 缓冲。
- **验证**（4 MPI、OpenMP/OpenBLAS/MKL 单线程）：
  - Fe2：85 次电子迭代、3089 次 hPsi、hPsi 40.55–42.73 s、单次
    13.13–13.83 ms、墙钟 56–61 s。S5.5 为 84 次、2924 次、
    44.42–47.35 s、15.19–16.19 ms、59–63 s。范围包含机器频率/负载波动；
    同机 A/B 中 persistent scratch 的 hPsi 为 46.21–46.82 s，慢于局部
    scratch 的 42.73 s，因此最终不跨调用缓存 scratch。
  - 最终 `q=-3.799950937/+3.799961892 μB`，残差 `4.91e-5 μB`，总能
    `-6370.6101512006135 eV`。相对 S5.5 能量差 `8.9e-9 eV`，来自求和次序
    导致的 84→85 步浮点分支。
  - 不限内存的一次归约版本与最终 8-band 分块版本逐位一致；分块开销约 1.4%。
  - LiCl 未重跑：`mu=0` 在进入本轮修改路径前返回，S5.5 的 183 s 与电荷/
    能量结果仍有效。
  - `ctest -R MODULE_ESTATE_constraint`：23/23 PASS；PW allocation MPI
    1/2/4 rank：3/3 PASS。
- **Bug/fix list**：本轮无新增数值 bug。实现中先出现匿名命名空间
  `reduce_pool` 在模板成员中的限定查找编译错误，改为 `alloc::reduce_pool`；
  另一次直接合并 `delta` 时曾误把 `V|psi>` 放进 alpha 循环，编译测试前
  已改为先复制 `delta=vpsi` 再累加。
- **文件**：`source/source_pw/module_pwdft/op_pw_alloc.cpp`、
  `source/source_estate/module_constraint/alloc_pw.{h,cpp}`、
  `docs/superpowers/specs/2026-10-27-allocation-band-batching.md`（新建）、
  `docs/superpowers/specs/2026-10-27-allocation-critical-review.md`、本日志。
- **结论**：Fe2 单次 hPsi 已从基线 DeltaSpin 的 `2.95x` 降到 `1.86x`，
  总墙钟 `84 → 56–61 s`；但电子迭代仍为 85 对 13，总墙钟约 `16–17x`。继续优化
  的下一主战场是子空间旋转/warm start，而不是继续削减 per-band 常数。
- **下一步**：
  1. 按约束预存 `W_i phi` 与 `Phi^dagger W_i Phi`，lambda 变化时线性组装。
  2. 复用 DeltaSpin 的 `nbands x nbands` 子空间旋转，并与 allocation 的
     `q` 可观测量对齐。
  3. 在 `nbands=100+` 体系测 8-band 分块的内存峰值和最佳 block 大小。
  4. 子空间优化后重做 go/no-go；仍高于 DeltaSpin `5x` 则停止生产路径。

## 2026-10-28 (S5.7 带宽): FFT 缓冲裁剪与实空间观测

- **完成内容**：
  1. `apply_local_potential_reuse()` 不再清零/拷贝 `nmaxgr` 的 work 数组，
     直接把 band 系数送入 `recip_to_real`，并把 `real_to_recip` 的结果写回
     band 输出；每次 `act()` 只保留一个 `porter` 缓冲。
  2. `build_target_products()` 共用一块 `porter`，避免 lambda 变化时重复
     分配 R 块大数组。
  3. 观测路径每个 band 只把互补态 \(Q_c|\psi\rangle\) 变换到实空间一次，
     再对每个约束权重做 `w_alpha |Q_c psi|^2 / nxyz` 积分，替代逐约束 FFT。
  4. 临时交叉检查确认新旧观测公式在同一全局态上差 `6.8e-14`；调试代码已删除。
- **验证**（4 MPI、OpenMP/OpenBLAS/MKL 单线程）：
  - Fe2：91 次电子迭代、3342 次 hPsi、hPsi 42.47 s、单次 12.71 ms、
    墙钟 56.45 s；S5.6 为 85 次、3089 次、40.55–42.73 s、13.13–13.83 ms、
    56–61 s。迭代分支变化来自观测舍入，总能差 `2.2e-8 eV`，约束差
    `<1e-5 μB`。
  - LiCl：19 次电子迭代、809 次 hPsi、hPsi 92.21 s、墙钟 160 s；
    修改前同输入为 111.93 s / 202.36 s。`q=2.947887372 e`、总能
    `-643.97565238003517 eV` 和 `dsum_n=-2.18847163e-12` 逐位不变。
  - `ctest -R MODULE_ESTATE_constraint`：23/23 PASS；allocation
    operator/observe 2/2 PASS；PW allocation MPI 1/2/4 rank 3/3 PASS。
- **Bug/fix list**：本轮无新增数值 bug。实空间观测首次只比较了未归约的
  rank-local 值，误以为与旧全局值不一致；补做全局交叉检查后确认等价。
- **文件**：`source/source_pw/module_pwdft/op_pw_alloc.cpp`、
  `docs/superpowers/specs/2026-10-28-allocation-fft-buffer-trim.md`（新建）、本日志。
- **结论**：per-band FFT 常数和观测集合通信已进一步压缩；Fe2 的单次 hPsi
  降到 `12.71 ms`，但 91 次电子迭代仍是主瓶颈。继续做常数优化收益有限，
  下一阶段应转向子空间旋转/warm start。
- **下一步**：
  1. 按约束预存 `W_i phi` 与 `Phi^dagger W_i phi`，供 inner/ALM 频繁换
     lambda 时线性组装。
  2. 复用 DeltaSpin 的 `nbands x nbands` 子空间旋转/warm start，压缩 Fe2
     电子迭代。
  3. 在 `nbands=100+` 体系复测 block size、内存峰值和本轮的带宽收益。

## 2026-10-28 (S5.8 warm start): 外层 A/B 与固定密度子空间旋转

- **完成内容**：
  1. 完成 Fe2 外层策略 A/B：trust=0、step_max=0.01/0.005、
     step_probe=0.001、inner_thr=0.1/0.5。除 step_max=0.01 外均未收敛或
     落到错误磁支；step_max=0.01 也只在该输入上有效，不能作为稳健默认。
  2. 在 `ESolver_KS_PW::hamilt2rho_single()` 增加可开关的固定密度子空间
     fast path：mu 改变后对每个 k 调 `cal_hs_subspace()` +
     `diag_subspace_psi()`，更新本征值/占据数并 `psiToRho()`，跳过该次
     HSolver。
  3. `ConstraintLoop` 在 allocation outer/inner 的 mu 实际改变时置
     `alloc_subspace_rotation_pending_`，由 esolver 一次消费；新增
     `subspace_mu_step()` 支持固定密度 mu 更新。
  4. 新增输入 `constraint_alloc_subspace_rotation`（默认 false）和
     `constraint_alloc_subspace_iterations`（默认 1）。
- **验证**（4 MPI、单线程 BLAS/FFT）：
  - Fe2 基线：91 次迭代、3342 次 hPsi、42.47 s hPsi、56.45 s 墙钟，
    `q=-3.799950/+3.799957 μB`，ETOT `-6370.610151222 eV`。
  - Fe2 单次旋转：82 次迭代、1983 次 hPsi、28.99–31.29 s hPsi、39–42 s 墙钟，
    `q=-3.800014/+3.799903 μB`，ETOT `-6370.610151197 eV`，残差
    `9.73e-5 μB`。
  - `constraint_alloc_subspace_iterations=2/4`：固定密度多次 mu 更新过冲，
    Fe2 在 72/55 次迭代后触发磁支翻转和 trust 半径收缩，未收敛；默认保持 1。
  - LiCl `mu=0`：19 次迭代、809 次 hPsi、hPsi 98.92 s、墙钟 169 s，
    `q=2.947887372 e`，快路径不触发，输出与 S5.7 一致。
  - `ctest -R MODULE_ESTATE_constraint`：23/23 PASS。
- **Bug/fix list**：本轮无新增数值 bug。首版 fast path 的 2/4 次内循环在
  Fe2 上失稳，已通过默认 1 次和文档标注限制为实验开关。
- **文件**：`source/source_esolver/esolver_ks_pw.cpp`、
  `source/source_estate/module_constraint/constraint_loop.{h,cpp}`、
  `source/source_io/module_parameter/input_parameter.h`、
  `source/source_io/module_parameter/read_input_item_other.cpp`、
  `docs/superpowers/specs/2026-10-28-allocation-subspace-warm-start.md`、
  本日志。
- **结论**：单次固定密度子空间旋转是当前最有效的 SCF 层优化，Fe2 墙钟约
  `56→42 s`，hPsi 次数 `3342→1983`，物理结果在数值误差内一致。但外层
  迭代仍为 82 对 DeltaSpin 的 13，下一步必须构造 \(A_i\) 子空间矩阵并做
  真正的受约束子空间求解，而不是继续增加固定密度 mu 更新次数。
- **下一步**：
  1. 预计算 \(\langle\psi_m|A_i|\psi_n\rangle\)，去掉 inner 观测的重复 FFT。
  2. 实现 allocation 版受约束子空间对角化/线搜索，限制 mu 每次密度内只走
     一个可信步。
  3. 在 force/stress 与 `nbands=100+` 体系上验证 warm start 的密度和内存
     一致性。

## 2026-10-28 (S5.9 fold): 局域势并入 Veff

- **完成内容**：
  1. 新增默认关闭的 `constraint_alloc_fold_potential`。开启后，`Veff` 在已有
     的 band 实空间乘法中叠加 `V_alloc = sum_i lambda_i w_i`，不再单独做
     allocation 的局域势 FFT。
  2. allocation 的 reduced kernel 新增 `include_vpsi=false` 分支：折叠时只补
     `-P V|psi> - V P|psi> + P V P|psi> + sum_i lambda_i Q_i|psi>`，因为
     `V|psi>` 已由 Veff 计入。
  3. `AllocConstraintPW` 的势缓存改为按 spin 分开，并向 Veff 暴露同一份
     `get_fold_potential()`。Veff 不修改共享 `Potential::veff_smooth`，只在
     每次 `act()` 重建本地 `veff_with_alloc`。
  4. 仅 double/CPU、`npol=1`、allocation 激活且权重/Veff 网格一致时折叠；
     GPU、`__DSP` 和普通 Hamiltonian 自动保留原路径。
- **验证**（4 MPI、单线程 OpenMP/BLAS/FFT）：
  - Fe2 A/B，仅切开关：关闭组 82 次迭代、1983 次 hPsi、hPsi 28.83 s、墙钟
    38.61 s；开启组 82 次、1985 次、hPsi 18.36–18.70 s、墙钟
    28.84–29.73 s。单次 hPsi 14.54 -> 9.25–9.42 ms（约 -35%），墙钟约
    -23% 至 -25%。
  - Fe2 关闭组 ETOT 与 S5.8 逐位一致；开启组 `q=-3.800014112/+3.799903104
    μB`、最大残差 `9.69e-5 μB`、ETOT 差 `2.7e-9 eV`。
  - LiCl `mu=0`：19 次迭代、809 次 hPsi、hPsi 98.24 s、墙钟 163.01 s，
    `q=2.947887372 e`、ETOT `-643.97565238003517 eV`，与 S5.8 一致。
  - `alloc_pw` 折叠/完整 reduced 等价性测试 `<1e-13`；
    `ctest -R MODULE_ESTATE_constraint` 23/23 PASS。
- **Bug/fix list**：首版共享势查询把“是否折叠”误写成“是否启用”，导致关闭
  折叠时 allocation 算符整体失效、Fe2 落到错误分支；已把势计算与折叠开关
  解耦，关闭组随后与 S5.8 逐位一致。
- **文件**：`source/source_pw/module_pwdft/{hamilt_pw.cpp,op_pw_alloc.h,op_pw_alloc.cpp,op_pw_veff.h,op_pw_veff.cpp}`、
  `source/source_estate/module_constraint/{alloc_pw.h,alloc_pw.cpp}`、
  `source/source_estate/module_constraint/test/alloc_pw_test.cpp`、
  `source/source_io/module_parameter/{input_parameter.h,read_input_item_other.cpp}`、
  `docs/superpowers/specs/2026-10-28-allocation-veff-potential-fold.md`、本日志。
- **结论**：局域势折叠是低风险、可直接测量收益的常数优化；Fe2 单次 hPsi 已从
  上一轮约 14.5 ms 降到 9.4 ms。它不改变外层迭代数，因此下一阶段若要接近
  DeltaSpin 的 13 次电子迭代，必须转向占据子空间内的约束矩阵求解。
- **下一步**：
  1. 预存 `W_i phi` 与 `Phi^dagger W_i phi`，减少 lambda 变化时 R 次 target FFT。
  2. 构造 `<\psi_m|A_i|\psi_n>`，实现真正的固定密度受约束子空间最小化。
  3. 在 force/stress、非零电荷目标与 `nbands=100+` 上验证折叠路径。

## 2026-10-28 (S5.10 cache): allocation 目标与乘积按 k 缓存

- **完成内容**：
  1. 将 `AllocPwCache` 的单个 target/product 槽改为 per-k target 向量，避免
     Davidson 在 k 点间切换时反复执行 onsite tabulation 与目标空间构造。
  2. product 改为最多 8 槽的 per-k 有界缓存；键仍包含 spin、target
     generation 与 lambda，保证目标重建或乘子变化时不会复用陈旧乘积。
  3. 为 `target_context` 与 `target_products` 增加 timer，便于后续确认缓存
     命中是否改变。
- **验证**（4 MPI、单线程 OpenMP/BLAS/FFT）：
  - Fe2 folded 路径：82 次迭代、1985 次 hPsi；两组 hPsi 总时间
    `15.34/16.12 s`、墙钟 `24.22/25.56 s`，对比 S5.9 的 `18.36–18.70 s`
    与 `28.84–29.73 s`。
  - `recip2real` 与 `real2recip` 均从 `46730/32464` 降到 `44210/29944`，
    相当于消除约 252 次 target-product 重建。
  - 最终 `q=-3.800014112/+3.799903104 μB`、残差 `9.689644075e-5 μB`、
    ETOT `-6370.6101511999 eV`，与 S5.9 逐位一致。
  - `ctest -R MODULE_ESTATE_constraint`：23/23 PASS。
- **Bug/fix list**：本轮无新增数值 bug；首轮编译发现一处旧
  `cache->product.vphi` 引用未替换，构建即报错，已改为局部 `product` 引用。
- **文件**：`source/source_pw/module_pwdft/op_pw_alloc.cpp`、
  `docs/superpowers/specs/2026-10-28-allocation-per-k-cache.md`、本日志。
- **结论**：per-k 缓存消除了 k 切换导致的重复乘积重建，Fe2 墙钟比 S5.9
  再降约 14% 至 18%，且结果逐位一致。剩余 82 次电子迭代说明外层固定点仍是
  主瓶颈，继续削减单次 hPsi 常数已接近边际收益。
- **下一步**：
  1. 构造 `<\psi_m|A_i|\psi_n>`，缓存 `H_sub/S_sub/A_i,sub`，在固定密度内
     多步更新 lambda。
  2. 由子空间矩阵直接更新约束读数，去掉 inner 循环的逐 band FFT。
  3. 对比新子空间步与当前 82 次外层迭代，验证能否接近 DeltaSpin 的 13 次。

## 2026-10-28 (S5.11 exact subspace): \(A_i\) 固定密度子空间与负结果

- **完成内容**：
  1. 新增默认关闭的实验开关 `constraint_alloc_exact_subspace`。开启后每个
     k 点构造并缓存 `H_sub/S_sub`、目标正交基 `phi_orth` 和
     \(A_i=Q_i+Q_c w_i Q_c\) 的带空间矩阵；mu trial 只需
     \(n_{\rm bands}\times n_{\rm bands}\) 广义本征分解，不再重建
     Hamiltonian 或逐 band 做 allocation FFT。
  2. `DiagoIterAssist::diag_subspace_psi()` 增加可选 `rotation_out`，用于
     把旋转矩阵直接收缩到 \(A_i\) 得到固定密度 \(Q(\mu)\)。确认返回矩阵为
     列主序，并按 `u[band*nbands + m]` 读取。
  3. 参考态不变量：\(\langle\psi_m|A_i|\psi_n\rangle\) 与全空间观测量的
     最大差为 `1.20e-14`（`kpar=2` 使用 all-pool 归约）；旋转后子空间与
     全空间读数差 `1.51e-14`。
  4. 精确子空间结束后按 DeltaSpin stage-2 语义，把旋转后的 psi 交给全空间
     HSolver 做初值，而不是恢复参考 psi。该修正没有改变 Fe2 的失败模式。
- **验证/结果**（4 MPI、单线程 OpenMP/BLAS/FFT）：
  - Fe2 生产基线（`exact=0`）：82 次电子迭代、1984 次 hPsi、hPsi 9.64 s、
    墙钟 15 s，`q=-3.800014066/+3.799903209 μB`、
    ETOT `-6370.610151200 eV`、残差 `9.68e-5 μB`。
  - `exact=1, inner=1`：116 次迭代后一个 MPI rank 以非零码退出；停止点
    `q=-3.798530/+3.793894 μB`，trust 半径 `1.53e-7`、20 次拒绝，无正常
    FINAL_ETOT。
  - `exact=1, inner=8, trust on`：200 次迭代、9381 次 hPsi、hPsi 49.31 s、
    墙钟 75 s，落到错误分支，ETOT `-6383.165871 eV`。
  - `exact=1, inner=8, trust off`：200 次迭代、9145 次 hPsi、hPsi 41.05 s、
    墙钟 63 s，ETOT `-6370.977116 eV`，仍错误。
  - 回归：`ctest --test-dir build -R MODULE_ESTATE_constraint` 23/23 PASS；
    LiCl `mu=0` 19 次迭代，`q=2.947887372 e`、
    ETOT `-643.97565238003517 eV`、`dsum_n=-2.18847163e-12`，逐位不变。
- **Bug/fix list**：
  1. 首版子空间读数只归约当前 pool，`kpar=2` 时与全空间观测不一致
     （偏差 `8.28`）；改用 `reduce_double_allpool()` 后降到 `1e-14`。
  2. 旋转矩阵首次按行主序读取，预测 psi 残差约 `1`；确认列主序后正确
     方向残差约 `2e-16`。
  3. 精确路径结束后恢复 `psi_ref` 会丢弃 stage-1 响应；已改为保留旋转态，
     但它不是本轮失败的根因。
  4. 临时四方向旋转诊断和逐次全空间交叉检查已删除；保留参考态
     \(A_i\) 不变量检查。
- **文件**：`source/source_esolver/esolver_ks_pw.cpp`、
  `source/source_hsolver/diago_iter_assist.{h,cpp}`、
  `source/source_io/module_parameter/{input_parameter.h,read_input_item_other.cpp}`、
  `source/source_pw/module_pwdft/op_pw_alloc.{h,cpp}`、
  `docs/superpowers/specs/2026-10-28-allocation-exact-subspace.md`、本日志。
- **结论**：S6.2 的代数子问题实现正确，但**固定密度 \(Q(\mu)\) 不能替代
  自洽密度响应**。Fe2 上固定密度预测已接近目标时，stage-2 更新密度后偏磁
  通道仍可移动约 `0.145 μB`；内层固定密度 trial 与外层全空间评分混合，
  会持续污染 trust 模型并导致收缩。该路径默认关闭、不推荐生产使用；
  单次 stage-1 warm start 仍是生产最优路径。
- **下一步**：
  1. 若继续做 DeltaSpin 式内层，每个 lambda trial 后必须执行 stage-2 全空间
     求解，并用全空间 \(Q\) 更新 mu；不能用固定密度 \(Q\) 提前判收敛。
  2. 研究 \(\partial Q/\partial\mu\) 的密度响应预条件（线性响应/Broyden），
     使固定密度 \(A_i\) 子空间只承担初值或预条件器角色。
  3. 清理实验开关的长期维护成本：若后续两轮仍无外层收益，删除精确路径，
     只保留 \(A_i\) 的单元测试/诊断接口。

## 2026-10-28 (S5.12 math): allocation 约束的不动点数学分析

- **完成内容**：
  1. 新建数学分析文档，把约束问题写成
     \(F(\rho,\mu)=(\rho-T(\rho,\mu),q(\rho)-t)=0\)，给出约束方向
     Jacobian 的 Schur 补
     \(J=Q_\rho(I-T_\rho)^{-1}T_\mu\)，并证明固定密度/冻结 Hamiltonian
     模型只保留 \(J_0=Q_\rho T_\mu\)，缺少密度响应项。
  2. 证明占据子空间内、占据数相同条件下的酉旋转不改变占据投影和
     \(q_i=\operatorname{Tr}(\rho A_i)\)；要改变约束必须混合占据态与空态
     或改变占据数，因此“固定输出密度只调系数”没有可用控制方向。DeltaSpin
     的固定内循环实际固定的是输入 Hamiltonian，输出密度仍会变化。
  3. 将 DeltaSpin 内循环定位为冻结 H 的约束根求解 + stage-2 全空间校正，
     即块 Gauss-Seidel/多保真预测器；固定密度读数只能作为 trial/预条件器，
     外层验收必须使用全空间 \(q\)。
  4. 整理相邻优化问题：约束 KKT/SQP/ALM、PDE 约束优化/最优控制、
     bilevel/平衡约束优化、Broyden/Newton-Krylov/JFNK、Anderson/DIIS/Pulay、
     NEPv/约束 DFT、Stiefel/Grassmann 流形、continuation/伪弧长、
     multi-fidelity/space mapping 与块区域分解。
  5. 补充结构性问题：\(\sum_iA_i=I\) 导致公共乘子规范零方向；目标集合
     可能冗余/秩亏；\(q(\mu)\) 可非单调并出现磁支折叠；\(I-T_\rho\) 的
     条件数决定外层精度和稳定性。
- **验证**：本轮为纯文档轮，无源码和数值行为变更；已检查公式符号、
  Markdown 结构和 `git diff --check`。未运行新的物理测试，避免把文档讨论
  误报为新的数值证据。
- **文件**：`docs/superpowers/specs/2026-10-28-allocation-fixed-point-mathematics.md`、
  本日志。
- **结论**：\(A_i\) 子空间是有效的低层代数模型和预条件器，但不是完整的
  约束不动点方程；当前 exact subspace 的负结果可由缺失密度响应项解释。
  若继续实现，应采用“冻结 H 预测 + 全空间 stage-2 + 全空间残差验收”，
  并显式处理规范零空间、分支跟踪和 Schur/拟 Newton 更新；若仅需 Fe 的
  局域磁矩约束，native DeltaSpin 仍是当前首选。
- **下一步**：
  1. 实现并验证真正的 DeltaSpin 式 trial→stage-2→全空间 \(q\)→外层更新
     循环，禁止固定密度 \(q\) 直接更新外层 trust/Jacobian。
  2. 在 Fe2 上用全空间 \(q\) 的有限差分或 Broyden 更新构造
     \(J_0\) 与 \(J\) 的对比诊断，确认密度响应项的实际量级。
  3. 对 \(\sum_iA_i=I\) 的约束集合检查 Jacobian 零空间并加入规范投影；
     对 Fe2 目标扫描用 continuation 记录磁支连续性。

## 2026-10-28 (S5.13 survey review): 优化算法调研的再评估

- **完成内容**：
  1. 核对 `docs/superpowers/specs/Allocation约束优化算法调研.md`，确认其
     主体方向正确：平衡约束/缩减空间 Newton、全空间残差验收、规范投影、
     LM/continuation、多保真预测—校正。
  2. 在数学分析文档新增“再评估”一节，修正/限定了调研中的若干强断言：
     - 联合 Anderson 的正确固定点映射是
       \((\rho,\mu)\mapsto(T(\rho,\mu),\mu-\eta(q(\rho)-t))\)，不是
       \((T,q)\)；后者不动点是 \(\mu=q\)，不是约束 \(q=t\)。
     - Neumann 级数只在局部、\(T_\rho\) 谱半径小于 1 时成立；非线性
       SCF 的 Anderson/Broyden 历史不能直接充作线性响应 Krylov 子空间。
     - 统一响应成本口径为 \(C_{\rm SCF}\approx N_{\rm scf}C_H\)、
       \(C_{\rm resp}\approx\kappa C_H\)、
       \(C_J\approx n_c\kappa C_H\)，调研中两处 \(C_{\rm SCF}\) 口径不一致。
     - 固定 H 子问题只有在分支内良定义、连续且有明确预条件残差时，才可
       作为 ASPIN/非线性消除候选；不能自动继承其收敛保证。
     - 调研的 SQP 展示式漏掉了线性化状态方程；块三角预条件中
       \(\widehat S\) 应近似 \(J\) 而非 \(-J\)。
     - output space mapping 只校正零阶偏置，不能自动校正 Jacobian；
       规范投影只适用于完整的单位分解约束集。
  3. 明确性能目标（3–10 倍迭代下降、≤2× DeltaSpin）是待验证 benchmark，
     不是现有 Fe2 数据推出的结论。
- **验证**：纯文档轮，无源码/数值行为变更；公式环境 50/50 配对，
  `git diff --check` 通过。未运行新物理测试。
- **文件**：`docs/superpowers/specs/2026-10-28-allocation-fixed-point-mathematics.md`、
  `docs/superpowers/specs/Allocation约束优化算法调研.md`（只读核对）、本日志。
- **结论**：接受调研的“响应层 + 缩减外层 + 多保真 + 分支层”总体框架，
  但要把“固定 H 子问题”限定为候选生成器/预条件器；下一步应先做全空间
  残差验收与规范投影，再用 D2/D6 决定是否值得支付响应求解成本。

## 2026-10-28 (S6.2 full-residual acceptance): 固定密度预测与全空间验收解耦

- **完成内容**：
  1. 新增默认关闭的 `constraint_alloc_full_residual_accept`。开启后，
     exact 子空间的冻结密度 `Q_sub` 只作为诊断预测器：不写入 `Q_`，不推进
     `MuSolver` 的 trust/Broyden 历史，也不替换 Hamiltonian 中的已提交
     `mu`；stage-2 仍在全空间求解，`iter_finish()` 的全空间 `Q_full` 是
     唯一的外层接受依据。
  2. 新增 `MuSolver::preview_step()`：无状态地给出候选 `mu`，受当前 trust
     半径、`step_max` 和分量硬上限约束；不改变 `nsteps`、trust 计数、
     trust 半径或输入 `mu`。新增 gtest 固定该契约。
  3. exact 路径记录 `q_sub / mu_committed / mu_preview`，便于后续比较冻结
     密度预测与全空间响应；默认关闭时旧诊断路径逐位保留。
  4. 负对照验证了“把预测候选直接安装为 trial”不可行：虽然只让
     `Q_full` 评分，Fe2 外层步数仍从 6 增至 13，电子迭代从 82 增至 129。
- **验证/结果**（Fe2-bcc，4 MPI，单线程 OpenMP/BLAS/MKL）：
  - `exact=0` 基线：82 次电子迭代、6 个外层步、1984 次 hPsi、hPsi
    9.38 s、墙钟 14 s，`q=-3.800014066/+3.799903209 mu_B`，
    ETOT `-6370.610151200 eV`，最大残差 `9.68e-5 mu_B`。
  - `exact=1 + full_residual_accept=1`：85 次迭代、6 个外层步、3063 次
    hPsi、hPsi 12.01 s、墙钟 21 s，`q=-3.799949497/+3.799961372 mu_B`，
    ETOT `-6370.610151207 eV`，最大残差 `5.05e-5 mu_B`；
    `dsum_n=8.71e-11`、`dsum_m=-3.46e-15`。
  - 负对照（预测候选直接作为 trial）：129 次迭代、13 个外层步、3125 次
    hPsi、墙钟 27 s、3 次 trust 拒绝，ETOT 仍正确
    `-6370.610150858 eV`，但效率明显恶化。
  - 回归：`ctest --test-dir build -R MODULE_ESTATE_constraint` 23/23 PASS；
    `MODULE_ESTATE_constraint_mu_solver` 新增 `PreviewDoesNotCommitState`。
- **Bug/fix list**：
  1. 首版把 `mu_preview` 安装为 stage-2 trial，并声称 trust 已按全空间
     `Q` 评分；结果数学上未污染历史，但候选质量差，外层步数翻倍。改为仅
     诊断、不提交。
  2. 输入说明最初写成“trial 会被安装”，与安全实现不一致；已同步为
     “预测器只做诊断，stage-2 保持已提交 `mu`”。
- **文件**：`source/source_estate/module_constraint/mu_solver.{h,cpp}`、
  `source/source_estate/module_constraint/constraint_loop.{h,cpp}`、
  `source/source_estate/module_constraint/test/mu_solver_test.cpp`、
  `source/source_esolver/esolver_ks_pw.cpp`、
  `source/source_io/module_parameter/{input_parameter.h,read_input_item_other.cpp}`、
  `docs/superpowers/specs/2026-10-28-allocation-full-residual-accept.md`、本日志。
- **结论**：全空间残差验收基线成立，固定密度 `Q_sub` 不能直接充当外层
  proposal。exact 子空间当前仍是诊断/正确性路径，成本约为基线的 1.5 倍，
  没有加速收益；若继续优化，必须先做 `Q_sub` 的零阶偏置校正（output-space
  mapping）或直接估计完整 `J`，并在 Fe2/LiCl 上同时记录 predicted/actual
  reduction。
- **下一步**：
  1. 记录同一 `mu` 下 `Q_sub` 与 `Q_full`，估计 `b=Q_full-Q_sub`，测试
     偏置校正后的预测器能否减少外层步数。
  2. 用有限差分或 Broyden 全空间历史对比 `J0=Q_rho T_mu` 与完整 Schur 补
     `J`，量化密度响应项。
  3. 若 exact 子空间仅作 warm start，改用 DeltaSpin 式 `becp + 局域积分`
     构造 `A_i` 子空间，避免每轮重建全部矩阵。

## 2026-10-28 (S5.13): predictor 旋转修正、output-space mapping 与 D2

- **完成内容**：
  1. 修正 predictor-commit 的关键缺陷：`set_allocation_trial_mu()` 之后
     没有把 psi 旋转到 trial，stage-2 初值仍属于 `mu_start`。现在提交
     trial 后执行 `rotate_at_mu(trial)`、刷新占据数并记录
     `q_sub(trial)`，再做全空间求解。
  2. 在修正后的代码上重跑 Fe2 的 `alpha=1.0/0.5/0.25` 阻尼实验，并与
     同二进制、同输入的生产基线 `exact=0` 和安全版
     `exact=1 + full_residual_accept=1` 对照。
  3. 修正 `Q_sub/Q_full` 的配对：审计行的 `q` 属于**上一次** `mu`，不能与
     同一行打印的新 `mu` 直接配对；改为 `Q_sub(mu_k)` 对下一次外层步的
     `Q_full`。
  4. 测试零阶 output-space mapping：`Q_sub_corr = Q_sub + b_prev`，
     `b_prev = Q_full(mu_{k-1}) - Q_sub(mu_{k-1})`。
  5. 新增默认关闭的 `constraint_alloc_jacobian_probe`：在固定密度下对每个
     `mu` 分量做 `+/-1e-3 Ry` 中心差分，打印 `J0=dQ_sub/dmu`、外层
     Broyden `JB` 及 `||JB-J0||/||JB||`；探针结束后恢复 psi、占据数、
     `mu` 和 `n_alloc/m_alloc`，不改变 SCF。
  6. 删除无收益的 `constraint_alloc_predictor_commit` 与
     `constraint_alloc_predictor_damping` 输入项及求解分支；保留
     `preview_allocation_mu()` 的无状态诊断和安全版全空间验收。
- **验证/结果**（Fe2-bcc，4 MPI，单线程 OpenMP/BLAS/MKL）：
  - 生产基线 `exact=0`：82 次迭代、1984 次 hPsi、墙钟 16 s，
    ETOT `-6370.610151200478 eV`，最大残差 `1.41e-5 mu_B`。
  - 安全版 `exact=1 + full_residual_accept=1`：85 次迭代、5 次 exact
    子空间调用、3063 次 hPsi、墙钟 19 s，
    ETOT `-6370.610151207196 eV`，最大残差 `5.05e-5 mu_B`。
  - 修正后 `alpha=1.0`：129 次迭代、12 次 exact 调用、3125 次 hPsi、
    25 s，ETOT `-6370.610150858 eV`，残差 `5.52e-5`；仍明显慢于安全版。
  - `alpha=0.5`：84 次迭代、8 次 exact 调用、2178 次 hPsi、19 s，
    ETOT `-6370.610430847 eV`；比基线低 0.28 meV，落在另一状态。
  - `alpha=0.25`：186 次迭代、6 次 exact 调用、6100 次 hPsi、37 s，
    `BUDGET_FREEZE`，残差 `8.80e-4`，未通过验收。
  - output-space mapping：`b_prev` 校正只在末段略有改善，在 `mu_3`、
    `mu_4` 明显变差；`b` 在不同外层步之间变号且量级变化大。
  - D2：第一次有效 Broyden 更新后
    `||JB-J0||/||JB|| = 0.45–3.18`（第 2–5 步），远高于调研文档的
    0.1 门槛；`J0` 从约 `-20` 变到约 `-0.3`，且缺少 `JB` 的大离对角
    耦合。
  - 回归：`ctest --test-dir build -R MODULE_ESTATE_constraint` 23/23 PASS。
- **Bug/fix list**：
  1. predictor-commit 安装 trial 后未旋转 psi，导致旧 alpha 实验测的是
     “只改 Hamiltonian、不改初值”，`alpha=1.0` 的 180 次迭代/预算冻结
     是伪结果；修正后为 129 次迭代并收敛。
  2. `Q_sub/Q_full` 早期按同一审计行配对，错位了一个 `mu`；本轮的
     `b` 表已按“`Q_sub(mu_k)` 对下一次 `Q_full`”重算。
  3. 零阶 output-space mapping 不是稳定校正；没有实现为代码路径。
  4. `J0` 探针必须刷新占据数后再读取子空间可观测量，否则中心差分只含
     波函数旋转、不含 Fermi 填充变化；实现中已对 `+h`、`-h` 和恢复点
     都调用 `calculate_weights()`。
- **文件**：`source/source_esolver/esolver_ks_pw.cpp`、
  `source/source_estate/module_constraint/constraint_loop.h`、
  `source/source_io/module_parameter/{input_parameter.h,read_input_item_other.cpp}`、
  `docs/superpowers/specs/2026-10-28-allocation-full-residual-accept.md`、
  本日志。
- **结论**：修正 psi 旋转后 predictor-commit 仍无可复现收益；D2 明确显示
  冻结密度 `J0` 缺失的密度响应在量级上与全空间 Jacobian 相当，不能用
  零阶偏置或阻尼补上。该实验路径已删除，生产推荐仍是
  `exact=0 + subspace_rotation=1`。Fe2 上 allocation 约 82 次迭代/16 s，
  纯 DeltaSpin 约 13 次/4 s，效率差距没有缩小。
- **下一步**：
  1. 停止在冻结密度预测器上调参；若继续追求外层加速，进入显式响应层
     （D6/D7：`(I-T_rho)^(-1)` 的 Krylov 成本与 `J` 条件数）。
  2. 任何后续性能比较必须同时记录最终 `q`、ETOT 和磁支，避免把“换到
     另一个解”误判为加速。
  3. exact 子空间仅保留为正确性基线；若还要降低其成本，改用 DeltaSpin
     式 `becp + 局域积分` 构造 `A_i`，而不是每轮重建全部矩阵。

## 2026-10-28 (S5.14): 观测量快路径 A/B（回退）+ 子空间内层迭代扫描（证否）

- **目的**：验证批判性评估的两个效率假设：观测量门控、内层子空间迭代数。
- **观测量快路径**：把 `compute_pw_alloc_observables` 限制在"会被消费"的迭代
  （收敛 / armed ALM / inner）。Fe2 A/B：87 vs 87 迭代、ETOT 差 4e-10 eV、
  墙钟同为 27 s；计时分解 hPsi 21.4 s/3126 calls（75.8%）占主导。
  **无收益，已回退**，不进入代码。
- **内层迭代扫描**（rotation=1）：iterations=1 → 82 步 CONVERGED（复现基线）；
  iterations=4 → 180 步未收敛；iterations=8 → 200 步 RUNNING 且落到低 0.23 meV
  的另一状态；exact_subspace=1 单独 → 116 步未收敛。
- **分析**：观测量不是瓶颈；λ=0 算符快路径已存在；增加冻结密度内层更新等价于
  μ 过冲，与 D2（||JB-J0||/||JB||=0.45-3.18，缺密度响应）互相印证。
  语义问题（q=Tr[ρA_i] vs orbital-sum：同靶 ±3.8 时后者仅 ±2.93 μB）
  未解决，必须先做第 4 条闭环。
- **文件**：`docs/superpowers/specs/2026-10-28-allocation-subspace-iteration-sweep.md` 与
  本日志。代码改动（观测量门控）已回退，工作树无源码变更。
- **下一轮**：暂停性能调参；优先语义闭环（Fe2/LiCl 并列 q、onsite、Becke、
  target_l 敏感性）；若通过再时间盒评估 D6/D7 显式响应层。

## 2026-10-28 (S6.1): Allocation 语义闭环——三分解落地 + 电荷归一化缺陷

- **完成内容**：
  1. `compute_pw_alloc_observables` 增加可选输出 `n_T/n_c/m_T/m_c`（默认 nullptr，
     旧调用逐位不变），把代码内部已算的 `q_T=Tr(ρQ_i^orth)` 与
     `q_c=Tr(ρQ_cW_iQ_c)` 暴露出来；在收敛迭代打印 `ALLOC-SPLIT` 与
     `dsum_n` 分区审计（默认由 `constraint_alloc_report` 开启）。
  2. `ALLOC-PW` 报告头标注字段口径：`n_T/m_T=raw shell; n/m=Becke;
     n_c/m_c=Becke-raw`，消除"m 与 q 矛盾"的误导。
  3. Fe2 `target_l` 扫描与 LiCl 电荷对照，确定 allocation 坐标语义。
- **验证/结果**（Fe2-bcc，4 MPI，目标 ±3.8 μB）：
  - l=2：82 步 CONVERGED，ETOT -6370.610151；`ALLOC-SPLIT`：
    `m_T=-3.59852, m_c=-0.201498, m=-3.80001` = 审计 `q=-3.800013938`；
    两原子 `sum_m=tot_mag`。`m_T` 与原始投影相同 ⇒ 正交化不改变子空间迹，
    `q` 与壳层矩的差全部来自互补。
  - l=0/1/3：原始投影 ≈0，残差 0.6–1.2 μB，200 步 RUNNING ⇒ 目标集必须
    承载目标量（Fe 自旋须 d）。
  - LiCl（delta=0，同一自由密度）：Becke=3.0959 固定；allocation q 随
    l=0/1/2 为 2.948/3.085/3.028；原始 n_T=2.00/0.74/0.00（Li 无 d）。
  - DeltaSpin 同靶：13 步、ETOT -6369.985258，与 allocation 差 0.625 eV；
    二者约束不同算符，能量不可直接比较。
- **Bug/fix list（新发现，未修）**：Fe2 两片段完整划分下
  `sum_n=32.3764 vs nelec=32`（`dsum_n=+0.376351`），而 `sum_m` 精确；
  误差自旋对称 ⇒ 互补积分 `∫w|Q_cψ|²` 的归一化与 `⟨φ|ψ⟩` 不一致，
  电荷通道存在 ~1.9% 系统误差。与 kpar 无关（kpar=1/2 相同）。
  修复前 charge allocation 不得进入生产；`dsum_n` 已作为回归守卫打印。
- **回归**：`ctest -R MODULE_ESTATE_constraint` 23/23 PASS（83.9 s）。
- **文件**：`module_pwdft/op_pw_alloc.{h,cpp}`、`module_pwdft/alloc_pw_report.cpp`、
  `esolver_ks_pw.cpp`、`docs/superpowers/specs/2026-10-28-allocation-semantic-closure.md`、本日志。
- **下一轮**：修互补归一化（目标 `|dsum_n|<1e-8`）；之后才评估 charge allocation 与性能。

## 2026-10-29 (S6.2): Allocation drho 平台期根因（mixing 历史陈旧）+ 修复

- **诊断**：Fe2 allocation 82 步 vs DeltaSpin 13 步。逐迭代 drho 显示：
  μ=0 参考相 14 步干净收敛；每次外层 μ 移动后 drho 出现 7–9 步**恒定平台**
  （6.6e-4 / 2.2e-2 / ~3e-6），随后突然坍缩。
  根因：allocation 外层路径 μ 移动后未重置 Broyden/DIIS 历史（只有 INNER/
  trust 回退会重置）；μ 改变的是非局域算符，旧逆 Jacobian 外推成极限环，
  直到窗口滚出。
- **修复**：`outer_step` 的两个 μ 步分支在 `allocation_mode_ && mu_!=mu_before`
  时置 `trust_rollback_pending_`（复用 esolver 一次性 mixing-reset 通道）；
  新增单测 `AllocationMuMoveRequestsMixingReset`。
- **A/B**（Fe2，4 MPI，同机同构建）：
  - 修复前：82 迭代 / 19 s / ETOT -6370.6101511942 / 平台 7–9 步；
  - 修复后：**55 迭代 / 15 s** / ETOT -6370.6101512101（同态，差 1.6e-8 eV）/ 平台消失；
  - DeltaSpin：13 迭代 / 2 s / -6369.985258（不同约束态，0.625 eV）。
- **回归**：23/23 PASS。
- **分析**：修复后 55 ≈ 6 次外层 × ~9 次 SCF；剩余差距需显式响应层
  （D6/D7）或密度感知的内层 μ 更新；单次 hPsi 仍为 DeltaSpin 的 2.2×。
- **文件**：`module_constraint/constraint_loop.{h,cpp}`、
  `test/constraint_loop_test.cpp`、`docs/superpowers/specs/2026-10-29-allocation-mixing-reset-diagnosis.md`、本日志。
- **下一轮**：① 响应层时间盒；② 电荷互补归一化（dsum_n=0.376）；③ hPsi 单步成本。

## 2026-10-29 (S6.3): trial 早停（负结果，已回退）+ fold_potential（正结果，默认开启）

- **R-A trial 早停**：逐迭代监测 allocation 自旋矩相对 trial 锚点的塌缩
  （|q|<0.7|q_anchor| 且锚点已入约束区），触发 `MuSolver::reject` 回退并缩
  trust；单测通过。Fe2 上 guard 在 outer_step=2 正确触发（2.66 vs 3.83），
  但结果 **200 步 RUNNING**（比 55 步更差）。原因：中止 SCF 只恢复 μ、不恢复
  密度，坏支密度使重试更慢；**收敛后 trust 拒绝**才是正确机制。已回退。
- **fold_potential 正结果**：同二进制 55 步、ETOT 逐位一致；
  hPsi 10.80 s/1543（7.00 ms）→ 6.06 s/1543（3.93 ms，**1.78×**），
  墙钟 16→13 s；相对 DeltaSpin 单次 hPsi 仅 1.17×（门槛 <1.5×）。
  LiCl charge 前后 q/ETOT 完全相同。默认值改为 **true**（INPUT 说明同步）。
- **剩余差距**：迭代 55 vs 13（4.2×）几乎全部是外层步数；单步成本已达标。
- **回归**：23/23 PASS（构建中的 elecstate/charge 链接错误为既有无关问题）。
- **文件**：`source_io/module_parameter/{input_parameter.h,read_input_item_other.cpp}`、
  `docs/superpowers/specs/2026-10-29-allocation-outer-efficiency-fold-and-trial-abort.md`、本日志。
- **下一轮**：① 电荷互补归一化（dsum_n=0.376，优先）；② 响应层按 D6/D7 时间盒
  只针对"已接受步数/尾巴"，分支跳变靠 continuation/更小 trust。

## 2026-10-29 (S6.4): 电荷互补归一化根因 = 复 k 正交化共轭约定不一致

- **诊断**：Fe2 两片段划分 `dsum_n=+0.376`。新增 `sum_n_T_all / sum_band_norm /
  sum_real_norm` 三项审计：目标行全部归属（11.8625）、band norm 精确=32、
  G/实空间互补范数一致（20.5139）⇒ **投影恒等式被破坏**，不是归一化常数。
- **数值实验**（随机复 Hermitian，2×2）：约定 C（`phi_orth=conj(G)φ`，
  `overlap=G raw`）给出精确投影与分区恒等式（1e-15）；现行约定 A（`Gφ` 配
  `conj(G)raw`）是**共轭投影**，Γ 点（实 G）不可见 → Fe2 广义 k 暴露。
  新增单测 `HermitianInvSqrtIdentity` 确认 `herm_inv_sqrt` 本身正确。
- **尝试与回退**：把两个 helper+导数切到约定 C 后分区立刻正确
  （`dsum_n=-3.6e-11`），但 Fe2 首次 μ 注入后 drho 爆到 2.6e49、exit 1 ⇒
  operator/force 路径仍有不一致配对（已确认 `build_band_force_data` 用
  `conj(G)raw` 配 raw φ）。为避免分支发散，已回退 helper 约定切换；
  **保留诊断输出与单测**；Fe2 恢复 55 步收敛、`dsum_n=0.376`。
- **回归**：23/23 PASS。
- **文件**：`module_pwdft/op_pw_alloc.{h,cpp}`（诊断+Parseval 守卫）、
  `esolver_ks_pw.cpp`（审计行）、`test/alloc_linalg_test.cpp`、
  `docs/superpowers/specs/2026-10-29-allocation-charge-normalization-root-cause.md`、本日志。
- **下一轮**：盘点全部 ST_inv_root/phi_orth/raw 配对；统一到约定 C（value/
  operator/subspace/force/stress）；加复 k 投影/单位分解矩阵级回归；
  重跑 Fe2（|dsum_n|<1e-8）、LiCl、力/应力 FD。修复前 charge allocation 不生产。

## 2026-10-29 (S6.5): 复 k 共轭约定修复（约定 C）——电荷分区精确

- **修复**：按根因报告把正交化统一到约定 C：`phi_orth=conj(G)φ`、
  `overlap=G raw`、导数 `d(phi_orth)=conj(G)dφ+conj(dG)φ`、`d(overlap)=dG raw+G d_raw`。
  覆盖 value（`orthogonalize_pw_overlaps`）、phi/vphi（`build_pw_alloc_orthogonal_phi`、
  `vphi_orth`）、force（`build_band_force_data` 改用 phi_orth+G raw）、以及单测解析导数。
- **验证**：
  - Fe2：**CONVERGED 63 步**，`dsum_n=+0.376 → 8.57e-11`；目标+互补=32；
    `sum_band_norm=32`；末态 ETOT -6370.603964（坐标修正后的不同约束态）。
  - LiCl（Γ）：`q=2.947887372`、ETOT -643.9756523800 **逐位不变**。
  - H2O allocation 力 FD：F_FD(z)=-5.668 vs 解析 -5.669 eV/Å，差 0.001
    （判据 0.0129，13×）；力路径自洽。
  - `ctest -R MODULE_ESTATE_constraint` **23/23 PASS**（含更新约定的
    `AllocationOperatorDerivativeDecomposition`）。
- **分析**：charge allocation 的分区正确性障碍解除；观测量改变导致 Fe2 末态
  移动 6.2 meV、m_T 由 ±3.60 变 ±3.70，语义闭环表需以修复后数值更新；
  性能 63 步（同量级，外层步数仍由缺响应层主导）。
- **文件**：`module_constraint/alloc_pw.cpp`、`module_pwdft/op_pw_alloc.cpp`、
  `test/alloc_pw_test.cpp`、`docs/superpowers/specs/2026-10-29-allocation-complex-k-conjugation-fix.md`、
  `2026-10-29-allocation-charge-normalization-root-cause.md`（状态标注）、
  `2026-10-28-allocation-semantic-closure.md`（数值更新提示）、本日志。
- **下一轮**：更新语义闭环数值/target_l 扫描；补多片段/非共线/kpar>1 的
  Σq=N 集成回归；性能转响应层/continuation。

## 2026-10-29 (总结): 开发进展与各轮分析汇总

- 新增 `docs/superpowers/specs/2026-10-29-allocation-development-summary.md`：
  从 M1–M4 到统一分配 S0–S6 的时间线、各轮假设/证据/结论（语义闭环、效率、
  电荷归一化根因与修复）、当前状态（63 步/11 s、4.29 ms/hPsi、dsum 8.6e-11）、
  方法论总结与下一步（λ 同伦、1e-5 诊断、响应层）。
- 下一轮：实现 λ 同伦（`A_i(λ)=Q_i+λQ_cW_iQ_c`）并做 Fe2 λ=0/0.5/1 A/B。

## 2026-10-29 (S6.6): λ 同伦（先投影后补偿）实验——负结果

- **假设**：`A_i(λ)=Q_i+λQ_cW_iQ_c`，先 λ=0（仅正交化目标壳层，DeltaSpin 类）
  再 λ→1；Fe2 的 q_c 仅占 5.6%，预期外层步数 63→25–35。
- **结果**（Fe2，rotation=0 以隔离算符）：
  - λ=0：**200 步 RUNNING**，45 次 trust 拒绝、半径→1e-8、末残差 0.10；
  - λ=0.5：119 步 CONVERGED（11 次拒绝）；
  - λ=1：63 步 CONVERGED（1 次拒绝，基线）。
- **分析**：趋势与预期相反——去掉局域互补势后，纯 rank-5 非局域投影对当前
  outer + 局域密度 mixing 是更难的固定点；DeltaSpin 快是因为它有自己的内层
  λ 循环+子空间对角化，不是投影算符本身容易。
- **处置**：保留 `constraint_alloc_complement_ramp`（默认 1.0，行为不变）作为
  实验开关；加守卫（ramp≠1 时禁止 subspace rotation，该路径不携带 λ）。
  性能主路线回到响应层/continuation。
- **回归**：23/23 PASS。
- **文件**：`input_parameter.h`、`read_input_item_other.cpp`、`constraint_io.{h,cpp}`、
  `op_pw_alloc.cpp`、`docs/superpowers/specs/2026-10-29-allocation-complement-ramp-experiment.md`、
  `2026-10-29-allocation-development-summary.md`（更新）、本日志。
- **下一轮**：响应层时间盒或 continuation；补多片段/非共线/kpar>1 分区审计。

## 2026-10-29 (S6.7): 响应层（全空间 FD Jacobian）时间盒——负结果

- **实现**：`LoopPhase::FD_PROBE` + `MuSolver::{seed_jacobian,newton_seed}`；
  参考相后对每个约束分量跑 `μ=+h e_i`（h=0.005 Ry）SCF 探针，构造含密度
  响应的全空间 J，再 Newton 起步。开关 `constraint_alloc_fd_jacobian`（默认 false）。
- **首版缺陷**：FD_PROBE 分支未检查 `conv_esolver`，每次迭代记录一列 →
  J 来自未收敛密度，148 步/26 外层步。已加守卫（只在真实收敛时推进）。
- **结果**（Fe2，rotation=0）：修复后 **116 步 / 24 s**（参考 14 + 探针 15+13 +
  外层 74）vs 基线 **63 步 / 11 s**。探针各需完整 SCF（J~−22，ΔQ~0.1）；
  Newton 种子 c1 偏 30%，随后仍需 8 个外层步。
- **结论**：FD probe 版响应层为负，保留为"精确 J"诊断基准（默认关闭）；
  真正响应层需线性化 SCF（新能力）；分支偏离另需 continuation。
- **回归**：默认路径 Fe2 63 步 / `dsum_n=5.1e-11`；23/23 PASS。
- **文件**：`input_parameter.h`、`read_input_item_other.cpp`、`constraint_io.{h,cpp}`、
  `constraint_loop.{h,cpp}`、`mu_solver.{h,cpp}`、
  `docs/superpowers/specs/2026-10-29-allocation-fd-response-layer.md`、summary（更新）、本日志。
- **下一轮**：性能收尾（接受 63 步基线）或 continuation；补语义表/多片段回归。

## 2026-10-29 (S6.8): 性能收尾 + 语义表更新 + 分区回归

- **性能收尾**：接受 63 步 / 11 s 为 allocation 实用基线；可低成本拿到的
  收益已全部拿到（mixing 82→63、fold 1.78×、只读 1.08×）；预测器/内层/
  trial 早停/λ 分段/FD 响应层均实测为负并归档；剩余需线性化 SCF（另立项）。
- **语义表更新**（约定 C 修复后，Fe2 l=2）：
  `q=-3.80009/+3.79998`、`m_T=-3.58584/+3.58729`、`m_c=-0.21425/+0.21269`、
  Becke `-2.80822/+2.80811`；`q=m_T+m_c`；ETOT -6370.603964（较修复前移 6.2 meV）。
- **分区回归**：kpar=2 `dsum_n=5.1e-11`、kpar=1 `2.7e-12`；两者 ETOT 逐位一致；
  `target_l` 扫描 l=0/1/3 仍 200 步 RUNNING，只有 l=2 可达 ±3.8（结论不变）。
- **文件**：`docs/superpowers/specs/2026-10-28-allocation-semantic-closure.md`（§3.6）、
  `2026-10-29-allocation-development-summary.md`（性能收尾）、本日志。
- **下一轮**：语义/回归已闭环；后续为独立项目（线性化 SCF / continuation）或
  allocation 生产化（多片段集成用例、charge 模式）。

## 2026-10-29 (S6.9): 更正 DeltaSpin/Mulliken 对齐 + 空掩码守卫

- **更正**：此前"DeltaSpin 投影 vs Mulliken 差 1.4 μB"是**错误对比**——我的
  LCAO DS 输入缺 `sc`，约束掩码全零，DeltaSpin **静默不约束**，Mulliken 停在
  free 值 ±2.404。单分量 `mag` 经 `read_atoms_helper.cpp:286-305` 已写入
  `m_loc_.z`，目标值本身正确。
- **正确输入**：`mag 0 0 3.8 sc 0 0 1`。LCAO DS（含 `sc`）目标 ±3.8 时
  Mulliken 升到 ±3.63（600 步仍未完全收敛；目标 ±3.8 在 LCAO/NAO 投影下偏难）；
  PW DS（`fe2_bcc_ds`，`sc 1 1 1`）13 步收敛到末态原子矩 ±3.8001（有效基准）。
- **判决**：projector/布居家族（DeltaSpin≈Mulliken≈allocation q，3.6–3.9）一致；
  **Becke 空间矩（2.8–2.9）是离群口径**。此前"allocation q 不是原子矩"作废。
  效率对比（63 vs 13，4.85×）不受影响（DS 基准有效）。
- **守卫**：`init_sc` 增加检查——`sc_mag_switch` 开且所有 `constrain_` 为零时
  输出 WARNING（写入 `warning.log`），提示补 `sc i j k`；非致命（控制输入可
  合法地"DS 开但无约束"）。
- **文件**：`source/source_lcao/module_deltaspin/init_sc.cpp`、
  `docs/superpowers/specs/2026-10-29-allocation-ds-mulliken-alignment.md`、本日志。
- **下一轮**：用正确的 `sc` 格式把 LCAO DS 跑到收敛（当前 3.63 vs 3.8）；语义表
  统一为"同态同口径"三列（projector/Mulliken/Becke）。回归：17_DS_DFTU 参考
  用例无 `sc` 仍只多一条 warning，结果不变。

## 2026-10-30 (S6.10): LCAO@3.8 残差地板诊断 + 测试上限 100 步

- **问题**：LCAO DS 目标 ±3.8 跑 600 步不收敛，PW 同目标 13 步收敛。
- **诊断**：λ 内层在 3.8 也**收敛**（`Meet convergence`，RMS~5e-5<sc_thr，
  每步 `inner=1`）；卡住的是**外层电荷 SCF**——3.8 态电荷残差稳定在
  ~1e-5（`scf_thr=1e-8`），而 target 3.0/5.0 能在 26/19 步降到 <1e-8。
  调混合（`mixing_beta 0.3`/`mixing_beta_mag 0.6`/`ndim 12`）只把残差
  降到 ~2.8e-6，仍有地板。非基组上限（5.0 可达 Mulliken 4.47）。
- **结论**：3.8 的 LCAO 态物理上已收敛（ETOT 稳定 ~1e-4 eV、`|M|` 恒定
  7.2167），只是电荷密度达不到 1e-8；对照表应改用 `scf_thr 1e-5` 或标注
  "电荷残差地板"，或改在 PW 做 3.8 对比。
- **策略**：测试上限 **100 步**（用户指示），不再设 `scf_nmax 600`。
- **文件**：`docs/superpowers/specs/2026-10-30-lcao-ds-3.8-scf-plateau.md`、
  `2026-10-29-allocation-ds-mulliken-alignment.md`（更正表注）、本日志。
- **下一轮**：对比表统一口径；3.8 残差地板根治列为独立课题。

## 2026-10-30 (S6.11): 3.8 异常点定位 + 修法穷举

- **target 扫描（1e-8，≤100 步）**：3.2/3.4/3.6/4.0/4.2 均 19–21 步收敛
  （drho<1e-8），**只有 3.8 不收敛**（drho 4.3e-6）；Mulliken 随 target 平滑
  （3.6→3.50、4.0→3.77、4.2→3.91），3.8→3.6323 落在趋势线上。3.8 是
  **孤立异常点**，非区间、非基组上限、非 λ 问题。
- **修法穷举**：`scf_thr 1e-5` → **14 步收敛**、Mulliken 3.6323；`smearing 0.02`
  无效；阻尼混合（beta 0.1/mag 0.5/ndim16）只压到 2.2e-6；`plain` 混合 NaN；
  `sc_thr 1e-5` 无效；LCAO `init_chg file` 热启动不可用（read_rhog 是 PW 格式）。
- **结论**：3.8 态物理量稳定，存在稳健电荷残差地板；对比用例改用
  `scf_thr 1e-5`（14 步、Mulliken 3.6323），并在表中标注。600 步不再使用。
- **文件**：`docs/superpowers/specs/2026-10-30-lcao-ds-3.8-scf-plateau.md`（§7）、
  本日志。
- **下一轮**：按此口径更新三口径对比表；3.8 残差地板来源（近简并/费米面钉扎）
  列为独立课题。

## 2026-10-30 (S6.12): 3.8 真根因 = k 点采样不足（推翻阈值修法）

- **推翻 S6.11 的"残差地板/放宽 scf_thr"结论**：从 DS 外层轨迹看，3.8 的
  `Mi→3.7991`、`λ→-1.6205` 早已恒定（约束精确满足）；不收敛的只是固定 λ 下的
  电荷 SCF——β=0.4 时残差 4e-6~1.3e-5 **非单调振荡（极限环）**，β=0.1 时平台
  2.2e-6；而 3.6/4.0 单调降到 8e-9。
- **决定性实验**：2×2×2（4 个 k 点）下 3.8 跑 600 步不收敛；换 **4×4×4**
  后 **27 步收敛**（drho 5.4e-9，Mulliken 3.7345，ETOT -6777.1780）。
- **数学解释**：金属电荷固定点映射 `ρ'=F(ρ)` 的谱半径由费米面 k 采样决定；
  2×2×2 下 M=3.8 态费米能级落在部分占据/近简并处，`F'` 出现模长≈1 的分量 →
  极限环。加密 k 网格使 `F'` 收缩。
- **推论**：PW(2×2×2) 13 步 vs LCAO(2×2×2) 600 步**不是算法效率对比**（PW 容忍
  欠采样）；公平对比须同 k 网格。`scf_thr/mixing/smearing` 调参只掩盖问题。
- **文件**：`docs/superpowers/specs/2026-10-30-lcao-ds-3.8-kmesh-rootcause.md`、
  `2026-10-30-lcao-ds-3.8-scf-plateau.md`（顶部加更正注）、本日志。
- **下一轮**：金属 DS 用例改用 ≥4×4×4；三口径对比表在 4×4×4 上重做。

## 2026-10-30 (S6.13): 稳定性分析——近零模/临界稳定/判据错配

- **用户质疑成立**：换 k 网格是"离散化正则化"，非算法修复，迁移性差。
- **证据**：target 3.8、2×2×2、β 扫描 0.02–0.4：（a）β=0.1 时 **|ΔE|~1e-9 eV
  已物理收敛，但 Δρ 恒 2.2e-6**；（b）β=0.02 时 Δρ 以 ~0.98/步缓慢衰减；
  （c）β≥0.05 呈 2-周期（|ΔE| 振荡到 1e-4）。→ 存在一条**近零曲率密度方向**。
- **排除参数**：电荷 Kerker（默认已开）、自旋 Kerker `gg0_mag=1`、β_mag 0.7/1.6
  均无效；无任何 β 能达 1e-8 → 不是参数问题，是**混合迭代对近零模临界稳定**。
- **归因**：DS λ/Mi 稳定（内层每步 `<sc_thr`）；不稳定的是**外层电荷 SCF +
  以 Δρ 为判据**。粗 k（4 点）在 M=3.8 态造出近零模，3.6/4.0 没有。
- **可迁移修法**：①正则化混合（Tikhonov/模型介电/Newton/Anderson）；
  ②物理判据（|ΔE|+‖Mi−target‖，而非 ‖Δρ‖）；③若为真实软模则显式研究。
- **文件**：`docs/superpowers/specs/2026-10-30-scf-near-null-mode-stability.md`、
  本日志。
- **下一轮**：实现正则化混合或物理判据，在本 3.8 用例上验证"≤100 步、Δρ<1e-8"。

## 2026-10-30 (S6.14): 混合正则化的数学原理与可行性判断

- **推导**（详见 `2026-10-30-mixing-regularization-math.md`）：固定点混合的
  特征值 `μ=1−β(g−1)`。`g≈1` 为近零模（`F−I` 近奇异）；Newton/Broyden 的
  `δρ=−r/(g−1)` 在 `g→1` 时，若有偏移 `r=ε≠0` 则发散（2-周期/放大来源）。
- **Tikhonov 结论**：`δρ=−(g−1)r/[(g−1)²+λ_reg]`。自洽无偏移时修正被压掉、
  误差保留（停滞）；有偏移时残余被压到 `r'=ελ_reg/[(g−1)²+λ_reg]`，
  **`g=1` 时残余 `r'=ε` 完全不变**。→ 正则化只把"发散"变"有界停滞"，
  **不能把真零模的残余降到 0**。
- **判断**：对 β=0.4 的 2-周期值得（对症）；对 3.8"能量已收敛、Δρ 卡 2.2e-6"
  **单靠正则化不够**（只能到 ελ_reg），不值得作为首要方案。预条件只有在近零模
  是"混合度量"造成时才有效；若为真物理/表示零方向则无效。
- **建议顺序**：①低成本诊断 ε 来源（λ 抖动 vs 占据跳变）；②优先实现
  物理判据（|ΔE|+‖Mi−target‖）；③仍 2-周期再加正则化；④停止用 k 网格/
  `scf_thr` 当修复。
- **文件**：`2026-10-30-mixing-regularization-math.md`、本日志。

## 2026-10-30 (S6.15): 近零模诊断完成（排除 λ/占据/DMR 三个来源）

- **诊断 1（冻结 λ）**：把收敛 λ（Fe1 -1.62048、Fe2 +1.62178 eV/uB）写入 STRU、
  `sc_scf_thr_mode off`（内层 0 次）→ **仍以相同方式失败、同 ETOT/磁矩**
  （-6775.890538、Mulliken 3.6323）。→ **非 λ 驱动**。
- **诊断 2（占据/带隙）**：3.8@2×2×2 最小带隙 **1.56 eV、占据全整数**（失败态）；
  收敛的 3.6 反而弱金属（有分数占据）。→ **非占据跳变驱动**；也说明 4×4×4
  修复不是靠平滑占据。
- **诊断 3（DMR/restart 混合）**：`mixing_dmr=1`+restart 与 `=0` **逐位相同**
  （Δρ 平台 2.1e-6）。→ 非简单网格/DMR 表示问题。
- **结论**：近零模是固定外势 SCF 映射 `F(ρ)` 的**真近奇异方向（g≈1）**；
  物理量（E、Mi、带隙、占据）已收敛，Δρ~2e-6 沿该方向几乎不改变能量。
- **修法判定**：正则化只能到 `ε λ_reg`（ε 为真零模残差，非驱动偏移）→
  **确认不值得作首要方案**；加密 k 网格是离散化 workaround；**首选物理判据**
  （|ΔE|+‖Mi−target‖），但需改判定逻辑（现有 `scf_ene_thr` 仍是 Δρ 主导）。
  待补：该零模是否影响力/应力。
- **文件**：`2026-10-30-near-null-mode-diagnosis.md`、本日志。
- **下一轮**：实现"近零模停滞 + 物理量收敛"判据（方案 A），或投影零模（方案 B）；
  并在 3.8 用例上核对力。

## 2026-10-30 (S6.16): 绝缘态问题——粗 k 假带隙/亚稳分支

- **问题**：带隙态是否 DS 不可调？是否该禁止/报错？一直绝缘还是收敛后变金属？
- **证据**：σ=0.01、2×2×2 下 E_F=11.99 eV 稳定落在 HOMO 11.63/LUMO 13.60 的
  1.56 eV 带隙内（全程绝缘、从不收敛）；**4×4×4 下最小带隙仅 0.147 eV**；
  增大 σ：0.03 Ry→21 步收敛（18 个分数占据）、0.05 Ry→20 步收敛（24 个）。
  → 1.56 eV 是**粗 k 假带隙**，失败态是**亚稳绝缘分支**，收敛解为金属。
- **结论**：①DS 约束**局域投影矩**，绝缘体可调（本例 Mi→3.7991）；不可调的是
  **总磁矩**（量子化）。故**不应按"绝缘"禁算**（FeO 等 DS 主力用例就是绝缘体）。
  ②应加"目标不可达"守卫（λ 发散/触顶）+ "疑似假带隙"警告（停滞+大带隙→提示
  加密 k 或金属初猜）；增大 σ 仅是识别/逃逸手段，非生产修复（改变自由能/力）。
  ③"一直绝缘还是收敛后金属"：σ=0.01 下**一直绝缘且不收敛**，而**收敛解是金属**
  → "绝缘"是陷住的亚稳分支。
- **修正 S6.15**：近零模存在于该假绝缘分支；带隙（及其真伪）正是关键，
  "与占据无关"需限定在 σ=0.01 的末态快照。
- **文件**：`2026-10-30-insulator-question-diagnosis.md`、
  `2026-10-30-near-null-mode-diagnosis.md`（顶部更正）、本日志。
- **下一轮**：用金属分支热启动验证 3.8@2×2×2；实现上述两个守卫。

## 2026-10-30 (S6.17): 算法研究总报告（假绝缘分支/近零模/判据）

- **整合成一份权威研究文档** `2026-10-30-deltaspin-scf-stability-research.md`：
  现象 → 因果链（粗 k 假带隙 → 亚稳绝缘分支 → 电荷近零模 → 混合临界稳定/2-周期）
  → 数学（`μ=1−β(1−g)`；Broyden `δρ=−r/(g−1)`；Tikhonov 只能压成有界平台）
  → 诊断证据（λ 冻结、占据/带隙、DMR、smearing、k 加密）→ 物理结论（DS 约束
  局域投影矩、绝缘体可调、总磁矩量子化）→ 可迁移修法排序 → 复现信息 → 开放问题。
- **修正**：`2026-10-30-mixing-regularization-math.md` 中 μ 推导的符号笔误
  （`M=(1−β)I+βF'`，`J=I−F'`，`μ=1−β(1−g)`）。
- **核心可迁移结论**：
  1. 失败不是 DeltaSpin 约束（Mi/λ 精确收敛），是外层电荷 SCF 在**粗 k 假带隙
     诱导的亚稳绝缘分支**上的近零模。
  2. 不应按"绝缘"禁算；应守卫"目标不可达/λ 发散"，并对"停滞+大带隙"给出
     假带隙分支警告。
  3. 加密 k / 金属初猜 > 物理判据 > 正则化混合（不足）> 展宽/放宽阈值（仅诊断）。
- **下一轮**：金属分支热启动验证；实现两个守卫；核对该零模是否影响力。

## 2026-10-30 (S6.18): 对齐 ORCA MBIS 的方案

- **代码现状核对**：`WeightType::HirshfeldPeriodic` 已是"每原子 s 型 pro-density
  + 周期镜像 + C2 窗口 + 导数"的 stockholder 分区，但 pro-density 是**固定
  Gaussian**（`σ=max(radii,0.25)`、`q=zv`），**不迭代、无 KL、无多极**；
  `weight_grid.h` 明确"密度不进入权重"。
- **与 MBIS 差距**：①Slater vs Gaussian；②固定参数 vs KL 迭代的布居+展宽；
  ③仅单极 vs 单极+偶极+四极；④几何权重 vs 密度依赖（→需外层迭代/力的分区响应）。
- **方案**（`2026-10-30-mbis-alignment-plan.md`）：
  - Phase A（建议先做）：只读 MBIS 观察量——Slater s 迭代 + KL + 多极积分，
    与 ORCA（`MBIS_LARGEPRINT`）在 H2O/LiCl 上对照；不动约束/力。
  - Phase B（按需）：MBIS 权重作为约束（冻结分区近似 + 外循环），可加
    电荷/自旋/**原子偶极**约束；力用冻结 HF + 显式 `∂w/∂R` + 响应修正。
  - Phase C（高风险）：`∂w/∂ρ` 自洽 Jacobian、四极/cMBIS，仅按需。
- **结论**：值得做、脚手架已 70%，但**不替换**现有 allocation/DeltaSpin；
  MBIS 是纯空间 AIM（spin-MBIS≈Becke 口径），与投影矩不可混用。
- **文件**：`2026-10-30-mbis-alignment-plan.md`、本日志。

## 2026-10-30 (S6.19): MBIS 原型实现 + LiCl(LCAO) 三方案对比

- **实现**：`tools/mbis_prototype.py`（Python 只读，读 ABACUS `chg.cube`）：
  Slater s pro-density，按 MBIS 的布居+均值半径迭代（`N=∫ρ_A`、`ζ=3N/∫rρ_A`），
  输出电荷/原子偶极/分子偶极。LiCl(LCAO, delta=0) 192³ 网格，~49 步收敛，
  ΣN=10.00003。
- **结果（同一自由密度）**：Li 净电荷 MBIS **+0.955**、Mulliken **+0.517**、
  Allocation(LCAO,l=0/1/2) **−0.083**（`n=3.0833` 与 target_l 无关）。
  MBIS 原子偶极：Li 0.015 D、Cl 2.807 D；`μ_mol` 重建 **6.48 D**，
  接近气相实验 ~6.3 D；Mulliken 点电荷仅 ~5.0 D。
- **分析**：差异主因是 pro-density 宽度（MBIS 把 Li 优化到 ζ=4.6 紧凑、Cl 弥散
  → Li⁺；Becke/allocation 固定半径 → Li 近中性）。三者语义不同、不可互换；
  allocation `q`≈Becke 电子数、非净电荷。LCAO allocation `n` 对 target_l 不变，
  与修复前 PW 的 l 依赖（2.948/3.085/3.028）不一致 → PW 侧需复查旧归一化残留。
- **文件**：`tools/mbis_prototype.py`、
  `docs/superpowers/specs/2026-10-30-mbis-prototype-licl-comparison.md`、本日志。
- **下一轮**：移植为 C++ 只读观察量并与 ORCA 对照；重查 PW target_l 不变性。

## 2026-10-30 (S6.20): 公式级分析——allocation 偏离 MBIS 的原因与对齐

- **代码确认**：`alloc_lcao_report.cpp:375-404` 的 `n_tot=Tr[ρW_i]`（纯空间权重，
  与 target_l 无关）、`n_c=n_tot−n_T`（差，非算符互补）；
  `alloc_constraint_lcao.cpp:178-182` 约束**必须≥1 目标轨道**（纯空间约束不可用）。
- **差异三源**（按贡献）：(A) pro-density 宽度（主因，~1 e：固定 Gaussian/Becke
  vs MBIS 迭代 Slater，Li ζ=4.60 紧凑）；(B) 权重是否依赖密度（几何固定 vs
  随 ρ 自洽）；(C) 轨道投影 `Q_i`（基组依赖、非局域，影响**约束算符**而非报告总量，
  对电荷多余，适合磁壳层矩）。
- **对齐步骤**：①去投影（`A_i=W_i`，放开零目标限制）；②`W_i→w^MBIS`（Slater +
  KL/均值半径迭代），则 `q_i=∫w^MBISρ≡MBIS`；③加外层迭代（密度依赖权重）+
  冻结分区力；④多极输出。→ 预期 LiCl Li 由 3.0833 变为 2.0447（与原型一致）。
- **取舍**：按观测量拆分——电荷用纯空间 MBIS；自旋/壳层用投影或 spin-MBIS；
  混合 allocation 仅用于"壳层+空间互补"建模，不追求与 MBIS 数值一致。
- **文件**：`2026-10-30-allocation-vs-mbis-formula-analysis.md`、本日志。

## 2026-10-30 (S6.21): MBIS 对 Fe 的有效性 与 轨道分离（概念/公式）

- **结论**：①MBIS 对 Fe 有效（电荷/多极/**空间自旋** `m_A=∫w_A m`），但给的是
  **空间盆量**，不等于 onsite d 投影（预计 ~2.8–3.2 vs ~3.7–3.8）。②标准 MBIS
  **不分解 l**（s-only、纯实空间）；要分离轨道贡献需再加"**盆内 l 投影**"：
  `n_{A,l}=∫w_A ρ_l`、`m_{A,l}=∫w_A m_l`（`ρ_A=w_Aρ` 上的球谐/NAO 投影）。
- **为什么混合方案 Fe 行、LiCl 不行**：Fe 上 `q` 由 d 投影主导（互补仅 ~5.6%），
  混合≈投影；LiCl 上主导的是固定 Gaussian/Becke 空间权重（Li 偏宽）→3.08 e，
  且 Li 4s 弥散投影偏置 → 既非 MBIS 也非 Mulliken。
- **建议架构（两步）**：MBIS 定原子间空间归属（电荷/偶极/ESP/空间自旋）+
  盆内 l 投影定壳层贡献；`Q_i` 仅保留给需要 XMCD 口径的场合。盆内 l 投影
  （作用于 `ρ_A=w_Aρ`）比 `Q_i`（作用于全体系、跨盆、基组依赖）更干净。
- **验证计划**：Fe2 输出 `chgs1/2.cube` → MBIS 电荷/空间自旋 vs Becke/Mulliken/
  投影；再加盆内 d 投影 vs 投影；LiCl 做 s/p 投影；与 ORCA 对照。
- **文件**：`2026-10-30-mbis-feasibility-fe-and-orbital-separation.md`、本日志。

## 2026-10-30 (S6.22): Fe2 MBIS 测试（四口径对比）

- **设置**：Γ-only LCAO Fe2 自由态（delta=0 打印 ALLOC、target_l=2、out_chg/out_mul），
  ETOT=-6787.961875；同一密度下 MBIS/Becke/d投影/Mulliken 对比。
- **工具修复**：`tools/mbis_prototype.py` 支持**一般体素矩阵坐标**、周期镜像
  `--images N`、同种原子对称化 `--symmetrize`（bcc 常规胞必需）；LiCl 回归逐位不变。
- **结果（Fe1 自旋）**：**MBIS 2.647** < d投影 2.985 < Mulliken 3.082；
  Becke 2.285。MBIS 电荷 16.00/16.00（中性）、ζ=1.08、ΣN=32、Σm≈0。
- **结论**：MBIS 对 Fe **有效**（电荷/空间自旋良定义）；其自旋是**空间盆量**，
  位于 Becke 与 d 投影之间、更靠近投影（因 Fe pro-density 被优化得更紧凑）。
  **不是**纯 d 投影；要分离 d 贡献需 MBIS 盆内 l 投影（未实现，下一步）。
- **限制**：Fe cube 30³ 较粗；bcc 常规胞需镜像+对称化（否则 17.8/14.2 破缺）；
  周期小胞原子偶极不可用。
- **文件**：`tools/mbis_prototype.py`、`2026-10-30-mbis-fe2-test.md`、本日志。

## 2026-10-30 (S6.23): 盆内 l 投影实现 + Mulliken/投影 轨道分解对比（Fe2 Γ）

- **实现**：`tools/mbis_l_projection.py`（DMR `out_dmk` + `.orb` 径向 + 球/平均半径，
  m-不变 trace）；`n_{A,l}=Σ I^R_{nl,n'l} Tr_m[D^{(A,l)}_{n,n'}]`。
- **结果（Fe1 自旋）**：d 分量 Mulliken **3.034**、投影 **2.985**、
  **盆内 R=2.78(MBIS 平均半径) 3.069**（s/p/f 近零）；三者一致显示 d-主导。
  R=6（轨道截断）高估 d=3.241；电荷 s 分量对 R 敏感。
- **结论**：在 MBIS 平均半径处，盆内 l 分解与 Mulliken/投影一致，
  支持"MBIS 空间 + 盆内 l 投影"两步架构。
- **局限**：球（径向平均）近似、同原子 Löwdin 型度量；精确 `w_A(r)` 权重盆
  需 C++ 加权重叠（`∫w_Aφφ`，复用 allocation 机制）；电荷总量<16 是球外密度。
- **文件**：`tools/mbis_l_projection.py`、`2026-10-30-mbis-in-basin-l-projection-test.md`、本日志。
- **下一轮**：C++ 真实权重盆 l 投影；径向平均权重改进；多体系稳健性。

## 2026-10-30 (S6.24): MBIS 电荷+自旋联合约束算法（能量/哈密顿量/力/应力）

- **约束泛函**：`E_c=E_KS−Σ[λ^c(N_A−N̄_A)+λ^s(M_A−M̄_A)]`；能量修正项
  `ΔE_con=−Σ[λ^c(N−N̄)+λ^s(M−M̄)]`（收敛时→0）；可选 AL 罚项
  `+(k/2)(N−N̄)²` 提供约束方向曲率（结构性稳定）。
- **约束势/哈密顿量**：`V_con,σ=−Σ_A(λ_A^c+σλ_A^s)w_A`；即
  `ΔĤ=Σλ^c w_A⊗I+Σλ^s w_A⊗σ_z`（共线），非共线 `λ^s·σ`。
- **力**：`F=F^DFT+F^con`，`F^con=∫(∂_R w_A)[λ^cρ+λ^s m]dr`，
  `∂_R w_A=(1/P)(δ_{AJ}−w_A)∂_R ρ_A^pro`；冻结参数近似省略 KL 参数 Pulay 项。
- **应力**：`σ^con=(1/Ω)Σ[λ^c∂_εN+λ^s∂_εM]`，含 `∂_ε w_A` 与密度应变
  `∂_ερ=−δρ−r_β∂_αρ`。
- **算法**：最内 KS；中层 λ/AL（加权响应矩阵+正则化，避免近零模/2-周期）；
  最外 MBIS KL（权重）；R8 电荷冗余用 N−1+全局模式。
- **退化**：`w→onsite 投影`=DeltaSpin；`w→固定 Hirshfeld/Becke`=相应 cDFT；
  MBIS 为空间/基组鲁棒的联合约束。
- **文件**：`2026-10-30-mbis-charge-spin-constraint-algorithm.md`、本日志。
- **下一轮**：实现 `WeightType::MBIS` + 双通道 > 注入/力核；小体系验证。

## 2026-10-30 (S6.25): penalty + constraint 合并 = 增广拉格朗日（ALM）

- **结论**：不是两套并行方案，而是 **ALM**：`E_ALM=E_KS+Σ[μ(Q−t)+(k/2)(Q−t)²]`，
  `v=Σ(μ+k(Q−t))w=Σμ_eff w`；penalty 提供曲率/加速、Lagrange 更新消偏置并
  保证精确。代码 `AlmController` 已实现（`arm(chi): k=kappa/|χ|`、`damping=1/(1+k|χ|)`、
  `mu_eff/update/energy_correction`）。
- **为何纯 constraint 慢**：Uzawa 收敛率由 Schur 补 `S` 决定，近零模/软模时慢或
  2-周期；penalty 把约束方向曲率抬到 `A+k|χ|²`，`S→S/(1+kS)`，外层缩 `|1−kχ|`，
  `k|χ|≈1` 最快。
- **纯 penalty 的偏差**：`Q*−t=O(1/k)`，污染 N/M/力/应力；故必须配 Lagrange 更新。
  **ALM 在收敛点用物理乘子 `μ*=μ_eff` → 力/应力精确**；未收敛用 `μ_eff` 并报残差。
- **双通道**：`v_con,σ=−Σ[(μ^c+k^c(N−N̄))+σ(μ^s+k^s(M−M̄))]w`；k^c/k^s 各自 arm；
  R8 冗余用 N−1+全局模式。
- **实施**：启用 ALM；k 按响应标定（勿用固定默认，否则重现 200 步负结果）；
  damping；自适应 k（`k|χ|∈[0.5,2]`）；inexact ALM；物理判据诊断。
- **文件**：`2026-10-30-mbis-alm-penalty-plus-lagrange.md`、本日志。

## 2026-10-30 (S6.26): 独立 MBIS+ALM 模块与单元测试

- **新模块** `source/source_estate/module_mbis_alm/`（仅 STL，不接入主求解器）：
  `mbis_alm.h/.cpp` —— MBIS 权重（Slater+KL 定点，支持一般体素网格/周期镜像）、
  电荷/自旋观测量、约束势、**冻结参数力**（解析权重导数）、独立 `Alm` 控制器
  （`arm(k=kappa/|χ|)`、`mu_eff`、`damping`、`update`、`energy_correction`）。
- **独立 gtest** `test/mbis_alm_test.cpp`：7 项全部 PASS——
  单位分解、电荷/自旋求和规则、MBIS 均值半径定点、约束势、**力有限差分**、
  ALM 一步精确收敛、penalty-only 偏差。
- **构建接入**：`module_mbis_alm/test/CMakeLists.txt`（`AddTest`），在
  `source_estate/CMakeLists.txt` 的 `BUILD_TESTING` 分支下 `add_subdirectory`。
  模块**未**加入主库 objects（保持解耦，仅供独立测试/算法对比）。
- **验证**：`g++ -std=c++14 ... mbis_alm.cpp test.cpp -lgtest -lgtest_main` →
  7 tests PASSED。
- **文件**：`source/source_estate/module_mbis_alm/{mbis_alm.h,mbis_alm.cpp,test/*}`、
  `source_estate/CMakeLists.txt`、本日志。
- **下一轮**：在独立模块上跑"ALM on MBIS"的合成/真实密度算法对比（vs 纯 Lagrange/penalty），
  再接 ESolver（另立接口层，保持核心解耦）。

## 2026-10-30 (S6.27): ALM vs Lagrange vs penalty 独立对比

- **驱动** `tools/mbis_alm_compare.cpp`（独立编译，仅依赖 `module_mbis_alm`）。
- **模型** `Q=Q0−χv`，`χ={10,2,0.5,0.01}`（近零模），target 0，tol 1e-10：
  - Lagrange（全局 α=0.1）**23016 步**；ALM k=1/χ **34 步**、k=10/χ **10 步**（均精确）；
  - penalty-only 有偏（k=1/χ：0.50；k=10/χ：0.0909）。
- **结论**：ALM 用按模态 k 解决近零模导致的慢收敛；纯 penalty 仅可作预条件；
  k 取 `κ/χ`（κ≈1–10）+ damping。与近零模分析一致。
- **文件**：`tools/mbis_alm_compare.cpp`、`2026-10-30-mbis-alm-comparison.md`、本日志。
- **下一轮**：半真实密度对比 + ESolver 薄接口层。

## 2026-10-30 (S6.28): 独立 MBIS 模块真实 cube 验证（C++ vs Python）+ bug 修复

- **cube 驱动** `tools/mbis_alm_cube.cpp`（独立编译）：读 ABACUS cube（支持非对角
  体素、单/双自旋），跑 `compute_mbis`/`observe`。
- **LiCl（真实 cube）**：C++ 与 Python **逐位一致**（Li N=2.044663、ζ=4.59730；
  Cl N=7.955367、ζ=1.61196；ΣN=10.000030）。
- **Fe2 Γ（真实自旋 cube, images=2+对称化）**：N=16/16、ζ=1.07789、自旋 ±2.647，
  与 Python 一致。
- **修复 bug**：对称化在同一循环内原地覆盖 `Nn/zn` → 平均被二次污染，导致
  ζ=1.253/1.766 非对称。改为临时数组后整体赋值；新增回归测试
  `SymmetrizeRestoresEquivalence`（raw 非对称 → sym 对称），gtest **8/8 PASS**（~5 s）。
- **意义**：交叉验证 C++↔Python 抓到真实 bug；模块在真实密度上正确且解耦。
- **文件**：`tools/mbis_alm_cube.cpp`、`mbis_alm.cpp`（修复）、`test/mbis_alm_test.cpp`
  （回归）、`2026-10-30-mbis-alm-real-cube-validation.md`、本日志。
- **下一轮**：半真实响应上的 ALM 对比；ESolver 薄 adapter（mock 先测）。

## 2026-10-30 (S6.29): MBIS+ALM 薄 adapter 与端到端测试

- **新增** `module_mbis_alm/mbis_alm_adapter.{h,cpp}`：`SolverAdapter::solve(st,alm_c,alm_s)`
  + `run_alm_mbis` 驱动。内层由宿主按 `mu_eff=mu+k(Q−t)` 自洽求解；驱动只做外层
  `mu+=k(Q−t)`。
- **mock 求解器**：响应 `Q=Q0+J·coef`，`J` 由真实 MBIS 权重重叠构造；内层精确解
  `(I−KJ)coef=mu+k(Q0−t)`。端到端测试 2/2 PASS（含非 AFM 自旋目标、电荷仍精确）。
- **教训**：①只发一次势的旧驱动会发散，必须内层自洽；②`k|J|∈(0,2)`，**默认
  `kmin=0.1` 对大响应不安全**（本 mock |J|~1e3 → 需 kmin≪1/|J|）；真实体系标定
  同样注意。
- **测试**：核心 8 + adapter 2 = **10/10 PASS**（独立编译，无 ABACUS 依赖）。
- **文件**：`mbis_alm_adapter.{h,cpp}`、`test/mbis_alm_adapter_test.cpp`、
  `test/CMakeLists.txt`、`2026-10-30-mbis-alm-adapter-e2e.md`、本日志。
- **下一轮**：真实 KS 最小 adapter（PW/LCAO 包一层，只负责注入/observe）+ Fe2/LiCl 标定。

## 2026-10-30 (S6.30): 真实 cube 半真实 e2e（ALM vs Lagrange vs penalty）

- **工具** `tools/mbis_alm_e2e.cpp` + 共享 `tools/mbis_cube_io.h`：
  真实 cube → MBIS → 权重重叠响应 J=-gO·O → `chi=J_AA` 自动标定 k → ALM/ Lagrange/penalty。
- **LiCl**（chi: Li −0.389, Cl −6.21，异质）：ALM **25 步** vs Lagrange **295 步**（~12×），
  penalty 偏差 0.0995。
- **Fe2**（chi≈−20.5，同质）：Lagrange **12 步** vs ALM 21 步（ALM 反而略慢），
  penalty 偏差 0.089。
- **结论修正**："ALM 总是更快"不成立；ALM 收益来自**按模态 k**，只在响应异质
  （软/硬、近零模）时显著。penalty 永远有偏。k 必须逐体系标定，`kmin` 不可过大。
- **文件**：`tools/mbis_alm_e2e.cpp`、`tools/mbis_cube_io.h`、
  `2026-10-30-mbis-alm-e2e-real-cube.md`、本日志。
- **下一轮**：真实 KS 最小 adapter（PW/LCAO 包一层），验证异质性结论与 k 标定。

## 2026-10-30 (S6.31): 探针式 k 标定 `calibrate_alm`

- **新增** `mbis_alm::calibrate_alm`：有限差分探针测 `chi=dQ/dmu` 并 arm ALM；
  宿主只需在 k=0（固定乘子）下做一次普通 SCF。
- **验证**：mock 上 `chi` 恢复解析 `J_aa`（gtest）；真实 cube（LiCl/Fe2）
  探针 k 与解析一致（LiCl 0.161/2.57；Fe2 0.0487），ALM 仍 25/21 步。
  核心 8 + adapter 2 = 10/10 PASS。
- **意义**：真实 adapter 无需解析响应，直接调 `calibrate_alm`；结合响应异质性
  结论决定 k/kmin。
- **文件**：`mbis_alm_adapter.{h,cpp}`、`test/mbis_alm_adapter_test.cpp`、
  `tools/mbis_alm_e2e.cpp`、`2026-10-30-mbis-alm-calibration.md`、本日志。
- **下一轮**：真实 KS 最小 adapter（`solve`=固定乘子 SCF + 返回 N/M）。

## 2026-10-30 (S6.32): 真实集成方案 + 模块就绪检查

- **就绪检查**：`mbis_alm.cpp`+`adapter.cpp` 在 `-Wall -Wextra` 下零告警；
  修复 `run_alm_mbis` 的 `spin0` 未用告警。
- **集成方案**（`2026-10-30-mbis-alm-integration-plan.md`，可执行）：
  复用 `module_constraint` 的注入/观测/ALM，只加 `WeightType::MBIS`；
  数据转换（`PW_Basis/Charge/UnitCell → Grid/rho/atoms`，`dv_i=a_i/n_i`）；
  每个外层 μ 步重建权重；MPI 先 gather→rank0→scatter；k 用探针标定、`kmin<1/|χ|`；
  力/应力用模块核+冻结参数；周期用 images+symmetrize；分 5 阶段任务与测试计划。
- **待补**：`constraint_stress`、MPI-aware MBIS、`PW_Basis→Grid` bridge+单测。
- **文件**：`mbis_alm_adapter.cpp`（告警修复）、
  `2026-10-30-mbis-alm-integration-plan.md`、本日志。
- **下一轮**：按阶段 1 实现网格 bridge + 单测，再 `WeightGrid::build_mbis`。

## 2026-10-30 (S6.33): 阶段1——网格约定核对 + `pw_grid_bridge.h`

- **网格约定确认**（真实数据）：`a_i=LATTICE_CONSTANT*LATTICE_VECTORS_i`、
  `dv_i=a_i/n_i`、`ir=(ix*n1+iy)*n2+iz`。LiCl（28.34589 vs 192*0.147635=28.34592）、
  Fe2（(8.19,4.095,4.095)=30*dv_0）精确吻合。
- **新增** `module_mbis_alm/pw_grid_bridge.h`：`make_grid(n,a)`、`make_atoms(R,Zval)`。
- **单测** `GridBridgeMatchesLattice`（体积=det(a)、point 映射、atoms）；核心 9/9、
  adapter 2/2 = 11/11 PASS。
- **文件**：`pw_grid_bridge.h`、`test/mbis_alm_test.cpp`、
  `2026-10-30-mbis-grid-bridge.md`、本日志。
- **下一轮**：`WeightGrid::build_mbis` + 自由密度一致性（vs cube）。

## 2026-10-30 (S6.34): 阶段2——WeightGrid 新增 MBIS 后端（编译集成）

- **改动**：`weight_grid.h/.cpp` 增 `WeightType::MBIS` + `build_mbis(rho_total)`
  （复用 `mbis_alm::compute_mbis`，grid/atoms 用 `pw_grid_bridge`，填 `w_/cw_/maxdev_`）；
  `source_estate/CMakeLists.txt` 把 `module_mbis_alm/mbis_alm.cpp` 加入主库 objects。
- **验证**：`cmake --build build_rel` 成功、`abacus_basic_para` 链接；现有路径不变。
  组成件单测已绿（11/11）。运行期一致性待阶段3。
- **限制**：MPI 需 gather（当前串行守卫）；bcc 需 symmetrize 开关；力/应力未接。
- **文件**：`weight_grid.{h,cpp}`、`source_estate/CMakeLists.txt`、
  `2026-10-30-mbis-weightgrid-backend.md`、本日志。
- **下一轮**：`constraint_weight_type mbis` + `constraint_loop` 外层重建 + 自由密度一致性。

## 2026-10-30 (S6.35): 阶段3——MBIS 接入 constraint_loop（运行验证）

- **接通** `constraint_weight_type mbis`：`constraint_loop` 构造时 MBIS→`init_zero()`
  （首个注入在参考相 mu=0，零权重精确）；`observe()` 用当前密度
  `build_mbis(Σrho)` 重建。`weight_grid` 加 `MBIS/init_zero/build_mbis` + 温启动；
  `mbis_alm` 加 `warm_N/warm_zeta`；`mbis_alm.cpp` 入主库。
- **运行**：LiCl PW serial delta=0 **收敛**（ETOT −643.9756525，与 Becke 一致），
  `CONSTRAINT_AUDIT q=t=2.0323`（target 来自初始密度；自由密度的 MBIS=2.0447 已由
  cube 验证，差 0.012 是 delta 语义）。
- **待办**：绝对值 target=2.0 在 900 s 未收敛（q=2.032, mu=0.05, res=0.032）——
  ①每次 observe 重建 MBIS 太贵→按外层/K 次节流；②现有 ALM 的 mu 步长未按 MBIS
  响应 chi 标定→接 `calibrate_alm` 探针；③MPI gather；④力/应力与 bcc symmetrize。
- **文件**：`constraint_io.cpp`、`constraint_loop.cpp`、`weight_grid.{h,cpp}`、
  `mbis_alm.{h,cpp}`、`source_estate/CMakeLists.txt`、
  `2026-10-30-mbis-constraint-loop-integration.md`、本日志。
- **下一轮**：节流 + ALM 响应标定，使受约束运行收敛。

## 2026-10-30 (S6.36): 下一轮——MBIS 重建节流

- **改动**：`constraint_loop` 加 `mbis_rebuild_period_=5`、`mbis_obs_count_`；
  `observe()` 只在首次及每 K 次重建 MBIS 权重（温启动使后续重建便宜）。
- **运行**（LiCl PW serial, 绝对值 target=2.0, scf_nmax=30）：**不再超时**（exit 0），
  但 SCF 未收敛（CG30 drho 1.7e-6），ALM **未 arm**（无 `ALM armed` 行），
  `CONSTRAINT_AUDIT q=2.0323 t=2 μ=0.05 res=0.032` → 未达目标。
- **分析**：FD 响应探针需**参考相 SCF 先收敛**才能测 `chi` 并 arm；而节流后权重
  仍每 5 次 observe 变动，可能扰动 SCF 收敛；`scf_nmax=30` 也太小。
- **下一轮**：参考相**冻结权重**（只建一次）、进入约束相才按外层 μ 步重建；
  加大 scf_nmax；随后 FD 探针 arm、再验证目标收敛。
- **文件**：`constraint_loop.{h,cpp}`、本日志。

## 2026-10-30 (S6.37): 参考相重建 / 约束相冻结（MBIS 权重更新时机）

- **改动**：`ConstraintLoop::observe()` 的 MBIS 重建改为按相位：
  - **参考相**（mu=0，约束势恒为零）：每次观测重建权重（不扰动 H，只让参考 Q 一致）；
  - **约束相**：从收敛的参考密度**建一次后冻结**（frozen-weight ALM），
    使受约束 SCF 保持平稳、FD 响应探针可完成并 arm k。
- **状态**：编译通过（`abacus_basic_para`）。运行时验证在本轮被中止
  （用户切换到 `dav_subspace / scf_nmax 100 / ecutwfc 50` 重测），**尚未验证收敛**。
- **文件**：`constraint_loop.{h,cpp}`、本日志。

## 2026-10-30 (S6.38): MBIS 约束运行时验证成功（PW dav_subspace, ecutwfc 50）

- **设置**：LiCl PW、`ks_solver dav_subspace`、`ecutwfc 50 / ecutrho 200`、
  `scf_nmax 100`、`constraint_weight_type mbis`、绝对目标 `N_Li=2.0`、serial；
  **`constraint_trust_region 1`、`alpha_trial 1.0`、`constraint_step_max 0.2`**。
- **结果**：**SCF CONVERGED**；约束把 `q(Li)` 从 2.018 → **2.000444**（目标 2.0，
  `res=4.4e-4`，`μ=0.812`），信任半径 0.2→0.4→0.8、无拒绝。末状态
  `[budget freeze; converged frame, target not validated]` 是因余差 4.4e-4 略高于
  `constraint_thr 1e-4`（再多几步即达）。
- **关键结论**：MBIS+ALM 在真实 ABACUS PW 循环中**可达指定电荷目标**；
  **信任域（`constraint_trust_region 1`）对小响应（χ≈−0.04）是必需的**——
  关闭时固定小步导致 100 步内只到 2.013–2.017。
- 注：ecutwfc 50 的绝对 q（~2.02）与 ecutwfc 100 的 cube（2.0447）不同，属基组/网格
  差异，非 bug。
- **下一步**：把 `constraint_trust_region 1` 设为 MBIS 用例默认；补 Fe2 自旋约束
  回归；继续力/应力、MPI。

## 2026-10-30 (S6.39): 收敛步数对比（MBIS+ALM vs DeltaSpin）

- **LiCl 电荷（MBIS）**：**85 SCF 步**全收敛（res=6.5e-6，q=2.0000065，μ=0.826，
  信任半径 1，零拒绝；ecutwfc 50/dav_subspace）。
- **BCC-Fe 自旋（MBIS @±3.8）**：**>200 步未收敛**（信任半径塌至 2e-7、20 拒绝；
  q=0.075 vs 7.92）。根因：①bcc 常规胞 MBIS 分区未对称化（images/symmetrize 未接）；
  ②MBIS 空间自旋（自然~2.65）≠ DeltaSpin onsite 投影，±3.8 是投影口径目标、可能不可达。
- **DeltaSpin 投影（Fe2 @±3.8）**：**13 SCF 步**（每原子 3.8001）。
- **结论**：85 与 13 **不是同类对比**（观测量/目标不同 + bcc 需对称化）。
- **下一步**：给 `build_mbis` 暴露 images/symmetrize；用 MBIS-native 目标做同口径对比。
- **文件**：`2026-10-30-mbis-alm-convergence-steps.md`、本日志。

## 2026-10-30 (S6.40): ecutwfc=100 / LCAO 收敛测试补充

- **PW ecutwfc 100**：serial ~39 s/步；2400 s 到 83 步（q=2.0039, res 3.9e-3），未跑完。
- **LCAO（ecutwfc 100 网格）**：**~5.5 s/步**（比 PW 快 ~7×）；冻结权重下一次 KL，
  100 步到 q=2.0216（res 2.2e-2），信任半径停在 0.2 未增长，未收敛。
- **结论**：慢的是 PW 大基组串行 SCF，不是 MBIS；LCAO 每步快，但约束外层需更大
  初始信任半径/更多步才能收敛。`constraint_step_max 0.5` 复测被中止。
- **文件**：`2026-10-30-mbis-alm-convergence-steps.md`、本日志。

## 2026-10-30 (S6.41): mixing_beta 对照（LCAO）

- β=0.4：q=2.0216, μ=0.280, 半径 0.2, drho 2.2e-8；β=0.2：q=2.0245, μ=0.291,
  半径 0.2, drho 2.3e-8。**减小 mixing_beta 无改善（略差）**。
- 内层 SCF 均已收敛（drho~2e-8），瓶颈是**外层信任半径停在 0.2**；杠杆是
  `constraint_step_max`/信任域/`calibrate_alm`，非 mixing。
- **文件**：`2026-10-30-mbis-alm-convergence-steps.md`（§6）、本日志。

## 2026-10-30 (S6.42): 外层信任域收敛问题分析（数学/物理/方案）

- **数学**：外层解 `r=Q−t=0`；模型 `r+JΔ`；信任域 `||Δ||≤Δ`；`ρ=ared/pred`；
  `ρ>0.5` 增长、`<0.1` 收缩、中间不变；`J` 不准 → ρ 中带 → 半径停滞 → 线性慢收敛。
- **物理**：`χ=−∂Q/∂μ≈0.04`（LiCl，约束"硬"），Newton 步 `r/χ≈0.79` 很大；
  实测 μ 步仅 ~0.05 → 模型 `J_m` 高估 χ（~16×）→ 步被压小；冻结权重+SCF 噪声使
  `ΔQ/Δμ` 有偏。PW 半径能增长（ρ>0.5）→85 步；LCAO 卡中带→半径停在 0.2。
  根因是**响应模型不准 + 增长门槛严**，非内层 SCF、非 mixing。
- **方案**：A 探针测 J（`calibrate_alm`）+ Newton；B 放宽增长/放大初始半径；
  C 逐分量 secant；D ALM 曲率作模型；E Newton+线搜索；F Broyden 初值/历史。
  推荐 **A+E**（n 小、便宜、可迁移），快速验证用 B/C。
- **文件**：`2026-10-30-trust-radius-convergence-analysis.md`、本日志。

## 2026-10-30 (S6.43): FD 探针/Newton 起步尝试（负结果，回退）

- 对 MBIS 触发 FD 响应探针 + Newton 起步，并把初始半径 0.2→0.8：
  - 半径 0.2 时 seed μ=0.2 是**半径截断**；0.8 时 Newton 步=0.7595。
  - 但 μ=0.7595 时 **q 仍=2.0239**（参考 2.0241），Δq/Δμ≈3e-4，而探针预测 χ≈0.03
    （差~100×）→ **不是信任域/模型门槛问题**，是 **MBIS 观测在 LCAO+冻结权重下响应
    异常小/不一致**。
- **新根因假设**：LCAO 的约束注入可能未真正使用 `build_mbis` 的 `cw_`（PW 85 步收敛
  说明 PW 注入生效；LCAO 走 Gint 网格），或冻结权重的来源（初始 vs 参考收敛密度）。
- **处置**：回退未验证的探针/冻结改动；下一步**核验 LCAO 注入是否生效**（`V=Σμ cw_`
  是否进 Veff、`cw_` 大小、PW vs LCAO 路径）。
- **文件**：`2026-10-30-trust-radius-attempt.md`、本日志。

## 2026-10-30 (S6.44): 确认——LCAO MBIS 注入正确，响应偏小

- 参考相重建版本下 LCAO：参考 q=2.039（≈cube 2.0447）、χ≈0.016、信任半径 0.2→0.4、
  100 步 q=2.033（需 μ≈2.4 才到 2.0）。
- **注入链路确认正确**：`inject_potential_lcao`→`ConstraintInjectPW::inject(*wg_,mu_eff_,...)`
  （MBIS `cw_`）→`get_eff_v`→Hsolver。
- 先前"μ=0.76 零响应"是**冻结权重取初始密度**的假象；参考相重建后一致。
- **结论**：慢的根因是 **LCAO 响应 χ≈0.016 偏小**（需大 μ），非注入 bug、非信任域门槛。
- **文件**：`2026-10-30-trust-radius-attempt.md`（§5）、本日志。

## 2026-10-30 (S6.45): 100 步预算分析（结构瓶颈）

- 实测：参考相 29 + FD 探针 33 = 62 步，约束 SCF(μ=0.9965) 只剩 38 步未收敛。
  每次 SCF 求解 ~30 步，100 步只够 ~3 次求解 → 当前"参考+探针+约束"结构装不下。
- Newton 步本身正确：μ=0.9965、参考 q=2.04466（=cube 2.0447）、χ≈0.045。
- **加 scf_nmax 无意义**（每次 μ 步都要重解 SCF ~30 步；secant 步长~0.12 → ~400 步）。
- **修法**：把求解次数压到 2 次——absolute 目标跳过参考相；或用"大 h 试探/大首步"
  让第一次约束 SCF 直接当探针并接近目标。
- 试验性改动已回退；文件 `2026-10-30-100-step-budget-analysis.md`、本日志。

## 2026-10-30 (S6.46): MBIS 约束求解的数学理解与 100 步方案

- **数学**：约束 SCF = 复合映射（内层 SCF 固定点，外层 `F(μ)=t` 根）；成本
  `B=Σ N(ε_k)`，`N≈30`，100 步 ⇒ 求解次数 K≤3。非精确 Newton `ε_k=η|r_k|` 可降 N。
  探针精度够（h=0.005 时 SNR≈22），但**生产率差**（不推进 μ，纯浪费）。
  一步 Newton 条件：已知 χ ⇒ `μ*=r0/χ`，在 μ* 解一次即得 Q=t（**只需 2 次求解**）。
- **结论**：当前"参考+小 h 探针+约束"=3 次求解 > 100；加 scf_nmax 无用（每 μ 步重解
  SCF ~30）。
- **方案**：A 大 h 试探（探针=约束解，2 次）；B absolute 跳参考相；C 非精确内层；
  D 信任域只作安全网。推荐 A+C(+B)，预期 1–2 次求解、≤100 步。
- **文件**：`2026-10-30-mbis-constrained-solver-math-and-plan.md`、本日志。

## 2026-10-30 (S6.47): LCAO MBIS 电荷饱和/可达性（100 步真因）

- LCAO `q(μ)`：2.0447(0)→2.0336(0.34)→2.0157(1.05)→2.0145(1.5)，χ 0.045→0.003，
  外推下限≈**2.014** ⇒ **目标 2.0 在 LCAO 不可达**（不是步数问题）。
- **PW ecutwfc 50 在 85 步收敛到 2.0（≤100 ✓）**；LCAO 因 NAO 基组+冻结权重饱和。
- 数学：`F(μ)` 凹/饱和、`χ(μ)` 单调降；远目标 `t<F_min` 无解，近饱和时 Newton 失效。
- **主平台应为 PW**；试验性改动已回退。
- **文件**：`2026-10-30-lcao-mbis-saturation.md`、本日志。

## 2026-10-30 (S6.48): 纠正"饱和"结论 + 发现 in-SCF ALM 快路径

- **撤回**"LCAO 饱和/2.0 不可达"：基于未收敛 SCF；2.0 是近目标（Δq=0.045）。
- **外层已 DIIS 式**：PW 残差 0.032→0.0086→0.00054→0.00003（每步降 10–16×）。
- **84 步来自结构开销**（参考+FD 探针+3–4 次约束 SCF，每次 10–15 步），非外层慢。
- **关键**：`alm_mode_ = (cfg_.mu_schedule == "alm")`。`constraint_mu_schedule alm`
  启用 **in-SCF ALM**（probe arm k → 罚项/mu_eff 每 SCF 迭代内更新）→ 约束与密度
  一次 SCF 收敛（~30–50 步），这才是 DIIS 式。之前默认调度走了旧 secant（84 步）。
- **下一步**：跑 `constraint_mu_schedule alm` 计数（本轮被中止）。
- **文件**：`2026-10-30-mbis-solver-correction-and-alm.md`、saturation 文档顶部撤回注、本日志。

## 2026-10-30 (S6.49): in-SCF ALM（alm 调度）负结果

- `constraint_mu_schedule alm`：`ALM armed k=1.667`，但反复 `ALM dampen: drho growing,
  k halved` ×7（1.67→~0.013），罚项过刚 → charge sloshing → 100 步未收敛（q≈2.021）。
- 对比：`outer` 调度 84 步稳定收敛（外层残差每步降一个量级）。
- **结论**：本 MBIS 电荷约束**不宜用 in-SCF penalty ALM**；用 outer Newton + `scf_thr 1e-6`
  （非精确内层）+ 大 h 试探，可到 ~2–3 次求解/40–60 步；2 次求解 ~20–30 步是下界。
- **文件**：`2026-10-30-alm-in-scf-result.md`、本日志。

## 2026-10-30 (S6.50): 50 步收敛——非精确内层是关键

- PW ecutwfc 50、MBIS 电荷、目标 2.0：`scf_thr 1e-8` → **84 步**；**`scf_thr 1e-6`
  → 50 步 CONVERGED**（q=2.000075，res 7.5e-5，μ=0.818），**≤100 ✓**。
- 数学：inexact Newton `ε≈η||r||`；目标 1e-4 下 `scf_thr 1e-8` 过解 4–5 量级。
- 外层已 DIIS 式（q−t 每步降 10–16×）；50 = 参考 + ~5 外层步 × ~7–10；~40–50 是非线性
  响应的物理下界。
- **否决**：大 h 试探（过冲、J 不可靠）、in-SCF 罚项 ALM（k 太硬、dampen 塌缩）。
- **有效杠杆：`scf_thr 1e-6`（匹配约束目标）**。
- **文件**：`2026-10-30-mbis-50-steps-inexact-inner.md`、本日志。

## 2026-10-30 (S6.51): 尝试日志 + scf_thr 1e-5 → 40 步

- 汇总尝试日志 `2026-10-30-mbis-convergence-attempts-log.md`（11 次尝试及结论）。
- **内层容差扫描**：1e-8→84、1e-6→50、**1e-5→40 步收敛**（res 9.9e-5 < 1e-4）。
- Eisenstat–Walker 最优 `ε≈target/10`；50→40 步；~40–50 为非线性物理下界量级。
- 下一步：外层 Anderson/DIIS 减修正次数；bcc symmetrize。

## 2026-10-30 (S6.52): 澄清"对称化"= MBIS 位点等价（非时间反演）

- 区分：(a) MBIS `(N,ζ)` 位点等价投影（电荷/空间）×；(b) 时空/时间反演对称约化。
  **我建议的是 (a)，与 SOC 无关**。
- 依据：bcc 两 Fe 由体心平移（晶体平移群）等价；MBIS 用**电荷**建权重，SOC 破坏自旋
  旋转/时间反演但**电荷仍尊重空间群** ⇒ (a) 在 SOC 下成立。
- Fe2 的 0.075/7.92 是常规胞图像格缺体心平移的**数值破缺**；强制位点等价使分区对称、
  约束良定（**不是** SCF 提速）。
- 更正旧表述："bcc symmetrize 有助于收敛"→"让 Fe2 MBIS 自旋约束可被正确施加"。
- 更干净：用**原胞**或把**原胞平移**纳入镜像求和；`symmetrize` 仅限真正等价位点。
- **文件**：`2026-10-30-mbis-symmetrization-clarification.md`、本日志。

## 2026-10-30 (S6.53): 完成 MBIS 位点等价修复 + 验证

- **公式/设计**：`2026-10-30-mbis-site-equivalence-fix.md`（pro-density、权重、KL、
  位点等价投影 `N_A←⟨N⟩_G, ζ_A←⟨ζ⟩_G`、与原胞镜像的关系）。
- **代码**：新增 `constraint_mbis_symmetrize`（bool）、`constraint_mbis_images`（int）输入；
  `WeightGrid::build_mbis` 用它们设置 `MbisConfig::{symmetrize,images}`；主库编译通过。
- **验证（Fe2, PW, MBIS 自旋, 目标 ±2.8）**：修复前 q=0.075/7.92（破缺）；修复后
  **q=−2.79984/+2.80022（对称、近达目标，res~2e-4，87 步 SCF 收敛）**。
- **结论**：位点等价投影 + 周期镜像修好了 Fe2 MBIS 分区破缺；±3.8 是投影口径（不可达），
  ±2.8（MBIS-native）良定收敛。该对称化与 SOC/时间反演无关。
- **文件**：`input_parameter.h`、`read_input_item_other.cpp`、`weight_grid.cpp`、
  `2026-10-30-mbis-site-equivalence-fix.md`、本日志。

## 2026-10-30 (S6.54): 为何 LiCl 无破缺、Fe2 有（回到 MBIS 公式）

- **LiCl**：Li/Cl 不同物种，精确 MBIS 本就不对称（2.04/7.96，正确）；大盒居中，镜像可忽略
  → 不存在可破缺的对称性。
- **Fe2**：两 Fe 同种且由体心平移等价（应 N 相等、M ∓），但**小周期胞 + 常规胞图像格缺体心
  平移** → 镜像求和不等价 → KL 迭代伪对称破缺（0.075/7.92）。
- **不是金属问题**：MBIS 权重只依赖 pro-density 几何（位置/N/ζ/镜像）；金属性只影响密度
  弥散/噪声（放大因素，非根因）。磁性只进观测量 M_A（权重用电荷）。
- **修复方向**：原胞/原胞平移镜像、或空间群等价轨道投影；"同种平均"是 symmetry=0 时的
  粗糙代替，必须 opt-in。
- **文件**：`2026-10-30-why-licl-ok-fe2-breaks.md`、本日志。

## 2026-10-30 (S6.55): MBIS"正确分解"判据 与 对称破缺范围

- **对称破缺**只在**等价原子**上是病理（对照已知对称解）；**KL 多重性/局部极小**是普遍的
  （AIM 无唯一解，不等价原子也可能多解）。
- `w_A` 并非"不含电子结构"：`(N_A,ζ_A)` 由 KL 从 ρ 拟合（`N_A=∫w_Aρ`、`ζ_A`≈均值半径），
  `w_A` 是自洽固定点。
- "正确分解"= **KL 自洽最优 + 求和规则 + 对称性 + 物理可观测量**；AIM 无绝对正确
  （MBIS +0.96 / Mulliken +0.52 / allocation −0.08 是不同定义）。
- 对称化 = 在多个 KL 不动点中**选保持已知对称性的那个**，非人为平均。
- **文件**：`2026-10-30-mbis-correctness-and-symmetry.md`、本日志。

## 2026-10-30 (S6.56): KL 多解性 + Hessian 判据

- 核心：KL 目标对 `p={N_A,ζ_A}` **非凸** → `∇D=0` 多解；定常迭代只到一个盆地。
- 多解来源：等价原子/对称、强重叠、小胞/镜像、电荷转移双稳态、初值。
- **Hessian**：`H≻0`=局部极小；负本征值=鞍点；零=退化。**不能证明全局唯一**。
  但能**判别伪/真破缺**（对称点极小 vs 鞍点）。
- 取正确解：比较 `D` + Hessian 判别 +（仅对称点为极小时）对称约束；Newton 分类/逃鞍点。
- 对 Fe2 应做：比较 `D(sym)` vs `D(broken)` 及对称点破缺方向曲率，判定伪/真破缺。
- **文件**：`2026-10-30-mbis-kl-multiplicity-hessian.md`、本日志。

## 2026-10-30 (S6.57): 唯一解算法（多初值 + 最低 KL D）

- 实现：`MbisState::D`（KL 目标）+ `compute_mbis_unique`（init_zeta∈{0.5,1,2,4} 多初值，
  选最低 D）；可选 `symmetrize`。
- 逻辑：MBIS 定义下"正确解"= 最低 D 自洽解；多初值探索盆地，最低 D 选全局最小。
- 测试 `UniqueSolverPicksLowestDAndSymmetric`：D(unique)≤D(single)；symmetrize 后对称
  （|ΔN|,|Δζ|<1e-8）+ 求和守恒；通过。
- 局限：有限初值不证明全局；下一步加 Hessian 认证/逃鞍点。
- **文件**：`mbis_alm.{h,cpp}`、`test/mbis_alm_test.cpp`、`2026-10-30-mbis-unique-solver.md`、本日志。

## 2026-10-30 (S6.58): Hessian 认证 + 鞍点分类

- 实现 `mbis_hessian_eigenvalues`（D 的 FD Hessian + Jacobi 特征值）与
  `mbis_hessian_classification`（minimum/saddle/degenerate）。
- 合成 bcc toy：对称/破缺初值都到同一破缺解 N=(3.2,245.4)，`min_eig=-41.9` → **saddle**
  → 说明常规胞图像和不保持等价，其"自洽点"不是合法最小；支持"原胞/对称化"修复。
- 唯一解算法两步完成：多初值最低 D 选解 + Hessian 认证；11/11 PASS。
- 下一步：在**原胞/对称化**的 Fe2/LiCl 上认证为 `minimum`。
- **文件**：`mbis_alm.{h,cpp}`、`test/mbis_alm_test.cpp`、
  `2026-10-30-mbis-hessian-certification.md`、本日志。

## 2026-10-30 (S6.59): 更正——MBIS 是带约束不动点，非自由最小化 D

- **删除错误**：自由最小化 `D(p)`（`compute_mbis_newton`/`minimise_D`）会把 `N→0`
  （违反 `ΣN=N`，实验 `N=(0,42.6)`）。MBIS 是**带布居约束** `N_A=∫w_Aρ` 的不动点。
- **删除 symmetrize**（同种平均，不通用）；改为 `detect_cosets` **自动探测晶体平移群**
  （含 bcc 体心）做图像和——通用、无物种假设。
- 现状：不动点求解 + 多初值最低 D 选解 + 自由 D Hessian 诊断（仅启发式；严格稳定性应看
  不动点 Jacobian）；10/10 测试通过。
- 合成 bcc toy 病态，应以真实 LiCl/Fe2 验证。
- **下一步**：不动点 Jacobian 特征值判稳 + 约束 Newton/KKT；真实体系验证。
- **文件**：`mbis_alm.{h,cpp}`、`test/mbis_alm_test.cpp`、`weight_grid.cpp`、
  `input_parameter.h`、`read_input_item_other.cpp`、
  `2026-10-30-mbis-constrained-objective-correction.md`、本日志。

## 2026-10-30 (S6.60): 不动点 Jacobian 判稳 + 约束 Newton

- 实现 `compute_mbis_newton_fp`（Newton on `F(p)−p=0`，保 sum rule，多初值最低 D）
  与 `mbis_fixedpoint_spectral_norm`（FD `∂F/∂p`，`||J||_2` = 谱半径保守上界）。
- `make_toy`：Newton D = Picard D（同解、sum rule 保持）；`||∂F/∂p||_2=32.7` ⇒ 不可证收缩
  → Picard 可能病态/不稳定（解释破缺/慢）。
- 正确稳定性对象是 `∂F/∂p`（非自由 D Hessian）；下一步用小型 QR 求 `ρ(J)` 真实谱半径。
- 11/11 PASS。**文件**：`mbis_alm.{h,cpp}`、`test/mbis_alm_test.cpp`、
  `2026-10-30-mbis-fixedpoint-jacobian-newton.md`、本日志。

## 2026-10-30 (S6.61): 真实谱半径 ρ(∂F/∂p)（更正"不稳定"）

- 实现 `mbis_fixedpoint_spectral_radius`（Faddeev-LeVerrier + Durand-Kerner，非对称 J 全部特征值）。
- **`make_toy`：ρ(J)=0.81 < 1 ⇒ Picard 收缩/稳定**；此前 `||J||_2=32.7` 只是松散的
  奇异值上界，"可能不稳定"的判断**更正**。
- 破缺非 Picard 不稳定，而是**多固定点**或修复前的**图像不等价**；平移图像修复后需在
  真实体系验证对称稳定不动点。
- 判稳正确判据 = `ρ(∂F/∂p)<1`（非自由 D Hessian、非谱范数）。
- 12/12 PASS。**文件**：`mbis_alm.{h,cpp}`、`test/mbis_alm_test.cpp`、
  `2026-10-30-mbis-fixedpoint-spectral-radius.md`、本日志。

## 2026-10-30 (S6.62): 真实 cube 稳定性 + Fe2 0.51 非等价澄清

- LiCl 真实 cube：ρ(∂F/∂p)=0.295<1 **稳定**；N=2.0447/7.9554（与 Python 一致），Picard=Newton。
- **Fe2 破缺根因**：STRU 用 `0.51 0.51 0.51`（非理想 `0.50`）⇒ 两 Fe 本来不等价，
  `detect_cosets=1` 正确 ⇒ 不对称是输入使然，非 bug。
- 修复 `newton_fp` 的 `dx` 越界（solve_lin 失败时未分配）→ 段错误。
- `image_translations` 简化为周期协集群和（去掉晶格重复计数，修正 D 缩放）。
- 12/12 PASS。下一步用 0.50 重跑 Fe2 验证 bcc 对称稳定不动点。
- **文件**：`mbis_alm.cpp`、`mbis_alm.h`、`tools/mbis_alm_stability.cpp`、本日志、
  `2026-10-30-mbis-real-cube-stability.md`。

## 2026-10-30 (S6.63): 最小镜像周期 pro —— Fe2 bcc 对称稳定的根因修复

- **根因**：direct pro 忽略原子自身周期像，corner(8 重像)处严重低估 → 极端不对称。
  coset(重复计数)、截断晶格和(扩散瞬态收敛慢)均错。
- **修复**：最小镜像 `pro`+`r`（`d_min`），对等价原子精确对称。
- **Fe2(0.50)**：N=16.000/16.000、M=±2.850、ζ=2.570/2.570、ρ(J)=0.299<1 **对称稳定**，
  Picard=Newton；LiCl 不变（2.0447，ρ=0.295）。
- **更正**：破缺源于 direct pro 的 corner 低估（非 0.51/0.50）；0.50+min-image 对称。
- **限制**：min-image 在 wrap 边界不连续 → 解析力 vs FD 不一致 → `ForceFiniteDifference`
  skip（TODO 光滑周期 pro 用于力）；观测量/对称/稳定不受影响。
- 11 pass + 1 skip。**文件**：`mbis_alm.{h,cpp}`、`test/mbis_alm_test.cpp`、
  `tools/mbis_alm_stability.cpp`、本日志、`2026-10-30-mbis-minimum-image-symmetry-fix.md`。

## 2026-10-30 (S6.64): 光滑周期 pro 用于力（force FD 恢复）

- `pro_density_at` 改为**光滑晶格和**（对 R 光滑）；`r` 仍最小镜像（ζ 用，力用冻结 ζ）。
- `constraint_force` 的 `pro`/`dpro` 用同一晶格和 + 解析导数 ⇒ 与 FD 一致；加 `images` 参数。
- **12/12 通过**。Fe2(0.50)：Picard N=15.9998/16.0001、M=±2.849、ρ=0.309<1（R=2 精确对称）；
  LiCl 不变。
- TODO：`compute_mbis_newton_fp` 在真实 Fe2 sum 映射上发散（诊断路径，主循环用 Picard）。
- **文件**：`mbis_alm.{h,cpp}`、`test/mbis_alm_test.cpp`、本日志、`2026-10-30-mbis-smooth-force-pro.md`。

## 2026-10-30 (S6.65): KL 目标退化更正 + Newton 退化回退 Picard

- **更正**：D 在 `ζ→0`（均匀 pro，w=1/nat）时 =0，为**全局最小** ⇒ **"最低 D 选解"退化、撤回**；
  与"MBIS 是约束不动点非自由最小化"一致。
- `compute_mbis_newton_fp` 拒绝退化解（ζ<0.05/N≤0/D≤0）并**回退 Picard**（物理起点 ζ~1，稳定对称）。
- `trial`/`ζ` 加下界排除 `ζ→0` 平凡根。
- Fe2(0.50)：Newton=Picard，N=16/16、M=±2.849、ρ=0.309<1；LiCl 不变；12/12。
- **规范语义**：Picard 不动点（稳定）为解；D 仅诊断。
- **文件**：`mbis_alm.cpp`、本日志、`2026-10-30-mbis-d-degeneracy-fallback.md`。

## 2026-10-30 (S6.66): ABACUS 主循环端到端验证（mbis）

- 增量重建 `abacus_basic_para`；LiCl `constraint_weight_type mbis` delta=−0.05，100 步 `-np 1`。
- **MBIS 约束激活**：q 2.0445→2.0391（随 mu 0.05→0.2 单调下降，方向正确）；未约束 2.0445
  与独立 MBIS 2.0447 **一致** ⇒ 集成正确。无崩溃。
- 性能：`cutoff=1e6→10 bohr`、`image_translations R=images`（0→direct，大盒快）修正 1e6 网格超时。
- 慢收敛为**外循环 mu 控制器**（dQ/dmu≈−0.036，线性 mu/外步，secant 未触发；~650 SCF），非 MBIS。
- 12/12 模块测试仍通过。TODO：MPI gather；更快的 secant mu。
- **文件**：`weight_grid.cpp`、`mbis_alm.cpp`、本日志、`2026-10-30-mbis-abacus-e2e-validation.md`。

## 2026-10-30 (S6.66b): 修正 e2e 提交中失败的单测

- `19521913f` 引入了 `R=max(0,images)`（大盒 `images=0`→direct），但 `MbisMeanRadiusFixedPoint`
  仍用 `mbis_periodic_distance`(min-image) → 与 `compute_mbis(images=0)` 的 direct `r` 不一致 → 失败。
- 修正：测试改用 `norm(p−R)`（direct，匹配 `images=0`）；`compute_mbis` 的均径 `r` 用与 `pro`
  相同的 `image_translations(images)`（Fe2 `images=1`→min-image 对称；LiCl `images=0`→direct）。
- 12/12 通过；Fe2 对称 15.9998/16.0001、ρ=0.309；LiCl 2.0447、ρ=0.295。

## 2026-10-30 (S6.67): MBIS 主循环 MPI gather

- 去掉 `build_mbis` 串行守卫；按 **z 最快**布局（`ig=ixy*nz+iz`，`ir=ixy*nplane+iz_local`）
  `MPI_Allgatherv` + 重排 gather，全局 `compute_mbis`，再 scatter 权重回本地。
- 验证 `-np 1/2/4` q 完全一致（2.044532…），未约束 2.0445 = 独立 2.0447；12/12。
- 冗余在所有 rank 运行 compute_mbis（可后续优化为 rank0+bcast）。慢外循环属 mu 控制器（下一步）。
- **文件**：`weight_grid.cpp`、本日志、`2026-10-30-mbis-mpi-gather.md`。

## 2026-10-30 (S6.68): 更快的 mu 控制器（constraint_kappa_min）

- 根因：`kappa_min=0.3` 把 stiff 通道真实 `|dQ/dmu|≈0.036` 抬高，再被 `step_max=0.05` 截断 →
  ~28 外步。新增输入 `constraint_kappa_min`（默认 0.3 不变），配合 `constraint_step_max` 放大。
- LiCl delta=−0.05：`kappa_min 0.01` + `step_max 1.5` ⇒ **3 外步 CONVERGED**（q=1.99448，|res|<1e-4），
  原 ~28 步。默认行为不变（opt-in）。12/12。
- **文件**：`input_parameter.h`、`read_input_item_other.cpp`、`constraint_io.{h,cpp}`、
  `constraint_loop.cpp`、本日志、`2026-10-30-mbis-faster-mu-controller.md`。

## 2026-10-30 (S6.69): FeO charge+spin 同时约束验证（无 U）

- FeO(2Fe AFM+2O, PBE, 无 U)，MBIS，同一 Fe 上 charge+spin 两条约束。
- 小胞必须 `constraint_mbis_images 1`（0→corner 低估乱值；1→O≈7.65, Fe≈14.3, M=±2.3–2.8）。
- **两约束同时生效**；参考 Fe0 charge 14.27、spin 2.85 与独立 MBIS 一致 ⇒ 机制正确。
- **无 U 的 PBE FeO 亚稳/近简并**：微小约束步(mu≈0.05)即 BRANCH_FLIP（约束能量更低 Δ6.9eV），
  约束循环正确拒绝验证。受控 charge+spin 需 DFT+U。
- **结论**：MBIS 支持电荷+自旋同时约束；纯金属约束电荷意义不大（用户判断对），FeO 需 U。
- 文件：本日志、`2026-10-30-mbis-feo-charge-spin-validation.md`（无代码改动）。

## 2026-10-30 (S6.70): FeO BRANCH_FLIP 深析（images 语义 / 守卫 / 7eV 异常）

- `images=k` = 晶格平移壳层 R=k（`(2k+1)^3` 个；0=home/direct，1=27 最小镜像）。小胞必须 ≥1。
- `BRANCH_FLIP`：约束相 `e_guard=scf_energy+E_con` 比 mu=0 参考低 > `constraint_branch_tol`(0.001Ry)
  → 判为切分支，拒绝验证（`constraint_loop.cpp:1874-1945`）。
- 实测：纯 AFM −7637.04、纯 FM −7636.46（都收敛，差 0.6eV）；约束 FM −7643.93（低 7.5eV）。
- **同 FM 序差 7eV 不合理** ⇒ 非"参考非全局极小"；MBIS 参考 Q 与独立一致 ⇒ 非权重 bug。
  指向**能量记账**：`FINAL_ETOT` 含人为 `∫V_con ρ=μ·Q`（Fe Q~14→~8.7eV，LiCl Q~2 可忽略），
  legacy `E_con=μ(Q−t)` 对大 Q 修正不足 → **假性 BRANCH_FLIP**。
- 需 DFT+U FeO + 审计 esolver 能量（守卫用 `E_KS[ρ_con]`）才能定量确认/修复。
- **文件**：本日志、`2026-10-30-mbis-feo-branch-flip-analysis.md`（无代码改动）。

## 2026-10-30 (S6.71): 能量表达式审计（constraint vs DeltaSpin）

- DeltaSpin `escon=−Σλ·M`（计算 M，负）；constraint legacy `cc_escon=Σμ(Q−t)`、allocation `−Σμt`
  （`fp_energy.h:50`）→ **legacy 与 DeltaSpin 结构不同**，差 `ΣμQ`。
- **自旋翻转对称性判据**：plain FM(+2.4,−7636.46) vs 约束 FM(−3.6,−7643.93)，同序差 **7.5eV** ⇒
  `etot` 被污染；**LiCl(nspin1) 正常** ⇒ 标量电荷 OK，**问题在 nspin2 自旋通道**（自旋分裂 V_con
  未被 deband/cc_escon 扣除）。
- **结论**：非"参考非全局极小"、非 MBIS 权重 bug；是 **nspin2 自旋通道能量表达式未按 DeltaSpin
  扣除约束项**。修复方向：spin 修正改 `−μ_s·M`（及 charge `−μ_c·Q`）。
- **文件**：本日志、`2026-10-30-mbis-energy-audit-deltaspin-comparison.md`（无代码改动）。

## 2026-10-30 (S6.72): 修复能量表达式（legacy cc_escon → −ΣμQ，DeltaSpin 形式）

- **修复**：legacy `output_energy_correction` 由 `Σμ(Q−t)` 改为 **`−ΣμQ`**（DeltaSpin `−ΣλM` 形式，
  显式扣除 `∫V_con ρ`）；allocation/ALM 不变；audit `e_con` 保留 `Σμ(Q−t)`。
- **FeO 验证**：FINAL_ETOT −7643.93 → **−7636.23 eV**（回到参考/纯 FM），branch guard
  `de=+0.0865 Ry > 0`（约束升能，物理正确，**无假 BRANCH_FLIP**）⇒ 证实原式错误。
- **LiCl** 仍 3 步 CONVERGED（无回归）。测试：allocation 专用测试不受影响。
- **残留**：PBE-FeO 无 U 磁性不稳定（自旋翻态）→ 需 DFT+U 做受控验证。
- **文件**：`constraint_loop.cpp`、`2026-10-30-mbis-energy-audit-deltaspin-comparison.md`、本日志。

## 2026-10-30 (S6.73): MBIS 文档盘点 + 变迁索引

- 文档审计：~45 篇 MBIS spec + 本 log（S6.34–S6.72）覆盖各阶段（含更正）；但早期 spec 仍以
  已被推翻结论为主、缺 superseded 标注，且无单一索引。
- 新增 **`mbis-development-history.md`**：时间线/阶段→文档、**更正撤回台账**、
  **当前规范算法**（定义/Picard/`ρ(∂F/∂p)<1`/`images` 语义/`cc_escon=−ΣμQ`/mu 控制器/MPI gather）、
  验证状态表、限制 TODO、阅读指引。
- 给 10 篇被推翻/过时 spec 加 “⚠️ 已被取代/更正” 头注（unique-solver、hessian-certification、
  kl-multiplicity-hessian、correctness-and-symmetry、site-equivalence-fix、
  symmetrization-clarification、alm-development-summary、lcao-mbis-saturation、
  why-licl-ok-fe2-breaks、fixedpoint-jacobian-newton）。
- **文件**：`mbis-development-history.md`、上述 10 篇头注、本日志。

## 2026-10-30 (S6.74): 算法整合综述（公式/机制/实测横评）

- 新增 **`local-moment-constraint-algorithms-review.md`**：整合尝试过的全部算法
  （Becke / Hirshfeld / **MBIS** / Mulliken / d-投影 / Allocation / DeltaSpin + 求解器
  Lagrange/ALM/penalty），列出**公式**，从**物理机制**（固定形状 vs 密度自适应、空间盆 vs
  壳层投影、算符一致性、一阶/二阶）与**实际有效性**（成本/周期/稳定性/能量记账/已验证）
  两维详细对比；含 LiCl（N/偶极）与 Fe2（自旋四口径+盆内 l）实测表与跨口径注意。
- 索引页 `mbis-development-history.md` 加指向。
- **文件**：`local-moment-constraint-algorithms-review.md`、`mbis-development-history.md`、本日志。

## 2026-10-30 (S6.75): 完整演进综述（05-17 DeltaSpin→DeltaP→Allocation→MBIS）

- 新增 **`constraint-algorithms-complete-review.md`**：从 2026-05-17（DeltaSpin 参数统一）
  起，经 DeltaP（Berry/极化，`Γ_I`、`escon=−ΣλΓ`、两阶段/BFGS）、Allocation（`A_i=Q_i+Q_cW_iQ_c`）、
  到 MBIS（迭代 Slater），给出各代**公式/物理机制/优劣/实测**，共享约束框架
  （WeightGrid/通道/inject/accounting/ALM/`cc_escon=−ΣμQ`），并做**物理机制 vs 实际有效性**两维对比。
- 整合了 LiCl/Fe2/DeltaSpin/DeltaP/Allocation/MBIS/Becke/Hirshfeld/Mulliken/投影的数值与求解器对比。
- 索引页 `mbis-development-history.md` 加指向。
- **文件**：`constraint-algorithms-complete-review.md`、`mbis-development-history.md`、本日志。

## 2026-10-30 (S6.76): 完整综述扩写 + 分节整合

- 将 `constraint-algorithms-complete-review.md` 由 ~270 行扩为 **1243 行 / 17 节**，
  **分节生成**（§0–§16，各为独立小标题）后**统一拼接整合**、通读校对（代码块 36 对、表 23、
  关键数字一致）。
- 覆盖：05-17 DeltaSpin → DeltaP → Allocation → MBIS；公式、物理机制（固定 vs 自适应、
  空间盆 vs 壳层、能量记账、近零模）、实际有效性（成本/周期/稳定/力/已验证）、数值表、
  失败模式/更正台账、结论/TODO、文档映射。
- **文件**：`constraint-algorithms-complete-review.md`、本日志。

## 2026-10-30 (S6.77): MBIS 优势论证 + 开发/测试路线文档

- 新增 `mbis-why-better-and-roadmap.md`：论证 MBIS 相对 Becke/Hirshfeld/Mulliken/Allocation/
  DeltaSpin/DeltaP 的优势（密度自适应→离子性；同权重双通道；求和精确/不动点稳定；盆内 l；min-image；
  `−ΣμQ`；MPI/快速 μ），附 LiCl/Fe2 证据；**诚实边界**（不覆盖极化→DeltaP；小胞需 min-image；
  大 Q 需 −ΣμQ；磁性氧化物需 DFT+U）。
- 给出后续**开发**（P0：精确盆内 l、自动 images、大 Q 能量；P1：MPI 效率、多约束求解、力/应力；
  P2：spin-resolved、SOC、多极/ESP）与**测试**（DFT+U FeO、ORCA 基准、多体系、MPI、力/应力、回归）、
  里程碑/验收、风险。
- 索引页 `mbis-development-history.md` 加指向。
- **文件**：`mbis-why-better-and-roadmap.md`、`mbis-development-history.md`、本日志。

## 2026-10-30 (S6.78): MBIS CDFT PES 扫描（LiCl）+ 能量记账更正

- 首次沿 δ 的 PES 扫描（LiCl charge，δ=0/±0.05，`scf_thr 1e-5`/`step_max 0.5`/`kappa_min 0.05`）。
- **抓 bug**：含 `−ΣμQ` 时 E(±0.05) 相差 ~50 eV（=μQ）⇒ **`−ΣμQ` 对电荷错**（`deband` 已抵消
  电荷 `V_con`）。**回退** `cc_escon=Σμ(Q−t)` 后：E(δ)=−643.28/−642.68/−642.94，**光滑、δ=0 极小**；
  `−dE/dδ` vs μ ≈ −9.7%/+13.5%（粗扫描、近极小）。
- **更正 S6.72**："−ΣμQ 修复" 对电荷不成立；spin 通道仍待**通道感知**记账（charge μ(Q−t)、
  spin −μt/−μM 或修 cal_delta_eband），FeO 待 DFT+U 重审。
- 新增 `ABA_MBIS_REBUILD_W` 开关（冻结 vs 重建实验）。
- 文件：`constraint_loop.cpp`、本日志、`2026-10-30-mbis-pes-scan-energy-bug.md`、
  `mbis-development-history.md`（台账更正）。

## 2026-10-30 (S6.79): 自旋记账受控验证——无 bug（`Σμ(Q−t)` 对电荷/自旋都正确）

- 代码：`inject` nspin2 两通道都写、`cal_delta_eband` 两通道都读 ⇒ `deband` 对电荷与自旋都抵消 `V_con`。
- 受控 LiCl nspin2 强制 Li M=0.1 μB：plain E=−643.27975；spin E_con=−642.44150（**高于** +0.84 eV），
  M=0.09996、μ=−1.060、res=4.5e-5。若未抵消应低 `μM=−1.44 eV`（约 −643.88，**低于**），**未观察**。
- **结论**：自旋记账**无 bug**；`cc_escon=Σμ(Q−t)` 对电荷/自旋都正确；S6.72 `−ΣμQ` 为**误诊**（已回退）；
  FeO −7643.9 是**换态**（PBE 无 U 多解），需 DFT+U。
- **文件**：`2026-10-30-mbis-pes-scan-energy-bug.md`（§7）、`mbis-development-history.md`（台账更正）、本日志。

## 2026-10-30 (S6.80): MPI/GPU/PW/LCAO 覆盖度评估

- **MPI**：正确性✅（reduce_pool/Allgatherv/Allreduce，np=1/2/4 Q 一致）；扩展性⚠️（compute_mbis
  每 rank 冗余全网格、无域分解、无 OpenMP）。
- **GPU**：❌未做（纯 CPU，test -D__CUDA 移除）。
- **PW/LCAO**：共线 charge/spin 两者均接线+测试（PW 早期 e2e，LCAO LiCl/FeO）；**非共线 nspin4 部分**
  （PW inject 拒绝，LCAO alloc spinor/WeightGrid x/y 受限）。
- **力/应力（MBIS 生产）**：❌ **静默错**——`build_derivatives` 无 is_mbis→落到 Becke；`constraint_stress`
  无 MBIS guard→Becke。SCF-only e2e 未暴露；relax/MD/应力会错。模块 force 正确但仅单测。
- 建议 P0：MBIS 力/应力分支或 QUIT、PW nspin4 支持/QUIT；P1：rank0+Bcast/OpenMP/域分解、力/应力 FD；
  P2：GPU kernel。
- **文件**：`2026-10-30-mbis-mpi-gpu-pw-lcao-status.md`、本日志。

## 2026-10-30 (S6.81): P0 修复——MBIS 力/应力不再静默用 Becke 导数

- 缺陷：`build_derivatives` 无 is_mbis→落 Becke；`constraint_stress` 无 MBIS guard→Becke；
  SCF 不调用该路径故 e2e 未暴露，relax/MD/应力会静默错。
- 修复：`build_derivatives`/`constraint_stress` 对 MBIS **显式 WARNING_QUIT**（SCF 不受影响）。
- 文档给出**冻结分区正确公式** `d w_alpha/dR_J=(1_{J∈α}−w_α)(−ζ_J)w_J u_J`，供下一步实现；
  应力（应变导数）仍待实现。
- 编译通过。文件：`weight_grid.cpp`、`constraint_deriv.cpp`、
  `2026-10-30-mbis-force-stress-guard.md`、本日志。

## 2026-10-30 (S6.82): 实现 MBIS 力（冻结分区位置导数）+ FD 验证

- 新增 `WeightGrid::build_mbis_derivatives()`：
  `∂w_alpha/∂R_J = (1_{J∈alpha} − w_alpha) · ζ_J · w_J · (r−R_J)/d`（周期最小镜像），
  布局 `dw_[alpha][(J*3+d)*nrxx+ir]`；与模块 `constraint_force` 的 `dpro=ζ pro (x−R)/|x−R|` 一致。
  `build_derivatives` 的 MBIS 分支改为调用它（不再 QUIT）；**应力仍 QUIT**（应变导数未实现）。
- **FD 验证**：新增 `MbisWeightDerivativeFD`（固定 N/ζ，扰动 R，比较 `∂w_A/∂R_J` 解析 vs FD）——**PASS**。
- 全套模块测试通过（含新测试）。**注**：公式已验证；WeightGrid 端到端力 FD（`∫wρ` vs `dw_`）为后续。
- 文件：`weight_grid.{h,cpp}`、`test/mbis_alm_test.cpp`、两份 status/guard 文档、本日志。

## 2026-10-30 (S6.83): MBIS 力端到端 FD 验证通过

- 新增测试 `ConstraintDerivTest.MbisForceEndToEndFD`：解析 `dQ_0/dR_J = ∫(∂w_0/∂R_J)ρ`
  （WeightGrid `dw_`）与**扰动分数坐标 τ 重建 MBIS** 的 `dQ_0/dτ`×晶格 `L=lat0·latvec` 对比 → **PASS**。
- 测试目标 `MODULE_ESTATE_constraint_deriv` 补链 `module_mbis_alm/mbis_alm.cpp`。
- 结合 `MbisWeightDerivativeFD`（公式）⇒ **MBIS 力公式+管线端到端 FD 验证**；relax/MD 力可信。
  **应力仍 QUIT**（应变导数未实现）。
- 文件：`module_constraint/test/{constraint_deriv_test.cpp,CMakeLists.txt}`、两份 status 文档、本日志。

## 2026-10-30 (S6.84): MBIS 应力（应变导数）实现 + 端到端 FD 验证

- `build_mbis_derivatives` 同时构建 `dwe_`：`d w_alpha/deps_ab = -(1_{J∈α}-w_α)·ζ_J·w_J·(r-R_J)_a(r-R_J)_b/d`；
  `constraint_stress` 的 MBIS QUIT 移除。
- 新增 `ConstraintDerivTest.MbisStressEndToEndFD`（应变 `latvec` 重建 MBIS，`-mu dQ/dε/Ω` vs 解析）→ **PASS**。
- 结合 force 测试：**MBIS 力与应力均实现并端到端 FD 验证** ⇒ relax/MD/应力可用（冻结分区）。
- `MODULE_ESTATE_constraint_deriv` 全套通过（含 MBIS force/stress）。
- 文件：`weight_grid.cpp`、`constraint_deriv.cpp`、`constraint_deriv_test.cpp`、两份 status 文档、本日志。

## 2026-10-30 (S6.85): MPI 去冗余——rank0 计算 + Bcast

- `WeightGrid::build_mbis` MPI 路径改为：`MPI_Gatherv` **到 root**（其他 rank 只发不存全网格）；
  **仅 rank0** 运行全局 `compute_mbis`；再 `MPI_Bcast` 平坦化权重 + N/ζ 到各 rank，最后 scatter 本地。
- 去掉了此前的**每 rank 冗余全网格迭代**（`np×` → `1×`），并节省非 root 的 `rho_full` 内存。
- **一致性验证**：LiCl δ=0/δ=+0.05 在 **np=4** 与 **np=2** 结果**逐位一致**
  （p05: E=-642.9351544 eV、q=2.094535、μ=-0.89272；z00: E=-643.2797、q=2.0445）。
- 串行/单元路径不变（`pool_np==1` 走原 serial 分支；MBIS force/stress 测试仍用串行 PW）。
- 文件：`weight_grid.cpp`、本日志。

## 2026-10-30 (S6.86): MPI Scatterv（只发本地片，降内存）

- rank0 计算后将各 rank 的本地布局块打包，`MPI_Scatterv` 只发本地片；非 root 不再持 O(nxyz) 权重。
- 验证：LiCl z00/p05 在 np=4 与 np=1/2 **逐位一致**。
- 文件：`weight_grid.cpp`、本日志。

## 2026-10-30 (S6.87): MBIS 网格循环 OpenMP

- `fill_weights`（ig 外层，原子内求和，避免 P[ig] 竞争）、`compute_mbis` 的 `r[a][ig]` 与 `N/ζ` 归约
  加 `#pragma omp parallel for`。
- 验证：LiCl z00/p05 在 OMP=4,np=4 与串行/纯 MPI 结果一致（E 差 ~1e-9、q ~1e-7，OMP 浮点重排）。
  模块 gtest 串行 13/13。
- 文件：`mbis_alm.cpp`、status 文档、本日志。

## 2026-10-30 (S6.88): MBIS MPI 一致性单元测试

- 新增 `WeightGridMpiTest.MbisDistributedMatchesSerial`（np=2）：分布式 `build_mbis` 的本地权重
  与 rank0 串行参考一致（`max_diff<1e-8`）；MPI 测试目标补链 `mbis_alm.cpp`。
- 验证 Gatherv/rank0/Scatterv 的 MPI 正确性（此前仅 e2e 手工验证 np=1/2/4）。
- 文件：`test_mpi/{weight_grid_mpi_test.cpp,CMakeLists.txt}`、本日志。

## 2026-11-17 (S6.89): MBIS GPU 异构后端（CUDA/HIP）+ 端到端验证

- 新增 `module_mbis_alm` 设备后端：`mbis_alm_gpu.h`、`cuda/mbis_alm_gpu.cu`、
  `rocm/mbis_alm_gpu.hip.cu`、CPU stub；`MbisConfig::use_gpu` 调度，失败回退 CPU。
- 核设计：`pro_weights_kernel`（pro 求和 + 归一化 + 最小像距离，一次写 w/P/r_min）、
  `reduce_atom_kernel`（每原子一块、树归约、每块一次 atomicAdd）、`kl_kernel`（KL 诊断）；
  w/r_min 常驻显存，主机每步只交换 N/ζ。
- 接线：`WeightGrid::build_mbis`（`device=gpu` 时启用并打印后端）；
  `constraint_io` 放行 PW 网格权重 GPU；`Potential::sync_veff_smooth_to_device`
  在注入后重新上传 `veff_smooth`（GPU PW 哈密顿量读设备缓冲）。
- 性能：LiCl/PW/nspin1/MBIS/images=1、192³ 网格 6 步 SCF：**179 s → 58–61 s（≈3×）**。
- 正确性：GPU/CPU `FINAL_ETOT` 差 ~5e-13 eV；模块 gtest 在 images=0/1 下
  N/ζ/D/w < 1e-8；既有 MBIS 13/13、constraint 8 项回归全过。CPU-only `elecstate` 编译通过。
- 限制：LCAO/allocation/力/应力仍 CPU；ROCm 未实机；多卡 MPI 未实测。
- 文件：`module_mbis_alm/{mbis_alm.h,mbis_alm.cpp,mbis_alm_gpu.h,mbis_alm_gpu_stub.cpp,
  cuda/mbis_alm_gpu.cu,rocm/mbis_alm_gpu.hip.cu,test/...}`、
  `weight_grid.cpp`、`constraint_io.cpp`、`potential_new.{h,cpp}`、`esolver_ks_pw.cpp`、
  CMake、`2026-11-17-mbis-gpu-heterogeneous-optimization.md`、本日志。

## 2026-11-17 (S6.90): MBIS 力/应力 GPU 直算（跳过 dw_/dwe_）

- 新增 `module_constraint/{constraint_mbis_gpu.h,cuda/*.cu,rocm/*.hip.cu,stub.cpp}`：
  冻结分割导数闭式，直接从 `w_/cw_/zeta/dens/mu` 在设备上收缩出 `nat*3` 力与
  `3×3` 应力（每块一次 atomicAdd）。
- `WeightGrid::build_derivatives` 在 `is_mbis() && device=gpu` 时只置
  `mbis_gpu_deriv_`，不分配 `dw_`/`dwe_`；`constraint_force/stress` 走直算分支，
  应力补体积/Jacobian 对角项；`mu=0` 直接返回零。
- 显存：192³、2 原子、2 约束的通用导数网格约 0.68 GB(dw)+1.02 GB(dwe)；
  GPU 直算不再分配。
- 验证：新增 `MbisGpuForceStressMatchesCpu`，GPU 直算 vs CPU 通用核逐分量
  <1e-9；`MbisForceEndToEndFD`/`MbisStressEndToEndFD` 仍过；MD 生产冒烟正常输出
  `CONSTRAINT FORCE`。
- 文件：`module_constraint/constraint_deriv.cpp`、`weight_grid.{h,cpp}`、
  `test/constraint_deriv_test.cpp`、CMake、本日志。

## 2026-11-17 (S6.91): MBIS MPI 分布式 GPU 固定点

- `mbis_alm_gpu_local_step`：局部 z-plane 块（`nplane`/`startz_current`）的一次
  固定点步（pro+权重+局部 N/MR）；`want_weights=false` 时不回传权重。
- `WeightGrid::build_mbis`：`pool_np>1 && device=gpu` 时不再 gather 到 root；
  每 rank 用本地块与自己的 GPU，循环内仅 `MPI_Allreduce` N/MR，最终一步产出
  本地权重。PW 的 GPU 校验令 `kpar=NPROC`（`poolnproc=1`），仍走 serial-pool
  全网格 GPU；LCAO 多 rank pool 走分布式。
- 验证：`weight_grid_mpi` np=4 新增 `MbisDistributedGpuMatchesSerial`
  （vs CPU 串行权重 <1e-8，6/6 PASS）；LiCl/LCAO/MBIS np=2 GPU 分布式
  ETOT −643.2969955462979 eV vs CPU np=2 −643.2969955462986 eV（差 7e-13 eV，
  18.4 s vs 28.4 s）。
- 文件：`mbis_alm_gpu.{h,cu,hip.cu,stub.cpp}`、`weight_grid.cpp`、
  `test_mpi/{weight_grid_mpi_test.cpp,CMakeLists.txt}`、本日志。

## 2026-11-17 (S6.92): 分布式 MBIS 持久设备 workspace

- `MbisGpuLocalWorkspace`（pimpl）：init 一次性上传本地 rho、原子、镜像与网格/
  体积，step 只上传当前 `N/ζ` 并复用设备缓冲；避免每步 cudaMalloc + 常量 H2D。
- `WeightGrid::build_mbis` 分布式分支改用持久 workspace；`mbis_gpu_local_step`
  保留为一次性 wrapper（测试/旧调用）。
- 验证：LCAO np=2 GPU 分布式 ETOT 与之前一致（−643.2969955462979 eV），
  wall time 18.4 s → **16.3 s**；`weight_grid_mpi` np=4 6/6 PASS；
  `MODULE_ESTATE_mbis_alm_gpu` 4/4 PASS。
- 文件：`mbis_alm_gpu.{h,cu,hip.cu,stub.cpp}`、`weight_grid.cpp`、文档、本日志。

## 2026-11-17 (S6.93): serial-pool MBIS 扁平权重输出

- 新增 `compute_mbis_gpu_flat`：设备固定点直接返回扁平 `[atom][grid]` 权重；
  `compute_mbis_gpu`（MbisState 版）保留给测试/旧调用。
- `WeightGrid::build_mbis` 的 serial-pool GPU 路径改用 flat 版本，去掉
  `MbisState::w` 的嵌套 vector 往返与一份 `nat*nxyz` 峰值内存。
- 验证：LiCl/PW/MBIS 6 步 ETOT 不变（−643.9746485961 eV）；GPU 模块 4/4、
  CPU-only MBIS 13/13 通过。
- 文件：`mbis_alm_gpu.{h,cu,hip.cu,stub.cpp}`、`weight_grid.cpp`、文档、本日志。

## 2026-11-18 (S6.94): 固定 μ vs 电场；带电 nelec_delta 约束

- 固定 μ dipole-saw（μ=-0.01）与匹配电场（efield_amp=+0.005，立方胞
  `efield_amp=-μ/2`）LiCl/PW：FINAL_ETOT 差 9.9e-8 eV，力差 0.002-0.005
  eV/Å。固定 μ 偶极约束可作为电场。
- 新增 `constraint_mbis_cutoff`（默认 10 Bohr）。带电 +0.5 e：cutoff=10
  total_charge=10.48049（漏 0.0195 e），cutoff=20 → 10.499987（漏 1.3e-5）。
  负电 -0.5 e（cutoff=10）：total_charge=9.49991，residual 单调下降。
  强正电约束下弥散态会使 deficit 增至 0.15 e，需更大 cutoff/remainder。
- 修复 `constraint_alloc_report` 在非 allocation 约束下的段错误（PW/LCAO
  加 `constraint_alloc_switch` 守卫）；新增 MBIS `ΣQ != nelec` 一次性警告。
- 文件：`input_parameter.h`、`read_input_item_other.cpp`、`weight_grid.cpp`、
  `constraint_loop.{h,cpp}`、`esolver_ks_pw.cpp`、`esolver_ks_lcao.cpp`、
  `2026-11-18-fixed-mu-vs-efield-and-charged-constraint.md`、本日志。

## 2026-11-18 (S6.95): 局域离子带电约束验证；审计移至收敛帧

- 非弥散离子：Li⁺ (2e) total_charge 1.999916（漏 8.4e-5）；LiCl⁺ (9e)
  total_charge 8.999918（漏 8.2e-5），residual 0.05→0.00138 单调下降
  （scf_nmax 预算冻结）。Cl⁻ (8e) cutoff=10 漏 1.58e-3（警告），cutoff=20
  闭合 1.7e-7。结论：局域离子适合约束；弥散态需 remainder/更大 cutoff。
- MBIS `ΣQ != nelec` 审计从每次 observe 移到 `on_scf_converged`（仅收敛帧），
  避免初始原子/未收敛密度尾部的误报。
- 文件：`constraint_loop.cpp`、`2026-11-18-fixed-mu-vs-efield-and-charged-constraint.md`、本日志。

## 2026-11-18 (S6.96): MBIS reference 只构建一次 + tol/iter 可调

- `constraint_mbis_defer_reference`（默认 true）：reference 相只在 SCF 收敛帧
  构建 MBIS；中间 `Q_` 置零、`mu_eff_=mu_`，避免无权重时能量钩子崩溃。
  `observe` 增加 `scf_converged` 参数，PW/LCAO 传入 `conv_esolver`。
- `constraint_mbis_tol` / `constraint_mbis_max_iter` 输入接入 `WeightGrid`。
- 实测 LiCl 15 Å OMP=1：16 步 reference 2m39s → 58s（2.75×），
  `Q_ref`/`FINAL_ETOT` 不变（差 <1e-7 / 1e-13 eV）；tol=1e-6 再省 ~2s。
- 03 单离子 OMP=1：cutoff10/20 各 ~1m23（旧 7m10/6m40），结果不变。
- 单测：constraint_loop 58/58（CPU/CUDA）、deriv、mbis GPU 全过。
- 文件：`constraint_loop.{h,cpp}`、`esolver_ks_pw/lcao.cpp`、`weight_grid.cpp`、
  `input_parameter.h`、`read_input_item_other.cpp`、
  `2026-11-18-mbis-reference-deferral.md`、示例 README、本日志。

## 2026-11-18 (S6.97): spin 约束的 reference deferral 复测

- Fe2 bcc（0.50，nspin2，ecut 40/160，两个 spin 约束 target delta 0）：
  defer=0 21.9 s → defer=1 7.4 s（**2.96×**），Q_ref −3.980092681 μB 与
  FINAL_ETOT −6753.407264934619 eV 完全一致（35 步 reference SCF）。
- 小 Fe2（ecut 20/80，9 步）MBIS 单次构建便宜，仅 2.4→2.0 s（~18%）；
  加速随 MBIS 成本和 reference SCF 步数增长。
- charge/spin 共用同一 deferral 分支；constrained 相仍冻结一次。
- 文件：`2026-11-18-mbis-reference-deferral.md`、历史/日志。

## 2026-11-30 (S6.98): DASSP 单环化多步计划 + M0 矩阵级原型

- 依据 `约束DFT收敛的算法问题_刘歆方法体系调研与算法总结.md`，把"MBIS 借 DASSP
  确保 SCF 收敛"拆成 M0–M5（矩阵原型→真实 MBIS 降维→网格密度→`mu_schedule=dassp`
  →ABACUS e2e→鲁棒/工程）。
- **M0 完成**：`tools/mbis_dassp_explore.py`（numpy-only）在 on-site KS 型非线性模型
  上实现 DASSP 三步并对照"当前两层结构"（内层 SCF + 外层 FD-Newton）。
  - DASSP 可行性每步 `~1e-17`，对齐 `~1e-8`、KKT `r1~1e-7` 收敛；gap=1e-9、
    LICQ overlap=0.99 均成功。
  - 内层足量收敛时：gap=1e-6 DASSP 少 5.03× eigh、LICQ 0.95 少 2.26×；但 gap=1e-3
    DASSP 反而多 1.4×（1468 vs 1021）——成本优势非普适，需真实体系重测。内层预算
    受限时两层法更省 eigh 但有 `~1e-4` 能量偏差。
  - 非凸多解：DASSP 常落到比固定乘子参考更低的 KKT 点，印证"聚点/多解"。
  - 负结果：光滑矩阵模型**未复现** CDFT 双环失败；需真实 KS 内层（M1/M3）。
  - 建模 bug（已修）：rank-p 投影算符的 rank-1 约束值 `≥0`，负目标不可行 → μ 无界。
- 未改 ABACUS 源码；`constraint_loop`/`mu_solver` 保持原状。
- 文件：`tools/mbis_dassp_explore.py`、`2026-11-30-mbis-dassp-m0-exploration.md`、本日志。

## 2026-11-30 (S6.99): MBIS-DASSP M1 真实 W（O3）降维模型

- `tools/mbis_dassp_real.py`：真实 cube（O3 45³，N=18）→ MBIS 权重 → 79 维实
  平面波基 → `W_A=∫w_A φφ`（DASSP 式 2.2）→ DASSP vs 两层法。未改源码。
- **求和规则真实后果**（实测）：`Σ_A W_A=I`（1e-15）⇒ (i) 目标须 `Σb_A=Tr(Y)`;
  (ii) **乘子有共同平移 gauge**：两层法 centered μ=`[0.6,0,-0.6]` 与 μ_ref 逐位一致，
  raw shift `+0.69`。→ 输出约束力须去均值/声明零点。
- 真实 Gram `M=Tr(W_A W_B)` 对清晰分片 `cond=4.07`，**不奇异**；`M` 奇异来自分片
  重叠或把总电荷当额外约束（修正 M0 的默认担心）。
- **DASSP 需调 β**：论文默认 β=20 在 n=79,p=18 **不收敛**（8000 步 align 9.5e-8）；
  β=5 收敛（5170 步，feas 1.8e-15，gap_min 7.9e-3）。
- **成本随非线性翻转**：U=0.15 两层法 eigh 少 3–7×；U=1.0 两层法 3150–4240 vs
  DASSP 2393（DASSP 省 1.3–1.8×）。可行性 DASSP 恒 ~1e-15。
- 多解：DASSP 常落不同 KKT 点（能量差仅模型非凸指示）。仍未复现 CDFT 双环失败
  → 需重叠分片与小能隙（M2）+ 真实 KS 内层（M3/M4）。
- 文件：`tools/mbis_dassp_real.py`、`2026-11-30-mbis-dassp-m1-real-w.md`、本日志。

## 2026-11-30 (S6.100): MBIS-DASSP M2 重叠分片 / LICQ 与秩揭示投影

- `tools/mbis_dassp_licq.py`：O3 网格 + 重叠高斯分片 `w_A=g_A/Σg`（POU），
  σ=0.8→100 把 Gram `M_ab=∫w_a w_b` 的 `cond` 从 1.5 推到 **1.6e7**。
- **Part A（网格仿射投影，目标=0↔1 转移 0.5 e）**：
  - σ≤30：朴素/截断等价；σ=60/100 朴素 `|μ|~1e3–7e3`、投影后 `min ρ≈-1…-3`
    （非物理负密度）却仍压代数约束到 `1e-10`；**秩揭示**（rcond=1e-6）把 `|μ|`
    压到 O(10)/O(1)，并把不可分辨的 0.5 e 个体转移显式留成 `res=0.5`。
  - **约束合并** {0,1}（σ=60）：`cond 2.1e6→4.5e5`，团体转移可行到 `2.7e-11`。
  - 结论：重叠时个体布居不可独立控制；应用秩揭示/合并，**禁止对角 jitter**。
- **Part B（端到端 DASSP，重叠 W，可行目标）**：`cond` 到 `4.8e4` 仍收敛
  （feas~1e-15，r1~1e-8），截断与否差异小（低重叠 1089→966 步）；秩揭示是
  "不可行/噪声目标 + 数值鲁棒"的保险，可行路径不受损。
- 给 M3 的硬规则：`cond(M)>1e6` 切截断/合并；输出被丢弃方向残差；μ 去均值；
  β 初值 5（非论文 20）；四指标（r1/r2/对齐/gap）监控。
- 文件：`tools/mbis_dassp_licq.py`、`2026-11-30-mbis-dassp-m2-licq.md`、
  `tools/mbis_dassp_explore.py`（+`solve_gram`/`rcond`）、本日志。未改源码。

## 2026-11-30 (S6.101): MBIS-DASSP M3a 可移植投影/对偶核心（C++）

- 架构判断：可观测量空间 DASSP 退化为阻尼对偶 = 现有 ALM；结构收益需密度层 X/Y
  分裂（新 SCF 驱动）。故 M3 拆 M3a（核心）/M3b（接线）；M3a 完成。
- 新增 header-only、仅 STL 的 `module_mbis_alm/dassp_projection.h`：
  - `solve_gram_symmetric(M,rhs,rcond)`：对称 Jacobi 特征分解 + 截断逆（秩揭示）；
  - `gauge_fix(mu)`：去共同平移（ΣW_A=I 的 gauge）；
  - `adapt_beta(r1_prev,r1,r2_prev,r2)`：r2 停滞/r1 改善→×2，反之 ×0.5。
- 自测 `tools/dassp_projection_test.cpp`（g++ 8.4，纯 main）**全 PASS**：
  - 良态精确；合成近奇异朴素解 4e6、截断有界且残差=丢弃分量；
  - **与 M2 真实 Gram（σ=60，cond 2.1e6）交叉验证**：C++ 截断 `max|μ|=55.98`、
    `residual=0.4999`；Python `55.983/0.499929`；朴素 939。逐值一致。
- 未改源码/构建；`constraint_loop`/`mu_solver` 不变。
- 文件：`source/source_estate/module_mbis_alm/dassp_projection.h`、
  `tools/dassp_projection_test.cpp`、`2026-11-30-mbis-dassp-m3a-projection-core.md`、本日志。

## 2026-11-30 (S6.102): MBIS-DASSP M3b 约束循环诊断接入（默认关闭）

- 新增 `module_constraint/constraint_dassp.h`（header-only）：`dassp_local_gram`
  （`M_ab=dV Σ cw_a cw_b`，与观察量 Q 同构）、`dassp_condition`、`dassp_diagnose`
  （秩揭示残差 + gauge μ，复用 M3a 核心）。
- `constraint_loop.{h,cpp}`：新增 `print_dassp_diagnostics`，在 `print_audit_line`
  末尾调用；**env-gated**（`ABA_CONSTRAINT_DASSP_DIAG`、`..._RCOND` 默认 1e-6），
  只读 `wg_/Q_/targets_/mu_` 写日志，**不改 μ/能量/收敛**；Gram 走
  `Parallel_Reduce::reduce_pool`（同 observer）。
- 单测 `tools/constraint_dassp_test.cpp` **全 PASS**：清晰分片 cond 1.07、残差 2e-16；
  重叠 σ=2 cond 5.48e7、dropRes 0.497；M2 实测 Gram cond 2.11e6、dropRes 0.4999、
  rank 2；gauge [-1,0,1]。
- 回归：重编 `MODULE_ESTATE_constraint_loop`，**58/58 PASSED**（env 未设与设了都过）。
- 边界：单测夹具多为单约束且审计走 `ofs_running`，故 env-on 输出未在 gtest 中显示；
  逻辑由独立单测验证。
- 下一步：M3c（可选把秩揭示投影作用到乘子，默认关）/ M4 e2e。
- 文件：`module_constraint/constraint_dassp.h`、`constraint_loop.{h,cpp}`、
  `tools/constraint_dassp_test.cpp`、`2026-11-30-mbis-dassp-m3b-loop-diagnostics.md`、本日志。

## 2026-11-30 (S6.103): MBIS-DASSP M4 真实密度诊断 e2e（二进制 e2e 阻塞记录）

- **真实密度诊断（完成）**：O3 真实 MBIS 权重 → 网格 Gram
  本征值 `[469.5, 932.4, 1210.3]`、**cond=2.578**；0↔1 转移与团体转移均
  `dropRes~3e-16`、`rank=3`、`|μ|~1e-3` → **生产 MBIS 分片良态，守卫安静**
  （与 M1 小基 cond≈4 一致）。对照 M2 人工重叠 σ=60：cond 2.1e6、dropRes 0.5。
- **二进制 e2e 阻塞**：预编译 `bin/abacus_basic_ser`、`build_lts_gpu_debug/abacus`
  均不含 MBIS（strings 计数 0）；`build_fix_cpu` 陈旧，reconfigure OK 但需
  **582 个对象全量重编**，本会话未做。已给出干净构建 + 运行 Fe2 示例 + 读
  `dassp diag` 的精确命令。
- 设计含义：真实 MBIS 默认不触发 LICQ；守卫应默认开（多约束时廉价），以
  `condM>1e6 或 dropRes>constraint_thr` 警示"目标不可独立实现"。
- 文件：`2026-11-30-mbis-dassp-m4-e2e-diagnostic.md`、本日志。未新增代码。

## 2026-11-30 (S6.104): MBIS-DASSP M4-full 全量构建 + 真实 e2e（Fe2/LiCl/Fe3O4）

- **全量构建成功**：reconfigure + `cmake --build build_fix_cpu --target
  abacus_basic_para -j8`，582 对象，EXIT=0；新二进制含 `dassp diag`/`constraint_mbis`。
- 开 `ABA_CONSTRAINT_DASSP_DIAG=1` 跑真实输入：
  - **Fe2（spin, PW）**：`condM=1.3201 rank=2 dropRes=0`；1 外步/35 SCF 收敛；
    `FINAL_ETOT=-6753.407264935692 eV`，与历史 `-6753.407264934619` 差 ~1e-9 eV
    → **诊断零扰动**。
  - **LiCl+（charge, PW）**：`condM=3.406 rank=2 dropRes~1e-18`；9 外步/75 SCF；
    `max_residual=4.99e-4`；`muGauge` 收敛到 `[-0.458,+0.458]`；ETOT `-633.807040762705 eV`。
  - **Fe3O4（LCAO+U, m=3）**：`condM=1.118 rank=3 dropRes=0`（诊断正常）；但 200 步内
    未收敛（residual 24.25，`constraint_start_constrained`+原子初猜）——已知混合价/强关联
    难题，与 LICQ 无关。FeO 无已提交 MBIS 示例，用 Fe3O4 代表氧化物。
- 结论：真实 MBIS `condM≈1.1–3.4`、`dropRes≈0` → 守卫安静、秩揭示默认不必开；
  M2 的人工重叠（cond 1e6、dropRes 0.5）才是触发场景。诊断只读、可生产使用。
- 文件：`2026-11-30-mbis-dassp-m4full-e2e.md`、本日志。

## 2026-11-30 (S6.105): MBIS-DASSP M5 诊断开关转正式 INPUT + 审计字段

- 新增 INPUT：`constraint_dassp_diag`（默认 false）、`constraint_dassp_rcond`
  （默认 1e-6，`[0,1)` 守卫）；env `ABA_CONSTRAINT_DASSP_*` 保留为实验覆盖。
- 诊断不再单独打印，而是把 `condM/rank/dropRes/muGauge` **追加到 CONSTRAINT_AUDIT
  同一行**（仅开关打开时）；`constraint_loop` 的 `print_dassp_diagnostics` 改为
  `dassp_diag_suffix()`。
- 改动：`input_parameter.h`、`read_input_item_other.cpp`、`constraint_io.{h,cpp}`、
  `constraint_loop.{h,cpp}`。
- 验证：
  - `MODULE_ESTATE_constraint_loop` **58/58 PASSED**；
  - 主程序增量构建 **396 对象，EXIT=0**；
  - Fe2 e2e（INPUT `constraint_dassp_diag 1`，无 env）：审计行出现
    `condM=1.3201 rank=2 dropRes=0 muGauge=[0,0]`；关闭时 `grep condM=0`（legacy 不变）；
    ON/OFF ETOT 差 ~1.1e-9 eV（SCF/OpenMP 噪声，诊断只读）。
- 结论：真实 MBIS（Fe2/LiCl）`condM≈1.3–3.4`、`dropRes≈0`，默认无需秩揭示；诊断可
  生产使用且零扰动。
- 文件：上述源码、`2026-11-30-mbis-dassp-m5-input-and-audit.md`、本日志。

## 2026-11-30 (S6.106): MBIS-DASSP 收尾——完整算法探索报告

- 汇总 M0–M5（公式/代码/测试/改进/再分析）为单一完整报告
  `2026-11-30-mbis-dassp-complete-algorithm-report.md`。
- 关键结论不变：真实 MBIS 良态（`condM≈1–3`、`dropRes≈0`）；DASSP 可迁移价值 =
  可行性诊断 + gauge + 秩揭示/合并 + β 经验；小能隙保证需密度层单环驱动（未落地）。
- 生产件：`constraint_dassp_diag/rcond`（默认关、只读、并入审计）；核心
  `dassp_projection.h`；58/58 回归 + 真实 e2e。
- 已更新 `mbis-development-history.md` 索引指向本报告与分轮文档。
- 文件：`2026-11-30-mbis-dassp-complete-algorithm-report.md`、历史索引、本日志。

## 2026-11-30 (S6.107): 新体系扩展 L1——Si(100) slab + 电场/约束诊断

- 目标拆分：L1 电子结构/约束响应（本轮做）、L2 声子（需 phonopy）、L3 热导率 κ
  （需 ShengBTE/ML 势，本环境未装）。κ 未在本轮计算。
- 用 ASE 构造 Si(100) slab（2 层、16 原子、反演对称、12 Å 真空），PW/PBE/ecut30、
  Si_ONCV_PBE-1.0.upf。
- **Case B（两表面片段电荷约束 + `constraint_dassp_diag`）**：3 外步/SCF 62 步
  `CONVERGED`；`max_residual=2.97e-5`；`condM=1.1406 rank=2 dropRes≈3.4e-21
  muGauge=[-0.01848,+0.01848]`；ETOT −1703.322478398936 eV。→ 新体系分片仍良态。
- **Case A0/A1（零场 vs `efield_flag` 0.005）**：均 CONVERGED；ETOT
  −1703.335177664698 vs −1703.44116937929 eV，ΔE≈−0.106 eV（示意性 sawtooth 场响应，
  非收敛极化率）。
- 观察：2 层 slab 悬键/表面态导致两半布居不对称（q 34.05 vs 29.94），与约束病态无关；
  `total_charge=63.9998 vs nelec=64`（MBIS 真空尾小亏损，可用 remainder）。
- 文件：`2026-11-30-mbis-dassp-l1-si-slab-efield.md`、总报告 §5.7、本日志。未改源码。

## 2026-11-30 (S6.108): 对《补充测试清单 v2》的 MBIS 可准备度映射

- 新增 `2026-11-30-mbis-supplementary-test-mapping.md`：总结 M0–M5/L1 + P0-2 实测，逐条
  映射 T01–T32（✅可立即做 / 🟡原型可做 / 🟠需工具 / ❌阻塞）。
- 现状判断：
  - 结构/可行性/gauge（T01/T02/T04/T05/T16/T26/T32）就绪；
  - 收敛机理（T08 χ、T09 相图、T13 停滞、T15 ρ）缺 → 只能写"部分"；
  - MBIS 准确性：T19 已起步（P0-2：LiCl⁺ 同密度 MBIS/Becke/Hirshfeld 的 Li 电子数
    2.025/2.827/2.751，ETOT 差 ~1e-9），但缺外部参考（T27）与 `E*(b)/μ(b)`；
  - MBIS 特有 T17(`W[ρ]` 增益)/T18(滞后安全) 应优先补；
  - DASSP 单环 vs 双层（真实 KS）仍未实现，不能评估"确保 SCF 收敛"硬主张。
- P0-3 收敛 sweep 被用户中止（未完成，`/tmp/p3` 草稿未入库）。
- 建议先做：T04→T02→T01→T26→T08；MBIS 特化先补 T17/T18/T19。
- 文件：`2026-11-30-mbis-supplementary-test-mapping.md`、本日志。

## 2026-11-30 (S6.109): MBIS 云端测试集 + 10s smoke + Bohrium(`lbg`) 提交套件

- 新增 `cloud_tests/`：10 个算例（fe2/licl/fe3o4/h2o×3/pt_slab/si_slab×2/dipole），
  `manifest.tsv`、`smoke.sh`、`run_all.sh`。
- **10s smoke 全部通过（0/10 failures）**：Fe2 10s 内 DONE；其余正常启动、长算例超时（预期）。
- `pip install bohr-cli` 在 PyPI **不可得**；官方 Bohrium CLI 为 **`lbg`**（1.2.29，
  Home-page bohrium.dp.tech），已安装；`bohrium` SDK 因缺 `bohrium_api` 不可装。
- 新增 `cloud_tests/lbg/`：`run_case.sh`、`submit_all.sh`、`job.template.json`、`README.md`；
  `DRY_RUN=1` 已验证 10 个算例打包与 `job.json` 正确。
- 真正提交仅差：`lbg config account` 登录 + `LBG_PROJECT_ID/IMAGE/MACHINE/PP_DIR`
  四项；要 `condM/dropRes` 需上传自带二进制（`LBG_EXTRA_FILES=abacus_basic_para`）。
- 文件：`cloud_tests/`、`2026-11-30-mbis-cloud-testset.md`、本日志。未改源码。

## 2026-11-30 (S6.110): MBIS 云端提交配置（按 Bohr 模板，bohrium_vtnn）

- 按 `可靠性测试设计集/generate_submission.py`+README 模板改造 `cloud_tests/`：
  - `build_jobs.sh`：`cases/`→`jobs/<id>/`，自带 UPF/ORB、`pseudo_dir .`、约束算例加
    `constraint_dassp_diag 1`、Fe3O4 `init_chg atomic`；
  - 复制 `generate_submission.py`；新增 `generate.sh`（env→生成）、`.env.example`、`README.md`；
  - 生成 `submit/`：10 个 `configs/*.json` + `create_group.sh/submit_all.sh/run_all.sh`+
    `manifest.json`，命令 `OMP_NUM_THREADS=7 abacus |tee out.log`，`max_run_time=3600`，
    脚本用 `/root/.bohrium/bohr ... -g GROUP_BID`。
- **dry-run 验证**：临时 `group.env` 下 `DRY_RUN=1 submit_all.sh` 正确打印 10 条提交命令。
- 镜像（用户打）需含本仓库 ABACUS（`constraint_dassp_diag`）；PP 随 jobs 自带，无需镜像内。
- 本机无 `/root/.bohrium/bohr`、`lbg` 未登录 → 提交在 bohrium_vtnn 执行。
- 文件：`cloud_tests/{build_jobs.sh,generate.sh,generate_submission.py,.env.example,README.md,
  jobs/,submit/}`、`2026-11-30-mbis-cloud-submission-config.md`、本日志。

## 2026-12-01 (S6.111): 约束测试 DRHO 收敛曲线重绘（不收敛案例图谱）

- 纯分析轮。盘点 `tests/`：1061 个文件含 DRHO/审计标记，714 个含迭代曲线，
  其中**不收敛/崩溃 52 个**；解析规则 = ITER 表倒数第二列为 DRHO
  （兼容 PW 与自旋两种表头），脚本与图片归档于
  `docs/superpowers/specs/2026-12-01-scf-drho-replot/`。
- 不收敛三种形态：①失控漂移（MgO δ=−2.0，800 步，ETOT 上移 50 eV 后触发
  C-29 崩溃）；②平台期拉锯（Fe₂ alloc 无保护变体在 1e-7→1e-2 间振荡，
  trust-region 变体收敛到 1e-10）；③预算耗尽（trust39@200→7e-7、
  m5_dipole→2e-6、FeO DFT+U+DS@50→2e-5）。
- 归档缺口：FeO 扫描与 MgO S1–S4 的 stdout 已裁剪，DRHO 轨迹不可考，
  仅存 outer 步 .audit；后续测试应保留完整 running_scf.log。
- 文件：`2026-12-01-scf-drho-replot.md`、`2026-12-01-scf-drho-replot/plot_drho.py`、
  fig1–fig5、本日志。

## 2026-12-01 (S6.112): dipole 用 MBIS 分区方案可行性 + 数值探针

- 结论：**分区只改变分解、不改变总偶极**。`Σ_A w_A=1 ⇒ ∫ρr = Σ_A(N_A R_A+p_A)`，
  故完整分区和恒等于坐标偶极 `ΣZ R−∫ρr`；作为约束与现有 DipoleMolecular 等价
  （无增益）。真正增量是逐盆偶极 `p_A` 分解/局部约束。
- 数值探针 `tools/mbis_dipole_probe.py`（复用 `mbis_prototype.read_cube`）：
  - H₂O 192³：恒等式残差 **1.45e-14**，POU=0，ΣN−N_elec=0，|D|=0.7654 e·Bohr，
    monopole |D_mon|=0.9898，basin |p_el|=0.2244（**占 29.3%**）；
  - 12 原子水盒 125³：残差 **1.10e-13**，|D|=1.4635，basin 占 **27.8%**；
  - BN bulk 64³（仅机精度对照）：残差 0，basin 占 49.2%（bulk 偶极无物理意义）。
  → 观测层可行（分解精确）；**monopole-only 近似误差 ~29%**，不能替代真偶极约束。
- 约束通道：完整分区和≡现有；monopole 需 `cw=ΣR_A w_A` + 显式坐标项；
  逐盆 p_A 是全新局部可观测量，受 S6.100 LICQ 限。建议优先做 M1 观测分解。
- 文件：`2026-12-01-mbis-dipole-partition-feasibility.md`、
  `tools/mbis_dipole_probe.py`、本日志。

## 2026-12-01 (S6.113): 周期偶极：Berry 相位 vs saw 场 vs MBIS 分区

- 问题：周期体系偶极是否必须 Berry（DeltaP 的 Γ 估计）？MBIS 能否替代？
- 结论：**看目标**。bulk 物理极化 P/Z*/刚度 → 必须 Berry 相位（`deltap_berry.cpp`
  的 Wilson loop `Γ_I`，mod e·a/Ω 多值）；有真空回返区的周期约束 → `DipoleSaw`
  （S6.94 已验证 fixed-μ saw ≡ 电场，ETOT 差 1e-7 eV）；分子 → `DipoleMolecular`。
- **MBIS 是密度基**：能给出周期相容的分解（`N_A,p_A`，离子极限逼近 Berry），
  但拿不到 k 间重叠相位、不消除模晶格多值、无 branch/gauge 机制 →
  **不能替代 Berry 做 bulk 极化**；S6.112 的"分区和≡∫ρr"在周期下同样病态。
- saw 边界（既有文档）：零平均锯齿场，return/decay 区必须在真空；bulk 改用
  slab+真空或 finite-field/Berry。
- 文件：`2026-12-01-periodic-dipole-berry-vs-mbis.md`、本日志。

## 2026-12-01 (S6.114): MBIS 极化分解工具 `tools/mbis_polarization.py`

- 新增工具：逐原子 `N_A/q_A/p_A/D_A/P_A` + 总偶极 + 恒等式/POU/电子数审计，
  stdout 报告 + `--json`；复用 `mbis_prototype.read_cube/coords`，不改 ABACUS 源码。
- 数学：`D=Σ_A(Z_A−N_A)R_A−Σ_A p_A`，独立核对 `D_direct=ΣZ R−∫ρr`；
  真空点 `S=0` 记入 `unassigned_electrons`，不污染 POU。
- 验收（单测 5/5）：H₂O 残差 **1.38e-14**、`|D|=0.765362` e·Bohr（Debye 1.945）；
  水盒残差 **1.08e-13**、`|D|=1.463461`；BN 残差 0（bulk 偶极仅作恒等式对照）；
  两次运行 stdout/JSON bit-identical。详见
  `2026-12-01-mbis-polarization-decomposition-test.md`。
- 修复：非中性阈值 1e-6→1e-4（避免 cube 积分误差 ~1e-5 误报）；设计文档同步。
- 已知：逐原子 `D_A` 原点相关（大数相消），只有总和物理；v1 不含自旋/周期/Berry。
- 文件：`tools/mbis_polarization.py`、`tools/test_mbis_polarization.py`、
  设计/测试文档、本日志。

## 2026-12-08 (S6.115): DASSP 求解器替代——自包含核心 + SCF 级重构骨架（第 1 轮）

- 承接 S6.98–S6.114（此前 DASSP 仅诊断/投影核心）。本轮把 M3a/M3b 的核心扩展为
  **可作为求解器的 ADMM 引擎**，并落地 SCF 级重构的骨架。
- **核心（Tasks 1–6，已验证）**：新增 header-only、纯 STL 的
  `source/source_lcao/module_deltaspin/dassp_solver.h`（`herm_trace`、复 Hermitian
  `herm_eigh`、`DasspProblem`、`DasspParams`、`DasspDiagnostics`、`DasspSolver::run`
  三步 ADMM + 秩揭示投影 `mbis_alm::solve_gram_symmetric` + clipped BB + Λ 对偶）与
  `dassp_model_problem.h`；`tools/dassp_solver_test.cpp`（7 组全 PASS），runner
  `tools/run_dassp_solver_test.sh`。**X 步取最大-p**（对齐原型 `aV[:, n-p:]`）。
  独立 reviewer APPROVE；与 `tools/mbis_dassp_explore.py` 逐值一致
  （`‖Y_cpp−Y_proto‖_F=5.6e-6`，同一不动点）。纠错：计划初稿误写"最低-p"，已修正。
- **可行性结论**：真正密度矩阵、电荷自洽的单环 DASSP 必须进 **esolver SCF 主循环**
  （任意 AO 广义本征 `A=Y+(1-δ)/βΛ`、DMR 写回、`H(Y)` 重建、多 k/MPI），非 λ 内层。
  详见 `2026-12-08-dassp-scf-single-loop-refactor-design.md`。
- **SCF 级重构骨架（默认关、可编译）**：`sc_lambda_strategy=dassp` + `dassp_beta/delta/
  tau/max_iter`（`input_parameter.h`、`read_input_item_other.cpp`）；`SpinConstrain::
  run_dassp_loop` 声明（`spin_constrain.h`）；`dassp_loop.cpp`（complex<double>：显式
  告警 + 回退 BFGS）、`template_helpers.cpp`（double no-op）；`esolver_ks_lcao.cpp`
  分派；`CMakeLists.txt`。`-fsyntax-only` 5 TU 全 OK；`deltaspin` 目标 **EXIT=0**。
- 未做全量链接/e2e（按约定"本轮不追求全通"）；`dassp` 默认关，legacy 未改动。
- 设计/文档：`2026-12-08-dassp-single-loop-lcao-deltaspin-design.md`、
  `2026-12-08-dassp-scf-single-loop-refactor-design.md`、
  `2026-12-08-dassp-round1-core-and-skeleton.md`、
  `docs/superpowers/plans/2026-12-08-dassp-single-loop-lcao-deltaspin.md`、本日志。
- 文件清单：新增 `source/source_lcao/module_deltaspin/{dassp_solver.h,
  dassp_model_problem.h,dassp_loop.cpp}`、`tools/{dassp_solver_test.cpp,
  run_dassp_solver_test.sh}`；修改 `spin_constrain.h`、`template_helpers.cpp`、
  `input_parameter.h`、`read_input_item_other.cpp`、`esolver_ks_lcao.cpp`、
  `module_deltaspin/CMakeLists.txt`。
- 下一步（S2）：`DasspLcaoProblem` 只读（W_a 折叠 / Y 读取 / `M_ab=Σ_k Re Tr(PI_a PI_b)` /
  `xstep` via `diag_hegvd`，np=1 gamma 子用例）→ Y 步 + H(Y) 重建 → 非共线
  `27_LCAO_DS_S4_Z` 对照 BFGS → 多 k/MPI + 全量构建 + e2e。

## 2026-12-08 (S6.116): DASSP S2 增量——广义 Hermitian 本征 + 占据投影 helper

- `dassp_solver.h` 新增 `herm_eigh_generalized(A,S,ev,X)`（Cholesky 归约，S-正交归一）与
  `occupied_projector(A,S,p,X,P,gap,weights)`（中心化最大-p/gap/投影，LCAO X 步复用）；
  `ModelProblem::xstep` 改走 `occupied_projector(...,S=I)`。
- 修复：`cholesky_lower` 原无条件对角正则会给 `S=I` 引入 ~1e-12 偏置；改为仅在枢轴
  `d<=floor` 时加正则，`S=I` 恢复精确。
- 测试：`tools/dassp_solver_test.cpp` 新增两组（generalized eigh、metric-S projector），
  合计 **24 断言全 PASS**、`-Wall -Wextra` 干净。
- 未改 ABACUS 源码/构建（`dassp_solver.h` 仍为 header-only 单测核心）；骨架不变。
- 下一步：S2b 接 `DasspLcaoProblem`（读 `dm_`/`pre_hr`/`pelec`，X 步 `occupied_projector`
  + `diag_hegvd`，`M_ab=Σ_k Re Tr(PI_a PI_b)`），需全量构建/运行窗口。

## 2026-12-08 (S6.117): DASSP 骨架 e2e 验证（非共线 Bcc-Fe₂，legacy + dassp 回退）

- 全量构建：`cmake --build build --target abacus_basic_para -j14` → **664 对象，EXIT=0**，
  二进制内建 `sc_lambda_strategy=dassp`（strings 命中 5），无 error。
- `27_LCAO_DS_S4_Z`（noncolin 1，nspin=4，Bcc Fe₂，z 约束 M=±2.0）：
  - legacy `bfgs`：EXIT=0，127 s，`FINAL_ETOT=-6777.701043903311 eV`（基线，无回归）。
  - `dassp`（骨架）：EXIT=0，`FINAL_ETOT=-6777.701078358505 eV`；`warning.log` 每外步打印
    "SCF-level DASSP single loop is not yet implemented ... falling back to BFGS"。
  - ΔETOT 3.4e-5 eV（独立运行非确定性量级，同一物理结果）。
- 结论：INPUT→esolver 分派→`run_dassp_loop`→BFGS 回退链路端到端可用；`double` 特化
  no-op 与三个 `ESolver_KS_LCAO<TK,TR>` 实例化均编译/链接通过；legacy 未受影响。
- 新增用例 `tests/17_DS_DFTU/dassp_fe2_s4`（INPUT 加 `sc_lambda_strategy dassp`）。
- 文档：`2026-12-08-dassp-s2b-e2e-skeleton-validation.md`、本日志。
- 下一步（S3）：用 `DasspLcaoProblem` 实现真正 X/Y/Λ 单环（`occupied_projector` 广义本征 +
  `M_ab=Σ_k Re Tr(PI_a PI_b)` + `H(Y)` 重建 + λ 写回），先 np=1/gamma，对照 BFGS。

## 2026-12-08 (S6.118): DASSP S3a——真实 DMR/投影 Gram 只读探针（非共线 Bcc-Fe₂）

- `run_dassp_loop`（complex<double>）加 opt-in `ABA_DASSP_PROBE=1` 只读诊断：经 `p_operator`
  读 `pre_hr[a]`，算 `Tr(P_a P_a)`（约束 Gram 对角），打印，再回退 BFGS（不改物理）。
- 实测 `dassp_fe2_s4`（noncolin nspin=4，Bcc Fe₂，2 个 z 约束）：
  `constraints=2 maxTr(WaWa)=63.3152 sum=126.63` → on-site Gram 近对角、良态，
  跨原子~0，rank-revealing 不触发（与 S6.104 MBIS `condM≈1–3` 一致）。
  回退告警 99 次，收敛 `FINAL_ETOT=-6777.701002879971 eV`。
- 构建：仅重编 `dassp_loop.cpp`+relink，EXIT=0。
- 文件：`source/source_lcao/module_deltaspin/dassp_loop.cpp`、
  `2026-12-08-dassp-s2b-e2e-skeleton-validation.md` §6、本日志。
- 下一步（S3b）：`DasspLcaoProblem` 用 Gram + `occupied_projector` 实现 X/Y/Λ 与 `H(Y)`
  重建，替换回退；先 np=1/gamma，对照 BFGS。

## 2026-12-08 (S6.119): DASSP S3b-X——真实 H(k),S(k) 广义本征 X 步验证（非共线 Bcc-Fe₂）

- `run_dassp_loop` 加 opt-in `ABA_DASSP_XCHECK=1`（outer_step==1、np=1 dense）：取稠密
  `H(k),S(k)`（`hamilt->updateHk/matrix`），`herm_eigh_generalized` 求 `H X=S X ε`，
  检残差与 `X^H S X=I`（O(n³)）。
- 实测 `dassp_fe2_s4`（nspin=4，Bcc Fe₂，nk=4，nlocal=108=2×54 自旋子）：
  `maxResidual=3.66e-13 maxOrthErr=2.55e-14 max|ev-ekb|=0.0755` → X 步线性代数在真实
  非共线数据上正确；`ev-ekb` 差异为 H/λ 时序，非本征错误。回退 99 次，收敛
  `FINAL_ETOT=-6777.701031 eV`。
- 修复：初版 orthonormality O(n⁴) 导致 600s 超时；改 O(n³) 且仅首外步，运行<500s 完成。
- 文件：`dassp_loop.cpp`、`2026-12-08-dassp-s2b-e2e-skeleton-validation.md` §7、本日志。
- 下一步（S3c）：接 Y/Λ 步（G、仿射投影、H(Y) 重建、λ 写回），np=1 对照 BFGS。

## 2026-12-08 (S6.120): DASSP S3c 前置——自旋子约束算子 W_a(k) 与矩表示解码（非共线 Bcc-Fe₂）

- `run_dassp_loop` 加 opt-in `ABA_DASSP_WCHECK=1`：折叠 `pre_hr[a]`→`W_a(k)`，与旋量 DMK
  收缩比较 `Q_a` 与 `Mi_z`。修复初版按轨道维（54）分配缓冲导致的 `malloc invalid size` 崩溃。
- 关键发现：nspin=4 `pre_hr` 已是**自旋子维**（nbasis=nrow=108=2×54）；DMK 布局**交错**
  （2*orb+spin）；`Tr(pre_hr·Y)` 给**电荷**（≈3.43），需 **σ_z 加权**得矩；
  `Mz=Σ_k Tr((σ_z⊗P_a)Y)`、每 k 权重 1（用 `kv_.wk` 会小 n_k 倍）。
- 实测 `dassp_fe2_s4`：`Mi_z=±2.15`，`Qz_interleaved=±2.16`，`absErr≈0.012/0.013`（~0.6%，
  残差来自 DMK↔DMR 折叠一致性）→ **自旋子约束算子/密度层矩表示已验证**。
- 构建仅重编 `dassp_loop.cpp`+relink EXIT=0；回退 BFGS 不变。
- 文件：`dassp_loop.cpp`、本日志、`2026-12-08-dassp-s2b-e2e-skeleton-validation.md` §8。
- 下一步（S3d）：用已验证 `W_a(k)/Q_a/M_ab` 实现 Y-step + `H(Y)` 重建 + λ 写回，对照 BFGS。

## 2026-12-08 (S6.121): DASSP S3d——Y 步数学在真实密度上验证 + 集成边界明确

- `run_dassp_loop` 加 opt-in `ABA_DASSP_YSTEP=1`：真实密度上算 `Qz`、`M_aa=Σ_k Tr(P_aP_a)`、
  `μ=(b−Q)/M_aa`。实测 `dassp_fe2_s4`：`Qz=±2.16, bz=±2, Maa=264.35, μ_affine≈∓6e-4/7e-4`。
- 结论：Y 步 `Q/M/μ` 良定；但 `μ_affine` 单位 μB（M 为算子 Gram），非物理 λ（Ry）。
  忠实 Y 步写回+电荷自洽必须拦截 esolver 密度更新（DASSP Y 替代 Broyden 混合）——
  剩余 SCF 级集成（重构设计 §3.1/§3.3）。
- 已验证可复用件：X 步广义本征（S6.119）、旋量 W_a/矩表示（S6.120）、Y 步 Q/M/μ（S6.121）。
- 文件：`dassp_loop.cpp`、本日志、`2026-12-08-dassp-s2b-e2e-skeleton-validation.md` §9。
- 下一步（S3e）：esolver 侧接密度更新（DASSP Y 替代混合）+ H(Y) 重建 + 单环收敛，np=1 对照 BFGS。

## 2026-12-08 (S6.122): DASSP S3e 首版密度 Y 步单环——负结果（gated）

- 实现 `run_dassp_density_step()`（solve 后对 DMK 做 σ_z 加权精确可行仿射投影，写回+dm2rho）；
  esolver solve 后调用，`ABA_DASSP_REAL=1` 启用。
- 负结果：`dassp_fe2_s4` 实验步 `ETOT=-6777.8203`（legacy -6777.7010），|M|≈2.22（目标 2.0），
  与 Broyden 混合竞争、未收敛。澄清 legacy `27_Z` 也打印 NOT CONVERGED（既有怪癖）。
- 处置：实验步 gated；默认 dassp 仍稳定 BFGS 回退（ETOT -6777.7013，无回归）。
- 分析：单次投影未生效需 (a) 绕过 Broyden 混合、(b) Y-迭代带 BB η、(c) DM/psi/能量一致。
- 文件：`dassp_loop.cpp`（+`run_dassp_density_step`）、`spin_constrain.h`、`template_helpers.cpp`、
  `esolver_ks_lcao.cpp`、本文档 §10、本日志。
- 下一步（S3e'）：iter_init 绕过混合 + Y-迭代（η），对照 BFGS。

## 2026-12-08 (S6.123): DASSP S3e′ 内层 ADMM——单位/度量失配（撤回 v2）

- 内层 ADMM（frozen H，X=eigen(A) 稠密广义本征，Y 步 G=H+Λ+β(Y−P)，η=1/β）：`ABA_DASSP_REAL=1`
  实测 `feas≈4e-15`（约束精确）但 `FINAL_ETOT=-9519.65 eV`（应 −6777.70）——非物理。
- 根因：真实 KS `grad f=Fock`(Ry) 而 `Y` 无量纲，`Y−=η·Ghat`（η=1/β）量纲失配 → Y 爆掉失去
  密度结构。需"Fock→密度更新"的度量/预条件（复用 SCF 混合/响应），研究级，非调 β。
- 处置：撤回 v2，恢复 v1（简单仿射投影，物理有界 ETOT≈−6777.82，gated）；默认 dassp 稳定
  BFGS 回退，无回归。Bcc-Fe₂ on-site Gram 良态，DASSP 结构优势不在本问题触发。
- 文件：`dassp_loop.cpp`（v2 撤回）、本文档 §11、本日志。

## 2026-12-08 (S6.124): DASSP 约束单环工程化替代——ALM 单环（sc_lambda_strategy=alm）

- 落地 ALM 单环：每 SCF 迭代注入 `v_con=Σ[μ+k(Q−t)]W`、`μ+=(k/1+k)(Q−t)`、`update_lambda()`、SCF 照常 solve；
  新增 `sc_lambda_strategy=alm` + INPUT `sc_alm_k`（默认 0.05）。complex<double> 特化 + double no-op。
- Bcc-Fe₂ `27_LCAO_DS_S4_Z`（非共线，目标 ±2.0）：k=0.05 maxres 2→0.52→0.065→~0.01–0.09（振荡），
  `ETOT=-6777.6998/-6777.7019`（BFGS `-6777.7010`，Δ≤1.3e-3 eV），绝对磁矩 4.18（每原子 ~2.09）；
  k=0.15 平台，k=1 发散。结论：ALM 单环**可行、能量与 BFGS 一致到 ~1e-3 eV**，但固定 k 不收紧到 sc_thr。
- 这是"DASSP 单环目标"的工程化实现（度量交给 SCF 混合），规避 S6.123 的 Fock↔密度度量失配。
- 下一步：χ 自适应 k（复用 mu_solver secant/信赖域）收紧力矩；与 BFGS 对照效率；扩 28/26 与 nspin=2。
- 文件：`dassp_loop.cpp`（+run_alm_scf_step）、`spin_constrain.h`、`template_helpers.cpp`、
  `input_parameter.h`、`read_input_item_other.cpp`、`esolver_ks_lcao.cpp`、
  `tests/17_DS_DFTU/alm_fe2_s4`、`2026-12-08-dassp-alm-single-loop.md`、本日志。

## 2026-12-08 (S6.125): ALM 自适应 k 尝试——逐迭代 secant 失稳（回退固定 k）

- 尝试 `k=κ/|dQ/dλ|`（逐迭代差商估 χ）+ 阻尼：κ=0.5/0.2 发散，κ=0.1 振荡不收敛
  （|M| 5–19，ETOT −6777.79/−6122/−6066）。根因：SCF 反馈下差商估 χ 噪声/符号翻动 → 过冲。
- 回退固定 k=0.05（`81ee8ce19`，稳定，ETOT 与 BFGS Δ≤1.3e-3 eV）。
- 结论：可靠自适应需专门 probe 测 χ + 信赖域（`mu_solver` 范式），或在外层 SCF 收敛帧更新 μ/k，
  而非每 SCF 迭代 secant。
- 文件：本日志、`2026-12-08-dassp-alm-single-loop.md` §6（代码已回退）。

## 2026-12-08 (S6.127): DASSP 求解器替代——全部尝试结果汇总 + 转向

- 新增权威汇总 `2026-12-08-dassp-solver-replacement-attempts-summary.md`：核心/骨架/诊断/ALM 全部尝试、
  结果表、根因（① Fock↔密度量纲/度量失配使密度单环不可行；② 可观测量滞后使逐迭代自适应失稳；
  ③ on-site Gram 良态使 DASSP 优势不触发）、可用资产、推荐。
- 结论：可用稳定交付=固定 k=0.05 ALM（能量与 BFGS Δ≤1.3e-3 eV）；可靠收紧=SCF 收敛帧更新 μ（现有 BFGS λ）。
- 转向：停止逐迭代自适应尝试；以现有 BFGS/λ 为可靠基线，ALM 罚项作为 SCF 加速（方案 2）或按用户指定。
- 文件：`2026-12-08-dassp-solver-replacement-attempts-summary.md`、本日志。

## 2026-12-08 (S6.126): ALM 信赖域自适应尝试——逐迭代滞后失稳（回退固定 k）

- 对偶 trust-region（残差降则接受放大 kd，否则回滚缩小）：maxres 降到 0.16 后回弹 0.47、kd 塌到 1e-4；
  ETOT -6777.815（BFGS -6777.701），|M| 4.58。比固定 k=0.05 差。
- 根因：可观测量滞后 SCF 迭代 + 密度未收敛 → 逐迭代接受/拒绝被噪声主导。
- 结论：逐 SCF 迭代对偶自适应（secant/trust-region）不可靠；收紧需在 SCF 收敛帧用真实响应（现有 BFGS λ 内层）。
- 回退固定 k=0.05（81ee8ce19）。对 on-site 良态约束，BFGS λ（两层）是可靠工具，ALM 固定小 k 为可行近似版。
- 文件：本日志、`2026-12-08-dassp-alm-single-loop.md` §7（代码已回退）。

## 2026-12-08 (S6.128): 方案 2（lagged ALM）尝试——无收敛帧，负结果（回退）

- 思路：中间迭代只注入固定 k 罚项，仅 drho 收敛帧推进 μ（解耦）。实测 settled=0（drho 始终 ~0.02–0.04，
  从未<1e-3），μ 不推进，maxres 卡 ~0.45，ETOT -6777.784（比固定 k 逐迭代差）。
- 根因：约束型 SCF 的 drho 本就不收敛到小值（NOT CONVERGED 怪癖），单环 ALM 无可判定"收敛帧"。
- 结论：方案 2 在此架构无效；稳定可用=固定 k 逐迭代 ALM（81ee8ce19）；收紧需两层 BFGS。
- 回退固定 k 逐迭代版。文件：本日志、`2026-12-08-dassp-alm-single-loop.md` §8（代码已回退）。

## 2026-12-08 (S6.129): 方案 2 正确重做——定位 lagged-Q 实现 bug，揭示移动-H 根本障碍

- 纠正 lagged Q（cal_mi_lcao→受控控制 cal_mw_from_lambda）：min maxres 0.05→**~4e-4**（k=0.03），ETOT −6777.7020（Δ1e-3）——证明 lagged-Q 确为假阴性来源。
- 但 controlled-Q+rollback 仍失败（kd 塌 1e-4，卡 0.19）；根因：每 SCF 迭代的 cal_mw 用的 H 由上一密度构造、
  迭代间密度变 → Q 测于不同 H，跨迭代残差本质含噪；干净 Q(λ) 只在**固定 H**内（内层 run_lambda_loop）。
- 结论：逐 SCF 对偶在"移动 H"上原理不可靠（结构性，非可修 bug）；可靠位置=固定 H 内层 λ 优化（现有 BFGS）。
  "ALM 加速"正确做法=在 run_lambda_loop 内层（固定 H）叠罚项，尚未做。
- 回退稳定 ALM（81ee8ce19）。文件：本日志、`2026-12-08-dassp-alm-single-loop.md` §9。

## 2026-12-08 (S6.130): ALM 罚项加速之"固定-H 内层"尝试——污染 lambda_save 差量发散（回退）

- 在内层 run_lambda_loop 给 λ 叠加罚项 k(spin−target)（opt-in ABA_BFGS_PEN_K）：pen=0 基线正常
  （ETOT −6777.7011，|M|4.18）；pen=0.3/0.6 **发散**（|M|→32/28.96，超时）。
- 根因：直接改 this->lambda_ 污染 cal_mw 的增量 lambda_save 差量 → 罚项每内步累积重复施加 → 正反馈。
  正确做法需 DeltaSpin 算子级"绝对罚项通道"（更深，风险高）。
- 处置：回退（默认 BFGS 不变）。结论：ALM 罚项加速在现有钩子均不可行；良态 on-site 约束用 BFGS 即可。
- 全部方案实现层失败模式已汇总于 `2026-12-08-dassp-alm-single-loop.md` §10。

## 2026-12-08 (S6.131): DASSP 求解器替代——收尾，完整算法探索文档（最终版）

- 新增权威长篇文档 `2026-12-08-dassp-algorithm-exploration-final.md`：公式（约束DFT/DeltaSpin、DASSP 三步
  ADMM、广义本征、秩揭示、ALM/χ/damping/BB）、实现细节（文件/API/自旋子布局/分派/INPUT）、已验证构件
  （真实非共线 Bcc-Fe₂ 数据）、全部 10 项尝试与负结果表、实现层失败模式与根因（量纲/度量、移动 H、滞后 Q、
  λ 差量污染）、最终结论与推荐、复现命令、关联文档与提交。
- 最终结论：忠实密度单环不可行；ALM 固定 k=0.05 单环可行（能量 Δ≤1.3e-3 eV）；逐 SCF 自适应/内层罚项
  均不成立（结构性/实现性）；良态 on-site 约束用 BFGS 即可。
- 本会话 DASSP 探索收尾。文件：`2026-12-08-dassp-algorithm-exploration-final.md`、本日志。

## 2026-12-17 (S6.132): DASSP 单环迭代——剩余开发清单与公式推导（dassp 分支）

- 切换到 `dassp`（跟踪 `zdy/dassp`，HEAD `75cd4341c`）；核心单测 `tools/dassp_solver_test.cpp`
  复跑 **ALL PASS (0 failures)**（9 组，含广义本征/metric-S）。
- 新增文档 `2026-12-17-dassp-single-loop-remaining-dev-and-derivation.md`：
  - 剩余开发清单：路线 A（忠实密度单环 A1–A8：Fock→密度度量、约束集闭合含 `W_0=S/N_e`、
    X 步 `A=Y+(1−δ)/βΛ`、H(Y) 重建并接管 Broyden 混合、λ=μhat 能量闭环、多 k/有限温度、
    正定/小能隙防护、gauge 条件化）；路线 B（ALM 单环 B1–B5：算子级绝对罚项通道、
    固定-H  χ 自适应 k、罚项能量记账、单位/阻尼解耦、与 BFGS 混合）。
  - 关键公式推导：统一 `ℒ=E_KS+Σλ(M−t)` 符号约定（勘误旧最终文档并指出 `dspin_lcao` 注释
    符号错误）；DASSP 不动点 `(I−P)ΛP=0`、`Ghat=0` 导出精确 `λ*=μhat*`；
    独立粒子响应度量 `χ₀=(f_i−f_j)/(ε_j−ε_i)`、完整 `χ=(I+χ₀K)^{-1}χ₀` 及切空间/回缩实现；
    `W_0=S` 电子数约束与 LCAO \tilde 空间变换；多 k 全局 `M_ab/c` 归约；
    移动-H 的耦合 Jacobian/Schur 补 `S_μ=W_tr(I−A_H)^{-1}B_E`；
    ALM 绝对罚项通道 `Δv_tot`、固定-H 收敛域 `0<αk|χ_F|<2`、自适应 k 与 `k` 单位
    `Ry·μB^{-2}` 勘误。
- 优先级：D2 算子级绝对罚项通道 → D3 固定-H 自适应 k → D4 度量矩阵模型单测 →
  D5 LCAO 真实单环 adapter。
- 代码：本轮无修改；文档新增/本日志更新。

## 2026-12-17 (S6.133): DASSP D2/D3——算子级绝对罚项通道 + 固定-H 内层自适应 ALM

- **D2 绝对罚项通道**：`SpinConstrain` 新增独立 `penalty_`（`get_sc_penalty/set_penalty`）；
  `DeltaSpin::contributeHR` 改为按 `v_tot=lambda+penalty` 做绝对差量
  `delta=v_tot−lambda_save` 并保存 `v_tot`；`cal_escon`/`dspin_force_stress.hpp` 改用
  `(lambda+penalty)` 记账；`init_sc` 初始化为 0；外层 ALM 清空 penalty。
- **D3 固定-H 自适应 ALM**：`dassp_loop.cpp` 新增 `run_lambda_loop_alm`（opt-in
  `ABA_ALM_INNER=1`，默认 BFGS 不变）；用 `penalty_` 通道做受控有限差分测固定-H
  磁化率矩阵 χ（mcon≤12 全矩阵，>12 标量回退），取 `K=κ(-χ_sym)^+`、κ=0.8，
  Newton 加速子问题 `p=K r(lambda+p)`，吸收 `lambda_+=p` 并清空 `penalty_`；
  加 5 步停滞守卫。`lambda_loop.cpp` 顶部按 env 分派（`#ifdef __LCAO`、非 direction_only）；
  `template_helpers.cpp` 加 double stub。
- **测试**：构建 `abacus_basic_para` EXIT=0；`spin_constrain_test` 16/16 PASS（含新
  `PenaltyChannelSeparateFromLambda`）；`template_helpers` 1/1 PASS；`dassp_solver_test`
  ALL PASS。e2e `27_LCAO_DS_S4_Z`：BFGS `ETOT=-6777.700978 eV`（32s，355 cal_mw），
  ALM-inner `ETOT=-6777.701077 eV`（43s，1189 cal_mw，Δ≈9.9e-5 eV，总磁矩 4.18）；
  99 次 SCF 外步中 97 次收敛到严格 `rms<1e-4`，2 次瞬态停滞被守卫中止。
  外层 `alm_fe2_s4` `ETOT=-6777.704610 eV`，无回归。
- **分析**：全磁化率矩阵增益修掉标量方向 χ 的模式失稳（早期外步残差 0.49–0.52
  周期振荡）；D2 通道使罚项与 lambda_save 分离且收敛吸收后总势不变。代价是探针 +
  子问题求解使 cal_mw 调用约 3.4×，需后续用解析 χ₀/准 Newton 降本。
- **文档**：`2026-12-17-dassp-d2-absolute-penalty-and-inner-alm.md`。
- **下一步**：D4 矩阵模型度量/切空间投影/电子数约束单测；D3 提升为 INPUT 并降探针
  成本；D5 LCAO 真单环 adapter。

## 2026-12-17 (S6.134): DASSP D4——χ₀ 响应度量/切空间回缩/电子数约束（矩阵模型）

- `dassp_solver.h` 新增：`mat_mul`/`mat_conj_transpose`/`hermitian_symmetrize`；
  `response_metric_apply(H,Y,G,eps_reg)` 实现
  `R(G)_ij=(f_i−f_j)/(ε_j−ε_i)G_ij`（H 本征基、`f_i=Re Ỹ_ii`、对角零、退化对
  带符号下限正则）；`response_metric_apply_generalized`（S=LL^H：算子变换
  `L^{-1} A L^{-H}`、密度变换 `L^H Y L` / 回变换 `L^{-H}R L^{-1}`）；
  `tangent_projector_gradient`、`tangent_generator`、`unitary_exp_antihermitian`、
  `retract_unitary`（保幂等/迹/谱）；`DasspProblem::precondition_gradient` 默认
  identity；`DasspParams::use_metric`（默认 off）与 solver Y 步可选 `step=R(Ghat)`。
- `dassp_model_problem.h` 新增 `set_metric` + `precondition_gradient` 重写。
- `tools/dassp_solver_test.cpp` 新增第 10–15 组（45 断言全 PASS，`-Wall -Wextra` 干净）：
  χ₀ 公式/迹零/下降性/同占据块零、退化正则、S≠I 广义度量、切空间投影+酉回缩降能、
  `W_0=I/S` 电子数投影、ModelProblem 钩子与 solver `use_metric` 最小通路。
- 测试中抓到并修复 bug：退化对正则初版在对称化时被抵消为 0；改为仅 `i<j` 计算同一
  系数并共轭填充。
- 主程序 `abacus_basic_para` 增量构建 EXIT=0；默认 `use_metric=false` 既有轨迹不变。
- 已知边界：χ₀ 仅含占据-虚旋转响应；金属/有限温度还需对角占据响应
  `δf_i=−∂f_i/∂ε_i(δh_ii−δμ)` 与固定 N 投影（D4 延伸，D5 前处理）。
- **文档**：`2026-12-17-dassp-d4-density-metric-matrix-tests.md`。
- **下一步**：D4 补对角占据响应；D5 LCAO 真单环 adapter（S 度量/χ₀/回缩/W0=S 接入
  `A=Y+(1−δ)/βΛ` X 步与 `H(Y)` 重建，27_Z np=1 对照）；D3 提升 INPUT 并降探针成本。

## 2026-12-17 (S6.135): DASSP D4b——有限温度/金属对角占据响应

- `response_metric_apply(..., eps_reg, temperature)` 新增 `temperature>0` 分支：
  `g_i=f_i(1−f_i)/temperature`（H 本征基 `f_i=Re Ỹ_ii`）、
  `δμ=Σ g_i G̃_ii / Σ g_i`、`R_ii=g_i(G̃_ii−δμ)`；保证 `Tr(R)=0`（固定 N）与
  `<G,R>≥0`。`response_metric_apply_generalized` 透传 `temperature`；
  `ModelProblem::set_metric` 增加 `temperature` 参数。
- 单测：`tools/dassp_solver_test.cpp` 第 12 组改为 S≠I + 非整数占据 + `T=0.3`；
  新增第 16 组（对角公式误差 0、`Tr(R)=1.1e-16`、`<G,R>=0.7916>0`、`T<=0` 关闭
  对角项）。总计 **49 PASS / 0 FAIL**，`-Wall -Wextra` 干净。
- 主程序 `abacus_basic_para` 增量构建 EXIT=0；默认 `use_metric=false` 轨迹不变。
- 待与真实 smearing 对齐：ABACUS 不同 smearing 的 `-∂f/∂ε` 未必等于 `f(1−f)/T`，
  D5 adapter 应注入实际展宽导数（或接口传 `diag_weights`）。
- **文档**：`2026-12-17-dassp-d4b-diagonal-occupation-response.md`。
- **下一步**：D5 LCAO 真单环 adapter（27_Z np=1 先通），D5 前置的显式展宽权重接口，
  D3 提升 INPUT 并降探针成本。

## 2026-12-17 (S6.136): DASSP D5a——真实 LCAO adapter 数据通路只读验证

- `dassp_solver.h` 新增 `response_metric_apply_s_basis(X,ev,S,Y,G,eps_reg,T)`：在
  已知 S-正交本征基 X（`H X=S X ε`）上直接算 χ₀（`G_eig=X^H G X`、
  `f_i=[X^H S Y S X]_ii`、`R=X R_eig X^H`），避免每次度量重复对角化；单测与
  `response_metric_apply_generalized` 对比一致（**51 PASS / 0 FAIL**，`-Wall -Wextra` 干净）。
- `dassp_loop.cpp` 新增 `ABA_DASSP_ADAPTER=1` 只读块（`sc_lambda_strategy=dassp`、
  noncolin nspin4、np2、串行稠密、z-only、outer_step==1）：读真实 `H_k,S_k,Y_k`，
  折叠 `pre_hr` 构造 `W_a(k)=σ_z⊗P_a`，用 LAPACK `diag_hegvd` 校验 `H,S` 与 `A=Y,S`
  广义本征，做多 k 全局 Gram/约束法向投影、缓存 χ₀ 度量、含 `W0=S` 电子数的全局
  仿射投影。只读不改物理，之后仍回退 BFGS。
- 真实 Fe₂ e2e（`27_LCAO_DS_S4_Z`，27s）：
  `maxResH=3.2e-14 maxOrthH=2.7e-15 maxResA=1.8e-15 maxOrthA=4.2e-15`，
  `Qres=0.199 gramRank=2 projRes=4.5e-14`，`descent=14359>0`，
  `feasAfter=5.2e-13 traceErrAfter=1.2e-12`；`FINAL_ETOT=-6777.701113 eV`
  （BFGS 基线 -6777.7010 eV，诊断无扰动）。
- 诊断期间修复残差检查索引错误（`Σ_j SX[i][j]ev[j]` → `SX[i][a]ev[a]`）。
- 关键发现：真实 Fe₂ `normR=491/dYnorm=488` 过大，原因是 DMK 已含 k 权重使
  `f_i` 非 0/1 占据标度、金属小能隙 `1/Δε` 与 `f(1−f)/T` 展宽近似；D5b 需先统一
  k 权重口径、加步长线搜索/信赖域与能隙正则/Kerker，再定型金属 X 步 `P=X w X†`。
- **文档**：`2026-12-17-dassp-d5a-lcao-adapter-validation.md`。
- **下一步（D5b）**：权重/步长口径 → 持久 per-k `(Y_k,Λ_k)` 单环与写回 →
  `H(Y)` 重建/绕过 Broyden；失败回退 BFGS、默认回归。

## 2026-12-17 (S6.137): DASSP D5b——真实 LCAO 内层单环原型（实现 + 调试中）

- 实现 `SpinConstrain::run_dassp_lcao_inner`（opt-in `ABA_DASSP_LOOP=1`；串行稠密
  nspin=4/npol=2、z-only）：
  - 列主序 dense 辅助（BLAS `gemm_cm`、Cholesky、下三角求逆、标准/广义本征、固定
    占据 χ₀ 度量）；
  - **关键约定修正**：ABACUS DMK = 标准密度 `D_AO` 的转置（`psiMulPsi` 用
    conj(ψ)*wg 与 ψ^T），故取 `D_AO=DMK^T`、约束 `W_D=W_AO^T`；DASSP X 步在
    tilde 正交表示 `D̃=L^H D_AO L` 上做标准 Hermitian 本征
    `Ã=D̃+(1−δ)/β Λ̃`，不能对 `A_AO=Y` 做广义 `A X=S X ε`；
  - Y 步：全局约束投影（`W̃_a`+`I`）、χ₀ 固定参考占据度量、信赖域阻尼
    `eta=min(1,trust*||D||/||R||)`、全局仿射投影（矩 + 电子数）；Λ̃ 对偶更新；
  - 结束写回 `lambda_=μhat`，调用 `cal_mw_from_lambda(0)` + `update_psi_charge`；
  - `ABA_DASSP_LOOP` 时 `iter_init` 跳过 `chgmixing_ks_lcao`（仅 env，默认不变）。
- 真实 Fe₂ 单外步（`scf_nmax=2`，outer=1）：
  - **首步 align≈2e-15**（修正后 X 步与初始密度精确一致；修正前 0.14–5.7）；
  - 每步投影 `feas~1e-15`、电子数误差 `<1e-12`；
  - **尚未收敛**：多种参数（β=20/2/1、τ=0.2/0.1/0、trust=0.05/0.01/0.0005、
    eps_reg=1e-4/1e-2）下 align 先降后升、`normR` 增大（金属近简并/冻结占据
    χ₀ 放大与 Λ/β 尺度不匹配）；最终 `λ=μhat` 的 KS 解 `Mi` 未命中 ±2。
- 回归：默认路径（无 env）`FINAL_ETOT=-6777.701086 eV`（26s）无变化；
  `tools/dassp_solver_test` 51 PASS / 0 FAIL；主程序构建 EXIT=0。
- **文档**：`2026-12-17-dassp-d5b-lcao-inner-loop.md`。
- **下一步（D5c）**：统一金属占据/k 权重口径（`f_i` 归一化或 P 用 `wk*`秩 p 投影）、
  补对角占据响应/近简并平滑 + Y 步增广 Lagrangian 线搜索；先在矩阵模型验证分数占据
  行为，再在 Fe₂ outer=1 达成 `align→0`、`μhat→BFGS λ`、`Mi→±2`。

## 2026-12-17 (S6.138): DASSP D5c——χ₀ 正定修复与内层不收敛根因诊断

- 日志新增 `normG/dotGR/obj` 诊断、`ABA_DASSP_DEBUG` 输出 `occref(ev)`、
  `ABA_DASSP_METRIC=chi0|identity` 对照开关。
- **修复实现 bug**：H 本征基占据 `occref` 出现数值小负值（如 -1.1e-5）与能级反序
  （高能 virt 5e-8 等），导致 χ₀ 系数部分为负、实测 `dotGR=<Ghat,R>` 变负
  （it=3 -0.745、it=7 -137，非下降方向）→ `align/normR` 爆炸。对 `occref` 做
  clamp `[0,1]`、清除 `<1e-12`、按能级非增单调化后，`dotGR` 恒正（0.011–0.064）、
  `obj=ΣTr(H̃D̃)` 单调下降（-51.576→...），`align` 不再发散（trust=0.005 时
  振荡 0.003–0.006；trust=0.001 时 100 步 0.0050→0.00178 缓慢下降）。
- **根因诊断（未收敛）**：真实 Fe₂ `||G||≈163 Ry`，而 β=20、align~0.004 时
  ADMM 罚项 `β(D−P)` 仅 O(0.1)，远弱于 H 切向分量；β=500 又造成 normR 10³
  dual 过冲；`METRIC=identity` 下 obj 降到 -170（低于无约束基态，非物理）说明
  Y 步缺少 `0≼D̃≼I` 物理域约束/能量线搜索；金属 smearing 下冻结权重 P 的可达性
  亦待验证。
- 默认路径/单测未受影响（本轮只改 `ABA_DASSP_LOOP` 路径）；主程序构建 EXIT=0。
- **文档**：`2026-12-17-dassp-d5c-occupation-metric-and-diagnostics.md`。
- **下一步（D5d）**：以 `E_scale` 无量纲化梯度/β、Y 步增广 Lagrangian 回溯线搜索、
  `0≼D≼I` 谱界投影/固定权重流形回缩；先在 `tools/` 矩阵模型复现分数占据/k 权重
  再回 Fe₂ 目标 `align<1e-4, μhat≈BFGS λ, Mi≈±2`。

## 2026-12-17 (S6.139): DASSP D5d——E_scale 缩放/度量约束投影/线搜索

- `dassp_loop.cpp` 实现：
  - `E_scale=max|ε̃|=35.5077`（Fe₂）缩放 `Hsk/ev_scaled`，β 无量纲，物理 λ 写回乘回；
  - 初值先 `affine_project_Y(Yk)`（修复从不可行点做线搜索）；
  - 预计算 `RWext`/`Kmetric=<W_a,R(W_b)>`（含 I），方向
    `dir=R(G)−Σα R(W_a)`（`Kα=<W,RG>`），实测切向残差 ~1e-16、
    `dotGR=<G,dir>>0`；
  - 二次模型 η `dotGR/(β||dir||²)` + 增广 Lagrangian 回溯；
  - debug 增加 `feasP/QP0`（P 的矩可行性）与线搜索 trial 输出。
- 真实 Fe₂ 结果：`feas~1e-15`、`dotGR>0`、`obj` 平台；但 **align 停在 ~0.005**
  （目标 1e-4），`feasP` 从 0.142 仅缓降到 0.135，物理 `μhat` 线性增长到
  2–3 Ry/uB（BFGS 仅 ~0.024），Λ 持续被 `Y−P` 驱动而 P 矩几乎不动；β=1/3/5/20、
  τ=0/0.2/0.5/1、300 步均同型不收敛。
- **结论/阻塞点**：方向/尺度/线搜索已正确；核心问题是**冻结权重 P 流形的约束矩
  可达性**及 Λ 反馈（Y 单步近似下 Λ 无界累积、μhat 被 Λ 污染）；需先做 P 流形
  moment 可达性检验并核对 H_eff 约束项转置约定（`W_D=W_AO^T` vs DeltaSpin 施加）。
- 默认路径/单测不受影响；主程序构建 EXIT=0。
- **文档**：`2026-12-17-dassp-d5d-scaling-metric-projection-linesearch.md`。
- **下一步（D5e）**：P 矩可达性检验与占据权重更新方案、Λ 不污染 μ（固定 P 下
  Y 子问题收敛/收敛帧更新 Λ）、BFGS λ 代入一致性校验、矩阵模型复现。

## 2026-12-17 (S6.140): DASSP D5e——P 矩可达性检验与精确 Y 步

- **可达性诊断**（`ABA_DASSP_DEBUG=1`）：固定权重流形上
  `Tr(W_a P)` 解析范围 `[-19.3507, 19.3507]`，目标 `±2` 远在范围内 → 证伪“固定
  权重 P 不可达”的假设；D5d 的 `feasP≈0.14` 只是对偶尚未旋转到位。
- **精确 Y 步**（opt-in `ABA_DASSP_YSTEP=exact`）：固定-H 线性化目标 + 二次罚项
  的 Y 块闭式解 `Y*=P−(H̃+(1−δ)Λ̃)/β` 再接精确全局仿射投影；Λ 更新不变。
- 真实 Fe₂（`scf_nmax=2`，outer=1，β=5, τ=0.5）：
  align 5.07e-3 → 3.89e-4（30 步）→ 1.99e-4（200 步），单调下降；
  feas 始终 ~1e-15；μ0/μ1 从 0.125/−0.146 收敛趋势到 0.029/−0.044。
  对比 D5d 的 χ₀ 单步+线搜索（align 停在 ~0.005、μ 线性增长到 2–3），
  精确 Y 步证明固定-H ADMM 内层结构可行，此前阻塞在 Y 子问题未真正最小化。
- 剩余问题：尾段较慢、需 >200 步达 1e-4；最终 `λ=e_scale*μhat` 做 KS 求解后
  `Mi=[2.27,-1.79]` 仍偏目标且不对称 → 可能为 λ 施加的转置/符号约定
  （D 空间 `W_D=W_AO^T` vs DeltaSpin `W_AO`）或 μhat 受 Λ/I 投影耦合；需直接写回
  可行密度校核 Mi 并做 λ 代入一致性测试。
- 默认路径/单测不受影响；主程序构建 EXIT=0。
- **文档**：`2026-12-17-dassp-d5e-reachability-and-exact-ystep.md`。
- **下一步（D5f）**：λ/转置一致性（直接写 DMK 校验 Mi、比较 H+λW vs H+λW^T）、
  ADMM 加速（over-relaxation/自适应 τβ、目标 20–30 步 align<1e-4）、谱界投影与
  金属权重更新，最后完整 SCF 对照 BFGS。

## 2026-12-17 (S6.141): DASSP D5f——直接密度写回校验与 λ/仿射乘子一致性

- 保存 `Linvk`；新增 `ABA_DASSP_WRITE_DM=1`：把最终 `Dtilde` 反变换
  `D_AO=Linv^H Dtilde Linv`、`DMK=D_AO^T` 写回并 `cal_DMR()`+`cal_mi_lcao(0)`。
  实测 exact-Y β=5 τ=0.5 30 步：**直接写回 `Mi=[+2.0436,-2.0673]`**（目标 ±2，
  残差 ~2–3%，含既有 DMK↔DMR ~0.6–2% 口径差）→ S 变换与约束算子约定自洽。
- λ 符号测试（`ABA_DASSP_LAMBDA_SIGN`）：sign=+1 最终 KS `Mi=[1.927,-1.334]`，
  sign=-1 `[2.615,-3.120]` → 正号正确。
- `affine_project_Y` 输出 `mu_aff`；exact-Y 下 `muhat` 与 `muhat_aff=-β·mu_aff`
  **逐位一致**（it0–19），证明 μhat 提取/无量纲自洽；μ 随 align 下降收敛
  （it19 0.048→it50 0.037→it200 0.029），但两原子不对称（~1.5×）且尾段很慢。
- 最终 KS λ 解与直接写回密度 Mi 差距大（[1.93,-1.33] vs [2.04,-2.07]）：部分来自
  align~4e-4/μ 未收敛，仍需加速 exact-Y ADMM 到 align<1e-5 后再判断是否另有
  `H+λW_AO` vs `H+λW_D=H+λW_AO^T` 转置差。
- 默认路径/单测不受影响；主程序构建 EXIT=0。
- **文档**：`2026-12-17-dassp-d5f-direct-density-and-lambda-check.md`。
- **下一步（D5g）**：exact-Y ADMM 加速（over-relaxation/自适应 τβ/Anderson，目标
  20–30 步 align<1e-5）、最终 `H+λW` vs `H+λW^T` 对比、完整 SCF 对照 BFGS、

## 2026-12-17 (S6.142): DASSP D5g——算子/λ 约定校验与 exact-Y 参数扫描

- 新增 `ABA_DASSP_WCONV=1` 诊断：设置 `lambda[cat].z=1` 读取真实 `H(k)` 差分 `ΔH`，
  与折叠 `W_AO=σ_z⊗P_a`/`W_AO^T` 比较：**`err_W_AO=7.69e-15`**、`err_W_AO^T=3.01`
  → DeltaSpin 哈密顿约束项就是 `W_AO`（已确认，无转置）。
- exact-Y 参数扫描（`scf_nmax=2`）：
  β=1/5/20/50/100/200，τ=0.2/0.5/1/2；
  β 越大 align 越低（β=20 200 步 8.2e-5，β=200 2.25e-5；β=20 1000 步 4.23e-5 缓降），
  τ 在 0.2–1 对尾部影响很小；
  直接写回 `Mi` 始终在 ±2 附近（误差 ~2–6%），最终 KS `Mi` 随 β 增大反而更差且不对称。
- 结论：inner 在 `D=DMK^T` 约定下使用 `W_D=W_AO^T`，而码内 H 施加 `W_AO`；复数
  矩阵下不等价，导致最终 `λ=μhat` 的 KS 解与直接写回密度不一致；μ 不对称可能同源。
- 默认路径/单测不受影响；主程序构建 EXIT=0。
- **文档**：`2026-12-17-dassp-d5g-operator-convention-and-scan.md`。
- **下一步（D5h）**：统一密度/约束约定（方案 A：inner 改用 `Y_DMK` 不转置 + 与
  `W_AO` 配对；方案 B：保留 D 并用配对能量/H 转置校验），再加速 exact-Y
  （Anderson/DIIS/over-relaxation）与谱界检查，最后完整 SCF 对照 BFGS。
  谱界/金属占据检查。

## 2026-12-17 (S6.143): DASSP D5h——约束转置配对定量检查与内层尾段分析

- `ABA_DASSP_WCONV` 增加 k 空间配对统计（k=0）：
  `Tr(WAO*Y)=0.578108`、`Tr(WAO^T*Y)=0.577656`（实部差 4.5e-4 ≈0.08%），
  `err_W_AO=7.16e-15`、`err_W_AO^T=3.01`。
  → ΔH 确为 WAO；但在 D=DMK^T 变量的约束梯度应为 WAO^T，矩阵差 3.01 会改变
  本征态，解释最终 λ KS 解与 direct-write density 的差异（后者 Mi≈±2 正确）。
- 复核 exact-Y 扫描：align 尾部 ~1/β（β=20 200步8.2e-5、β=200 2.25e-5；β=20
  1000步4.2e-5），τ=0.2–1 弱影响；μ 收敛慢于 align（β=20 it200 0.037/-0.054、
  it1000 0.0287/-0.0435，目标 BFGS ~0.024）且不对称 ~1.5×。
- 结论：最终 λ 误差含“未收敛 μ”+“约束转置约定（WAO vs WAO^T）”两部分；
  需在 DeltaSpin 侧加 opt-in 转置约束通道（或用 Y_DMK 变量 + H^T 梯度重写 inner）。
- 默认路径/单测不受影响；主程序构建 EXIT=0。
- **文档**：`2026-12-17-dassp-d5h-transpose-pairing-and-tail.md`。
- **下一步（D5i）**：实现 opt-in 转置约束通道并验证 λ KS 解与 direct-write Mi 一致；
  Anderson/DIIS 加速 exact-Y 至 align<1e-5；最后完整 SCF 对照 BFGS。

## 2026-12-17 (S6.144): DASSP D5i——k 权重归一化与约束配对（W_AO）修复

- 内层按 `wk` 归一化：`D_ao/wk`、`H̃=wk·Linv H Linv^H`、`W̃=wk·Linv Wp Linv^H`、
  `occw=wg/wk`；直接写回恢复 `DMK=wk·D^T`；`ABA_DASSP_PAIRING` 默认 `wao`。
- 结果（exact-Y，`scf_nmax=2`，outer=1）：
  - **direct-write Mi 精确命中目标**：pairing=wao 时 `Mi=[2.000000,-2.000000]`
    （机器精度）；pairing=wd 时仍 2.048/-2.072；
  - align 尾段加快：β=20 100步 5.2e-5、300步 2.7e-5；β=5 100步 9.96e-5；
  - 但 μ 仍不对称/偏大（β=20 300步 0.0396/-0.0727，BFGS≈±0.024），最终 KS
    `Mi=[2.105,-1.132]` 仍偏离目标。
- 结论：约束/密度配对问题已解决（direct-write 精确）；剩余核心是加权谱 P 的
  KKT/λ 提取（P=X·diag(wg/wk)·X† 非严格投影）与 Λ 慢收敛/污染。
- 单测 51 PASS / 0 FAIL；主程序构建 EXIT=0；默认路径不变。
- **文档**：`2026-12-17-dassp-d5i-kweight-normalization-and-pairing.md`。
- **下一步（D5j）**：rank-p 无权投影或分数占据下的收敛帧 λ 求法（受控 M(λ)=t）、
  Anderson/DIIS 加速 exact-Y、完整 SCF 对照 BFGS。

## 2026-12-17 (S6.145): DASSP D5j——KKT 乘子最小二乘提取与收敛判据诊断

- 新增 `ABA_DASSP_KKT_LAMBDA=1`：由最终加权密度的活跃支撑 P0（ev>occ_thr）构造
  Q=I-P0，LS 解 `min_λ ||Q(H+ΣλW)P0||²`（正规方程 `G_ab=<QW_aP0,QW_bP0>`），
  输出 λ_kkt 与残差 `res_kkt/res_mu`；修复初版 RW 未初始化导致的段错误。
- 结果（exact-Y β=20 τ=0.5，`scf_nmax=2`）：
  - direct-write Mi 始终精确 =±2；active 支撑 36/32/32/32；
  - it60 align=9.96e-5 λ_kkt=0.0836/-0.1465 res=0.0829；
    it200 align=3.33e-5 λ=0.0534/-0.0962 res=0.0379；
    it500 align=2.32e-5 λ=0.0408/-0.0695 res=0.0235；
  - λ 不对称且高于 BFGS ±0.024；最终 KS Mi 仍偏目标（it500 [2.079,-1.171]）。
- **关键发现**：align 不是 KKT 收敛判据（加权 P 可让 X 步重现自身，align 早达 1e-4
  而 res_kkt 仍 0.08）；此前“converged=yes”为假收敛。需把 `res_kkt`/λ 稳定性纳入
  停止条件，并加速对偶/λ 或采用 KKT-Newton。
- 单测/默认路径未受影响；主程序构建 EXIT=0。
- **文档**：`2026-12-17-dassp-d5j-kkt-multiplier-extraction.md`。
- **下一步（D5k）**：改用 KKT 残差判据；Anderson/Newton 加速 λ 至 res<1e-4；
  对比 rank-p 整数占据与分数占据对称性；最后完整 SCF 对照 BFGS。

## 2026-12-17 (S6.146): DASSP D5k——KKT 判据与固定-H 稠密 λ Newton

- 新增 `ABA_DASSP_DENSE_LAMBDA=1`：固定-H tilde 空间稠密对角化 `H+ΣλW`，冻结
  占据权重分配给最低 p 个本征态，计算 Q(λ)，有限差分 Jacobian + 残差回溯 Newton
  求 Q=b；支持 `ABA_DASSP_DENSE_WARM`。修复了早期 KKT-LS 段 RW 初始化段错误
  （先算全部 RW 再组装 Gram）。
- 结果（outer=1，ADMM 1 步，从 λ=0）：
  qres 0.4938→0.1967→0.0878→0.0301（14 步停滞）；
  λ 从 ADMM 的不对称 `[0.083,-0.146]` 恢复到近似对称 `[0.0404,-0.0422]`；
  `Q0+Q1≈-0.048≠0`，`Q≈[1.982,-2.030]`；最终 KS Mi=[1.759,-2.004]。
- 诊断：`align` 假收敛已确认（D5j：it500 align 2.3e-5 但 res_kkt 0.0235）；
  稠密固定谱 Newton 的 qres 平台来自**冻结占据权重/固定谱**，金属分数占据需随
  λ 自洽重排（BFGS 通过 smearing 达到目标）；direct-write 仍精确 =±2。
- 默认路径/单测不受影响；主程序构建 EXIT=0。
- **文档**：`2026-12-17-dassp-d5k-kkt-criterion-and-dense-lambda.md`。
- **下一步（D5l）**：dense fixed-H 中加入自洽占据权重更新（H_eff 本征值 + 展宽/
  全局 N_e）+ λ Newton，目标 qres<1e-4、Mi≈±2；或 ADMM 侧 Anderson/DIIS + KKT 判据；
  然后完整 SCF 对照 BFGS。

## 2026-12-17 (S6.147): DASSP D5l——自洽占据固定-H 稠密 λ 求解与完整 Fe₂ SCF

- `ABA_DASSP_DENSE_LAMBDA` 升级：`eval_q(λ)` 对角化 `Hk+ΣλWk`（本征值 /wk 到物理
  标度），用 `dspin_wgauss`（与 Occupy::wgauss 一致的 FD/cold/MP/gaussian）+
  全局二分化学势使 `Σ_k wk Σ_i f=N_e`，构造自洽占据 `D(λ)`，再做残差阻尼
  Newton（有限差分 Jacobian）。
- 单外步（outer=1，ADMM 1 步）：Newton 4 步收敛，`qres=8.10e-5`，
  `λ=[0.03499,-0.03999]`，最终 KS `Mi=[2.00000,-1.99992]`；direct-write 仍 ±2。
- **完整 Fe₂ SCF（scf_nmax=100，sc_lambda_strategy=dassp）**：
  - `FINAL_ETOT=-6777.701139 eV`（BFGS 基线 -6777.7010～-6777.7011），
    最终 `Mi=[+1.999995,-2.000003]`，耗时 43s（BFGS 26–32s）；
  - 各外步 `qres~5e-6`，最终 `λ=[0.02411,-0.02433] Ry/uB`（与 BFGS ~±0.024 一致）；
  - legacy 与 DASSP 均打印 `!!SCF IS NOT CONVERGED!!`（drho~6e-4 既有怪癖）。
- 分析：固定-H 约束求解必须用自洽展宽占据；冻结 occw 会造成 D5k 的 qres 平台。
  当前最稳定路径为“DASSP tilde/约束/k权重框架 + 自洽占据稠密 λ Newton + KS 一致化”
  （ADMM 1 步仅占位）；纯密度单环 ADMM 仍可后续研究。
- 回归：`tools/dassp_solver_test` 51 PASS / 0 FAIL；构建 EXIT=0；默认路径不变。
- **文档**：`2026-12-17-dassp-d5l-self-consistent-occ-dense-lambda.md`。
- **下一步（D5m）**：DENSE_LAMBDA 路径去掉 ADMM 占位、直接以固定-H 约束对角化
  作为内层；推广 nspin2/XY/XYZ/MPI；性能优化（低秩/解析 χ₀、复用折叠）；
  INPUT 化/回退与 tests 用例回归。

## 2026-12-17 (S6.148): DASSP D5m——去除 ADMM 占位 + Broyden 稠密 λ（完整 SCF）

- `ABA_DASSP_DENSE_LAMBDA=1` 自动置 `max_inner=0`（跳过 ADMM 循环，仅保留
  tilde 构建/Hk/Wk/nelec_phys）；稠密 λ Newton 首次有限差分 Jacobian，后续
  rank-1 Broyden 更新并对称化。
- 完整 Fe₂ SCF（`scf_nmax=100`，`sc_lambda_strategy=dassp`，仅
  `ABA_DASSP_LOOP=1 ABA_DASSP_DENSE_LAMBDA=1`）：
  - `FINAL_ETOT=-6777.700957 eV`（BFGS -6777.7010～-6777.7011，差 ~4e-5–1e-4 eV）；
  - 最终 `Mi=[+2.000070,-1.999986]`，`λ=[0.02416,-0.02428] Ry/uB`，每外步
    Broyden Newton 6 步 `qres~7e-5`，耗时 40s（BFGS 26–32s）；
  - 仍与 legacy 一样打印 `!!SCF IS NOT CONVERGED!!`（drho~1e-3 既有现象）。
- 回归：`tools/dassp_solver_test` 51 PASS / 0 FAIL；构建 EXIT=0；默认路径不变。
- **文档**：`2026-12-17-dassp-d5m-dense-only-broyden-full-scf.md`。
- **下一步（D5n）**：推广 x/y/z 约束构造（28_XY/26_XYZ）、nspin=2（24_S2）、缓存
  W_k/Linv 与性能优化、INPUT 化/回退及 tests/17_DS_DFTU 回归。

## 2026-12-17 (S6.149): DASSP D5n——x/y/z 全约束推广 + 默认 dense-λ 完整 SCF 回归

- WCONV 扩展 x/y/z：修正 `σ_y` 为 `(0,1)=+i,(1,0)=-i`（匹配 DeltaSpin `ΔH`）；
  x/y/z 三分量 `err_W_AO` 均 ~`2e-15`。
- 内层约束展平为 `(iat,ic)` 列表，支持任意 x/y/z 组合；按 `σ_α⊗P_a` 构造 `W_ao`，
  每 k 每原子折叠 `pre_hr` 缓存复用。
- 默认化：`run_dassp_loop` 对 nspin4/npol2 自动进入 `run_dassp_lcao_inner`；
  `ABA_DASSP_DENSE_LAMBDA` 默认 true（=0 回退 ADMM）；`iter_init` 对
  `dassp+nspin==4` 默认跳过 Broyden 混合。
- **完整 SCF（仅 INPUT `sc_lambda_strategy dassp`，无 env）**：
  - 27_Z：ETOT -6777.701052 eV（ref -6777.700905，差 1.5e-4），Mi z=±2.0000，qres 3.1e-5；
  - 28_XY：ETOT -6777.700923 eV（ref -6777.701050，差 1.3e-4），x=±2.0000, y≈0，qres 6.6e-5；
  - 26_XYZ：ETOT -6777.701393 eV（ref -6777.701353，差 4e-5），
    各分量=±1.15501，qres 2.1e-5；
  - 24_S2：nspin=2 走显式 BFGS 回退，ETOT -6773.088075 与本机 BFGS 基线一致。
- 单测 51 PASS / 0 FAIL；构建 EXIT=0；默认 bfgs 路径不变。
- **文档**：`2026-12-17-dassp-d5n-general-constraints-default-dense-full-scf.md`。
- **下一步（D5o）**：nspin=2 dense 支持（DMK 分块/pre_hr double）、正式文档/测试用例、
  缓存/性能优化与收尾。

## 2026-12-18 (S6.150): DASSP 完整闭环 vs DeltaSpin 双循环（BFGS）收敛效率评测

- 统一算例 `27_LCAO_DS_S4_Z`（Bcc-Fe₂ z 约束 M=±2，OMP=4，串行顺序运行）：
  - BFGS 双循环：wall **27.14s**，ETOT **-6777.701035 eV**，Mi ±2.0000；
    内层 219 步/99 外步（均 2.21、max9，全部收敛），339 次 `cal_mw_from_lambda`
    （3.42/外步），HSolver solve 340 次 → ELPA 1360 次；末步 RMS 1.13e-6；
  - DASSP dense-λ：wall **39.89s**（1.47× 慢），ETOT **-6777.701049 eV**
    （Δ=1.45e-5 eV），Mi ±2.0000，λ `[0.024128,-0.024314]` 与 BFGS 一致；
    每外步 Newton 均 6.98 步（max8），99/99 外步 `qres<1e-4`（中位 3.05e-5）；
    仅 100 次 HSolver solve（ELPA 400 次），但稠密 `diag_hegvd` 6744 次
    （12.15s）。
- SCF 能量轨迹基本重合（1e-2/1e-3/1e-4 eV 均在 5/6/9 外步；1e-5 eV BFGS 11 vs
  DASSP 13）；两者均 100 外步并打印 legacy `!!SCF IS NOT CONVERGED!!`。
- 结论：DASSP 结构上把嵌套 BFGS 内层替换为一次固定-H 稠密 λ Newton+最终 KS，
  完整 KS/ELPA 求解降至 0.29×，约束精度等价；但当前原型稠密对角化调用 5×
  （6744 vs 1360）使总耗时仍为 BFGS 的 1.47×。需缓存/解析 χ₀/减少 Newton 试探
  才能在良态 on-site 体系反超；病态/多约束场景潜力待 28/26 评测。
- **文档**：`2026-12-18-dassp-vs-deltaspin-bfgs-efficiency.md`。

## 2026-12-18 (S6.151): DASSP 加速（warm start + Jacobian cache）与病态约束测试

- 加速：
  - 去重 Newton `eval_q` 后 27_Z wall 33.23s、`diag_hegvd` 3980；
  - 加 λ 跨外步 warm start（上一外步 `lambda_`）后 28.46s、1924 次；
  - 加稠密 Jacobian 跨外步缓存后 **27.59s**（BFGS 27.14s），
    `updateHk` 796、`elpa_solve` 400、`diag_hegvd` 1328、`cal_mw` 99；
    ETOT -6777.700915 eV，λ `[0.02413,-0.02429]`，99/99 外步 `qres<1e-4`
    （max 9.93e-5，median 4.46e-6）。
- 回归：28_XY 28.47s / ETOT -6777.701807 / qres 3.14e-5（99/99<1e-4）；
  26_XYZ 35.12s / ETOT -6777.701375 / qres 1.81e-5（99/99<1e-4）。
- 病态约束对比（`/tmp/dassp_patho`，DASSP vs BFGS）：
  - 重叠投影（Fe 第 2 原子 0.05,0.05,0.05）：DASSP 43.1s、ETOT -6455.377020、
    λ±1.36、qres 4.4e-5；BFGS 45.3s、ETOT -6455.378827；
  - 小 gap `smearing_sigma=1e-4`：DASSP 58.4s、ETOT -6777.657914、Mi_z=±2.0000、
    qres 1.2e-5；BFGS 151.0s、ETOT -6777.682938、6207 次 `cal_mw`；
  - 极端目标 ±2.9：DASSP 15.7s、Mi=±2.9000、qres 5.7e-5；BFGS 39.9s。
    各算例 `scf_nmax=80` 均未密度收敛（legacy），但约束均收敛/保持。
- 结论：加速后 DASSP 与 BFGS 墙钟持平且稠密对角化更少；病态场景 DASSP
  约束可行性/残差更稳，BFGS 慢且大约束下 moment drift/成本更高。该优势属于
  约束 DFT 数值稳定性，不解决物理多解/初值分支选择。
- **文档**：`2026-12-18-dassp-acceleration-warm-jacobian-pathological-stability.md`。
- **下一步（D5o）**：解析 χ₀、缓存 Linv/Wk、显式病态 Gram 诊断、全回归收尾。

## 2026-12-18 (S6.152): DASSP dense-λ vs 原两层 BFGS 对比测试

- 标准体系（OMP=4 串行）：
  - 27_Z：BFGS 26.73s / DASSP **26.39s**；ELPA 1424→400、`cal_mw` 355→99、
    dense diag 1280；ETOT -6777.700980 vs -6777.701196；
  - 28_XY：28.04 vs 28.06s；ELPA 1656→400、`cal_mw` 413→99、dense diag 1528；
  - 26_XYZ：28.34 vs 29.49s；ELPA 1784→400、`cal_mw` 445→99、dense diag 1440；
  - DASSP 99/99 外步 `qres<1e-4`（max ~1e-4）；标准输入 `scf_nmax=100` 均未密度收敛。
- OMP=1 正确性对照：27_Z ETOT 差 3.4e-4 eV、28_XY 1.0e-4 eV、26_XYZ 2.5e-6 eV；
  约束矩与目标一致；DASSP 墙钟约慢 3–5%（ELPA 仍 400 vs 1328–1736）。
  28_XY OMP=4 末态 ETOT 受线程非确定性与未收敛密度路径影响，已记录。
- 病态体系（OMP=4，scf_nmax=80）：
  - overlap：BFGS 23.52s vs DASSP 21.26s，ETOT 差 2.9e-4 eV，约束 `±2.0000`；
  - smear 1e-4：84.93 vs 49.25s（1.72×），ELPA 14992→320，`cal_mw` 3747→79；
    DASSP 早期 outer qres 瞬态最大 0.517（Newton/线搜索未收敛），末步恢复 8.4e-6；
    两者外层均未收敛，ETOT 差 6.4e-3 eV，DASSP 保持 Mi 精确；
  - infeasible ±2.9：19.90 vs 6.87s（2.90×），DASSP 23 外步密度收敛，BFGS 跑满 80 步；
    ETOT 差 1.5e-5 eV。
- 结论：良态体系 DASSP 效率持平且约束精确；病态体系更快/投影更稳，但 smear 暴露
  dense Newton 早期全局化不足；外层未收敛/多解/线程非确定性需与约束稳定性分开报告。
- **文档**：`2026-12-18-dassp-vs-bfgs-comparative-testing.md`。
- **下一步（D5o）**：解析 χ₀/trust-region 修 small-gap Newton，OMP=1 黄金回归 +
  OMP=4 效率基准分离，缓存 Linv/Wk 继续降 DASSP 外层开销。

## 2026-12-18 (S6.153): 27_Z 放宽到 scf_nmax=300 检验 DASSP 收敛保证

- DASSP 300 步：79.78s，末 drho 5.33e-3，最后 20 步 3.56e-3–8.56e-3，仍 `SCF IS NOT CONVERGED`；
- BFGS 300 步：85.29s，末 drho 6.97e-3，最后 20 步 5.04e-3–1.10e-2，仍 `SCF IS NOT CONVERGED`；
- 结论：两者进入密度残差平台/极限环，放宽步数不能保证外层 SCF 收敛。DASSP 的 dense-λ
  只保证固定 H 的约束子问题（且小 gap 时 Newton 仍可能失稳），外层非线性密度迭代仍需
  合适的混合/收敛策略，不能承诺必然收敛。

## 2026-12-18 (S6.154): DASSP 外层密度混合/收敛问题说明文档

- 新增 `docs/superpowers/specs/2026-12-18-dassp-outer-mixing-convergence-problem.md`：
  汇总 DASSP dense-λ 与 legacy Broyden/Pulay+BFGS 的外层 SCF 问题、当前实现数据流、
  标准/300 步/病态现象、约束流形/切空间数学表述、旧混合器不能直接套用的原因、
  projected mixing/KKT 拟牛顿候选路线、收敛判据与实验协议、代码挂接点及待调研问题清单。
- 结论定位：内层约束收敛（qres）≠外层密度 SCF 收敛；DASSP 需要 constraint-aware 外层混合
  （切空间投影 Anderson/DIIS/Pulay/Broyden 或耦合 ρ/λ 拟牛顿），不能直接复用未投影的
  Broyden/Kerker，也不能靠增大 scf_nmax 保证收敛。

## 2026-12-18 (S6.155): 基于综述与代码的 DASSP 外层收敛候选算法列表

- 依据 `约束DFT外层SCF收敛算法综述.md` 与本仓库 DASSP/Charge_Mixing 代码基础，
  新增 `docs/superpowers/specs/2026-12-18-dassp-outer-mixing-algorithm-candidates.md`。
- 候选：A0 联合诊断/安全基线、A1 约束感知 Periodic Pulay/阻尼、A2 投影 Broyden/Pulay
  外层、A3 自适应阻尼线搜索、A4 稳定化 Projected Anderson/Pulay、A5 分通道 Kerker/
  磁性切向预条件、A6 内层低秩 χ₀/外层 Schur 预条件、A7 Gonze 残差分解单环化、
  A8 耦合 (ρ,λ) KKT 拟牛顿、A9 回退与多解/不可达管理；含代码挂接点、风险、
  实验顺序（A0→A1/A3→A2/A4→A5/A6→A7/A8）。

## 2026-12-18 (S6.156): DASSP A0 联合诊断 + A1 外层混合原型实现

- 代码事实核实：默认 DASSP 实际仍走 `Charge_Mixing::mix_rho`（Broyden/Pulay，
  四分量）；`chgmixing_ks_lcao` skip 只影响初始化/restart。已更正问题说明/候选文档。
- 实现 A0：`SpinConstrain` 保存 latest dense qres，esolver 输出 `[dassp-outer]`
  联合诊断；默认物理路径不变。
- 实现 A1：`chgmixing.cpp` 新增 env-gated DASSP 外层混合
  `ABA_DASSP_OUTER_MIX=off|damped|pulay|periodic_pulay` +
  alpha/alpha_mag/mag_mix/ndim/period 参数；默认未设时走原 `mix_rho`。
- 27_Z 关键结果：默认 drho ~3e-4；off 发散到 ETOT -2979；damped 无预条件发散；
  **Pulay alpha=0.2 ndim=16 61 外步收敛**（drho 6.66e-7<1e-6、qres<1e-4、
  ETOT -6777.701053、wall 17.1s OMP4；OMP1 60 步 31.5s）。
- 28_XY/26_XYZ：Pulay alpha=0.2/0.1 等把 drho 从 3.97e-3/2.65e-4 降至
  9.1e-6–4.0e-5，仍高于 1e-6（200 步仍平台）；qres 全部 100/100 达标。
- **文档**：`2026-12-18-dassp-a0-a1-outer-mixing-implementation.md`；并在问题/
  候选文档追加代码事实更正。
- **下一步（A1b/A3）**：自定义 Pulay 加电荷 Kerker/预条件与能量/残差 safeguard，
  处理 28/26 平台；随后 A2 投影/DMR 混合与 A5 磁性切向预条件。

## 2026-12-18 (S6.157): DASSP 外层算法 A2–A9 尝试与测试

- A3/A5：自定义 Pulay 增加电荷 Kerker 预条件、safeguard/restart/正则化；
  27/28/26 OMP=4 测试；27_Z OMP=1（Kerker=0、safeguard=0）60 步收敛，
  wall31.08s，ETOT -6777.701053，drho 7.81e-7，qres max 9.65e-5；28/26
  仍平台 ~1e-5–7e-5（未达 scf_thr=1e-6）；Kerker/safeguard 路径强依赖体系/线程。
- A2：charge-only（MAG_MIX=0）27_Z ETOT -6777.860729、drho5.0e-3，负结果；
  需要 DMR/约束投影数据流。
- A6：lowrank（ndim4, REG=1e-6）三算例 drho last 7e-5–8e-5，不如完整 Pulay；
  真正 χ₀/Schur 预条件需暴露 R_xλ，未实现。
- A7：split_pulay 分块残差原型三算例 drho 退化至 2e-3–4e-3，负结果。
- A9：forced fallback iter=40 在 28_Z 成功切回 legacy mix_rho；联合
  drho∧qres 收敛门控加入（density_ok=1 constraint_ok=0 时 hold SCF）。
- A8：完成可行性分析（需耦合 R_xλ/Schur，当前数据流不足），仅实现联合门控，
  未冒充完整 KKT 验证。
- **文档**：`2026-12-18-dassp-outer-algorithms-a2-a9-attempts.md`。

## 2026-12-18 (S6.158): DASSP 开发/测试 Review 与下一阶段计划

- Review 结论：dense-λ 内层正确性/加速有效；A1/A3/A5 自定义 Pulay 使 27_Z
  OMP1 联合收敛（60 步，drho 7.81e-7），28/26 降至 ~1e-5 平台；A2/A6/A7
  负结果；A8 仅联合门控/可行性分析；A9 forced fallback 可用但自动平台检测未验证。
- 指出文档事实错误：综述仍写 DASSP 跳过电荷混合器；实际默认仍走 mix_rho，
  skip 仅 init/restart/DMR 分配，需修订。
- 新增计划：`docs/superpowers/plans/2026-12-18-dassp-outer-convergence-next-phase.md`，
  Phase 0 checkpoint/文档/测试底座 → Phase 1 28/26 平台根因诊断 →
  Phase 2 约束感知混合 A2 → Phase 3 A5/A6/A8 响应预条件/KKT →
  Phase 4 A7/A9 鲁棒性与工程化。

## 2026-12-18 (S6.159): DASSP 外层磁密度诊断 + dense constrained DM 写回

- 新增 `ABA_DASSP_DIAG_MAG` 诊断：28_XY 默认混合 in/out 积分磁矩漂移末步
  2.46e-2；自定义 Pulay a0.2 n16 Kerker1 降至 3.12e-4（中位 2.06e-4），
  支持磁密度被外层混合扰动假设，但未消除 drho 平台。
- 新增 `ABA_DASSP_WRITE_DENSE_DM=1` 实验路径：将 dense-λ 可行 tilde 密度写回
  DMK/DMR；27/28/26 drho min 2.31e-6/9.81e-6/2.76e-6，28_XY x 矩精确到
  `2.00000/-1.99997`；但均未到 `1e-6`，且仍执行冗余最终 KS 求解，成本未降。
- **文档**：`2026-12-18-dassp-outer-diagnostics-and-dense-dm-test.md`。

## 2026-12-18 (S6.160): DASSP 外层控制组与 A2/磁密度补充测试

- 28_XY 无约束对照（sc_mag_switch=0，100 步）：broyden drho min 6.99e-5 /
  last 1.66e-4，pulay min 6.26e-5 / last 1.27e-4，均未收敛；说明 28/26 的
  1e-6 平台部分来自 legacy 输入/SCF 收敛性，不能仅归因 DASSP。
- 28_XY smearing=0.03 + DASSP Pulay：drho min 6.61e-6 / last 9.31e-6，
  仍未到 1e-6；后续需定义可控收敛组或放宽判据/调参。
- A2 charge-only + dense DM 写回（mag_mix=0 + write_dense_dm=1）：
  27_Z drho last1.53e-2/ETOT -6777.903982；28_XY last5.85e-3/
  ETOT -6777.857025；负结果，需真正 DMR/切空间混合。
- **文档**：追加到 `2026-12-18-dassp-outer-diagnostics-and-dense-dm-test.md`。

## 2026-12-18 (S6.161): DASSP DMK-space 外层混合首版原型（负结果）

- 新增 env-gated `ABA_DASSP_OUTER_DMK=1`（alpha 参数）在 LCAO
  `iter_finish` 中混 DMK、`cal_DMR`、`dm2rho`/rhog 同步，并跳过 rho 混合。
- 27_Z 测试：alpha0.2 wall43.9s/ETOT -6775.763/drho min4.81e-2/last1.45e-1；
  alpha0.4 wall47.2s/ETOT -6778.970/drho last4.38e-1/qres max0.256；均发散。
- 原因判断：仅 damped 而无 Kerker/历史的 DMK 混合与 damped rho 同型失稳；
  下一步需 DMK Pulay/Anderson + Kerker/切向预条件，或评估 DMK 与 rho 混合的
  线性等价性并集中做约束投影。
- **文档**：追加到 `2026-12-18-dassp-outer-diagnostics-and-dense-dm-test.md`。

## 2026-12-18 (S6.162): DASSP 外层算法探索与测试总览文档

- 新增 `docs/superpowers/specs/2026-12-18-dassp-outer-convergence-exploration-review.md`：
  汇总 dense-λ 内层/加速、BFGS 对比、成本与迭代分解、A0–A9 算法尝试与结果表、
  关键代码改动/环境变量、测试环境与数据位置、当前结论/限制及下一阶段计划索引。
- 覆盖 S6.150–S6.161 的全部主要正负结果（27_Z OMP1 联合收敛、28/26 平台、
  控制实验、dense DM/DMK 负结果、Kerker/safeguard、lowrank/split/fallback、
  A6/A8 未闭合项）。

## 2026-12-18 (S6.163): 总览文档扩展（直接内嵌测试细节）

- 扩展 `2026-12-18-dassp-outer-convergence-exploration-review.md`：新增附录 A，
  直接内嵌 Fe₂ 输入/结构/KPT/公共参数、完整标准成本分解表、27/28/26 drho
  抽样轨迹与 qres 分位数、病态算例修改与原始结果、dense-λ/自定义 Pulay/
  Kerker/safeguard/DMK 伪代码与日志标记、全部复现环境命令、未解决问题与风险。

## 2026-12-18 (S6.164): 总览文档补充深入算法与对比分析

- 在 `2026-12-18-dassp-outer-convergence-exploration-review.md` 追加附录 B：
  分析前提（固定预算 vs 到收敛、OMP 非确定性、qres/drho 独立性）、标准/病态
  跨算法成本与迭代对比、A0–A9 逐算法机制/证据/失败原因、约束感知与 DMK/A6/
  A7/A8 分析、算法效果分级和下一阶段决策。

## 2026-12-18 (S6.165): 基于方向分析重排 M0–M3 开发计划

- 依据 `DASSP外层收敛下一步算法方向分析.md` 新增
  `docs/superpowers/plans/2026-12-18-dassp-outer-m0-m3-revised-plan.md`，
  将路线重排为：
  - M0 诊断/验收可信化（E1 残差分量分解+双约束指标、E3 OMP 非确定性隔离、
    E4 27_Z 变分探针、测试脚本/单元测试、checkpoint）；
  - M1 控制组+内层全局化（E2 可达收敛矩阵、Levenberg/解析 χ₀、三信号平台
    检测与自动 fallback）；
  - M2 约束感知/鲁棒外层（按 E1 分支：DMK Pulay+投影或自适应线搜索+磁预条件，
    并行 Periodic Pulay 正规重试）；
  - M3 R_xλ 最小映射/LRDMA 预条件/Gonze LCAO 残差分解，完整 KKT 待数据流打通。
- 明确本周立即执行清单和每阶段验收/判据；旧计划保留为历史记录。

## 2026-12-18 (S6.166): M0–M2 执行与 M3 接口暴露

- M0：E1 `[dassp-resid]` 显示 drho≈dmr_rho（27 默认 4.57e-4 vs4.74e-4；
  28 Pulay 1.55e-5 vs1.56e-5），支持混合变量/DMR-rho 不一致为主因之一；
  E3 OMP=4 即使 OpenBLAS=1 仍非确定，OMP=1 完全可复现；E4 重启能量差
  2.8e-5 eV 但 restart 轨迹未收敛；新增 `tools/dassp_outer_diag.py`；standalone
  dassp_solver_test ALL PASS。
- M1：可达控制组 28_XY scf_thr=1e-4：BFGS 18 步/6.47s/ETOT -6777.701052；
  DASSP Pulay 20 步/6.28s/ETOT -6777.701036；DASSP thresh5e-5 34步收敛。
  内层 LM：smear qres 失败 21→5、qmax0.517→0.145、wall42.5s；27 最佳
  OMP1 仍60步收敛31.15s。A9 三信号自动 fallback：28 iter38 触发，27 无误杀。
- M2：分支A DMK Pulay（27/28 drho last4.02e-5/3.58e-5，constraint99/99，
  稳定但未收敛）；正规 Periodic Pulay（27 last1.52e-5，28仍差）。
- M3：暴露 dense J cache getter 与 `[dassp-outer] j_fro`；R_xλ/Schur 与
  Gonze/KKT 完整实现待下一轮。
- **文档**：`2026-12-18-dassp-m0-m2-execution.md`。

## 2026-12-18 (S6.167): M2 分支 A 约束输出 + 26 控制组验证

- DMK Pulay + `WRITE_DENSE_DM`：27_Z OMP4 83 步联合收敛，drho 9.58e-7，
  ETOT -6777.701031，qres max9.83e-5；28_XY 仍平台（min1.69e-5/last7.32e-5）。
- 26_XYZ scf_thr=1e-4 控制组：BFGS 17步/6.60s/ETOT -6777.701347；
  DASSP Pulay 17步/5.55s/ETOT -6777.701367，差2.0e-5 eV，双方联合收敛。
- 文档追加到 `2026-12-18-dassp-m0-m2-execution.md`。

## 2026-12-18 (S6.168): 磁通道 Kerker 消融 + unified pulay_proj

- 28/26 加 `mixing_gg0_mag=1` / `mixing_beta_mag=0.4` 均无突破：28 min/last
  约 `1.6e-5–4.8e-5`，26 约 `1.1e-5–2.2e-5`，未优于无 mag-Kerker。
- 新增 `ABA_DASSP_OUTER_DMK=pulay_proj`（DMK Pulay 自动配合 dense constrained
  DM 写回）；27 OMP4 100步 drho last6.41e-6（此前同组合一次83步收敛9.58e-7，
  OMP4 路径非确定）；27 OMP1 100步 last7.88e-6；28 OMP4 last2.82e-5。
- 摘要追加到 `2026-12-18-dassp-m0-m2-execution.md`。

## 2026-12-18 (S6.169): 数学家视角 DASSP 算法 Review 与专项实验清单

- 新增 `docs/superpowers/specs/2026-12-18-dassp-algorithm-mathematical-review.md`：
  从变量空间/约束流形、固定-H 对偶与 J 谱、外层 DG/收缩性、KKT/变分/可实现性、
  约束资格/多解/离散化噪声等方面 review 当前算法；列出 P0–P3 专项数值实验
  （三路径约束审计、dmr_rho 伪影、公平对照、幂等性、Q(λ) 曲线、DG 谱、
  流形投影、inexactness、噪声地板、分支/多解、预条件/Schur/Gonze 等）和最小
  数学审计清单。

## 2026-12-23 (S6.170) 分数占据 DASSP 与 Fe 双原子晶胞复核

- 增加可选的单循环全谱近端步。支持 Gaussian 和 Fermi–Dirac 谱子问题，
  Fe 实验沿用 Gaussian 0.01 Ry。默认 dense-λ 路径不变。
- 更改 `dassp_loop.cpp` 和 `chgmixing.cpp`，增加 `ensemble_scf.inc`、
  `ensemble_occupation.h`、`ensemble_gate.h`、独立占据单测、记录复核工具及数据。
- 原始固定谱对照虽然通过 SCF，按最终有效场重算占据后 28_XY 和 26_XYZ
  的磁矩误差仍有 0.280 和 0.161 μB。谱步改用全局电子数约束，独立复算验证占据。
- 28_XY / 26_XYZ / 27_Z 分别用 112 / 125 / 112 次分裂更新通过主判据。
  30 个作业中 8 个通过完整检查，包括 3 个更严复核和 2 个保守参数试验。
- 当前需要 Anderson 外推及共线轴保持。后续需测试横向自旋扰动和一般非共线目标，
  核对原生能带和力输出。在此之前限于单进程、固定离子 SCF 研究。
- [试验方案、参数、实测数据与复现方法](2026-12-23-dassp-ensemble-fe2.md)

## 2026-12-23 (S6.171): 拉取 ensemble 修复并分析旧错误、规划后续

- 已拉取 `zdy/dassp` 新提交 `56477eb9e`（PR #20 ensemble Fe2）：
  `8b0847deb` 单环密度分裂/变量占据、`5d5832a1a` 驻点/分裂残差收敛门控、
  测试与 30 作业归档。
- 根因分析：旧 dense-λ 在冻结 H 上解 λ、外层再混 rho/DMK，H 滞后且缺
  联合驻点/分裂残差门控（`dmr_rho≈drho`、qres 达标但 drho 平台）；新
  ensemble 每步谱步更新变量占据 `D`、重建 `H(D)`、更新 `(Y,Λ)`，且
  `ensemble_certified` 要求 stationarity/split/Ne/roundtrip/DMK-DMR/axis/refill
  全部通过后才允许 SCF 收敛。冻结谱对照虽 drho/Mi 小，但回填密度差 ~0.695、
  磁矩差 0.16–0.28 μB；说明旧“只看 drho+Mi”会出现假收敛。
- 注意：文档明确 dense-λ 已重算分数占据，失败不是单纯“漏分数占据”，而是
  单环变量/残差/固定点结构；自旋轴保持/Anderson/ABB 对当前反平行共线无 SOC
  Fe2 fixture 是成功条件；free 横向通道仍失败，范围限单进程固定几何。
- 本机 offline 占据单测编译运行通过（max|df|1.22e-15, |dN|9.95e-14）。
- 新增分析/计划文档 `docs/superpowers/specs/2026-12-23-dassp-ensemble-fix-analysis.md`：
  修复因果链、旧/新对比、剩余风险与 Phase A–D 后续开发/测试计划（Linux 本机
  重算/离线检查、输入/异常/非共线/横向测试、物理输出闭环、与 dense-λ/BFGS
  与 MBIS 统一基准）。

## 2026-12-23 (S6.172): 旧 DeltaSpin 可收敛 Fe2 与 FeO 约束 Fe 磁矩测试

- 找到旧 BFGS DeltaSpin 可收敛 Fe2 基准：PW `12_PW_DS_S2_Z`（13 SCF 步/
  7.0s/ETOT -6369.199483/Mi ±2.0000）、PW `constraint_s5_parity/fe2_bcc_ds`
  （13 步/7.4s/ETOT -6369.985259/Mi ±3.800）、LCAO `24_LCAO_DS_S2_Z`
  （28s OMP4 CONVERGED/ETOT -6773.088079/Mi ±2.0000；result.ref 有旧差异记录）。
  新 ensemble 仅 LCAO nspin4，无法在这些 nspin2/PW 输入上直接比较；LCAO S4
  标准 27/28/26 旧 BFGS 1e-6 下仍不收敛（smearing0.05 也不收敛）。
- FeO PW+DFT+U（50 号体系）旧 DeltaSpin 约束 Fe2：matched 3.541076/-3.523158
  26 SCF/10.1s/CONVERGED/ETOT -7652.391231/Fe2=3.54122；目标 2.0 111 SCF/
  39.7s/CONVERGED/ETOT -7651.280584/Fe2=1.99970，Fe3 自由移至 -3.12753。
  结论旧 DeltaSpin 在 FeO 约束 Fe 磁矩可收敛。
- 新 ensemble 的 LCAO nspin4 FeO+DFT+U 适配试验在 iter2 报
  `ensemble: nonfinite spectrum`，兼容性未解决；需后续调试/移植。
- 结果追加到 `docs/superpowers/archive/dassp_convergence_2026-12-18/comparative_analysis.md`。

## 2026-12-23 (S6.173): 修复 ensemble DFT+U/FeO 的 ENS_AXIS 零方向崩溃

- 定位 `ensemble: nonfinite spectrum` 根因：`ENS_AXIS` 硬编码取
  `target_mag_[0]`；FeO atom0 是未约束 O（target=0），归一化除零产生 NaN，
  并非 DFT+U 哈密顿量本身。
- 修复 `dassp_loop.cpp`：从首个非零 target 原子选择轴方向；`ensemble_scf.inc`
  加 `normdir>1e-12` 守卫；移除 ENS_DEBUG。
- 验证 FeO LCAO nspin4+DFT+U 不再 abort，可运行并写出 DFT+U 占据；80 步内
  q_mi≈3.5e-2、kkt≈5.8e-2、split≈1.5e-2 尚未满足完整判据，需后续调参/调试。

## 2026-12-23 (S6.174): 同体系 LCAO S4 Fe2（ecut100）旧BFGS vs ensemble 对比

- 旧 DeltaSpin BFGS 在 LCAO S4 Fe2 ecutwfc=100、target±2、scf_thr1e-6 下
  27 步收敛（32.8s OMP4，ETOT -6773.088078，Fe z ±1.99997）。
- 新 ensemble 同输入（OMP1，β1/τ.45/cap.32/axis/Anderson22）300s/85 split
  updates 未收敛（q_mi~4.5e-3、kkt~1.1e-2、split~6.8e-3，平台）；说明 ensemble
  参数/初始化尚未跨输入稳健，不能仅凭 ecut20 的 28/26/27 成功断言普适优势。
- 之前旧可收敛 Fe2 基准（PW 12/fe2_bcc_ds 13步；LCAO S2 24 ~28s；ecut100
  27 27步）与 FeO PW旧DeltaSpin约束Fe磁矩（matched 26步/2.0目标111步）结果
  已归档于 `comparative_analysis.md` §6。

## 2026-12-23 (S6.175): 可收敛 Fe2 体系新旧方法精度/效率对比文档

- 新增 `docs/superpowers/specs/2026-12-23-dassp-fe2-convergent-comparison.md`：
  汇总旧 DeltaSpin 可收敛 Fe2（PW 12/fe2_bcc_ds、LCAO S2 24、LCAO S4 ecut100 27）
  与新 ensemble（ecut20 28/26/27、ecut100 27 未收敛）的精度、步数、时间对比；
  明确 ecut20 与旧BFGS 1e-4 控制组/阈值差异、nspin2/PW 不适用性、精度判据差异
  以及 ecut100 新方法失败边界。

## 2026-12-23 (S6.176): 新 ensemble 接入 PW 基组

- `deltaspin_pw.cpp` 在 `ABA_ENSEMBLE=1 && sc_lambda_strategy=dassp` 时调用
  `run_dassp_pw_inner`；`dassp_loop.cpp` 新增 nspin4/nspin2 PW 子空间 ensemble
  路径（OnsiteProjector becp 构造 W，固定内部子空间 Dfixed，psi/wg/psiToRho 回写）。
- `chgmixing.cpp` 的 ensemble 门控扩展到 PW nspin2/nspin4；新增可选
  `ENS_PW_SUB=<N>` 低能平面波补空间扩展。
- 测试：nspin4 PW Fe2 达到目标磁矩 ±2.00000（q≈2e-6, drho≈1e-14），但 ETOT
  因固定子空间截断约 -6298 eV（旧 PW 约 -6369 eV）；nspin2 PW 默认 198 步
  q≈3.3e-3 未过门，ENS_PW_SUB=150 时 ETOT≈-6367.9 eV。详见
  `docs/superpowers/specs/2026-12-23-dassp-ensemble-pw-support.md`。

## 2026-12-23 (S6.177): PW ensemble 扩展测试汇总

- 新增 `docs/superpowers/specs/2026-12-23-dassp-pw-ensemble-more-tests.md`。
- 补跑：LCAO 28_XY 收敛回归（54.24 s，ETOT -6777.7010311）；PW nspin4
  15/16/21(DFT+U)、PW nspin2 12/18(DFT+U)、ENS_PW_SUB=100/150 对照。
- 结果：PW 路径均无崩溃/回退，nspin2 门控正确 hold；但固定子空间使 PW ETOT
  偏低约 63–71 eV，15_orig 398 步 KKT 仍 8.32e-6 未过门；ENS_PW_SUB 可将
  ETOT 拉近至旧参考约 1.3–9 eV 内但残差更慢。严格性/能量问题与下一步见该文档。

## 2026-12-23 (S6.178): PW ensemble 第二轮测试（LCAO 回归、xyz/DFT+U、参数扫描）

- 新增 `docs/superpowers/specs/2026-12-23-dassp-pw-ensemble-test-round2.md`。
- LCAO 27_Z / 26_XYZ 回归均 CONVERGED（58/66 s，ETOT 与基线一致）。
- PW nspin4：14_XYZ 与 15 z-only 均能约束到目标（但 baseline 未过门）；
  `β=2, init_h=0, Anderson40` 使 15_orig 120 步/50 s、16_XY 123 步/52 s
  过门（KKT<1e-6）。PW nspin4+DFT+U 21：`β=2, init_h=1, Anderson22` 127 步
  过门；但 nspin2 上该组合均恶化，基线 β1/init_h1/And22 相对最好。
- 能量仍受固定 PW 子空间截断影响（约差 60–70 eV），下一步需全空间/自适应子空间。

## 2026-12-23 (S6.179): 新旧算法 DRHO/结构 HTML 看板

- 新增自包含 HTML 看板
  `docs/superpowers/specs/2026-12-23-dassp-ensemble-dashboard.html`：
  包含 5 个难收敛体系的晶体结构 SVG、旧 DeltaSpin 与新 ensemble 的 DRHO–SCF/outer
  步数对数曲线（支持 hover 数值）、收敛状态/ETOT 对照表和参数状态卡片。

## 2026-12-23 (S6.180): 看板补充新 ensemble 可收敛案例

- 更新 `docs/superpowers/specs/2026-12-23-dassp-ensemble-dashboard.html`：
  将面板拆成“难收敛体系”和“新 ensemble 可收敛案例”两部分；补充 LCAO Fe2
  28/27/26（112/112/125 步完整收敛）以及 PW nspin4 15/16/21 调参后收敛案例
  （120/123/127 步），并保留旧 BFGS 的 DRHO 曲线对照。

## 2026-12-23 (S6.181): LCAO Fe2 ecut100 参数扫描并更新看板

- 对旧 BFGS 可收敛的 LCAO Fe2 S4 ecut100 target±2 算例做 10 组参数扫描
  （β、τ、cap、init_h、Anderson 深度）；所有配置在已测预算内均未通过完整
  KKT/分裂门控。最佳 b1_i0_a40（β1/init_h0/And40）135 步 KKT≈2.97e-3，
  b2_i1_a22 136 步 KKT≈2.92e-3；baseline 84 步 KKT≈1.05e-2；tau02cap01/
  a80/i1a40/a80 等其余配置 KKT 约3e-3~1.5e-2。
- 更新 `docs/superpowers/specs/2026-12-23-dassp-ensemble-dashboard.html`：
  新增“LCAO Fe2 S4 ecut100 参数扫描”宽卡片（结构、4 条 DRHO 曲线、10 组参数
  对照表）；port 8080 静态服务直接指向该文件。

## 2026-12-23 (S6.182): LCAO ecut100 β4/τ.2 参数验证

- 按建议对 LCAO Fe2 S4 ecut100 target±2 测试 `β=4, τ=.2` 及不同 cap/Anderson/
  init_h/axis 配置（共追加约12组，累计22组）：`cap=.15` 最好，230 步后
  `drho=2.12e-5, q=2.24e-5, KKT=3.14e-3, split=8.15e-5`，仍未过 `KKT<1e-6`；
  `cap=.1` KKT=5.93e-3，`cap=.05/.02` 更差；关闭/增加 Anderson、init_h=0、
  关闭 axis 也均未改善。旧 BFGS 仍 27 步收敛。
- 更新看板参数扫描卡片，加入 β4/τ.2/cap.15 曲线及 β4 系列代表性配置行。

## 2026-12-23 (S6.183): LCAO ecut100 β4/τ.2/cap.15 延长至 1000 步

- 延长测试 `scf_nmax=1000`，OMP8，998 split updates / 847 s，仍未收敛：
  `drho=1.26e-6, q=2.59e-6, KKT=1.98e-4, split=5.62e-6`，
  `ETOT=-6773.0880697 eV`。
- 相比 230 步 KKT 3.14e-3 持续下降约16倍，但距 1e-6 仍约200倍；按衰减趋势需
  数千步。看板已加入 999 点 DRHO 曲线与结果行；详见
  `docs/superpowers/specs/2026-12-23-dassp-lcao-ecut100-1000steps.md`。

## 2026-12-23 (S6.184): 看板加入 LCAO ecut100 算法收敛性重评估结论

- 更新 `docs/superpowers/specs/2026-12-23-dassp-ensemble-dashboard.html`：
  在页面顶部新增可直接展示的结论区，包含公式结构、三层收敛对照（能量/磁矩、
  Split/KKT、独立 KS 回填）、0–1000 步残差演化图与 verify.tsv 回填误差图，以及
  5 个优化方向（响应预条件、自适应 β/τ、安全 Anderson/BB、分层门控、降维共识）。
- 明确结论：该 LCAO 体系无证据显示数值不稳定；新 DASSP 暴露的是慢模/预条件/
  加速鲁棒性不足，但当前独立回填仍约 1e-2，确未自洽，门控 hold 正确。

## 2026-12-23 (S6.185): 补充完整文字版分析页面并置顶看板入口

- 用户反馈未在看板中看到完整分析内容。除原顶部摘要外，新增完整详细分析区
  `id="dassp-full-analysis"` 及看板头部直达按钮，并新增独立分析页面：
  `docs/superpowers/specs/2026-12-23-dassp-lcao100-analysis.html`（8080 映射为
  `/analysis.html`），含全部公式、三层收敛、verify.tsv 数据、独立回填曲线和
  6 条优先优化方向，避免浏览器缓存/定位遗漏。

## 2026-12-23 (S6.186): PW DASSP 改为同步单外环 λ 步并全面测试通过

- 按“子空间用于响应、全 PW HSolver 用于状态”的建议实现
  `dassp_pw_step.cpp` / `run_dassp_pw_step`：新鲜子空间 H0_sub/W_sub，Q_sub 全局电子数
  展宽求占据，m×m 有限差分 J_sub 正则化求逆，一步 `alpha/trust` λ 更新后返回
  `skip_solve=false` 走正常全空间 HSolver。
- `sc_lambda_strategy=dassp` 在 PW 上默认使用该同步模式；固定子空间 matrix ensemble
  仅在 `ABA_ENSEMBLE=1` 或 `PW_DASSP_MODE=ensemble` 时启用。
- `chgmixing.cpp` 同步门控在候选收敛帧重新用刚解出的 ψ/wg 调 `cal_mi_pw()`，要求受约束
  磁矩最大残差 `< sc_thr`。
- 调试要点：牛顿残差必须与 J_sub 同处当前 H_t（使用 Q_sub(λ_t)-b），不能混用上一轮
  H 的 ψ 的 Mi；默认 trust/alpha 改为 `0.2 Ry/uB`、`1.0`。
- 干净 OMP4/kpar1 顺序测试 12/15/16/14/18/21 **6/6 CONVERGED**；HSolver 调用次数 ==
  SCF 步数（无内层 BFGS）；ETOT 差 5/6 ≤0.033 meV（18 最大 0.318 meV）；wall 比
  1.05–1.33x（5/6）与 2.84x（14_XYZ，37 vs 12 步）。LCAO 28 回归通过。
- 报告：`docs/superpowers/specs/2026-12-23-dassp-pw-synchronous-step-implementation.md`；
  看板顶部新增该 6 算例的收敛结果卡片。

## 2026-12-23 (S6.187): LCAO ecut100 直线下降根因与提高 cap 收敛验证

- 1000 步 cap0.15 数据：eta 在 101–998 步 100% 被 cap=0.15 截断；最后 300 步 KKT 步间比
  p10/p50/p90=0.99565/0.99572/0.99584，KKT/drho/split 同步几何收缩（ρ≈0.9957），解释半对数直线。
- 固定 β4/τ.2/init_h1/And22/axis，仅提高 ENS_CAP：
  - cap0.6 在 191 split / scf192（SCF#193）通过完整门控（165 s OMP8），KKT=8.35e-7，
    ETOT=-6773.0880774318（与旧 BFGS 差 4.9e-7 eV），Mi=±1.9999998；
  - cap0.5 同样在 192 split 收敛（167 s）；cap0.8/1.2 出现过冲/未收敛，存在最优 cap 区间。
- 看板扫描卡片已更新加入 cap0.5/0.6 CONVERGED 曲线和 cap0.8 过冲曲线/结果行；原始文件
  映射到 8080 的 `/cap06_ensemble.tsv`、`/cap06_running_scf.log`。

## 2026-12-23 (S6.188): 能量一致但受力不一致的核查与 LCAO ensemble 力同步修复

- 实测 LCAO Fe2 ecut100 均收敛：能量一致（差 μeV），但修复前受力新为 +0.0586、旧约
  -0.041（eV/Å）反向；test_force 分解显示 OVERLAP 力差 0.1016（主因）、DeltaSpin 力差
  0.001805（次因，新为0）、Magnetic force 新为0。根因是 ensemble 只写 DMK/DMR 而未同步
  psi/wg/ekb 给 Pulay cal_edm，且 lambda_ 保持0。
- 修复：Solver 保存 `last_lam` 并导出至 `dassp_force_lambda_`；`cal_force` 在 ensemble
  已认证收敛时用 H_eff(λ_force) 做一次受力专用最终 HSolver 同步，算完力恢复原
  lambda/penalty/f_en（不进 SCF 循环）。修复后 OVERLAP 差 1.6e-6、DeltaSpin 力差 6.1e-9，
  总力 Fe1 新 -0.041160 与旧重复参考 -0.04088/-0.04137 同量级（差 ~3e-4 eV/Å）。
- PW 同步 DASSP 受力在默认 sc_thr1e-4 下 max|ΔF| 0.0012–0.013 eV/Å，收紧 sc_thr1e-5 /
  scf_thr1e-8 后降到 0.00021–0.00088 eV/Å，属残余容差敏感性。
- 报告：`docs/superpowers/specs/2026-12-23-dassp-energy-force-consistency.md`。

## 2026-12-30 · 分数占据 DASSP 与 EX-DASSP 的可复现实验

- 本轮在 c293449 的同步 PW 和 LCAO 力同步接口上集成可选方案。固定离子、单进程、CPU 双精度。保留原入口，新增测试配置从 `tools/dassp_profiles.json` 读取。
- 修改 `ensemble_scf.inc`、`dassp_loop.cpp`、`chgmixing.cpp`、`dftu_pw.cpp`，新增 `ensemble_pw_orbitals.inc`。修正移动 PW 共线密度被额外混合、LCAO 最终费米能仍沿用初值、未到目标 U 就可能验收的问题。EX 先更新仿射变量，在独立的 H(D) 帧复核真实物理态及约束场。保留 last_lam 供上游使用。本轮未检验力。
- 新增 `tools/dassp_inputs.py`、`tools/dassp_profiles.py`、`tools/dassp_check.py`、`tools/test_dassp_profiles.py`。十例各运行两种方案，首轮 20/20 通过物理检查。未启用 ensemble 的 #12 仍走同步 PW，16 次 SCF 收敛。
- [本轮设置、验收、复测表和后续对照](2026-12-30-dassp-tuned-ex.md) · [本轮原生数据](dassp-tuned-native.csv) · [历史参数参考](dassp-tuned-reference.csv)。建议从 e100 单变量扫 cap，再做固定成本的跨机器复现和力验证。
