# 2026-12-18 DASSP 外层收敛开发与测试 Review + 下一阶段开发计划

## 1. Review 范围与当前状态

本 review 覆盖当前工作区从 DASSP dense-λ 原型到 A0/A1/A3/A5/A6/A7/A9 尝试的代码和测试文档：

- 核心实现：
  - `source/source_lcao/module_deltaspin/dassp_loop.cpp`、`dassp_solver.h`、
    `spin_constrain.h`：dense-λ 固定-H 约束求解、warm start、Jacobian cache、
    `qres` 诊断；
  - `source/source_esolver/esolver_ks_lcao.cpp`：DASSP 路径接入、联合诊断；
  - `source/source_estate/module_charge/chgmixing.cpp`、`charge_mixing.h`：
    env-gated DASSP 外层混合原型（damped/Pulay/periodic/split/lowrank、
    Kerker、safeguard、fallback）；
  - `tests/17_DS_DFTU` 输入及 `/tmp` 对比运行结果。
- 关键文档：
  - `2026-12-18-dassp-vs-bfgs-comparative-testing.md`；
  - `2026-12-18-dassp-outer-mixing-convergence-problem.md`；
  - `2026-12-18-dassp-outer-mixing-algorithm-candidates.md`；
  - `2026-12-18-dassp-a0-a1-outer-mixing-implementation.md`；
  - `2026-12-18-dassp-outer-algorithms-a2-a9-attempts.md`；
  - `deltap-development-log.md`（S6.150–S6.157）。

### 1.1 已确认的正面结果

1. **dense-λ 约束内层正确性**：标准 27/28/26 的标准算例中 DASSP `qres` 基本
   全外步 `< 1e-4`，最终 Mi 与目标一致；ETOT 与 BFGS/参考差异在良态情形
   `~1e-4 eV` 量级（27_Z OMP1 最佳配置 `-6777.701053 eV`）。
2. **加速有效**：warm start + 跨外层 Jacobian cache 将 27_Z 的 dense Newton
   从平均 ~7 步/外步降到 ~1–2 步；OMP=4 标准算例端到端墙钟与 BFGS 持平，
   ELPA 次数降到 BFGS 的 ~0.22–0.28×。
3. **A1/A3/A5 外层 Pulay 有效**：自定义 `Pulay alpha=0.2 ndim=16` 在 27_Z
   OMP=1（Kerker=0、safeguard=0）60 个外步达到 `drho=7.81e-7<1e-6` 且
   `qres<1e-4`，首次实现联合 `density+constraint` 收敛；28/26 的 drho 从
   `3.97e-3/2.65e-4` 分别降到约 `1e-5` 平台。
4. **A9 门控/回退**：forced fallback（28_XY iter=40）可切回 legacy
   `mix_rho`；联合收敛门控加入（`drho<scf_thr` 但 `qres>=sc_thr` 时保持
   未收敛）。
5. **重要事实修正**：默认 DASSP 并未真正跳过 `mix_rho`；`chgmixing_ks_lcao`
   的 skip 只做初始化/restart/DMR 分配，实际外层仍执行 `ESolver_KS::iter_finish`
   中的 `Charge_Mixing::mix_rho`（四分量，默认 `mixing_beta_mag=1.6`）。
   `off` 直接固定点和无预条件 damped 在 27_Z 均发散（ETOT -2979/-6606 eV），
   说明默认混合器虽非约束感知但必要。

### 1.2 负结果/未解决项

1. **28_XY / 26_XYZ 仍不收敛**：即使 A1/A3/A5 将其 drho 降到 `~1e-5`，
   100/200 步仍高于 `scf_thr=1e-6`；OMP=4/1 路径有差异，存在数值平台。
2. **约束感知混合（A2）未形成可用实现**：
   - `MAG_MIX=0`/charge-only 在 27_Z 产生错误 ETOT（`-6777.860729 eV`）和
     drho `5e-3`；
   - 当前实空间 rho 混合与 DMR/DMK 约束状态不同步：DASSP 内层/HSolver
     更新 DM、DMR，而外层混的是 rho，未做约束投影/一致性同步；
   - `mixing_dmr` 在 DASSP 下未初始化（`chgmixing_ks_lcao` 被跳过），
     不能直接打开旧 DMR mixing。
3. **A6 low-rank 原型失败**：`lowrank ndim=4 REG=1e-6` 三算例
   drho ~`7e-5–8e-5`，不如完整 Pulay；真正的 dense χ₀/J → 外层切向预条件
   需要 `R_xλ` 或 Schur 补映射，未实现。
4. **A7 split_pulay 原型失败**：实空间电荷/磁残差分块外推使 27/28/26 drho
   退化到 `2e-3–4e-3`；严格 Gonze 势残差分解需要 DMR/势表示重构。
5. **A8 仅有联合门控/可行性分析**：完整耦合 `(ρ,λ)` KKT/拟牛顿需要暴露
   外层密度-乘子灵敏度 `R_xλ/R_xx`，当前 DASSP 内层只暴露固定-H `Q(λ)/J_λλ`，
   未形成可验证原型。
6. **A9 自动平台检测未验证**：forced fallback 可用，但自动 plateau 窗口在
   28_XY 未触发（阈值过严/波动大），需要重新设计检测器。
7. **测试工程化不足**：
   - 新增 A0/A1/A3/A5/A6/A7/A9 目前主要靠 `/tmp` 手工实验，环境变量多，
     未 INPUT 化；
   - 没有新增仓库级单元测试/CI 回归；
   - `tools/dassp_solver_test` 在本轮代码改动后未重跑；
   - OMP=1 正确性/OMP=4 效率的协议尚未固化成脚本；
   - 默认 Broyden、Pulay 原路径与新增 env 模式的回归边界需显式测试；
   - 当前工作区未提交修改很大（17 个源文件、约 5k+ 行 diff + 多个未跟踪
     文档），需要尽快 checkpoint/拆分，避免后续调试不可回溯。
8. **文档不一致**：
   - `约束DFT外层SCF收敛算法综述.md` 仍写“nspin=4 时外层跳过电荷混合器”，
     与当前代码事实不符；需在综述中加 erratum 或修订；
   - 问题说明/候选列表前部仍有“无外层混合直接固定点”的旧表述，虽有末尾
     更正章节，但容易被单独引用时误读，需统一修订。

## 2. 当前关键实测摘要

### 2.1 标准算例（OMP=4，scf_nmax=100，scf_thr=1e-6）

| 算例/配置 | wall/s | ETOT/eV | drho last/min | qres max | density/constraint ok | conv |
|---|---:|---:|---:|---:|---|---|
| 27_Z 默认 DASSP | 27.25 | -6777.701046 | 2.95e-4 / 9.6e-5 | 9.54e-5 | 0/100, 100/100 | no |
| 27_Z Pulay a0.2 n16 OMP1 Kerker0 sg0 | 31.08 | -6777.701053 | 7.81e-7 | 9.65e-5 | 60/60, 60/60 | **yes** |
| 27_Z Pulay a0.2 n16 OMP4 Kerker1 sg1 | 26.75 | -6777.701030 | 1.60e-5 / 1.31e-6 | 9.94e-5 | 0/100, 100/100 | no |
| 28_XY 默认 DASSP | 28.06 | -6777.698475 | 3.97e-3 | 9.97e-5 | 0/99, 99/99 | no |
| 28_XY Pulay a0.2 n16 Kerker1 | 27.94 | -6777.701021 | 1.91e-5 / 9.36e-6 | 9.97e-5 | 0/100, 100/100 | no |
| 26_XYZ 默认 DASSP | 29.49 | -6777.701377 | 2.65e-4 | 9.70e-5 | 0/99, 98/99 | no |
| 26_XYZ Pulay a0.2 n16 Kerker1 | 29.09 | -6777.701376 | 6.80e-5 / 1.09e-5 | 9.94e-5 | 0/100, 100/100 | no |

### 2.2 负结果/对照

- `off` 27_Z：ETOT `-2979.40 eV`，drho `2.12`，发散；无外层混合不可行。
- `damped alpha=0.4` 27_Z：ETOT `-6606.39 eV`，drho `0.438`；无 Kerker/历史
  的线性阻尼不够稳定。
- `MAG_MIX=0`（A2）：27_Z ETOT `-6777.860729 eV`，drho `5.03e-3`。
- `split_pulay`（A7）：27/28/26 drho `2.4e-3–3.7e-3`。
- `lowrank ndim4`（A6）：27/28/26 drho `7.2e-5–7.9e-5`。
- `periodic_pulay`、`forced fallback` 已跑通，但自动平台检测尚未覆盖。

## 3. 下一阶段开发计划

目标：在保持默认路径稳定的前提下，将“外层混合原型”推进到
**28/26 也能联合收敛、约束感知混合、可回归、可配置**的工程状态；完整 A8
作为研究支线单独推进。

### Phase 0：Checkpoint、文档修订与测试底座（1–2 天）
1. 对当前工作区做 checkpoint/提交拆分（用户确认后执行），至少区分：
   - DASSP dense-λ 核心；
   - A0/A1/A3/A5 外层混合实验；
   - A6/A7/A9 原型；
   - 文档。
2. 修正文档事实错误：
   - `约束DFT外层SCF收敛算法综述.md` 补充 erratum：默认 DASSP 仍走
     `mix_rho`，skip 只影响初始化/restart/DMR 分配；
   - 统一问题说明/候选列表中“无外层混合”旧段落。
3. 测试底座：
   - 新增可复现脚本（固定 OMP=4 效率、OMP=1 正确性、解析 `[dassp-outer]`）；
   - 重跑 `tools/dassp_solver_test`、构建回归；
   - 为自定义混合器增加最小单元/集成测试（off/damped/Pulay/Kerker/
     safeguard/fallback/联合门控）；
   - 把联合门控的 `qres` 失败场景做成可控回归测试（mock/小体系）。

### Phase 1：诊断 28/26 平台根因（3–5 天）
1. 在 DASSP 外层增加诊断，记录每个外步：
   - 混合输入 rho 的局部磁矩/约束投影量 vs DASSP 约束输出 DM/DMR 的量；
   - DMR/DMK 与 `chr.rho` 的一致性残差；
   - charge/magnetic 分通道 drho、Kerker 前后残差、λ 轨迹；
   - qres 与 drho 相位关系（是否约束投影每步重新污染 rho）。
2. 验证两个假设：
   - 假设 H1：外层混合 rho（尤其四分量磁化）破坏 DASSP 约束，输出每步
     被重新投影导致 drho 平台；
   - 假设 H2：28/26 的密度残差受近零模/磁性软模主导，需要电荷 Kerker
     之外的磁性切向预条件（而非单纯混合器）。
3. 产出：28/26 平台根因结论 + 可复现的诊断对照（不同 target/kmesh/smearing）。

### Phase 2：约束感知外层混合（A2，1 周）
1. 在 `ESolver_KS_LCAO` 建立一致的外层状态：
   - 明确外层变量是 `rho`、DMR 还是 DMK；
   - DASSP 每个外步输出的 constrained DM/DMR 与外层 mixed rho 同步；
   - 实现“混合 → 投影/约束恢复 → 下一轮 H”的顺序。
2. 实现至少一个可用的约束感知策略：
   - 投影 Broyden/Pulay：只混约束切向分量，法向由 DASSP/λ 投影；
   - 或 DMR-based mixing（打开 `mixing_dmr` 的 DASSP 初始化，增加约束恢复）；
   - 保留 charge-only/mag 变体作为消融。
3. 验收：27/28/26 至少两个达到 `drho<scf_thr` 且 `qres<sc_thr`；失败时
   输出可诊断的失败分类。

### Phase 3：响应预条件与耦合加速（A5/A6/A8，2–3 周，可并行）
1. **A5/A6**：
   - 暴露 DASSP dense `∂Q/∂λ`/J cache 和 tilde 响应信息到外层状态；
   - 实现低秩/块对角切向预条件；先用 28/26 平台验证；
   - 若响应映射不可行，形成明确的接口/数据结构设计方案，不用伪变量替代。
2. **A8**：
   - 设计并原型实现 `(ρ,λ)` 耦合 KKT 残差与 Schur 补；
   - 先在小体系/2×2 toy+一帧真实 Fe2 上验证，再接入生产路径；
   - 与 A1/A2 做 converged-to-converged 对照。

### Phase 4：残差分解、鲁棒性与工程化（A7/A9，2 周）
1. A7：在 DMR/势表示下重新推导 Gonze 式约束法向+正交残差，替代当前失败
   的 split_pulay 原型；先在固定密度/简化模型验证，再上 28/26。
2. A9：
   - 重新设计平台/振荡检测（滑窗斜率/周期/能量联合），验证自动 fallback；
   - 完善多解/分支诊断与回退（DASSP→damped→legacy BFGS）；
   - 把稳定模式 INPUT 化，减少 env 依赖。
3. 性能：保留 warm-start/J cache；评估解析 χ₀/trust-region 降低 small-gap
   qres 瞬态失败；记录 OMP=1/4 方差。

### 总体验收标准
- 构建通过，默认路径不回归；
- 至少一个非 trivial 标准算例（27_Z 已达成，目标 28/26 至少一个）在
  `drho<scf_thr` 且 `qres<sc_thr` 下联合收敛；
- 与 legacy BFGS 在同一可收敛控制组上比较到收敛的总 wall/迭代数/ELPA/
  dense diag 和 ETOT/Mi 正确性；
- 负结果、失败分支、线程方差、未实现/受限方案均有可复现实验与文档记录。
