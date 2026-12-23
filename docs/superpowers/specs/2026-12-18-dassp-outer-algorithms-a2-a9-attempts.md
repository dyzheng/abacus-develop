# 2026-12-18 DASSP 外层收敛算法 A2–A9 尝试与测试记录

## Test plan
1. 在 A0/A1 基础上完成：
   - A3：外层混合的 adaptive damping / safeguard / Pulay restart 机制；
   - A5：DASSP 外层自定义 Pulay 加入电荷 Kerker 预条件及开关；
   - A2：约束感知/charge-only（保留磁性输出、只混电荷）变体测试；
   - A6：低秩/受限历史外推原型；
   - A7：电荷/磁性残差分块（Gonze 式残差分解的简化原型）；
   - A9：平台/振荡输入下的 fallback 开关与联合收敛门控。
2. 对 A8 给出基于现有代码数据流的可行性分析（完整耦合 `(ρ,λ)` KKT 需要
   `R_xλ`，当前 DASSP 内层未暴露该量；已实现其联合接受门控部分）。
3. 所有测试保持默认（env 未设置）路径不变；标准测试使用 27/28/26，
   OMP=4 做探索，OMP=1 做确定性复核。

## Test setup
- binary: `/root/abacus-develop/build_fix_cpu/abacus_basic_para`；
- inputs: `tests/17_DS_DFTU/{27_LCAO_DS_S4_Z,28_LCAO_DS_S4_XY,26_LCAO_DS_S4_XYZ}`，
  `sc_lambda_strategy=dassp`，`scf_nmax=100`，`scf_thr=1e-6`；
- 新增/主要环境变量：
  - `ABA_DASSP_OUTER_MIX=off|damped|pulay|periodic_pulay|split_pulay|lowrank`
  - `ABA_DASSP_OUTER_ALPHA` / `ALPHA_MAG` / `MAG_MIX` / `NDIM` / `PERIOD`
  - `ABA_DASSP_OUTER_KERKER=0|1`（默认自定义模式下开启 Kerker，显式 0 关闭）
  - `ABA_DASSP_OUTER_SAFEGUARD=0|1`、`ABA_DASSP_OUTER_RESTART_RATIO`（默认4）
  - `ABA_DASSP_OUTER_REG`（lowrank 默认 1e-6，其他默认 1e-10）
  - `ABA_DASSP_OUTER_FALLBACK` / `ABA_DASSP_OUTER_FALLBACK_ITER`
- 代码改动：
  - `chgmixing.cpp`：新增 Kerker 调用、A3 safeguard/restart、split_pulay、
    lowrank、fallback 和联合收敛门控；
  - `charge_mixing.h`：公开 `precondition_rho_real` 包装（不改变原混合器）；
  - `spin_constrain.h`、`dassp_loop.cpp`、`esolver_ks_lcao.cpp`：A0 诊断与
    最新 `qres` 状态。

## Results

### A3/A5：Kerker + safeguard（27/28/26，OMP=4，100 步）
配置：`Pulay alpha=0.2 ndim=16`，Kerker 1/0，safeguard 开启（ratio=4）。

| 算例 | Kerker | wall/s | ETOT/eV | drho min | drho last | qres max | constraint ok | converged |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| 27_Z | 1 | 26.75 | -6777.701030 | 1.31e-6 | 1.60e-5 | 9.94e-5 | 100/100 | no |
| 27_Z | 0 | 27.22 | -6777.701030 | 9.40e-6 | 1.37e-5 | 9.87e-5 | 100/100 | no |
| 28_XY | 1 | 27.94 | -6777.701021 | 9.36e-6 | 1.91e-5 | 9.97e-5 | 100/100 | no |
| 26_XYZ | 1 | 29.09 | -6777.701376 | 1.09e-5 | 6.80e-5 | 9.94e-5 | 100/100 | no |

- **27_Z 确定性 OMP=1 最佳配置**（`Pulay alpha=0.2 ndim=16 Kerker=0 safeguard=0`）：
  60 外步收敛，wall 31.08 s，ETOT `-6777.701053 eV`，drho last `7.81e-7`，
  qres max `9.65e-5`，constraint/density 均收敛；ETOT 与本机 BFGS 差约 `1.3e-4 eV`。
- 同一 Kerker=1/safeguard=1 配置 OMP=1 在 100 步内未收敛（drho last 5.15e-6）；
  说明 Kerker 对 27_Z 不是单调改善，且 OMP 线程会改变未收敛路径。
- safeguard 早期曾因 1.5× 增长阈值频繁清空 Pulay history（27 出现 9 次 restart），
  改为默认 `RESTART_RATIO=4` 并保留轻度增长历史后，27/28/26 的 restart 降到 0–1 次；
  但 safeguard 自动缩放仍会改变部分路径，需后续标定。
- 28_XY/26_XYZ 在 100 步内 drho 最低到 `~9e-6–1e-5`，仍高于 `1e-6`，
  200 步扩展也未跨过阈值（见前轮记录）。

### A2：charge-only/磁通道不混合（27_Z）
配置：`Pulay alpha=0.2 ndim=16 Kerker=1 safeguard=0 MAG_MIX=0`。

| 算例 | wall/s | ETOT/eV | drho min | drho last | qres max | constraint ok | converged |
|---|---:|---:|---:|---:|---:|---:|---|
| 27_Z | ~27 | -6777.860729 | 2.38e-3 | 5.03e-3 | 9.60e-5 | 100/100 | no |

- 仅混合电荷、保持磁性输出不混，ETOT 明显偏离且 drho 变差（`5e-3` 量级）。
- 结论：不能用简单“关闭磁密度混合”代替约束切空间投影；需要 DASSP 的
  DMR/约束法向投影（当前 `chgmixing_ks_lcao` 跳过导致 `mixing_dmr` 初始化缺失，
  需新增 DMR 混合与投影数据流，尚不能视作已验证方案）。

### A6：lowrank（受限历史 + 强正则化）原型
配置：`MODE=lowrank alpha=0.2 ndim=4 Kerker=1 safeguard=0 REG=1e-6`，OMP=4。

| 算例 | wall/s | ETOT/eV | drho min | drho last | qres max | constraint ok | converged |
|---|---:|---:|---:|---:|---:|---:|---|
| 27_Z | 26.58 | -6777.701032 | 9.91e-6 | 7.45e-5 | 9.91e-5 | 100/100 | no |
| 28_XY | 27.91 | -6777.701028 | 1.96e-5 | 7.16e-5 | 9.73e-5 | 100/100 | no |
| 26_XYZ | 28.80 | -6777.701368 | 1.20e-5 | 7.89e-5 | 9.93e-5 | 100/100 | no |

- 低秩/强正则化历史不如完整 Pulay ndim=16，三例均停在 `1e-5–8e-5`；
  当前只验证了“低秩外推”原型的负面影响。
- 真正 A6 需要把 DASSP dense `∂Q/∂λ`（`dassp_dense_J_cache_`）映射为密度/自旋
  残差的切向预条件，即显式构造 `R_xλ`/Schur 补；当前数据流没有该映射，未实现。

### A7：split_pulay（电荷/磁残差分块 Pulay 原型）
配置：`MODE=split_pulay alpha=0.2 ndim=16 Kerker=1 safeguard=0`，OMP=4。

| 算例 | wall/s | ETOT/eV | drho min | drho last | qres max | constraint ok | converged |
|---|---:|---:|---:|---:|---:|---:|---|
| 27_Z | 29.16 | -6777.701097 | 2.09e-3 | 3.66e-3 | 9.96e-5 | 100/100 | no |
| 28_XY | 29.88 | -6777.701444 | 1.32e-3 | 2.39e-3 | 9.86e-5 | 100/100 | no |
| 26_XYZ | 30.76 | -6777.700870 | 2.26e-3 | 3.20e-3 | 9.92e-5 | 100/100 | no |

- 把电荷和磁残差独立求解 Pulay 系数导致 drho 退化到 `2e-3–4e-3`；说明
  在实空间 rho 上直接分块外推不能替代约束流形上的正交分解/Gonze 势残差。
- 该原型保留了 A7 的“残差分解”思想，但 Gonze 式严格分解仍需在 DMR/势表示
  实现（当前未完成），结果为负性验证。

### A9：fallback/联合门控
- 已实现环境变量控制的 forced fallback：28_XY 在 iter=40 成功切换到 legacy
  `mix_rho`，日志打印 `[dassp-mix] forced fallback to default...`，之后仍正常
  运行/输出 ETOT（`-6777.701037 eV`），证明切换机制可用。
- 自动 platform/plateau fallback（drho 窗口 min/max<2）在 28 未触发（窗口波动
  超过阈值），需要后续按滑窗斜率/周期检测重新标定，不能宣称自动诊断已足够。
- 联合收敛门控已加入 `chgmixing_ks`：DASSP nspin=4 时若 `drho<scf_thr` 但
  `qres>=sc_thr`，强制不置 `conv_esolver` 并打印
  `[dassp-outer] density_ok=1 constraint_ok=0 -> hold SCF`。

### A8：耦合 `(ρ,λ)` KKT/拟牛顿可行性
- 已在 A0/A9 中实现联合 `drho/qres` 接受门控与诊断，但完整耦合 KKT 拟牛顿
  未能进入本轮实现：
  - 当前 DASSP 内层返回固定-H 的 `Q(λ)`/最终 λ/局部 `J_λλ`，
    外层混合器只接收实空间 `rho`，没有 `R_xλ=∂Q/∂x` 或 `R_xx`；
  - 要构造 Schur 补 `S=R_xx - R_xλ R_λλ^{-1} R_λx` 需要暴露 DASSP 的
    tilde `D/Linv/W` 到外层变量或新增 coupled outer state；这是后续较大改造。
- 现有可验证的替代尝试是 A6/A3 的密度侧预条件，已记录其结果，不能冒充完整
  KKT 验证。

## Analysis
1. A3/A5 中加入的 Kerker/safeguard 表明：混合器对标准算例的帮助/伤害强烈依赖
   体系与线程路径；27_Z 可确定收敛（OMP=1，关闭 Kerker），28/26 仍在约
   `1e-5` 平台。
2. A2/A7 负结果表明：**仅对实空间 rho 做磁通道屏蔽或分块外推不能替代约束
   切空间投影**；需要真正的 DMR/约束法向数据流，这也解释了此前“约束内层
   qres 全达标但外层 drho 平台”的机制。
3. A6 低秩原型需完整的 `χ₀/J` 到外层密度残差映射，当前只验证了历史受限
   版本效果更差；A8 完整 KKT 仍需架构扩展。
4. A9 联合门控和 forced fallback 已可用，避免假收敛与提供应急回退；自动
   plateau 检测阈值待标定。

## Next steps
1. 实现 A2 的 DMR/约束切空间数据流：在 `ESolver_KS_LCAO` 中建立
   rho↔DMR/DMK 的一致混合和混合后 DASSP 投影；优先解决 28/26 平台。
2. 将 DASSP dense `J`/响应导出为外层切向预条件（A6 真正版本），或实现
   coupled `(rho,λ)` KKT/Schur 原型（A8）。
3. 重新标定 A9 平台/振荡检测（滑窗斜率/周期、重启策略），并把稳定的外层模式
   INPUT 化、补 `tests/17_DS_DFTU` 联合收敛测试。
4. 继续以 OMP=1 为正确性黄金回归、OMP=4 为效率基准，记录收敛轨迹与方差。
