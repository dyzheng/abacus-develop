# Fe₂ 体系新 ensemble 与旧 DeltaSpin（两层 BFGS）精度/效率对比分析

日期：2026-12-23
数据来源：当前已拉取的 `dassp` 分支、PR #20 归档，以及本机 Linux 重算和
`docs/superpowers/archive/dassp_convergence_2026-12-18/` 归档日志。

## 1. 对比对象与适用性说明

- **旧方法（DeltaSpin 两层循环）**：`sc_lambda_strategy=bfgs`，外层 SCF 密度
  混合 + 内层 modified Polak–Ribiere/BFGS λ 优化；每次 λ 试做完整 KS/ELPA
  求解。
- **新方法（ensemble 单环）**：`ABA_ENSEMBLE=1` 且
  `ABA_DASSP_OUTER_MIX=off`；每步谱分裂 + 变量占据 + 重建 H(D) + 约束投影
  Y/Λ；当前实现仅支持 **LCAO nspin=4**，不适用于 PW/nspin=2。

已找到旧 DeltaSpin 可收敛的 Fe₂ 体系：

| 体系 | 路径 | 关键设置 | 状态 |
|---|---|---|---|
| PW Fe₂ S2 Z | `tests/17_DS_DFTU/12_PW_DS_S2_Z`（kpar=1） | z ±2.0 | CONVERGED，13 SCF，~7.0 s，ETOT -6369.199483 eV，Mi ±2.0000 |
| PW Fe₂ S2 Z | `tests/constraint_s5_parity/fe2_bcc_ds`（kpar=1） | z ±3.8 | CONVERGED，13 SCF，~7.4 s，ETOT -6369.985259 eV，Mi ±3.8001 |
| LCAO Fe₂ S2 Z | `tests/17_DS_DFTU/24_LCAO_DS_S2_Z` | ecut=100，z ±2 | CONVERGED，~27.7 s OMP4，ETOT -6773.088079 eV，Mi ±2.0000 |
| **LCAO Fe₂ S4 Z** | 27_Z 结构，`ecutwfc=100`，Broyden β=0.2 | z ±2.0 | **CONVERGED，27 SCF，32.8 s OMP4，ETOT -6773.088078 eV，Mi ±2.0000** |

其中只有 **LCAO Fe₂ S4 Z** 同时适配新 ensemble 的 LCAO nspin4 路径，因此它
是最接近“同体系新旧对比”的旧可收敛基准。`24_LCAO_DS_S2_Z`、PW S2 示例证明
旧方法在简单 Fe₂ 上可收敛，但新 ensemble 当前不支持 nspin2/PW。

## 2. 精度对比

### 2.1 新 ensemble 在标准 LCAO S4 ecut20 Fe₂ 的完整精度

标准 `27_Z/28_XY/26_XYZ`（ecutwfc=20，scf_thr=1e-6，OMP=1，genelpa）：

| 算例 | 新 ensemble ETOT/eV | 目标/最终 Mi 误差 | dense/KKS 指标 | 独立回填 |
|---|---:|---|---|---|
| 28_XY | -6777.70103110 | 磁矩误差 5.60e-7 μB | drho 8.10e-8，qres 5.60e-7 μB，KKT 9.83e-7 Ry，split 3.24e-7 | 密度差 3.39e-5，磁矩差 1.73e-5 μB |
| 26_XYZ | -6777.70137120 | 磁矩误差 9.38e-7 μB | drho 2.27e-7，KKT 9.02e-7，split 4.75e-7 | 密度差 1.51e-5，磁矩差 2.07e-6 μB |
| 27_Z | -6777.70103111 | 磁矩误差 5.56e-7 μB | drho 8.09e-8，KKT 9.84e-7，split 3.24e-7 | 密度差 3.39e-5，磁矩差 1.73e-5 μB |

新 ensemble 还满足电子数误差、DMK/DMR 往返与 DMK-DMR 磁矩差检查；这是旧
BFGS 未提供的验证维度（旧方法通常只检查 drho、qres/Mi 与能量）。

### 2.2 旧 DeltaSpin 在标准 ecut20 Fe₂ 的精度（未收敛帧）

旧 BFGS 在 `scf_thr=1e-6`、100 步预算下未达到密度收敛：

| 算例 | 旧 BFGS ETOT/eV | 最终 Mi 误差/状态 | 与新 ensemble ETOT 差 |
|---|---:|---|---:|
| 28_XY | -6777.701025 | 未收敛，drho last 2.53e-4 | 5.8e-6 eV |
| 26_XYZ | -6777.701376 | 未收敛，drho last 3.46e-4 | 4.5e-6 eV |
| 27_Z | -6777.700924 | 未收敛，drho last 8.19e-4 | 1.07e-4 eV |

这些 ETOT 差与非收敛外层密度路径/参考散度同量级，不能据此判断两算法精度
高低；旧方法没有 KKT/分裂/回填检查，因此即使末步 ETOT/Mi 看起来接近，也
不能证明它处于同一物理驻点。

### 2.3 同一 LCAO S4 Fe₂ ecut100 的正确性/收敛性

| 方法 | 状态/步数 | ETOT/eV | 最终 mi | 残差/精度 |
|---|---|---|---|---|
| 旧 BFGS（Broyden β=0.2） | **CONVERGED / 27 SCF** | -6773.088078 | z ±1.99997 | drho<1e-6（原判据）；无 KKT/split/refill |
| 新 ensemble（β=1，τ=.45，cap=.32，axis+Anderson22） | **300 s 超时未收敛 / 85 split updates** | — | m≈±1.996 | `q_mi≈4.5e-3`，`kkt≈1.1e-2`，`split≈6.8e-3` |

结论：在旧 BFGS 可收敛的 ecut100 Fe₂ 上，新 ensemble 目前未收敛；因此不能
宣称新算法在精度/收敛性上已经全面优于旧方法。该结果为后续 ensemble 参数/
初始化/全局化调优提供了关键失败对照。

### 2.4 旧可收敛 PW/LCAO S2 Fe₂ 的精度

| 体系 | ETOT/eV | 最终 Mi | 备注 |
|---|---:|---|---|
| PW `12_PW_DS_S2_Z` | -6369.199483 | ±2.0000 | 13 SCF，7.0 s，旧 BFGS |
| PW `fe2_bcc_ds` | -6369.985259 | ±3.8001 | 13 SCF，7.4 s，旧 BFGS |
| LCAO `24_LCAO_DS_S2_Z` | -6773.088079 | ±2.0000 | 28 s OMP4；其 `result.ref` 与本次 ETOT 存在旧基线差异，需单独核对 |

新 ensemble 不可直接运行 nspin2/PW，故上述只能作为旧方法可收敛性的基准确认，
不能作为同体系新旧精度差。

## 3. 迭代步数对比

| 算例/配置 | 旧 DeltaSpin 两层 BFGS | 新 ensemble |
|---|---|---|
| LCAO S4 ecut20 28_XY | 100 SCF 未收敛；内层 λ 256 步/ELPA 1656 | **112 split updates，114 ABACUS calls，完整收敛** |
| LCAO S4 ecut20 26_XYZ | 100 SCF 未收敛；内层 λ 272 步/ELPA 1784 | **125 split updates，127 calls，完整收敛** |
| LCAO S4 ecut20 27_Z | 100 SCF 未收敛；内层 λ 227 步/ELPA 1424 | **112 split updates，114 calls，完整收敛** |
| LCAO S4 ecut100 27_Z | **27 SCF，CONVERGED** | **85 split updates/300s 超时未收敛** |
| PW Fe₂ S2 `12` | 13 SCF，CONVERGED | 不适用（ensemble 仅 LCAO nspin4） |
| LCAO Fe₂ S2 `24` | 50 内收敛（~27.7 s） | 不适用（nspin2） |

补充：标准 ecut20 的旧 BFGS 在放宽到 `scf_thr=1e-4` 时，28_XY/26_XYZ
分别 18/17 SCF 即可收敛；这说明“旧 BFGS 标准下不收敛”依赖阈值与输入设置。
新 ensemble 内部停止判据固定要求 `drho<1e-6`、KKT/split 等更严格条件，不能
直接在步数上与 1e-4 的旧运行比较。

## 4. 总计算时间/成本对比

### 4.1 同机 Linux OMP=1，genelpa（ecut20 标准 Fe₂）

| 算例 | 旧 BFGS（100 步未收敛） | 新 ensemble（完整收敛） |
|---|---:|---:|
| 28_XY | 51.68 s | **53.99 s** |
| 26_XYZ | 52.90 s | **60.39 s** |
| 27_Z | 50.79 s | **53.63 s** |

- 新 ensemble 完整收敛时间仅比旧 BFGS“失败的 100 步预算”多约
  `0.7–7.5 s`；旧方法要到收敛还需额外外层/内层工作（未知/未测）。
- 新 ensemble 本机成本分解（28/26/27）：`updateHk` 27.89/30.92/28.00 s、
  `dm2rho` 18.58/20.71/18.57 s、`diag_hegvd` 0.71/0.79/0.67 s；成本主要由
  每步重建 H(D) 与 dm2rho 构成，无 BFGS 内层 ELPA 爆炸。
- OMP=4 下旧 BFGS 100 步约 26.7/28.0/28.3 s，但未收敛；新 ensemble 当前
  单进程/单线程实验，尚无同等 OMP4 端到端数据，不能直接比较多线程吞吐。

### 4.2 同体系 ecut100 Fe₂（旧 BFGS 可收敛）

| 方法 | wall | 计算成本/步数 | 结果 |
|---|---:|---|---|
| 旧 BFGS | 32.8 s（OMP4） | 27 SCF，含内层 BFGS/ELPA | CONVERGED |
| 新 ensemble | >300 s（OMP1） | 85 split updates 后超时 | 未收敛；平台 q_mi~4.5e-3 |

### 4.3 旧可收敛 PW/LCAO S2 的时间

- PW `12_PW_DS_S2_Z`：13 SCF，~7.0 s；`fe2_bcc_ds`：13 SCF，~7.4 s；
- LCAO `24_LCAO_DS_S2_Z`：~27.7 s（OMP4）；
- 这些体系的成本明显低于 LCAO S4 ecut20/split 112 步的 ensemble（54–60 s），
  但体系/自旋通道/约束类型不同（S2/PW vs S4/LCAO），不能直接当作同算法
  同体系加速比。

## 5. 综合结论

1. **新 ensemble 的正向证据**：在 ecut20 LCAO S4 Fe₂（27/28/26）上，新方法
   112/125/112 步完整收敛，满足比旧 BFGS 更完整的 KKT/分裂/回填检查；本机
   OMP1 总时间约 54–60 s，与旧 BFGS 失败的 100 步预算同量级但真正收敛。
2. **同体系旧可收敛基准暴露新方法边界**：在 ecut100 LCAO S4 Fe₂ 上旧 BFGS
   27 步/32.8 s 收敛且 Mi±2，新 ensemble 300 s/85 步仍未收敛；说明新方法
   尚未跨 ecut/输入稳健，需继续调试参数/初始化/全局化。
3. **精度标准不对等**：旧 BFGS 通常只报告 drho/Mi/ETOT；新 ensemble 必须同时
   报告驻点、分裂、电子数、DMK/DMR、独立回填。新方法的“精度优势”应表述为
   **可验证的约束/驻点一致性更强**，而不是仅 ETOT 小数位更多；两者 ETOT 差
   在 `10^-5–10^-4 eV` 量级，多数与未收敛路径/参考散度同级。
4. **效率结论必须带条件**：ecut20 标准 112/125 步与旧 BFGS 100 步失败预算
   比较不能推出普适加速；ecut100 旧 BFGS 反而明显更快且收敛。旧 BFGS 在
   简单 PW/LCAO S2 Fe₂ 上也很快；新 ensemble 的适用范围目前仍是 LCAO nspin4
   特定 fixture，需要按输入/参数/线程/求解器分别报告。

## 6. 后续建议

1. 对 ecut100 LCAO S4 Fe2 复现新 ensemble 失败，比较 β/τ/cap、ENS_INIT_H、
   ENS_AXIS、Anderson 深度、DFT+U/occupation，定位是参数不足还是算法假设
   （如 target/occupation/projection）不适用；
2. 在同一 ecut100 输入上增加旧 BFGS 的 OMP1/同线程计时和 KKT/回填检查，
   建立严格同环境对照；
3. 对旧可收敛的 PW S2 Fe2 与 LCAO S2 Fe2，若要测试新 ensemble，需要将
   ensemble 扩展到 nspin2/PW 或明确其不适用范围；
4. 所有后续对比继续使用“收敛判据 + 线程 + 求解器 + ETOT/Mi/KKT/回填”完整
   报告，避免只用固定预算 wall 或单独 ETOT 差值下结论。
