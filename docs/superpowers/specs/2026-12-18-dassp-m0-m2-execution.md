# 2026-12-18 DASSP M0–M2 执行记录：诊断、控制组、内层全局化与分支原型

## Test plan
1. M0：E1 残差分量/DMR-rho/双约束诊断；E3 OMP/OpenBLAS 非确定性隔离；
   E4 27_Z 收敛点重启探针；测试脚本与 standalone 单测。
2. M1：E2 可达收敛控制组（放宽 `scf_thr` 验证 BFGS/DASSP 同点收敛）；
   内层 dense-λ Levenberg fallback；三信号平台检测与自动 fallback。
3. M2：根据 E1 结果走分支 A（变量/DMR-rho 不一致），实现 DMK-space Pulay
   原型；正规 Periodic Pulay 重试（线性步不入历史）。

## Test setup
- 构建：`cmake --build build_fix_cpu --target abacus_basic_para -j 16`，均 BUILD_OK。
- 标准算例：`tests/17_DS_DFTU/{27,28,26}`，`sc_lambda_strategy=dassp`。
- OMP=1 正确性 / OMP=4 效率；日志标记 `[dassp-outer]`、`[dassp-resid]`、
  `[dassp-mmix]`、`[dassp-dmk]`、`[dassp-dense]`。
- 新脚本：`tools/dassp_outer_diag.py`（解析日志输出 CSV）。

## Results

### M0.1 checkpoint 摘要
- 当前工作区 17 个已修改源文件、约 5.6k 行 diff，150 行 `git status`；已保存
  `/tmp/m0_checkpoint_status.txt` 与 `/tmp/m0_checkpoint_diffstat.txt`，未执行
  commit（遵守用户未明确要求提交）。默认路径未改变。

### M0.2 E1 残差分解（OMP=4，100 步）
新增 `[dassp-resid]` 输出逐 spin 分量 drho、`dmr_rho`（mixed input rho 与
当前 DMK→DMR→dm2rho 的差）、`qres`、`mi_err_max`、density/constraint 双指标。

| 算例/配置 | drho last20 中位 | charge 中位 | mx/my/mz 中位 | dmr_rho 中位 | qres 中位 | mi_err_max 中位 |
|---|---:|---:|---|---:|---:|---:|
| 27 默认 DASSP | 4.57e-4 | 5.95e-5 | 1.60e-4 / 1.34e-4 / 5.13e-5 | **4.74e-4** | 1.42e-6 | 1.42e-6 |
| 28 默认 DASSP | 1.26e-3 | 3.11e-4 | 2.92e-4 / 3.19e-4 / 3.65e-4 | **1.65e-3** | 2.69e-5 | 2.69e-5 |
| 28 Pulay+Kerker1 | 1.55e-5 | 2.64e-6 | 6.14e-6 / 4.14e-6 / 2.76e-6 | **1.56e-5** | 1.69e-5 | 1.69e-5 |

- 结论：`drho` 与 `dmr_rho` 几乎同量级（28 默认 1.26e-3 vs1.65e-3；28 Pulay
  1.55e-5 vs1.56e-5），强烈支持“混合 rho 与 DMK/DMR 约束表示不同步”是平台
  主因之一（方向分析中的不一致 I/II）；mi_err_max 与 qres 目前数值相等，
  说明最终输出约束误差主要由 dense qres 传递（仍保留双指标）。
- 因此 M2 选择分支 A：优先补齐 DMR/DMK 约束感知混合与投影。

### M0.3 E3 OMP 非确定性隔离（28_XY 默认 DASSP，3 次重复）
| 配置 | OMP | OPENBLAS | ETOT 范围/eV | drho_last 范围 | wall 范围/s |
|---|---:|---:|---:|---:|---:|
| C1 | 1 | 1 | 0.0（完全一致） | 0.0 | 0.35 |
| C2 | 4 | 1 | 7.65e-4 | 1.09e-3 | 0.23 |
| C3 | 4 | 4 | 2.81e-4 | 2.44e-3 | 0.24 |

- 结论：OMP=1 确定；OMP=4 即使 `OPENBLAS_NUM_THREADS=1` 仍非确定，来源更可能
  是 OpenMP/ELPA 本征/归约而非 BLAS 线程。正确性必须 OMP=1；OMP=4 效率需
  重复并记录方差。

### M0.4 E4 27_Z 重启探针
- 从 27_Z OMP1 收敛目录读取 `autotest-CHARGE-DENSITY.restart`（`init_chg file`，
  同 Pulay 配置）重启：100 步未再次满足 drho<1e-6，末 drho `1.68e-5`，
  ETOT `-6777.701025 eV`，与收敛值 `-6777.701053` 差 `2.8e-5 eV`。
- 能量未出现 >10δ 级下降（按 1e-4 eV 量级未报警），但 restart 轨迹不稳定；
  检查发现当前输出使用 `rho_save`/restart 文件可能不是最终混合后密度，后续
  需用 `out_chg=1` 的标准收敛密度/波函数重做严格变分探针。

### M0.5 脚本/单测
- 新增 `tools/dassp_outer_diag.py`，可解析 `[dassp-outer]`/`[dassp-resid]`
  输出统一 CSV；已验证可解析 E1 日志。
- `bash tools/run_dassp_solver_test.sh`：ALL PASS（0 failures）。

### M1.1 E2 可达控制组（28_XY，OMP=4）
- 放宽 `scf_thr=1e-4`：
  - 约束 BFGS（Broyden）：**18 步收敛**，wall 6.47 s，ETOT `-6777.701052 eV`，
    drho last `9.99e-5`；
  - DASSP + Pulay a0.2 n16 Kerker1：**20 步收敛**，wall 6.28 s，
    ETOT `-6777.701036 eV`，drho last `6.01e-5`；ETOT 差 `1.6e-5 eV`；
  - 无约束 legacy Pulay：16 步收敛，wall 3.72 s，ETOT `-6777.827727 eV`
    （无约束参照，不能与约束 ETOT 直接比）。
- 进一步放宽到 `scf_thr=5e-5`：DASSP Pulay 34 步收敛（wall 10.27 s，
  ETOT `-6777.701026 eV`），legacy 无约束 Broyden 100 步仍未收敛。
- 产出：`scf_thr=1e-4` 的可达同点对比组（约束 BFGS/DASSP 均收敛）。

### M1.2 内层 Levenberg/LM fallback（dense λ）
- 实现：Newton 线搜索严格只接受 `qtry<qres`；失败时对
  `(J^T J + μI)δ = -J^T res` 做 Levenberg 尝试（μ=$10^{-8}..10$×diag）；
  若仍失败保留 legacy 小步 escape 并打 `[dassp-dense] no_improve_forced`，
  详细日志 `lm_fallback`。
- smear 1e-4（OMP=4，80 步）：qres 失败外步数 **21→5**，qmax **0.517→0.145**，
  wall 49.25→**42.50 s**，LM 触发 30 次、forced 9 次；ETOT 变为
  `-6777.672963 eV`（路径改变，仍非密度收敛，不能与旧 ETOT 直接横比）。
- 27_Z 最佳 OMP1 配置：仍 60 步收敛，drho `7.81e-7`，qres max `9.65e-5`，
  wall 31.15 s；无 LM/forced。

### M1.3 A9 三信号自动平台检测
- 实现信号：10 步 `log10(drho)` 斜率、Pulay residual gain、drho 增量符号
  变化；要求 `|slope|<0.01` 且 `drho>5*scf_thr` 连续 3 次才触发 fallback。
- 28_XY Pulay + `ABA_DASSP_OUTER_FALLBACK=1`：iter38 自动触发
  `auto plateau fallback`（drho `1.64e-5`、slope `6.1e-4`、gain0.27、signs5），
  切回 legacy 后 ETOT `-6777.701046 eV`。
- 27_Z OMP1 收敛配置开启 fallback：无自动触发，60 步正常收敛，wall30.87 s，
  ETOT `-6777.701053 eV`（无误杀）。

### M2.1 分支 A：DMK-space Pulay 原型
- 在 `ESolver_KS_LCAO::iter_finish` 实现 DMK Pulay：历史最多8步（可配
  `ABA_DASSP_OUTER_DMK_NDIM`）、α0.2、正则化 Gram；每步 `cal_DMR`/`dm2rho`/
  rhog 同步并跳过 rho 混合。默认关闭。
- 27/28 OMP=4 100 步：
  - 27_Z：ETOT `-6777.701604 eV`，drho min `6.64e-6`/last `4.02e-5`，
    qres max `9.95e-5`，constraint99/99；
  - 28_XY：ETOT `-6777.701089 eV`，drho min `2.34e-5`/last `3.58e-5`，
    qres max `9.91e-5`，constraint99/99。
- 相比 DMK damped（发散）已恢复稳定，但尚未优于 rho Pulay/未达 `1e-6`；
  还需约束投影、Kerker/磁通道预条件和 λ/rho 同步细节。

### M2.2 正规 Periodic Pulay 重试
- 线性步不再写入 Pulay 历史，仅周期步使用完整历史（alpha0.2、period3、n16、
  Kerker1、safeguard0）。
- 27_Z：drho min `9.84e-6`/last `1.52e-5`，qmax `9.83e-5`，ETOT
  `-6777.701020 eV`（比早期错误调度版本好，但未收敛）；
- 28_XY：drho min `1.39e-4`/last `7.23e-4`，qmax `9.98e-5`，ETOT
  `-6777.700942 eV`（仍差，需在可达控制组和约束投影下再评估）。

### M3.1 响应接口的最小暴露
- 在 `SpinConstrain` 暴露 `get_dassp_dense_J_cache()`/`valid`，
  `[dassp-outer]` 增加 `j_fro`；为后续 R_xλ/Schur 数据流提供接口起点。
- 尚未实现真正的 `R_xλ=∂Q/∂x` 映射/低秩 Schur 预条件（需要把 tilde
  `D/Linv/W` 响应暴露到外层或对所选密度方向做有限差分）；下一阶段继续。

## Analysis
- E1 的 `drho≈dmr_rho` 是当前最强根因证据：优先继续分支 A（约束变量空间
  同步/DMK-DMR 投影），而不是继续调 rho-space 混合参数。
- 控制组证明 BFGS 与 DASSP 都可在 `scf_thr=1e-4` 同点收敛且 ETOT 差
  `1.6e-5 eV`，说明 dense-λ/约束投影正确性成立；1e-6 目标需与输入可达性
  一起定义。
- LM 显著降低小 gap qres 瞬态失败；A9 自动检测能在 28 触发且不误杀 27。
- DMK Pulay 已稳定但需与约束投影/预条件融合；Periodic Pulay 正规重试仍
  需在控制组上评估。
- M3 的 R_xλ/Schur 与 Gonze 残差分解仍需下一轮较大的架构开发。

## Next steps
1. 基于 E1 继续分支 A：DMR/DMK 约束投影 Pulay（混合后投影、mixing_dmr
   初始化、DMR/rho/psi 同步），并加电荷/磁通道预条件；
2. 在 M1.1 控制组上做 BFGS vs DASSP 到收敛对比（wall/迭代/ELPA/diag）；
3. 实现 M3.1 最小 `R_xλ` 方向探针/低秩 Schur 预条件，先在 27_Z 验证 κ；
4. 用标准 `out_chg=1` 重新做 E4 变分探针，完善 E2 网格/展宽控制矩阵。

## Follow-up: DMK Pulay + dense writeback and 28/26 converged controls

### DMK Pulay + dense constrained DM writeback
Combining `ABA_DASSP_OUTER_DMK=pulay` (alpha0.2, ndim8) with
`ABA_DASSP_WRITE_DENSE_DM=1` (OMP=4, scf_nmax=100):
- 27_Z: **83 步联合收敛**，wall~28.9 s，ETOT `-6777.701031 eV`，
  drho last `9.58e-7 < 1e-6`，qres max `9.83e-5`，constraint ok 82/82 外步；
  相比 DMK Pulay 单独（100 步未收敛、last4.02e-5）显著改善，说明“分支 A
  约束可行输出 + DMK-space mixing”在 27_Z 上有效（且 OMP=4 也收敛）。
- 28_XY: 100 步仍未收敛，ETOT `-6777.701215 eV`，drho min `1.69e-5`/
  last `7.32e-5`，qres max `9.73e-5`（99 外步）；仍存在与无约束 legacy
  类似的平台，需后续结合控制组/自适应线搜索/响应预条件。

### 26_XYZ converged control at scf_thr=1e-4（OMP=4）
- 约束 BFGS：17 步收敛，wall 6.60 s，ETOT `-6777.701347 eV`，drho last
  `9.57e-5`；
- DASSP Pulay（a0.2/n16/Kerker1/sg0）：17 步收敛，wall 5.55 s，ETOT
  `-6777.701367 eV`，drho last `8.47e-5`；
- 两者 ETOT 差 `2.0e-5 eV`，DASSP 在此控制点略快（数据规模小，仅作正确性
  与控制组验证，不外推）。

## Follow-up: magnetic-channel Kerker ablation and unified pulay_proj mode

### Magnetic-channel Kerker ablation（28_XY / 26_XYZ，OMP=4）
在 Pulay a0.2/n16/Kerker1 基础上额外开启输入 `mixing_gg0_mag=1.0`
（以及 `mixing_beta_mag=0.4`）：
- 28_XY：drho min/last `1.62e-5/1.99e-5`（gg1）、`2.14e-5/4.76e-5`（gg1+bm04）；
- 26_XYZ：`2.19e-5/2.19e-5`（gg1）、`1.11e-5/1.16e-5`（gg1+bm04）；
- 均未达到 `1e-6`，也未优于无 mag-Kerker 的最佳 `~9e-6–1e-5` 轨道；说明
  简单把现有 Kerker 套到磁通道不是解决 28/26 平台的有效方案（与方向分析
  对 χ₀^diag/AFM 盲区的判断一致）。

### Unified `ABA_DASSP_OUTER_DMK=pulay_proj`
把“DMK Pulay + dense constrained DM 写回”合并为单开关（`pulay_proj` 同时
在 dense 输出阶段启用 `WRITE_DENSE_DM`）：
- 27_Z OMP=4：100 步，drho min `3.32e-6`/last `6.41e-6`，qmax `9.91e-5`，
  ETOT `-6777.701020 eV`（此前另一次同组合运行曾 83 步收敛到 `9.58e-7`，
  体现 OMP=4 路径非确定性）；
- 27_Z OMP=1：100 步，drho min `3.96e-6`/last `7.88e-6`，ETOT
  `-6777.700944 eV`，仍未达 `1e-6`；
- 28_XY OMP=4：drho min `1.38e-5`/last `2.82e-5`，ETOT `-6777.700673 eV`。
- 结论：分支 A 的约束输出+DMK 混合能把 27 压到几 e-6，但仍需更可靠的
  约束投影/步长/预条件；当前 `pulay_proj` 仅作为可复现实验模式，不设为默认。
