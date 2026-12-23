# 2026-12-18 DASSP A0 诊断 + A1 外层混合原型实现与验证

## Test plan
1. 实现 A0：输出 DASSP 外层联合诊断（`drho`、内层 `qres`、density_ok/constraint_ok、λ_max），不改变默认物理路径。
2. 实现 A1：在 `chgmixing_ks` 中增加 env 控制的 DASSP nspin=4 外层混合模式：
   - `ABA_DASSP_OUTER_MIX=off|damped|pulay|periodic_pulay`；
   - `ABA_DASSP_OUTER_ALPHA`、`ABA_DASSP_OUTER_ALPHA_MAG`、`ABA_DASSP_OUTER_MAG_MIX`、
     `ABA_DASSP_OUTER_NDIM`、`ABA_DASSP_OUTER_PERIOD`；
   - 默认（env 未设置）保持现有路径不变。
3. 在标准算例 `27_LCAO_DS_S4_Z`、`28_LCAO_DS_S4_XY`、`26_LCAO_DS_S4_XYZ`
   上对比默认、direct、damped、Pulay、periodic Pulay、不同 alpha/ndim；
   OMP=4 效率探索，OMP=1 对收敛结果做确定性正确性检查。

## Test setup
- 二进制：`/root/abacus-develop/build_fix_cpu/abacus_basic_para`（当前工作区）。
- 标准输入来自 `tests/17_DS_DFTU/{27,28,26}`；`sc_lambda_strategy=dassp`，
  `scf_nmax=100`（扩展测试 200/300 另注），OMP=4，串行运行；OMP=1 另做一次 27_Z。
- 实现文件：
  - `source/source_estate/module_charge/chgmixing.cpp`：新增 env-gated
    `dassp_outer_mix_rho`（off/damped/Pulay/periodic Pulay，支持
    charge-only/magnetic-channel 选项与 Pulay 正则化/奇异回退）；
  - `source/source_lcao/module_deltaspin/spin_constrain.h`、
    `dassp_loop.cpp`：暴露/保存最新 dense λ `qres`；
  - `source/source_esolver/esolver_ks_lcao.cpp`：输出 `[dassp-outer]` 联合诊断日志。

## Results

### 27_Z 模式扫描（OMP=4，scf_nmax=100）
| 模式 | wall/s | ETOT/eV | drho_last | drho_min | qres max | constraint ok | density ok |
|---|---:|---:|---:|---:|---:|---:|---:|
| default (原 Broyden) | 27.25 | -6777.701046 | 2.95e-4 | 9.63e-5 | 9.54e-5 | 100/100 | 0/100 |
| off (direct) | 111.32 | -2979.404964 | 2.12e+0 | 4.82e-2 | 2.27e+0 | 4/100 | 0/100 |
| damped alpha=0.4 | 38.82 | -6606.389434 | 4.38e-1 | 7.01e-2 | 4.13e-2 | 99/100 | 0/100 |
| damped alpha=0.4, mag off | 44.38 | -6605.625440 | 4.53e-1 | 6.34e-2 | 1.63e-3 | 95/100 | 0/100 |
| Pulay alpha=0.4 | 26.81 | -6777.701030 | 4.49e-5 | 4.11e-6 | 9.54e-5 | 100/100 | 0/100 |
| periodic Pulay alpha=0.4, period=3 | 34.06 | -6777.701144 | 3.69e-4 | 2.69e-4 | 1.52e-2 | 97/100 | 0/100 |
| Pulay alpha=0.2 | 26.94 | -6777.701029 | 4.87e-6 | 4.21e-6 | 9.86e-5 | 100/100 | 0/100 |
| **Pulay alpha=0.2, ndim=16** | **17.10** | **-6777.701053** | **6.66e-7** | **6.66e-7** | **9.74e-5** | **61/61** | **61/61** |

- `Pulay alpha=0.2, ndim=16` 在 27_Z 上 61 个外步达到 `drho<1e-6` 且约束
  `qres<1e-4`，输出 `#SCF IS CONVERGED#`；最终 z 磁矩
  `2.000076/-1.999992 uB`；ETOT 与本机 BFGS OMP=1 差约 `1.3e-4 eV`。
- 同配置 OMP=1 确定性验证：60 外步收敛，wall 31.53 s，ETOT
  `-6777.701053 eV`，drho_last `7.81e-7`，qres max `9.65e-5`。

### 28_XY / 26_XYZ（OMP=4，scf_nmax=100）
| 算例 | 配置 | wall/s | ETOT/eV | drho_last | drho_min | qres max | constraint ok |
|---|---|---:|---:|---:|---:|---:|---:|
| 28_XY | default | 28.06 | -6777.698475 | 3.97e-3 | - | 9.97e-5 | 99/99 |
| 28_XY | Pulay alpha=0.2, ndim=16 | 28.66 | -6777.701032 | 1.90e-5 | 1.08e-5 | 9.84e-5 | 100/100 |
| 28_XY | Pulay alpha=0.1, ndim=16 | 28.73 | -6777.701031 | 9.13e-6 | 7.24e-6 | 9.98e-5 | 100/100 |
| 26_XYZ | default | 29.49 | -6777.701377 | 2.65e-4 | - | 9.70e-5 | 98/99 |
| 26_XYZ | Pulay alpha=0.2, ndim=16 | 29.13 | -6777.701377 | 4.04e-5 | 7.94e-6 | 9.97e-5 | 100/100 |
| 26_XYZ | Pulay alpha=0.2 alpha_mag=0.1, ndim=16 | 29.38 | -6777.701374 | 1.23e-5 | 7.25e-6 | 8.88e-5 | 100/100 |

- 28/26 的 drho 比默认降低约 1–2 个数量级，但 100 步内仍高于 `1e-6`；
  200 步扩展测试 28_XY/26_XYZ 仍在 `~1e-5–4e-5` 平台，未达到阈值。
- 28/26 最终约束矩与目标一致（28_XY x `±2.0000`，26_XYZ 三分量 `≈±1.1550`）。

## Analysis
1. **重要代码事实修正**：此前文档认为 DASSP 跳过外层混合，实际运行中
   `iter_init` 跳过的 `chgmixing_ks_lcao` 只做初始化/restart；真正的
   `Charge_Mixing::mix_rho` 在 `ESolver_KS::iter_finish` 仍被调用。默认
   DASSP 路径实际使用 Broyden/Pulay `mix_rho`（包含 nspin4 磁化分量，
   `mixing_beta_mag` 默认 1.6），不是“无混合直接固定点”。`off` 直接固定点
   与无预条件 damped 均发散（27_Z ETOT 到 -2979/-6606 eV），说明旧混合器
   是必要的稳定因素；但它混合全部四分量且不显式保持约束。
2. A0 联合诊断显示：默认 27_Z 的约束 `qres` 全部达标但 `drho` 不达标；
   A1 Pulay 外层（自定义历史+正则化）将 27_Z 推到联合收敛（61 步），
   同时保持 ETOT 和 Mi 正确；证明外层混合策略是有效杠杆。
3. Pulay alpha=0.2/ndim=16 在 27 成功而 28/26 仍在 ~1e-5 平台，说明：
   - 27 单 z 约束 / 当前固定点较容易；28/26 需要电荷 Kerker/磁性切向预条件、
     更强接受准则/线搜索或 DMR/约束感知混合；
   - 我们的自定义 Pulay 目前没有 Kerker 电荷预条件，也未做投影后的约束
     保持；plain damped 发散正是缺少预条件/历史的体现；
   - 不能把该原型当成最终生产方案，默认路径仍未改，所有新模式经 env 开关。

## Next steps
1. 为自定义 Pulay 增加电荷 Kerker/预条件与 A3 自适应阻尼/接受准则
   （能量/残差 safeguard、Pulay 奇异/条件数重启）。
2. 测试 `charge_only` + 约束投影/DMR mixing（A2）以及磁性切向预条件（A5）。
3. 用 inner dense χ₀/J cache 做外层切向预条件（A6），针对 28/26 平台。
4. 将稳定的新外层模式 INPUT 化并回归 legacy/default 路径；补充
   `tests/17_DS_DFTU` 的联合收敛验收（drho∧qres）。
