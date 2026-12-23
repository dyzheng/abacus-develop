# DASSP 外层 SCF 收敛算法探索：开发与测试总览（2026-12-18）

> 汇总当前工作区从 dense-λ DASSP 实现、加速优化、BFGS 对比测试，到
> A0–A9 外层收敛算法探索的全部开发/测试记录。
> 分支：`dassp`；构建：`/root/abacus-develop/build_fix_cpu/abacus_basic_para`。
> 相关专项文档见第 9 节；原始临时数据主要在 `/tmp/compare_*`、`/tmp/a*`。

## 1. 目标和问题背景

ABACUS LCAO DeltaSpin 约束 DFT 的原路径（`sc_lambda_strategy=bfgs` 与默认
legacy 路径）是两层循环：

1. 外层 SCF：更新电子密度/DMR，通过 `Charge_Mixing` 做 Broyden/Pulay 类混合；
2. 内层 λ 循环：每个外步调用 `run_lambda_loop`（modified Polak–Ribiere/BFGS-like），
   每次 λ 试探调用 `cal_mw_from_lambda` 做完整 HSolver/ELPA 对角化并计算 Mi。

DASSP dense-λ 路径（`sc_lambda_strategy=dassp`，nspin=4）在固定 H 下解
`H_eff = H_k + Σ λ_a W_{a,k}` 的约束对角化，用 dense Newton/Broyden 求
`Q(λ)=target`，然后写回 λ/波函数/密度。主要问题集中在**外层 SCF 的密度收敛**：
内层约束 `qres` 几乎总是达标，但外层 `drho` 在标准 Fe₂ 算例上不收敛。

核心数学问题：约束流形 `M = {x: c_a(x)=t_a}` 上的非线性固定点 `x=G(x)`；
外层混合必须保持约束法向由 λ/投影吸收、切向自由度交给混合器加速。普通
Broyden/Pulay/Kerker 直接作用于完整密度/DMR 会破坏约束方向或污染历史。
完整问题说明见：
`docs/superpowers/specs/2026-12-18-dassp-outer-mixing-convergence-problem.md`。

## 2. DASSP dense-λ 内层实现与有效结果

### 2.1 实现要点

- `source/source_lcao/module_deltaspin/dassp_loop.cpp`：
  - 构造正交 tilde 基下的 `Hk/Wk`，处理 x/y/z 三分量约束 `(iat,ic)`；
  - dense `H_eff(λ)` 对角化、全局化学势/自洽占据、`Q(λ)=Tr(W D)`；
  - 首次有限差分 Jacobian，后续 rank-1 Broyden + 残差线搜索；跨外层
    λ warm start 与 `dassp_dense_J_cache_` Jacobian cache；
  - 输出 `[dassp-inner]`、`[dassp-dense]`、`[dassp-outer]` 诊断。
- 重要约定（已用真实 ΔH/约束验证）：
  - ABACUS `DMK = D_AO^T`；inner 使用 `D_ao = DMK^T / wk`；
  - tilde 变换 `Htilde = wk * Linv H_ao Linv^H`、`Wtilde = wk Linv Wp Linv^H`；
  - 约束 pairing 默认 `WAO`；Pauli x/y/z 按 DeltaSpin 约定（y 为
    `[[0,+i],[-i,0]]`）；
  - 直接写回时 `Mi=±2.0000` 精确到机器精度（见前序 D5n 记录）。
- 代码事实更正（本轮实施核实）：
  - 默认 DASSP 路径**并未真正跳过外层混合**；`iter_init` 中的
    `chgmixing_ks_lcao` skip 仅跳过初始化/restart/`mixing_dmr` 分配；
    `ESolver_KS::iter_finish` 仍会调用 `Charge_Mixing::mix_rho`（四分量，
    默认 `mixing_beta=0.4`、`mixing_beta_mag=1.6`）。
  - `ABA_DASSP_OUTER_MIX=off`（真正不调用 `mix_rho`）在 27_Z 上发散到
    ETOT `-2979 eV`；无 Kerker/历史的 damped 也发散。默认混合器虽然不具
    约束感知，但是必要的稳定因素。

### 2.2 加速结果（27_Z 对比）

27_Z 标准算例（`scf_nmax=100`，OMP=4）：

| 阶段 | wall/s | diag_hegvd | ELPA | cal_mw | ETOT/eV |
|---|---:|---:|---:|---:|---:|
| BFGS 基线 | 26.73 | 0 | 1424 | 355 | -6777.700980 |
| DASSP 去重 eval_q | 33.23 | 3980 | 400 | 99 | ~-6777.70105 |
| + λ warm start | 28.46 | 1924 | 400 | 99 | -6777.701054 |
| + 跨外层 Jacobian cache | 26.39 | 1280 | 400 | 99 | -6777.701196 |

- 内层耗时：BFGS 的 `ELPA` 是 1424 次（内部 λ 试探导致），DASSP 降到 400 次；
  `cal_mw` 355→99；代价转移到 dense `diag_hegvd`（1280 次，2.33 s）。
- 成本分解（OMP=4，27_Z）：BFGS Hamiltonian `updateHk` 12.47 s、完整 KS
  diag 4.41 s、dm2rho 7.40 s、other 1.37 s；DASSP 11.83 s、1.22 s、
  dense diag 2.33 s、dm2rho 7.36 s、other 2.61 s。外层网格势
  `Veff::contributeHR` 两边都约 11 s，是共同固定成本。
- OMP=1 正确性对照：27/28/26 的 BFGS vs DASSP ETOT 差分别约
  `3.4e-4 / 1.0e-4 / 2.5e-6 eV`，约束 Mi 一致；标准输入在 100 步内都未
  达到密度 `scf_thr=1e-6`。

### 2.3 病态约束结果（OMP=4，scf_nmax=80）

| 算例 | 方法 | wall/s | ETOT/eV | drho/diag | 约束行为 |
|---|---|---:|---:|---|---|
| overlap（Fe 距离 0.05） | BFGS | 23.52 | -6455.377153 | 末 1.92e-5 | z ±2 |
| overlap | DASSP | 21.26 | -6455.376859 | 末 3.26e-5 | qres max 9.94e-5，Mi ±2 |
| smear σ=1e-4 | BFGS | 84.93 | -6777.658311 | 末 5.10e-3 | ELPA 14992，cal_mw 3747 |
| smear σ=1e-4 | DASSP | 49.25 | -6777.651877 | 末 7.45e-3 | qres 早期 21/79 步瞬态失败(max 0.517)，末恢复 8.4e-6；Mi ±2 |
| infeasible ±2.9 | BFGS | 19.90 | -6777.531154 | 末 6.46e-6 | 80 步未收敛 |
| infeasible ±2.9 | DASSP | 6.87 | -6777.531139 | 末 8.18e-7 | 23 步收敛，Mi 2.89997/-2.90006 |

- 病态场景下 DASSP 通常更快、约束投影更精确，但 small-gap 暴露 dense Newton
  全局化不足（qres 瞬态失败），inner 与 outer 稳定性需同时处理。

## 3. 外层收敛探索：A0–A9

### 3.1 A0：联合诊断 / 收敛门控

- `spin_constrain.h` 增加 `last_dassp_qres_` 及 getter/setter；
  `dassp_loop.cpp` 每次 dense 求解记录 qres；`esolver_ks_lcao.cpp`
  输出 `[dassp-outer] iter=... drho=... qres=... density_ok=... constraint_ok=...
  lam_max=...`。
- 新增 `ABA_DASSP_DIAG_MAG=1`：输出 `[dassp-mag]` 对比 mixed input
  `rho_save` 与 constrained output `rho` 的积分磁矩漂移。
- `chgmixing_ks` 增加联合门控：若 `drho<scf_thr` 但最新 `qres>=sc_thr`，
  强制 `conv_esolver=false` 并打印 `density_ok=1 constraint_ok=0 -> hold SCF`。
- 28_XY 磁漂移观测：默认 Broyden 末步 `2.46e-2`（max `9.44e-2`）；
  Pulay a0.2 n16 Kerker1 末步 `3.12e-4`（中位 `2.06e-4`），支持
  “外层混合扰动磁密度”假设，但未消除 drho 平台。

### 3.2 A1/A3/A5：自定义外层混合（damped / Pulay / Periodic / Kerker / safeguard）

实现位置 `source/source_estate/module_charge/chgmixing.cpp`：
- `ABA_DASSP_OUTER_MIX=off|damped|pulay|periodic_pulay`
- `ABA_DASSP_OUTER_ALPHA`、`_ALPHA_MAG`、`_MAG_MIX`、`_NDIM`、`_PERIOD`
- `ABA_DASSP_OUTER_KERKER=0|1`（通过 `Charge_Mixing::precondition_rho_real`
  包装现有 Kerker）
- `ABA_DASSP_OUTER_SAFEGUARD=0|1`、`_RESTART_RATIO`（默认4）
- `ABA_DASSP_OUTER_REG`、`ABA_DASSP_OUTER_FALLBACK(_ITER)`
默认 env 不设置时走原有 `mix_rho`，不改变 legacy 行为。

#### 27_Z 模式扫描（OMP=4，100 步）

| 模式 | wall/s | ETOT/eV | drho last | drho min | qres max | constraint ok | 结果 |
|---|---:|---:|---:|---:|---:|---:|---|
| 默认 Broyden | 27.25 | -6777.701046 | 2.95e-4 | 9.63e-5 | 9.54e-5 | 100/100 | no |
| off | 111.32 | -2979.404964 | 2.12 | 4.82e-2 | 2.27 | 4/100 | 发散 |
| damped a0.4 | 38.82 | -6606.389434 | 4.38e-1 | 7.01e-2 | 4.13e-2 | 99/100 | 发散 |
| damped a0.4, mag off | 44.38 | -6605.625440 | 4.53e-1 | 6.34e-2 | 1.63e-3 | 95/100 | 发散 |
| Pulay a0.4 | 26.81 | -6777.701030 | 4.49e-5 | 4.11e-6 | 9.54e-5 | 100/100 | no |
| periodic Pulay a0.4 p3 | 34.06 | -6777.701144 | 3.69e-4 | 2.69e-4 | 1.52e-2 | 97/100 | no |
| Pulay a0.2 | 26.94 | -6777.701029 | 4.87e-6 | 4.21e-6 | 9.86e-5 | 100/100 | no |
| **Pulay a0.2 ndim16** | **17.10→当前OMP1 31.08** | **-6777.701053** | **6.66e-7/7.81e-7** | 6.66e-7/7.81e-7 | 9.74e-5 | **60/60** | **OMP=1 联合收敛** |

- OMP=1 确定性最佳：`Pulay alpha=0.2 ndim=16 Kerker=0 safeguard=0`，
  60 外步，ETOT `-6777.701053 eV`，drho last `7.81e-7`，qres max `9.65e-5`。
- OMP=4 同一配置曾在较早构建收敛 61 步，但后续运行受线程非确定性影响；
  Kerker=1/safeguard=1 OMP=4 下 drho min `1.31e-6`、last `1.60e-5`，
  OMP=1 下 last `5.15e-6`。需以 OMP=1 做黄金正确性回归。

#### A3/A5 三标准算例（OMP=4，Pulay a0.2 n16，Kerker1/safeguard1）

| 算例 | wall/s | ETOT/eV | drho min | drho last | qres max | density/constraint | 状态 |
|---|---:|---:|---:|---:|---:|---|---|
| 27_Z | 26.75 | -6777.701030 | 1.31e-6 | 1.60e-5 | 9.94e-5 | 0/100, 100/100 | no |
| 28_XY | 27.94 | -6777.701021 | 9.36e-6 | 1.91e-5 | 9.97e-5 | 0/100, 100/100 | no |
| 26_XYZ | 29.09 | -6777.701376 | 1.09e-5 | 6.80e-5 | 9.94e-5 | 0/100, 100/100 | no |

- 28_XY/26_XYZ drho 从默认 `3.97e-3/2.65e-4` 降到约 `1e-5` 平台；
  200 步扩展仍未达 `1e-6`。
- 控制实验：28_XY 无约束（`sc_mag_switch=0`）100 步 Broyden min
  `6.99e-5`/last `1.66e-4`，Pulay min `6.26e-5`/last `1.27e-4`，也未
  收敛；`smearing_sigma=0.03` + DASSP Pulay min `6.61e-6`/last `9.31e-6`。
  说明 28/26 的 `1e-6` 目标部分受原输入/SCF 收敛性影响，需要构造真正可达的
  控制组，而不能假设 stock 测试必然达到 `1e-6`。

### 3.3 A2：约束感知/charge-only/DMR/DMK 原型

- **charge-only / MAG_MIX=0**（27_Z，Pulay/Kerker）：
  ETOT `-6777.860729 eV`，drho min `2.38e-3`/last `5.03e-3`，负结果。
- **charge-only + dense DM 写回**：27_Z drho min `2.38e-3`/last `1.53e-2`，
  ETOT `-6777.903982 eV`；28_XY last `5.85e-3`/ETOT `-6777.857025 eV`，负。
- **dense constrained DM 写回** `ABA_DASSP_WRITE_DENSE_DM=1`：
  将 dense-λ 最终 tilde 密度 `Yk` 通过 `D_AO=Linv^H Yk Linv`、
  `DMK=wk*D_AO^T` 写回 DMK/DMR。
  - 27_Z：wall 28.0 s，ETOT `-6777.701029`，drho min `2.31e-6`/last `6.99e-6`，
    Mi z `±2.0000`；
  - 28_XY：wall 28.9 s，ETOT `-6777.701022`，drho min `9.81e-6`/last `2.89e-5`，
    x 矩 `2.00000/-1.99997`（比默认更精确）；
  - 26_XYZ：wall 29.1 s，ETOT `-6777.701371`，drho min `2.76e-6`/last `3.65e-5`。
  仍未到 `1e-6`，且仍执行冗余最终 KS 求解，成本未降。
- **DMK-space damped mixing 首版**（`ABA_DASSP_OUTER_DMK=1`、
  `_ALPHA=0.2/0.4`）：在 `ESolver_KS_LCAO::iter_finish` 混 DMK 后
  `cal_DMR`/`dm2rho`/rhog 同步，并跳过 rho 混合。
  - 27_Z a0.2：wall 43.9 s，ETOT `-6775.763338 eV`，drho min `4.81e-2`，
    last `1.45e-1`；a0.4：ETOT `-6778.969916 eV`，last `4.38e-1`，
    qres max `0.256`。负结果；需 DMK Pulay/Anderson+预条件，而不是 damped。

### 3.4 A6：low-rank/受限历史预条件原型

`ABA_DASSP_OUTER_MIX=lowrank`（`ndim=4 REG=1e-6 alpha=0.2 Kerker=1`）：

| 算例 | wall/s | ETOT/eV | drho min | drho last | qres max | constraint |
|---|---:|---:|---:|---:|---:|---|
| 27_Z | 26.58 | -6777.701032 | 9.91e-6 | 7.45e-5 | 9.91e-5 | 100/100 |
| 28_XY | 27.91 | -6777.701028 | 1.96e-5 | 7.16e-5 | 9.74e-5 | 100/100 |
| 26_XYZ | 28.80 | -6777.701368 | 1.20e-5 | 7.89e-5 | 9.93e-5 | 100/100 |

- 不如完整 Pulay ndim=16；真正 A6 需要将 DASSP dense `∂Q/∂λ`/J cache 映射
  到外层密度/自旋残差（`R_xλ`/Schur 补），当前未实现。

### 3.5 A7：split_pulay / Gonze 残差分解原型

`ABA_DASSP_OUTER_MIX=split_pulay`（电荷/磁性残差分块独立 Pulay）：

| 算例 | wall/s | ETOT/eV | drho min | drho last | qres max | constraint |
|---|---:|---:|---:|---:|---:|---|
| 27_Z | 29.16 | -6777.701097 | 2.09e-3 | 3.66e-3 | 9.96e-5 | 100/100 |
| 28_XY | 29.88 | -6777.701444 | 1.32e-3 | 2.39e-3 | 9.86e-5 | 100/100 |
| 26_XYZ | 30.76 | -6777.700870 | 2.26e-3 | 3.20e-3 | 9.92e-5 | 100/100 |

- 负结果；在实空间 rho 上直接分块外推无法替代约束流形上的正交分解；
  严格 Gonze 势残差分解需在 DMR/势表示重新推导。

### 3.6 A8：耦合 `(ρ,λ)` KKT 可行性

- 已实现 A0/A9 的联合 `drho∧qres` 接受门控；
- 完整耦合 `(ρ,λ)` KKT/Schur 拟牛顿未实现：当前 DASSP 内层只暴露固定-H
  `Q(λ)`、最终 λ、局部 `J_λλ`；外层混合器只接实空间 rho，没有 `R_xλ=∂Q/∂x`
  或 `R_xx`。构造 Schur 补需要暴露 tilde `D/Linv/W` 或新增 coupled outer state，
  属于较大架构改造。文档中明确标注为部分/未验证方案，不能视为已完成。

### 3.7 A9：fallback / 平台检测

- `ABA_DASSP_OUTER_FALLBACK_ITER=40` 在 28_XY 成功于 iter40 触发
  `[dassp-mix] forced fallback to default` 并切回 legacy `mix_rho`，之后
  正常输出 ETOT `-6777.701037 eV`。
- 自动 plateau 检测（窗口 min/max<2）在 28 未触发（窗口波动更大），需要
  重新设计滑窗斜率/周期检测阈值。
- 联合收敛门控已接入 `chgmixing_ks`，但需要专门构造 qres 失败场景做回归测试。

## 4. 当前代码改动与接口清单

主要修改文件（工作区尚未提交，约 5k+ 行 diff）：

- `source/source_lcao/module_deltaspin/dassp_loop.cpp`
  - dense-λ 内层、warm start/J cache、`last_dassp_qres_`、
    `ABA_DASSP_WRITE_DENSE_DM` 写回实验；
- `source/source_lcao/module_deltaspin/spin_constrain.h`
  - `last_dassp_qres_` getter/setter、dense J cache；
- `source/source_esolver/esolver_ks_lcao.cpp`
  - DASSP 接入、`[dassp-outer]` 联合诊断、`[dassp-mag]` 磁漂移诊断、
    DMK damped 外层混合原型；
- `source/source_estate/module_charge/chgmixing.cpp`
  - env-gated DASSP 外层混合：off/damped/pulay/periodic_pulay/split_pulay/
    lowrank，Pulay 正则化/系数回退/历史重启、Kerker 调用、safeguard、
    fallback、DMK mode skip、联合收敛门控；
- `source/source_estate/module_charge/charge_mixing.h`
  - `precondition_rho_real(double*)` 包装现有 Kerker（不改变 legacy 行为）；
- 相关旧改动（前序轮次）：`dassp_solver.h`、`dassp_model_problem.h`、
  `lambda_loop.cpp`、`spin_constrain.cpp`、`template_helpers.cpp`、
  `dspin_force_stress.hpp`、`dspin_lcao.cpp`、`tools/dassp_solver_test.cpp`。

环境变量（全部默认关闭/不改变默认路径）：

| 变量 | 作用 |
|---|---|
| `ABA_DASSP_OUTER_MIX` | off/damped/pulay/periodic_pulay/split_pulay/lowrank |
| `ABA_DASSP_OUTER_ALPHA` / `_ALPHA_MAG` | 电荷/磁通道阻尼/混合系数 |
| `ABA_DASSP_OUTER_MAG_MIX` | 0/false/off 关闭磁密度混合 |
| `ABA_DASSP_OUTER_NDIM` / `_PERIOD` | 历史长度/周期 Pulay 周期 |
| `ABA_DASSP_OUTER_KERKER` | 0 关闭自定义模式的电荷 Kerker |
| `ABA_DASSP_OUTER_SAFEGUARD` / `_RESTART_RATIO` | 自适应 safeguard/重启阈值 |
| `ABA_DASSP_OUTER_REG` | Pulay 正则化尺度 |
| `ABA_DASSP_OUTER_FALLBACK` / `_ITER` | 自动/强制切换回默认 mix_rho |
| `ABA_DASSP_WRITE_DENSE_DM` | 将 dense 可行 tilde 密度写回 DMK/DMR |
| `ABA_DASSP_OUTER_DMK` / `_ALPHA` | DMK-space damped 外层混合原型 |
| `ABA_DASSP_DIAG_MAG` | 输出 mixed/constrained 磁密度漂移诊断 |

## 5. 测试环境与构建记录

- 构建命令：
  `cmake --build build_fix_cpu --target abacus_basic_para -j 16`
  （每轮修改后均 BUILD_OK）。
- 标准测试输入：
  `tests/17_DS_DFTU/27_LCAO_DS_S4_Z`、
  `28_LCAO_DS_S4_XY`、`26_LCAO_DS_S4_XYZ`；
  `sc_lambda_strategy=dassp`，`scf_nmax=100`，`scf_thr=1e-6`。
- 效率测试：`OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4`，串行运行；
  正确性对照：`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`。
- 主要结果目录：
  - `/tmp/compare_standard`、`/tmp/compare_patho`（DASSP vs BFGS）；
  - `/tmp/bench_dassp_27*`（加速演进）；
  - `/tmp/a0a1_27*`、`/tmp/a3a5_test`、`/tmp/a7_split`、`/tmp/a6_lowrank`、
    `/tmp/28_tune`、`/tmp/dmk_27_*`、`/tmp/unconstrained_28*` 等。
- 关键数值结果汇总：
  - 27_Z OMP=1 最佳联合收敛：60 步、31.08 s、drho `7.81e-7`、
    qres max `9.65e-5`、ETOT `-6777.701053 eV`；
  - 28/26 标准输入 OMP=4：默认 DASSP drho `3.97e-3/2.65e-4`；
    Pulay a0.2 n16 + Kerker1 降至 min `9.36e-6/1.09e-5`；
    无约束 28 legacy 自身 100 步 drho `6.99e-5–1.66e-4`；
  - BFGS 27_Z OMP=4 26.73 s，DASSP 加速 26.39 s；ELPA 1424→400。

## 6. 当前结论

1. **dense-λ 内层正确性与加速有效**：qres 基本达标，warm start/J cache 将
   内层 λ 试探降到约 1–2 步/外步，OMP=4 端到端墙钟与 BFGS 持平，ELPA
   次数显著减少。
2. **外层 Pulay 是当前最有效的杠杆**：自定义 Pulay a0.2/ndim16 使 27_Z
   OMP=1 真正联合收敛，显著降低 28/26 的 drho 和磁密度漂移；无混合或
   damped 无预条件会发散。
3. **28/26 的 `1e-6` 平台不能只归因 DASSP**：无约束 legacy 对照也不收敛；
   需要可控收敛组和/或调整测试参数、判据。DASSP Pulay 已比无约束 legacy
   的 drho 更低。
4. **约束感知混合/A6/A7/A8 仍未闭合**：
   - A2 charge-only/dense DM/DMK damped 都有负结果或未达目标；
   - A6 lowrank 不如完整 Pulay，真正 χ₀/Schur 需要 `R_xλ`；
   - A7 split_pulay 负结果，Gonze 残差分解需重构；
   - A8 仅联合门控/可行性分析，未实现完整 KKT；
   - A9 自动平台检测未验证，forced fallback 可用。
5. **工程化风险**：当前工作区未提交修改很大；A0–A9 多数靠环境变量和
   `/tmp` 手工实验，缺 INPUT 化、CI 回归和 `dassp_solver_test` 重跑；
   文献综述/问题文档已有勘误但旧段落仍可能误导，需要统一清理。

## 7. 下一阶段计划（摘要，详见计划文档）

完整计划：`docs/superpowers/plans/2026-12-18-dassp-outer-convergence-next-phase.md`。

1. **Phase 0**：拆分 checkpoint（需用户确认后提交）、修正文档、固化
   OMP=1/4 测试脚本、补充单元/集成测试、重跑 `tools/dassp_solver_test`。
2. **Phase 1**：进一步诊断 28/26 平台（charge/magnetic 分量 drho、DMR/rho
   一致性、Kerker 前后残差、约束法向投影残差），建立真正可收敛的控制组。
3. **Phase 2**：实现真正的约束切空间混合（A2）：DMR/DMK 外层状态同步 +
   混合后约束投影；优先解决 28/26 或明确证明平台是物理/输入极限。
4. **Phase 3**：A6/A8 响应预条件与 KKT/Schur 原型（暴露 dense J/χ₀ 到外层，
   建立 `R_xλ` 映射/低秩预条件）。
5. **Phase 4**：A7 Gonze 残差分解、A9 自动平台/振荡检测与 fallback、
   INPUT 化、性能和回归收尾。

## 8. 证据与限制

- 所有标准/病态数值均为当前工作区 C++ 构建结果；OMP=4 存在线程/ELPA
  非确定性，未收敛路径的 ETOT/drho 可能随线程变化，必须以 OMP=1 做确定性
  对照并重复 OMP=4 记录方差。
- 当前 `28/26` 标准输入即使在无约束 legacy 下也难达 `scf_thr=1e-6`；
  后续效率/正确性比较需先定义可达收敛控制组，不能把未收敛状态下的截断成本
  当作收敛性能结论。
- A2/A6/A7/A8 的部分负结果不代表对应文献算法族无效，而是当前实现/数据流
  尚未满足其前提（DMR/约束投影/R_xλ 映射）；需按计划继续。

## 9. 相关文档索引

- `docs/superpowers/specs/2026-12-18-dassp-vs-deltaspin-bfgs-efficiency.md`
- `docs/superpowers/specs/2026-12-18-dassp-vs-bfgs-comparative-testing.md`
- `docs/superpowers/specs/2026-12-18-dassp-acceleration-warm-jacobian-pathological-stability.md`
- `docs/superpowers/specs/2026-12-18-dassp-outer-mixing-convergence-problem.md`
- `docs/superpowers/specs/2026-12-18-dassp-outer-mixing-algorithm-candidates.md`
- `docs/superpowers/specs/2026-12-18-dassp-a0-a1-outer-mixing-implementation.md`
- `docs/superpowers/specs/2026-12-18-dassp-outer-algorithms-a2-a9-attempts.md`
- `docs/superpowers/specs/2026-12-18-dassp-outer-diagnostics-and-dense-dm-test.md`
- `docs/superpowers/specs/约束DFT外层SCF收敛算法综述.md`（含代码核对勘误）
- `docs/superpowers/plans/2026-12-18-dassp-outer-convergence-next-phase.md`
- `docs/superpowers/specs/deltap-development-log.md`（S6.150–S6.161）

---

# 附录 A：输入/环境/代码级细节与原始数据（供直接分析）

以下内容把此前分散在各专项记录和 `/tmp` 结果中的关键细节直接展开到本文件，
不依赖跳转阅读。

## A.1 标准测试输入与公共设置

### A.1.1 Fe₂ 基础体系（27/28/26 共用）

- 结构：`tests/17_DS_DFTU/27_LCAO_DS_S4_Z/STRU` / `28...` / `26...`
  - Fe 2 原子，bcc；`LATTICE_CONSTANT 8.190`；
  - lattice vectors：
    `(1.00,0.50,0.50)`, `(0.50,1.00,0.50)`, `(0.50,0.50,1.00)`；
  - 原子 0：`(0,0,0)`；原子 1：`(0.51,0.51,0.51)`；
  - 约束/目标（STRU 中 `magmom ... sc`）：
    - 27_Z：`0.0 0.0 2.0 sc 0 0 1` / `0.0 0.0 -2.0 sc 0 0 1`；
    - 28_XY：`2.0 0.0 0.0 sc 1 1 0` / `-2.0 0.0 0.0 sc 1 1 0`；
    - 26_XYZ：`1.155 1.155 1.155 sc 1 1 1` /
      `-1.155 -1.155 -1.155 sc 1 1 1`。
- KPT：`Monkhorst-Pack 2 2 2 0 0 0`（4 个不可约 k 点，`nk=4`）。
- 公共 INPUT 关键参数：
  - `basis_type lcao`, `ecutwfc 20`, `gamma_only 0`, `noncolin 1`,
    `scf_thr 1e-6`, `scf_nmax 100`, `ks_solver genelpa`, `symmetry 0`;
  - `smearing_method gaussian`, `smearing_sigma 0.01`;
  - `mixing_type broyden`, `mixing_beta 0.4`;
  - DeltaSpin：`sc_mag_switch 1`, `sc_thr 1e-4`, `nsc 100`, `nsc_min 2`,
    `alpha_trial 0.01`, `sccut 3.0`, `sc_scf_thr 1e-2`；
  - 标准对比中追加 `sc_lambda_strategy bfgs` 或 `dassp`；
  - 测试副本将 `pseudo_dir/orbital_dir` 改为
    `/root/abacus-develop/tests/PP_ORB`，输出目录仍为 `OUT.autotest`。

### A.1.2 运行环境

- 编译命令：
  `cmake --build build_fix_cpu --target abacus_basic_para -j 16`
- 效率基准：`OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4` 串行运行；
- 正确性基准：`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`；
- 计时：shell `date +%s%3N` 记录整进程 wall 时间，写入各目录 `time.log`
  （`WALL=<ms>`）；需求计时从 `OUT.autotest/running_scf.log` 的
  `TIME STATISTICS` 表解析。
- 日志标记：
  - 外层残差：`Electron density deviation <drho>`；
  - SCF 状态：`#SCF IS CONVERGED#` / `!!SCF IS NOT CONVERGED!!`；
  - BFGS 内层：`scf.out` 中 `Step (Outer -- Inner) = o -- i RMS = ...`、
    `Meet convergence criterion`；
  - DASSP inner：`[dassp-dense] nit=...`、`[dassp-dense] final lam: ... qres=...`、
    `[dassp-inner] outer=... final converged=...`；
  - 联合诊断：`[dassp-outer] iter=... drho=... qres=... density_ok=...
    constraint_ok=... lam_max=...`；
  - 磁密度漂移：`[dassp-mag] iter=... in=(...) out=(...)`；
  - 自定义混合日志：`[dassp-mix] safeguard restart...`、
    `[dassp-mix] coeff fallback...`、`[dassp-mix] forced fallback...`；
  - dense DM 写回：`[dassp-inner] dense-write Mi: ...`；
  - DMK 原型：`[dassp-dmk] iter=... alpha=... max_change=...`。

## A.2 标准 27/28/26：完整成本分解（OMP=4，scf_nmax=100）

计时为 `ESolver_KS runner` 内部的叶子桶；`Veff contributeHR` 是
`HamiltLCAO updateHk` 的网格势部分；`other` 为 runner 残余（含外层控制、
混合、约束 wrapper、未分类 timer），不是严格互斥的 wall 分解。

| 算例/方法 | runner/s | updateHk/s (calls) | 其中 Veff grid/s | hamiltSolvePsiK/s (calls) | ELPA/s (calls) | diag_hegvd/s (calls) | dm2rho/s | cal_veff/s | cal_mw/s (calls) | other/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 27 BFGS | 26.33 | 12.47 (1424) | 11.14 | 4.41 (1424) | 4.12 (1424) | 0 | 7.40 | 0.68 | 17.55 (355) | 1.37 |
| 27 DASSP | 26.06 | 11.83 (796) | 11.02 | 1.22 (400) | 1.15 (400) | 2.33 (1280) | 7.36 | 0.71 | 1.81 (99) | 2.61 |
| 28 BFGS | 27.70 | 12.87 (1656) | 11.29 | 5.10 (1656) | 4.77 (1656) | 0 | 7.52 | 0.69 | 18.80 (413) | 1.52 |
| 28 DASSP | 27.74 | 11.94 (796) | 11.08 | 1.23 (400) | 1.15 (400) | 2.88 (1528) | 7.38 | 0.72 | 1.83 (99) | 3.59 |
| 26 BFGS | 28.02 | 12.75 (1784) | 11.11 | 5.50 (1784) | 5.14 (1784) | 0 | 7.45 | 0.71 | 19.16 (445) | 1.61 |
| 26 DASSP | 29.16 | 12.29 (796) | 11.42 | 1.28 (400) | 1.20 (400) | 2.74 (1440) | 7.65 | 0.72 | 1.91 (99) | 4.48 |

补充解释：
- `cal_mw_from_lambda` 是 legacy 内层完整 KS 试探的父计时，包含内部
  HSolver/ELPA；DASSP 每次外层只有最终一次 `cal_mw`（99/100 步），
  所以 1.81–1.91 s 不能与 BFGS 的 17.55–19.16 s 直接相加。
- `HSolverLCAO solve`（未单列）在 27 BFGS 为 17.41 s / 356 次，
  27 DASSP 为 1.94 s / 100 次；其内部是 updateHk + hamiltSolvePsiK +
  少量 DMR/包装开销。
- 标准算例中 27 Z 与 28 XY 在 OMP=1 下的收敛对照：
  - 27 BFGS ETOT `-6777.700924 eV`，DASSP（默认/旧）`-6777.701264 eV`；
  - 28 BFGS `-6777.701025 eV`，DASSP `-6777.700921 eV`；
  - 26 BFGS `-6777.701376 eV`，DASSP `-6777.701378 eV`；
  - 这些 OMP=1 运行仍受 `scf_nmax=100` 截断，均未达到 `drho<1e-6`。

## A.3 标准算例 drho 轨迹与 qres 统计

以下是从各 `running_scf.log` 直接抽取的抽样 `drho`（只列关键外步）；
`qres` 是每个外步最终 dense-λ qres 的分布。

### A.3.1 27_Z

| 运行 | 迭代数/状态 | 抽样 drho（iter: value） | qres min/median/p90/max |
|---|---|---|---|
| 默认 DASSP OMP4 | 100/未收敛 | 1:1.11e-1, 2:7.59e-2, 3:4.42e-2, 5:1.80e-2, 10:1.16e-3, 20:9.63e-5, 30:2.25e-4, 50:3.66e-4, 70:1.15e-3, 100:2.95e-4 | 1.05e-7 / 3.18e-6 / 4.28e-5 / 9.54e-5 |
| Pulay a0.4 OMP4 | 100/未收敛 | 1:1.11e-1, 2:7.00e-2, 3:1.26e-1, 5:2.67e-2, 10:1.67e-3, 20:1.12e-5, 30:1.36e-5, 50:9.03e-6, 70:1.33e-5, 100:4.49e-5 | 1.08e-6 / 2.55e-5 / 6.59e-5 / 9.54e-5 |
| Pulay a0.2 n16 OMP4（早期运行） | 61/收敛 | 1:1.11e-1, 2:8.74e-2, 3:9.44e-2, 5:3.35e-2, 10:2.50e-3, 20:3.13e-5, 30:1.47e-5, 40:3.30e-6, 50:1.95e-6, 60:1.11e-6, 61:6.66e-7 | 4.07e-7 / 7.03e-5 / 8.93e-5 / 9.74e-5 |
| **Pulay a0.2 n16 OMP1 Kerker0 sg0** | **60/收敛** | 1:1.11e-1, 2:8.74e-2, 3:9.44e-2, 5:3.35e-2, 10:2.50e-3, 20:3.15e-5, 30:1.57e-5, 40:3.16e-6, 50:4.38e-6, 60:7.81e-7 | 4.07e-7 / 6.22e-5 / 8.20e-5 / 9.65e-5 |
| 默认 OMP4 加 300 步 | 300/未收敛 | 10:1.17e-3, 20:7.06e-5, 40:2.51e-4, 60:4.25e-4, 80:1.06e-3, 100:8.69e-4 | 1.44e-7 / 9.80e-6 / 5.62e-5 / 9.74e-5 |
| BFGS 300 步 | 300/未收敛 | 10:1.15e-3, 20:6.13e-5, 40:9.20e-5, 60:4.32e-4, 80:1.07e-3, 100:2.19e-3 | -（BFGS 无 dense qres） |

### A.3.2 28_XY

| 运行 | 抽样 drho（iter: value） | qres min/median/p90/max |
|---|---|---|
| 默认 DASSP OMP4 | 1:1.11e-1, 2:7.59e-2, 5:1.80e-2, 10:3.33e-3, 20:1.40e-3, 30:4.68e-4, 50:1.10e-3, 70:2.44e-3, 90:3.36e-3, 100:3.97e-3 | 1.44e-6 / 1.90e-5 / 6.20e-5 / 9.97e-5 |
| Pulay a0.2 n16 Kerker1 OMP4 | 1:1.11e-1, 2:8.74e-2, 5:3.17e-2, 10:2.01e-3, 20:6.01e-5, 30:1.39e-5, 40:1.63e-5, 70:1.37e-5, 90:1.53e-5, 100:1.91e-5 | 1.52e-6 / 3.98e-5 / 8.47e-5 / 9.97e-5 |
| 无约束 legacy Broyden 100 步 | 10:7.81e-4, 20:1.37e-4, 30:1.81e-4, 50:1.35e-4, 70:1.91e-4, 100:1.66e-4 | - |
| Pulay smearing=0.03 | 10:1.52e-3, 20:1.37e-5, 30:6.84e-6, 50:1.18e-5, 70:1.38e-5, 90:1.05e-5, 100:9.31e-6 | 1.44e-6 / 4.29e-5 / 7.32e-5 / 9.56e-5 |
| dense DM 写回 | 10:2.01e-3, 20:6.01e-5, 30:1.39e-5, 40:1.47e-5, 70:1.82e-5, 100:2.89e-5 | 1.84e-6 / 3.75e-5 / 7.74e-5 / 9.97e-5 |

### A.3.3 26_XYZ

| 运行 | 抽样 drho（iter: value） | qres min/median/p90/max |
|---|---|---|
| 默认 DASSP OMP4 | 1:1.45e-1, 2:1.00e-1, 5:2.16e-2, 10:1.47e-3, 20:8.42e-5, 30:5.43e-5, 50:7.14e-5, 70:8.62e-5, 90:2.59e-4, 100:2.65e-4 | 1.37e-6 / 2.49e-5 / 7.30e-5 / 9.70e-5 |
| Pulay a0.2 n16 Kerker1 OMP4 | 1:1.45e-1, 2:1.12e-1, 5:4.35e-2, 10:2.83e-3, 20:2.04e-5, 30:1.54e-5, 50:3.90e-5, 70:4.03e-5, 90:6.25e-5, 100:6.80e-5 | 3.02e-6 / 4.51e-5 / 8.83e-5 / 9.94e-5 |

观察：
- 默认 DASSP 的 drho 常在 20 步左右短暂降到 1e-4–1e-5，然后反弹到 1e-4–1e-3 平台；
- Pulay 在 20–40 步后进入 1e-5 平台，28/26 没有像 27 OMP1 那样继续下降；
- qres 的中位数约 2e-5–7e-5、最大约 1e-4，全部运行基本满足 `sc_thr=1e-4`；
  说明 qres 本身不是 drho 平台的主要原因，需继续分离 charge/magnetic/DMR
  残差。

## A.4 病态算例原始设置与结果

### A.4.1 三个病态变体（基于 27_Z，scf_nmax=80，OMP=4）

| 变体 | 修改 | BFGS wall/s | DASSP wall/s | BFGS ETOT/eV | DASSP ETOT/eV |
|---|---|---:|---:|---:|---:|
| overlap | 第二 Fe 位置 `0.51,0.51,0.51` → `0.05,0.05,0.05` | 23.52 | 21.26 | -6455.377153 | -6455.376859 |
| smear | `smearing_sigma 0.01 → 1e-4` | 84.93 | 49.25 | -6777.658311 | -6777.651877 |
| infeasible | z 目标 `±2.0 → ±2.9` | 19.90 | 6.87 | -6777.531154 | -6777.531139 |

补充：
- overlap 两人工原子相距很近，投影严重重叠；DASSP 约束 79/79 外步 qres<1e-4，
  最终 λ `[-1.36124,1.36179]`；BFGS ELPA 1496 次，DASSP diag 944 次。
- smear 1e-4 是极小展宽/小 gap：
  - BFGS 内层 `Step` 总数 1913，均值 24.2/外步、最大 100，65/79 内层收敛，
    14 个外步达到 nsc 上限；ELPA 14992 次、cal_mw 3747 次；
  - DASSP dense Newton 总日志 568 行、均值 7.19、最大 15，实际 `eval_q`
    ≈3084 次（diag_hegvd/4），21/79 外步 qres 失败，最大 0.517，末步恢复
    8.4e-6；但墙钟仍 49.25 vs 84.93 s。
- infeasible ±2.9：DASSP 23 个外步即 `#SCF IS CONVERGED#`，BFGS 跑满 80 步；
  DASSP λ `[-0.02966,0.03036]`，Mi `2.89997/-2.90006`，drho `8.18e-7`。

## A.5 加速实现与 BFGS/DASSP 迭代结构细节

### A.5.1 DASSP dense-λ 内层流程（伪代码）

```
for outer iter > 1:
  build Hk, Wk for current outer density H (tilde basis L^-1 H L^-H)
  lam = previous outer lambda (warm start)   # unless env DENSE_WARM=0
  J = cached J from previous outer if valid  # else finite difference at nit0
  eval_q(lam):
    for each k:
      Heff = Hk + sum_a lam_a Wk_a
      diagonalize Heff -> ev_raw, V
      ev_phys = ev_raw / wk
    find global mu by bisection so sum_k wk sum_i f(ev_phys, mu) = N_e
    build D_k = sum_i f_i V_i V_i^H
    Q_a = sum_k Tr(Wk_a D_k)
  Newton/Broyden:
    res = Q - target; if max|res| < sc_thr stop
    solve J delta = -res with GramSolve; line search Q(lam+alpha delta)
  final lambda_ = lambda_dense
  cal_mw_from_lambda(0)  (full KS solve under H+lambda updates psi/DM/DMR)
  update_psi_charge(lambda,...)
  if WRITE_DENSE_DM: overwrite DMK with dense Yk constrained density
```
- 关键点：dense 内层只冻结当前 H 做约束子问题；外层 H 依赖混合后的密度，
  因此仍有外层固定点/极限环问题。

### A.5.2 自定义外层 Pulay 实现细节（`chgmixing.cpp`）

```
dassp_outer_mix_rho(Charge& chr, Charge_Mixing* p_chgmix, iter, drho):
  parse mode/alpha/alpha_mag/mag_mix/kerker/safeguard/ndim/period/reg
  if safeguard and drho growth > restart_ratio: reduce alpha_scale,
      clear history, restart_count++
  if drho drops: slowly increase alpha_scale (max 1.5)
  x_in = chr.rho_save[1..nspin], x_out = chr.rho[1..nspin]
  f = x_out - x_in
  if Kerker enabled: p_chgmix->precondition_rho_real(f.data())
  switch mode:
    off: commit x_out
    damped: x_new = x_in + alpha[chan] * f
    pulay:
      push (x_in, f) into history (max ndim)
      build Gram B_ij = <f_i,f_j> (charge+magnetic or charge-only)
      solve [B+reg*diag, 1; 1^T, 0] [c,lambda] = [0,1]
      if singular or |c|>1000: clear history, fallback damped
      x_new = sum_i c_i x_in_i + alpha[chan] * sum_i c_i f_i
    periodic_pulay: same but damped on non-period steps
    split_pulay: separate charge/magnetic Gram and coefficients
    lowrank: smaller ndim (4), stronger reg (1e-6)
  commit: copy old output to rho_save, write x_new to rho,
          real2recip(rho -> rhog) for all spins
```

### A.5.3 Kerker/safeguard 语义

- `precondition_rho_real` 调用现有 `Charge_Mixing::Kerker_screen_real`；
  该函数在 `mixing_gg0`/`mix_gg0_mag` 与 `mixing_beta` 参数控制下对
  charge/mag 通道做 G-space filter；当前 27 输入 `mixing_gg0=1`，
  `mixing_gg0_mag=0`，因此只预条件电荷通道，磁通道不筛。
- `safeguard` 默认 `RESTART_RATIO=4.0`；non-finite 或增长超过 4× 才清空
  Pulay 历史并减半步长；1.2×–4× 之间只轻微降低 alpha_scale，不再频繁清历史。
  早期 `ratio=1.5` 导致 27_Z 出现 9 次 restart、破坏加速，已改为 4.0。
- 注意：Kerker 对 27_Z 并非单调有益：OMP1 收敛配置要求 `Kerker=0`；
  28/26 在有 Kerker 时 drho 更低，显示体系/通道相关。

## A.6 控制实验与诊断的更多细节

### A.6.1 28_XY 无约束与 smearing 控制

- 无约束 BROYDEN：
  - INPUT 删除 `sc_lambda_strategy`，`sc_mag_switch 0`，其余不变；
  - 100 步未收敛，drho min `6.99e-5`、last `1.66e-4`，ETOT
    `-6777.827719 eV`；
  - `mixing_type pulay` 改法：min `6.26e-5`、last `1.27e-4`，ETOT 未列为
    收敛结果。
- smearing=0.03 + DASSP Pulay（Kerker1，alpha0.2，n16）：
  - 100 步 drho min `6.61e-6`、last `9.31e-6`，仍未达 `1e-6`；
  - ETOT `-6777.866032 eV`（注意与标准 smearing 0.01 的 ETOT 不可直接比）。

### A.6.2 `ABA_DASSP_DIAG_MAG` 磁漂移（28_XY）

- 计算方式：`in=(I(rho_save[1]),I(rho_save[2]),I(rho_save[3]))`，
  `out=(I(rho[1]),I(rho[2]),I(rho[3]))`，`I` 为 `Charge::cal_rho2ne` 积分；
  本 AFM 体系净磁矩目标总和为 0，因此数值接近 0，漂移用于观察非零偏离。
- 默认 Broyden：前几步 `iter1 out=(-0.05066,...)`，末步 `out` 约
  `(1.7e-4, 2.2e-3, 3.5e-2)`，in/out 最大差 `0.0944`，末步 `0.0246`，
  中位 `6.39e-3`；
- Pulay a0.2 n16 Kerker1：最大差 `0.0507`，末步 `3.12e-4`，中位
  `2.06e-4`；显著更接近约束输出。

### A.6.3 dense-constrained DM 写回

- 代码逻辑：在 dense-λ 结束后 `Yk` 保存最终 tilde constrained density；
  `cal_mw_from_lambda(0)`/`update_psi_charge()` 先按常规更新 KS 波函数；
  若 `ABA_DASSP_WRITE_DENSE_DM` 设置，则：
  ```
  tmp = Linv^H * Yk
  D_AO = tmp * Linv
  DMK[i,j] = wk * D_AO[j,i]
  dm.cal_DMR(); cal_mi_lcao(0)
  ```
  输出 `[dassp-inner] dense-write Mi: ...`。
- 结果：27/28/26 drho min `2.31e-6/9.81e-6/2.76e-6`，ETOT
  `-6777.701029/-6777.701022/-6777.701371 eV`；28_XY x 约束
  `2.00000/-1.99997`，明显比默认路径精确；但仍未达 `1e-6`，且多一次
  dense->DMK 变换和最终 KS 冗余。

### A.6.4 DMK-space damped 外层混合原型

- 代码位置 `ESolver_KS_LCAO::iter_finish`（在调用 `ESolver_KS::iter_finish`
  前）：当 `ABA_DASSP_OUTER_DMK=1` 时，取 `dmat.dm->get_DMK_vector()`，
  保存前两外步输入 DMK；从 iter>=3 对 `dmk` 做
  `x_new = x_in + alpha(x_out-x_in)`，写回 DMK 后 `cal_DMR()`、
  `dm2rho(get_DMR_vector())`、`real2recip` 同步 rho/rhog；同时
  `chgmixing_ks` 检测到 DMK mode 时跳过 rho 混合。
- 27_Z 结果：alpha=0.2 ETOT `-6775.763338 eV`、drho min `4.81e-2`、
  last `1.45e-1`；alpha=0.4 ETOT `-6778.969916 eV`、drho last `4.38e-1`、
  qres max `0.256`；droplet 呈 λ 符号交替振荡。说明仅 damped DMK 与无
  Kerker/历史的 damped rho 同型失稳，不能否定 DMK Pulay+预条件路线。

## A.7 代码改动/测试命令的逐项复现信息

### A.7.1 标准对比复现命令（27/28/26 与 BFGS）

```bash
# 输入来自 tests/17_DS_DFTU/{27,28,26}
# 复制 INPUT/STRU/KPT -> 工作目录；将 pseudo_dir/orbital_dir 改绝对路径
# 追加 sc_lambda_strategy bfgs|dassp；scf_nmax=100
cd <workdir>
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
  /root/abacus-develop/build_fix_cpu/abacus_basic_para > scf.out 2>&1
```

### A.7.2 27_Z 最佳联合收敛（OMP=1）

```bash
ABA_DASSP_OUTER_MIX=pulay \
ABA_DASSP_OUTER_ALPHA=0.2 \
ABA_DASSP_OUTER_NDIM=16 \
ABA_DASSP_OUTER_KERKER=0 \
ABA_DASSP_OUTER_SAFEGUARD=0 \
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  /root/abacus-develop/build_fix_cpu/abacus_basic_para
```

### A.7.3 28/26 自定义 Pulay（OMP=4）

```bash
ABA_DASSP_OUTER_MIX=pulay ABA_DASSP_OUTER_ALPHA=0.2 \
ABA_DASSP_OUTER_NDIM=16 ABA_DASSP_OUTER_KERKER=1 \
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
  /root/abacus-develop/build_fix_cpu/abacus_basic_para
```

### A.7.4 AB测试/负结果环境

- 默认（对照）：不设任何 `ABA_DASSP_OUTER_*` 环境变量；
- direct：`ABA_DASSP_OUTER_MIX=off`；
- damped：`ABA_DASSP_OUTER_MIX=damped ABA_DASSP_OUTER_ALPHA=0.4`；
- periodic：`ABA_DASSP_OUTER_MIX=periodic_pulay ABA_DASSP_OUTER_ALPHA=0.4
  ABA_DASSP_OUTER_PERIOD=3`；
- split：`ABA_DASSP_OUTER_MIX=split_pulay ...`；
- lowrank：`ABA_DASSP_OUTER_MIX=lowrank ABA_DASSP_OUTER_NDIM=4
  ABA_DASSP_OUTER_REG=1e-6`；
- dense DM：追加 `ABA_DASSP_WRITE_DENSE_DM=1`；
- DMK damped：`ABA_DASSP_OUTER_DMK=1 ABA_DASSP_OUTER_DMK_ALPHA=0.2`；
- 强制 fallback：`ABA_DASSP_OUTER_FALLBACK_ITER=40`；
- 磁漂移诊断：`ABA_DASSP_DIAG_MAG=1`。

## A.8 关键未解决问题与实现风险（直接列出）

1. **28/26 的 drho 平台根因尚未闭合**：
   - 28/26 无约束 legacy 自身在 100 步也不能 `drho<1e-6`；
   - 自定义 Pulay 已把 drho 降到 1e-5 级，但 200 步仍平台；
   - 需要继续做 charge/magnetic 分量 drho、DMR/rho 一致性、Kerker/alpha_mag/
     目标参数的系统消融，并构造真正可达的收敛控制组。
2. **外层约束感知投影不完整**：
   - `ABA_DASSP_OUTER_MIX=...` 主要混的是 `chr.rho`（四分量）；
   - DASSP 约束定义在 DMK/DMR 上的 `Q=Tr(W DMK)`，混合 rho 不保证混合后约束；
   - `mixing_dmr` 在 DASSP 下因 `chgmixing_ks_lcao` skip 未初始化；
   - DMK damped 首版不稳定，需 DMK Pulay + 预条件/约束投影。
3. **dense Newton 全局化不足**：
   - smear 1e-4 早期 21/79 外步 qres 失败（max 0.517）；
   - 当前仅 `Broyden+线搜索+跨外层 J cache`，缺解析 χ₀/trust-region/
     Levenberg 全局化。
4. **A6/A8 数据缺失**：
   - DASSP 内层仅暴露 `Q(λ)`/局部 `J_λλ` 和最终 λ；
   - 外层没有 `R_xλ=∂Q/∂x`、`R_xx`，无法真正构造 Schur 补；
   - 需要把 tilde `D/Linv/W` 或响应映射写入外层 state。
5. **线程/确定性**：
   - OMP=4 未收敛路径的 ETOT/drho 轨迹与 OMP 线程数相关；
   - 所有“收敛”声明必须同时给 OMP=1 结果；
   - ELPA/genelpa 在 LCAO nspin4 已知存在线程相关本征值差异。
6. **工程化**：
   - 当前工作区未提交修改很大（17 个源文件，约 5k+ 行 diff，多个未跟踪
     文档）；建议尽快 checkpoint/拆分；
   - 环境变量实验模式尚未 INPUT 化/文档化到 input-main；
   - 无新增 CI/单元测试覆盖；`tools/dassp_solver_test` 尚未在本轮重跑；
   - 部分旧文档/综述仍有“DASSP 跳过混合/直接固定点”旧表述，需要统一清理
     （综述已追加勘误）。

---

# 附录 B：算法机制与测试结果的深入对比分析

本附录不只列结果，而是对每个算法的假设、观察、失败机理、跨算例对比和
可迁移结论做分析。除非特别说明，数据来自上文的同一批 OMP=4 / OMP=1 运行。

## B.1 分析前提：怎样正确解读这些对比

### B.1.1 “固定预算成本”不是“到收敛成本”

标准 `27/28/26` 输入设置 `scf_nmax=100`、`scf_thr=1e-6`。legacy BFGS
在 100 步内全部未收敛；DASSP 默认也未收敛；27_Z 只有自定义 Pulay 在
OMP=1 下真正达到 `drho<1e-6`（60 步）。因此：

- 100 步下的 wall time 比较的是“使用相同外步预算时，每步/每阶段的成本”；
- 它不能回答“谁先收敛”，也不能用末步 ETOT 直接作为收敛能量精度；
- 对 27_Z 自定义 Pulay 的 `31.08 s / 60 步 / drho=7.81e-7` 才是真正
  “到联合收敛”的有效数据点（但仍只有 OMP=1 确定性）。

### B.1.2 OMP/ELPA 非确定性对结论的影响

- OMP=4 下同一 28_XY DASSP 配置在不同轮次/不同构建可出现
  `ETOT=-6777.6985`、`-6777.7018`、`-6777.698` 等 1e-3 eV 级差异，
  且 drho 轨迹不同；OMP=1 时 28_XY DASSP/BFGS ETOT 差仅 ~1e-4 eV。
- 原因是这些帧的外层密度远未收敛，线程相关的 ELPA 本征值/本征向量差异会
  改变后续非线性路径；28/26 的约束又包含 x/y/xyz 分量，对路径更敏感。
- 因此：
  - 正确性（ETOT/Mi/qres）统计优先用 OMP=1；
  - OMP=4 只能作为效率量级参考，并需重复样本/记录方差；
  - 未收敛路径上的微小 ETOT 差不能用来判断算法优劣。

### B.1.3 qres 与 drho 必须是两个独立指标

所有标准/病态测试的关键共同发现是：
`qres < sc_thr`（内层固定-H 约束子问题满足）不蕴含外层 `drho < scf_thr`。
原因：
- `qres` 度量的是当前外步冻结 H 下 `Q(λ)=target` 的误差；
- `drho` 度量的是“输入的混合密度”与“在 H[输入] 上求解得到的约束输出密度”
  之间的固定点残差；
- 即使每步都能精确投影到约束流形，若外层密度映射 `G_DASSP` 的谱条件差
  （电荷晃动、磁性软模、假带隙、非收缩），`drho` 仍会形成平台/极限环。
- 因此 A0 联合门控和分别打印 `density_ok/constraint_ok` 不是形式要求，
  而是必需的验收语义；否则会被 `qres` 完全掩盖外层失败。

## B.2 标准与病态算例的跨算法对比

### B.2.1 成本结构对比：为什么标准算例优势不显著

以 27_Z OMP=4 为例（见明细表）：

- **共同固定成本**：外层网格势 `Veff::contributeHR` 约 11.0 s、`dm2rho`
  约 7.4 s、外层 `cal_veff` 约 0.7 s；合计约 19 s。DASSP 无法从结构上
  消除这些项，因为每个外步仍需由混合密度构建 H、做密度矩阵到实空间积分。
- **BFGS 的可压缩成本**：HSolver/ELPA 相关 4.41 s + `cal_mw` 包装等
  17.55 s 内嵌在 HSolver 中；`updateHk` 12.47 s 中额外 ~1.3 s 来自
  1424 次内层调用。
- **DASSP 的替代成本**：ELPA 降到 1.15 s（HSolver 1.22 s），但新增
  `diag_hegvd` 2.33 s + “other”增量约 1.2–2.9 s（λ 构建/占据/二分/
  Newton/约束包装等）；
- 结果是总 wall 26.39 vs 26.73 s（几乎相等）。这说明在固定外层数下，
  **DASSP 不是免费加速**，而是把完整 ELPA 求解换成小而多的固定-H dense
  对角化；只有内层试探很多或约束病态时净收益才明显。

### B.2.2 迭代次数对比：为什么次数相近但成本不同

标准 27/28/26：

- BFGS 内层 `Step (Outer--Inner)` 总数 227/256/272（均值 2.29/2.59/2.75，
  最大 9），每个 Step 可产生多个 `cal_mw_from_lambda`（355/413/445 次），
  对应 ELPA 1424/1656/1784 次；
- DASSP dense 日志 `nit` 总数 213/273/240（均值 2.15/2.76/2.42，
  最大 9/9/10），实际 `eval_q` 约 `diag_hegvd/4 = 320/382/360` 次；
- 所以两者的“λ 试探次数”是同量级（约 3–4.5 次/外步），不是 DASSP 迭代
  次数大幅减少；差异来自：
  1. BFGS 每次试探是 HSolverLCAO 完整 KS 求解（含 `updateHk` + ELPA +
     DMR/包装）；
  2. DASSP 每次试探是固定-H tilde 空间的 dense Hermitian 对角化 + 占据
     计算，不重建 Hk、不走 ELPA；
  3. DASSP 仅保留每外层一次最终 KS 求解，因此 ELPA 从 1424/1656/1784
     降到 400（100 外步 × 4 k），约 0.22–0.28×。

### B.2.3 病态算例对比：何时 DASSP 真正赢

- **overlap**：BFGS 内层试探 373 次/ELPA1496，DASSP eval_q 236 次/diag944；
  wall 23.52→21.26 s（1.11×），ETOT 差 2.9e-4 eV，双方约束均可保持。
  收益有限，因为 BFGS 本身没有爆炸，且共同成本仍主导。
- **smear 1e-4**：BFGS 内层严重恶化到 1913 Step（均 24.2，14 个外步
  用满 100），trial=3747、ELPA14992、wall84.93 s；DASSP dense Newton
  568 行（均 7.19），实际 eval_q≈3084，diag12336，wall49.25 s（1.72×）。
  虽然 DASSP 稠密对角化总时间高达 22.64 s（反复线搜索），仍远低于 BFGS
  的 ELPA 43.26 s + 额外 H 构建。该场景是最能体现“内层完整 KS 次数
  爆炸 vs 固定 H 稠密试探”收益的对照。
- **infeasible ±2.9**：DASSP 只有 24 个 SCF 外步就收敛（BFGS 80 步）；
  DASSP wall6.87 vs BFGS19.90 s（2.90×），H 构建9.89→2.92 s、dm2rho
  6.08→1.80 s、ELPA2.05→0.28 s。这里是**外层收敛速度 + 单次成本**双重
  收益，但主要原因是目标/路径使 DASSP 提前收敛，不能简单外推到一般目标。

### B.2.4 正确性对比：ETOT/Mi/轨迹

- 在 OMP=1 标准对照中 ETOT 差：27_Z 3.4e-4 eV、28_XY 1.0e-4 eV、
  26_XYZ 2.5e-6 eV；差异与未收敛外层密度路径和约束内层近似一致，不能
  完全归因于算法误差。26_XYZ（6 个约束分量）反而最接近，说明约束数量
  并非误差单调来源。
- 病态中 ETOT 差：overlap 2.9e-4 eV、infeasible 1.5e-5 eV；
  smear 6.4e-3 eV（但两边 drho 5e-3–7e-3 都未密度收敛）。说明在未收敛
  帧上比较 ETOT 意义有限；应比较 Mi、qres、drho 收敛轨迹和最终收敛能量。
- dense DM 写回使最终 Mi 更精确（28_XY x=2.00000/-1.99997），但 drho
  平台仍在 1e-5；这证明“约束输出不够精确”不是平台唯一原因，外层混合/
  固定点谱仍是核心。

## B.3 逐算法深入分析（机制、证据、结论）

### B.3.1 A0 诊断与联合门控

**设计假设**：在无统一诊断前，运行可能把“内层 qres 达标”或“某一步
drho 偶然很小”误判为收敛；需要分别记录 density/constraint 状态和联合判据。

**观察与价值**：
- `[dassp-outer]` 显示标准默认 27/28/26 的 cons 几乎全 100/100，但 dens
  全 0/100；直接把问题定位到外层密度固定点；
- `[dassp-mag]` 28_XY 默认 in/out 磁漂移末步 2.46e-2、Pulay 降至
  3.12e-4；提供了“外层混合会改变约束磁密度”的直接量化证据；
- 联合门控避免在 drho 偶然低于阈值但 qres 不达标时错误结束。

**局限**：
- `[dassp-mag]` 用全胞积分磁矩，AFM 体系净总磁矩接近 0，对局部原子矩
  变化不敏感；后续需局部投影/onsite/Becke 分量诊断；
- 当前 `dassp-outer` 的 constraint_ok 取 dense qres，不是最终 KS 输出
  Mi 与 target 的差（28_XY 末 Mi 偏差 ~1e-4，而 dense qres ~3e-5），两者
  需要同时记录；
- 自动平台检测在 28_XY 未触发，说明简单 windows<2 不足以识别复杂
  振荡/平台。

### B.3.2 A1：Periodic Pulay / 自定义阻尼

**机制分析**：
- 直接固定点 `off` 等价于 Jacobi 迭代，无预条件、无历史加速；对电荷晃动
  和磁性软模的谱半径可 >1，实测 27_Z 发散到 ETOT -2979 eV、qres 也崩坏
  （说明约束与外层 mutually inconsistent）。
- damped alpha=0.4 只对低频残差做固定衰减，没有 Kerker/多割线信息；在
  27_Z 也快速发散（ETOT -6606 eV，drho 0.438），证明“只要加一点阻尼就
  稳定”不成立。
- Pulay/Anderson 用历史残差构建多割线近似逆 Jacobian；在 27_Z 把 drho
  从 3e-4 降到 5e-6（alpha0.2），并在 OMP=1/ndim16 下 60 步联合收敛。
  说明对标准 Fe₂，多割线历史有效消除了无预条件固定点的主要不稳定模式。
- **alpha 敏感性**（27_Z OMP=4，100 步）：alpha=0.1 last `9.1e-6`、
  0.2 last `4.9e-6`、0.4 last `4.5e-5`、0.6 last `1.3e-4`、
  1.0 last `6.95e-4`（qmax1.66e-4/cons99）。alpha 过大过冲，过小收敛慢；
  0.2 附近最佳，但不同体系/线程最佳值可能不同。
- **ndim 敏感性**：27_Z alpha0.2，ndim=4 last `6.55e-4`，ndim=8
  默认/16 分别明显更好（OMP1 n16 收敛）；历史太短无法充分估计低频软模。
- **periodic Pulay** 早期结果（period3，未加 Kerker）27_Z drho
  `3.69e-4`、28_XY `8.24e-4`，反而比 Pulay 差；可能因为线性步推进不足、
  Pulay 历史包含非外推步/无预条件、当前 `period` 调度未严格复现文献的
  “线性步衰减高频+周期外推”组合。因此该原型不能作为 Periodic Pulay
  有效性的否定证据，需正规化重试。
- **OMP 问题**：27_Z 同一配置 OMP4 早期曾 61 步收敛，后续构建/运行不再
  收敛（drho last 1e-5 级），而 OMP1 稳定 60 步收敛。说明当前未收敛路径
  的基态/谱对线程和舍入极敏感；OMP1 是可靠结论来源，OMP4 需重复统计。

### B.3.3 A3 Safeguard 与 A5 Kerker

**A3 分析**：
- 目的：防止 Pulay 系数/历史在残差突增时放大错误方向，并动态调节步长。
- 初版 `RESTART_RATIO=1.5` 把轻微非单调增长也当作故障，27_Z 出现 9 次
  restart，清空历史使 Pulay 退化到近似 damped，drho 反而卡在 1e-5–1e-4；
  改为 4.0 后 restart 0–1 次，轨迹接近无 safeguard 版本。
- 当前 `alpha_scale` 在 `drho>1.2 prev` 时乘 0.9，`drho<0.9 prev` 时乘
  1.05，最多 1.5、最少 0.2；该规则是启发式，未做严格窗口/能量校验。
- 结论：safeguard 的价值在于异常防护，不应在正常振荡区频繁破坏历史；
  未来应基于残差滑窗/能量模型而非单步比值。

**A5 Kerker 分析**：
- 现有 Kerker 在 G 空间对 charge 用 `gg/(gg+gg0)` 过滤、对磁通道由
  `mixing_gg0_mag`/`mixing_beta_mag` 控制；本测试 27 INPUT 中
  `mixing_gg0=1`、`mixing_gg0_mag=0`，因此只预条件电荷，不动磁化。
- 28/26 结果：无 Kerker `28_ker0` drho last `2.99e-4`、`26_ker0` last
  `1.33e-5`；有 Kerker `28_ker1` min `9.36e-6`/last `1.91e-5`、
  `26_ker1` min `1.09e-5`/last `6.80e-5`。Kerker 对 28 的降低最明显，
  说明 28 的电荷晃动是主要成分之一；对 26 帮助较小（可能磁性软模
  主导）。
- 27_Z 例外：Kerker1 OMP4 last `1.60e-5`、OMP1 100 步未收敛；Kerker0
  OMP1 60 步收敛到 `7.81e-7`。可能因为 27 单 z 约束的电荷/磁耦合与
  28 不同，Kerker 改变了路径并导致落入更慢模式；这提示不能全局默认
  Kerker=1 而不做体系消融。
- Kerker 本身耗时很低（`Charge_Mixing` timer ~0.27 s/100 步），成本不是
  问题，问题是如何与约束切空间/磁化软模匹配。

### B.3.4 A2 约束感知混合：为什么简单方案失败

**设计动机**：DASSP 约束 `Q_a=Tr(W_a DMK)` 是密度矩阵的线性函数。若外层
混合的是 `rho=dm2rho(DMR(DMK))`，混合后的磁化密度/DMR 可能偏离约束；
每步 DASSP 重新投影虽然恢复 qres，但输入 H 的密度不在约束流形上，形成
持续的“混合破坏约束 → 内层再投影”循环，表现为 drho 平台。

**四个原型的对比**：

1. `MAG_MIX=0`（只混电荷、磁输出保持不变）：
   - 27_Z ETOT 从 -6777.70 变到 -6777.86，drho 2.4e-3 起、末 5e-3；
   - 说明完全关闭磁通道混合会破坏电荷-磁耦合响应，收敛到不同状态/路径，
     而不是实现“约束投影”。
2. `MAG_MIX=0 + WRITE_DENSE_DM`（输出磁由 dense 可行解给出）：
   - 27_Z drho last 1.53e-2，28_XY last 5.85e-3；仍失败；
   - 证明仅保持/写回磁输出不够，**电荷通道与 H 的一致更新**同样需要混合。
3. `WRITE_DENSE_DM`（正常混合 rho，但最终输出改为 dense 可行 DM）：
   - 28_XY x 约束达 `2.00000/-1.99997`（比默认更精确），drho min
     9.81e-6（比默认 3.97e-3 好很多，但仍在 1e-5 平台）；
   - 说明约束可行性可精确实现，但外层 map 本身仍有 ~1e-5 固定点残差/噪声；
     同时仍有冗余最终 KS，成本高。
4. `DMK damped`（直接混 DMK 后 dm2rho 同步）：
   - alpha0.2/0.4 均发散（ETOT -6775.8/-6779.0、drho 0.15/0.44）；
   - 因为只有 damping 而无 Kerker/Pulay/切向预条件；这是“变量选择”与
     “混合算法”混淆的失败，不能证明 DMK 变量无用。
- **线性约束分析**：DASSP 约束对 DMK 是线性的，若所有历史输出 DMK 都
  近似可行且系数和为 1，则线性混合在理论上近似保持 Q=target；但当前
  输出 DMK 的 Mi 误差 ~1e-4、初始入轨/unconstrained 步骤、以及 DMK 混合
  与 psi/H 的同步问题使实际轨迹不稳定。需要把“混合变量”和“约束投影”
  分开定义：DMK Pulay/Anderson（多割线）+ 约束法向投影 + 正确代价评估。
- 当前代码实际未初始化 `mixing_dmr`（`chgmixing_ks_lcao` 被 DASSP 跳过），
  DMK/DMR 混合还缺完整基础设施；这是 A2 未闭合的主要工程原因。

### B.3.5 A6 lowrank / A7 split_pulay：失败原因

**A6**：
- 实测 `lowrank`（ndim4/reg1e-6）三例 drho last `7.2e-5–7.9e-5`，劣于
  完整 Pulay ndim16（1e-5 级）；历史秩不足无法表示低频谱软模的多割线
  修正，强正则化又压低有效步长。
- 理论上 Anderson 本身已经是“低秩（历史长度 m）近似逆 Jacobian”；真正
  A6 的增量必须来自 DASSP 内层响应 χ₀/J 向密度残差空间的映射，而当前
  `J_λλ` 只是约束空间的 m×m 矩阵，不能直接当 rho 空间预条件。
- 需要计算/估计 `R_xλ=∂Q/∂x` 或通过有限差分/Krylov 构造外层 Jacobian
  的 Schur 补；这是 A6/A8 的共同前置。

**A7**：
- split_pulay 把 charge 和 magnet 残差分别做系数求解，结果三例 drho
  退化到 `2e-3–4e-3`，比统一 Pulay 差 2 个量级；说明电荷与磁化残差的
  线性响应耦合强，独立外推会破坏抵消关系/产生相位误差。
- 真正 Gonze 分解是在势/权函数表示把残差分解为约束方向与正交补空间，
  而不是在实空间把 rho[0] 与 rho[1..3] 分成两个独立残差；当前实现只是
  概念验证，失败符合预期。

### B.3.6 A8 KKT 与 A9 fallback

- A8 当前只有诊断/门控，还没有 KL 耦合更新；把“density_ok 且 constraint_ok”
  作为接受条件还不是算法。完整 KKT 需要：
  - 外层变量 x（rho/DMR）与 λ 的残差 `R_x, R_λ`；
  - `R_λλ` 可由 dense J 得到，但 `R_xλ`/`R_xx` 需要响应计算；
  - Schur 补/trust-region 线搜索。
- A9 的 forced fallback 证明切换逻辑可用（28_XY iter40 切回 legacy，
  ETOT 恢复），但自动 plateau 检测未触发；原因是 28 的 drho 窗口在
  20 步内仍变化大于 2×，简单 min/max 条件不适用。需要滑窗斜率/周期/
  能量联合检测，且 A9 只能保证“失败可退出/回退”，不保证收敛。

## B.4 跨测试对比：稳定性、成本与适用域的综合结论

### B.4.1 算法效果分级（按目前证据）

| 级别 | 方案 | 证据 |
|---|---|---|
| **有效（确定性）** | A1 Pulay alpha0.2 ndim16（27_Z OMP1，Kerker0/sg0） | 60 步，drho 7.81e-7，ETOT 与 BFGS 差1.3e-4 eV |
| **有效但未达阈值** | A3/A5 Pulay+Kerker（28/26） | drho 从 1e-3 级降至 ~1e-5 级，但 100/200 步未过 1e-6 |
| **有帮助但有代价** | dense DM 写回 | 28 x 矩精确，drho min~1e-5；冗余 KS，成本未降 |
| **稳定性原型** | safeguard/fallback/joint gate | 机制跑通，阈值需标定 |
| **负结果/前提不足** | off、damped、MAG_MIX=0、split_pulay、lowrank、DMK damped | 发散或 drho 退化；缺预条件/切空间映射/历史 |
| **未形成原型** | 完整 A6 χ₀-Schur、A8 KKT | 缺 R_xλ/R_xx 数据流 |

### B.4.2 成本—收敛性的核心矛盾

- 固定外步时，DASSP 的标准算例 wall 与 BFGS 几乎相等，原因是：
  `Veff`+`dm2rho` 等外层成本占 ~19 s（70% 左右），DASSP 只压缩了 ELPA
  4–5 s，却又增加 dense diag 2.5–2.9 s + λ 控制 ~1–3 s；
- 因此若要让 DASSP 在外层 SCF 上体现明显优势，必须：
  1. 降低外层迭代次数（Pulay/约束感知混合），或
  2. 减少固定成本（缓存 Linv/Wk、减少 Hk 重建、解析 χ₀），或
  3. 在 inner 试探爆炸的场景发挥优势（smear/infeasible 已证明）。
- 当前 27_Z OMP1 收敛配置 wall 31.08 s（60 步） vs 原 100 步 27 s；
  单步成本因为 OMP1 较高，但“到收敛”总成本优于 100 步未收敛默认路径；
  需要与 BFGS 在同一收敛控制组上做最终比较。

### B.4.3 外层收敛的机制结论

1. **无预条件的直接映射/阻尼不足以稳定约束 SCF**：`off`/damped 发散，
   说明固定点谱存在强不稳定/近零模；多割线历史 + Kerker 是有效的稳定
   手段，但需要对体系和通道调参。
2. **混合变量的约束一致性是 28/26 平台的关键嫌疑**：rho 混合改变
   magnetic density（默认漂移 2e-2，Pulay 降至 3e-4），但 28/26 仍在
   1e-5；说明除了“混合污染约束”还有底层无约束 legacy 也很难收 1e-6
   的输入/网格/展宽因素，二者叠加形成平台。
3. **dense 内层和 outer 固定点应解耦调试**：qres<1e-4 并不能保证外层
   收敛；下一步应把外层变量、约束投影、响应信息和多解/分支检测分别
   做成可独立验证的模块，而不是继续在一个 Pulay 参数上试错。

## B.5 基于分析的优先决策

1. **保留**：A0 联合诊断/门控、A1 自定义 Pulay（可配置 Kerker/alpha/ndim）、
   A9 forced fallback；这些已有可复现正向价值。
2. **继续开发**：A2 的真正 DMR/DMK 约束投影 + Pulay/Anderson + 预条件
   （不是 damped 无历史）；同时先构建可达的收敛控制组（比如明确调整
   `scf_thr`/smearing/kmesh 的目标，使 legacy/dassp 都能到达）。
3. **先补基础设施再做**：A6/A8（暴露 `R_xλ/R_xx`、dense χ₀ 到外层切向
   mapping）；否则只会在实空间 rho 上做无效参数化。
4. **暂不作为主线**：在 rho 空间拆分 charge/magnetic 的 A7 原型、低秩
   历史过短的 A6 原型、无预条件的 DMK damped；保留为负对照。
5. **验收策略**：每次新算法必须同时报告：
   - OMP=1 确定性联合收敛（drho∧qres）轨迹；
   - OMP=4 重复成本/方差；
   - 端点 ETOT/Mi 与收敛 legacy 参考的差；
   - 失败类型（发散/平台/振荡/瞬态 qres/分支/线程噪声）及触发条件。
