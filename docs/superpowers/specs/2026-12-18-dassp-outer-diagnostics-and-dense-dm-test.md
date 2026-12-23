# 2026-12-18 DASSP 外层诊断（磁密度一致性）与 dense constrained DM 写回尝试

## Test plan
1. 按下一阶段计划 Phase 0/1 增加外层磁密度一致性诊断：
   比较每个外步 mixed input spin density (`chr.rho_save[1..3]`) 与 DASSP
   constrained output density (`chr.rho[1..3]`) 的积分磁矩漂移。
2. 按 Phase 2/A2 尝试将 DASSP dense-λ 求解得到的最终可行 tilde 密度 `Yk`
   直接写回 DMK/DMR（`ABA_DASSP_WRITE_DENSE_DM=1`），测试在外层混合下是否能
   减少约束漂移并改善 27/28/26 的密度收敛。
3. 所有测试用标准 `27_Z/28_XY/26_XYZ`，`scf_nmax=100`、`scf_thr=1e-6`、
   OMP=4；自定义 Pulay 配置为 `alpha=0.2 ndim=16 Kerker=1 safeguard=1`。

## Test setup
- 新增诊断开关 `ABA_DASSP_DIAG_MAG=1`：在 `hamilt2rho_single` 末尾输出
  `[dassp-mag] iter=... in=(...) out=(...)`（本征自旋密度积分；AFM 体系净磁矩
  接近 0，用于观察漂移幅度）。
- 新增实验开关 `ABA_DASSP_WRITE_DENSE_DM=1`：在 `run_dassp_lcao_inner` 最终
  KS 更新之后，用 dense 解 `Yk` 通过 `D_AO=Linv^H Yk Linv`、`DMK=wk*D_AO^T`
  覆盖 DMK 并 `cal_DMR()`/`cal_mi_lcao()`；默认关闭。

## Results
### 磁密度 in/out 漂移（28_XY）
| 混合方式 | max 积分磁矩漂移 | 末步漂移 | 中位漂移 |
|---|---:|---:|---:|
| 默认 `mix_rho`（Broyden） | 0.0944 | 0.0246 | 6.39e-3 |
| 自定义 Pulay a0.2 n16 Kerker1 | 0.0507 | 3.12e-4 | 2.06e-4 |

- 自定义 Pulay 显著降低 mixed-input vs constrained-output 的磁密度漂移，
  但并未消除 28_XY 的 drho 平台（约 `1e-5`）。

### dense-constrained DM 直接写回（OMP=4，100 步）
| 算例 | wall/s | ETOT/eV | drho min | drho last | qres max | 末步 dense Mi |
|---|---:|---:|---:|---:|---:|---|
| 27_Z | 28.00 | -6777.701029 | 2.31e-6 | 6.99e-6 | 9.83e-5 | z `1.99994/-2.00005` |
| 28_XY | 28.89 | -6777.701022 | 9.81e-6 | 2.89e-5 | 9.97e-5 | x `2.00000/-1.99997`，y `-1.6e-5/-5.0e-5` |
| 26_XYZ | 29.07 | -6777.701371 | 2.76e-6 | 3.65e-5 | 9.79e-5 | 三分量 `≈±1.1550` |

- 写回 dense 可行密度后，28_XY 的 x 约束达到 `2.00000/-1.99997`（比原路径
  `1.99992/-2.00005` 更精确），26_XYZ drho 最低降到 `2.76e-6`；
- 但三者仍高于 `scf_thr=1e-6`，说明 28/26 的平台不完全是“最终 KS Mi 小偏差”
  导致，仍存在外层密度/混合器或其它自由度上的限制。
- 同时计算仍执行最终 KS 更新，因此该写回增加额外 DMK/DMR 计算但未减少成本；
  若采用此路线后续需跳过冗余最终 KS solve 或设计专门的 constrained output 路径。

## Analysis
1. 磁密度漂移诊断支持“默认 Broyden/Pulay 混合 rho 会改变约束磁密度”的假设，
   自定义 Pulay 能显著减小该漂移；但它不是 28/26 平台的唯一原因。
2. dense DM 写回证明了可行性投影可精确到 `~1e-5` 量级，但 drho 平台仍在
   `1e-5–3e-5`，下一步需做：
   - 外步密度残差分解（charge vs magnetic vs DMR/rho consistency）；
   - 约束切空间混合（A2 真正实现）而非仅直接写回；
   - 检查该平台是否由磁性软模/Kerker 缺失或 28/26 约束本征空间近简并造成。
3. 由于写回版本仍执行最终 KS solve，当前成本没有下降；后续若验证有效，需
   与 DASSP 内层最终求解路径合并，避免重复 KS + dense 计算。

## Next steps
1. 在 28_XY/26_XYZ 上加入 charge/magnetic 分量分离的 drho 及 DMR/rho 一致性
   诊断，并测试不同 Kerker/alpha_mag/ndim 与 `sc_thr` 组合；
2. 实现真正的约束切空间投影混合（A2）：混合后投影约束、DMR/rho 同步；
3. 评估 dense DM 写回路径的最终 KS 冗余，必要时合并为单次 constrained output；
4. 继续 A6/A8 的响应预条件/KKT 原型，完成 Phase 2/3 验收。

## Control follow-up (same round)

### Unconstrained 28_XY control
To check whether `scf_thr=1e-6` is reachable on this test system outside DASSP,
`28_LCAO_DS_S4_XY` was rerun with `sc_mag_switch=0` (no constraint), OMP=4,
100 steps:
- `mixing_type broyden`: drho min `6.99e-5`, last `1.66e-4`, ETOT
  `-6777.827719 eV`, NOT CONVERGED;
- `mixing_type pulay`: drho min `6.26e-5`, last `1.27e-4`, NOT CONVERGED.

The unconstrained legacy SCF on this Fe₂/input setup itself does not reach
`drho<1e-6` in 100 steps, so the 28_XY/26_XYZ `1e-6` plateau is partly a
legacy input/SCF convergence issue rather than a DASSP-only defect; DASSP
Pulay (drho ~`1.9e-5`) is already lower than the unconstrained legacy control.

### Smearing control for 28_XY
With DASSP Pulay `alpha=0.2 ndim=16 Kerker=1`, `smearing_sigma=0.03` (instead
of 0.01): wall ~28.2 s, drho min `6.61e-6`, last `9.31e-6`, qres max
`9.56e-5`, ETOT `-6777.866032 eV`; still not `drho<1e-6` in 100 steps.
This further indicates a residual floor/limit behavior of the underlying SCF
setup; future correctness/efficiency comparisons should define a converged
control explicitly (relaxed criterion or tuned smearing/kmesh/target) rather
than assume the stock test must reach `1e-6`.

### A2 charge-only + dense constrained DM
With `MAG_MIX=0` + `WRITE_DENSE_DM=1` (charge mixed; magnetic output written
from dense constrained density):
- 27_Z: drho min `2.38e-3`, last `1.53e-2`, ETOT `-6777.903982 eV`;
- 28_XY: drho min `2.30e-3`, last `5.85e-3`, ETOT `-6777.857025 eV`.
Still negative; simply preserving/outputting constrained magnetic rho while
mixing only charge is insufficient, confirming the need for a proper DMR/tangent
constraint-preserving mixing formulation rather than component masking.

## DMK-space damped mixing prototype (same round)

A first A2 attempt was added on the density-matrix variable:
`ABA_DASSP_OUTER_DMK=1`, `ABA_DASSP_OUTER_DMK_ALPHA=0.2/0.4`. In
`ESolver_KS_LCAO::iter_finish` the constrained DMK is damped-mixed, `cal_DMR()`
and `dm2rho()` update `chr.rho`/`chr.rhog`, and the real-space `mix_rho` call is
skipped in `chgmixing_ks`.

Test on `27_LCAO_DS_S4_Z`, OMP=4, 100 steps:
- alpha=0.2: wall 43.9 s, ETOT `-6775.763338 eV`, drho min `4.81e-2`,
  last `1.45e-1`, qres max `9.52e-5`, NOT CONVERGED;
- alpha=0.4: wall 47.2 s, ETOT `-6778.969916 eV`, drho min `4.81e-2`,
  last `4.38e-1`, qres max `2.56e-1` (98/100 constraint ok), NOT CONVERGED.

The damped-only DMK mixer diverges similarly to the damped rho mixer without
Kerker/history (lambda alternates sign; density residual grows). This is a
negative prototype result, not evidence against constraint-preserving DMK
mixing itself: next iteration must combine DMK mixing with Pulay/Anderson,
charge Kerker/tangent preconditioning, and proper residual normalization.
Default path remains unchanged (env unset).
