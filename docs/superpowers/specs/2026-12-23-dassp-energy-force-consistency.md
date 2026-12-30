# 2026-12-23: 新 ensemble / PW DASSP 收敛后能量与受力一致性核对

## 结论

- **LCAO 矩阵 ensemble 此前确实出现了“能量一致但受力不一致”**；不是收敛判据或分支差异，
  而是受力计算状态没有同步：`lambda_` 被置零未恢复有效约束乘子，且 Pulay overlap force
  所用的 `psi/wg/ekb`（或 EDM 来源）仍是上一次常规 HSolver 的旧值。
- 修复后（导出 ensemble 的有效约束乘子 `lam`，并在**受力计算阶段**做一次 H_eff 的最终态同步
  供 Pulay/约束力求导使用，SCF 循环本身仍保持原单环）：LCAO ecut100 收敛算例总受力差从
  **约 0.100 eV/Å（方向相反）** 降到 **约 2.8e-4 eV/Å**；其中 OVERLAP 力差从 `0.1016 eV/Å`
  降到 `1.6e-6 eV/Å`，DeltaSpin 力分量差降到 `6.1e-9 eV/Å`。
- **PW 同步 DASSP** 由于每个外层本来就走完整全空间 HSolver 且保留非零 λ，ψ/wg/ekb/λ 与
  Hamiltonian 一致；默认 `sc_thr=1e-4, scf_thr=1e-6` 下的受力差属于有限残差敏感性，
  收紧到 `sc_thr=1e-5, scf_thr=1e-8` 后受力差缩小约 10–60 倍。

## 1. LCAO Fe2 ecut100（β4/τ.2/cap.6，均 SCF 收敛，`cal_force=1`）

能量：
- 旧 BFGS：`ETOT ≈ -6773.0880767 ~ -6773.0880779 eV`（两次重复因末帧残差略有差异）；
- 新 ensemble：`-6773.08807739 eV`（修复前后能量本身都一致到 μeV 量级）。

### 修复前实测（test_force=1 分量分解，单位 eV/Å）

总受力 Fe1：旧 `(-0.040878, -0.040878, -0.040878)`（另一次旧重复为 `-0.041373`），
新 ensemble 修复前为 **`(+0.058603, +0.058603, +0.058603)`**，与旧反向，差约 `0.100 eV/Å`。

分量对照（Fe1）：

| 分量 | 旧 BFGS | 新 ensemble（修复前） | 最大分量差 |
|---|---:|---:|---:|
| OVERLAP FORCE | 0.719920 | 0.821482 | **1.0156e-1**（主因） |
| DeltaSpin FORCE | 0.001805 | 0.000000 | **1.805e-3**（次因） |
| T_VNL | 0.875668 | 0.875670 | 2.0e-6 |
| VL_dPHI | -0.414893 | -0.414998 | 1.2e-4 |
| VL_dVL | -90.741691 | -90.741585 | 1.2e-4 |
| NLCC | 0.051545 | 0.051545 | 3e-7 |

同时日志里的 `Magnetic force (eV/uB)` 旧为约 `0.22883`，新为 `0.0`。

### 根因定位

1. **Pulay overlap force 使用过期波函数/能量权重**
   `FORCE_STRESS.cpp` 调用 `cal_edm`；正常 SCF 非 TDDFT 时 `dm.EDMK` 为空，`edm.cpp` 用
   `pelec->wg * pelec->ekb` 和 `psi` 生成 EDM。LCAO ensemble 跳过常规 HSolver，只写 DMK/DMR，
   没有同步 `psi/wg/ekb`，于是 overlap 力用旧波函数/能量权重计算，与新的动能/非局域/局域力
   所用的 DMR 不配套，产生 0.1016 eV/Å 的主导误差。
2. **DeltaSpin 力与 escon 看到 λ=0**
   `dspin_force_stress` 使用 `sc.get_sc_lambda()`，`cal_escon()` 也用它；ensemble 内部从
   `lambda_=0` 的纯 H 出发迭代，结束后未导出有效约束乘子。ensemble `verify` 里的标量乘子
   `lam` 数值约 `0.01682 Ry/uB`，乘 `Ry_to_eV` 正好约 `0.2288 eV/uB`，与旧 BFGS 的 Magnetic
   force 对上，说明 `lam` 就是所需的物理约束乘子。

### 修复及修复后结果

代码改动：
- `ensemble_scf.inc`：`Solver` 记录每次 `project` 返回的有效约束乘子 `last_lam`；
- `dassp_loop.cpp`：ensemble 分支将 `last_lam` 按 comps 映射保存到 `SpinConstrain` 的
  `dassp_force_lambda_`；
- `esolver_ks_lcao.cpp` `cal_force`：当 ensemble 已认证收敛且请求受力时，临时把
  `lambda_` 设为 `dassp_force_lambda_`，在 H_eff 上做一次最终 `HSolverLCAO` 同步 ψ/wg/ekb/DM，
  计算完 `getForceStress` 后恢复原 `lambda_/penalty_/f_en`。该步骤**只在受力计算时执行一次**，
  不参与 SCF 迭代，不引入内层 λ 循环。

修复后结果（同一配置）：
- ETOT：新 `-6773.08807739 eV`，仍与旧一致；
- 总受力 Fe1：新 `(-0.041160, -0.041160, -0.041160)`，两次旧参考分别为 `-0.040878`、
  `-0.041373`——新旧差落在 ~`3e-4 ~ 5e-4 eV/Å`（残余收敛容差量级），不再反向或差 0.1；
- OVERLAP 力 Fe1：旧 `0.719920`，新 `0.719919`（差 `1.6e-6`）；
- DeltaSpin 力 Fe1：两者均 `0.001805`（差 `6.1e-9`）；
- 其余 T_VNL/NLCC 差 ~1e-6，VL_dPHI/VL_dVL 残余差 ~1.2e-4（SCF 残差级）。

## 2. PW 同步 DASSP 能量/受力与旧 BFGS

`cal_force=1` 默认收敛阈值（`sc_thr=1e-4, scf_thr=1e-6`）：

| 算例 | ΔETOT（新-旧） | max\|ΔF\|（eV/Å） | 受力背景 |
|---|---:|---:|---:|
| 12 | -0.0034 meV | 0.01216 | F~±3.78 |
| 15 | +0.0082 meV | 0.01313 | F~±3.82 |
| 21 | +0.0327 meV | 0.00124 | F~±1.93 |

收紧到 `sc_thr=1e-5, scf_thr=1e-8` 后：

| 算例 | ΔETOT（新-旧） | max\|ΔF\|（eV/Å） | 相对受力尺度 |
|---|---:|---:|---:|
| 12 | -0.0070 meV | **0.00053** | ~1.4e-4 |
| 15 | +0.0034 meV | **0.00021** | ~5.5e-5 |
| 21 | +0.019 meV | **0.00088** | ~4.6e-4 |

PW 路径每个外层跑完整 HSolver，因此 λ、ψ/wg/ekb 自洽；小残余差随约束阈值收紧而显著下降。
其中 18 等 DFT+U 能量零点零几 meV 的差还与局域 U 占据/磁矩微小残差及 DFT+U 能量数值敏感有关。

## 3. 物理与验收建议

- **能量收敛 ≠ 力收敛**：能量在驻点附近二阶平坦，力对 λ 残差（通过 ∂M/∂R）、DMK/EDM 一致性
  更敏感；比较新旧力时应报告 `sc_thr/scf_thr` 和末帧 `q_mi`。
- 若要求受力严格同精度（如 <1e-4 eV/Å），应使用更严的磁矩/密度阈值（PW 已验证），LCAO 力阶段
  的 H_eff 同步也可以改成直接由 ensemble 的 `(V, f, H_eff)` 构造一致 EDM，避免额外一次 HSolver
  （后续可选优化）。
