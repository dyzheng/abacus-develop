# 在 ABACUS 中同时使用 r2SCAN-L 泛函与 DeltaSpin

本文说明如何在 ABACUS 中把 **r2SCAN-L**（deorbitalized re-regularized SCAN，依赖电子密度拉普拉斯 ∇²ρ 的 meta-GGA）与 **DeltaSpin**（自旋约束 DFT / 约束磁矩）一起使用。

> 该组合依赖 Laplacian-dependent meta-GGA 的正确实现（ABACUS 的 `#7457` / `#7820`）。当前 `accel` 分支已包含该修复；未包含修复的旧版本会把 ∇ρ² 误当作 ∇²ρ 传入 libxc，结果不可信。

## 1. 前置条件

1. 编译时启用 LibXC：`-DENABLE_LIBXC=ON`。
2. libxc 版本 ≥ 5.1.0（r2SCAN-L 从 5.1.0 起提供）：
   - `MGGA_X_R2SCANL`（id 718）
   - `MGGA_C_R2SCANL`（id 719）
3. **必须使用共线自旋 `nspin 2`**。
   - `accel` 分支已提供**实验性**的 meta-GGA 非共线（`nspin 4`）SCF 路径，但必须显式设置
     `gga_grad 2`，且目前仅支持 CPU、不支持力/应力；`gradcorr()` 仍会拦截 `nspin=4` meta-GGA
     的应力路径。非共线路径尚未做生产级验证。
   - DeltaSpin 支持 `nspin 2`（约束 z 分量）和 `nspin 4`；与 r2SCAN-L 组合时**推荐仍用 `nspin 2`**，
     `nspin 4` + DeltaSpin 目前未验证。
4. meta-GGA 需要动能密度参与电荷混合，建议设置 `mixing_tau 1`。

## 2. 泛函写法

内置便捷别名只有 `scanl`（对应 SCAN-L）。**r2SCAN-L 没有别名，必须写完整 libxc 名称**：

```
dft_functional    MGGA_X_R2SCANL+MGGA_C_R2SCANL
```

（`scanl` 对应 `MGGA_X_SCANL+MGGA_C_SCANL`，不要与 r2SCAN-L 混淆。）

运行时日志会出现提示，属正常现象：

```
WARNING: XC functional "Deorbitalized re-regularized SCAN (r2SCAN-L) exchange"
requires Laplacian of density (nabla^2 rho). This may require a higher energy cutoff ...
```

## 3. INPUT 示例（PW，Fe₂ 反铁磁）

```text
INPUT_PARAMETERS
suffix            r2scanl_ds
calculation       scf
basis_type        pw

# --- 泛函 ---
dft_functional    MGGA_X_R2SCANL+MGGA_C_R2SCANL
ecutwfc           50          # ∇²ρ 对截断能敏感，建议比常规 PBE 更高
mixing_tau        1           # meta-GGA 必须开启

# --- 自旋：DeltaSpin + meta-GGA 推荐共线 nspin=2（nspin=4 实验性、未验证）---
nspin             2

# --- SCF ---
scf_thr           1.0e-6
scf_nmax          100
smearing_method   gaussian
smearing_sigma    0.005       # 金属体系建议更小的 smearing
mixing_type       broyden
mixing_beta       0.3
ks_solver         dav_subspace
symmetry          0
kpar              2
pw_seed           1

# --- DeltaSpin ---
sc_mag_switch     1
sc_thr            1.0e-4      # 约束收敛判据（RMS，μB）
nsc               100         # 每个外循环内 lambda 最大迭代数
nsc_min           2
alpha_trial       0.01
sccut             3.0
sc_scf_thr_mode   immediate   # PW 推荐；也可用 threshold
# sc_direction_only 1         # 只约束方向、不约束大小（可选）

pseudo_dir        ../../PP_ORB
orbital_dir       ../../PP_ORB
```

## 4. STRU 示例（共线，约束每个 Fe 的 z 分量磁矩）

```text
ATOMIC_SPECIES
Fe 1.000 Fe.upf

LATTICE_CONSTANT
8.190

LATTICE_VECTORS
 1.00  0.50  0.50
 0.50  1.00  0.50
 0.50  0.50  1.00

ATOMIC_POSITIONS
Direct

Fe
0.0
2
0.00  0.00  0.00   mag  2.0   sc 1
0.51  0.51  0.51   mag -2.0   sc 1
```

说明：

- `mag`（或 `magmom`）：
  - 只给一个数：作为 z 分量目标（共线），即 `mz = mag`；
  - 给三个数：作为 `(mx, my, mz)` 矢量目标；
  - 配合 `angle1` / `angle2` 也可用角度形式。
- `sc`：约束标志。共线只需一个 `sc 1` 约束 z；非共线用 `sc 1 1 1`（r2SCAN-L 的 `nspin 4` 路径为实验性）。
- `lambda`（可选）：给定初始拉格朗日乘子加速收敛，单位为 eV/μB，可写 1 个（z）或 3 个分量。

## 5. 关键参数说明

| 参数 | 作用 | 备注 |
|---|---|---|
| `dft_functional` | 泛函 | 必填 `MGGA_X_R2SCANL+MGGA_C_R2SCANL` |
| `nspin` | 自旋 | 推荐 `2`；`4` 为实验性（需 `gga_grad 2`，仅 CPU、无应力） |
| `mixing_tau` | 混合动能密度 | meta-GGA 必须 `1` |
| `sc_mag_switch` | 开启 DeltaSpin | `1` |
| `sc_thr` | lambda 收敛判据（RMS，μB） | 常用 `1e-4` |
| `nsc` | 内层 lambda 最大迭代 | 默认偏小，建议 `50~100` |
| `nsc_min` | 内层最少迭代 | 默认 `2` |
| `alpha_trial` | lambda 初始步长 (eV/μB²) | 默认 `0.01` |
| `sccut` | lambda 步长上限 (eV/μB) | 默认 `3.0` |
| `sc_scf_thr_mode` | lambda 启动时机 | PW 推荐 `immediate`（首步无法计算磁矩）；也可 `threshold` |
| `sc_scf_thr` | `threshold` 模式下的 drho 阈值 | 约为 `scf_thr` 的 10~100 倍 |
| `sc_direction_only` | 只约束方向 | 可选；`1` 时只约束方向 |
| `sc_lambda_strategy` | lambda 更新策略 | `bfgs`（默认）或 `linear_scan` |
| `decay_grad_switch` | 梯度提前退出 | 可选，默认 `False` |

LCAO 额外可用 `sc_strategy`（`normal`/`fast`/`accuracy`）及 `sc_acceleration_mode`、`sc_acceleration_rms_thr` 做子空间加速。

## 6. 数值设置建议

- **截断能**：r2SCAN-L 依赖 ∇²ρ，`ecutwfc` 通常需比 PBE 高；收敛性不足时先提高 `ecutwfc`。
- **金属**：较密 k 网格（如 ≥ 6×6×6）、较小 `smearing_sigma`、较小 `mixing_beta`（0.1~0.3）。
- **收敛策略**：先用 `sc_scf_thr_mode immediate` 让 lambda 尽早启动；若不易收敛，减小 `alpha_trial` / `sccut`。
- 初始磁矩沿目标方向铺设有助于收敛；可用 STRU 的 `mag` 矢量或 `angle1/angle2`。

## 7. 预期输出

正常运行时日志会同时出现：

- Laplacian 警告（见上）；
- DeltaSpin 内层循环：
  ```
  Inner optimization for lambda begins ...
  Step (Outer -- Inner) =  0 -- 1   RMS = ...
  Meet convergence criterion ( < 1e-4 ), exit.
  ```
- 最终 `Current RMS` 小于 `sc_thr`，且每个原子的约束磁矩接近 STRU 中的 `mag` 目标值。

## 8. 已验证信息

- 环境：libxc 5.2.3，`ENABLE_LIBXC=ON`。
- 迁移后的 `accel` 分支与 `develop` 分支在同一测试体系（Si₂，SCAN-L / r2SCAN-L，统一 `ks_solver dav_subspace`）下：
  - 总能差 < 1e-10 eV；
  - 力最大差 < 1e-9 eV/Å；
  - 应力最大差 < 1e-8 kbar。
- r2SCAN-L + DeltaSpin（Fe₂，`nspin 2`，PW）可正常启动 lambda 循环并收敛（`Current RMS < sc_thr`）。
