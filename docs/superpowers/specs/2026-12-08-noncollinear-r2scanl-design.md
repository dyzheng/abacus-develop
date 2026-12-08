# 非共线 r2SCAN-L：公式推导与分阶段实现

日期：2026-12-08
分支：`accel`（基于 `zdy/accel`）

## 目标

在 ABACUS 中实现非共线（`nspin=4`）的 r2SCAN-L（以及同族的 SCAN-L）meta-GGA，算法参考 `gga_grad=2` 的 noncollinear LCA（regularized projected local-collinear approximation）实现。

## 参考：gga_grad=2 的算法

核心代码：
- 前向映射：`libxc_tools.cpp` `make_ncl_sf_discrete_data`
- 反向：`libxc_tools.cpp` `reverse_ncl_sf_discrete`
- 径向 C2 正则：`xc_ncgga_radial.h` `make_ncgga_radial_point` / `make_ncgga_spin_map_point`

流程：
1. 记 `n = rho[0]`，`m = (rho[1],rho[2],rho[3])`，`t = n + rho_core`。
2. `S_eta(m)` 为 C2 正则化的 `|m|`，方向单位矢 `m̂` 及其雅可比由 `NcggaRadialPoint` 给出。
3. `a = |t|`，`c = min(S_eta, a)`，`rho_↑ = (a+c)/2`，`rho_↓ = (a-c)/2`（含 `t` 的符号与 clipping 分支）。
4. `g_σ = ∇rho_σ` 用映射后密度的 FFT 梯度。
5. 自旋极化 GGA 求 `vrho_σ, vsigma`。
6. 反向（`J_{σ,x}=∂rho_σ/∂x`，`x∈{n,mx,my,mz}`）：
   - `V_x = e² Σ_σ J_{σ,x} vrho_σ`
   - `h_↑ = 2 vsigma_{↑↑} g_↑ + vsigma_{↑↓} g_↓`，`h_↓` 同理
   - `V_x -= Σ_σ J_{σ,x} ∇·h_σ`

## r2SCAN-L 的扩展

r2SCAN-L 额外依赖每自旋通道的 `τ_σ` 与 `L_σ = ∇²rho_σ`。

前向：
- `rho_σ`、`J_{σ,x}`：同 gga_grad=2。
- `g_σ = ∇rho_σ`：映射后密度的 FFT 梯度。
- `L_σ = ∇²rho_σ`：映射后密度的谱拉普拉斯（`XC_Functional::laplacian_rho`）。
- `τ_σ`：在局部框架（沿 `m̂`）下
  ```
  τ_↑ = (τ + m̂·τ_vec)/2
  τ_↓ = (τ - m̂·τ_vec)/2
  ```
  其中 `τ` 是动能密度矩阵的迹，`τ_vec` 是其 Pauli 分量。ABACUS 采用与 `rho` 相同的 4 分量约定：
  ```
  kin_r[0] = Σ_s |∇ψ_s|²                  (迹)
  kin_r[1] = 2 Re Σ_j conj(∇_jψ_↑)(∇_jψ_↓)
  kin_r[2] = 2 Im Σ_j conj(∇_jψ_↑)(∇_jψ_↓)
  kin_r[3] = Σ_s sgn_s |∇ψ_s|²            (z 分量)
  ```
  传给 libxc 时 `τ_σ = (kin_r[0] ± kin_r[3])/4`（共线极限；一般方向需经由 `m̂` 投影）。
- 调用 `xc_mgga_exc_vxc(rho_σ, sigma_σσ', L_σ, τ_σ)`，能量按 `etxc += e² exc rho_σ` 累加。

反向：
- vrho 项：`e² Σ_σ J_{σ,x} vrho_σ`
- vsigma 项：`- Σ_σ J_{σ,x} ∇·h_σ`（同 gga_grad=2）
- vlapl 项：`+ e² Σ_σ J_{σ,x} ∇²(vlapl_σ)`（对 `vlapl_σ` 做谱拉普拉斯，再乘映射雅可比）
- vtau（`vofk`）：τ 映射的伴随
  ```
  vofk_I    = (vtau_↑ + vtau_↓)/2
  vofk_vec  = (vtau_↑ - vtau_↓)/2 · m̂
  ```
  严格实现还需加 `∂τ_σ/∂m`（经由 `m̂` 的径向方向雅可比）项。
- `vtxc = ∫ Σ_x V_x rho_x`

## 实现进展（截至 2026-12-08）

> 状态：**实验性 / 未通过数值验证，不可用于生产计算。**

- **Stage 0（已完成，commit `36cd2980b`）**：`nspin=4` 的 4 分量 `kin_r`（τ 迹 + Pauli 分量）。
  - `elecstate_pw.cpp::rhoBandK` 的 `nspin==4` 分支，在 `func_type==3` 时用两个旋量的实空间梯度、复用 `elecstate_pw_op` 的 DOMAG 内核累加 `kin_r[0..3]`。
  - 「m∥z 共线极限」下可与 nspin=2 的 τ 约定对应。
- **Stage 1（已实现，未验证）**：`libxc_pot.cpp` 新增 `v_xc_meta_nspin4_lca()`。
  - 前向：LCA 映射得到 `ρ_σ`；`g_σ`、`L_σ=∇²ρ_σ` 用映射后密度的 FFT/谱算子；`τ_σ=(kin_0 ± m̂·kin_vec)/4`。
  - 反向：`J` 映射回 `(n,mx,my,mz)` 的 `v`；梯度项 `-J∇·h_σ`；Laplacian 项 `+e² J ∇²(vlapl_σ)`；`vofk = a I + b m̂·σ`。
  - 生效条件：`nspin==4 && PARAM.inp.gga_grad==2`（默认 `gga_grad=3`，即默认不启用）。
  - 已编译通过。
- **Stage 2（已实现 CPU，未验证）**：`op_pw_meta.cpp` 增加 `npol==2` 分支。
  - 用 2×2 的 `V_τ = vofk_0 I + vofk_vec·σ` 作用于双旋量，`V00=v0+vz, V01=vx-i vy, V10=vx+i vy, V11=v0-vz`。
  - 仅 CPU（`DEVICE_CPU`）；GPU/ROCm 直接 `WARNING_QUIT`。
  - 已编译通过。

### 已做的快速验证（未通过）

- Si₂（非磁）r2SCAN-L：
  - nspin=1 收敛：`-212.7406 eV`。
  - nspin=4（`noncolin 1`, `gga_grad 2`, m=0）在 60 步内**未收敛**（`SCF IS NOT CONVERGED`，`-212.5630 eV`，drho≈3.5e-4，残余 `mz≈0.23`）。
- Fe₂（AFM, m∥z）nspin=4（`gga_grad 2`）能跑起来（无崩溃、无拦截），但 80 步内未收敛，能量与 nspin=2 差约 `0.017 eV`。
- 结论：**当前实现尚未与 nspin=2/develop 对齐，存在 bug 或收敛性问题，必须继续排查后才能启用。**

### 已知问题 / 风险

1. nspin=4 meta SCF 不收敛或收敛很慢，尚不能排除：
   - τ 映射的 `1/4` 因子与 ABACUS `vofk` 约定是否一致；
   - 2×2 `vofk` 算子的 Pauli 约定/符号；
   - 反向遗漏 `∂τ_σ/∂m`（`m̂` 方向雅可比）项；
   - 非共线自旋混合（mixing）本身收敛慢。
2. `lapv` 反向用的是“对 `vlapl_σ` 做谱 ∇² 再乘 J”，需与 nspin2 逐项核对符号/归一化。
3. `npol=2` 的 MetaPW 仅 CPU，性能很差（Si₂ 小例中 `MetaPW` 占总时间 ~76%）。
4. `xc_grad.cpp:49` 对 meta `nspin=4` 的硬拦截**仍然保留**；force/stress 尚未实现，因此只可能做 SCF（且当前不收敛）。
5. `elecstate_pw_cal_tau.cpp`（ELF 路径）在 nspin=4 下仍只算第一个旋量，未同步。

## 未完成的开发计划

- **Stage 2b**：`npol=2` 的 GPU/ROCm 实现；用设备内核替换 host `std::vector` 缓冲；性能优化。
- **Stage 3**：force/stress
  - 补齐 vtau、vlapl、映射雅可比的应力/力项，包含 `∂τ_σ/∂m`；
  - 移除/放宽 `xc_grad.cpp:49` 对 `gga_grad==2` 的拦截；
  - 与 nspin=2 的力/应力逐项对齐。
- **Stage 4**：数值验证
  - 以 `m∥z` 的 nspin=4 对照 nspin=2 的 r2SCAN-L（能量/力/应力）；
  - 与 `gga_grad=2` 的 GGA 对照（验证 LCA 映射与反向）；
  - 有限差分力/应力；不同 m 方向；
  - 收敛性调参（mixing、solver、初始磁矩）。
- **附加**：
  - 同步 `cal_tau` 的 nspin=4 ELF 路径；
  - 增加 XC 层单测（固定密度下 nspin=4 LCA 与 nspin=2 的 v/vofk 对比）。

## 涉及文件

- `source/source_estate/elecstate_pw.cpp`（Stage 0）
- `source/source_hamilt/module_xc/libxc_pot.cpp`（Stage 1）
- `source/source_pw/module_pwdft/op_pw_meta.cpp`（Stage 2）
- 参考：`libxc_tools.cpp`、`xc_ncgga_radial.*`、`xc_functional_ncgga_lca.*`（gga_grad=2）
