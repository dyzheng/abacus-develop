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

## 实现分阶段

- **Stage 0（已完成）**：`nspin=4` 的 4 分量 `kin_r`（τ 迹 + Pauli 分量）。
  - `elecstate_pw.cpp::rhoBandK` 的 `nspin==4` 分支，在 `func_type==3` 时用两个旋量的实空间梯度、复用 `elecstate_pw_op` 的 DOMAG 内核累加 `kin_r[0..3]`。
- **Stage 1**：`v_xc_meta` 支持 `nspin=4` 的 LCA 前向/反向（含 `ρ, σ, τ, L`），移除 `gradcorr` 对 `(func_type==3||5)&&nspin==4` 的拦截（仅 `gga_grad==2`）。
- **Stage 2**：`MetaPW` 支持 `npol=2` 的 2×2 `vofk`（`vofk_I I + vofk_vec·σ`），`deband` 用 τ 矩阵收缩。
- **Stage 3**：force/stress（vtau、vlapl、映射雅可比、`∂τ_σ/∂m`）。
- **Stage 4**：验证
  - 共线极限（`m∥z`）应退化为 nspin=2 的 r2SCAN-L，能量/力/应力对齐；
  - 与 `gga_grad=2` 的 GGA 对照；
  - 有限差分力/应力。

## 已知前置阻塞

- `elecstate_pw_cal_tau.cpp` 在 `nspin=4` 下原本只累加第一个旋量（本次 Stage 0 在 `rhoBandK` 的 meta 路径修正了 SCF 所需部分；`cal_tau` 的 ELF 路径待后续同步）。
- `op_pw_meta.cpp` 中 `npol == 2` 尚未实现，Stage 2 处理。
- `xc_grad.cpp` 对 meta `nspin=4` 仍有硬性拦截，Stage 1 放开（仅 gga_grad=2）。
