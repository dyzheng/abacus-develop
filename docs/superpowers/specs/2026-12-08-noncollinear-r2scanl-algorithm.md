# 非共线 r2SCAN‑L 算法说明

日期：2026-12-08
分支：`accel`
适用范围：PW 基组、`nspin=4`、meta‑GGA（SCAN‑L / r2SCAN‑L），`gga_grad=2`。

## 1. 符号与约定

- `n = ρ[0]`，`m = (ρ[1],ρ[2],ρ[3])`（ABACUS 的 4 分量密度，Pauli 约定）。
- `t = n + ρ_core`。
- `kin_r` 是 ABACUS 的动能密度（Ry 约定）：
  ```
  K  = kin_r[0] = Σ_s |∇ψ_s|²
  Kx = kin_r[1] = 2 Re Σ_j (∂_jψ_↑)* (∂_jψ_↓)
  Ky = kin_r[2] = 2 Im Σ_j (∂_jψ_↑)* (∂_jψ_↓)
  Kz = kin_r[3] = |∇ψ_↑|² − |∇ψ_↓|²
  ```
  libxc 的 τ 是 Hartree 约定 `τ = |∇ψ|²/2`，因此 `τ_σ` 与 `K,Kvec` 的换算含 1/4。
- 局域磁化方向 `m̂ = m/|m|`，`m̂=0` 当 `m=0`。

## 2. LCA 自旋映射（参考 gga_grad=2）

采用 C2 正则化的 projected local‑collinear approximation（LCA）：

```
S_η(m) = η x³(3x²−8x+6), x=|m|/η      (|m|<η)
       = |m|                           (|m|≥η)
a = |t|
c = min(S_η(m), a)
ρ_↑ = (a + c)/2
ρ_↓ = (a − c)/2
```

其中 `η = 1e-3`（`ncgga_lca_radial_eta()`）。`S_η` 在 `0` 与 `η` 处 C2；
`c` 的 clipping 产生 saturated / unsaturated 两个分支。Jacobian 由
`NcggaSpinMapPoint::jacobian(spin, channel)` 给出：`channel 0` 为 `∂ρ_σ/∂n`，
`channel 1..3` 为 `∂ρ_σ/∂m_j`。

代码：`xc_ncgga_radial.{h,cpp}`，`make_ncgga_radial_point` / `make_ncgga_spin_map_point`。

## 3. 动能密度 τ 的投影

τ 不作为独立场从 ∇ρ 旋转得到，而是用两个旋量分量的梯度构造 4 分量 τ，
再沿**C2 正则化的局域方向**投影：

```
u(m) = ∇S_η(m)        (|m|≥η 时 = m̂；m→0 时平滑趋于 0)
τ_↑ = (K + u·Kvec)/4
τ_↓ = (K − u·Kvec)/4
```

在饱和区（`c=|t|`，`ρ_↓=0`）强制 `τ_↓=0`，`τ_↑=K/2`，与截断后的自旋密度保持一致。

代码：`libxc_pot.cpp` 的 `v_xc_meta_nspin4_lca()` 与 `gradcorr_ncl_meta_lca()`，
`elecstate_pw.cpp::rhoBandK()`（SCF）与 `elecstate_pw_cal_tau.cpp`（ELF）。

> r2SCAN‑L / SCAN‑L 只依赖 τ，不依赖 ∇τ，因此不计算 ∇τ。若将来引入依赖 ∇τ 的泛函，
> 需要新增 τ 梯度的自旋映射。

## 4. XC 前向（能量与导数）

1. 由 `(n,m)` 得到 `ρ_σ` 与 Jacobian `J_{σ,x}`。
2. 对 mapped `ρ_σ` 做 FFT 梯度与 Laplacian：
   ```
   ∇ρ_σ, ∇²ρ_σ  ← cal_gdr_and_lapl(ρ_σ)
   ```
3. 组装 libxc 输入：`(ρ_σ, σ_{σσ'}=∇ρ_σ·∇ρ_σ', ∇²ρ_σ, τ_σ)`。
4. 调用 `xc_mgga_exc_vxc`，得到 `exc, vrho, vsigma, vlapl, vtau`。
5. 低密度掩码 `sgn`：
   ```
   ρ_σ < 1e-8 或 |∇ρ_σ| < 1e-12 或 |τ_σ| < 1e-8 → sgn_σ=0
   ```
   对 `exc, vrho, vsigma, vlapl, vtau` 乘 `sgn`。
6. 能量：
   ```
   etxc = e² Σ_σ ∫ exc · ρ_σ · sgn_σ dr
   ```

## 5. 反向（势）

```
V_x = e² Σ_σ J_{σ,x} vrho_σ
h_σ = 2 vsigma_{σσ} ∇ρ_σ + vsigma_{σ,-σ} ∇ρ_{-σ}
V_x −= Σ_σ J_{σ,x} ∇·h_σ
V_x += e² Σ_σ J_{σ,x} ∇²(vlapl_σ)        (need_laplacian)
vofk = a I + b m̂·σ
  a = (vtau_↑ + vtau_↓)/2
  b = (vtau_↑ − vtau_↓)/2
```

τ 投影对磁化方向还有链式贡献（本实现已补，且与能量严格一致）：

```
V_j += b · Σ_i H_{ij}(m) · Kvec_i
b = (vtau_↑ − vtau_↓)/2
H_{ij}(m) = ∂²S_η/∂m_i∂m_j = radial.jacobian(i,j)
```

`|m|≥η` 时 `H = (I − m̂m̂ᵀ)/|m|`，与旧的横向量一致；`m→0` 时 `H→0`。
由于前向也使用 `u=∇S_η`，该反向是精确变分导数。

代码：`v_xc_meta_nspin4_lca()`（`libxc_pot.cpp`）。

## 6. τ 算符（MetaPW）

KS 哈密顿量中的 τ 项为 `−∇·(V_τ ∇ψ)`，其中

```
V_τ = vofk_0 I + vofk_x σ_x + vofk_y σ_y + vofk_z σ_z
    = [[v0+vz, vx−i vy], [vx+i vy, v0−vz]]
```

实现：`op_pw_meta.cpp` 的 `npol==2` 分支。梯度用 `meta_op`，2×2 乘法复用
`veff_pw_op`（CPU/CUDA/ROCm 统一），最后用 `meta_op(..., add=true)` 取伴随梯度。

## 7. 应力

XC 应力 = 局域项 `−(etxc−vtxc)/ω` + 梯度/Laplacian 项 + τ 项。

- 梯度/Laplacian-metric 应力（`gradcorr_ncl_meta_lca`）：
  ```
  σ_lm += Σ_σ h_σ,l ∇_lρ_σ,m
  σ_lm −= 2 nxyz e² Σ_G (G_l G_m tpiba²) Re[ρ_σ(G) conj(vlapl_σ(G))]
  ```
- τ 应力（`stress_mgga`，nspin=4）：
  ```
  σ_lm = Σ_ch Σ_ir vofk_ch [ kin_r_ch δ_lm + crosstaus_ch,lm ]
  crosstaus_ch,lm = 2w Re[(∇_lψ)† σ_ch (∇_mψ)]
  ```
  设备 kernel：`cal_stress_mgga_nspin4_op`（CPU/CUDA/ROCm）。

## 8. 数值保护与阈值

| 风险 | 处理 | 位置 |
|---|---|---|
| m→0 时 |m| 不可导 | C2 splice（η=1e-3） | `xc_ncgga_radial.cpp` |
| |m|>|t| 饱和 | `c=min(S_η,|t|)` + saturated Jacobian | `xc_ncgga_radial.cpp` |
| m=0 方向 | `direction=0`，τ_↑=τ_↓ | `v_xc_meta_nspin4_lca` |
| 饱和区 τ_↓≠0 | 强制 τ_↓=0, τ_↑=K/2 | 本轮新增 |
| 横向 τ 导数 1/|m| | 用 transverse_hessian 正则 | `libxc_pot.cpp` |
| 低密度噪声 | 去掉自建硬掩码，设置 Libxc `dens_threshold=1e-8` | `v_xc_meta*`、`gradcorr_ncl_meta_lca` |
| m→0 方向 | `u=∇S_η`，反向用其精确 Hessian | `xc_ncgga_radial` + `libxc_pot` |
| vlapl 的 |G|² 放大 | 可选 FD Laplacian kernel（见第 9 节） | `libxc_pot.cpp` |
| 错误 gga_grad | `nspin=4 && gga_grad!=2` 直接 abort | `v_xc_meta` |

## 9. vlapl 的 FD Laplacian（稳定性）

谱 Laplacian `−|G|²` 在高 G 放大噪声。FD kernel 在倒空间构造有界算子：

```
gg_FD(G) = (1/(2π)²) Σ_{αβ} GGT_{αβ} FD_{αβ}(G)
FD_{αα} = 2 N_α² (1 − cos(2π m_α/N_α))
FD_{αβ} = N_α N_β sin(2π m_α/N_α) sin(2π m_β/N_β)
```

FD kernel 已在分支上实现并验证过（见测试记录），但**当前默认关闭**：
它在势中与谱能量/应力不一致，会破坏变分性。当前实现统一使用谱 Laplacian
（能量、势、应力一致）。若未来启用 FD，必须同时用于能量和应力，
并重新推导其应变导数。

## 10. 代码索引

- 前向/反向：`source_hamilt/module_xc/libxc_pot.cpp`
- LCA map：`source_hamilt/module_xc/xc_ncgga_radial.{h,cpp}`
- τ 构造：`source_estate/elecstate_pw.cpp`、`source_estate/elecstate_pw_cal_tau.cpp`
- τ 算符：`source_pw/module_pwdft/op_pw_meta.{h,cpp}`
- τ 应力：`source_pw/module_pwdft/stress_mgga.cpp`、
  `source_pw/module_pwdft/kernels/stress_op.{h,cpp,cuda,rocm}`
- 应力分派：`source_hamilt/module_xc/xc_grad.cpp`
