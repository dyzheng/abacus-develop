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

> 状态：**实验性（SCF、力、应力已实现，并在 Si₂ 共线极限与有限差分下验证；CPU 与 CUDA 均可运行。非共线倾斜磁态、Fe₂ 多磁态与性能仍需进一步验证/优化，暂不建议直接用于生产）。**

- **Stage 0（已完成，commit `36cd2980b`）**：`nspin=4` 的 4 分量 `kin_r`（τ 迹 + Pauli 分量）。
  - `elecstate_pw.cpp::rhoBandK` 的 `nspin==4` 分支，在 `func_type==3` 时用两个旋量的实空间梯度、复用 `elecstate_pw_op` 的 DOMAG 内核累加 `kin_r[0..3]`。
  - 「m∥z 共线极限」下可与 nspin=2 的 τ 约定对应。
- **Stage 1（已实现，共线极限已验证）**：`libxc_pot.cpp` 新增 `v_xc_meta_nspin4_lca()`。
  - 前向：LCA 映射得到 `ρ_σ`；`g_σ`、`L_σ=∇²ρ_σ` 用映射后密度的 FFT/谱算子；`τ_σ=(kin_0 ± m̂·kin_vec)/4`。
  - 反向：`J` 映射回 `(n,mx,my,mz)` 的 `v`；梯度项 `-J∇·h_σ`；Laplacian 项 `+e² J ∇²(vlapl_σ)`；`vofk = a I + b m̂·σ`。
  - 生效条件：`nspin==4 && PARAM.inp.gga_grad==2`（默认 `gga_grad=3`，即默认不启用）。
  - 已编译通过。
- **Stage 2（CPU/CUDA/ROCm，2026-12-08 修复并验证）**：`op_pw_meta.cpp` 增加 `npol==2` 分支。
  - 用 2×2 的 `V_τ = vofk_0 I + vofk_vec·σ` 作用于双旋量，`V00=v0+vz, V01=vx-i vy, V10=vx+i vy, V11=v0-vz`。
  - **修复（本轮）**：`nbands` 由 `Psi::to_range` 返回的是“自旋分量数”（已含 `npol`），原实现把它当成自旋轨道数，导致清零/循环各多做一倍并越界写 `hpsi`（r2SCAN 甚至触发 `double free or corruption`）。现改为清零 `nbasis*nbands/npol`、循环 `ib += npol`、指针步长 `max_npw`，与 `VeffPW::act` 一致。
  - **Stage 2b（本轮）**：改为设备无关实现。梯度/FFT 走 `meta_op` 与 `recip_to_real`，2×2 自旋矩阵乘法复用 `veff_pw_op`（CPU/CUDA/ROCm 均有实现），去掉 host `std::vector` 与 CPU-only 拦截。
- **Stage 1 补充（本轮）**：补齐 `∂τ_σ/∂m` 的横向项。
  - `v_{ext,j} += b·T(m)·(kin_vec_j − m̂_j (m̂·kin_vec))`，其中 `b=(vtau_↑−vtau_↓)/2`，`T(m)` 为 LCA 径向映射的 C2 横向 Hessian（`|m|≥η` 时等于 `1/|m|`，`m→0` 时趋于 0）。
  - m∥z 共线时该项严格为 0，不影响共线极限。
- **安全门（本轮）**：`v_xc_meta` 对 `nspin==4 && gga_grad!=2` 直接 `WARNING_QUIT`，避免落入共线 `nspin` 通道代码产生静默错误结果。
- **P0.2（变分性）**：去掉 meta 路径的硬 `sgn` 掩码，改用 Libxc `dens_threshold=1e-8`；
  207 SCAN‑L 能量变化 ~7e-10 eV。
- **P0.3（变分性）**：τ 投影改为 `u=∇S_η(m)`，反向用其精确 Hessian
  `radial.jacobian`；共线极限不变，Fe₂ x/y/z 能量差由 ~5 meV 降到 ~2.3 meV。
- **Stage 3（本轮）**：应力/力
  - `gradcorr_ncl_meta_lca()`：LCA 前向的 vsigma 梯度项 + vlapl 的 Laplacian-Metric 应力项；`gradcorr()` 在 `is_stress && nspin==4 && gga_grad==2 && func_type∈{3,5}` 时走该路径。
  - vlapl 反向当前使用**谱 Laplacian**，与能量/应力保持变分一致；FD kernel 已实现并验证过，但因与谱能量/应力不一致而默认关闭（若启用需同时用于能量和应力）。
  - `stress_mgga()` 的 `nspin==4` 分支：由两个旋量梯度构造 4 通道 crosstaus（trace、mx、my、mz），与 4 通道 `vofk`、`kin_r` 收缩。新增 `cal_stress_mgga_nspin4_op`（CPU/CUDA/ROCm），只在最后把 4×6×nrxx 的 crosstaus 拷回 host 一次，去掉了逐带 D2H。
  - `cal_tau()` 的 `nspin==4` ELF 路径已同步：用两个旋量梯度复用 DOMAG 内核累加 4 通道 `kin_r`；CPU/GPU 的 `elftot.cube` 逐位一致。
  - 力：PW 的 Hellmann–Feynman 力无需额外 τ 项，`cal_force_cc` 对 nspin=4 使用 `v(0)`（芯电荷无自旋）已正确；Si₂ 上 nspin4/nspin2 力一致。

### 已做的验证（2026-12-08 第二轮）

- **XC 层单测** `XCTest_VXC_meta.nspin4_collinear_limit_matches_nspin2`
  （`source/source_hamilt/module_xc/test/test_xc5.cpp`）：
  - 在非饱和 `m∥z` 固定密度上，nspin=4 LCA 与 nspin=2 的 `etxc/vtxc/v/vofk` 全部对齐到 `1e-10`。
  - 新增应力共线极限单测：nspin=4 LCA 的 9 个应力分量与 nspin=2 meta 应力对齐到 `1e-10`。
  - 说明前向（ρ、σ、∇²ρ、τ）、反向（v、vofk）与应力映射在共线极限一致。
- **Si₂（非磁）r2SCAN-L，PW，ecut=30，k=2×1×1**：
  - 修正前：nspin=4 在 80 步内不收敛，且从近非磁初态自发极化到 AMAG≈1。
  - 修正后 + 合理磁混合（`mixing_beta=0.1`, `mixing_beta_mag=0.1`, `mixing_gg0_mag=1.0`, `mixing_ndim=16`）：
    nspin=4 9 步收敛到非磁解，`-205.2740 eV`（FD vlapl + 饱和 τ；谱 vlapl 时为 `-205.2750 eV`）；
    nspin=2 收敛到 `-205.2757 eV`，差 ~1.7 meV。
  - 结论：此前的“不收敛”主要来自**默认 Broyden 磁混合过强/缺少 Kerker 磁混合**，而非 XC 映射错误。
- **Fe₂（AFM, m∥z）r2SCAN-L**：nspin=4 与 nspin=2 均能收敛，但落入局部磁矩略有差别（AMAG 6.45 vs 6.41）的亚稳态，总能差 ~0.24 eV；同设置的 PBE 对照差 ~0.025 eV。Fe₂ 多磁态问题需用固定初态/固定磁矩进一步对齐。
- **Fe₂ 旋转不变性（FD vlapl + 饱和 τ）**：沿 x/y/z 能量差 ≲0.22 meV（改进前 ~5 meV），应力差 ≲0.01%。
- **应力（Si₂ 非磁，ecut=30，k=2×1×1）**：
  - nspin=4 与 nspin=2 应力矩阵差 ≲0.3 kbar（对 ~100–280 kbar 约 0.1%）。
  - 有限差分（LC ±0.5%）给出的等效应力 278.7 kbar vs 解析 276.5 kbar（~0.8%），符号/量级与 ABACUS 约定一致。
  - CPU 与 CUDA 结果逐位一致。
- **力（Si₂）**：nspin=4 与 nspin=2 最大差 ~0.004 eV/Å（收敛容差内）。
- **回归**：`tests/01_PW/207_PW_SCANL`（nspin=1 SCAN-L）总能 `-205.4194741915 eV`，与 `result.ref` 一致；`MODULE_HAMILT_XC*` 全部单测通过。

### 已知问题 / 风险

1. `npol=2` 的 MetaPW 性能仍是主要开销（Si₂ 小例中约占 45–70%）；`stress_mgga` 的 nspin=4 已改为设备 kernel。
2. `lapv` 反向使用“对 `vlapl_σ` 做谱 ∇² 再乘 J”，已通过共线单测与 FD 应力；非共线倾斜（mx/my 非零）情形仍缺直接的 FD 验证。
3. `xc_grad.cpp` 对 meta `nspin=4` 仅在 `gga_grad==2` 的应力路径放开；`gga_grad!=2` 仍报错。
4. Fe₂ 等强关联/多磁态体系的 nspin=4 与 nspin=2 对齐仍需固定初态或约束磁矩验证。
5. 倾斜磁态旋转不变性已验证（Fe₂ AFM 沿 x/y/z：ΔE ≲5 meV，应力差 ≲0.02%）；但 Fe₂ 的有限差分应力对 `ecutwfc`/SCF 收敛非常敏感（压缩结构、~10³–10⁴ kbar 应力），尚未得到干净的 FD 对照。
6. vlapl 的 FD kernel 已实现但默认关闭：它与谱能量/应力不一致，破坏变分性。当前统一使用谱 Laplacian。

## 未完成的开发计划

- **性能**：MetaPW 的 npol=2 可进一步合并 3 个方向的 buffer；`cal_stress_mgga_nspin4_op` 可继续向量化。
- **倾斜磁态 FD**：需要一个近平衡、易收敛的磁性构型（更高 `ecutwfc`、更密 k 网格、固定磁矩），再做干净的 FD 应力对照。
- **Stage 4**：数值验证
  - 固定初态/固定磁矩下，以 `m∥z` 的 nspin=4 对照 nspin=2 的 r2SCAN-L 能量（已通过 Si₂；Fe₂ 待固定磁态）；
  - 与 `gga_grad=2` 的 GGA 对照（验证 LCA 映射与反向）；
  - 有限差分力/应力；不同 m 方向；不可共线（如 Fe₂ 非共线倾斜）情形。
- **收敛建议（PW，nspin=4 meta-GGA）**（详细推导见 `2026-12-08-noncollinear-r2scanl-convergence-analysis.md`）：
  - `mixing_beta ≈ 0.1–0.2`，`mixing_ndim ≥ 16`；
  - **必须**设置 `mixing_beta_mag ≈ 0.1` 与 `mixing_gg0_mag ≈ 1.0`（默认缺少磁 Kerker 时容易陷入磁化极限环）；
  - `mixing_tau 1`；靠近零磁矩时不要用过大的 `mixing_beta`。
- **附加**：
  - 增加 MetaPW `npol=2` 算子的单元测试（共线极限下与 npol=1 对照）。

## 涉及文件

- `source/source_estate/elecstate_pw.cpp`（Stage 0）
- `source/source_hamilt/module_xc/libxc_pot.cpp`（Stage 1 + 应力辅助）
- `source/source_hamilt/module_xc/xc_grad.cpp`（Stage 3 应力分派）
- `source/source_pw/module_pwdft/op_pw_meta.cpp`（Stage 2 CPU/GPU）
- `source/source_pw/module_pwdft/stress_mgga.cpp`（Stage 3 τ 应力）
- 参考：`libxc_tools.cpp`、`xc_ncgga_radial.*`、`xc_functional_ncgga_lca.*`（gga_grad=2）
