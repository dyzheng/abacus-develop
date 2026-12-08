# 非共线 r2SCAN‑L：P0.2/P0.3 变分性修复与验证

日期：2026-12-08
分支：`accel`
依据：`2026-12-08-noncollinear-r2scanl-convergence-analysis.md`

## 1. 本轮目标（测试计划）

1. P0.2：去掉 meta 路径中非变分的硬 `sgn` 掩码，改用 Libxc 的低密度阈值。
2. P0.3：把 τ 投影改为 C2 正则方向 `u(m)=∇S_η(m)`，反向使用其精确 Hessian。
3. 验证：共线极限、应力共线极限、207 SCAN‑L 回归、Si₂/Fe₂、CPU/CUDA 一致性。

## 2. 改动

### 2.1 P0.2：移除硬阈值掩码
- `v_xc_meta`（nspin=1/2）与 `v_xc_meta_nspin4_lca`（nspin=4）中删除
  ρ/∇ρ/τ 的硬 `sgn` 置零逻辑，`sgn≡1`。
- 在三个 meta 路径（nspin1/2、nspin4、`gradcorr_ncl_meta_lca`）中设置
  `xc_func_set_dens_threshold(&func, 1e-8)`，由 Libxc 统一处理低密度区。
- 目的：使能量与势对应同一个离散泛函，消除“掩码导数被丢弃”的非变分性。
- 共线 nspin=2 的 `gradcorr` 应力路径仍使用 `cal_sgn`（与 SCF 势无关）；
  因此应力共线极限单测的容差从 1e-10 放宽到 1e-8（实际差异 ~1e-9）。

### 2.2 P0.3：τ 投影的精确正则化
- 前向投影：
  ```
  tau_proj = grad S_eta(m) · kin_vec
  ```
  其中 `S_eta` 是已有的 C2 splice；`|m|≥η` 时 `grad S_eta = m/|m|`，
  `m→0` 时平滑趋于 0。
- 反向：
  ```
  V_j += b * sum_i H_{ij} kin_vec_i
  b = (vtau_up - vtau_dn)/2
  H_{ij} = d^2 S_eta / dm_i dm_j = radial.jacobian(i,j)
  ```
  与旧的“横向项 + transverse_hessian”相比，现在包含径向部分，
  并与前向投影严格一致；`|m|≥η` 时退化为旧式横向量。

## 3. 测试设置

- Si₂：`ecutwfc=30`，`k=2×1×1`，r2SCAN‑L，`noncolin 1`，`gga_grad 2`。
- 推荐混合：`mixing_beta_mag=0.1–0.2`，`mixing_gg0_mag=1.0`，`mixing_ndim=16`。
- Fe₂：`tests/01_PW/038_PW_NC`，`ecutwfc=30`，AFM 沿 x/y/z。
- 回归：`tests/01_PW/207_PW_SCANL`。

## 4. 结果

| 测试 | 结果 |
|---|---|
| 共线极限（etxc/vtxc/v/vofk） | nspin4 vs nspin2 < 1e-10，PASS |
| 应力共线极限（9 分量） | diff ~1e-9，容差 1e-8，PASS |
| 207 SCAN‑L | −205.41947419065 eV（参考 −205.41947419136，差 7e-10） |
| 207 力/应力 | 与参考一致（阈值内） |
| Si₂ nspin4 推荐设置 | 9 步收敛，E=−205.2750314 eV |
| Si₂ nspin4 应力 | 279.2796 / 255.8536 / 294.3591 kbar |
| Si₂ CPU vs CUDA | 能量/应力逐位一致 |
| Fe₂ x/y/z | −6395.068318 / −6395.067300 / −6395.069563 eV（差 ~2.3 meV） |
| 默认混合 (0.4,1.6,0) | 仍不收敛（警告已打印） |
| XC 单测 | VXC 6、GRADCORR 2、LAPL 4、PBE 23、PZ 11、SCAN 1、SCANL 4、HSE 8 |
| 其他 | PW kernels 17、charge mixing 12、charge test 7、elecstate_pw 6 |

## 5. 分析

1. 去掉自建硬掩码后，207 能量变化仅 ~7e-10 eV，说明在已测体系中掩码对总能量几乎无影响；
   改用 Libxc 阈值后，能量/势的离散一致性更好。
2. τ 正则化在非磁 Si₂ 上能量变化 ~2e-6 eV（m 很小的区域），共线极限不受影响；
   反向现在与能量严格一致。
3. 默认磁混合仍会失败（符合收敛分析的结论）；推荐设置稳定收敛。
4. Fe₂ x/y/z 能量差从 ~5 meV 降到 ~2.3 meV，说明 P0.3 对磁通道平滑有帮助。

## 6. 下一步

1. P2：残差信赖域/自适应阻尼或 ADIIS（真正的全局化收敛保证）。
2. 应力链式法则完整化（映射导数、阈值/正则的应力一致）。
3. P3：nspin=4 meta 的 DeltaSpin/FSM + 同伦。
4. P4：KS 直接最小化 + 线搜索。
5. 观察：默认混合仍不可用，建议后续把推荐值写入输入检查或自动修正。
