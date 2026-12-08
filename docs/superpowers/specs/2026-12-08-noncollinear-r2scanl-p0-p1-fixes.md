# 非共线 r2SCAN‑L：P0/P1 收敛修复与验证

日期：2026-12-08
分支：`accel`
依据：`2026-12-08-noncollinear-r2scanl-convergence-analysis.md`

## 1. 本轮目标（测试计划）

1. 恢复变分一致性：能量、势、应力使用同一 Laplacian 离散。
2. 修复磁 Kerker 预条件的硬截断，使小 `mixing_beta_mag` 仍能启用磁预条件。
3. 对不安全的非共线 meta 混合默认值给出显式警告。
4. 复核 Si₂/Fe₂ 收敛、能量、应力、CPU/GPU 一致性，并跑全部相关单测。

## 2. 改动

### 2.1 恢复谱 Laplacian（P0.1）
`v_xc_meta_nspin4_lca()` 的 vlapl 反向从 FD kernel 改回谱 `-|G|²`：

- 与能量（谱 `∇²ρ`）和应力（谱形式）一致；
- 避免“势的固定点 ≠ 能量驻点”；
- FD kernel 的稳定性收益与“严格变分”不可兼得；若未来启用 FD，必须同时用于
  能量和应力。相关实验记录保留在算法/测试文档中。

### 2.2 修复磁 Kerker 截断（P1）
`charge_mixing_preconditioner.cpp` 中两处：

```cpp
if (this->mixing_gg0_mag <= 0.0001 || this->mixing_beta_mag <= 0.1)
```

改为：

```cpp
if (this->mixing_gg0_mag <= 0.0001)
```

这样 `mixing_beta_mag <= 0.1` 不再隐式关闭磁 Kerker；只要 `mixing_gg0_mag > 0`
就启用磁预条件。

### 2.3 不安全默认值警告（P1）
`Charge_Mixing` 构造时，若 `nspin==4` 且 meta（func_type 3/5）且
`mixing_beta_mag > 0.5` 或 `mixing_gg0_mag < 0.1`，打印警告：

```
WARNING: noncollinear meta-GGA SCF detected.
  Recommended magnetic mixing: mixing_beta_mag ~ 0.1-0.2,
  mixing_gg0_mag ~ 1.0, mixing_ndim >= 16, mixing_tau 1.
```

不改变默认行为，只提示。

## 3. 测试设置

- Si₂：`ecutwfc=30`，`k=2×1×1`，r2SCAN‑L，`noncolin 1`，`gga_grad 2`，
  `ks_solver=dav_subspace`，`mixing_tau 1`。
- Fe₂：`tests/01_PW/038_PW_NC`，`ecutwfc=30`，AFM 沿 x/y/z。
- 混合参数：
  - 不安全：`(0.4, 1.6, 0.0)`；
  - 推荐：`(0.1–0.3, 0.1–0.2, 1.0)`，`mixing_ndim=16`。

## 4. 结果

| 测试 | 结果 |
|---|---|
| 默认 `(0.4, 1.6, 0.0)` | 不收敛；警告已打印 |
| `(0.3, 0.1, 1.0)`（Kerker 现在启用） | 7 步收敛，E=−205.275069 |
| `(0.1, 0.1, 1.0)`（Kerker 现在启用） | 9 步收敛，E=−205.275029 |
| `(0.1, 0.2, 1.0)` / `(0.2, 0.2, 1.0)` / `(0.3, 0.2, 1.0)` | 7–9 步收敛 |
| Si₂ nspin4 应力（谱） | 279.2795 / 255.8535 / 294.3591 kbar |
| Si₂ CPU vs CUDA | 能量/应力逐位一致 |
| Fe₂ x/y/z | 能量 −6395.06926 / −6395.06726 / −6395.07221 eV（差 ~5 meV） |
| `207_PW_SCANL` | −205.4194741915 eV，与参考一致 |
| `MODULE_HAMILT_XC*` | VXC 6、GRADCORR 2、LAPL 4、PBE 23、PZ 11、SCAN 1、SCANL 4、HSE 8 |
| `MODULE_PW_Hamilt_Kernels_UTs` | 17 PASS |
| `MODULE_ESTATE_charge_mixing` | 12 PASS |
| `MODULE_ESTATE_charge_test` | 7 PASS |
| `MODULE_ESTATE_elecstate_pw` | 6 PASS |

## 5. 分析

1. 恢复谱 Laplacian 后，能量/应力回到与 nspin=2 可比的变分一致版本；
   FD 的稳定性收益被放弃，但为后续能量/信赖域方法保留了理论前提。
2. 磁 Kerker 截断修复后，`mixing_beta_mag=0.1` 不再自动关闭磁预条件；
   推荐设置仍稳定收敛。默认 `(0.4,1.6,0)` 仍失败，但会给出明确警告。
3. 收敛问题的主要矛盾仍是“默认磁混合过强 + 磁近简并”；P0.2（平滑阈值）、
   P0.3（τ 正则一致）和 P2（信赖域/ADIIS）尚未实现。
4. Fe₂ 的 x/y/z 能量差回到 ~5 meV，来自不同局部磁态/收敛路径；需要约束/初态固定。

## 6. 下一步

1. P0.2：把 `sgn` 硬阈值改为 C2 平滑切换并在势中包含导数；
   需同步更新共线极限单测与 SCANL 参考值。
2. P0.3：把 τ 投影的正则化方向定义进能量，使反向严格变分。
3. P2：在 `Charge_Mixing` 中加残差信赖域/自适应阻尼；或引入 ADIIS。
4. P3：nspin=4 meta 的 DeltaSpin/FSM 支持 + PBE→r2SCAN→r2SCAN‑L 同伦。
5. 长期：KS 直接最小化 + 线搜索（复用 OFDFT 线搜索基础设施）。
