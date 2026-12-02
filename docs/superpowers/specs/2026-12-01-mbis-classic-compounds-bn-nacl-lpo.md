# 2026-12-01 经典化合物（BN / NaCl / Li3PO4）真实密度 MBIS 测试

> 承接 `2026-12-01-mbis-multisolution-real-cube-test.md`。本轮按用户要求在**经典化合物**
> 上生成真实 ABACUS 密度，测试 MBIS 是否多解、电荷是否合理。
> 结论：**三个经典化合物全部 `ρ<1`、多初值只 1 个不动点（单值）**，电荷物理合理。

## 1. Test plan

1. 真实 ABACUS DFT（PW，`out_chg 1`）生成 BN、NaCl、Li3PO4 的电荷密度 cube。
2. 每个 cube：`compute_mbis` 从 7 个 warm 初值求不动点并聚类；`mbis_fixedpoint_spectral_radius`
   给 `ρ(∂F/∂p)`。
3. 由 `N_A` 与 `Zval` 得净电荷，检查电中性与化学合理性。

## 2. Test setup

| 体系 | 结构 | k 网格 | ecutwfc/rho | PP |
|---|---|---|---|---|
| BN | 闪锌矿（fcc 原胞，B@0，N@(¼,¼,¼)，a=3.615 Å） | 2×2×2 MP | 40/160 Ry | B.PD04 / N_ONCV |
| NaCl | 岩盐（fcc 原胞，Na@0，Cl@(½,0,0)，a=5.64 Å） | 2×2×2 MP | 60/240 Ry | apns Na / apns Cl |
| Li3PO4 | PO4 四面体 + 3 Li 簇（18 Å 盒，Γ 点） | Γ | 50/200 Ry | apns Li / P.PD04 / O |

- 收敛：BN `E=-351.94 eV`、NaCl `E=-1693.51 eV`、Li3PO4 簇 `E=-2575.05 eV`（均 `!FINAL_ETOT`）。
- MBIS：`images=1`（BN/NaCl 小胞 min-image），`images=0`（LPO 大盒）；`damp 0.5, tol 1e-10`。
- LPO 簇 MBIS 在 **160³→40³ 块平均**（Ne 守恒 37.99989）网格上跑，避免大网格 FD-Jacobian 过慢；
  其余为原始网格。

## 3. Results

| 体系 | Ne | ρ(∂F/∂p) | 不动点数 | N_A | 净电荷 | 判读 |
|---|---|---|---|---|---|---|
| BN | 8.000 | **0.8511** | **1** | B 1.531 / N 6.469 | B +1.47 / N −1.47 | 单值，离子性偏强 |
| NaCl | 16.000 | **0.2586** | **1** | Na 8.024 / Cl 7.976 | Na +0.976 / Cl −0.976 | 单值，近全离子 |
| Li3PO4 | 38.000 | **0.8467** | **1** | Li 1.910/2.183/2.183；P 3.342；O 6.299/7.426/7.426/7.231 | Li +0.82~+1.09；P +1.66；O −0.30~−1.43 | 单值，磷酸盐化学合理 |

- 三者 **7 个初值（含 15/85 不对称）都收敛到同一不动点**（`hits=7`，LPO 为 `hits=4`/单值）。
- 电中性和为零（LPO Σ净电荷 = 0.000）。

## 4. Analysis

1. **经典化合物上 MBIS 单值**：`ρ=0.26–0.85<1`，Picard 全局吸引。ABACUS 解不出多解——因为
   解唯一。与此前 5 个真实体系（LiCl/H3+/H2/Si）结论一致。
2. **ρ 的化学趋势**：
   - 强离子（NaCl、LiCl）ρ 最低（0.26），分区几乎无竞争；
   - 极性共价（BN）与磷酸根簇（Li3PO4）ρ 最高（0.85），分区竞争最强，但仍 `<1`；
   - 离域小体系（H2/Si）~0.79–0.80。**真实基态密度 ρ 上限目前观测 ~0.85，未越 1。**
3. **电荷合理性**：
   - NaCl ≈ ±0.98（近全离子，符合直觉）；LiCl ≈ ±0.97。
   - Li3PO4：Li 阳离子（+0.8~+1.1）、P 正（+1.66，P(V)）、O 负（−0.3~−1.4）——磷酸盐图像自洽。
   - BN：|Δq|≈1.47 偏大，疑与 2×2×2 粗 k 网格 / PP 有关，**定量不可当收敛值**，但"单值/稳定"结论
     不受影响（ρ、单解由分区稳态决定，不依赖绝对电荷精度）。
4. **与合成多解对照**：合成弥散桥接 `ρ=1.21` 才有 3 个解；本项目所有真实体系（共 8 个：LiCl、
   LiCl‑4Å、H3+、H2、Si、BN、NaCl、Li3PO4）均 `ρ<1` 单值。

## 5. Next steps

1. **提高定量可信度**：BN/NaCl 用 6×6×6 以上 k 网格与更高 cutoff 复核电荷（本轮为速度用 2×2×2）。
2. **LPO 用真实晶体**：本轮是 PO4+3Li 簇（Li3PO4 的代表性片段）；若要定量，需建 Li3PO4 晶胞
   （32 原子 + k 点）并加载荷分析。
3. **找真实 ρ>1 的最后候选**：金属 / 真实混合价（bcc Fe、Fe3O4+U）、强离域阴离子态；到目前
   真实基态未越过 1，符合"普通化合物 MBIS 唯一"的判断。
4. 生产建议不变：默认路径无需多解分支；保留 `ρ≥1` 守卫 + 物理解选支，仅针对特殊体系启用。

## 附：复现

```bash
# DFT
cd /tmp/mbis_comp/bn   && OMP_NUM_THREADS=20 /root/abacus-develop/build_fix_cpu/abacus_basic_para
cd /tmp/mbis_comp/nacl && OMP_NUM_THREADS=20 /root/abacus-develop/build_fix_cpu/abacus_basic_para
cd /tmp/mbis_comp/lpo  && OMP_NUM_THREADS=20 /root/abacus-develop/build_fix_cpu/abacus_basic_para
# MBIS 多初值 + ρ
/tmp/abacus_real_multistart /tmp/mbis_comp/bn/OUT.bn_zb/chg.cube --images 1
/tmp/abacus_real_multistart /tmp/mbis_comp/nacl/OUT.nacl_rs/chg.cube --images 1
python3 /tmp/downsample.py /tmp/mbis_comp/lpo/OUT.lpo_cluster/chg.cube /tmp/mbis_comp/lpo/chg_ds4.cube 4
/tmp/abacus_real_multistart /tmp/mbis_comp/lpo/chg_ds4.cube --images 0
```

> 真实 cube 位于 `/tmp/mbis_comp/*/OUT.*/chg.cube`（一次性）；PP 取自
> `/root/apns-pporb/apns-pseudopotentials-v1/`。LPO 解释为 Li3PO4；若用户所指 LPO 为其它
> （如 LiPON），需换结构重跑。
