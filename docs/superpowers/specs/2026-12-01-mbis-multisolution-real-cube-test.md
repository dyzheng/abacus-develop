# 2026-12-01 MBIS 多解：真实 ABACUS 密度实测

> 承接 `2026-12-01-mbis-multisolution-abacus-test.md`（合成密度多解）。本轮用**真实
> ABACUS DFT 跑出的 cube** + 仓库真实 cube，回答"真实体系 MBIS 是否多解、ABACUS 能否解出"。
> 结论先行：**5 个真实体系全部 `ρ(∂F/∂p)<1`、7 个初值只收敛到 1 个不动点 → 真实数据上 MBIS 单值。

## 1. Test plan

1. 用真实 ABACUS（`build_fix_cpu/abacus_basic_para`，PW，`out_chg 1`）生成真实电荷密度 cube：
   LiCl(平衡键)、LiCl(拉伸 4 Å)、H3+（线型对称，2 e 离域于 3 中心）。
2. 另取仓库真实 cube：H2 类 `source/.../chg.cube`、Si 多 k `tests/03_NAO_multik/.../chg.cube`。
3. 对每个真实 cube：用 `compute_mbis` 从 **7 个不同 warm 初值**（对称 / 15‑85 / 85‑15 不对称 /
   ζ∈{0.5,1,2,4}）求解，聚类不动点个数；用 `mbis_fixedpoint_spectral_radius` 判稳。
4. 与合成桥接案例（ρ=1.21，多解）对照。

## 2. Test setup

真实计算 INPUT（PW，Gamma-only，15 Å 盒，`ecutwfc 40 / ecutrho 160`，`scf_thr 1e-7`，
`symmetry 0`，`out_chg 1`）：
- LiCl：Li(7.5,7.5,7.5)、Cl(7.5,7.5,9.52) Å，Li_APNS/Cl_APNS。
- LiCl‑4Å：Li(7.5,7.5,5.5)、Cl(7.5,7.5,9.5) Å。
- H3+：H 线型 z=6.55/7.50/8.45 Å（键 0.95 Å），`nelec 2`，H_ONCV_PBE。
- 真实 cube 读取：`mbis_alm_stability` / 自写 `real_multistart`（`-I tools -I source`）。
- MBIS：`cutoff 1e6`、`damp 0.5`、`tol 1e-10`、`max_iter 5000`；小胞用 `images=1`（min-image），
  大盒用 `images=0`。

## 3. Results

### 3.1 真实 cube 多初值（7 起点）

| 体系 | 来源 | Ne | ρ(∂F/∂p) | 不动点数 | N | 备注 |
|---|---|---|---|---|---|---|
| LiCl（平衡，2.02 Å） | 本轮 ABACUS | 10.000 | **0.2687** | **1** | 2.033 / 7.967 | Li⁺/Cl⁻≈0.97，物理 |
| LiCl（拉伸 4.0 Å） | 本轮 ABACUS | 10.000 | **0.2778** | **1** | 2.083 / 7.917 | 仍单值 |
| H3+（线型对称） | 本轮 ABACUS | 1.99998 | **0.7458** | **1** | 0.375 / 1.249 / 0.375 | 中心占多数，单值 |
| H2（测试 fixture） | 仓库 cube | 2.000 | **0.7916** | **1** | 1.000 / 1.000 | min-image |
| Si 多 k | 仓库 cube | 8.000 | **0.7989** | **1** | 3.990 / 4.010 | min-image |

**7 个初值（含强不对称 15/85）在每个真实体系都收敛到同一个不动点**（hits=7）。

### 3.2 对照：合成桥接密度

| 初值 | N0,N1 | ζ0,ζ1 | ρ | D | 判读 |
|---|---|---|---|---|---|
| 对称 | 1.46901,1.46901 | 0.960,0.960 | **1.2125** | 0.2181 | 鞍点 |
| 15/85 | 0.96630,1.97171 | 1.683,0.786 | 0.8809 | 0.0907 | 稳定 |
| 85/15 | 1.97171,0.96630 | 0.786,1.683 | 0.8809 | 0.0907 | 稳定 |

→ 合成：3 个不动点；真实：全部 1 个。

### 3.3 真实数据上暴露的两个缺陷

1. **Si 小胞 `images=0` 退化**：`ρ=1.0000`，解跑到 `N=(0.00016, 8.0)`、`ζ0=3.1e6`（ζ 爆炸）、
   `D=1e15` —— direct‑pro corner 低估导致的分区 runaway；`images=1` 修正为 `ρ=0.7989`、
   `N=(3.99,4.01)` 正常。
2. **`compute_mbis` 停止判据只看 N**：对称体系 ζ 未收敛即退出（详见上一份合成报告）。

## 4. Analysis

1. **真实基态密度落在收缩区**：5 个真实体系 `ρ=0.27–0.80`，全部 `<1`。Picard 全局吸引 →
   无论初值多不对称，都回到唯一不动点。**ABACUS 在真实数据上解不出多解，因为解本身唯一。**
2. **多解需要 `ρ>1`**：只有合成的强弥散"桥接"密度（ζ_b=0.3，非物理的离域电子云）把 ρ 推到
   1.21 才出现（对称鞍点 + 一对镜像稳定破缺解，pitchfork）。这在真实基态里没有出现。
3. **离 1 最近的真实体系是离域小体系**（H2 0.79、Si 0.80、H3+ 0.75）；离子/局域体系最低
   （LiCl 0.27）。趋势与"竞争越强 ρ 越大"一致，但真实基态仍未越过 1。
4. **对"真实电荷"的旁证**：LiCl 平衡 `N=(2.033,7.967)` ⇒ Li +0.967 / Cl −0.967，与离子性一致；
   H3+ 中心 1.25 e、两端各 0.375 e，物理合理。真实数据上 MBIS 电荷是**唯一且合理**的。

## 5. Next steps

1. **唯一可能越过 ρ>1 的真实候选**：金属/强离域（如 bcc Fe 金属、金属 slab）、真实混合价
   （Fe3O4，需 DFT+U，且项目记录其 SCF 难收敛）。需专门跑并测 ρ；本轮受成本未做。
2. **修停止判据**：`res=max|N'−N|` → 同时含 `|ζ'−ζ|`，避免对称体系假收敛（本轮 Si/images=0
   的 runaway 也与该判据有关联）。
3. **小胞默认 `images≥1`**：Si `images=0` 退化已复现，建议 `build_mbis` 自动检测并默认 min-image。
4. **结论固化**：默认生产路径（真实基态）不需要多解分支逻辑；`ρ≥1` 守卫 + 物理解选支仅在
   金属/混合价等特殊体系才需启用。

## 附：复现

```bash
# 生成真实 cube（示例 LiCl）
cd /tmp/mbis_real/licl && /root/abacus-develop/build_fix_cpu/abacus_basic_para
# 真实 cube 多初值
g++ -std=c++14 -O2 -fopenmp -I tools -I source /tmp/abacus_real_multistart.cpp \
  source/source_estate/module_mbis_alm/mbis_alm.cpp \
  source/source_estate/module_mbis_alm/mbis_alm_gpu_stub.cpp -o /tmp/abacus_real_multistart
/tmp/abacus_real_multistart /tmp/mbis_real/licl/OUT.licl_real/chg.cube --images 0
```

> 真实 cube 位于 `/tmp/mbis_real/{licl,licl4,h3plus}/OUT.*/chg.cube`（一次性，未入库）；
> 如需长期回归建议把 INPUT/STRU 迁入 `cloud_tests/jobs/` 并加断言。
