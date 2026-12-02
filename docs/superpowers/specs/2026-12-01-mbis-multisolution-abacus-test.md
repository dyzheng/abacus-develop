# 2026-12-01 MBIS 多解案例构造与 ABACUS 实测

> 目的：回答"MBIS 是否真的能出现多解、ABACUS 能否解出多解"。构造一个物理可解释的
> 电荷转移/等价原子多解案例，用**真实 ABACUS 模块**（`compute_mbis` +
> `mbis_fixedpoint_spectral_radius`）验证多解是否存在、哪些是稳定解。

## 1. Test plan（要验证什么）

1. 构造"可能有 MBIS 多解"的典型场景：两等价位点 + 位点间可被任一位点认领的**弥散桥接密度**
   （等价于混合价 / 电荷转移双稳态），扫描参数找 `ρ(∂F/∂p) ≥ 1`（对称不动点失稳判据）。
2. 在该参数下做多初值 Picard，统计是否出现**互相区别的稳定不动点**。
3. 用真实 `compute_mbis`（含 `warm_N/warm_zeta` 初值）从不同起点求解，确认 ABACUS 能落到
   多个解；用 `mbis_fixedpoint_spectral_radius` 分类稳定/不稳定。
4. 对照真实物理密度（`chg.cube`），确认常规体系是 `ρ<1` 唯一解。

## 2. Test setup（体系/参数/输入）

- 构造密度（固定外场输入）：两个 Slater 位点 R=(0,0,±sep/2)，加中点桥接 Slater：
  `ρ = Slater(R0;ζw) + Slater(R1;ζw) + B·Slater(mid;ζb)`，`Slater(r;ζ)=ζ³/8π·e^{−ζr}`。
- 网格 32³，立方盒 L=14 Bohr，格心取点（与 ABACUS `Grid::point` 一致）。
- 关键参数（找到的失稳点）：`sep=1.5, ζw=1.5, B=2.0, ζb=0.3` ⇒ Ne=2.938。
- ABACUS 模块：`source/source_estate/module_mbis_alm`（CPU，`images=0`，`damp=0.5`,
  `tol=1e-10`, `max_iter=5000`, `cutoff` 大）。
- 对照：`source/source_estate/test/support/chg.cube`（周期 H2 类，2×H@z≈0.66/9.34）。

## 3. Results（原始结果）

### 3.1 Python 定位（同一更新公式）

参数扫描中最强者：`sep=1.5, ζw=1.5, B=2.0, ζb=0.3`，`ρ(∂F/∂p)=1.2125`（对称点失稳）。
多初值（frac∈{0.15..0.85}, ζ0∈{0.3..5}）聚出 3 个不动点：

```
N=(0.96630,1.97171)  z=(1.6828,0.7856)  hits=12
N=(1.46901,1.46901)  z=(0.9602,0.9602)  hits=6
N=(1.97171,0.96630)  z=(0.7856,1.6828)  hits=12
```

### 3.2 真实 ABACUS `compute_mbis` 实测

`Ne=2.938012`，不同 warm 起点：

| start | N0,N1 | ζ0,ζ1 | ρ(∂F/∂p) | D | 判读 |
|---|---|---|---|---|---|
| 对称 warm `0.9·(Ne/2)` | (1.46901, 1.46901) | (0.96022, 0.96022) | **1.2125** | 0.218105 | 对称=鞍点 |
| asym 15/85, ζ=1,1 | (0.96630, 1.97171) | (1.68282, 0.78556) | 0.8809 | 0.090738 | 破缺=稳定 |
| asym 85/15, ζ=1,1 | (1.97171, 0.96630) | (0.78556, 1.68282) | 0.8809 | 0.090738 | 镜像破缺=稳定 |
| asym 15/85, ζ=2,0.5 | (0.96630, 1.97171) | (1.68282, 0.78556) | 0.8809 | 0.090738 | 同上 |
| 规范冷启动 `(Zval, ζ=1.5)` | (1.46901, 1.46901) | **(1.24074, 1.24074)** | 1.2309 | 0.328326 | ζ未收敛即退出 |

⇒ **ABACUS 确实解出多解**：同一密度，随初值不同落到 3 个自洽解；对称 `ρ>1`（不稳定）、
两个破缺 `ρ<1`（稳定、D 更低）。

### 3.3 真实密度对照

`chg.cube`（H2 类）：

```
images=0: ρ=0.2272  N=(0.27392,1.72608) ζ=(3.115,0.326)   # 两 H 在 direct 下不等价（伪破缺）
images=1: ρ=0.7916  N=(1.00000,1.00000) ζ=(2.255,2.255)   # 最小镜像，唯一对称稳定解
```

## 4. Analysis（分析）

1. **多解的确切条件**：Picard 映射 `F: (N,ζ)→(N',ζ')` 的谱半径 `ρ(∂F/∂p)≥1` 时才出现
   真多解（对称点失稳 → 一对镜像破缺稳定解，pitchfork）。本例 `ρ=1.21`。
2. **物理对应**：桥接弥散密度 = 位点间共享电子云（混合价/电荷转移），两位点竞争 → 电荷
   可"归属 A"或"归属 B"两套自洽解，与文献机制一致。**这是 MBIS 电荷非唯一的典型场景**。
3. **常规体系唯一**：真实 `chg.cube`（最小镜像）`ρ=0.79<1`；项目历史 LiCl 0.295、Fe2 0.309。
   ⇒ 普通闭壳分子/晶体落在收缩区，`compute_mbis` 给唯一稳定解。多解不是默认形态，但在
   电荷转移/强共享密度体系会真实发生。
4. **发现一个真实缺陷**：`compute_mbis` 停止判据 `res=max|N'−N|` 只看 N。对称体系里 N 被
   对称性钉住（恒为 Ne/2），首步 `res≈0` 即退出，**ζ 停在 1.24（未收敛）**，还返回
   `ρ=1.23` 的不稳定点、D 最大。规范冷启动因此会给出"假收敛的对称解"。
5. **D 选择在本例可行但不通用**：破缺 D(0.0907) < 对称 D(0.218)，最低 D 会选物理破缺解；
   但历史已证明 `ζ→0` 均匀分割使 D=0 退化，故 D **不能**作通用选解准则。

## 5. Next steps（下一步）

1. **修停止判据**：`compute_mbis` 的 `res` 改为同时含 `|ζ'−ζ|`（或相对残差），消除对称体系
   的提前退出；补单测（对称 dimer，冷启动必须收敛 ζ 到同一值）。
2. **多解检测工具化**：把本轮的"`ρ≥1` 扫描 + 多初值聚类"做成 `tools/mbis_bistability.py` /
   C++ 诊断，输出 `ρ`、候选解集与稳定分类，避免人工猜。
3. **不动点选择策略**：`ρ≥1` 时不应用单一冷启动；需（a）warm/几何扰动多初值 + 稳定性
   `ρ<1` 认证，（b）配合物理判据（局域矩/总能量）选支，并显式报告"分支依赖初值"。
4. **真实电荷转移体系验证**：在含混合价/强极化的真实算例（如 Fe³⁺/Fe²⁺ 二聚、拉伸异核
   双原子）上测 `ρ`，确认生产路径是否可能落入破缺支。

## 附：复现

```bash
# 定位失稳参数（Python，镜像 ABACUS 更新公式）
python3 /tmp/mbis_bistable.py
# 真实 ABACUS 模块多初值复现
g++ -std=c++14 -O2 -fopenmp -I source /tmp/abacus_multisol.cpp \
    source/source_estate/module_mbis_alm/mbis_alm.cpp \
    source/source_estate/module_mbis_alm/mbis_alm_gpu_stub.cpp -o /tmp/abacus_multisol
/tmp/abacus_multisol
# 真实密度对照
g++ -std=c++14 -O2 -fopenmp -I tools -I source tools/mbis_alm_stability.cpp \
    source/source_estate/module_mbis_alm/mbis_alm.cpp \
    source/source_estate/module_mbis_alm/mbis_alm_gpu_stub.cpp -o /tmp/mbis_stab
/tmp/mbis_stab source/source_estate/test/support/chg.cube --images 1
```

> 注：`/tmp/*.cpp|py` 为一次性诊断脚本；如需长期保留，建议迁入 `tools/` 并加回归。
