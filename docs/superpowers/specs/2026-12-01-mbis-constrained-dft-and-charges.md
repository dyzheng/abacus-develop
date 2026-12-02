# 2026-12-01 用 MBIS 做约束 DFT 与计算原子电荷：设置指南

> 面向使用者的操作手册：如何在 ABACUS 里用 MBIS（Minimal-Basis Iterative Stockholder）
> 作为约束权重做**约束 DFT**，以及如何**输出/计算每个原子的 MBIS 电荷**。
> 代码/示例位置：`examples/35_constraint/`、`source/source_estate/module_constraint/`、
> `tools/mbis_prototype.py`。

## 0. 一句话区分两种用法

- **约束 DFT（MBIS 当权重）**：给每个片段一个目标电荷 `b_A`，ABACUS 通过外场把密度推到
  `∫ w_A ρ = b_A`，得到 `E(b)`。开关：`constraint true` + `constraint_weight_type mbis`。
- **只算电荷（不约束）**：跑一次普通 SCF 输出 `chg.cube`，用 `tools/mbis_prototype.py` 做
  MBIS 分区，得到每原子 `N_A`、净电荷 `Q_A=Zval_A−N_A`、偶极等。

两者共享同一套 MBIS 权重（单 Slater 股票的实空间分区）。

---

## 1. 约束 DFT 的最小 INPUT

```text
INPUT_PARAMETERS
suffix              mbis_constraint
calculation         scf
basis_type          pw            # 约束框架当前文档支持 PW
gamma_only          1
nspin               1             # charge 约束用 1；spin 约束用 2
nbands              8
ecutwfc             40
ecutrho             160
scf_thr             1.0e-6
scf_nmax            100
symmetry            0
pseudo_dir          .
smearing_method     gaussian
smearing_sigma      0.01
mixing_type         broyden
mixing_beta         0.4
device              cpu

# ---- MBIS 约束 ----
constraint                    true
constraint_type               charge        # charge | spin（v2 文件里也可逐条指定）
constraint_weight_type        mbis          # becke | hirshfeld | mbis
constraint_target_file        constraint_target.json
constraint_target_mode        delta         # delta（相对参考的偏移）| absolute（绝对目标）

constraint_mbis_images        1             # 小胞/常规胞必须≥1（min-image）
constraint_mbis_cutoff        10.0          # Bohr；弥散/带电体系可加大
constraint_mbis_tol           1e-8
constraint_mbis_max_iter      200
constraint_mbis_defer_reference 1           # 只在参考密度收敛时建一次权重（省时）

constraint_thr                1.0e-3        # 每个约束 |q−t| < thr 判收敛（e）
constraint_step_max           0.1           # 每步 |Δμ| 上限（Ry）
constraint_kappa_min          0.3           # 割线 |dQ/dμ| 下限；MBIS 常偏 stiff
constraint_mu_max             5.0           # |μ| 硬上限（Ry）
constraint_branch_tol         0             # 能量分支守卫：-1 自动 / 0 关
```

配套 `constraint_target.json`（v2 格式，推荐）：

```json
{"constraints":[
 {"type":"charge","target":0.05,"atoms":[0]},
 {"type":"charge","target":-0.05,"atoms":[1]}
]}
```

- `target` 语义由 `constraint_target_mode` 决定：
  - **delta**：相对自由（μ=0）参考电荷的**偏移**（e）。多个片段 target 之和应为 0（总电子数不变）。
  - **absolute**：**绝对**目标电荷（e）。此时可配 `constraint_start_constrained 1` +
    每条 `"initial_mu"`，跳过自由参考直接进约束相（拉伸/解离体系防 sloshing）。
- `atoms` 是片段内原子索引（0 基）；不给则片段 i 默认原子 i。
- 旧 v1 格式仍支持（但**不能与 v2 混用**）：
  `{"targets":[0.05,-0.05], "atoms":[[0],[1]]}`。

### 自旋约束（磁矩）

```text
nspin                 2
constraint_type       spin
constraint_weight_type mbis
```
`constraint_target.json`：
```json
{"constraints":[
 {"type":"spin","target":0.0,"atoms":[0]},
 {"type":"spin","target":0.0,"atoms":[1]}
]}
```
delta 目标 `0` 表示"保持参考磁矩"，常用于隔离 MBIS 成本/参考延迟。

---

## 2. 关键参数速查

| 参数 | 默认 | 作用 / 调法 |
|---|---|---|
| `constraint` | false | 总开关 |
| `constraint_type` | charge | `charge` 或 `spin`（v2 文件逐条 `type` 优先） |
| `constraint_weight_type` | becke | 选 `mbis` 用 MBIS 分区 |
| `constraint_target_file` | — | 目标 JSON |
| `constraint_target_mode` | delta | `delta` / `absolute` |
| `constraint_mbis_images` | 0 | **小胞/常规胞设 1**（甚至 2）；大盒可 0。否则 corner 低估→破缺/乱值 |
| `constraint_mbis_cutoff` | 10 Bohr | 弥散/阴离子/带电体加大（12–20），否则尾部漏计会被警告 |
| `constraint_mbis_tol` | 1e-8 | 定点布居容差；目标 1e-3 级用 1e-6 可省迭代 |
| `constraint_mbis_max_iter` | 200 | Picard 上限（热启动一般 10–50 步） |
| `constraint_mbis_defer_reference` | true | 参考相只在收敛帧建一次权重，省 `O(SCF)` 次 MBIS |
| `constraint_thr` | 1e-4 e | 外环收敛阈值 |
| `constraint_step_max` | 0.05 Ry | 每步 μ 增量上限；加速可 0.1–1.5（注意分支翻转） |
| `constraint_step_probe` | 0 | 首步试探步上限；0 沿用 step_max |
| `constraint_kappa_min` | 0.3 e/Ry | **MBIS 常 stiff（|dQ/dμ|≈0.04）→ 设 0.01–0.02**，否则外环爬行 |
| `constraint_mu_max` | 5 Ry | μ 硬上限 |
| `constraint_branch_tol` | -1 自动 | 能量分支守卫；混合价/磁性建议显式 1e-3 Ry 或 0 |
| `constraint_start_constrained` | false | absolute 模式直接带 `initial_mu` 进入约束相 |
| `constraint_dassp_diag` | false | 追加 `condM/rank/dropRes/muGauge` 诊断（只读） |

> **stiff 通道经验**（LiCl MBIS `|dQ/dμ|≈0.036`）：`constraint_kappa_min 0.01` +
> `constraint_step_max 1.5` 可把 ~28 外步降到 ~3 步。

---

## 3. 运行与判读输出

运行完成后（`OUT.<suffix>/running_scf.log`）关注：

1. `!FINAL_ETOT_IS ...`：总能量。
2. `CONSTRAINT_AUDIT ...`：约束审计行。

```
CONSTRAINT_AUDIT nconstraint=2 e_con=... max_residual=... total_charge=... nelec=... maxdev=...
CONSTRAINT_AUDIT c[0] kind=charge q=... t=... mu=... res=...
CONSTRAINT_AUDIT c[1] kind=charge q=... t=... mu=... res=...
```

- `q`：测得的约束观测量；`t`：目标；`res=q−t`（判据 `|res| < constraint_thr`）。
- `mu`：约束乘子（Ry），物理上 `∂E*/∂b=−μ`。多片段时 μ 只定到**共同平移 gauge**，比较时去均值。
- `total_charge / nelec / maxdev`：总电荷/电子数一致性核对（应 `maxdev≈0`）。
- 收敛判据：`max_residual < constraint_thr` 且 SCF `CONVERGED`；若出现 `BRANCH_FLIP` 说明
  约束态跑到更低能量分支，**结果不可信**，需加 DFT+U / 调初值 / 收紧 `constraint_branch_tol`。
- 能量记账：`cc_escon = −Σ_α μ_α Q_α`（DeltaSpin 形式，已扣除约束势 `∫V_con ρ`）。

---

## 4. 如何计算/输出 MBIS 原子电荷

### 方式 A：从一次普通 SCF 的电荷密度（推荐做"电荷量分析"）

```text
out_chg   1        # nspin=1 → chg.cube；nspin=2 → chgs1.cube, chgs2.cube
```
然后：
```bash
python3 tools/mbis_prototype.py OUT.<suffix>/chg.cube                 # 大盒
python3 tools/mbis_prototype.py OUT.<suffix>/chg.cube --images 1      # 小胞/需要 min-image
python3 tools/mbis_prototype.py OUT.<suffix>/chgs1.cube OUT.<suffix>/chgs2.cube  # nspin=2，含自旋
```
输出每个原子的：
```
N=<电子布居>  netQ=<Zval−N>  zeta=<Slater 指数>  m_spin=<盆地自旋>  mu_local=<局域偶极>
sum N（应≈总电子数）   mu_mol（分子偶极）
```
- **净电荷** `Q_A = Zval_A − N_A`（`Zval` 取赝势价电子数）。
- cube 单位为 Bohr，密度 Bohr⁻³；小胞务必 `--images 1`。
- 这是**实空间分区**电荷，不是形式氧化态；判断合理性看符号/排序/电中性/跨体系一致性。

### 方式 B：约束运行里的 `q`
约束运行时 `CONSTRAINT_AUDIT` 的 `q` 就是当前密度下的 MBIS 约束观测量（charge 或 spin），
`t` 是目标——可以直接用它监控"电荷是否到达目标"。若要看**每原子**净电荷，用方式 A 对同一
收敛密度（`out_chg 1`）跑 `mbis_prototype.py`。

### 其它
- `out_mul 1` 输出 Mulliken 布居（可与 MBIS 对比，但基组依赖强，不建议作为主判据）。
- 高级：C++ 工具 `tools/mbis_alm_cube.cpp`、`tools/mbis_alm_stability.cpp` 可直接在 cube 上
  跑 MBIS 并给 `N/ζ`、固定点谱半径 `ρ(∂F/∂p)`（<1 唯一稳定；≥1 才可能多解）。

---

## 5. 常见坑

1. **小胞忘开 `constraint_mbis_images`**：原子在胞边界（bcc/常规胞）时 direct(0) 会 corner
   低估 → 对称破缺/乱电荷。小胞一律 `≥1`。
2. **弥散/带电体系 cutoff 太小**：10 Bohr 可能漏计真空尾部；日志会警告观测电荷和 ≠ nelec，
   此时加大 `constraint_mbis_cutoff`。
3. **stiff 通道不调 `kappa_min`**：默认 0.3 会让每个外步只走 `step_max`，收敛极慢；
   MBIS 常 `|dQ/dμ|≈0.04`，设 `kappa_min≈0.01`。
4. **target 不满足守恒**：delta 模式多片段 target 之和应为 0（总电子数不变）；absolute 模式
   各 target 之和要与体系总电荷一致，否则不可行。
5. **初值/分支**：强关联/混合价（FeO、Fe3O4）需要 DFT+U，否则 SCF 换态、`BRANCH_FLIP`。
6. **多解**：真实基态密度 MBIS 一般 `ρ<1` 唯一；但电荷转移/极弥散特殊体系可能多解，需多初值
   + 稳定性/物理判据选支（见 `2026-12-01-mbis-multisolution-*.md`）。
7. **gauge**：多片段 μ 只定到共同平移，报告约束力要去均值。

---

## 6. 现成示例

| 目录 | 内容 |
|---|---|
| `examples/35_constraint/02_charged_ionic` | LiCl⁺ 两个 MBIS **电荷**约束（delta ±0.05） |
| `examples/35_constraint/04_spin_fe2` | bcc Fe₂ 两个 MBIS **自旋**约束（delta 0） |
| `examples/35_constraint/03_charged_anion_cutoff` | Cl⁻ 展示 `constraint_mbis_cutoff` 的影响 |
| `examples/35_constraint/05_fe3o4_mixed_valence` | Fe₃O₄ 混合价 MBIS（LCAO+U，进阶） |
| `examples/35_constraint/01_fixed_mu_dipole` | 固定 μ 的偶极 saw 约束（等价外电场） |

最简验证流程：
```bash
cd examples/35_constraint/02_charged_ionic
# 按需修改 pseudo_dir/orbital_dir 指向你的赝势/轨道
# 运行 abacus_basic_para 或 mpirun -np N abacus
grep CONSTRAINT_AUDIT OUT.charged_ionic/running_scf.log
```

---

## 7. 参考

- 公式/算法：`docs/superpowers/specs/mbis-why-better-and-roadmap.md`、
  `mbis-development-history.md`。
- 真实体系电荷/多解测试：`2026-12-01-mbis-classic-compounds-bn-nacl-lpo.md`、
  `2026-12-01-mbis-net-charge-reasonableness.md`、`2026-12-01-mbis-multisolution-real-cube-test.md`。
- 代码：`source/source_estate/module_constraint/`、`source/source_estate/module_mbis_alm/`、
  `tools/mbis_prototype.py`。
