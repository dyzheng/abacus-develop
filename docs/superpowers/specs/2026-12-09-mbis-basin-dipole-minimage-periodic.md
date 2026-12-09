# 2026-12-09 — MBIS 逐原子偶极：周期 min-image 修正与验证

## 1. 测试计划
1. 修正 `WeightGrid::basin_dipole_report`：逐原子 basin 偶极 `p_A` 的位移 `r−R_A` 改用
   **周期最小像**（复用已存在的 `min_image_displacement`），使周期体系正确。
2. 非回归：`MODULE_ESTATE_constraint_weight_grid`/`_io` 单测（含 `MbisBasinDipoleClosure`、
   `MbisAtomDipolePlumbing`）通过；孤立分子结果不变。
3. 周期验证：水盒（4×H₂O，周期 10 Å）在 `images=0` vs `images=1` 下对比电子数闭合、
   恒等式残差、逐原子/逐分子偶极；并与分子 H₂O（气相 1.945 D）对比。

## 2. 变更
- `source/source_estate/module_constraint/weight_grid.cpp`（`basin_dipole_report`）：
  - 新增 `rfrac = grid_fraction(ir)`；
  - `d = rpos - Rcart[iat]` → `d = min_image_displacement(taud[iat], rfrac)`（周期最小像；
    对孤立/非回卷格点退化为直接位移）。
- `constraint_loop.cpp`：报告标题改为 "minimum-image displacement"，并注明 `p_A` 为最小像、
  `D_A` 原点相关、周期下 `D_part−D_direct` 残差反映 Berry 周期性。

## 3. 结果

### 3.1 单元测试（非回归）
`ctest -R 'MODULE_ESTATE_constraint_weight_grid$|MODULE_ESTATE_constraint_io$'`：**2/2 PASSED**
（13.5 s）。min-image 对合成孤立 H₂O（10 Bohr 盒、高斯全含）为无操作，闭合/恒等式判据仍通过。

### 3.2 周期水盒（4 H₂O，10 Å 周期盒，target=0 诊断）

| 配置 | sum_N vs Ne=32 | 恒等式残差 (e·Bohr) | FINAL_ETOT (eV) | 状态 |
|---|---|---|---|---|
| `constraint_mbis_images 0` | 31.997742（缺 2.26e-3） | 0.0363 | −1926.8410 | CONVERGED |
| `constraint_mbis_images 1` | **32.000000（diff 5e-13）** | **0.0180** | −1926.8410 | CONVERGED |

- **周期权重（参数 `images=1`）把电子数闭合从 2.26e-3 修到 5e-13**（截断亏损消除）。
- 逐原子 `p_A` 在 images=0/1 下几乎相同（该盒分子都在胞内侧，min-image≈直接）；`images=1` 下
  恒等式残差 0.018（周期/Berry 项，非积分误差）。
- **能量与 images 无关**（−1926.8410 eV，MBIS 仅观测）。

### 3.3 逐分子偶极 vs 气相（images=1，min-image，周期权重；按 O+2H 分组成中性分子求和）

| 分子 | \|D\| (Debye) |
|---|---|
| 液体 mol0 | 1.990 |
| 液体 mol1 | 2.001 |
| 液体 mol2 | 1.953 |
| 液体 mol3 | 1.937 |
| **液体均值** | **1.970** |
| **气相 H₂O（67 cube）** | **1.945** |

- 液体每分子偶极均值 **1.97 D**，比气相 **1.945 D** 略大（~+1.3%），符合氢键/凝聚相极化增强。
- 盒总偶极（矢量）仍应看 Berry（`∫ρr` 只模胞定义）；此处比较用**中性分子内求和**（平移不变、物理）。

## 4. 分析
- **正确性**：min-image 修正使 `p_A` 周期正确；`images` 参数使权重/电荷周期闭合；对非周期孤立体系
  无回归（min-image=直接，gtest 通过）。
- **语义变化**：周期体系下 `D_part−D_direct` 残差不再 ~1e-13，而是反映 Berry/模胞歧义（0.018–0.036）；
  这是物理事实，非 bug。绝对胞偶极仍需 Berry 相位。
- **限制**：逐原子 Berry 极化分解仍未实现；本箱分子靠内，min-image 与直接差异小，需在小胞/边界原子
  体系上进一步凸显 min-image 的作用。

## 5. 下一步
1. 边界原子/小胞体系验证 min-image 前后 `p_A` 差异显著。
2. 整胞绝对极化改用 Berry（`nscf_berry`）对照；逐分子偶极与之自洽性检查。
3. 逐原子 Berry 分解（研究级）。

## 复现
```
# 水盒诊断（images=0/1）
INPUT: constraint_mbis_atom_dipole 1, constraint_mbis_images {0,1}, target 0（delta）
mpirun -np 1 build/abacus_basic_para
grep -A16 "atom-dipole report" OUT.*/running_scf.log
# 单测
cmake --build build --target MODULE_ESTATE_constraint_weight_grid MODULE_ESTATE_constraint_io
ctest --test-dir build -R "constraint_weight_grid$|constraint_io$"
```

---

## 6. Python 脚本周期性版本（tools/mbis_polarization.py）

- 新增 `--images {0,1}`：`--images>=1` 时，MBIS pro-density 距离与 basin 偶极位移 `r−R_A`
  均用**周期最小像**（cell = N_i·voxel_i，Cartesian↔fractional 换算后 wrap 到 [-0.5,0.5)）；
  `--images 0` 保持直接位移。修复了一处 Cartesian/fractional 混用的 bug（曾致偶极爆到 ~34 D）。
- 几何（每原子的距离与位移向量）在 MBIS 迭代外**预计算一次**（distance 与 N、ζ 无关），加速且更清晰。
- 报告：`volume` 行标注 "periodic minimum-image frame (images>=1)"；周期下提示
  `D_part−D_direct` 差为 Berry/晶格相位，应比较**中性分子内求和**而非 `|D_cell|`。JSON 增加 `images` 字段。

### 6.1 验证（与 C++ in-code 报告一致）
| 用例 | 结果 |
|---|---|
| 分子 H₂O (67) `--images 0` | \|D\|=**1.9454 D**，残差 1.38e-14（回归保持） |
| 水盒 (68) `--images 0` | \|D_cell\|=3.7197 D，闭合精确 |
| 水盒 (68) `--images 1` | \|D_cell\|=**3.688 D**，闭合精确，残差 **0.018**（周期项），max\|p_A\|=0.233 |
| 水盒逐分子（images=1） | 1.990 / 2.001 / 1.955 / 1.938 D（均值 **1.971**） |

逐分子均值 1.971 D 与 C++ in-code 的 1.970 D 一致；均略高于气相 1.945 D（~+1.3%）。

---

## 7. 跨周期边界的 H2O 测试（周期性正确性验证）

构造**同一水分子**在两个位置（10 Å 周期盒，LCAO gamma，同 O-H 几何）：
胞心（O frac 0.5）vs 跨 x=0 边界（O frac 0.005，一个 H 卷绕到 0.929）。

| 位置 | `--images` | \|D\| (Debye) | 说明 |
|---|---|---|---|
| 胞心 | 0 | 1.9492 | 正确 |
| 胞心 | 1 | 1.9492 | 与 0 一致（无卷绕） |
| **跨边界** | 0（直接位移） | **113.9** | ✗ 直接位移对卷绕格点错误 |
| 跨边界 | 1（min-image，原始胞和） | **21.58** | ✗ 单元/胞和分支相关（q_A·L 偏移）|
| **跨边界** | 1 + `--unwrap` | **1.9493** | ✓ 与胞心一致（平移不变）|

- **结论**：min-image `p_A` 本身正确（逐原子 basin 偶极平移不变）；但**原始胞/分子和 `Σ q_A R_A`
  在分子跨边界时分支相关**（一个原子在不同像 → 偏 `q_A·L`）。将原子**解卷绕到共同像**后，
  分子偶极 = **1.9493 D**，与胞心 1.9492 D 完全一致 → **周期性被正确处理**。
- 新增 `--unwrap`（单分子周期盒）：把各原子解卷绕到离原子 0 最近的像，输出平移不变分子偶极；
  多分子盒需按分子分组解卷绕。
- 逐原子 p_A（min-image）在跨边界时也已正确；118 错误全部来自 `Σ q R` 的分支项，解卷绕即修复。
