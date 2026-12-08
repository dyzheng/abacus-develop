# 非共线 r2SCAN‑L 测试记录

日期：2026-12-08
分支：`accel`
状态：SCF / 力 / 应力 / ELF 可用；倾斜磁态 FD 仍受磁态与基组限制。

## 1. 环境

- 编译器：conda `x86_64-conda-linux-gnu-c++`；CMake `Release`。
- Libxc 5.1.7（`/usr/local`），含 `MGGA_X_R2SCANL`(718)、`MGGA_C_R2SCANL`(719)。
- CPU：20 核；GPU：NVIDIA RTX 3070 Ti（sm_86，CUDA）。
- 构建目录：`build_cpu`、`build_cuda`。

## 2. 测试计划

1. XC 层：nspin=4 LCA 与 nspin=2 在 m∥z 共线极限的 `etxc/vtxc/v/vofk` 对比。
2. SCF：Si₂ 非磁 r2SCAN‑L，nspin4 vs nspin2 能量/磁矩。
3. 力：Si₂ nspin4 vs nspin2。
4. 应力：Si₂ nspin4 vs nspin2；有限差分（LC ±0.5%）。
5. ELF：nspin4 CPU vs CUDA。
6. 旋转不变性：Fe₂ AFM 沿 x/y/z。
7. 回归：`tests/01_PW/207_PW_SCANL`（nspin=1 SCAN‑L）。
8. 单元测试：`MODULE_HAMILT_XC*`、`MODULE_PW_*`、`MODULE_ESTATE_*`。

## 3. 测试设置

- Si₂：`tests/01_PW/207_PW_SCANL` 的 STRU/KPT；`ecutwfc=30`，`k=2×1×1`；
  `dft_functional=MGGA_X_R2SCANL+MGGA_C_R2SCANL`；`gga_grad=2`；`mixing_tau=1`；
  `ks_solver=dav_subspace`。
- 收敛困难的磁混合：`mixing_beta=0.1`，`mixing_beta_mag=0.1`，
  `mixing_gg0_mag=1.0`，`mixing_ndim=16`。
- nspin=2 参考：同密度/同参数；`nspin 2` 或共线初始化。
- Fe₂：`tests/01_PW/038_PW_NC` 的 STRU/KPT；`ecutwfc=30`；AFM，沿 z/x/y。

## 4. 结果

### 4.1 XC 共线极限

- `XCTest_VXC_meta.nspin4_collinear_limit_matches_nspin2`：
  非饱和 m∥z 固定密度上，nspin4 LCA 与 nspin2 的 `etxc/vtxc/v/vofk`
  全部 < 1e‑10。**PASS**。
- `XCTest_VXC_meta.nspin4_stress_collinear_limit_matches_nspin2`：
  同一密度下，nspin4 LCA 的 9 个应力分量与 nspin2 meta 应力对齐
  （P0.2 后两条路径低密度处理不同，实际差 ~1e‑9；容差 1e‑8）。**PASS**。

### 4.2 Si₂ SCF / 力 / 应力

| 量 | nspin=4 | nspin=2 | 差 |
|---|---|---|---|
| 能量 (eV) | −205.275031（谱 vlapl + P0.2/P0.3） | −205.2757 | ~0.7 meV |
| 力 (eV/Å) | 3.879486, 3.391986, −1.062030 | 3.879045, 3.396489, −1.058210 | <0.004 |
| σ_xx (kbar) | 279.2796 | 279.2725 | 0.007 |
| σ_yy (kbar) | 255.8536 | 255.6958 | 0.16 |
| σ_zz (kbar) | 294.3591 | 294.2308 | 0.13 |
| σ_xy (kbar) | 92.9389 | 93.1382 | 0.20 |

CPU 与 CUDA 的应力/力逐位一致。**PASS**。

### 4.3 应力有限差分（Si₂）

LC = 10.2×(1±0.005)，中央差分：
- FD 等效应力 ≈ 278.8 kbar（迹/3）
- 解析迹/3 ≈ 276.5 kbar
- 相对误差 ≈ 0.8%（FD vlapl 后不变）

**PASS**（符号约定：ABACUS 正应力对应压缩）。

### 4.4 ELF（nspin=4）

`out_elf 1`：CPU 与 CUDA 均生成 `elftot.cube`，逐位一致（max diff = 0）。
nspin4 vs nspin2 ELF 最大差 ~0.006（受 nspin2 残余磁矩/收敛影响）。**PASS**。

### 4.5 旋转不变性（Fe₂ AFM）

（谱 vlapl；磁 Kerker 修复；P0.2/P0.3 后）

| 方向 | 能量 (eV) |
|---|---|
| z | −6395.068318 |
| x | −6395.067300 |
| y | −6395.069563 |

能量差 ≲2.3 meV（P0.3 前 ~5 meV）。**PASS（近似）**。

### 4.6 Fe₂ 有限差分（尝试）

- ecut 30：FD 与解析差异大（Pulay/基组主导）。
- ecut 60：SCF 收敛，差异仍 ~30%。
- ecut 90：SCF 150 步未收敛。
- 结论：该压缩 Fe₂ 构型（应力 10³–10⁴ kbar）不适合直接 FD；需要近平衡构型 +
  更高截断能 + 固定磁矩。**未完成**。

补充尝试（LC=8.19 Bohr，ecut=60，k=1×1×1）：
- 解析迹 = −595.9 kbar；FD 迹 ≈ −547.7 kbar（差 ~8%）；
- 参考 SCF 在 150 步内 DRHO≈7e-6，仍未完全收敛，FD 仍受收敛/基组影响。

### 4.6.1 FD vlapl 是否扩展到 nspin=1/2

实验性启用 FD vlapl 到 nspin=1/2 后：
- `207_PW_SCANL` 能量从 −205.41947419 变为 −205.41874830 eV（~0.7 meV），
  超过该回归阈值；
- 因此当前只对 nspin=4（实验路径）启用 FD，nspin=1/2 保持谱方法，
  以免改变既有 SCAN‑L 参考值。

### 4.7 回归与单元测试

| 测试 | 结果 |
|---|---|
| `207_PW_SCANL` | 能量 −205.4194741915 eV，与 `result.ref` 一致 |
| `MODULE_HAMILT_XCTest_VXC` | 6 PASS |
| `MODULE_HAMILT_XCTest_GRADCORR` | 2 PASS |
| `MODULE_HAMILT_XCTest_LAPL` | 4 PASS |
| `MODULE_HAMILT_XCTest_PBE` | 23 PASS |
| `MODULE_HAMILT_XCTest_PZ_SPN` | 11 PASS |
| `MODULE_HAMILT_XCTest_SCAN` | 1 PASS |
| `MODULE_HAMILT_XCTest_SCANL_LAPL` | 4 PASS |
| `MODULE_HAMILT_XCTest_HSE` | 8 PASS |
| `MODULE_PW_Hamilt_Kernels_UTs` | 17 PASS（CPU），CUDA 构建 30 PASS |
| `MODULE_PW_PW_Kernels_UTs` | 3 PASS |
| `MODULE_PW_basis_pw_k_serial` | 7 PASS |
| `MODULE_ESTATE_elecstate_pw` | 6 PASS |
| `MODULE_ESTATE_Elecstate_Op_UTs` | 2 PASS |

## 5. 已知限制

1. 倾斜磁态 FD 尚未得到干净对照（磁态/基组敏感）。
2. FD vlapl kernel 已实现但默认关闭：与谱能量/应力不一致，破坏变分性；当前统一谱方法。
3. P0.2/P0.3 已实现：去掉硬 `sgn`（改用 Libxc 1e-8 阈值），τ 投影用 `u=∇S_η`
   及其精确 Hessian；207 能量变化 ~7e-10 eV，共线极限仍通过。
3. τ 的局域投影是近似（忽略横向动能分量）。
4. MetaPW npol=2 尚无独立算子单测（当前由 SCF/应力集成验证覆盖）。
5. 应力链式法则未包含全部映射导数项。

## 6. 复现命令（示例）

```bash
# 构建
cmake -S . -B build_cpu -DCMAKE_BUILD_TYPE=Release -DENABLE_MPI=ON \
  -DENABLE_LIBXC=ON -DUSE_OPENMP=ON -DBUILD_TESTING=ON \
  -DLibxc_DIR=/usr/local/share/cmake/Libxc
cmake --build build_cpu -j20 --target abacus_basic_para MODULE_HAMILT_XCTest_VXC

# Si2 r2SCAN-L nspin=4
OMP_NUM_THREADS=4 mpirun -np 1 build_cpu/abacus_basic_para

# 单测
build_cpu/source/source_hamilt/module_xc/test/MODULE_HAMILT_XCTest_VXC
```
