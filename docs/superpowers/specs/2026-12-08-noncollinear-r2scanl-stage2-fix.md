# 非共线 r2SCAN-L：Stage 2 修复与首轮数值验证

日期：2026-12-08
分支：`accel`（基于 `zdy/accel`，起点 `6dea3a1aa`）

## 1. 测试计划

1. 复现 WIP 报告的问题：nspin=4 r2SCAN-L 的 SCF 不收敛/崩溃。
2. 定位并修复 `npol=2` 的 `MetaPW` 算子问题。
3. 用 XC 层单测验证 nspin=4 LCA 在 m∥z 共线极限下与 nspin=2 完全一致。
4. 用 Si₂（非磁）PW 测试 nspin=4 与 nspin=2 的 SCF 能量对齐情况。
5. 记录收敛所需的自旋混合参数。

## 2. 测试环境与设置

- 编译：`cmake -DENABLE_MPI=ON -DENABLE_LIBXC=ON -DUSE_OPENMP=ON -DBUILD_TESTING=ON`，
  Libxc 5.1.7（含 `MGGA_X_R2SCANL` id 718、`MGGA_C_R2SCANL` id 719）。
- 测试二进制：`build_cpu/abacus_basic_para`、`MODULE_HAMILT_XCTest_VXC`。
- Si₂：`tests/01_PW/207_PW_SCANL` 的 STRU/KPT，`ecutwfc=30`，`k=2×1×1`，
  `dft_functional=MGGA_X_R2SCANL+MGGA_C_R2SCANL`，`noncolin 1`，`gga_grad 2`，
  `ks_solver=dav_subspace`，`mixing_tau=1`。
- 收敛困难的对照统一使用：`mixing_beta=0.1`，`mixing_beta_mag=0.1`，
  `mixing_gg0_mag=1.0`，`mixing_ndim=16`。

## 3. 结果

### 3.1 复现

- r2SCAN（非 L）nspin=4 在首次对角化后崩溃：
  `double free or corruption (!prev)`，栈在
  `Diago_DavSubspace::~Diago_DavSubspace`。
- r2SCAN-L nspin=4 不崩溃但 80 步不收敛，且从近非磁初态自发极化到 `AMAG≈1`。

### 3.2 根因

`Meta<OperatorPW>::act` 的 `npol==2` 分支把 `nbands`（`Psi::to_range` 返回的 **自旋分量数**，
已含 `npol`）当成自旋轨道数：

- `setmem(tmhpsi, 0, nbasis*nbands)` 清零了实际缓冲区的 2 倍；
- `for (ib=0; ib<nbands; ++ib)` + 步长 `nbasis` 多写一倍 `hpsi`，并越界读 `psi`。

与 `VeffPW::act` 的约定（清零 `nbasis*nbands/npol`、`ib += npol`、步长 `max_npw`）不一致。

### 3.3 修复

- `op_pw_meta.cpp`：清零改为 `nbasis*nbands/npol`；循环 `ib += npol`；
  指针基址改为 `ib*max_npw`（即每个自旋轨道前进 `nbasis`）。
- `libxc_pot.cpp`：
  - 补齐 τ 投影对磁化方向的横向导数项
    `v_j += b·T(m)·(kin_vec_j − m̂_j (m̂·kin_vec))`，
    `T(m)` 用 LCA 径向映射的 C2 横向 Hessian（m→0 时有限且为 0）；
  - `v_xc_meta` 对 `nspin==4 && gga_grad!=2` 显式 `WARNING_QUIT`。
- `test_xc5.cpp`：新增 `nspin4_collinear_limit_matches_nspin2`。

### 3.4 验证结果

| 测试 | 结果 |
|---|---|
| XC 单测：nspin4 LCA vs nspin2（m∥z，非饱和） | PASS，`etxc/vtxc/v/vofk` 全部 < 1e-10 |
| Si₂ r2SCAN nspin=4 | 修复后不再崩溃，9 步收敛（`AMAG≈1e-3`） |
| Si₂ r2SCAN-L nspin=4（默认 `mixing_beta=0.3`） | 仍不收敛（磁化极限环） |
| Si₂ r2SCAN-L nspin=4（`mixing_beta_mag=0.1`, `gga0_mag=1`） | 9 步收敛到非磁解，`-205.2750 eV` |
| Si₂ r2SCAN-L nspin=2（同设置） | 收敛，`-205.2757 eV` |
| Fe₂ AFM(m∥z) r2SCAN-L，nspin4 vs nspin2 | 均收敛，但落入不同亚稳态（AMAG 6.45 vs 6.41，ΔE≈0.24 eV） |
| Fe₂ AFM(m∥z) PBE，nspin4 vs nspin2（对照） | ΔE≈0.025 eV，提示亚稳态/非共线近似差异 |

## 4. 分析

1. 共线极限的 XC 映射（含 ∇²ρ、τ、vlapl、vtau）与 nspin=2 逐项一致，Stage 1 的
   forward/reverse 映射没有因子或符号错误。
2. 先前的“不收敛”主要不是 XC 错误，而是缺省 Broyden 磁混合没有 Kerker/磁混合约束，
   在近简并磁态上形成极限环；加入 `mixing_beta_mag`/`mixing_gg0_mag` 后 nspin=4 与
   nspin=2 在 Si₂ 非磁极限下能量一致。
3. `MetaPW` 的越界写是独立且必须修复的 bug（会引起堆损坏，r2SCAN 已复现）。
4. Fe₂ 的较大能量差更可能是不同局部磁态，而非映射错误；需要用固定初态/固定磁矩复核。

## 5. 第三轮：Stage 2b + Stage 3（同日追加）

### 5.1 测试计划

1. 把 `MetaPW` 的 `npol==2` 分支改为设备无关，并在 CUDA 上复跑 Si₂ SCF。
2. 实现非共线 meta 的应力：`gradcorr` 的 LCA 梯度/Laplacian 项与 `stress_mgga` 的 4 通道 τ 项。
3. 验证力（Hellmann–Feynman + NLCC）在 nspin4/nspin2 下一致。
4. 用 Si₂ 的 nspin4 vs nspin2 与有限差分（LC ±0.5%）验证应力。
5. 跑全部 `module_xc` 单测与 `207_PW_SCANL` 回归。

### 5.2 结果

| 测试 | 结果 |
|---|---|
| CUDA 构建 `abacus_basic_gpu` | PASS |
| Si₂ r2SCAN-L nspin=4（CUDA，`gga_grad=2`） | 9 步收敛，`-205.275029 eV`，与 CPU 逐位一致 |
| Si₂ nspin4 vs nspin2 力 | 最大差 ~0.004 eV/Å |
| Si₂ nspin4 vs nspin2 应力 | 差 ≲0.3 kbar（~0.1%） |
| Si₂ 应力 FD（LC ±0.5%） | FD 278.7 kbar vs 解析 276.5 kbar（~0.8%） |
| CPU vs CUDA 应力/力 | 逐位一致 |
| `207_PW_SCANL`（nspin=1） | `-205.4194741915 eV`，与 `result.ref` 一致 |
| `MODULE_HAMILT_XC*` 全部单测 | PASS（VXC 5、GRADCORR 2、LAPL 4、PBE 23、PZ 11、SCAN 1、SCANL 4、HSE 8） |

### 5.3 实现要点

- `MetaPW` npol=2：梯度/FFT 走 `meta_op` + `recip_to_real`；2×2 自旋矩阵乘法复用
  `veff_pw_op`（CPU/CUDA/ROCm），去掉 host `std::vector` 与 CPU-only `WARNING_QUIT`。
- `gradcorr_ncl_meta_lca()`：LCA 前向的 vsigma 梯度应力 + vlapl 的谱 Laplacian 应力；
  `gradcorr()` 对 `is_stress && nspin=4 && gga_grad=2 && func_type∈{3,5}` 走该路径。
- `stress_mgga()` nspin=4：由两个旋量梯度构造 4 通道 crosstaus（trace/mx/my/mz），
  与 4 通道 `vofk`、`kin_r` 收缩；GPU 先 D2H 后在 host 累加。
- 修复 `v_xc_libxc` 用 `PARAM.inp.nspin` 代替 `nspin_in` 的问题（使单测能正确进入
  collinear 分支）；修复 `xc3_mock.h` 的 `get_gcar_data/get_kvec_c_data` 返回 null。

### 5.4 分析与下一步

1. Si₂ 非磁极限的 SCF/力/应力均已与 nspin=2 对齐，且应力通过有限差分，Stage 1–3 的
   主路径可用。
2. 倾斜磁态（mx/my ≠ 0）的 4 通道 crosstaus 与 vlapl 雅可比尚无直接 FD 对照；
   下一步用固定磁矩/倾斜初始磁矩构造 FD 测试。
3. Fe₂ 多磁态仍需固定初态或约束磁矩复核；`stress_mgga` 的 host 累加可后续替换为
   设备 kernel；`cal_tau` 的 nspin=4 ELF 路径仍未同步。

## 6. 第四轮：cal_tau、设备 kernel 与倾斜磁态验证

### 6.1 本轮改动

- `elecstate_pw_cal_tau.cpp`：nspin=4 的 ELF 路径改用两个旋量梯度 + DOMAG 内核
  累加 4 通道 `kin_r`（此前只累加第一个旋量且 `npw` 取错为全基组）。
- `kernels/stress_op.{h,cpp}` + `cuda/rocm stress_op`：新增
  `cal_stress_mgga_nspin4_op`（CPU/CUDA/ROCm），在设备上累加 4 通道 crosstaus；
  `stress_mgga` 只在最后 D2H 一次。
- 文档更新。

### 6.2 验证

| 测试 | 结果 |
|---|---|
| Si₂ r2SCAN-L nspin=4 + `out_elf 1`（CPU） | 收敛，生成 `elftot.cube` |
| 同上（CUDA） | 收敛，ELF 与 CPU **逐位一致** |
| 设备 kernel 后的 Si₂ 应力（CPU/CUDA） | 与 host 版本逐位一致；力/应力与 nspin=2 一致 |
| Fe₂ AFM 沿 x / y / z（r2SCAN-L, `gga_grad=2`） | 能量差 ≲5 meV；应力矩阵差 ≲0.02%（~10000 kbar 量级） |
| Fe₂ 倾斜磁态 FD（ecut 30/60/90，LC ±0.5%） | SCF 在 ecut 90 未收敛；ecut 30/60 的应力随截断能变化很大，FD 不可靠 |
| `MODULE_ESTATE_elecstate_pw` / `Elecstate_Op` / `PW_Hamilt_Kernels` | 全部 PASS |

### 6.3 分析

1. 旋转不变性（x/y/z）在 `mx/my` 非零时仍然成立，说明 4 通道 crosstaus 与 vofk 的
   非对角通道在物理上是自洽的。
2. Fe₂ 的低 `ecutwfc` 压缩结构应力达到 10³–10⁴ kbar，基组 Pulay 误差主导了 FD 能量差；
   要做干净的倾斜磁态 FD，需要近平衡结构 + 更高截断能 + 固定磁矩/固定初态。
3. ELF 的 CPU/CUDA 逐位一致，说明 `cal_tau` 的 nspin=4 同步正确。

### 6.4 单元测试补充

- 新增 `StressMggaTest.cal_stress_mgga_nspin4_op`（`stress_op_mgga_test.cpp`），
  用 `grad_up=(1, i, 1+i)`、`grad_down=(1,1,0)` 验证 4 通道（含 mx/my 非零）
  的解析期望值；float/double 均 PASS。

### 6.5 下一步

- 构造近平衡磁性构型（如大盒 Fe₂ 或 Fe 表面）做倾斜磁态 FD 应力。
- MetaPW npol=2 的 buffer 复用/性能优化。
- 为 MetaPW `npol=2` 算子增加共线极限单测（与 npol=1 对照）。
