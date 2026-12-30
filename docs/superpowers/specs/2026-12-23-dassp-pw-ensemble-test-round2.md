# 2026-12-23: DASSP ensemble PW 测试第二轮（约束类型、LCAO 回归与参数扫描）

环境：Linux CPU，`build_fix_cpu/abacus_basic_para`（commit `5f8b2f7fb` 后未改动源码），
`OMP_NUM_THREADS=1`、`OPENBLAS_NUM_THREADS=1`、`kpar=1`；
PW 测试均 `ABA_ENSEMBLE=1 ABA_DASSP_OUTER_MIX=off sc_lambda_strategy=dassp`。

## 1. LCAO Fe2 完整回归

| 算例 | 状态 | split 步数 | 墙钟 | ETOT/eV | 最终矩/残差 |
|---|---|---:|---:|---:|---|
| 27_Z | CONVERGED | 112 | 58 s | -6777.7010311 | z ±2.0000；drho8.15e-8，q5.82e-7，KKT9.79e-7，split3.24e-7 |
| 26_XYZ | CONVERGED | 125 | 66 s | -6777.7013712 | 三方向 ±2.0000；drho2.22e-7，q9.33e-7，KKT9.11e-7，split4.75e-7 |
| 28_XY（上一轮） | CONVERGED | 112 | 54 s | -6777.7010311 | xy ±2.0000；q5.64e-7，KKT9.82e-7 |

结论：新 PW 改动未破坏 LCAO ensemble 路径。

## 2. PW nspin4 更多约束/DFT+U 测试（基线参数 β=1, τ=.45, cap=.32, init_h=1, Anderson22）

| 算例 | 约束 | 结果（70 s timeout 或 scf_nmax） | ETOT/eV | 备注 |
|---|---|---|---:|---|
| `14_PW_DS_S4_XYZ` | x=y=z=±1.155 | 162 步 timeout：m≈±1.15533，q=3.41e-4，KKT=1.04e-3，split=2.47e-4 | -6298.3593 | 同时约束 6 个 xyz 分量，无崩溃/奇异 Gram |
| `15_PW_DS_S4_Z` sc 0 0 1（仅 z） | z=±2 | 164 步 timeout：z=+2.00054/-2.00043，q=5.39e-4，KKT=9.90e-4，split=2.26e-4 | -6298.3600 | 与 x/y=0 全约束的 15_orig 行为接近 |
| `21_PW_DFTU_DS_S4_Z`（U=5 eV，基线） | x/y=0,z=±2 | 164 步 timeout：z=±2.0000，q=5.51e-5，KKT=5.19e-4，split=4.85e-5 | -6289.1378 | DFT+U 正常；基线参数未过门 |

## 3. PW nspin4 参数扫描（重点：KKT 收敛）

同一 `15_PW_DS_S4_Z` 原始输入，70 s timeout：

| 参数变化 | 步数 | drho | q | KKT | split |
|---|---:|---:|---:|---:|---:|
| 基线 β1/τ.45/cap.32/init_h1/And22 | 163 | 3.14e-10 | 5.62e-4 | 1.02e-3 | 2.36e-4 |
| τ.2/cap.1 | 163 | 8.34e-11 | 1.02e-4 | 8.94e-5 | 5.60e-5 |
| β=2 | 163 | 4.74e-15 | 2.00e-7 | 7.34e-6 | 1.15e-7 |
| init_h=0 | 163 | 2.89e-15 | 6.45e-7 | 4.71e-6 | 3.45e-7 |
| Anderson=40 | 162 | 8.77e-16 | 2.71e-7 | 3.11e-6 | 1.74e-7 |
| **β=2 + init_h=0 + Anderson40** | **120** | **1.68e-14** | **4.46e-7** | **9.69e-7** | **2.04e-7** |

组合参数 `β=2, init_h=0, Anderson40` 使 `15_PW_DS_S4_Z` 在 120 步 / 50 s
通过 `KKT<1e-6` 门控（ETOT `-6298.3615 eV`，仍受固定子空间能量偏差影响）。

同一组合参数对其他算例：
- `16_PW_DS_S4_XY`：123 步 / 52 s CONVERGED，x `±2.000000`，q2.57e-7、
  KKT9.59e-7、split2.07e-7，ETOT `-6298.3618 eV`；
- `21_PW_DFTU_DS_S4_Z`：该组合反而恶化（163 步 q8.52e-3、KKT7.34e-2）；
- `12_PW_DS_S2_Z`：该组合恶化（198 步 q7.24e-2、KKT0.918）。

## 4. PW nspin4 + DFT+U 参数扫描

`21_PW_DFTU_DS_S4_Z`（U=5 eV）：

| 参数 | 步数 | 状态 | q | KKT | split | ETOT/eV |
|---|---:|---|---:|---:|---:|---:|
| 基线 β1/init_h1/And22 | 164 | timeout | 5.51e-5 | 5.19e-4 | 4.85e-5 | -6289.1378 |
| **β=2/init_h1/And22** | **127** | **CONVERGED** | **1.60e-7** | **9.11e-7** | **1.23e-7** | **-6289.1378** |
| β=1/init_h0/And40 | 161 | timeout | 2.79e-6 | 5.87e-6 | 1.67e-6 | — |
| β=2/init_h0/And40 | 163 | timeout | 8.52e-3 | 7.34e-2 | 1.33e-2 | — |

结论：DFT+U 下 β=2 即可明显改善并过门，但 `init_h=0 + Anderson40` 反而破坏
收敛；DFT+U 的稳定组合与无 U 不同。

## 5. PW nspin2 参数扫描（`12_PW_DS_S2_Z`，baseline 198 步）

| 参数 | drho | q | KKT | split | 结论 |
|---|---:|---:|---:|---:|---|
| 基线 β1/τ.45/cap.32/init_h1/And22 | 8.37e-6 | 3.00e-4 | 8.89e-3 | 7.62e-3 | 当前最佳（仍未过门） |
| β=2/init_h0/And22 | 6.45e-1 | 3.92e-2 | 5.01e-1 | 1.42e-1 | 恶化 |
| β=1/init_h0/And40 | 9.51e-4 | 8.29e-2 | 4.32e-1 | 2.74e-1 | 恶化 |
| β=2/init_h1/And40 | 2.01e-6 | 6.75e-3 | 4.14e-2 | 1.22e-2 | 比基线差 |

结论：nspin2 不能直接套用 nspin4 的 β2/init_h0/And40 组合；β1/init_h1/And22
目前最好，但固定子空间残差仍停在 1e-4~1e-3 量级。

## 6. 综合判断

1. **PW 路径可用性**：nspin4 xyz、z-only、DFT+U 及 nspin2 DFT+U 都能进入
   ensemble 并正常运行；nspin2 门控生效。
2. **收敛参数依赖强**：nspin4 无 U 推荐 `β=2, init_h=0, Anderson40`（15/16
   可在 ~120 步 50 s 过门）；nspin4+U 推荐 `β=2, init_h=1, Anderson22`；
   nspin2 仍以基线参数相对最好。
3. **能量/严格性限制未变**：所有已收敛 PW 算例的 ETOT 仍约 `-6298.36`
   （无 U）/`-6289.14`（U=5 eV），与旧全 PW 参考约 `-6369.2`/`-6356.0 eV`
   差约 60–70 eV；这是固定初始 PW 子空间截断导致，不能靠调参消除。
4. **下一步**：优先改造为全空间/自适应子空间并保持 D 一致回写；参数扫描结果
   可作为 PW 子空间原型的临时推荐设置。
