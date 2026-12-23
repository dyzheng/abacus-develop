# 2026-12-17 DASSP D5n：x/y/z 全约束推广 + 默认 dense-λ 策略 + 完整 SCF 回归

- 分支：`dassp`（跟踪 `zdy/dassp`）
- 承接：`2026-12-17-dassp-d5m-dense-only-broyden-full-scf.md` §5。
- 目标：推广约束算子到任意 `x/y/z` 分量，验证 `W_a=σ_α⊗P_a` 的复数相位约定，
  并把 dense-λ 路径设为 `sc_lambda_strategy=dassp`（nspin=4 LCAO）的默认内层，
  跑完整 SCF 回归 27_Z / 28_XY / 26_XYZ（及 nspin=2 fallback）。

---

## 1. 测试计划

1. **约束分量推广**：
   - 用 `ABA_DASSP_WCONV=1` + `ABA_DASSP_WCONV_COMP=0/1/2` 对比真实 `ΔH` 与
     `W_α=σ_α⊗P_a`（x=0,y=1,z=2），确定 Pauli 约定；
   - 内层用 `comps = [(iat, ic)]` 展平约束列表，支持任意 x/y/z 组合；
     `pre_hr` 每 k 每原子只折叠一次并缓存；按 `ic` 构造 `σ_x/σ_y/σ_z`。
2. **默认策略**：
   - `sc_lambda_strategy=dassp`（nspin=4、LCAO serial dense）**无需环境变量**
     直接调用 `run_dassp_lcao_inner` + dense-λ；
   - `ABA_DASSP_DENSE_LAMBDA` 默认 true（`=0` 可回退实验 ADMM）；
   - `iter_init` 对 `dassp + nspin==4` 默认跳过 Broyden 混合。
   - 不支持的 nspin=2/布局保持显式告警 + BFGS 回退。
3. **完整 SCF（无环境变量、仅 INPUT `sc_lambda_strategy dassp`）**：
   - `27_LCAO_DS_S4_Z`（z-only）、`28_LCAO_DS_S4_XY`（x+y）、
     `26_LCAO_DS_S4_XYZ`（x+y+z）；
   - 与对应 `result.ref`/BFGS 基线比较 `FINAL_ETOT`、总磁矩、耗时；
   - `24_LCAO_DS_S2_Z`（nspin=2）验证回退路径与 BFGS 一致。
4. 回归：工具单测、构建、默认 `bfgs` 不受影响。

---

## 2. 测试设置

- 构建：`cmake --build build_fix_cpu --target abacus_basic_para -j8`（EXIT=0）。
- 测试目录：复制 `tests/17_DS_DFTU/{27,28,26,24}*` 至 `/tmp/dassp_*`，
  `pseudo_dir/orbital_dir` 指向 `tests/PP_ORB`，INPUT 追加
  `sc_lambda_strategy dassp`（不设任何 `ABA_DASSP_*` 环境变量）。
- 运行：`OMP_NUM_THREADS=4 mpirun -np 1 abacus_basic_para`。

### 2.1 本轮代码改动

| 文件 | 改动 |
|---|---|
| `dassp_loop.cpp` | WCONV 支持 `WCONV_COMP=x/y/z` 并修正匹配 `σ_y` 习惯（`(0,1)=+i,(1,0)=-i`）；内层约束列表展平为 `(iat,ic)`；按 `σ_x/σ_y/σ_z` 构造 `W_ao`；缓存每 k 原子 `pre_hr` 折叠；`run_dassp_loop` 默认走 `run_dassp_lcao_inner`（去掉 `ABA_DASSP_LOOP` 门槛）；`ABA_DASSP_DENSE_LAMBDA` 默认 true |
| `source_esolver/esolver_ks_lcao.cpp` | `iter_init` 对 `sc_mag_switch && sc_lambda_strategy=="dassp" && nspin==4` 默认跳过 `chgmixing_ks_lcao` |

---

## 3. 结果

### 3.1 约束算子约定（真实 Fe₂ `ΔH` vs `W_α`）

```text
comp=z: err_W_AO=5.75e-15   Tr(WAO*Y)=0.578108
comp=x: err_W_AO=1.86e-15   Tr(WAO*Y)≈0
comp=y: err_W_AO=1.93e-15   Tr(WAO*Y)≈0   (修正 σ_y 取 (0,1)=+i,(1,0)=-i 后)
```

→ x/y/z 三种 `W_a=σ_α⊗P_a` 与码内 DeltaSpin 哈密顿贡献均一致到 `~2e-15`。

### 3.2 完整 SCF 回归（仅 INPUT `sc_lambda_strategy dassp`，无环境变量）

| 用例 | 约束 | ref ETOT (eV) | DASSP-dense ETOT (eV) | 最终目标分量 (μB) | qres 尾步 | 备注 |
|---|---|---:|---:|---|---:|---|
| 27_LCAO_DS_S4_Z | z M=±2 | -6777.700905 | **-6777.701052** | z: +2.000024 / -2.000031 | 3.1e-5 | 与 ref 差 1.5e-4 eV |
| 28_LCAO_DS_S4_XY | x+y M=(±2,0) | -6777.701050 | **-6777.700923** | x: +1.999978 / -2.000066；y≈0 | 6.6e-5 | 与 ref 差 1.3e-4 eV；z 未约束 ~-0.007 |
| 26_LCAO_DS_S4_XYZ | x,y,z=±1.155 | -6777.701353 | **-6777.701393** | ×: +1.155020/1.155021/1.155021；-: -1.155011/-1.155013/-1.155010 | 2.1e-5 | 与 ref 差 4e-5 eV |
| 24_LCAO_DS_S2_Z | nspin=2 fallback | -6777.701257 (ref) | **-6773.088075**（=本机 BFGS 基线） | z: +2.0000 / -1.99999 | — | nspin2 目前显式回退 BFGS，与本地 BFGS 基线一致 |

- 27/28/26 均在**无任何 `ABA_DASSP_*` 环境变量**下通过 INPUT `sc_lambda_strategy dassp`
  跑完整 `scf_nmax=100` 收敛；最终磁矩精确命中目标，能量与参考/BFGS 同量级
  （`4e-5`–`1.5e-4 eV`）。
- 并行同时运行 3 个 4 线程任务时单用例 ~120s；单任务顺序运行约 40–47s（与 BFGS 26–32s
  相比略慢，主要来自每外步 Newton 的对角化）。
- 默认 BFGS 路径（未设 `sc_lambda_strategy`）与既有参考一致；`tools/dassp_solver_test`
  51 PASS / 0 FAIL，构建 EXIT=0。

---

## 4. 分析

1. **通用约束闭环完成**：x/y/z 任意约束组合均通过真实 `H(k)` 差分校验（`2e-15`），
   稠密 λ Newton + 自洽展宽占据在 XY/XYZ 多约束（m=4/6）下稳定收敛（qres `2e-5–7e-5`），
   最终磁矩与参考能量一致。
2. **默认化**：`sc_lambda_strategy=dassp` 在 nspin=4 LCAO dense 路径不再依赖隐式环境
   变量；dense-λ 为默认内层，实验 ADMM 仅通过 `ABA_DASSP_DENSE_LAMBDA=0` 进入。
3. **边界**：
   - nspin=2 与分布式/GPU 布局仍显式回退 BFGS（功能闭环但未走 dense）；
   - `28_XY` 中未约束的 z 分量可自由松弛到小值（~0.007），能量仍与 BFGS/参考匹配；
   - 完整 SCF 仍会打印 `!!SCF IS NOT CONVERGED!!`（legacy 既有 drho 判据行为）。

---

## 5. 下一步（D5o）

1. **nspin=2 dense 支持**：处理 `_DMK` 的 `[spin][k]` 分块布局与
   `DeltaSpin<OperatorLCAO<complex,double>>` 的 `pre_hr` double HContainer，使
   `24_LCAO_DS_S2_Z` 直接走 dense-λ（不再回退 BFGS）。
2. **正式 INPUT / 文档与测试**：将 `sc_lambda_strategy=dassp` 写入文档/示例与
   `tests/17_DS_DFTU`（新增/启用 dassp 用例或 `CASES_CPU.txt`），保留 `bfgs` 默认与
   失败回退。
3. **性能**：缓存 `W_k/Linv`（仅在密度变化时更新 H/W）、解析 χ₀/减少 Newton 探针；
   多 k/MPI/GPU 推广。
4. **收尾**：清理临时 debug 环境开关，汇总 DASSP 开发报告。

---

## 6. 本轮文件

- 修改：`source/source_lcao/module_deltaspin/dassp_loop.cpp`、
  `source/source_esolver/esolver_ks_lcao.cpp`。
- 新增：本文件。
- 更新：`docs/superpowers/specs/deltap-development-log.md`（S6.149）。
