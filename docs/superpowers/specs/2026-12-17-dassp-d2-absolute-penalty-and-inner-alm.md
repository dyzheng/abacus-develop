# 2026-12-17 DASSP D2/D3：算子级绝对罚项通道 + 固定-H 内层自适应 ALM

- 分支：`dassp`（跟踪 `zdy/dassp`）
- 承接：`2026-12-17-dassp-single-loop-remaining-dev-and-derivation.md` §4 的 D2/D3。
- 目标：
  1. 在 `DeltaSpin` 算子中落地**绝对罚项势通道** `v_tot = lambda_ + penalty_`，
     彻底分离 Lagrange 乘子 `lambda_` 与状态相关罚项 `penalty_`；
  2. 在固定-H 内层 lambda 循环实现受控 χ 测量 + 自适应 ALM（opt-in
     `ABA_ALM_INNER=1`），验证罚项通道与自适应 k 公式；
  3. 保持默认 BFGS 路径字节/行为不变。

---

## 1. 测试计划

1. 编译主程序 `abacus_basic_para`，确认算子头/模板改动无编译/链接错误。
2. 单元测试：
   - `MODULE_LCAO_deltaspin_spin_constrain_test`（新增
     `PenaltyChannelSeparateFromLambda`）；
   - `MODULE_LCAO_deltaspin_template_helpers`（double stub 链接）；
   - `tools/dassp_solver_test.cpp`（矩阵核心不回归）。
3. 真实 LCAO 非共线 Bcc-Fe₂ e2e（`27_LCAO_DS_S4_Z`，目标 M=±2.0）：
   - 默认 BFGS 基线（不设 env）；
   - `ABA_ALM_INNER=1` 固定-H 自适应 ALM；
   - 外层 `sc_lambda_strategy=alm`（`alm_fe2_s4`）确认 D2 不改变既有 ALM 行为。
4. 观察指标：`FINAL_ETOT`、总磁矩、内层 ALM 收敛情况（`rms < sc_thr=1e-4`）、
   `cal_mw_from_lambda` 调用数/耗时、默认路径是否无回归。

---

## 2. 测试设置

- 系统：Linux，14 核；`build_fix_cpu`（`ENABLE_LCAO=ON, ENABLE_MPI=ON, BUILD_TESTING=ON`）。
- 构建命令：
  `cmake --build build_fix_cpu --target abacus_basic_para -j8`
- 运行方式：
  `OMP_NUM_THREADS=4 mpirun -np 1 build_fix_cpu/abacus_basic_para`
  （用例复制到 `/tmp`，pseudo/orbital 指向 `tests/PP_ORB`）。
- ALM-inner 环境变量：`ABA_ALM_INNER=1`；可选 `ABA_ALM_INNER_KAPPA`（默认 0.8）、
  `ABA_ALM_INNER_SUB`（默认 2）。

### 2.1 本轮代码改动

| 文件 | 改动 |
|---|---|
| `module_operator_lcao/dspin_lcao.cpp` | `contributeHR` 改为按**绝对总系数** `v_tot=lambda+penalty` 做差量：`delta = v_tot - lambda_save`，并保存 `v_tot`；`!hr_done` 时重置 `lambda_save=0` 后加全量 |
| `module_operator_lcao/dspin_force_stress.hpp` | force/stress 使用 `lambda_eff=lambda+penalty` |
| `module_deltaspin/spin_constrain.{h,cpp}` | 新增独立 `penalty_` 通道与 `get_sc_penalty/set_penalty`；`cal_escon` 改用 `(lambda+penalty)·M` 记账 |
| `module_deltaspin/init_sc.cpp` | 初始化 `penalty_` 为 0 |
| `module_deltaspin/dassp_loop.cpp` | 新增 `run_lambda_loop_alm`：固定-H 受控 χ 矩阵测量 + 自适应 ALM、独立 `lambda_/penalty_` 通道、停滞保护；外层 ALM 路径清空 `penalty_` |
| `module_deltaspin/lambda_loop.cpp` | `run_lambda_loop` 顶部按 `ABA_ALM_INNER` 分派到内层 ALM（`#ifdef __LCAO`、非 `direction_only`）；默认 BFGS 前清零 `penalty_` |
| `module_deltaspin/template_helpers.cpp` | `double` 特化 `run_lambda_loop_alm` 空 stub |
| `module_deltaspin/test/spin_constrain_test.cpp` | 新增罚项通道独立性单测 |

### 2.2 固定-H 自适应 ALM 公式（实现对应）

对固定 H，设约束分量展平为 `m_c` 维向量，受控对角化给出 `M(v)`、残差
`r = M(v) - t`。用 `penalty_` 通道施加探针 `v = lambda_ + p`，有限差分测量固定-H
磁化率矩阵

$$
\chi_{ij}=\frac{\partial M_i}{\partial v_j},\qquad
\chi\prec 0,\qquad
\chi_{\rm sym}=\tfrac12(\chi+\chi^T).
$$

取正定增益

$$
K=\kappa\,(-\chi_{\rm sym})^+,\qquad 0<\kappa<1,
$$

子问题不动点方程 `p = K r(lambda+p)` 用 Newton 加速：

$$
p_{\rm new}=p+\frac{K r(\lambda+p)-p}{1+\kappa},
$$

收敛后把总势吸收回乘子 `lambda_ += p` 并清空 `penalty_`（operator 的
`lambda_save` 已记录 `lambda_old+p`，总势不变）。线性响应下外层残差按
`1/(1+\kappa)` 收缩。`m_c` 过大（>12）时退化为沿残差方向的标量 χ 测量
`k=kappa/|chi_dir|`。

---

## 3. 结果

### 3.1 构建与单测

```text
cmake --build build_fix_cpu --target abacus_basic_para -j8  -> Built target abacus_basic_para
MODULE_LCAO_deltaspin_spin_constrain_test -> 16 tests PASSED (含新增 PenaltyChannelSeparateFromLambda)
MODULE_LCAO_deltaspin_template_helpers     -> 1 test PASSED
g++ tools/dassp_solver_test.cpp             -> ALL PASS (0 failures)
```

### 3.2 e2e：非共线 Bcc-Fe₂（`27_LCAO_DS_S4_Z`，M=±2.0）

| 路径 | EXIT | 用时 | FINAL_ETOT (eV) | 总磁矩 (uB) | cal_mw_from_lambda 次数 |
|---|---|---:|---:|---:|---:|
| 默认 BFGS | 0 | 32 s | **-6777.700977866309** | 4.18 | 355 |
| `ABA_ALM_INNER=1` | 0 | 43 s | **-6777.701077077792** | 4.18 | 1189 |
| 外层 `sc_lambda_strategy=alm` | 0 | 27 s | -6777.704609512469 | 4.18 | — |

- ALM-inner 与 BFGS 能量差 `~9.9e-5 eV`（低于运行非确定性/约束残差量级）。
- 99 次外层 SCF 调用中 **97 次**内层 ALM 收敛到严格 `rms < sc_thr=1e-4`；
  2 次（outer=1、3，SCF 初态/过渡态）在固定-H 出现响应停滞，被 5 步停滞守卫
  中止（outer=1 约 9 步、outer=3 约 5 步），后续 SCF 外步重新测量后正常收敛。
- 典型收敛日志（outer=2，固定 H）：
  ```text
  [dassp-alm-inner] outer=2 init rms=0.332336 maxres=0.447361 alpha_trial=0.000734986
  [dassp-alm-inner] outer=2 probe gain_mode=matrix mcon=2 chi_dir=-46.6732 k=0.0171405
  [dassp-alm-inner] outer=2 alm=0 rms=0.180224 maxres=0.243138
  ...
  [dassp-alm-inner] outer=2 final converged=yes iterations=14 rms=9.83901e-05 maxres=0.000139143
  ```
- 矩阵增益（2×2 全磁化率）修复了先前标量 χ 导致的模式失稳：早期版本
  outer=1 残差在 0.49–0.52 间周期振荡；改为全矩阵增益后，收敛外步残差单调下降。
- 默认 BFGS 与既有外层 ALM 数值与历史记录一致，无回归。

---

## 4. 分析

1. **D2 绝对罚项通道可用**：探针/子问题通过 `penalty_` 施加增量，`lambda_` 不被污染；
   `contributeHR` 用 `v_tot−lambda_save` 差分并保存 `v_tot`，收敛后 `lambda_+=p`、
   `penalty_=0` 时总势不变（无需重解）。`cal_escon` 同步按 `(lambda+penalty)·M`
   记账，非收敛帧能量一致。
2. **D3 固定-H 自适应 ALM 可用**：全磁化率测量（mcon≤12 时每分量一次受控对角化）
   给出正定增益 `K=κ(-χ)^+`；线性响应下子问题与外部 ALM 均稳定，实测收敛到严格
   `sc_thr`。标量方向 χ 在 Fe₂ 这类多约束/模态耦合体系会低估其他模态的最大磁化率，
   导致过冲；全矩阵增益修正了这一点。
3. **代价与边界**：固定-H 内层 ALM 在 Fe₂ 上比 BFGS 多约 3.4× 的 `cal_mw_from_lambda`
   调用（1189 vs 355，含每外步 `mcon+1` 次 χ 探针与子问题两次求解），单点耗时
   43s vs 32s。当前价值是验证通道与公式、提供严格约束收敛；进入生产前需减少探针
   次数（复用解析 χ₀/准 Newton）并只在需要收紧的帧启用。
4. **停滞外步**：outer=1/3 的固定-H 停滞说明在某瞬间 H 下存在难控/软模态（或初态
   相位），并非通道记账错误——后续 SCF 外步重新测量后收敛，且总能量/磁矩与 BFGS
   一致。停滞守卫避免空耗 `nsc_` 步。

---

## 5. 下一步

1. **D4 / 矩阵模型度量**：把 `χ₀=(f_i−f_j)/(ε_j−ε_i)`、切空间投影/回缩与
   `W_0=S/N_e` 加到 `dassp_solver.h` 矩阵模型单测；为 D5 真单环 adapter 做准备。
2. **D3 优化（可选）**：
   - 将有限差分 χ 探针替换为解析 χ₀ / 复用固定-H 子空间本征对，减少 `cal_mw_from_lambda`；
   - 将内层 ALM 提升为 INPUT（`sc_alm_inner` / `sc_alm_kappa`），替代环境变量；
   - 研究 2 个停滞外步的软模态根因（输出 χ 特征值/残差分量）。
3. **D5 LCAO 单环 adapter**：`A=Y+(1−δ)/βΛ` 广义本征 X 步、`H(Y)` 重建、
   Y 步 χ 度量、多 k 归约与 27_Z 对照。

---

## 6. 本轮文件

- 修改：`source/source_lcao/module_operator_lcao/dspin_lcao.cpp`、
  `source/source_lcao/module_operator_lcao/dspin_force_stress.hpp`、
  `source/source_lcao/module_deltaspin/{spin_constrain.h,spin_constrain.cpp,
  init_sc.cpp,dassp_loop.cpp,lambda_loop.cpp,template_helpers.cpp,
  test/spin_constrain_test.cpp}`。
- 新增：本文档。
- 更新：`docs/superpowers/specs/deltap-development-log.md`（S6.133）。
