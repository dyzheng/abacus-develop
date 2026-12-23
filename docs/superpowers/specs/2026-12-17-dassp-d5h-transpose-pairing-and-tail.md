# 2026-12-17 DASSP D5h：约束转置配对定量检查与内层尾段分析

- 分支：`dassp`（跟踪 `zdy/dassp`）
- 承接：`2026-12-17-dassp-d5g-operator-convention-and-scan.md` §5。
- 目标：定量确认 `W_AO` 与 `W_AO^T` 在真实复 k 空间密度上的配对差异，明确最终
  `λ=μhat` KS 解偏差的约定根因，并记录 exact-Y 尾部收敛特征。

---

## 1. 测试计划

1. 在 `ABA_DASSP_WCONV` 诊断中增加 k 空间配对对比：
   - `Tr(W_AO Y)` 与 `Tr(W_AO^T Y)`（`Y=DMK`，`k=0`）；
   - `ΔH` 与 `W_AO`/`W_AO^T` 的 Frobenius 误差。
2. 复核 exact-Y β/τ 扫描（前一阶段数据）与尾部行为，确认 μ 的慢收敛是否解释
   最终 KS 解偏差。
3. 回归：主程序构建与默认路径不变。

---

## 2. 测试设置

- 构建：`cmake --build build_fix_cpu --target abacus_basic_para -j8`（EXIT=0）。
- WCONV：`/tmp/dassp_adapter_fe2`（`sc_lambda_strategy dassp`），
  `ABA_DASSP_WCONV=1`（outer_step==1）。
- exact-Y：`/tmp/dassp_loop_fe2`（`scf_nmax 2`），`ABA_DASSP_LOOP=1`、
  `ABA_DASSP_YSTEP=exact`。

### 2.1 本轮代码改动

| 文件 | 改动 |
|---|---|
| `dassp_loop.cpp` | `ABA_DASSP_WCONV` 增加 `Tr(WAO*Y)` 与 `Tr(WAO^T*Y)` 的复 k 空间配对统计 |

---

## 3. 结果

### 3.1 约束算子与配对差异（真实 Fe₂，k=0）

```text
[dassp-wconv] cat=0 nloc=108 max|dH|=0.933816
  Tr(WAO*Y)=0.578108   Tr(WAO^T*Y)=0.577656
  err_W_AO=7.15948e-15
  err_W_AO^T=3.01244
  err_W_conj=3.01244
```

- **算子方向**：`ΔH` 与 `W_AO` 精确一致（`7.2e-15`），与 `W_AO^T` 相差 `3.01`。
- **密度配对**：在初始 DMK 上两种配对实部仅差 `4.5e-4`（约 0.08%），但矩阵本身
  相差 `3.01`；在约束解附近（复相位/非对称密度）该差异可显著改变本征态。
- 结合 D5f/g：inner 在标准密度 `D=DMK^T` 变量下正确使用 `W_D=W_AO^T`，而码内
  `H_KS+λW_eff` 施加的是 `W_AO`；因此 `λ=μhat` 的 KS 解与 inner 可行密度不一致
  （直接写回 `Mi≈±2`，KS 解 `Mi` 偏离且不对称），而直接写回与约束变换本身正确。

### 3.2 exact-Y 尾部行为（复核）

- β 增大使 align 尾部近似 `1/β` 下降（β=20 200 步 `8.2e-5`，β=200 `2.25e-5`），
  τ∈{0.2,0.5,1} 对尾部影响很小；β=20 增加至 1000 步 align `4.2e-5` 仍缓降。
- `μhat` 收敛慢于 align：β=20 时 `it200 μ≈[0.037,-0.054]`、`it1000 μ≈[0.0287,-0.0435]`
  （目标 BFGS 约 `±0.024`），且两原子不对称 ~1.5×；说明最终 λ 误差同时包含
  “未收敛的 μ” 和 “约束转置约定” 两部分。

---

## 4. 分析

1. **转置约定是真实问题**：`ΔH==W_AO` 确凿；数学上 `D=DMK^T` 的约束梯度是
   `W_AO^T`。要在 `H_eff` 中正确施加 `λ W_AO^T`，需在 DeltaSpin 算子侧支持
   **约束算子的转置通道**（或改用 `Y_DMK` 变量并配套 `H^T` 梯度，使码内
   `W_AO` 自然配对）。
2. **尾段慢/μ 不对称**：需要 Anderson/DIIS/over-relaxation 加速对偶，或对 exact-Y
   做多步内迭代；当前 τ 小范围无明显加速。
3. **物理域**：exact-Y 密度可能离开 `0≼D≼I`，直接写回 Mi 的 2–6% 偏差随 β 增大
   需进一步用谱界投影/网格一致性检查。

---

## 5. 下一步（D5i）

1. **实现转置约束通道（opt-in）**：在 `DeltaSpin` 算子中增加 `constraint_transpose`
   模式（或 `W_AO^T` 等价实现），用于最终 KS 一致化与 `cal_mw_from_lambda`；验证
   `λ=μhat` 下最终 KS `Mi` 与直接写回密度一致到 `<1e-3`。
2. **或**采用 `Y_DMK` 变量重写 inner（`W_AO` 配对、梯度 `H^T`），对比两种方案
   实现复杂度与数值一致性。
3. **快速收敛**：Anderson/DIIS 加速 exact-Y ADMM，目标 20–30 步 `align<1e-5`，
   并检查 μ 对称性与收敛到 BFGS λ。
4. **完整 SCF**：一致化后跑完整 Fe₂ 对照 BFGS `FINAL_ETOT/Mi`。

---

## 6. 本轮文件

- 修改：`source/source_lcao/module_deltaspin/dassp_loop.cpp`。
- 新增：本文件。
- 更新：`docs/superpowers/specs/deltap-development-log.md`（S6.143）。
