# 2026-12-17 DASSP D5g：算子/λ 约定校验与 exact-Y 参数扫描

- 分支：`dassp`（跟踪 `zdy/dassp`）
- 承接：`2026-12-17-dassp-d5f-direct-density-and-lambda-check.md` §4。
- 目标：
  1. 直接验证 DeltaSpin 哈密顿约束项 `ΔH` 与折叠 `W_AO=σ_z⊗P_a`、`W_AO^T` 的对应关系；
  2. 系统扫描 exact-Y 内层的 β/τ/迭代数，观察 align/μ 行为；
  3. 确认直接写回与最终 λ KS 解的差异来源（收敛性 vs 约束转置约定）。

---

## 1. 测试计划

1. 新增 `ABA_DASSP_WCONV=1` 诊断：设 `lambda[cat].z=1`，读取真实 `H(k)` 差分 `ΔH`，
   与用 `folding_HR(pre_hr)` 构造的 `W_AO`、`W_AO^T`（=共轭）比较 Frobenius 误差；
   之后恢复原 lambda/H。
2. exact-Y 参数扫描（`scf_nmax=2`，outer=1，`ABA_DASSP_YSTEP=exact`）：
   - β∈{1,5,20,50,100,200}，τ∈{0.2,0.5,1,2}，iters=100/200/1000；
   - 观察 `align`、`μ`、直接写回 `Mi`、最终 KS `Mi`。
3. 回归：默认路径与单测不变；主程序构建 EXIT=0。

---

## 2. 测试设置

- 构建：`cmake --build build_fix_cpu --target abacus_basic_para -j8`（EXIT=0）。
- WCONV 用例：`/tmp/dassp_adapter_fe2`（`sc_lambda_strategy dassp`）;
  `ABA_DASSP_WCONV=1`（只在 outer_step==1 执行）。
- exact-Y 用例：`/tmp/dassp_loop_fe2`（`scf_nmax 2`），`ABA_DASSP_LOOP=1`。

### 2.1 本轮代码改动

| 文件 | 改动 |
|---|---|
| `dassp_loop.cpp` | 新增 `ABA_DASSP_WCONV` 诊断块（真实 `ΔH` vs `W_AO/W_AO^T/W_AO^*`）；无生产逻辑变更 |

---

## 3. 结果

### 3.1 约束算子约定：`ΔH` 与 `W_AO` 精确匹配

```text
[dassp-wconv] cat=0 nloc=108 max|dH|=0.933816
  err_W_AO=7.68821e-15
  err_W_AO^T=3.01244
  err_W_conj=3.01244
```

- DeltaSpin 在哈密顿中的约束项就是 `W_AO = σ_z⊗P_a`（折叠 `pre_hr` + 交错自旋宇称），
  与 `W_AO` 误差 `7.7e-15`，与 `W_AO^T`/共轭误差 `3.0`。
- 因此最终 `H_KS+λW_AO` 的算子方向与码内 `ΔH` 一致；若 inner 约束是在标准密度
  `D=DMK^T` 上用 `W_D=W_AO^T`，需注意两者在复数 k 空间并不等价（后续需决定
  inner 的密度变量约定或做转置一致性修正）。

### 3.2 exact-Y 参数扫描

| β | τ | iters | align | μ0 / μ1 (Ry/uB) | 直接写回 Mi | 最终 KS Mi |
|---:|---:|---:|---:|---:|---|---|
| 1 | 0.2–1 | 100 | 3.19e-4 | 0.0290 / -0.0440 | — | 2.275 / -1.776 |
| 5 | 0.5 | 100 | 2.69e-4 | 0.0320 / -0.0469 | — | 2.216 / -1.694 |
| 20 | 0.5 | 200 | 8.21e-5 | 0.0374 / -0.0538 | 2.036 / -2.057 | 2.096 / -1.497 |
| 50 | 0.5 | 200 | 4.51e-5 | 0.0505 / -0.0706 | 2.053 / -2.078 | 1.740 / -1.235 |
| 100 | 0.5 | 200 | 3.14e-5 | 0.0655 / -0.0891 | 2.068 / -2.096 | 1.331 / -0.773 |
| 200 | 0.5 | 200 | 2.25e-5 | 0.0824 / -0.1101 | 2.082 / -2.112 | 1.114 / 0.091 |
| 20 | 0.5 | 1000 | 4.23e-5 | 0.0287 / -0.0435 | — | 2.279 / -1.794 |

- **β 越大 align 越低**（~`1/β` 尾部），τ 在 0.2–1 对尾部影响很小；
  β=20 增至 1000 步 align 4.2e-5 仍缓降（尾段慢）。
- **直接写回 Mi** 始终在 `±2` 附近（误差 ~2–6%），说明约束/变换与其实施正确；
  但随 β 增大偏差略增（exact-Y 密度谱偏离物理域/网格口径）。
- **最终 λ KS 解** 随 β 增大反而更差且两原子不对称，说明 `λ=μhat` 与码内
  `W_AO` 施加的 H_eff 不一致（与 3.1 的转置约定问题吻合），不能仅靠更多迭代解决。

---

## 4. 分析

1. **算子方向**：`ΔH == W_AO` 已确认（1e-14），`W_AO^T` 明显不匹配。
   D5f 的 direct-write 成功与 D5g 的最终 λ KS 失败同时存在，指向 inner 变量/
   约束在 `D=DMK^T` 约定下用了 `W_D=W_AO^T`，而码内哈密顿施加的是 `W_AO`；
   两者在复矩阵下不等价（实部可能差符号），需在 inner 与最终 H_eff 间统一约定
   （把 inner 变量改回 `Y_DMK` 约定，或在最终 H_eff 使用转置约束，或在 H 变换
   时同步转置）。
2. **exact-Y 收敛**：β 主导 tail（align∝1/β），τ 弱；尾段慢需 Anderson/自适应
   加速；同时 exact-Y 可能离开 `0≼D≼I`，需谱界/占据检查。
3. **μ 不对称**（~1.5×）在整个扫描存在，可能也与变量转置/约束归一化有关；
   需在转置约定统一后复核（否则无法用 `H+λW_AO` 重现直接写回的密度）。

---

## 5. 下一步（D5h）

1. **统一密度/约束约定**（最高优先）：
   - 方案 A：inner 变量改用 `Y_DMK`（不转置），构造对应 tilde 变换/梯度与
     `W_AO` 配对，验证 direct-write Mi 与最终 KS Mi 一致；
   - 方案 B：保留 `D=DMK^T`，但把 inner 约束改为 `W_AO` 的能量配对（或验证
     `H_KS+λW_AO^T` 的 KS 解），并检查 `dE/dλ=Mi` 的实部配对。
2. **加速 exact-Y**：Anderson/DIIS/over-relaxation，目标 20–30 步 align<1e-5；
   同时检查 μ 对称性。
3. **物理域/金属权重**：spectral clamp `0≼D≼I` + trace/moment 重投影，解释直接写回
   Mi 的 2–6% 偏差。
4. **完整 SCF 对照 BFGS**：约定修正+加速后跑完整 Fe₂，比较 `FINAL_ETOT/Mi`。

---

## 6. 本轮文件

- 修改：`source/source_lcao/module_deltaspin/dassp_loop.cpp`。
- 新增：本文件。
- 更新：`docs/superpowers/specs/deltap-development-log.md`（S6.142）。
