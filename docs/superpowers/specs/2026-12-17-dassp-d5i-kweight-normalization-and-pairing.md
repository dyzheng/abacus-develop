# 2026-12-17 DASSP D5i：k 权重归一化与约束配对（W_AO）修复

- 分支：`dassp`（跟踪 `zdy/dassp`）
- 承接：`2026-12-17-dassp-d5h-transpose-pairing-and-tail.md` §5。
- 目标：按 D5h 分析处理 k 权重与约束算符配对，使固定-H 内层密度对应标准
  `[0,1]` 占据（P 近似投影）并与码内 `Mi`/`H_eff=H+λW_AO` 约定一致。

---

## 1. 测试计划

1. **k 权重归一化**：DMK 已含 `wk`；内层改用
   - `D' = D / wk`（标准占据标度，P 权重 `wg/wk` 接近 0/1）；
   - 梯度 `H' = wk·H̃`、约束 `W' = wk·W̃`、目标矩保持物理单位不变；
   - 直接写回时恢复 `DMK = wk · D'^T`。
2. **约束配对选择**（`ABA_DASSP_PAIRING=wao|wd`）：
   - 默认 `wao`（`W_AO` 直接配对，匹配 DeltaSpin `H_eff`/`cal_mi_lcao`）；
   - 对比 `wd`（`W_AO^T`）。
3. 真实 Fe₂（`scf_nmax=2`，outer=1，`ABA_DASSP_YSTEP=exact`）：
   - 直接写回 `Mi`、align、μ、最终 KS `Mi`；β=5/20，iters=100/300。
4. 回归：单测 `dassp_solver_test`、主程序构建、默认路径不变。

---

## 2. 测试设置

- 构建：`cmake --build build_fix_cpu --target abacus_basic_para -j8`（EXIT=0）。
- 单测：`tools/dassp_solver_test.cpp`（独立编译）→ 51 PASS / 0 FAIL。
- e2e：`/tmp/dassp_loop_fe2`（`27_LCAO_DS_S4_Z` + `sc_lambda_strategy dassp` +
  `scf_nmax 2`）；`ABA_DASSP_LOOP=1 ABA_DASSP_YSTEP=exact ABA_DASSP_WRITE_DM=1`。

### 2.1 本轮代码改动

| 文件 | 改动 |
|---|---|
| `dassp_loop.cpp` | 内层按 `wk` 归一化 `D_ao/wk`、`Htilde=wk·Linv H Linv^H`、`Wtilde=wk·Linv Wp Linv^H`、`occw=wg/wk`；直接写回恢复 `wk·D_ao^T`；`ABA_DASSP_PAIRING` 默认 `wao`（`wd` 可切换） |

---

## 3. 结果

### 3.1 直接写回 `Mi` 精确命中目标（关键改进）

```text
pairing=wd : direct-write Mi: atom0=2.04796 atom1=-2.07231 (误差 ~2-4%)
pairing=wao: direct-write Mi: atom0=2.000000 atom1=-2.000000 (机器精度命中)
```

（β=5/20、100/300 步均一致；恢复 `wk` 后 DMK 的 `cal_mi_lcao` 与内层约束完全自洽。）

### 3.2 align / μ 行为（pairing=wao，k 归一化后）

| β | iters | align | μ0 / μ1 (Ry/uB) | 最终 KS Mi |
|---:|---:|---:|---:|---|
| 5 | 100 | 9.96e-5 | 0.0364 / -0.0686 | 2.167 / -1.190 |
| 20 | 100 | 5.22e-5 | 0.0424 / -0.1162 | 1.861 / 0.122 |
| 20 | 300 | 2.75e-5 | 0.0396 / -0.0727 | 2.105 / -1.132 |

- 归一化后 align 尾部比之前更快（β=20 100 步 5.2e-5，300 步 2.7e-5）；
- 但 `μ` 仍不对称且量级偏大（目标 BFGS ≈ ±0.024），最终 KS `Mi` 仍偏离目标；
  → 剩余问题不在约束/密度配对（直接写回已机器精度命中），而在：
  1. **加权 P 的 KKT/乘子**：`P=X·diag(wg/wk)·X†` 仍非严格投影（金属分数占据），
     μhat 与物理 λ 的关系不再严格满足 rank-p 投影推导；
  2. **Λ 未收敛/污染**：μhat 由 `G=H̃+Λ+β(D−P)` 投影得到，尾部 μ 慢收敛且两原子
     不对称；
  3. 最终 KS `H+λW` 的解需要物理 λ（BFGS 一致），需从 KKT/能量而非 augmented G
     中提取或对加权谱作投影。

### 3.3 回归

- `tools/dassp_solver_test.cpp`：51 PASS / 0 FAIL（`-Wall -Wextra` 干净）。
- 主程序增量构建 EXIT=0；默认路径未受影响。

---

## 4. 分析

1. **配对问题已解决**：`wao` + `wk` 归一化使内层约束与码内 `cal_mi_lcao`/DMK
   约定完全一致（direct-write Mi 精确 = 目标），这是本轮的核心进展。
2. **剩余核心是 λ 提取与加权谱**：
   - 若将 `P` 强制为 rank-p 无权重投影（金属取整数占据 / `wk` 归一后按占据阈值），
     ADMM 的 λ=μhat KKT 推导才严格成立；
   - 或保留加权谱但在收敛帧用固定-H 约束乘子（类似 `mu_solver`：由受控
     `M(λ)=t` 的响应/投影求 λ），而不是直接用 augmented G 的 μhat。
3. **Λ 加速**：exact-Y 尾段慢（100 步 align~5e-5，但 μ 仍慢/不对称），需
   Anderson/DIIS 或按收敛帧重置 Λ。

---

## 5. 下一步（D5j）

1. **加权谱/占据处理**：
   - 方案 A：`P` 用 rank-p 无权投影（每 k 取 sum(w) 四舍五入/明确占据带数，按
     `wk` 加权），验证 exact-Y ADMM 严格 KKT 与 λ=μhat；
   - 方案 B：保留分数占据，但 λ 在收敛帧由独立受控 `M(λ)=t` 行搜索/Newton 求
     （复用固定-H 响应），DASSP 只提供密度/约束投影。
2. **加速 exact-Y**：Anderson mixing/DIIS，目标 20–30 步 align<1e-5，且 μ 对称收敛。
3. **完整 SCF 对照**：λ 一致后去 `scf_nmax=2`，跑完整 Fe₂ 对照 BFGS
   `FINAL_ETOT/Mi`；随后 INPUT 化与回退。

---

## 6. 本轮文件

- 修改：`source/source_lcao/module_deltaspin/dassp_loop.cpp`。
- 新增：本文件。
- 更新：`docs/superpowers/specs/deltap-development-log.md`（S6.144）。
