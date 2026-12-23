# 2026-12-17 DASSP D5f：直接密度写回校验与 λ/转置一致性初查

- 分支：`dassp`（跟踪 `zdy/dassp`）
- 承接：`2026-12-17-dassp-d5e-reachability-and-exact-ystep.md` §5。
- 目标：在 exact-Y 固定-H 内层基础上，
  1. 把最终可行 tilde 密度直接反变换写回 ABACUS DMK/DMR 并检查 `Mi`（验证
     `S` 变换/约束算子约定）；
  2. 比较 λ 符号与 exact-Y 仿射乘子 `λ_aff` 与 `μhat`，定位最终 KS 一致化差异。

---

## 1. 测试计划

1. 保存每 k 的 `Linv=L^{-1}`；结束时可选（`ABA_DASSP_WRITE_DM=1`）计算
   `D_AO=Linv^H Dtilde Linv`、`DMK=D_AO^T`，写回 `dm_`，`cal_DMR()` +
   `cal_mi_lcao(0)`，打印直接写回后的 `Mi` 与目标。
2. 在 exact-Y 分支采集约束投影乘子 `mu_aff`，计算
   `μhat_aff = -β·mu_aff`（物理单位乘 `E_scale`），与 G 投影 `μhat` 对比。
3. 新增 `ABA_DASSP_LAMBDA_SIGN`（默认 1）验证最终 KS 求解的 λ 符号。
4. 确认构建/默认路径不变。

---

## 2. 测试设置

- 构建：`cmake --build build_fix_cpu --target abacus_basic_para -j8`（EXIT=0）。
- 用例：`/tmp/dassp_loop_fe2`（`27_LCAO_DS_S4_Z` + `sc_lambda_strategy dassp` +
  `scf_nmax 2`）；`ABA_DASSP_LOOP=1 ABA_DASSP_YSTEP=exact`，β=5，τ=0.5。
- 环境：`ABA_DASSP_WRITE_DM=1`、`ABA_DASSP_LAMBDA_SIGN=±1`、`ABA_DASSP_DEBUG=1`。

### 2.1 本轮代码改动

| 文件 | 改动 |
|---|---|
| `dassp_loop.cpp` | 保存 `Linvk`；新增 `ABA_DASSP_WRITE_DM` 直接把可行 `Dtilde` 反变换写回 DMK/DMR 并打印 `Mi`；`affine_project_Y` 支持输出 `mu_aff`；exact-Y 下打印 `muhat` 与 `muhat_aff=-β mu_aff`；新增 `ABA_DASSP_LAMBDA_SIGN` |

---

## 3. 结果

### 3.1 直接密度写回：约束变换/流形正确

exact-Y，β=5，τ=0.5，30 步：

```text
[dassp-inner] direct-write Mi: atom=0 Mi=2.04364 target=2
                               atom=1 Mi=-2.0673 target=-2
[dassp-inner] outer=1 final converged=no iters=30 align=3.8931e-4 feas=6.2e-15
  lambda[0]=0.0435574 Mi[0]=1.92676
  lambda[1]=-0.062009 Mi[1]=-1.33392
```

- 直接写回可行密度后 `Mi=[+2.04,-2.07]`，已在目标 `±2` 的 ~2–3% 内（残差主要来自
  DMK↔DMR/网格积分与 k 权重口径的既有 ~0.6–2% 不一致，以及 30 步未完全收敛）。
- 证明 `Dtilde=L^H D_AO L`、`Wtilde=L^{-1}W_D L^{-H}` 与 DMK 转置约定自洽；
  问题不在 S 变换/约束算子本身。

### 3.2 λ 符号与 `μhat` 一致性

- `ABA_DASSP_LAMBDA_SIGN` 测试：
  - `sign=+1`：最终 KS 解 `Mi=[1.927,-1.334]`；
  - `sign=-1`：`Mi=[2.615,-3.120]` → **正号正确**（与 KKT 推导一致）。
- debug 显示 exact-Y 下 `muhat` 与 `muhat_aff` 逐位一致（`it=0..19` 全部相同），
  证明 `μhat` 提取与仿射乘子自洽：
  ```text
  it=0  muhat=0.124571 muhat_aff=0.124571 (2nd: -0.14586,-0.14586)
  it=19 muhat=0.0482096 muhat_aff=0.0482096 (2nd: -0.0687827,-0.0687827)
  ```
- `μ` 随对齐下降而收敛（it19 0.048 → it50 0.037 → it200 0.029），但**两原子
  不对称**（约 1.5 倍）且到 200 步仍未到 BFGS 的 ~0.024。

### 3.3 结论与剩余问题

- 直接写回可行性已验证；`λ` 符号正确；`μhat` 无量纲化/提取自洽。
- 最终用 `λ` 做 KS 求解与直接写回密度得到的 `Mi` 差距大（`[1.93,-1.33]` vs
  `[2.04,-2.07]`），主要源于：
  1. exact-Y 内层仍只到 `align~4e-4`，`μ` 不对称仍在缓慢收敛（尾段慢）；
  2. 可能还存在 `H+λW_AO` 施加方向与 D 空间约束 `W_D=W_AO^T` 的转置差异
     （需在收敛到 `align<1e-5` 后再判断，或直接对比 `H+λW_AO`/`H+λW_AO^T`
     的 KS 解）。
- 默认路径/单测未受影响；主程序构建 EXIT=0。

---

## 4. 下一步（D5g）

1. **加速 exact-Y ADMM**：
   - 对 Λ 做 over-relaxation / 自适应 τβ（或 Anderson 加速）；
   - 目标 20–30 步内 `align<1e-5`，检查 `μ` 是否对称并收敛到 BFGS `±0.024`。
2. **最终一致性对比**：
   - 在收敛帧直接写回密度（已有）与 λ KS 解计算 `Mi`/能量；
   - 若仍差，构造 `H_DS` 的转置版本对比（验证 `W_AO` vs `W_AO^T`），确认
     DeltaSpin 算子的能量/力矩对偶一致性。
3. **完整 SCF e2e**：去掉 `scf_nmax 2`，启用 `ABA_DASSP_LOOP`（可先 exact-Y 模式）
   跑完整 Fe₂，与 BFGS `FINAL_ETOT/Mi` 对照；成功后 INPUT 化并保留失败回退。
4. **金属/物理域**：对 exact-Y 解做 `0≼D≼I`/占据权重检查（当前直接写回 Mi 偏差
   ~2–3% 需确认是否来自非物理谱）。

---

## 5. 本轮文件

- 修改：`source/source_lcao/module_deltaspin/dassp_loop.cpp`。
- 新增：本文件。
- 更新：`docs/superpowers/specs/deltap-development-log.md`（S6.141）。
