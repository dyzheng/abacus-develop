# 2026-12-17 DASSP D5j：KKT 乘子最小二乘提取与收敛判据诊断

- 分支：`dassp`（跟踪 `zdy/dassp`）
- 承接：`2026-12-17-dassp-d5i-kweight-normalization-and-pairing.md` §5。
- 目标：在最终可行密度上直接由 KKT 条件提取物理 λ（避免 ADMM 对偶/罚项污染
  `μhat`），并检查 inner 收敛判据（`align`）是否等价于 KKT 收敛。

---

## 1. 测试计划

1. 新增 opt-in `ABA_DASSP_KKT_LAMBDA=1`：
   - 对最终 `Y_k` 做标准本征分解，取活跃占据模（`ev > occ_thr`，默认 1e-2）构造
     无权支撑投影 `P0`；`Q=I-P0`；
   - 最小化 `‖Q(H+Σλ_aW_a)P0‖_F²`：正规方程
     `G_ab=<QW_aP0,QW_bP0>`、`rhs_a=-<QW_aP0,QHP0>`；
   - 对比 `λ_kkt` 与 `μhat_phys=e_scale·μhat` 的 KKT 残差与最终 KS `Mi`。
2. 运行 exact-Y（β=20, τ=0.5）在 60/200/500 步检查：
   - `align`、`feas`、`λ_kkt`、`res_kkt`、`res_mu`、direct-write `Mi`、最终 KS `Mi`。
3. 回归：构建/单测/默认路径不变。

---

## 2. 测试设置

- 构建：`cmake --build build_fix_cpu --target abacus_basic_para -j8`（EXIT=0）。
- 用例：`/tmp/dassp_loop_fe2`（`scf_nmax 2`，outer=1）；
  `ABA_DASSP_LOOP=1 ABA_DASSP_YSTEP=exact ABA_DASSP_BETA=20 ABA_DASSP_TAU=0.5`；
  `ABA_DASSP_KKT_LAMBDA=1`（可选 `ABA_DASSP_WRITE_DM=1`、`ABA_DASSP_KKT_OCC_THR`）。

### 2.1 本轮代码改动

| 文件 | 改动 |
|---|---|
| `dassp_loop.cpp` | 新增 `ABA_DASSP_KKT_LAMBDA` KKT 最小二乘乘子提取（`P0` 支撑投影、`G_ab/rhs`、rank-revealing 求解、残差对比与日志）；修复初版 RW 未初始化导致的段错误 |

---

## 3. 结果

### 3.1 direct-write 与 active 支撑

```text
[dassp-inner] direct-write Mi: atom0=2 atom1=-2   (机器精度命中)
[dassp-inner] kkt active_cnt: 36 32 32 32
```

- 归一化/配对修复后直接写回密度严格满足目标矩（`Mi=±2` 精确）。
- 最终加权密度的活跃占据支撑维度为 36/32/32/32（含 smearing 分数占据模）。

### 3.2 KKT 残差随 exact-Y 迭代的慢收敛

| iters | align | λ_kkt (Ry/uB) | res_kkt | res_mu | μ_phys |
|---:|---:|---:|---:|---:|---|
| 60 | 9.96e-5 | 0.0836 / -0.1465 | 0.0829 | 0.1157 | 0.0971 / 0.0091 |
| 200 | 3.33e-5 | 0.0534 / -0.0962 | 0.0379 | 0.0390 | 0.0450 / -0.0816 |
| 500 | 2.32e-5 | 0.0408 / -0.0695 | 0.0235 | 0.0238 | 0.0357 / -0.0643 |

- `res_kkt`（`‖Q(H+λW)P0‖`）随迭代下降但很慢；`align` 早在 60 步已达 `1e-4`
  却仍有 `res_kkt~0.08`；
- `λ_kkt` 与 `μ_phys` 接近但都**不对称**且量级高于 BFGS 的 `±0.024`；
- 最终 KS `Mi` 仍偏目标（如 it=500：`[2.079,-1.171]`）。

### 3.3 关键发现：`align` 不是 KKT 收敛判据

- 本轮 X-step 对加权投影 `P=X·diag(w)·X†` 取主 p 子空间；当 `Y` 近似该加权投影时
  `align=‖Y−P‖/‖Y‖` 可以很小，即使 `Y` 并非约束能量驻点（`(I-P0)(H+λW)P0≠0`）。
- 因此 previous convergence 判据（仅 `align<tol && feas<tol`）会把“可行但未走到
  KKT 点”的状态误判为收敛（日志 `final converged=yes`）；正确判据必须包含
  `res_kkt`（或等价 `‖Y_new−Y‖/‖Y‖`/`λ` 稳定性）。

---

## 4. 分析

1. **密度/约束配对与可行性已闭环**：direct-write `Mi=±2` 精确；剩下的是**物理
   λ/KKT 驻点**的收敛问题，不是约束或 S 变换问题。
2. **exact-Y 的 Λ/λ 尾段慢**：`res_kkt` 在 500 步仍 ~0.024，且 λ 不对称；需要
   - 明确正确收敛判据为 `res_kkt`；
   - 加速对偶/固定点（Anderson/DIIS，或对 λ 做受控 Newton/线搜索）。
3. **加权谱与整数占据**：活跃支撑包含分数占据模（36/32/32/32，非整数一致），
   KKT 条件/λ 的对称性需在 rank-p 无权支撑或明确分数占据理论下进一步检查；
   当前 KKT λ 直接由支撑 P0 得到，仍是下一步修正 λ 的可靠基础。

---

## 5. 下一步（D5k）

1. **收敛判据改为 KKT 残差**：停止条件加入 `res_kkt<tol`（或同时监控
   `‖Y_new−Y‖`/λ 稳定），避免 `align` 假收敛。
2. **KKT 加速**：用当前 KKT 残差/λ 做 Newton/Anderson 更新，或直接固定支撑 P0
   用 LS λ 更新并把结果投影回加权密度；目标 20–30 步 `res_kkt<1e-4`。
3. **对称性/分数占据**：对比 rank-p 无权重投影（整数占据）与当前分数占据，
   检查 λ 是否恢复到 BFGS 对称 `±0.024`。
4. **完整 SCF**：λ 收敛后跑完整 Fe₂ 对照 BFGS `FINAL_ETOT/Mi`。

---

## 6. 本轮文件

- 修改：`source/source_lcao/module_deltaspin/dassp_loop.cpp`。
- 新增：本文件。
- 更新：`docs/superpowers/specs/deltap-development-log.md`（S6.145）。
