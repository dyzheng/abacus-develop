# DASSP 求解器替代：全部尝试结果汇总（2026-12-08 会话）

> 本文件是本会话"DASSP 约束求解器替代"工程尝试的**单一权威记录**，汇总做了什么、结果、根因、可用资产与结论。
> 分支 `mbis`；目标体系：非共线 LCAO Bcc-Fe₂（`27/28/26_LCAO_DS_S4_*`，目标 M=±2.0）。
> 关联：`2026-12-08-dassp-single-loop-lcao-deltaspin-design.md`、
> `2026-12-08-dassp-scf-single-loop-refactor-design.md`、
> `2026-12-08-dassp-s2b-e2e-skeleton-validation.md`、
> `2026-12-08-dassp-alm-single-loop.md`、`deltap-development-log.md` S6.115–S6.126。

## 0. 一句话结论
- **忠实移植 DASSP 的"密度矩阵单环"到真实 KS：不可行**（缺"Fock→密度"度量/预条件，naive 移植能量爆炸）。
- **工程化替代可行**：`sc_lambda_strategy=alm`（约束嵌入 SCF 的 ALM 单环，固定 k=0.05）**稳定、能量与 BFGS 一致到 ~1e-3 eV**；但固定 k 不把力矩压到严格阈值。
- **逐 SCF 迭代的对偶自适应（secant / 信赖域）两次均失稳**（可观测量滞后一个 SCF 迭代）。
- 对 on-site 良态约束，**现有 BFGS λ 是可靠收敛工具**；ALM 单环为可行近似版。

## 1. 已构建/提交的资产（全部经真实非共线 Bcc-Fe₂ 验证）
| 资产 | 内容 | 验证 |
|---|---|---|
| 核心 ADMM `dassp_solver.h` | X/Y/Λ 三步、秩揭示投影、复 Hermitian + 广义本征、BB | `tools/dassp_solver_test.cpp` 24 断言全 PASS；与 python 原型逐值一致 `‖Y−Yproto‖_F=5.6e-6` |
| SCF 骨架 + 回退 | `sc_lambda_strategy=dassp`，默认回退 BFGS | 全量构建 664 对象 EXIT=0；`27_Z` bfgs `ETOT=-6777.7010`，dassp 回退一致、无回归 |
| 广义本征 X 步（真实 H,S） | `herm_eigh_generalized` 在真实 `H(k),S(k)` | `maxResidual=3.7e-13`、`maxOrthErr=2.6e-14`（nlocal=108=2×54） |
| 旋量 W_a / 矩表示 | 交错自旋子布局 + σ_z 加权 | `Qz=±2.16` vs `Mi_z=±2.15`（误差 0.6%） |
| Y 步数学 | `Q/M_aa/μ_affine` | `Qz≈2.16, M_aa=264.4, μ≈-6e-4`（良定） |
| ALM 单环 `sc_lambda_strategy=alm` | 注入 `Σ[μ+k(Q−t)]W`、`μ+=(k/1+k)(Q−t)`、`update_lambda`、SCF 照跑 | 见下表 |

## 2. 尝试结果表（Bcc-Fe₂，目标 ±2.0；BFGS 基线 `ETOT=-6777.7010 eV`）
| 尝试 | 做法 | 结果 | 结论 |
|---|---|---|---|
| S3e v1 密度投影 | solve 后对 DMK 做精确可行仿射投影 | `ETOT=-6777.82`，\|M\|≈2.22（偏目标），与 Broyden 竞争 | 有界但偏离，gated |
| S3e' v2 内层 ADMM（frozen H） | X=eigen(A)、Y=`H+Λ+β(Y−P)`、`Y−=ηG`(η=1/β) | **feas=4e-15 但 ETOT=-9519**（爆炸） | **Fock↔密度量纲失配**，不可行，撤回 |
| **ALM 固定 k=0.05** | 每迭代注入罚项、μ 累积 | maxres 2→0.52→0.065→**~0.01–0.09**；**ETOT=-6777.70（Δ≤1.3e-3）**；\|M\|4.18 | **可行、能量一致**；固定 k 不收紧到 sc_thr |
| ALM k=0.15 / 1.0 | 加大固定 k | 平台 0.51 / 发散（\|M\|→8.9） | k 过刚 |
| ALM χ 自适应（secant） | `k=κ/|dQ/dλ|`+阻尼 | κ=0.5/0.2 发散，κ=0.1 振荡 | **逐迭代 secant 失稳** |
| ALM 信赖域/rollback | 残差降则接受放大 kd，否则回滚缩小 | 降到 0.16 后回弹 0.47，kd 塌到 1e-4 | **逐迭代信赖域失稳** |

## 3. 根因分析
1. **量纲/度量失配（DASSP 密度单环不可行的核心）**：真实 KS 中 `grad f=Fock`（Ry）而密度 `Y` 无量纲；
   `Y−=η·Fock` 量纲不一致 → Y 失去迹/正定/占据结构 → 能量爆炸（−9519 eV）。需要"Fock→密度更新"的
   **度量/预条件**（如用 SCF 混合子或密度响应 Hessian），属研究级，非调参可解。
2. **可观测量滞后（逐迭代自适应失稳的核心）**：`Q=Tr(WY)` 相对注入势 `λ` 滞后一个（或多个）SCF 迭代，
   密度未收敛时 `(v,Q)` 差商噪声大、符号翻动 → secant/信赖域判据失效、kd 塌缩或发散。
3. **约束几何良态**：on-site 约束 Gram 近对角（`maxTr(WaW)=63.3`，跨原子≈0，cond≈1），
   DASSP 的 LICQ/秩揭示/单环结构优势在此体系**基本不触发**。

## 4. 结论与推荐
- **能工程化、稳定的"单环"版本** = 固定小 k 的 ALM（`sc_lambda_strategy=alm`, `sc_alm_k=0.05`）：
  能量与 BFGS 一致，磁矩 ~0.1 μB 内；**已提交、默认 `bfgs` 不受影响**。
- **可靠收紧**需在 **SCF 收敛帧**用真实响应更新 μ（= 现有 BFGS λ 内层），而非逐 SCF 迭代。
- **务实建议**：on-site 良态约束用现有 BFGS λ；若要"单环且稳健收紧"，唯一有把握的路径是
  **在现有 BFGS 内层叠加 ALM 罚项**（罚项保持 SCF 稳定、μ 在收敛帧用 BFGS/secant 更新），
  目标是**减少 SCF 次数**，而非替换 BFGS。

## 5. 转向决定（pivot）
- 停止"逐 SCF 迭代自适应对偶"的继续尝试（已两次负面，收益递减）。
- 转向：**以现有 BFGS/λ 为可靠基线**，把 ALM 罚项作为"SCF 加速"叠加（方案 2）；
  或按用户指定转向其他方向。
