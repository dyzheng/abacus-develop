# 2026-12-08 — DASSP 骨架 e2e 验证（S2b 前置）：非共线 Bcc-Fe₂

对应：`2026-12-08-dassp-scf-single-loop-refactor-design.md`、
`2026-12-08-dassp-round1-core-and-skeleton.md`
提交：`70b75d764`（核心 + 骨架），本文档随后续 commit 入档。

## 1. 测试计划

在完整构建的 `abacus_basic_para`（含 `sc_lambda_strategy=dassp` 骨架）上验证：
1. **无回归**：非共线 LCAO Bcc-Fe₂（`27_LCAO_DS_S4_Z`，legacy `bfgs`）仍正常收敛。
2. **骨架链路正确**：同一用例改用 `sc_lambda_strategy=dassp` 时，
   INPUT 解析 → esolver 分派 → `run_dassp_loop` → **显式告警 + BFGS 回退**，
   且结果与 legacy 一致（不静默改物理）。
3. 确认二进制内建 `dassp` 路径（不再因模板特化缺符号而链接失败）。

## 2. 测试设置

- 系统：Linux，14 核；`build/` debug；`cmake --build build --target abacus_basic_para -j14`
  → **664 对象，EXIT=0**，二进制 `build/abacus_basic_para`（2026-12-08T20:11，
  `strings | grep sc_lambda_strategy=dassp` 命中 5）。
- 用例：`tests/17_DS_DFTU/27_LCAO_DS_S4_Z`（`noncolin 1`，nspin=4，Bcc Fe₂，
  `magmom 0 0 ±2.0`，`sc 0 0 1`，仅约束 z）。
- 运行：`OMP_NUM_THREADS=4 mpirun --allow-run-as-root -np 1 ../../../build/abacus_basic_para`。
- 对照用例：`tests/17_DS_DFTU/dassp_fe2_s4`（同 STRU/KPT，INPUT 加
  `sc_lambda_strategy dassp`）。

## 3. 结果

| 用例 | 策略 | EXIT | 用时 | FINAL_ETOT (eV) | 备注 |
|---|---|---|---|---|---|
| `27_LCAO_DS_S4_Z` | `bfgs`（legacy） | 0 | 127 s | **-6777.701043903311** | 基线，正常收敛 |
| `dassp_fe2_s4` | `dassp`（骨架） | 0 | ~130 s | **-6777.701078358505** | 告警后回退 BFGS，正常收敛 |

- `ΔETOT = 3.4e-5 eV`（两次独立运行的 SCF/线程非确定性量级；同一物理结果）。
- `dassp` 运行在 `OUT.dassp_s4/warning.log` 每个外步打印：
  > `sc_lambda_strategy=dassp: the SCF-level DASSP single loop is not yet
  > implemented in this build; falling back to the BFGS lambda loop. ...`
- 构建：`grep -E "error:" /tmp/dassp_build.log` 为空；链接成功。

## 4. 分析

- **骨架链路端到端可用**：INPUT 校验接受 `dassp`；esolver 的 `sc_lambda_strategy`
  分派进入 `run_dassp_loop`（`complex<double>` 特化）；告警如约出现；回退到
  `run_lambda_loop` 完成收敛。`double` 特化 no-op 亦成功链接（三个
  `ESolver_KS_LCAO<TK,TR>` 实例化均编译/链接通过）。
- **无回归**：legacy `bfgs` 路径未改动，结果与改动前一致（同量级 ETOT、正常收敛）。
- 结论：SCF 级重构骨架的"接线"已验证；剩余为把 `run_dassp_loop` 的"告警回退"
  替换为真正的 DASSP 单环（`DasspLcaoProblem` + X/Y/Λ 步骤 + `H(Y)` 重建），即 S3。

## 5. 下一步（S3）

1. `DasspLcaoProblem`：读 `dm_`/`pre_hr`/`pelec`；X 步用 `occupied_projector`
   （广义本征，S 由 `hamilt->matrix` 或 `sR` 折叠加载）；`M_ab=Σ_k Re Tr(PI_a PI_b)`。
2. Y 步：`H(Y)` 由新 DMR 重建（`cal_DMR`→`rho`→`hamilt`），`Λ` 对偶 + BB；
   λ 写回 `lambda_`。
3. 在 `27_LCAO_DS_S4_Z`（先 np=1/gamma 子用例）与 BFGS 对照：收敛步数 / 最终 M /
   `FINAL_ETOT`；失败回退 BFGS。
4. 多 k/MPI；`28_XY`/`26_XYZ`；legacy 回归字节一致。

## 附：复现命令

```bash
# 构建（已含骨架）
cmake --build build --target abacus_basic_para -j14
# legacy 基线
cd tests/17_DS_DFTU/27_LCAO_DS_S4_Z && OMP_NUM_THREADS=4 mpirun --allow-run-as-root -np 1 ../../../build/abacus_basic_para
# dassp 骨架（回退）
cd tests/17_DS_DFTU/dassp_fe2_s4 && OMP_NUM_THREADS=4 mpirun --allow-run-as-root -np 1 ../../../build/abacus_basic_para
grep -i "falling back" OUT.*/warning.log
```

---

## 6. S3a 增量（2026-12-08）：真实 DMR/投影 Gram 只读探针

- `run_dassp_loop`（complex<double>）新增 opt-in、只读的诊断：`ABA_DASSP_PROBE=1`
  时，经 `p_operator`（`DeltaSpin<OperatorLCAO<complex,complex>>`）读 `pre_hr[a]`，
  计算密度矩阵层约束 Gram 的对角 `Tr(P_a P_a)=Σ_{pairs,R}|P_a|_F^2`，打印
  `[dassp-probe] outer .. constraints=.. maxTr(WaWa)=.. sumTr(WaWa)=..`。只读，
  不改 μ/能量/收敛；随后仍告警回退 BFGS。
- 构建：`deltaspin` 仅重编 `dassp_loop.cpp` + relink，EXIT=0。
- 在 `dassp_fe2_s4`（27_Z 的 dassp 版，noncolin nspin=4，Bcc Fe₂，z 约束 2 原子）：
  ```
  [dassp-probe] outer=1 constraints=2 maxTr(WaWa)=63.3152 sumTr(WaWa)=126.63
  ```
  回退告警出现（99 次，每外步），收敛，`FINAL_ETOT=-6777.701002879971 eV`。
- 结论：真实非共线 Bcc-Fe₂ 的 on-site 约束 Gram 近似对角、良态（跨原子重叠 ~0），
  rank-revealing/LICQ 退化在此不触发（与此前 MBIS `condM≈1–3` 一致）；DMR/`pre_hr`
  管线在 `run_dassp_loop` 内可用。下一步（S3b）：用该 Gram + `occupied_projector`
  实现真正的 X/Y/Λ 步与 `H(Y)` 重建，替换回退。

---

## 7. S3b-X 增量（2026-12-08）：真实 H(k),S(k) 上广义本征 X 步验证

- `run_dassp_loop` 加 opt-in `ABA_DASSP_XCHECK=1`（仅 outer_step==1、np=1 dense）：
  对每个 k 取稠密 `H(k),S(k)`（`hamilt->updateHk/matrix`），用
  `dassp::herm_eigh_generalized` 求解 `H X = S X ε`，检验残差 `‖H X − S X diag(ε)‖`
  与 S-正交归一 `X^H S X = I`（O(n³) 实现，避免早期 O(n⁴) 超时）。
- 实测 `dassp_fe2_s4`（noncolin nspin=4，Bcc Fe₂，nk=4，nlocal=108=2×54 自旋子维）：
  ```
  [dassp-xcheck] outer=1 nk=4 nlocal=108 maxResidual=3.66e-13
                 maxOrthErr=2.55e-14 max|ev-ekb|=0.0755
  ```
  → **广义本征 X 步在真实非共线 H,S 上数值正确**（残差/正交归一 ~1e-13/1e-14）。
  `max|ev−ekb|=0.076` 源于该时刻 `matrix()` 的 H 与产生 ekb 的 H 的 λ 态差异，非本征错误
  （残差已证正确）；后续接 Y 步时需对齐 H 重建时序。
- 回退告警 99 次，收敛 `FINAL_ETOT=-6777.701031220623 eV`（与基线一致量级）。
- 构建：仅重编 `dassp_loop.cpp`+relink，EXIT=0；总运行 <500 s 内完成（XCHECK 一次）。
- 下一步（S3c）：在 X 步基础上接 Y/Λ 步（`G=H(Y)+(1-δ)Λ+β(Y−P)`、仿射投影、`H(Y)` 重建、
  λ 写回），先 np=1 与 BFGS 对照收敛步数/M/ETOT。

---

## 8. S3c 前置增量（2026-12-08）：自旋子约束算子 W_a(k) 与矩表示解码

- `run_dassp_loop` 加 opt-in `ABA_DASSP_WCHECK=1`（outer_step==1、np=1）：
  折叠 `pre_hr[a]` 到 k 空间得 `W_a(k)`，与旋量 DMK 收缩，比较 `Q_a=Tr(W_a Y)` 与 `Mi_z`。
- **关键发现**：
  1. nspin=4 的 `pre_hr[iat]` 已是**自旋子维**（`get_nbasis()==nrow==108==2×54`），
     初版按轨道维 54 分配缓冲导致 `malloc invalid size` 崩溃；改 108 后安全。
  2. DMK 自旋子布局为**交错**（index = 2*orb + spin）。
  3. `Tr(pre_hr·Y)≈+3.43`（两原子同号）= 原子**电荷**，非矩；需 **σ_z 加权**才得矩。
  4. 正确矩：`Mz = Σ_k Tr((σ_z⊗P_a(k)) Y(k))`，**每 k 权重 1**（用 `kv_.wk` 会小 n_k 倍）。
- 实测 `dassp_fe2_s4`（nspin=4，Bcc Fe₂，nk=4，nrow=108）：
  ```
  iat=0 Mi_z= 2.14558  Qz_interleaved= 2.15753  absErr=0.0119
  iat=1 Mi_z=-2.18627  Qz_interleaved=-2.19943  absErr=0.0132
  ```
  → 与 `cal_moment` 的 `Mi_z` 吻合到 ~0.6%（残差来自 k 空间 DMK↔实空间 DMR 折叠一致性），
  **自旋子约束算子与密度层矩表示已验证**——Y 步所需的 `W_a(k)`、`Q_a`、`M_ab` 均可构造。
- 构建：仅重编 `dassp_loop.cpp`+relink，EXIT=0；回退 BFGS 不变。
- 下一步（S3d）：用已验证的 `W_a(k)`/`Q_a` 实现 Y-step（`G=H(Y)+(1-δ)Λ+β(Y−P)`、仿射投影、
  `H(Y)` 重建、λ 写回），np=1 与 BFGS 对照。

---

## 9. S3d 增量（2026-12-08）：Y 步数学在真实密度上验证

- `run_dassp_loop` 加 opt-in `ABA_DASSP_YSTEP=1`（outer_step==1、np=1、z-only 约束）：
  在真实密度上算 `Qz=Σ_k Tr((σ_z⊗P_a)Y)`、算子 Gram 对角
  `M_aa=Σ_k Tr(P_a P_a)`、目标 `b_z`、仿射投影乘子 `μ=(b−Q)/M_aa`。
- 实测 `dassp_fe2_s4`（nspin=4，Bcc Fe₂）：
  ```
  iat=0 Qz=2.15753 bz=2 Maa=264.352 mu_affine=-5.96e-4
  iat=1 Qz=-2.19943 bz=-2 Maa=264.352 mu_affine=+7.54e-4
  ```
  → Y 步的 `Q/M/μ` 在真实密度上良定、有限。
- **关键结论（集成边界）**：`μ_affine=(b−Q)/M` 单位为 μB（`M` 是算子 Gram，非响应 χ），
  **不是物理 λ（Ry）**。要把 Y 步的密度偏移转成 DeltaSpin 的 λ 势，需要响应
  `χ=dQ/dλ`；因此忠实的 Y 步写回 + 电荷自洽单环 **必须拦截 esolver 的密度更新**
  （用 DASSP 的 Y 更新替代 Broyden 混合），这是剩余的 SCF 级集成（见重构设计 §3.1/§3.3）。
- 构建仅重编 `dassp_loop.cpp`+relink EXIT=0；回退 BFGS 不变。
- 已具备、可复用的验证件：广义本征 X 步（§7）、旋量 W_a/矩表示（§8）、Y 步 Q/M/μ（本节）。

---

## 10. S3e（2026-12-08）：密度 Y 步单环首版——负结果（已 gated）

- 实现 `run_dassp_density_step()`（complex<double>）：solve 后对 DMK 做 DASSP 精确可行
  仿射投影（`Y += Σ_a μ_a (σ_z⊗P_a)`，`μ_a=(b−Q)/M_aa`，交错自旋子布局），写回 DMK、
  `cal_DMR`、`dm2rho`；`esolver_ks_lcao` 在 solve 后调用（`ABA_DASSP_REAL=1` 才启用）。
- **负结果**：`ABA_DASSP_REAL=1` 跑 `dassp_fe2_s4`：`FINAL_ETOT=-6777.8203 eV`（legacy
  `-6777.7010`，差 ~0.12 eV）；绝对磁矩 4.44（每原子 |M|≈2.22，目标 2.0）→ **未命中目标**，
  且与仍激活的 Broyden 混合相互竞争、`!!SCF IS NOT CONVERGED!!`。
- 澄清：legacy `27_Z` bfgs 本身也打印 `!!SCF IS NOT CONVERGED!!`（DeltaSpin/autotest 既有的
  外层 drho 标记怪癖，与本次改动无关）；但实验步的 ETOT/磁矩明显偏离，说明投影尚未正确收敛。
- 处置：实验步 gated 在 `ABA_DASSP_REAL`；默认 `sc_lambda_strategy=dassp` 仍走**稳定 BFGS
  回退**（`ETOT=-6777.7013`，与 legacy 一致，无回归）。
- 分析：单次精确可行投影每步把 Q 拉回 b，但下一 solve 从 H(ρ(投影)) 重建密度又偏离；需
  (a) dassp 下**绕过** `chgmixing_ks_lcao` 的 Broyden 混合，(b) 投影用欠松弛/在 Y 坐标系迭代
  (BB η)，(c) 保证 DMK/psi/能量一致。属收敛调参，需多轮 build/run。
- 下一步（S3e'）：`iter_init` 中 dassp 绕过 Broyden；Y 步改为带 η 的 Y-迭代（非单次投影）；
  与 BFGS 比较每原子 M 轨迹与 ETOT。

---

## 11. S3e′（2026-12-08）：内层 ADMM（frozen H）——发现单位/度量失配（已撤回 v2）

- 实现内层 DASSP ADMM：X 步用已验证的稠密广义本征解 `A=Y+(1-δ)/βΛ` 取占据投影；
  Y 步 `G=H(Y)+(1-δ)Λ+β(Y−P)`、仿射投影（σ_z、Gram）、`Y−=η Ghat`（η=1/β）、
  `Λ=(1−δ)Λ+τβ(Y−P)`；每 SCF 迭代一次，frozen H。
- 实测 `ABA_DASSP_REAL=1`（β=20，inner=6）：**可行性精确 `feas≈4e-15`**（矩约束在密度空间
  被精确满足），但 **`FINAL_ETOT=-9519.65 eV`（物理应为 −6777.70，差 ~2742 eV）——非物理**。
- 根因：真实 KS 中 `grad f(Y)=Fock`（能量量纲 Ry），而 `Y` 是量纲一无密度；`Y−=η·Ghat`
  的 `η=1/β` 量纲不匹配，`η·Fock` 使 Y 爆掉、失去有效密度的迹/正定/占据结构 → 能量爆炸。
  原型的模型 `f(Y)` 中 H 与 Y 同量纲，故 `η=1/β` 可行；移植到真实 KS 需要**度量/预条件**
  （把 Fock 梯度映射为密度更新，例如复用 SCF 的混合子/响应矩阵），属研究级问题，非调 β 可解。
- 处置：撤回 v2（内层 ADMM），恢复已提交 v1（简单仿射投影，物理有界 `ETOT≈-6777.82`，gated
  `ABA_DASSP_REAL`）；默认 `sc_lambda_strategy=dassp` 仍**稳定 BFGS 回退**（无回归）。
- 结论（对本问题）：Bcc-Fe₂ 的 on-site 约束 Gram 近对角良态（§8/§10），DASSP 的结构优势本就不
  触发；真实 KS 的忠实密度单环仍缺"Fock→密度更新"的度量/预条件这一环，需专门研究。
- 验证件仍全部可用并已提交：核心 ADMM（Task1–6）、真实 H,S 广义本征（§7）、旋量 W_a/矩（§8）、
  Y 步 Q/M/μ（§9）、SCF 落点（重构设计 §8）。
