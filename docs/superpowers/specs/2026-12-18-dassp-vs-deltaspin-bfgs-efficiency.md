# 2026-12-18 DASSP 完整闭环 vs DeltaSpin 双循环（BFGS）收敛效率评测

- 分支：`dassp`（跟踪 `zdy/dassp`）
- 对比对象：
  - **DASSP 方案（完整闭环）**：`sc_lambda_strategy=dassp`（nspin=4 LCAO 串行稠密）→
    `run_dassp_lcao_inner`：固定-H 稠密对角化 + 自洽 smearing 占据 + Broyden/Newton
    求 λ，最终 `cal_mw_from_lambda(0)` KS 一致化；默认跳过 Broyden 密度混合。
  - **DeltaSpin 双循环（BFGS）**：`sc_lambda_strategy=bfgs`（默认）：外层 SCF +
    每外步内层 `run_lambda_loop` BFGS λ 优化（`cal_mw_from_lambda` 反复完整对角化）。
- 统一算例：`27_LCAO_DS_S4_Z`（非共线 LCAO Bcc-Fe₂，z 约束 M=±2.0，
  ecutwfc=20，gaussian smearing σ=0.01，scf_thr=1e-6，scf_nmax=100，OMP=4，
  单 MPI 进程，同机顺序运行）。

---

## 1. 测试方法

- 复制同一 `INPUT/STRU/KPT` 至两个目录，仅追加：
  - BFGS：`sc_lambda_strategy bfgs`
  - DASSP：`sc_lambda_strategy dassp`
- `/usr/bin/time -f WALL=%e env OMP_NUM_THREADS=4 mpirun -np 1 abacus_basic_para`
- 解析：
  - `FINAL_ETOT`、最终 `Total Magnetism`、`FINAL lambda / qres`；
  - SCF 能量轨迹（`GE<n>`）达到相对最终能量阈值的外步数；
  - BFGS 内层 `Step (Outer -- Inner) = ... RMS=`、`Meet convergence criterion`；
  - DASSP `[dassp-dense] nit=... qres=...`（每外步密度的约束残差与 Newton 步数）；
  - 计时表：`HSolverLCAO solve`、`DiagoElpa`、`DiagoIterAssist diag_hegvd`、
    `cal_mw_from_lambda`、TOTAL Time。

---

## 2. 结果

### 2.1 总体指标

| 指标 | DeltaSpin 双循环 (BFGS) | DASSP 完整闭环 (dense-λ) | 对比 |
|---|---:|---:|---|
| 总 wall time | **27.14 s** | **39.89 s** | DASSP **1.47× 慢**（每外步 0.40s vs 0.27s） |
| `FINAL_ETOT` (eV) | -6777.701034687 | -6777.701049171 | 差 `1.45e-5 eV` |
| 最终磁矩 (uB) | ±2.000001/±2.000001 | ±2.000037/±2.000019 | 均命中目标 |
| 最终 `λ` (Ry/uB) | ~±0.0241 | `[0.024128, -0.024314]` | 一致 |
| 约束最终残差 | 末外步 RMS `1.13e-6` | `qres=3.66e-5`（停止阈 `sc_thr=1e-4`） | BFGS 更紧（自适应内层多步） |
| SCF 外步数 | 100（`!!SCF IS NOT CONVERGED!!`，drho 尾段 ~4e-4） | 100（同 legacy drho 行为） | 相同 |

### 2.2 SCF 能量收敛轨迹（达到相对最终能量阈值的外步）

| 阈值 | BFGS | DASSP |
|---|---:|---:|
| 1e-2 eV | 5 | 5 |
| 1e-3 eV | 6 | 6 |
| 1e-4 eV | 9 | 9 |
| 1e-5 eV | 11 | 13 |

- 外层 SCF 能量轨迹基本相同（前 19 步能量差多在 `1e-5–1e-4 eV` 内）；
  DASSP 在更严格 1e-5 eV 尾部略慢 2 个外步。

### 2.3 内层约束求解工作量（99 个有效外步）

**BFGS 双循环：**

- 总内层步数 `219`，均值 **2.21 步/外步**，中位 2，最大 9；
  99 次内层全部触发 `Meet convergence criterion`（0 次达到 nsc 上限）；
- 每外步调用 `cal_mw_from_lambda`：`339/99 = 3.42` 次完整 KS 求解；
- 每外步末 RMS：中位 `2.96e-5`、均值 `3.73e-5`、最大 `3.08e-4`；
  96/99 个外步 `<1e-4`；
- 对角化：`HSolverLCAO solve` **340 次**（含 λ 内层）→ `DiagoElpa` **1360 次**
  （4 k/次）；`HSolverLCAO solve` 计时 17.65 s，`cal_mw_from_lambda` 17.78 s。

**DASSP 完整闭环：**

- 每外步 1 次稠密固定-H λ Newton 序列：总 `nit=` 评估 `691`，
  均值 **6.98 Newton 步/外步**，中位 7，最大 8；
- 每外步末 `qres`：中位 `3.05e-5`、均值 `3.29e-5`、最大 `8.21e-5`；
  **99/99 个外步 `<1e-4`**（停止阈）；
- 对角化：仅 **100 次** `HSolverLCAO solve` → `DiagoElpa` 400 次
  （每外步仅 1 次最终 KS 一致化求解）；但稠密 Newton 使用
  `DiagoIterAssist diag_hegvd` **6744 次**（含每外步首次有限差分 Jacobian 与线搜索
  试探），计时 `12.15 s`；
- `HSolverLCAO solve` 计时仅 **2.05 s**，`cal_mw_from_lambda` 99 次 1.91 s；
- 其它开销（Hamiltonian 构建、Veff/gint、dm2rho）两者相同（100 外步）。

### 2.4 汇总对比（27_Z）

| 工作量/代价指标 | BFGS 双循环 | DASSP dense-λ | 比值 |
|---|---:|---:|---:|
| 外层 SCF 步 | 100 | 100 | 1.0× |
| 完整 KS solve 数 | 340 | 100 | **0.29×** |
| ELPA 对角化调用 | 1360 | 400 | **0.29×** |
| 稠密 LAPACK `diag_hegvd` | 0 | 6744 | — |
| 稠密对角化耗时 | 4.16 s (ELPA) | 12.15 s (LAPACK) | 2.9× |
| HSolver solve 耗时 | 17.65 s | 2.05 s | 0.12× |
| `cal_mw_from_lambda` 耗时 | 17.78 s | 1.91 s | 0.11× |
| 总 wall time | 27.14 s | 39.89 s | **1.47×** |

---

## 3. 分析与结论

1. **收敛质量等价**：两种方案收敛到同一物理点——
   `ΔETOT = 1.45e-5 eV`，磁矩均 `±2.0000 μB`，最终约束乘子 `λ` 一致
   （`[0.02413,-0.02431]` Ry/uB）；外层 SCF 能量轨迹几乎一致（达到 1e-4 eV 均在
   第 9 外步）。
2. **结构收益**：DASSP 完整闭环把每外步的**嵌套内层 BFGS（多次完整 KS 求解）**
   替换为**一次固定-H 稠密约束 λ Newton + 一次最终 KS 求解**：
   - 完整 HSolver/ELPA 求解次数降到 BFGS 的 **~0.29×**（100 vs 340 次；
     400 vs 1360 次 ELPA）；
   - `cal_mw_from_lambda` 调用从 339 次降到 99 次，其计时从 17.78s 降到 1.91s；
   - 约束精度：DASSP 每个外步严格达到 `qres<1e-4`（99/99），BFGS 末步可到
     `1e-6` 量级（自适应更紧，但平均 RMS `3.7e-5` 与 DASSP `3.3e-5` 可比）。
3. **当前性能代价**：DASSP 原型为了固定-H λ Newton，每外步需 ~7 次 Newton 评估
   （每次 4 k 稠密 `zhegvd`）+ 首次有限差分 Jacobian + 线搜索试探，共 6744 次
   LAPACK 对角化，`diag_hegvd` 累计 12.15s；尽管避免了 HSolver/ELPA 开销，总 wall
   time 仍为 BFGS 的 **1.47×**（39.9s vs 27.1s，OMP=4，串行稠密原型）。
4. **适用判断**：
   - 对 onsite 良态约束（Bcc-Fe₂，`condM~1`），BFGS 双循环已很高效，DASSP 当前
     实现**没有运行时间优势**，优势主要是结构上减少嵌套外层-内层调用/实现
     KKT/约束投影的统一（且便于后续多约束/病态约束扩展）；
   - DASSP 若要反超，需要消除每外步冗余对角化：缓存/复用 `Hk/Wk/Linv`、解析 χ₀
     或准 Newton（减少有限差分与线搜索试探）、以及复用首次迭代特征基/直接
     Newton（当前 691 eval + 试探导致 6744 eig）；
   - 在更强非线性/多约束/病态（m 大、重叠约束）情形，DASSP 的约束投影/秩揭示
     与一次性约束求解可能有更大优势，需在 28_XY/26_XYZ/更大体系上进一步对照。

---

## 4. 复现

```bash
# BFGS 双循环
cd /tmp/bench_bfgs_27 && OMP_NUM_THREADS=4 mpirun -np 1 abacus_basic_para
# DASSP 完整闭环（仅 INPUT sc_lambda_strategy dassp）
cd /tmp/bench_dassp_27 && OMP_NUM_THREADS=4 mpirun -np 1 abacus_basic_para
```

## 5. 文件

- 新增：`docs/superpowers/specs/2026-12-18-dassp-vs-deltaspin-bfgs-efficiency.md`
- 更新：`docs/superpowers/specs/deltap-development-log.md`（S6.150）
