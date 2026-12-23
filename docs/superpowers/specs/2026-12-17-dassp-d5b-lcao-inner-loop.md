# 2026-12-17 DASSP D5b：真实 LCAO 内层 DASSP 单环（实现 + 初步结果/诊断）

- 分支：`dassp`（跟踪 `zdy/dassp`）
- 承接：`2026-12-17-dassp-d5a-lcao-adapter-validation.md` §5 的 D5b。
- 目标：在真实非共线 LCAO Fe₂ 上实现固定-H 内层 DASSP ADMM（`ABA_DASSP_LOOP=1`），
  含 τ-tilde 正交表示、χ₀ 缓存度量、全局约束+电子数投影、阻尼步长与最终
  `λ=μhat` 写回/KS 一致化；默认路径不受影响。

---

## 1. 测试计划

1. 在 `SpinConstrain` 增加 `run_dassp_lcao_inner`（`ABA_DASSP_LOOP=1`，仅串行稠密、
   nspin=4/npol=2、z-only）：
   - 把每 k `(H_AO,S_AO,Y_DMK)` 变换到正交 tilde 空间：
     `S=L L^H`、`D̃=L^H D_AO L`、`W̃=L^{-1} W_AO L^{-H}`、`H̃=L^{-1} H_AO L^{-H}`；
   - X 步在 tilde 空间做**标准**Hermitian 本征 `Ã=D̃+(1−δ)/β Λ̃`，取最大 p 模态并按
     冻结占据权重组装 `P̃=Σ w x x^H`（`p=min(nbands,nloc)`）；
   - Y 步 `G̃=H̃+(1−δ)Λ̃+β(D̃−P̃)`，全局投影约束 `{W̃_a}` 与 `{W̃_0=I,b_0=N_e}`，
     用固定参考占据的 χ₀ 缓存度量 `R_χ(Ghat)`，信赖域阻尼 `eta=min(1,trust*||D||/||R||)`；
     再做全局仿射投影保持矩约束与电子数；
   - Λ̃ 对偶更新；迭代至 `align_rel<tol` 且 `feas<sc_thr`；
   - 结束时 `lambda_=μhat`、清空 penalty、调用一次 `cal_mw_from_lambda(0)` +
     `update_psi_charge` 使 ψ/本征值/DMR/电荷一致。
2. `ABA_DASSP_LOOP` 模式下在 `iter_init` 跳过 `chgmixing_ks_lcao`（否则 Broyden 混合与
   DASSP Y 步竞争）；`ABA_DASSP_LOOP` 未设置时完全不变。
3. 真实 Fe₂ `27_LCAO_DS_S4_Z`（`sc_lambda_strategy dassp`，`scf_nmax=2`、`outer=1`）
   检查：X/Y 步线性代数、对齐残差、约束可行性、内层迭代行为、最终 Mi/λ；
   另跑默认 BFGS fallback 确认无回归。
4. 单测：`tools/dassp_solver_test.cpp` 保持全 PASS。

---

## 2. 测试设置

- 构建：`cmake --build build_fix_cpu --target abacus_basic_para -j8`（EXIT=0）。
- 单测：`g++ -std=c++14 -O2 -Wall -Wextra -I source tools/dassp_solver_test.cpp`
  → 51 PASS / 0 FAIL。
- e2e：复制 `27_LCAO_DS_S4_Z` 到 `/tmp/dassp_loop_fe2`，INPUT 追加
  `sc_lambda_strategy dassp`；为了单外步诊断设 `scf_nmax 2`；
  `ABA_DASSP_LOOP=1 mpirun -np 1 abacus_basic_para`，可用环境变量：
  `ABA_DASSP_BETA/DELTA/TAU/LOOP_ITERS/ALIGN_TOL/TRUST/EPS_REG`。

### 2.1 本轮关键代码改动

| 文件 | 改动 |
|---|---|
| `source_lcao/module_deltaspin/spin_constrain.h` | 声明 `run_dassp_lcao_inner(int)` |
| `source_lcao/module_deltaspin/dassp_loop.cpp` | 新增列主序 dense 辅助（Cholesky、下三角求逆、BLAS `gemm_cm`、标准/广义本征、固定占据 χ₀ 度量）；新增 `run_dassp_lcao_inner`；`run_dassp_loop` 在 `ABA_DASSP_LOOP` 下分派；新增 `ABA_DASSP_ADAPTER` 只读块（D5a） |
| `source_lcao/module_deltaspin/template_helpers.cpp` | `double` 特化空 stub |
| `source_esolver/esolver_ks_lcao.cpp` | `ABA_DASSP_LOOP` 时 `iter_init` 跳过 `chgmixing_ks_lcao`（仅 env 开启；默认不变） |

### 2.2 重要公式/约定更正（本轮定位）

- **DMK 存储约定**：`psiMulPsi` 计算 `DMK = conj(ψ*ps) * (ψ*ps)^T = D_AO^T`
  （标准密度矩阵的转置）。因此若以标准密度 `D` 为变量，需取
  `D_AO = DMK^T`，并把约束算子变换为 `W_D = W_AO^T`：
  `Tr(W_AO Y_DMK)=Tr(W_AO^T D_AO)`。
- **X 步变量**：DASSP 的 `Y=XX†` 分裂必须在**正交 tilde 表示**的标准密度
  `D̃=L^H D_AO L` 上做标准 Hermitian 本征 `Ã=D̃+(1−δ)/β Λ̃`；
  不能用 `A_AO=Y_AO` 的广义本征 `A X=S X ε`（两者变换规律不同：算子协变
  `L^{-1} A L^{-H}` vs 密度协变 `L^{-1} D L^{-H}`/`L^H D L`）。
- 修正后首步 `X` 步与初始密度完全一致：`align_rel≈2e-15`（修正前约 0.14–5.7）。

---

## 3. 结果

### 3.1 单外步（`scf_nmax=2`，outer=1，默认 `beta=20, tau=0.2, trust=0.05`）

```text
[dassp-inner] outer=1 it=0 align=1.98e-15 feas=3.55e-15 eta≈0.062–1 normR≈0.12
[dassp-inner] outer=1 it=1 align≈0.013 feas≈6e-15 ...
... align 随后增长：it=5 0.106 → it=9 0.269
```

- **首步对齐已精确为 0**：验证 `D̃=DMK^T` 变换、`W̃=W_AO^T`、标准本征 X 步与
  权重映射正确。
- 约束投影每步都精确：`feas~1e-15`（矩目标），`Tr(D̃)=N_e` 误差 `<1e-12`
  （在投影校验中）。
- **尚未收敛**：无论 β=20/τ=0.2，还是 β=2/τ=0.1、τ=0、trust=0.01/0.0005、
  eps_reg=0.01，内层 `align_rel` 在若干步后增长、`normR` 增大（因 Ghat 中出现
  近简并/占据不匹配的强响应成分），最终 `λ=μhat` 写回后 KS 解的
  `Mi` 偏离目标（例如 `Mi=[2.10,-2.17]`，BFGS 目标 `[±2.0]`）。
- 默认路径无回归：`/tmp/dassp_alm_fe2`（无 env、`sc_lambda_strategy` 缺省）重跑
  `FINAL_ETOT=-6777.701086 eV`、26 s（与 D5a/BFGS 基线同量级）。
- `tools/dassp_solver_test.cpp`：**51 PASS / 0 FAIL**，`-Wall -Wextra` 干净。

### 3.2 已确认的数值现象

1. `X` 步在初始纯 KS 密度 `D̃` 上 `align≈2e-15`（正确）。
2. 仿射投影（含 `W̃_a` 与 `I`）每步把矩可行性和电子数压到 `1e-14/1e-12`。
3. 但约束投影后的 `D` 进入 Y 步；χ₀ 固定占据度量在 Fe 金属的密集能级/近简并
   处把 `Ghat` 某些方向放大到 `normR~10^2–10^4`，信赖域虽缩小 η，但 Λ 与
   `β(D−P)` 增长使 `align_rel` 发散，内层停滞/不收敛。
4. 最终 `cal_mw_from_lambda(0)` 用 `λ=μhat` 做 KS 求解后 `Mi` 未命中目标，
   说明当前内层未到 KKT 不动点（或 `μhat` 尚未稳定为物理 λ）。

---

## 4. 分析

1. **结构性进展**：D5b 已把“真实 LCAO 密度变量 + S 度量 + 多 k 全局约束投影 +
   χ₀ 度量 + 阻尼 + 最终 KS 一致化”接通到可运行的真实单环原型，并定位了
   `DMK=D^T` 与“X 步必须在 tilde 标准空间”的两个关键约定（此前 D5a 的广义
   本征校验在 `A=Y` 上给出了错误变量语义）。
2. **未收敛根因（待下一轮解决）**：
   - **金属占据/权重与投影 P 的一致性**：当前 P 使用从 `pelec->wg` 冻结并排序的
     权重，且 `wg(ik,b)` 已含 k 权重（~0.25），而金属 smearing 下 `wg` 随能级连续变化；
     `D̃` 的谱与 `P̃` 的最优占据并非固定，导致 `D−P` 与 `λ` 不能同时归零。
   - **χ₀ 度量的零空间/标度**：冻结占据的 χ₀ 只作用于占据-虚方向，对角占据和
     近简并方向被丢弃/放大；金属小能隙需能级平滑/占据导数（全局固定 N 的对角
     项尚未在 tilde 内层接入）及更合适的预条件（如 Kerker/平滑分母）。
   - **ADMM 双更新与步长耦合**：在强非二次 χ₀ 响应下，当前 `η` 信赖域与
     `Λ←Λ+τβ(D−P)` 的尺度不匹配；需对 `Ghat` 做线搜索（真实能量或增广
     Lagrangian 下降）而非仅按范数截断。
3. **当前可交付**：`ABA_DASSP_LOOP` 为 opt-in 实验路径，默认 `bfgs`/未设 env 时
   行为/结果不变；`ABA_DASSP_ADAPTER` 只读校验保持可用；D5a/D4 单测不回归。

---

## 5. 下一步（D5c）

1. **统一金属占据口径**：
   - 方案 A：在 tilde 内层用 `f_i = [X^H D̃ X]_ii / w_k` 归一化实际占据，
     P 权重与 D 的 k 权重一致化，并把约束/度量按 wk 组装；
   - 方案 B：固定总电子数下把 `P̃` 取为 `w_k *` 秩 p 投影（p 由占据带数决定），
     或直接对 `D̃` 引入占据更新（对角）而非冻结权重。
2. **修正度量与线搜索**：加入全局对角占据响应（含 smearing 导数与全局 δμ），
   对近简并做平滑/阈值；Y 更新改用增广 Lagrangian 线搜索/回溯（含约束投影后的
   可行性下降），而不是只按 `||ηR||` 截断。
3. **小体系验证顺序**：先在矩阵模型复现“分数占据/k权重/闭壳 vs 金属”行为，
   再回到 Fe₂ `outer=1` 调参（β/τ/eps_reg/trust），确认 `align→0`、`μhat→BFGS λ`
   且最终 KS 解 `Mi→±2`；最后跑完整 SCF 对照 BFGS ETOT。
4. **回退与文档**：D5c 稳定后再提高 `ABA_DASSP_LOOP` 的可用性/INPUT 化，并保留
   失败自动回退 BFGS。

---

## 6. 本轮文件

- 修改：`source/source_lcao/module_deltaspin/{spin_constrain.h,dassp_loop.cpp,
  template_helpers.cpp}`、`source/source_esolver/esolver_ks_lcao.cpp`。
- 新增：本文件。
- 更新：`docs/superpowers/specs/deltap-development-log.md`（S6.137）。
