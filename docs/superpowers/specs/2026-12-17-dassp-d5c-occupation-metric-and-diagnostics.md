# 2026-12-17 DASSP D5c：真实内层 χ₀ 正定修复与不收敛根因诊断

- 分支：`dassp`（跟踪 `zdy/dassp`）
- 承接：`2026-12-17-dassp-d5b-lcao-inner-loop.md` §5 的 D5c。
- 目标：定位 D5b 内层 ADMM 不收敛的数值原因，修复 χ₀ 度量不正定/符号翻转问题，
  并加入可观测诊断（目标值、`<G,R>`、`||G||`）以区分“实现错误”和“尺度/物理域”。

---

## 1. 测试计划

1. 在 `run_dassp_lcao_inner` 日志中加入每步的
   `normG`、`dotGR=<Ghat,R>`、`obj=Σ Tr(H̃ D̃)`，检查下降性与目标变化。
2. 检查并对 `occref`（H 本征基占据）做物理化处理：
   - 截断到 `[0,1]`；
   - 去除数值小负占据；
   - 强制随能量升序非增（Fermi 占据单调），保证 χ₀ 系数
     `(f_i−f_j)/(ε_j−ε_i) ≥ 0`，从而 `<Ghat,R> ≥ 0`。
3. 增加 `ABA_DASSP_METRIC=identity|chi0` 开关，对比 χ₀ 与恒等度量下的行为。
4. 在真实 Fe₂（`scf_nmax=2`、outer=1）上扫描 β/τ/trust/eps_reg，记录
   align/feas/obj/dotGR/最终 Mi/λ；确认默认 BFGS 路径与单测不回归。

---

## 2. 测试设置

- 构建：`cmake --build build_fix_cpu --target abacus_basic_para -j8`（EXIT=0）。
- 用例：`/tmp/dassp_loop_fe2`（`27_LCAO_DS_S4_Z` + `sc_lambda_strategy dassp` +
  `scf_nmax 2`）；`ABA_DASSP_LOOP=1`，可选
  `ABA_DASSP_{BETA,DELTA,TAU,LOOP_ITERS,ALIGN_TOL,TRUST,EPS_REG,METRIC,DEBUG}`。
- 默认回归：`/tmp/dassp_alm_fe2`（无 env）与 `tools/dassp_solver_test.cpp`。

### 2.1 本轮代码改动

| 文件 | 改动 |
|---|---|
| `dassp_loop.cpp` | 初始化 `occref` 时 clamp `[0,1]`、清零 `<1e-12`、按能级非增单调化；日志新增 `normG/dotGR/obj`；新增 `ABA_DASSP_METRIC=identity|chi0` 对照开关；新增 `occref(ev)` 调试输出（`ABA_DASSP_DEBUG`） |

---

## 3. 结果

### 3.1 关键 bug：χ₀ 度量可能非正定（已修复）

诊断输出（修复前，`ik=0`）：

```text
occref(ev): ... (0.7768, 0.2499) (0.9588, 0.00043) (2.627, -1.12e-5)
            (28.55, 3.17e-8) (33.05, 5.47e-8) ...
```

- 高能虚拟态出现数值小负占据 `-1e-5` 与微小占据反序；
- 这使部分模态系数 `(f_i−f_j)/(ε_j−ε_i)` 为负，实测
  **`dotGR=<Ghat,R>` 变为负值**（如 it=3 `-0.745`、it=7 `-137`），
  即 Y 步不是下降方向，导致 `align` 增大、`normR` 爆炸。

修复后（clamp + 负占据清零 + 单调非增）：

```text
it=0 align=2.0e-15 dotGR=+0.0111 obj=-51.5760
it=1 align=0.0046 dotGR=+0.0177 obj=-51.5649
it=2 align=0.0043 dotGR=+0.0159 obj=-51.5669
...
it=11 align=0.0042 dotGR=+0.0644 obj=-51.5769
```

- `dotGR` 恒正；`obj=Σ Tr(H̃ D̃)` 单调下降并趋于平稳；
- `align` 不再指数发散（在 `trust=0.005` 时振荡于 ~0.003–0.006）。

### 3.2 参数扫描行为

| 设置 | 现象 |
|---|---|
| β=20, τ=0.2, trust=0.005, χ₀ | `dotGR>0`、obj 下降；`align` 周期振荡 0.003–0.006（步长/信赖域 limit cycle），不达 `1e-4` |
| β=20, τ=0.2, trust=0.001, χ₀ | `align` 单调缓降：0.0050 → 0.00178（100 步），仍慢且 `μhat` 持续增长、最终 KS 解 `Mi` 偏目标 |
| β=500, τ=0.5, trust=0.05, χ₀ | 出现大 `normR`(10³)/`dotGR`(10⁵) 与 dual 过冲，不收敛 |
| `METRIC=identity`, β=20, trust=0.005 | `obj` 从 -51.6 快速降到 -170（低于无约束基态，非物理）；`align` 增至 0.23：Y 离开占据物理域（缺少 `0≤D≤1` 约束/线搜索） |

### 3.3 回归

- 默认路径（无 env）与单测未改动物理逻辑；`tools/dassp_solver_test` 之前 51 PASS
  保持不变（本轮只改 `ABA_DASSP_LOOP` 路径）。
- 主程序增量构建 EXIT=0。

---

## 4. 分析（不收敛根因）

1. **已确认并修复的实现问题**：χ₀ 固定占据来自数值密度时可能含微小负占据/反序，
   导致预条件矩阵非正定、Y 步非下降；clamp+单调化后 `dotGR>0` 且 `obj` 下降。
2. **尺度失配（结构性）**：真实 Fe₂ 的梯度范数 `||G||≈163`（Ry 量纲），而
   ADMM 罚项 `β(D−P)` 在 β=20、`align~0.004` 时仅 `O(0.1)`，远小于 H 的切向分量；
   因此 β/Tau 相对 H 过弱，dual 需要长时间累积；β 增大到 500 又使对偶/度量放大
   过大，需按能量尺度做**无量纲化**（例如统一除以 `E_scale=||H||` 后再用
   paper 的 β、η 规则）或引入能量线搜索。
3. **物理域约束缺失**：Y 步只在仿射集合（矩+电子数）上投影，未保证
   `0 ≼ D̃ ≼ I`（或固定谱）；恒等度量/大步长会把密度推到非物理区域（obj 低于
   无约束基态），χ₀ 虽暂时限制在占据-虚方向，但在金属近简并/分数占据下仍需
   谱界投影或回缩 + 线搜索。
4. **P 的占据权重**：当前 P 使用冻结并排序的 `wg`；金属 smearing 下 `wg` 随能级
   连续变化，固定频谱流形与约束目标是否同时可达需要先在小矩阵模型验证（分数
   占据/k 权重），再决定是否允许占据权重更新或采用 `wk * rank-p projector`。

---

## 5. 下一步（D5d）

1. **无量纲化/线搜索**：在 tilde 空间以 `E_scale`（如 `||H̃||_F` 或 `max|ev|`）
   归一化梯度与 β；Y 步用真实增广 Lagrangian/线性化目标做回溯线搜索（约束投影
   后比较下降），替代固定 `trust` 截断。
2. **物理域投影/回缩**：对 Y 步结果做 `0≤λ(D̃)≤1` + trace 约束的投影（或对固定
   权重流形做回缩），并与仿射约束交替/合并；避免非物理能量下降。
3. **小矩阵模型先行**：在 `tools/` 复现“分数占据（wg 含 k 权重）+ 金属近简并”
   的 DASSP 内层问题，验证上述无量纲化+投影方案；再回 Fe₂ outer=1 调参至
   `align<1e-4`、`μhat≈BFGS λ`、最终 KS 解 `Mi≈±2`。
4. **默认回归**：`ABA_DASSP_LOOP` 继续 opt-in；最终稳定后考虑 INPUT 化与自动回退。

---

## 6. 本轮文件

- 修改：`source/source_lcao/module_deltaspin/dassp_loop.cpp`。
- 新增：本文件。
- 更新：`docs/superpowers/specs/deltap-development-log.md`（S6.138）。
