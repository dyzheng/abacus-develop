# 2026-12-23 DASSP ensemble 更新分析：为什么修复解决了之前的问题

## 1. 本轮拉取与验证对象

从 `zdy/dassp` 拉取到新提交：

```
56477eb9e Merge pull request #20 from Suyuanming0714/dassp-ensemble-fe2
96f748465 docs(dassp): describe ensemble solver, Fe2 results and limitations
8fe1aee7e test(dassp): preserve 30 Fe2 runs, controls and independent refill checks
c685c2502 test(dassp): add spectral occupation test and Fe2 results loader
5d5832a1a fix(dassp): gate ensemble convergence on stationarity and split residuals
8b0847deb feat(dassp): add single-loop density splitting with variable occupations
```

新增实现/文档：
- `source/source_lcao/module_deltaspin/ensemble_occupation.h`：
  带 Gaussian/Fermi–Dirac 展宽的谱近端占据求解；
- `source/source_lcao/module_deltaspin/ensemble_scf.inc`：
  单环 `(Y, D, Λ)` 密度分裂/对偶更新、Anderson/DIIS、KKT/分裂残差、
  独立回填验证；
- `ensemble_gate.h` 与 `chgmixing.cpp` 修改：
  ensemble 模式收敛门控；
- `docs/superpowers/specs/2026-12-23-dassp-ensemble-fe2.md` 与
  `docs/superpowers/specs/dassp-ensemble-fe2/`：30 个 Fe₂ 运行、输入校验、
  原始日志归档、曲线和检查脚本。

本机已编译运行 offline 占据单测：

```
c++ -std=c++14 -O2 -I source tools/dassp_ensemble_occupation_test.cpp -o /tmp/dassp_occ_test
/tmp/dassp_occ_test
# max |df| 1.221e-15, |dN| 9.948e-14, |d(demet)| 6.939e-18, |f-F| 5.594e-11
```

## 2. 之前实现的真实问题

旧实现（包括我们的 dense-λ + outer mixing 尝试）的核心结构是：

```
outer SCF:
  H = H[rho_mixed]
  solve fixed-H dense-lambda: Q(lambda)=target
  final KS solve / DMK update
  mix rho or DMK in outer space
```

它有三个结构性弱点：

1. **H 与候选密度/约束不同步**：dense-λ 在固定 `H` 下解 `Q(λ)=target`，
   但外层仍用混合后的 `rho`（或 DMK）重新构建下一轮 `H`；约束定义在 DMK
   投影上，而混合发生在 rho 或未投影的 DMK 上。实测出现
   `dmr_rho≈drho`（27 默认 4.57e-4 vs 4.74e-4；28 Pulay 1.55e-5 vs
   1.56e-5），说明“混合破坏约束 → 内层再投影”的循环是实际残留的一部分。
2. **缺少联合驻点/分裂残差约束**：旧外层主要看 `drho<scf_thr` 和 dense
   `qres<sc_thr`；`qres` 只是固定-H 约束子问题残差，不保证外层
   `H(D)/Y/Λ` 处于同一个 KKT 驻点。28/26 因此可以在 qres 达标时 drho 平台；
   固定谱/非自洽分支甚至可能出现“SCF 标为收敛但按最终有效场重算占据后
   不一致”的假收敛。
3. **外层混合/预条件不能解决固定点结构问题**：我们尝试的 Pulay、Kerker、
   safeguard、DMK Pulay、dense writeback 等能改善残差轨迹，但没有改变
   “dense λ 在冻结 H 上解，外层再混 rho/H” 的固定点结构；因此 28/26 始终
   在 `~1e-5` 平台，且 OMP/路径敏感。新 ensemble 不是继续调外层混合参数，
   而是换掉整个单环变量/残差结构。

需要特别澄清：**不是简单因为 dense-λ 遗漏了分数占据**。新文档明确说明
dense-λ 已经按有效能级重算占据；冻结占据对照是 ensemble 内部的一步对照
（`ENS_FROZEN` 固定初始 KS 谱），其意义是证明“只看 drho/磁矩而不看谱与
回填”可能接受假收敛，而不是把旧 dense-λ 的失败归因于“没有分数占据”。

## 3. 新 ensemble 算法为什么解决这些问题

### 3.1 单环密度分裂 + 每次重建 H(D)

在新实现（`ensemble_scf.inc`）中，每个外步不再调用冻结-H 的 dense-λ
Newton 内环：

1. 在正交化 tilde 基中，对 `Z_k = Y_k + Λ_k/β` 做一次全谱对角化；
2. 对谱值 `a_ki` 解联合标量方程（Gaussian 展宽形式）
   ```
   β(f_ki - a_ki) + σ erf^{-1}(2 f_ki - 1) = ν,
   Σ_{k,i} w_k f_ki = N_e (=32)
   ```
   得到新占据 `f` 和物理密度 `D`；
3. 将 `D` 经 DMK/DMR 写回并 `dm2rho`，重建 `H(D)`；外层电荷混合关闭
   （`ABA_DASSP_OUTER_MIX=off`）；
4. 计算
   ```
   G = H(D) + Λ + β(Y - D)
   ```
   并用小 Gram 系统 `A A* λ = -A G` 求物理乘子 `λ`，做
   `Y^+ = Y - η (G + A* λ)`（ABB 步）；
5. 更新 `Λ^+ = Λ + τ β (Y^+ - D)`；矩阵乘子 Λ 与物理约束场 λ 分开；
6. 用 `(Y, Λ)` 联合 Anderson/DIIS 外推（不对外推物理占据）。

这消除了旧结构的核心矛盾：

- **H 不再滞后于混合密度**：每步 `D` 是当前谱步生成的物理密度，随即构造
  `H(D)` 并用于下一步；没有“固定-H dense λ 后外层混 rho”造成的 H 滞后。
- **约束流形变量明确**：`Y` 在仿射约束集 `Tr(W_a Y)=b_a` 上通过投影更新，
  `D` 才是当前物理谱密度；`Y-D` 的分裂残差被单独监控，不再把它和
  `qres`/`drho` 混为一谈。
- **变量占据与电子数在同一 proximal 方程中同时求解**：`D` 的构筑使用
  新占据 `f`，全局 `ν` 保证 `Σ w_k f=N_e`；谱和密度不再是两个独立/冻结
  的步骤。
- **无嵌套 λ Newton 内环**：避免固定-H 内环在病态小 gap 时的收敛失败；
  最终独立对角化只用于验收，不反馈进迭代。

### 3.2 修复 commit `5d5832`：收敛门控与独立审计

`5d5832a1a fix(dassp): gate ensemble convergence on stationarity and split
residuals` 在 `chgmixing.cpp` 中把：

```cpp
if (sc_gate.get_last_dassp_qres() >= inp.sc_thr)
```

改为：

```cpp
if ((std::getenv("ABA_ENSEMBLE") && !ensemble_certified())
    || sc_gate.get_last_dassp_qres() >= inp.sc_thr)
```

而 `ensemble_certified()` 只有在 `ensemble_scf.inc` 的完整验收通过后才置
true；验收同时要求：

- `drho < 1e-6`、`qres` 和实际 Mi 误差 `<1e-4 μB`；
- 外推前的驻点残差 `||G + A*λ||_w < 1e-6 Ry`；
- 分裂残差 `||Y^+ - D||_w < 1e-6`；
- 电子数误差 `< 1e-9`；
- DMK/DMR 往返误差、DMK 与 DMR 两种磁矩算法差 `< 1e-8`；
- 自旋轴投影修正 `< 1e-9 μB`；
- 独立物理回填 `||D_ref - D||_w < 1e-4`、回填磁矩误差 `<1e-4 μB`。

因此，旧实现/对照中“drho 很小、Mi 合法但物理回填不合法”的假收敛被门控
拦截；`ensemble_certified` 的缺失正是 `5d5832` 修复的直接内容。

### 3.3 为什么还需要自旋轴保持与 Anderson/ABB

新文档的对照实验表明主试验成功依赖几项组合条件：

- **自旋轴保持**（仅对当前无 SOC、反平行共线 Fe₂ fixture）：
  - 自由非共线对照 `free` 中 28_XY 的第二个 Fe y 分量从 `~5e-15` 放大到
    `~9e-8`（第17步）、`~1.4e-5`（第25步），驻点残差不再下降；
  - 轴保持限制 `D,Y,Λ` 的横向旋量块，不截断 `H(D)` 和 KKT 检验；严格复核
    中每次修正量 `<1.7e-13`；
  - 释放（`ENS_RELEASE=4`）后继续普通分裂仍通过，说明固定轴只是抑制
    fixture 上的横向病态放大，不是把所有 KKT 检验隐藏掉。
- **联合 Anderson/DIIS**：关闭 `noaa` 时 28/26 在 240 步未通过；联合外推
  缩短到 112/125 次分裂更新。
- **ABB 步长**：首步 0.01、交替 BB1/BB2，截断在 `[1e-6,0.32]`；
  只改 β/上限的 `paired` 在两例 270 步未过，说明需要整套调度，不是单参数。
- **两个辅助释放复核**：收紧阈值后在 28/27 153 步、26 163 步关闭轴和
  Anderson，继续 4 步普通分裂仍 drho ~`1e-10`、驻点/分裂残差 ~`1e-8`;
  这是短程局部稳定性证据。

### 3.4 对比关键数据

新 ensemble 主试验（`28_XY / 26_XYZ / 27_Z`）：

| 算例 | 分裂更新 | drho | 磁矩误差 μB | 驻点残差 Ry | 分裂残差 | 回填密度差 | 回填磁矩误差 μB |
|---|---:|---:|---:|---:|---:|---:|---:|
| 28_XY | 112 | 8.10e-8 | 5.60e-7 | 9.83e-7 | 3.24e-7 | 3.39e-5 | 1.73e-5 |
| 26_XYZ | 125 | 2.27e-7 | 9.38e-7 | 9.02e-7 | 4.75e-7 | 1.51e-5 | 2.07e-6 |
| 27_Z | 112 | 8.09e-8 | 5.56e-7 | 9.84e-7 | 3.24e-7 | 3.39e-5 | 1.73e-5 |

旧 dense-λ 对照（同机、同输入、scalapack_gvx、165 步延长）：
28/26/27 分别仍在 `1.85e-3 / 6.64e-4 / 1.20e-3` drho 水平；原 100 步
`7.35e-4 / 2.62e-4 / 2.78e-4`。两者关键差别不是单纯“步数更多”，而是
变量/残差/门控结构改变。

## 4. 这份修复解决了什么、没有解决什么

### 已解决/已证明
- 在指定 Fe₂ 单进程、固定几何、无 SOC、Gaussian 展宽模型上，单环
  `(Y, D, Λ)` 分裂+变量占据+联合驻点/分裂门控能实现 `drho~1e-7–1e-8`、
  磁矩误差 `~1e-6–1e-7 μB`，并通过独立物理回填验证；
- 证明冻结初始谱的对照虽然 drho/Mi 看似好，但回填密度差 `~0.695`、
  回填磁矩差 `0.16–0.28 μB`，旧式单一 `drho+Mi` 判据不足；新
  `ensemble_certified` 门控修复了该假收敛路径；
- 验证没有 Anderson/轴保持/正确步长参数时失败，有完整调度时成功；
- 保持默认 dense-λ 路径不变，ensemble 由 `ABA_ENSEMBLE=1` 显式选择。

### 仍未解决/需要注意
1. **fixture 依赖**：自旋轴保持针对当前反平行共线无 SOC Fe₂；真正一般
   非共线目标（自旋不共线/横向扰动）尚未解决，`free` 失败提示横向通道
   可能是物理不稳定/离散化/算法放大，需要专门研究。
2. **验证范围窄**：只有同一 Fe₂ 晶胞的 3 个目标（z/xy/xyz，同一元素/轨道/
   赝势）；不是 3 种材料；未做基组/截断/k 网格/展宽物理精度验证。
3. **工程/物理输出未闭环**：
   - 单进程、固定离子，无 SOC、无 MPI、无 forces/stress/MD；
   - 原生波函数/本征值/费米能/能带打印未全部同步，不能拿旧 band 输出验证；
   - 当前原型在 CWD 写 `ensemble.tsv`/`verify.tsv`/`final_occupation.tsv`，
     用 `std::getenv("ABA_ENSEMBLE")`/`ENS_*` 开关，`ensemble_certified()`
     是进程内静态状态；不适合生产多进程/多步 ionic；
   - `ensemble_scf.inc` 的局部截断/Cholesky/Anderson 正则等仍是工程启发式，
     需单元/异常/边界测试。
4. **未对比我们此前的 outer mixing/DMK Pulay 修复**：两者是不同变量/求解
   结构；需要同一 Linux 构建、同一 ELPA/ScaLAPACK 设置下公平对照，并确认
   与已有 `chgmixing`/joint gate 的兼容性。
5. **MBIS 约束电荷**仍未接入该 ensemble 单环；目前 MBIS 只有 two-level
   + DASSP 诊断和独立原型，需要后续迁移。

## 5. 后续开发与测试计划（建议）

### Phase A：在当前 Linux 仓库复现新修复（1–2天）
1. 构建当前 `dassp`（含新 commit），运行：
   ```
   c++ -std=c++14 -O2 -I source tools/dassp_ensemble_occupation_test.cpp -o /tmp/dassp_occ_test
   /tmp/dassp_occ_test
   python3 tools/dassp_ensemble_fe2.py /tmp/dassp-ensemble-replay
   python3 /tmp/dassp-ensemble-replay/check_results.py
   ```
   （`check_results.py` 需新建目录；确认 30 作业/8 通过/校验和）。
2. 用本机 ELPA 构建实际运行 28/26/27：
   ```
   python3 run.py 28 replay 320 1 .45 .32 ENS_INIT_H=1 ENS_AXIS=1 ENS_ANDERSON=22
   ```
   与文档的 scalapack_gvx 结果对比 drho/驻点/分裂/回填；分别测 OMP=1 和
   genelpa/scalapack_gvx，确认 ELPA 是否影响结果。
3. 与旧 dense-λ（`ABA_ENSEMBLE` 未设置 / `ABA_DASSP_OUTER_MIX=off`）和
   我们已归档的 Pulay 结果做同机对照，记录 OMP/线程/输入指纹。

### Phase B：ensemble 数值/工程加固（1–2周）
1. 将 `ENS_*`/`ABA_ENSEMBLE` 环境实验提升为可审计 INPUT 或集中配置；
   `ensemble_certified` 状态、输出 TSV、异常从 `std::runtime_error` 改为
   可诊断错误/回退；清理 `chgmixing.cpp` 与 `ABA_DASSP_OUTER_MIX=off` 的交互。
2. 增加单元/边界测试：
   - `ensemble::solve_occ`：空/满带、零 k 权重、极小/极大 β/σ、Gaussian/FD
     尾巴、电子数不可达、非有限值；
   - `project`：Gram 近奇异/LICQ 失败、秩揭示/约束合并；
   - Anderson/ABB：奇异 Gram、系数上限回退、历史重启、`ENS_RELEASE`；
   - 与 `ensemble_certified` 联动的假收敛测试（冻结谱/无 KKT/无分裂）。
3. 评估/替换当前 fixture 自旋轴投影：建立横向扰动、非共线目标、非对称晶胞
   测试；区分物理不稳定、离散化误差和算法横向放大；不能把轴投影当一般修复。

### Phase C：物理一致性与输出闭环（2–4周）
1. 统一 D 的能带能/熵/占据/费米能与 `pelec`/`psi`/DMK/DMR/输出通道；
   验证 `eband`、`demet`、`etot`、磁矩、forces/stress 的一致性。
2. 增加独立物理回填检查到回归（不只单帧）：固定 `H(D)` 和恢复 λ，重做
   KS 对角化/Gaussian 占据；检查密度/磁矩/能量差。
3. 测试 DFT+U、不同目标/晶胞/基组/k 网格/展宽、S=noncollinear/SOC；
   记录基组/截断/k 网格物理收敛误差，不能把离散误差当算法误差。
4. MPI/多进程、多步 ionic/几何、restart/out_chg、ELPA vs ScaLAPACK。

### Phase D：与旧路径/外层混合统一评估与集成（2–4周）
1. 建立同一 Linux/线程/求解器的受控基准：dense-λ、dense-λ+Pulay/DMK
   proj、ensemble（with/without axis/Anderson/release）、legacy BFGS；
   同时报告 drho/qres/驻点/分裂/回填/迭代/墙钟/ELPA/diag/ETOT/Mi。
2. 明确算法边界：ensemble 作为单环研究/生产候选；是否将 dense-λ 保持默认
   还是切换由测试决定；保留 env/INPUT 开关与回退。
3. 将 `tools/dassp_ensemble_*`、新测试数据纳入 CI/回归；对 MBIS 约束电荷
   评估移植 ensemble 单环（当前仍是原型+two-level+诊断）。
4. 文档更新：记录每个修复动机、显式旧问题—修复因果、失败对照和适用范围；
   禁止只报成功 drho 而不报驻点/分裂/回填/物理输出。

### 最低验收标准
- offline `check_results.py` 通过且本机重算 8/30 通过（至少 28/26/27 主试验）；
- 独立回填与 DMK/DMR/磁矩/电子数一致性指标全部过阈值；
- ELPA/ScaLAPACK、OMP=1/4、默认 dense-λ 回归不变；
- 非共线/横向扰动测试有明确结论（通过或明确标记算法边界），不能仅靠
  `ENS_AXIS` 的成功；
- 文档明确区分“修复解决了旧密集-λ外层固定点问题”与“仅当前 fixture 成立”。

## 6. DFT+U / FeO 兼容性调试记录

对 LCAO nspin4 FeO+DFT+U 的 ensemble 复现发现最初的
`ensemble: nonfinite spectrum` 并非 DFT+U 哈密顿量本身非有限，而是
`ENS_AXIS` 的自旋轴方向取自 `target_mag_[0]`：FeO 的 atom 0 是 O（未约束，
target=0），`normdir=0` 导致方向归一化产生 NaN，随后谱对角化报 nonfinite。

修复：
- `dassp_loop.cpp` 改为从第一个具有非零 target 向量的原子选择自旋轴方向
  （FeO 选到 Fe atom2 的 z 方向）；
- `ensemble_scf.inc` 增加 `normdir > 1e-12` 守卫，零方向时跳过轴保持而不再
  除零产生 NaN；
- 移除临时 `ENS_DEBUG` 诊断输出。

验证：
- 修复前 FeO+DFT+U LCAO ensemble 在 iter2 立即 abort
  `ensemble: nonfinite spectrum`；
- 修复后同一 FeO+DFT+U LCAO（nspin4、Fe target±2、U=5eV、ecutwfc20、
  gammapoint）不再 abort，运行 80 个 SCF 步并正常写出 DFT+U
  occupation/atomic mag（Fe2/Fe3 ≈ ±2.0）；该输入在 80 步内仍未达到
  ensemble 的完整 KKT/split 判据（q_mi≈3.5e-2、kkt≈5.8e-2、
  split≈1.5e-2），属于该 LCAO FeO+U 输入/参数/线性化全局化问题，需要
  后续单独调参与完整收敛测试；
- 该修复也保留 Fe2 28/26/27 的轴选择语义（第一个非零 target 原子仍为 atom0）。
