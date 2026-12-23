# 2026-12-23: 新 ensemble 的 PW 基组支持实现与测试

## 目标
让 `ABA_ENSEMBLE=1` 在 `basis_type=pw` 下真正进入新 ensemble 单环路径，
而不是因为 LCAO 专用入口/缺少 `dm_`、`ParaV` 而回退或崩溃；覆盖 nspin=4
（npol=2）与 nspin=2（npol=1）PW 路径，并接入联合收敛门。

## 实现内容

### 1. PW 入口
- `source/source_pw/module_pwdft/deltaspin_pw.cpp`
  - 在 `ABA_ENSEMBLE` 且 `sc_lambda_strategy=dassp` 时，跳过旧 BFGS/linear_scan
    路径，调用 `SpinConstrain<std::complex<double>>::run_dassp_pw_inner(iter)`；
  - 首次 SCF（iter=0）仍先跑普通 KS 求解，从 iter>=1 起进入 ensemble 单环。
- `source/source_lcao/module_deltaspin/spin_constrain.h`
  - 声明 `run_dassp_pw_inner(int outer_step)`。

### 2. PW 子空间 ensemble（`dassp_loop.cpp`）
- 以 `OnsiteProjector` 的 `becp(nbands,nkb,npol)` 构造约束算符：
  - H_sub 由 `DiagIterAssist::cal_hs_subspace` 在固定 PW 子空间基上得到；
  - W_a = becp^H sigma_a(atom) becp 复用 `calculate_delta_hcc` 约定；
  - Y/D 为同一子空间中的无权重密度矩阵，k 权重通过 wks 传入 ensemble；
  - 维护固定的内部子空间基 `fixed_psi` 和跨外层持久化的 `Dfixed`，避免每次
    物理 psi 旋转改变 ensemble 状态所在的基底；
  - 物理 psi/wg 由 `D` 的谱分解回写（nspin4 取 nbands 个最大占据轨道，
    nspin2 对 spin-up/down 两个块分别做），随后调用 `psiToRho` 更新电荷。
- nspin4：单自旋子空间直接使用 ensemble；nspin2：把同一 k 的 spin-up/down
  两个 k 通道拼成 block-diagonal 自旋子空间，W_z 对角块由
  `calculate_delta_hcc` 的 spin_sign 自然给出 ±P。
- `chgmixing.cpp` 的 ensemble 收敛门扩展到 PW nspin2/nspin4（不再只限
  nspin=4），确保残差未通过时不误报 SCF converged。
- 增加了 `ENS_PW_SUB=<N>` 可选内部低能平面波补空间扩展：在当前 KS 轨道后
  按 `gk2` 从低到高正交补入平面波，以缓解纯 KS 截断子空间的能量误差。

## 测试结果（Linux，CPU，OMP=1）

### nspin4 PW Fe2（`15_PW_DS_S4_Z` 结构，z-only ±2，默认 nbands=52）
- 不再回退到 BFGS，不再出现 `nonfinite spectrum` / `singular Gram`；
- 运行约 145 个 ensemble 外层（60 s timeout 内）：
  - 约束磁矩达到约 `+2.0000005 / -2.0000023`；
  - `drho≈2e-14`、`q_mk≈2.3e-6`、`split≈1.6e-6`、`KKT≈7.5e-6`；
  - 尚未满足默认 `ENS_KKT=1e-6` 的最终 KKT 门（故门控继续 hold）。
- 已知问题：固定初始 KS 子空间截断使 ETOT 约 `-6298 eV`，与旧 PW DeltaSpin
  参考约 `-6369 eV` 存在显著差异（子空间基限制，非 PW 算符符号/归一化错误）。

### nspin2 PW Fe2（`12_PW_DS_S2_Z`，target ±2）
- 不再在 `project` 中崩溃；成对 spin 通道、总电子数 `nelec_eff=32` 正常；
- 默认 nbands=27 运行 198 外层：`drho≈6e-8`、`q_mi≈3.3e-3`，
  `KKT≈2.3e-2`，尚未通过门控；ETOT 约 `-6302 eV`（同样受固定子空间截断影响）。
- 加入 `ENS_PW_SUB=100` 后 ETOT 改善到约 `-6364.9 eV`；
  `ENS_PW_SUB=150` 到约 `-6367.9 eV`，接近旧参考 `-6369.2 eV`，但残差收敛
  仍较慢，需要继续调参/解决子空间与输出 nbands 截断的一致性问题。

## 分析
- PW 路径已打通：nspin4/nspin2 都能进入新 ensemble、构造约束算符、更新
  psi/wg/rho，并受联合收敛门控制。
- 当前核心精度瓶颈是 **固定 PW 子空间近似**：LCAO 的 ensemble 在完整原子轨道
  空间工作，而 PW 默认 nbands 只给 52/27 个自旋/空间轨道基；目标磁矩虽可
  在子空间达到，但约束密度的能量与旧的全 PW DeltaSpin 不同。`ENS_PW_SUB`
  的低能平面波扩展能显著拉近能量，但增加每步 hPsi 成本，且仍非完整 PW 空间。

## 下一步
1. 将 PW ensemble 改为全 PW 空间或自适应/增广子空间（保持 Y/l 状态随基变换），
   或对 d=Y+Λ/β 做矩阵无关迭代求解；
2. 处理输出 nbands 截断与内部扩展子空间密度的一致性（电子数/drho/KKT）；
3. 调 `β/τ/cap/Anderson` 以改善 PW 子空间残差收敛速度；
4. 用 `15_PW_DS_S4_Z` / `12_PW_DS_S2_Z` / `16_PW_DS_S4_XY` 回归并对比旧 BFGS
   的 ETOT、磁矩、墙钟，确认 nspin2/nspin4 门控均正常工作。
