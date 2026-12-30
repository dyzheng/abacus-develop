# 2026-12-30 · 分数占据 DASSP 与 EX-DASSP 的参数、复现和验收

在 `dyzheng/abacus-develop@c293449` 上集成两条可选的矩阵分裂路径。十个固定离子输入各跑两次，分别使用普通 DASSP（下文 DA）和改进版 DASSP（EX-DASSP，下文 EX）。本轮两者均通过 **10/10**。推荐先复现 **e100、#27、#21**，分别检查大网格的慢收敛、部分磁矩约束和 PW+U 延拓。

- [可执行参数表](../../../tools/dassp_profiles.json) 是后续调参的起点。`show` 给出每例的合并配置。这里的“默认”只指实验脚本的推荐值，ABACUS 全局默认保持原样。
- [本轮原生计算结果](dassp-tuned-native.csv) 逐行记录更新数、SCF、能量、物理残差、回填、用时。[早期调参参考](dassp-tuned-reference.csv) 另列原型记录和 e100 严格备选。两表使用不同构建，各自独立统计。
- 适用范围为 CPU 双精度、单 MPI 进程、无 SOC、固定离子 SCF。PW 使用正交的模守恒波函数，LCAO 使用完整原子轨道空间。没有验证多进程、GPU、力、应力或结构优化。默认同步 PW 方法见[团队报告](2026-12-23-dassp-pw-synchronous-step-implementation.md)。

## 1. 复现实验

从仓库根目录执行。使用本分支已编译的 ABACUS，启用 MPI、LCAO、PW、ScaLAPACK，设置 `ABACUS_BIN` 为可执行文件。Python 3.9 以上，只用标准库。脚本需要可创建符号链接的工作目录，应用一个新目录保存每轮结果。

```sh
export ABACUS_BIN="$PWD/build/abacus"
python3 -B tools/test_dassp_profiles.py -v
python3 tools/dassp_profiles.py show da e100
python3 tools/dassp_profiles.py show ex e100
python3 tools/dassp_profiles.py run da e100 --binary "$ABACUS_BIN" --work-dir ../e100-baseline
python3 tools/dassp_profiles.py run ex e100 --binary "$ABACUS_BIN" --work-dir ../e100-baseline
python3 tools/dassp_check.py ../e100-baseline/da_e100 ../e100-baseline/ex_e100
```

完整批次可按下面的顺序运行。分别执行两次 `run`，即使有一次返回非零，也请检查失败作业并运行最后的核验命令。`--csv` 只创建新文件。

```sh
python3 tools/dassp_profiles.py run da all --binary "$ABACUS_BIN" --work-dir ../paired
python3 tools/dassp_profiles.py run ex all --binary "$ABACUS_BIN" --work-dir ../paired
python3 tools/dassp_check.py ../paired/da_* ../paired/ex_* --csv ../paired/results.csv
```

- `prepare` 与 `run` 接收相同的方法和算例名，仅生成输入，无需二进制。每项作业保留 `INPUT`、`STRU`、`KPT`、`env.json`。启动后生成 `out`、`exit`、ABACUS 原生日志和诊断表。`run` 检查基本终止状态，最终结论使用 `dassp_check.py`。
- 输入生成器 [dassp_inputs.py](../../../tools/dassp_inputs.py) 校验仓库 `tests/17_DS_DFTU` 和 `tests/PP_ORB` 的源文件哈希。外部同版本数据可用 `--pp-orb` 指定。源文件更新后先审查差异，再决定是否更新哈希。自备输入可用 `--cases-dir`，需自行确保物理设置一致。
- PW 固定 `pw_seed=1`、`kpar=1`，LCAO 指定 `scalapack_gvx`。e100 从 #27 派生，`ecutwfc=100` Ry、`mixing_beta=0.2`。这里的 `mixing_beta` 与分裂罚因子 `ABA_DASSP_BETA` 是两个量。
- #50 是约束 FeO+U 变体。采用 #33 的非共线 +U 输入和 #50 的 O 在前结构、Γ 网格。Fe 3d 的 U 为 5 eV，两个 Fe 以 ±(√12, 0, 2) μB 起步，只约束 z 分量。改变横向初猜可能进入其他磁态。结果不能外推到原始未约束 #50 或所有轴向初猜。

## 2. 先固定配置，再比较方法

`sc_lambda_strategy=dassp`、`ABA_ENSEMBLE=1`、`ABA_DASSP_OUTER_MIX=off` 同时启用。分裂步已经给出下一次构造 H 的密度，再做 Broyden 混合会破坏对应关系。未启用这些配置时保留上游求解器选择。部分旧开关只检查环境变量是否存在，关闭时应取消设置。脚本清理继承的 `ABA_DASSP_*`、`ENS_*` 和 `EX_*` 后再加载配置。

| 方法与体系 | β | τ | ABB 上界 | Anderson 深度 / 起始计数 | SCF 上限 |
|---|---:|---:|---:|---:|---:|
| DA · #12/15/16 PW | 4 | 0.2 | 0.18 | 48 / 2 | 600 |
| DA · #18/21 PW+U | 4 | 0.2 | 0.18 | 48 / 2 | 1100 |
| DA · #26/27/28 LCAO | 1 | 0.45 | 0.32 | 22 / 2 | 482 |
| DA · e100 LCAO | 1 | 0.45 | 0.32 | 22 / 3 | 1300 |
| DA · #50 FeO+U | 4 | 0.2 | 0.18 | 48 / 1 | 672 |
| EX · #12/15/16 PW | 0.7 | — | 1.41 | 32 / 1 | 322 |
| EX · #18/21 PW+U | 0.7 | — | 1.41 | 32 / 1 | 322 |
| EX · #26/27/28/e100 LCAO | 1 | — | 0.80 | 16 / 2 | 182 |
| EX · #50 FeO+U | 2 | — | 0.32 | 48 / 1 | 252 |
| DA · e100 严格备选 | 2 | 0.8 | 0.18 | 48 / 3 | 1500 |

`ENS_START` 使用从零起算的内部更新计数。上限是总 SCF 预算，含初始化、EX 物理复核和写回，达到预算仍须判失败。可用 `--scf-nmax` 改为统一预算。EX 不使用对偶步长 τ，配置中的兼容字段不参与 EX 更新。

### 公式与参数作用

共同的谱近端步对 $Y+\Lambda/\beta$ 对角化，对所有 k 点联合求解分数占据和共享化学势。物理态 $D$ 满足 $0\le f_i\le 1$ 和加权电子数。$Y$ 在磁矩仿射约束面内，$\Pi_T$ 表示向该约束切空间的投影。

- DA（`ENS_EX=0`）以 `ENS_INIT_H=1` 初始化，对 $G=\Pi_T[H(D)+\Lambda+\beta(Y-D)]$ 做 $Y^+=Y-\eta G$，再做 $\Lambda^+=\Lambda+\tau\beta(Y^+-D)$。Anderson 联合外推两个变量。推荐配置开启 `ENS_VERIFY=1`，保留未开启时的上游诊断行为。
- 改进版 DASSP（EX-DASSP，`ENS_EX=5`）使用谱步给出的 $D^+$，按 $\beta\Pi_T(Y-D^+)$ 更新 $Y$。若约束相关或占据简并使 Gram 矩阵奇异，程序会报错。此时需检查 `EXfield.tsv` 和约束的可辨识性。
- EX 的 $Y$ 可暂时有带符号的谱，它只用于构造试探势。接近收敛时将物理 $D$ 送回 ABACUS，使用新构造的 $H(D)$ 重新估计场和物理残差。失败的复核不计作一次算法更新。中间试探能量不能作为最终能量。
- `ENS_CAP` 限制 ABB 步长。β 还改变谱近端响应和 Anderson 中 $G/\beta$ 的权重。保持 β×cap 不变并不能保持完整迭代。`EX_RS` 只加权 Anderson 的分裂残差项，Fe₂ 取 0.01，FeO 取 1。`ENS_REG` 通常为 1e−9，EX 的 PW+U 与 Fe₂ LCAO 取 1e−6。验收使用原始残差。
- PW 每次通过原生 Hψ 计算带外残差，按占据缩放后移动轨道并做极分解正交化。`ENS_OCCWT=1`。DA 的 `ENS_ROT=0.07`、`EX_KE=0`、`ENS_SAT=0.03`。EX 为 0.49、2、0.03，PW+U 将饱和参数换成 0.00025。预条件仅用于计算方向。#15、16、21 先对齐自旋，再清理历史并放开，至少五步无轴约束后验收。
- PW+U 的 `ENS_HOLD / ENS_URAMP / ENS_CLEAR` 在 DA 为 100 / 50 / 50，在 EX 为 12 / 12 / 12。先暂缓 U，再以目标值的 1/5 分五级增加。EX 到达完整 U 的阶段后用 `EX_AAFULL=0` 停止周期清空。普通 PW 的 DA 每 70 步重启历史，EX 不周期重启。FeO 直接使用完整 U。
- Fe₂ LCAO 默认保持与初猜一致的自旋轴，这是对所选解支的限制。e100 的 `--strict` 备选在达到更小残差后清空历史、解除自旋轴，再走四步。此前记录为 410 步，回填密度差 7.51e−8。严格备选未计入本轮十例统计。

## 3. 验收与实测

基于 c293449 的本地 macOS arm64 增量编译，复用既有平台兼容构建与未改动目标文件。重编依赖新自旋约束头的对象及改动文件。每个作业一个 MPI 进程、单线程，多个作业并发。两轮都用原生 PW 算子和原生 LCAO 网格。第二轮增加最终费米能同步和输入检查后重新运行全部 20 项，结果见下表。每格写作 **更新次数 / 实际 SCF**，能差为 EX 减 DA。

| 输入 | DA | EX | ΔE (μeV) |
|---|---:|---:|---:|
| #12 PW 共线 | 159 / 161 | 75 / 78 | +0.616 |
| #15 PW 非共线 Z | 201 / 203 | 83 / 86 | +0.105 |
| #16 PW 非共线 X | 226 / 228 | 95 / 98 | −0.031 |
| #18 PW+U 共线 | 431 / 433 | 110 / 116 | −0.072 |
| #21 PW+U 非共线 | 469 / 471 | 137 / 140 | −0.084 |
| #26 LCAO XYZ | 125 / 127 | 95 / 99 | +1.146 |
| #27 LCAO Z | 112 / 114 | 81 / 86 | +0.270 |
| #28 LCAO XY | 112 / 114 | 81 / 86 | +0.341 |
| e100 LCAO Z | 114 / 116 | 88 / 93 | +0.233 |
| #50 FeO+U 倾斜初猜 | 122 / 124 | 54 / 60 | +0.007 |
| 合计 | **2071 / 2091** | **899 / 942** | |

EX 合计少用 56.6% 的更新和 54.9% 的 SCF。第二轮进程 CPU 合计 2146.11 与 1332.99 秒，DA/EX 为 1.61。两种方案分别调参，PW 轨道步、U 延拓和历史也不同。并发与单机后端影响计时，无法据此单独归因于某一项改动，也不能据此宣称优于上游同步 PW 或 DeltaSpin。

### 检查哪些数据

| 验收量 | 门槛 | 本轮 20 项最大值 |
|---|---:|---:|
| 物理 drho | 1e−6 | 4.08e−7 |
| 物理 KKT | 1e−6 | 9.90e−7 |
| split | 1e−6 | 9.73e−7 |
| 磁矩最大误差 (μB) | 1e−4 | 2.45e−6 |
| 独立回填密度差 | 1e−4 | 4.10e−5 |
| 独立回填磁矩误差 (μB) | 1e−4 | 1.73e−5 |
| PW 原始占据轨道残差 | 1e−6 | 8.81e−7 |

DA 取 `ensemble.tsv` 的物理更新行，EX 取 `EXaudit.tsv` 的最后通过行。EX 更新表中的 `kkt` 是试探梯度范数。`verify.tsv` 在当前物理约束场下重新对角化、求费米能和回填，第四、五列为密度与磁矩误差，无需重复内层搜索。还需核对 `final_occupation.tsv`、原生磁矩、末次费米能和电子数。PW 增查 `external.tsv`、`native.tsv`，+U 检查最终 U=5 eV。不能用最后一次原样写回的微小 drho 代替物理帧的收敛性。

### 回归与问题记录

- 7 项 Python 离线测试通过。`c++ -std=c++14 -O2 -I source tools/dassp_ensemble_occupation_test.cpp -o /tmp/dassp_occ_test && /tmp/dassp_occ_test` 通过，最大占据差 1.332e−15，电子数差 9.948e−14。未设置 ensemble 开关的 #12 仍走同步 PW，16 次 SCF 收敛，能量 −6369.199479241768 eV。
- 第一轮发现 LCAO 日志沿用初始费米能。修正后 #27 EX 最终 0.8423740003 Ry 与回填一致。第二轮全部通过最终费米能检查。此前 e100 原型的 171 / 85 次更新与本轮 114 / 88 次不同。构建、网格求积实现、浮点路径和历史相关，尚未逐项隔离差异。以物理残差和解支为准，不将特定迭代数写成硬断言。

## 4. 给下一轮调参的起点

1. 先复现基线，保存提交、硬件、线程、`env.json`、输入、步数与核验 CSV。渲染单例用 `show`。重复运行换新工作目录，统一预算时同时报告提前停止与失败比例。
2. e100 优先分开改变 β、τ 和 cap。上游[固定 β=4、τ=0.2 的对照](2026-12-23-dassp-lcao-ecut100-1000steps.md)中，cap=0.15 在 998 次仍失败，0.5 / 0.6 分别在 192 / 191 次通过，0.8 在该轮限时内未通过。该对照是选择扫描区间的依据。下面的脚本沿用本分支的初始化和独立验收，不承诺逐步复刻上游轨迹。
3. 若 η 长期贴住上界，KKT、split、drho 同步缓慢下降，先比较 cap。若反弹或震荡，检查 U 阶段和 Anderson 重启。固定 β 后再单独改变历史长度、正则和轨道步。要归因到 EX，先对齐可共享参数、初猜和预算，再比较物理验收成本。
4. 保留失败记录。把能量接近但回填不通过、磁矩达标但电荷未收敛、约束场 Gram 退化、不同磁态分别报告。下一轮应增加多初值、无轴辅助、串行重复计时和独立的力验证。

```sh
for cap in 0.15 0.50 0.60 0.80
do
  python3 tools/dassp_profiles.py run da e100 --binary "$ABACUS_BIN" \
    --work-dir "../cap-$cap" --scf-nmax 1000 \
    --set ABA_DASSP_BETA=4 --set ABA_DASSP_TAU=0.2 --set ENS_CAP="$cap"
done
python3 tools/dassp_check.py ../cap-*/da_e100 --csv ../cap-study.csv
python3 tools/dassp_profiles.py run da e100 --strict --binary "$ABACUS_BIN" --work-dir ../axis-release
python3 tools/dassp_check.py ../axis-release/da_e100_strict
```
