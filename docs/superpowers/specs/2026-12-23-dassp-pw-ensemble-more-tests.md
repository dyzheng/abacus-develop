# 2026-12-23: DASSP ensemble PW 支持扩展测试总结

测试环境：Linux CPU，`build_fix_cpu/abacus_basic_para`（commit `5f8b2f7fb`），
`OMP_NUM_THREADS=1`、`OPENBLAS_NUM_THREADS=1`、`kpar=1`；
PW 测试统一设置 `ABA_ENSEMBLE=1 ABA_DASSP_OUTER_MIX=off sc_lambda_strategy=dassp`。

## 1. 单元测试

```bash
c++ -std=c++14 -O2 -I source tools/dassp_ensemble_occupation_test.cpp -o /tmp/dassp_occ_test
/tmp/dassp_occ_test
```

结果：`max |df| 1.221e-15`、`|dN| 9.948e-14`、`|d(demet)| 6.939e-18`、
`|f-F| 5.594e-11`，通过。

## 2. LCAO 回归（确认修改未破坏现有 ensemble）

`28_LCAO_DS_S4_XY` 标准 ecut20 Fe2 输入：

- 结果：`#SCF IS CONVERGED#`，112 split updates，墙钟 54.24 s；
- ETOT `-6777.7010311027 eV`；
- 最终矩 `m_x=+2.00000024/-2.00000056`（y 分量约 `1e-23`）；
- `drho=8.11e-8`、`q_mk=5.64e-7`、`KKT=9.82e-7`、`split=3.24e-7`，
  电子数误差 0，axis 生效（`use_axis=1`）。

## 3. PW nspin4 测试（Fe2, ecut20, 默认 nbands=52）

| 算例 | 目标/约束 | 步数/墙钟 | 最终矩 | drho / q / KKT / split | ETOT/eV | 状态 |
|---|---|---|---:|---|---:|---|
| `15_PW_DS_S4_Z` 原始 `sc 1 1 1` | x/y=0,z=±2 | 198 / 79 s（`scf_nmax=200`） | z `+2.00017/-2.00012` | `5.25e-11 / 1.71e-4 / 4.29e-4 / 6.93e-5` | -6298.3611 | 未通过门控 |
| `15_PW_DS_S4_Z` 原始 `sc 1 1 1` | 继续到 400 步 | 398 / 157 s | z `+2.0000017/-1.9999998` | `7.95e-15 / 1.72e-6 / 8.32e-6 / 6.05e-7` | -6298.3615 | KKT 仍 >1e-6 |
| `16_PW_DS_S4_XY` 原始 | x=±2, y/z=0 | 165 / 70 s timeout | x `+2.00052/-2.00041` | `2.81e-10 / 5.15e-4 / 9.69e-4 / 2.18e-4` | -6298.3603 | 未通过门控 |
| `21_PW_DFTU_DS_S4_Z` + DFT+U U=5 eV | x/y=0,z=±2 | 164 / 70 s timeout | z `+1.999996/-1.999945` | `9.93e-11 / 5.51e-5 / 5.19e-4 / 4.85e-5` | -6289.1378 | 未通过门控；DFT+U  occupations 正常输出 |

说明：旧 PW DeltaSpin 同输入 kpar=1 参考约 `-6369.20 eV`（`15/12` 标准测试
result.ref 约 `-6366.57 eV`）；新 PW 子空间 ensemble ETOT 约 `-6298.36 eV`，
差约 68–71 eV。该差值来自固定 PW 子空间截断，而不是符号/归一化崩溃；同时
`15_PW_DS_S4_Z` 的约束与密度能量在 398 步仍继续缓慢下降，尚未达到默认
`ENS_KKT=1e-6` 门。

## 4. PW nspin2 测试（Fe2, ecut20, 默认 nbands=27）

| 算例 | 目标/约束 | 步数/墙钟 | 最终矩 | drho / q / KKT / split | ETOT/eV | 状态 |
|---|---|---|---:|---|---:|---|
| `12_PW_DS_S2_Z` 原始 | z=±2 | 198 / 44 s | z `+2.0000008/-2.0002995` | `8.37e-6 / 3.00e-4 / 8.89e-3 / 7.62e-3` | -6302.4918 | 到 scf_nmax 未收敛；门控正确 hold |
| `18_PW_DFTU_DS_S2_Z` + DFT+U U=5 eV | z=±2 | 198 / 45 s | z `+2.000251/-1.999857` | `1.34e-4 / 2.51e-4 / 9.03e-3 / 2.53e-3` | -6293.0432 | 到 scf_nmax 未收敛；DFT+U 正常 |

旧 `12_PW_DS_S2_Z` kpar=1 参考约 `-6369.20 eV`；新默认子空间 ETOT 约
`-6302.49 eV`，同样偏合约 66.7 eV。修正后 nspin2 不再提前误报收敛（此前因
门控只检查 nspin4 会错误收敛）。

## 5. `ENS_PW_SUB` 低能平面波补空间扩展测试

| 算例/设置 | 步数/墙钟 | 最终矩 | q / KKT / split | ETOT/eV | 相对旧参考 |
|---|---:|---|---:|---:|---|
| `12_PW_DS_S2_Z`, `ENS_PW_SUB=100` | 74 / 45 s timeout | z `+1.980/-2.018` | `1.95e-2 / 6.18e-2 / 2.28e-2` | -6364.9267 | 改善约 62 eV，仍差 ~4.3 eV |
| `12_PW_DS_S2_Z`, `ENS_PW_SUB=150` | 64 / 60 s timeout | z `+1.915/-1.948` | `8.48e-2 / 2.31e-1 / 1.21e-1` | -6367.8877 | 改善约 65 eV，仍差 ~1.3 eV |
| `15_PW_DS_S4_Z` z-only, `ENS_PW_SUB=150` | 36 / 35 s timeout | z `+1.978/-1.978` | `2.24e-2 / 7.05e-2 / 1.75e-2` | -6360.3030 | 较默认 N52 改善约 62 eV，仍差 ~9 eV |

扩展补空间明显拉近 ETOT，但每步 hPsi 成本上升、残差下降更慢，且回写只保留
`nbands_out` 个轨道导致 `D -> H(D)` 失去严格一致性，因此只能是近似实验模式。

## 6. 分析结论

1. **功能路径打通**：PW nspin4/nspin2、z/xy 约束和 PW+DFT+U 均能进入新
   ensemble，无崩溃/回退；LCAO 28_XY 回归保持收敛且精度不变。
2. **门控正确性**：PW nspin2 已纳入 ensemble 门控，不再提前报告 SCF 收敛。
3. **严格性问题已确认**：当前 PW 路径是固定初始子空间上的单环 ensemble，
   非严格全 PW 空间 ensemble；默认能量偏差大，`ENS_PW_SUB` 可改善但非严格
   完整方案。
4. **收敛性**：PW 默认子空间残差收敛显著慢于 LCAO；`15_PW_DS_S4_Z` 400 步
   KKT 仍 8.3e-6，需要通过全空间/自适应子空间或参数调优解决。

## 7. 下一步

- 将 PW ensemble 改为完整 PW 空间或严格保持 D 一致性的自适应/增广子空间；
- 解决 nspin2 输出 block truncation 与严格 block-collinear D 一致性；
- 对 PW 调 `β/τ/cap/Anderson` 做系统性收敛扫描；
- 在同一 PW 环境重跑旧 BFGS 基准并补齐能量/墙钟/KKT 对照。
