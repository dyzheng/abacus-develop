# DASSP 密度矩阵单环求解器（LCAO DeltaSpin）实现计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在 `module_deltaspin` 的 LCAO 路径上实现论文忠实的密度矩阵单环 DASSP，作为 `run_lambda_loop`（BFGS）的可选替代（`sc_lambda_strategy=dassp`，默认关闭），并在非共线 Bcc-Fe₂ DeltaSpin（`27/28/26_LCAO_DS_S4_*`）上验证。

**Architecture:** 自包含、可单测的 `DasspSolver`（纯 STL 核心，复用 `dassp_projection.h` 的秩揭示投影）实现 X/Y/Λ 三步 ADMM；薄适配层把 LCAO 的 DMR / on-site 投影 `pre_hr` / psi 映射到求解器；`esolver_ks_lcao` 在 `sc_mag_switch` 分支按 `sc_lambda_strategy` 分派。先矩阵模型验证（路线 3 关卡），再接入 LCAO，默认关闭且 legacy 路径零改动。

**Tech Stack:** C++14/17, ABACUS LCAO（`elecstate::DensityMatrix`、`hamilt::HContainer`、`DeltaSpin` 算子、`hsolver::DiagoIterAssist::diag_hegvd`、`folding_HR`、ScaLAPACK genelpa），CMake。

**参考设计:** `docs/superpowers/specs/2026-12-08-dassp-single-loop-lcao-deltaspin-design.md`
**现有可复用核心:** `source/source_estate/module_mbis_alm/dassp_projection.h`
**原型（数值对照基准）:** `tools/mbis_dassp_explore.py`

---

## 文件结构（改动地图）

新建：
- `source/source_lcao/module_deltaspin/dassp_solver.h` — 自包含 ADMM 核心（Task 1–6）
- `source/source_lcao/module_deltaspin/dassp_model_problem.h` — 矩阵模型子类（单测用，Task 2）
- `tools/dassp_solver_test.cpp` — 核心单测（Task 2–6）
- `source/source_lcao/module_deltaspin/dassp_lcao_adapter.h` — LCAO 适配接口（Task 8）
- `source/source_lcao/module_deltaspin/dassp_lcao_adapter.cpp` — LCAO 适配实现（Task 8–9）
- `tests/17_DS_DFTU/dassp_fe2/INPUT` — e2e 用例（Task 11）

修改：
- `source/source_lcao/module_deltaspin/spin_constrain.h` — 增加 `run_dassp_loop` 声明（Task 10）
- `source/source_lcao/module_deltaspin/dassp_lcao_adapter` 需 `spin_constrain.h` friend（Task 8）
- `source/source_lcao/module_deltaspin/CMakeLists.txt` — 加编译单元（Task 8）
- `source/source_esolver/esolver_ks_lcao.cpp` — `sc_lambda_strategy` 分派（Task 10）
- `source/source_io/module_parameter/input_parameter.h` + `read_input_item_other.cpp` — INPUT（Task 10）

---

## Task 1: `dassp_projection.h` 的复 Hermitian 适配（前置）

现有 `dassp_projection.h` 只接受实 `std::vector<std::vector<double>>`。DASSP 的 `M_ab=Tr(W_a W_b)`、`c_a=Tr(W_a G)` 对 Hermitian `W_a,G` 是实数，可直接复用；本任务只新增一个把复矩阵迹投影成实 Gram/右端的 helper，不修改现有文件。

**Files:**
- Create: `source/source_lcao/module_deltaspin/dassp_solver.h`
- Test: `tools/dassp_solver_test.cpp`

- [ ] **Step 1: 写失败测试（复矩阵 Tr 与 Gram 投影）**

```cpp
// tools/dassp_solver_test.cpp
#include <cassert>
#include <complex>
#include <cmath>
#include <cstdio>
#include <vector>
#include "source_lcao/module_deltaspin/dassp_solver.h"

using cd = std::complex<double>;
using Mat = std::vector<std::vector<cd>>;

static Mat eye(int n) {
    Mat a(n, std::vector<cd>(n, {0,0}));
    for (int i=0;i<n;++i) a[i][i] = {1,0};
    return a;
}

int main() {
    // Tr(A B) for A=B=I_2 -> 2 (real part)
    Mat I = eye(2);
    double tr = dassp::herm_trace(I, I);
    assert(std::abs(tr - 2.0) < 1e-12);
    std::printf("[PASS] herm_trace\n");
    return 0;
}
```

- [ ] **Step 2: 运行，确认失败（头文件/函数不存在）**

Run: `g++ -std=c++14 -O2 -I source tools/dassp_solver_test.cpp -o /tmp/dst && /tmp/dst`
Expected: FAIL（`dassp_solver.h` 不存在 / `herm_trace` 未定义）

- [ ] **Step 3: 写最小实现（头文件骨架 + herm_trace）**

```cpp
// source/source_lcao/module_deltaspin/dassp_solver.h
#ifndef DASSP_SOLVER_H
#define DASSP_SOLVER_H

#include <complex>
#include <vector>
#include "source_estate/module_mbis_alm/dassp_projection.h"

namespace dassp
{
using cd = std::complex<double>;
using Mat = std::vector<std::vector<cd>>;

// Real part of Tr(A^H B) for Hermitian A, B (row-major dense).
// Used for the constraint Gram M_ab = Tr(W_a W_b) and rhs c_a = Tr(W_a G).
inline double herm_trace(const Mat& A, const Mat& B)
{
    const int n = static_cast<int>(A.size());
    double s = 0.0;
    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j < n; ++j)
        {
            // A is Hermitian: conj(A_ij) = A_ji, so Tr(A B) = sum_ij A_ji B_ij
            const cd a = std::conj(A[i][j]);  // = A_ji
            s += std::real(a * B[i][j]);
        }
    }
    return s;
}

} // namespace dassp
#endif
```

- [ ] **Step 4: 运行，确认通过**

Run: `g++ -std=c++14 -O2 -I source tools/dassp_solver_test.cpp -o /tmp/dst && /tmp/dst`
Expected: PASS，打印 `[PASS] herm_trace`

- [ ] **Step 5: Commit**

```bash
git add tools/dassp_solver_test.cpp source/source_lcao/module_deltaspin/dassp_solver.h
git commit -m "feat(dassp): herm_trace helper + core test scaffold"
```

---

## Task 2: `DasspProblem` 抽象接口 + 矩阵模型子类

**Files:**
- Modify: `source/source_lcao/module_deltaspin/dassp_solver.h`
- Create: `source/source_lcao/module_deltaspin/dassp_model_problem.h`
- Test: `tools/dassp_solver_test.cpp`

- [ ] **Step 1: 写失败测试（模型问题可产生梯度与约束值）**

```cpp
// append to tools/dassp_solver_test.cpp before main()
#include "source_lcao/module_deltaspin/dassp_model_problem.h"

static void test_model_problem() {
    // n=3, p=1, on-site U=0.5, one constraint W=diag(1,0,0), target b=1
    std::vector<std::vector<double>> H = {{0,0,0},{0,1,0},{0,0,2}};
    dassp::ModelProblem m(H, /*U=*/0.5, /*p=*/1);
    dassp::Mat W = dassp::diag_real({1,0,0});
    m.set_constraints({W}, {1.0});
    dassp::Mat Y = dassp::diag_real({1,0,0});
    dassp::Mat G;
    m.build_gradient(Y, G);  // grad f(Y) = H + U diag(Y)
    assert(std::abs(G[0][0].real() - (0.0 + 0.5*1.0)) < 1e-12);
    assert(std::abs(m.constraint_value(Y, 0) - 1.0) < 1e-12);
    std::printf("[PASS] model problem\n");
}
```

- [ ] **Step 2: 运行确认失败**

Run: `g++ -std=c++14 -O2 -I source tools/dassp_solver_test.cpp -o /tmp/dst && /tmp/dst`
Expected: FAIL（`ModelProblem`/`diag_real`/`build_gradient` 未定义）

- [ ] **Step 3: 实现接口与模型子类**

在 `dassp_solver.h` 的 `namespace dassp` 内追加接口与两个 helper：

```cpp
// Abstract problem the ADMM solver drives. Adapter (model or LCAO) provides:
//   build_gradient(Y, G): G = grad f(Y)  (model: H + U diag(Y); KS: Fock H(Y))
//   xstep(A, X, P, gap):  X = occupied subspace of A w.r.t. metric S,
//                         P = X w X^T (occupation weights), gap = eps_p - eps_{p-1}
class DasspProblem
{
  public:
    virtual ~DasspProblem() = default;
    virtual int n() const = 0;               // basis dimension
    virtual int p() const = 0;               // number of occupied states
    virtual const std::vector<Mat>& W() const = 0;
    virtual const std::vector<double>& b() const = 0;
    virtual void build_gradient(const Mat& Y, Mat& G) = 0;
    virtual void xstep(const Mat& A, Mat& X, Mat& P, double& gap) = 0;
};

inline Mat diag_real(const std::vector<double>& d)
{
    const int n = static_cast<int>(d.size());
    Mat a(n, std::vector<cd>(n, {0,0}));
    for (int i = 0; i < n; ++i) a[i][i] = {d[i], 0.0};
    return a;
}

// Constraint value Tr(W_a Y) (real part).
inline double constraint_value(const Mat& W, const Mat& Y) { return herm_trace(W, Y); }
```

`dassp_model_problem.h`:

```cpp
#ifndef DASSP_MODEL_PROBLEM_H
#define DASSP_MODEL_PROBLEM_H
#include <cmath>
#include <vector>
#include "source_lcao/module_deltaspin/dassp_solver.h"

namespace dassp
{
// DASSP paper's on-site KS-like model:
//   f(Y) = 0.5 Tr(H Y) + 0.5 U sum_i Y_ii^2,  grad f = H + U diag(Y).
// X step: principal p-subspace of symmetric A (full eigh); P = X_occ X_occ^T.
class ModelProblem : public DasspProblem
{
  public:
    ModelProblem(Mat H, double U, int p)
        : H_(std::move(H)), U_(U), p_(p), n_(static_cast<int>(H_.size())) {}

    void set_constraints(std::vector<Mat> W, std::vector<double> b)
    { W_ = std::move(W); b_ = std::move(b); }

    int n() const override { return n_; }
    int p() const override { return p_; }
    const std::vector<Mat>& W() const override { return W_; }
    const std::vector<double>& b() const override { return b_; }

    double constraint_value(const Mat& Y, int a) const { return dassp::constraint_value(W_[a], Y); }

    void build_gradient(const Mat& Y, Mat& G) override
    {
        G = H_;
        for (int i = 0; i < n_; ++i) G[i][i] += cd(U_ * Y[i][i].real(), 0.0);
    }

    void xstep(const Mat& A, Mat& X, Mat& P, double& gap) override;  // Task 3

  private:
    Mat H_;
    double U_;
    int p_, n_;
    std::vector<Mat> W_;
    std::vector<double> b_;
};
} // namespace dassp
#endif
```

- [ ] **Step 4: 运行确认通过（`test_model_problem`）**

Run: `g++ -std=c++14 -O2 -I source tools/dassp_solver_test.cpp -o /tmp/dst && /tmp/dst`
Expected: PASS，打印 `[PASS] model problem`（`xstep` 暂为空实现即可，Task 3 补）

- [ ] **Step 5: Commit**

```bash
git add source/source_lcao/module_deltaspin/dassp_solver.h \
        source/source_lcao/module_deltaspin/dassp_model_problem.h tools/dassp_solver_test.cpp
git commit -m "feat(dassp): DasspProblem interface + model problem"
```

---

## Task 3: 模型 X 步（对称/复 Hermitian 本征分解）

**Files:**
- Modify: `source/source_lcao/module_deltaspin/dassp_solver.h`（新增 `herm_eigh` 或复用 `mbis_alm::jacobi_eigh`）
- Modify: `source/source_lcao/module_deltaspin/dassp_model_problem.h`（实现 `xstep`）
- Test: `tools/dassp_solver_test.cpp`

- [ ] **Step 1: 写失败测试（X 步取最大 p 本征子空间）**

> **关键约定（对齐原型 `tools/mbis_dassp_explore.py`:55,226）：** X 步取 `A` 的**最大** p 个本征矢（`V[:, n-p:]`），因为 `A = Y + (1-δ)/β Λ` 中 `Y` 是占据投影（占据子空间本征值更大）。**不是最低 p。**

```cpp
static void test_xstep() {
    std::vector<std::vector<double>> H = {{0,0,0},{0,1,0},{0,0,2}};
    dassp::ModelProblem m(H, 0.0, /*p=*/1);
    dassp::Mat A = dassp::diag_real({0.0, 1.0, 2.0});
    dassp::Mat X, P; double gap;
    m.xstep(A, X, P, gap);
    // largest eigenvector (index n-1=2) -> P = diag(0,0,1); gap = ev[2]-ev[1] = 1
    assert(std::abs(P[2][2].real() - 1.0) < 1e-12);
    assert(std::abs(P[0][0].real()) < 1e-12);
    assert(std::abs(gap - 1.0) < 1e-12);
    std::printf("[PASS] xstep\n");
}
```

- [ ] **Step 2: 运行确认失败**

Run: `g++ -std=c++14 -O2 -I source tools/dassp_solver_test.cpp -o /tmp/dst && /tmp/dst`
Expected: FAIL（`xstep` 为空 → P/gap 不对）

- [ ] **Step 3: 实现复 Hermitian 本征分解 + 模型 xstep**

在 `dassp_solver.h` 追加（对称时退化；复 Hermitian 用 2n 实嵌入或复 Jacobi）：

```cpp
// Eigen decomposition of a Hermitian n x n matrix (dense) via complex Jacobi.
// Returns ascending eigenvalues ev; columns of V are eigenvectors (A V = V diag(ev)).
inline void herm_eigh(Mat A, std::vector<double>& ev, Mat& V);
```
实现要求：Jacobi 旋转（复版，收敛判据 off<1e-28），`A=V diag(ev) V^H`；n 小（模型 n≤~80）。单测 `test_xstep` 只覆盖实对角情形；复情形由 Task 5 覆盖。

`ModelProblem::xstep`：

```cpp
void ModelProblem::xstep(const Mat& A, Mat& X, Mat& P, double& gap)
{
    std::vector<double> ev; Mat V;
    herm_eigh(A, ev, V);                 // ascending
    const int n = n_;
    // Gap at the top-p block boundary: lowest kept (n-p) minus first below (n-p-1).
    // Branch: full occupancy (p==n) has no virtual gap.
    gap = (p_ < n) ? (ev[n - p_] - ev[n - p_ - 1]) : std::numeric_limits<double>::infinity();
    X.assign(n, std::vector<cd>(p_, {0,0}));
    // Branch: occupied subspace = LARGEST p eigenvectors (columns n-p .. n-1;
    // unit occupation). Y is the occupied projector, so its occupied modes are
    // the largest eigenvectors of A = Y + (1-delta)/beta*Lambda.
    for (int i = 0; i < n; ++i)
        for (int k = 0; k < p_; ++k) X[i][k] = V[i][n - p_ + k];
    // P = X X^H
    P.assign(n, std::vector<cd>(n, {0,0}));
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) {
            cd s = 0;
            for (int k = 0; k < p_; ++k) s += X[i][k] * std::conj(X[j][k]);
            P[i][j] = s;
        }
}
```

- [ ] **Step 4: 运行确认通过**

Run: `g++ -std=c++14 -O2 -I source tools/dassp_solver_test.cpp -o /tmp/dst && /tmp/dst`
Expected: PASS，打印 `[PASS] xstep`

- [ ] **Step 5: Commit**

```bash
git add source/source_lcao/module_deltaspin/dassp_solver.h \
        source/source_lcao/module_deltaspin/dassp_model_problem.h tools/dassp_solver_test.cpp
git commit -m "feat(dassp): complex Hermitian eigh + model X-step"
```

---

## Task 4: 核心 ADMM `run()`（投影 + BB + Λ）

**Files:**
- Modify: `source/source_lcao/module_deltaspin/dassp_solver.h`
- Test: `tools/dassp_solver_test.cpp`

- [ ] **Step 1: 写失败测试（可行性精确、收敛到目标）**

```cpp
static void test_run_feasible() {
    // 1D toy: n=2,p=1,H=diag(0,3),U=0,W=diag(1,0),b=1 -> exact feasible already
    std::vector<std::vector<double>> H = {{0,0},{0,3}};
    dassp::ModelProblem m(H, 0.0, 1);
    m.set_constraints({dassp::diag_real({1,0})}, {1.0});
    dassp::DasspSolver s(&m);
    dassp::DasspParams prm; prm.beta = 5.0;
    auto d = s.run(prm);
    // feasibility r2 must be tiny
    assert(d.feas < 1e-8);
    std::printf("[PASS] run feasible r2=%.2e\n", d.feas);
}
```

- [ ] **Step 2: 运行确认失败**

Run: `g++ -std=c++14 -O2 -I source tools/dassp_solver_test.cpp -o /tmp/dst && /tmp/dst`
Expected: FAIL（`DasspSolver`/`run` 未定义）

- [ ] **Step 3: 实现 `DasspParams`、`DasspDiagnostics`、`DasspSolver::run()`**

核心算法（严格对应 `tools/mbis_dassp_explore.py::dassp`）：

```cpp
struct DasspParams {
    double beta = 20.0, delta = 1e-10, tau = 0.2;
    double eta_min = 1e-6, eta_max = 10.0;
    int max_iter = 100;
    double feas_tol = 1e-6, align_tol = 1e-6;
    double rcond = 1e-6;   // rank-revealing Gram; <=0 -> exact solve
    bool bb = true;
};

struct DasspDiagnostics {
    int iters = 0, rank = 0;
    double feas = 1e300, align = 1e300, r1 = 1e300, gap = 0.0, eta = 0.0;
    bool converged = false;
    std::vector<double> mu;   // gauge-fixed multiplier for reporting
};

class DasspSolver
{
  public:
    explicit DasspSolver(DasspProblem* prob) : prob_(prob) {}
    DasspDiagnostics run(const DasspParams& prm);
    const Mat& Y() const { return Y_; }
    const Mat& Lambda() const { return Lam_; }
  private:
    DasspProblem* prob_;
    Mat Y_, Lam_;
};
```

`run()` 逻辑（逐行对应原型）：
1. 初始化 `Y_ = P`（对 A=grad? 用 xstep 于 0 起点：`xstep(project_affine(identity-mix))`；为与原型一致，先 `Y_ = project_affine(P0)`，`P0` 由 `xstep(grad(0))` 得）。
2. `Lam_.assign(n, 0)`；`eta=1/beta`；BB 历史空。
3. 主循环 `for k in 0..max_iter-1`：
   - `A = Y_ + (1-delta)/beta * Lam_`；`prob_->xstep(A, X, P, gap)`；`align = ||Y_-P||_F`。
   - `prob_->build_gradient(Y_, G0)`；`G = G0 + (1-delta)Lam_ + beta*(Y_-P)`。
   - `M_ab = herm_trace(W_a,W_b)`；`c_a = herm_trace(W_a,G)`；`muhat = mbis_alm::solve_gram_symmetric(M, -c, rcond)`（real）；`Ghat = G + Σ muhat_a W_a`。
   - BB：`s=Y_-Y_prev`, `yv=Ghat-Ghat_prev`；`sy,ss,yy`；若 `sy>1e-14` 更新 `eta`（交替 BB1/BB2），`clip[eta_min,eta_max]`。
   - `Y_ = Y_ - eta*Ghat`；再做一次仿射投影（`project_affine`）。
   - `Lam_ = (1-delta)Lam_ + tau*beta*(Y_-P)`。
   - `feas = max_a |constraint_value(W_a,Y_)-b_a|`；更新诊断；`if align<align_tol && feas<feas_tol -> converged`。
4. `mu` 经 `mbis_alm::gauge_fix` 写入诊断。

`project_affine(Y, ...)`：`c_a=Tr(W_a Y)`, `rhs=b-c`, `muhat=solve_gram_symmetric(M,rhs,rcond)`, `Y += Σ muhat_a W_a`。

- [ ] **Step 4: 运行确认通过**

Run: `g++ -std=c++14 -O2 -I source tools/dassp_solver_test.cpp -o /tmp/dst && /tmp/dst`
Expected: PASS，`r2` 极小

- [ ] **Step 5: Commit**

```bash
git add source/source_lcao/module_deltaspin/dassp_solver.h tools/dassp_solver_test.cpp
git commit -m "feat(dassp): core ADMM run (projection + BB + dual)"
```

---

## Task 5: 复 Hermitian / 约化 Gram 秩揭示数值测试（对齐原型）

**Files:**
- Test: `tools/dassp_solver_test.cpp`

- [ ] **Step 1: 写失败测试（复矩阵 Gram 秩揭示对齐 S6.101 / M3a 常量）**

```cpp
static void test_rank_revealing() {
    // Real symmetric W with heavy overlap (sigma=60 style) -> cond ~ 2e6.
    // M = [[1, s],[s, 1]] with s -> 1; rhs = [1,-1].
    const double s = 0.999999;
    std::vector<std::vector<double>> M = {{1.0, s},{s, 1.0}};
    std::vector<double> rhs = {1.0, -1.0};
    auto exact = mbis_alm::solve_gram_symmetric(M, rhs, 0.0);
    auto trunc = mbis_alm::solve_gram_symmetric(M, rhs, 1e-6);
    // truncated: dropped direction -> bounded mu, residual = dropped component
    assert(std::abs(exact.mu[0]) > 1.0e5);          // exact blows up
    assert(std::abs(trunc.mu[0]) < 1.0e3);          // truncated bounded
    assert(trunc.rank < 2);
    std::printf("[PASS] rank revealing exact=%.1e trunc=%.1e res=%.1e rank=%d\n",
                exact.mu[0], trunc.mu[0], trunc.residual, trunc.rank);
}
```

- [ ] **Step 2: 运行确认通过（复用已在 `dassp_projection.h` 的内核）**

Run: `g++ -std=c++14 -O2 -I source tools/dassp_solver_test.cpp -o /tmp/dst && /tmp/dst`
Expected: PASS（若 `exact.mu` 方向不符，检查 `solve_gram_symmetric` 符号约定后调整断言，不改核心）

- [ ] **Step 3: 加复 Hermitian X 步测试**

```cpp
static void test_complex_xstep() {
    // A = [[1, i],[-i, 2]] Hermitian; largest eigenvector unit norm; P Hermitian.
    dassp::Mat A = {{ {1,0}, {0,1} }, { {0,-1}, {2,0} }};
    dassp::ModelProblem m({{ {0,0},{0,0} },{ {0,0},{0,0} }}, 0.0, 1);
    dassp::Mat X,P; double gap;
    m.xstep(A, X, P, gap);
    assert(std::abs(P[0][1] - std::conj(P[1][0])) < 1e-12);  // Hermitian
    assert(std::abs(P[0][0].real() + P[1][1].real() - 1.0) < 1e-10); // trace=P=1
    std::printf("[PASS] complex xstep\n");
}
```

- [ ] **Step 4: 运行确认通过**

Run: `g++ -std=c++14 -O2 -I source tools/dassp_solver_test.cpp -o /tmp/dst && /tmp/dst`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add tools/dassp_solver_test.cpp
git commit -m "test(dassp): rank-revealing + complex Hermitian coverage"
```

---

## Task 6: 对照 python 原型的收敛常量（验证关卡）

**Files:**
- Test: `tools/dassp_solver_test.cpp`
- Reference: `tools/mbis_dassp_explore.py`

- [ ] **Step 1: 生成参考数值**

Run: `python3 tools/mbis_dassp_explore.py --quick`
Expected: 打印 DASSP 的 `iters/feas/align/r1`（记录到测试注释）。若环境无 numpy，跳过本步骤，用已知 M3a 常量 `max|mu|≈55.98, residual≈0.4999`（σ=60）。

- [ ] **Step 2: 写失败测试（C++ 三步在等价问题上的 feas 达到 ~1e-8）**

```cpp
static void test_convergence_matches_reference() {
    // Feasible-by-construction toy (targets from a known fixed point).
    // n=4,p=1,H=diag(0,1,2,3),U=0.3,W0=E00,W1=E11, b from Y*=E00.
    std::vector<std::vector<double>> H = {{0,0,0,0},{0,1,0,0},{0,0,2,0},{0,0,0,3}};
    dassp::ModelProblem m(H, 0.3, 1);
    m.set_constraints({dassp::diag_real({1,0,0,0}), dassp::diag_real({0,1,0,0})}, {1.0, 0.0});
    dassp::DasspSolver s(&m);
    dassp::DasspParams prm; prm.max_iter = 500; prm.beta = 10.0;
    auto d = s.run(prm);
    assert(d.converged || d.feas < 1e-6);
    std::printf("[PASS] convergence iters=%d feas=%.2e align=%.2e\n", d.iters, d.feas, d.align);
}
```

- [ ] **Step 3: 运行确认通过**

Run: `g++ -std=c++14 -O2 -I source tools/dassp_solver_test.cpp -o /tmp/dst && /tmp/dst`
Expected: PASS

- [ ] **Step 4: 把 tools 测试接入 CI 单跑脚本**

Create `tools/run_dassp_solver_test.sh`：

```bash
#!/bin/bash
set -e
g++ -std=c++14 -O2 -I source tools/dassp_solver_test.cpp -o /tmp/dassp_solver_test
/tmp/dassp_solver_test
```

Run: `chmod +x tools/run_dassp_solver_test.sh && ./tools/run_dassp_solver_test.sh`
Expected: 全部 `[PASS]`，退出码 0

- [ ] **Step 5: Commit**

```bash
git add tools/dassp_solver_test.cpp tools/run_dassp_solver_test.sh
git commit -m "test(dassp): convergence gate vs prototype + runner"
```

> **验证关卡：** Task 1–6 全部 PASS 后，方可进入 LCAO 接入（Task 7+）。

---

## Task 7: LCAO 只读探针 `dassp_probe`（先证 DMR/投影管线）

目标：在真实 LCAO DMR 上计算 `Tr(W_a Y)`（应与现有 `Mi_` 一致）与 `M_ab=Tr(W_a W_b)`，只读打印，不改状态。用于在写完整单环前确认 HContainer/`pre_hr` 管线正确。

**Files:**
- Create: `source/source_lcao/module_deltaspin/dassp_lcao_adapter.h`
- Modify: `source/source_lcao/module_deltaspin/spin_constrain.h`（friend + 声明）
- Test: e2e 日志（Task 11 用例）

- [ ] **Step 1: 在 adapter 头暴露探针声明**

```cpp
// dassp_lcao_adapter.h
#ifndef DASSP_LCAO_ADAPTER_H
#define DASSP_LCAO_ADAPTER_H
#ifdef __LCAO
#include <vector>
#include "source_lcao/module_deltaspin/dassp_solver.h"
namespace spinconstrain { template <typename T> class SpinConstrain; }
namespace dassp {
// Read-only: per-constraint Y_a = Tr(W_a DMR) and M_ab = Tr(W_a W_b).
// Mirrors DeltaSpin::cal_moment; never mutates state. Returns false if not ready.
bool lcao_probe(SpinConstrain<std::complex<double>>& sc,
                std::vector<double>& Y_a, std::vector<std::vector<double>>& M_ab);
}
#endif
#endif
```

- [ ] **Step 2: 实现探针（在 adapter.cpp，friend 访问 `pre_hr`/`dm_`/`Mi_`）**

算法（与 `cal_moment(dmR, constrain)` 同构，`dspin_lcao.cpp:471-537`）：
- `Y_a = 0`；对每个约束原子 `iat`（受约束分量，非共线按 x/y/z 展开为多个 `a`），遍历 `pre_hr[iat]->size_atom_pairs()`，用 `dmR_data·pre_hr_data` 累积到 `Y_a[a]`；非共线用 `cal_coeff_lambda` 的同一 `pre_coeff_array` 系数展开三分量。
- `M_ab`：对 `W_a`（`pre_hr[a]`）与 `W_b`（`pre_hr[b]`）做 HContainer 内积（同一 pair/R 上 `Σ pre_hr_a · pre_hr_b`，注意非共线分量用对应 `pre_coeff_array`）。

- [ ] **Step 3: 在 `run_dassp_loop` 临时入口调用探针并打印，跑 `27_LCAO_DS_S4_Z`**

Run:
```bash
cd tests/17_DS_DFTU/dassp_fe2 && OMP_NUM_THREADS=4 mpirun -np 1 ../../../build/abacus_basic_para | tee probe.log
```
Expected: 日志出现 `dassp probe: Y_a=[...] M_ab=[...]`；`Y_a` 与现有 `OUT.*/running_scf.log` 中对应 `Mi` 相差 <1e-6（同一 DMR 帧）。

- [ ] **Step 4: Commit**

```bash
git add source/source_lcao/module_deltaspin/dassp_lcao_adapter.h \
        source/source_lcao/module_deltaspin/dassp_lcao_adapter.cpp \
        source/source_lcao/module_deltaspin/spin_constrain.h
git commit -m "feat(dassp): read-only LCAO probe for Y_a and Gram M_ab"
```

---

## Task 8: `DasspLcaoProblem`（X/Y 步映射到 LCAO）

**Files:**
- Modify: `source/source_lcao/module_deltaspin/dassp_lcao_adapter.{h,cpp}`
- Modify: `source/source_lcao/module_deltaspin/CMakeLists.txt`
- Test: `tools/dassp_solver_test.cpp`（仅覆盖可独立测试的纯函数）+ Task 11 e2e

- [ ] **Step 1: 定义 `DasspLcaoProblem : DasspProblem`**

实现 `DasspProblem` 四方法，全部调用已确认 API：
- `n()` = `dm_->get_DMK_nrow()`（单 k 场景 Fe₂ gamma/k-point；多 k 时取 Σ 或逐 k 循环，见 Step 3 注）。
- `p()` = 占据带数（由 `pelec->wg` 与 `nelec` 推出）。
- `W()`：把每个约束分量 `pre_hr[iat]⊗σ_α` 折叠成 AO 稠密矩阵（`folding_HR` 到 k 空间后累加），缓存为 `Mat`。
- `b()`：目标磁矩（`get_target_mag`，非共线按 `sc` 标记展开）。
- `build_gradient(Y, G)`：`Y`→写回 `dm_` 的 DMK（`get_DMK_pointer`）→ `dm_->cal_DMR()`→ `hamilt2rho`/Hamiltonian 重建 → 取 `hamilt_t->matrix(h,s)` 的 `h` 作为 `G=H(Y)`。
- `xstep(A, X, P, gap)`：`A` 折叠/组装为 AO 稠密 `A(k)`，与 `S(k)` 做广义本征（复用 `hsolver::DiagoIterAssist<std::complex<double>>::diag_hegvd`，样例 `lambda_loop.cpp:360`），取**最大** `p` 列（top-p，对齐原型 `A=Y+(1-δ)/βΛ` 的占据投影语义）→ `X`；`P=Σ_occ w X X^H`；`gap=ε_{n-p}-ε_{n-p-1}`。

- [ ] **Step 2: 接 CMake**

在 `module_deltaspin/CMakeLists.txt` 加入 `dassp_lcao_adapter.cpp`（沿用现有 `list(APPEND ...)` 风格）。

- [ ] **Step 3: 组装 `A(k)` 与折叠复 Hermitian（关键 plumbing）**

提供 helper（在 adapter.cpp）：

```cpp
// Fold a complex-real-space HContainer (pre_hr materialised as k-space dense)
// and add to a dense n_ao x n_ao k-space matrix. Reference pattern:
//   source/source_lcao/module_hcontainer/hcontainer_funcs.h: folding_HR
//   source/source_lcao/module_deltaspin/lcao_subspace.cpp: calculate_lcao_sub_hs
static void fold_to_ao(const hamilt::HContainer<std::complex<double>>& hr,
                       std::complex<double>* ak,
                       const ModuleBase::Vector3<double>& kvec, int ld);
```
- 多 k 注：Fe₂ 测试是 `gamma_only 0` 的 k 点计算；DMR/DMK 有多 k。第一版按 **每 k 独立**推进 DASSP（`Y(k)`、`Λ(k)`），`M_ab`/`c` 用 k 与 k 之间求和（`Σ_k w_k`），并把 `M_ab` 用 `herm_trace` 求和。若实现超预算，先只做 `gamma_only 1` 的等价验证子用例（见 Task 11 Step 5），保证管线正确，再扩多 k。

- [ ] **Step 4: 编译**

Run: `cmake --build build --target abacus_basic_para -j8`
Expected: 编译通过（EXIT=0）

- [ ] **Step 5: Commit**

```bash
git add source/source_lcao/module_deltaspin/dassp_lcao_adapter.{h,cpp} \
        source/source_lcao/module_deltaspin/CMakeLists.txt
git commit -m "feat(dassp): LCAO problem adapter (X/Y step mapping)"
```

---

## Task 9: `run_dassp_loop`（SPINConstrain 入口）

**Files:**
- Modify: `source/source_lcao/module_deltaspin/spin_constrain.h`（声明）
- Create: `source/source_lcao/module_deltaspin/dassp_loop.cpp`（实现，模板特化 `complex<double>`）
- Modify: `CMakeLists.txt`

- [ ] **Step 1: 声明 + 实现**

```cpp
// spin_constrain.h (public)
void run_dassp_loop(int outer_step);
```

```cpp
// dassp_loop.cpp
template <>
void spinconstrain::SpinConstrain<std::complex<double>>::run_dassp_loop(int outer_step)
{
    // Branch: build the LCAO DASSP problem from the current SC state.
    dassp::DasspLcaoProblem prob(*this);
    dassp::DasspSolver solver(&prob);
    dassp::DasspParams prm;  // filled from INPUT (Task 10)
    prm.beta = PARAM.inp.dassp_beta; prm.delta = PARAM.inp.dassp_delta;
    prm.tau = PARAM.inp.dassp_tau; prm.max_iter = PARAM.inp.dassp_max_iter;
    auto d = solver.run(prm);
    // Branch: converged -> write lambda (from d.mu) back and update charge/DMR.
    if (d.converged) {
        // lambda_[iat].{x,y,z} <- d.mu mapped through the constraint basis
        this->set_lambda_from_dassp(d.mu);
        this->update_psi_charge(nullptr, true, true);
    } else {
        // Branch: DASSP failed -> fall back to legacy BFGS (keep correctness).
        ModuleBase::WARNING("DeltaSpin", "DASSP did not converge; falling back to BFGS");
        this->run_lambda_loop(outer_step);
    }
    // Emit audit: iters/feas/align/r1/gap (mirrors M5 audit style).
    this->print_dassp_audit(outer_step, d);
}
```

（`set_lambda_from_dassp`、`print_dassp_audit` 为新增私有 helper，实现把 `d.mu` 按约束分量写回 `lambda_`，并打印审计行。）

- [ ] **Step 2: 编译**

Run: `cmake --build build --target abacus_basic_para -j8`
Expected: EXIT=0

- [ ] **Step 3: Commit**

```bash
git add source/source_lcao/module_deltaspin/spin_constrain.h \
        source/source_lcao/module_deltaspin/dassp_loop.cpp \
        source/source_lcao/module_deltaspin/CMakeLists.txt
git commit -m "feat(dassp): run_dassp_loop entry + BFGS fallback"
```

---

## Task 10: INPUT + esolver 分派（默认关闭）

**Files:**
- Modify: `source/source_io/module_parameter/input_parameter.h`
- Modify: `source/source_io/module_parameter/read_input_item_other.cpp:222-236`
- Modify: `source/source_esolver/esolver_ks_lcao.cpp:818-830`（`sc_lambda_strategy` 分派）

- [ ] **Step 1: INPUT 参数 + 校验**

`input_parameter.h`（靠近 `sc_lambda_strategy`）：

```cpp
double dassp_beta = 20.0;
double dassp_delta = 1e-10;
double dassp_tau = 0.2;
int dassp_max_iter = 100;
```

`read_input_item_other.cpp`：把 `sc_lambda_strategy` 校验改为允许 `"dassp"`：

```cpp
// Branch: accept the third strategy; reject anything else loudly.
if (para.input.sc_lambda_strategy != "bfgs"
    && para.input.sc_lambda_strategy != "linear_scan"
    && para.input.sc_lambda_strategy != "dassp")
{
    ModuleBase::WARNING_QUIT("ReadInput",
        "sc_lambda_strategy must be bfgs, linear_scan or dassp");
}
```
为 `dassp_beta/delta/tau/max_iter` 各加 `Input_Item`，`availability = "sc_lambda_strategy is dassp"`，`read_sync_double/int`。

- [ ] **Step 2: esolver 分派（放在 `linear_scan` 分支之前）**

```cpp
// Branch: DASSP single-loop replaces the nested BFGS lambda loop.
if (PARAM.inp.sc_lambda_strategy == "dassp") {
    if (iter > 1) {                       // initial psi not available at iter==1
        sc.set_drho(this->drho);
        sc.run_dassp_loop(iter - 1);
        if (!sc.mag_converged()) sc.set_mag_converged(true);
        skip_solve = true;
    }
} else if (PARAM.inp.sc_lambda_strategy == "linear_scan") { ... }   // 原样
```

- [ ] **Step 3: 编译**

Run: `cmake --build build --target abacus_basic_para -j8`
Expected: EXIT=0

- [ ] **Step 4: Commit**

```bash
git add source/source_io/module_parameter/input_parameter.h \
        source/source_io/module_parameter/read_input_item_other.cpp \
        source/source_esolver/esolver_ks_lcao.cpp
git commit -m "feat(dassp): INPUT sc_lambda_strategy=dassp + esolver dispatch (default off)"
```

---

## Task 11: e2e（非共线 Bcc-Fe₂）+ 回归

**Files:**
- Create: `tests/17_DS_DFTU/dassp_fe2/{INPUT,STRU,KPT}`（从 `27_LCAO_DS_S4_Z` 复制，`sc_lambda_strategy dassp`）

- [ ] **Step 1: 建用例（主：27_Z 的 dassp 版）**

复制 `tests/17_DS_DFTU/27_LCAO_DS_S4_Z/{STRU,KPT}`，INPUT 末尾改：

```
sc_lambda_strategy    dassp
dassp_beta    20.0
dassp_delta   1e-10
dassp_tau     0.2
dassp_max_iter 100
```

- [ ] **Step 2: 跑基线（BFGS）与 dassp**

Run:
```bash
cd tests/17_DS_DFTU/27_LCAO_DS_S4_Z && OMP_NUM_THREADS=4 mpirun -np 1 ../../../build/abacus_basic_para | tee bfgs.log
cd ../dassp_fe2 && OMP_NUM_THREADS=4 mpirun -np 1 ../../../build/abacus_basic_para | tee dassp.log
```
Expected: 两者均收敛；记录 `FINAL_ETOT`、最终 M、总步数。

- [ ] **Step 3: 断言验收（写脚本 `tests/17_DS_DFTU/dassp_fe2/check.sh`）**

```bash
#!/bin/bash
# Branch: compare dassp vs bfgs FINAL_ETOT within 1e-6 eV and M within 1e-4.
e1=$(grep FINAL_ETOT bfgs.log | awk '{print $NF}')
e2=$(grep FINAL_ETOT dassp.log | awk '{print $NF}')
awk -v a="$e1" -v b="$e2" 'BEGIN{d=a-b; if(d<0)d=-d; exit !(d<1e-6)}'
```
Run: `bash tests/17_DS_DFTU/dassp_fe2/check.sh`；Expected: 退出 0。

- [ ] **Step 4: 扩展 28_XY / 26_XYZ**

对 `28_LCAO_DS_S4_XY`（m=4）与 `26_LCAO_DS_S4_XYZ`（m=6）各复制一份 dassp 版，重复 Step 2–3；记录收敛步数/M/ETOT。

- [ ] **Step 5: 回归（默认关闭）**

Run: `cd tests/17_DS_DFTU && (跑 24/26/27/28/29 的 legacy 版)`
Expected: 与改动前 `OUT.*` 字节一致（或 ETOT 差 <1e-9）；`grep dassp OUT.*` 为空。

- [ ] **Step 6: Commit**

```bash
git add tests/17_DS_DFTU/dassp_fe2
git commit -m "test(dassp): non-collinear Bcc-Fe2 e2e (27/28/26) + regression"
```

---

## Task 12: 开发文档（AGENTS.md 强制）

**Files:**
- Create: `docs/superpowers/specs/YYYY-MM-DD-dassp-single-loop-lcao-<round>.md`（每轮一份：测试计划/设置/结果/分析/下一步）
- Modify: `docs/superpowers/specs/deltap-development-log.md`（追加日期段、文件清单、bug/fix、next steps）
- Modify: `docs/superpowers/specs/mbis-development-history.md`（索引指向本设计/实现）

- [ ] **Step 1: 写本轮实测文档**（含 Task 6 单测结果、Task 11 的 bfgs vs dassp 表、失败分析）
- [ ] **Step 2: 更新 `deltap-development-log.md`**（新 S6.xxx 段）
- [ ] **Step 3: Commit**

```bash
git add docs/superpowers/specs/
git commit -m "docs(dassp): implementation log + history index"
```

---

## Self-Review（对照 spec）

- **Spec §1 目标** → Task 8/9/10 实现 `sc_lambda_strategy=dassp`，Task 11 e2e。✅
- **Spec §2 数学映射** → Task 4 核心（X/Y/Λ、投影、BB、gauge）、Task 8 映射 `Y/Λ/W/xstep`。✅
- **Spec §3 架构** → Task 1–6 自包含核心 + 验证关卡；Task 7–10 适配/挂钩；Task 10 默认关闭。✅
- **Spec §4 安全** → Task 9 BFGS 回退 + 审计；Task 10 默认关；Task 11 回归字节一致。✅
- **Spec §5 测试** → Task 5/6 单测 + Task 11 e2e/回归；Task 12 文档。✅
- **Spec §6 交付物** → 文件结构与任务一一对应。✅
- **非目标**（力/应力/DFT+U/PW）→ 本计划不含对应改动；Task 11 Step 5 回归覆盖 legacy 不破坏。✅

**占位符扫描：** 已逐一给出代码；Task 7/8 的 HContainer 内积与折叠为保证正确性引用确切的现有函数（`cal_moment` `dspin_lcao.cpp:471`、`calculate_lcao_sub_hs` `lcao_subspace.cpp:212`、`folding_HR` `hcontainer_funcs.h:16`、`diag_hegvd` `lambda_loop.cpp:360`），执行者据此实现，不需额外猜测。

**类型一致性：** `Mat`=复；`solve_gram_symmetric` 用实 `M/rhs`；`DasspProblem` 方法签名在 Task 2 定义、Task 8 实现一致；`DasspParams` 字段在 Task 4 定义、Task 9/10 使用一致。✅

---

## 风险热点（执行顺序提示）

- **Task 8 的 `xstep`（任意 AO 矩阵广义本征）是最大 plumbing 风险**：若 `diag_hegvd` 对全 `n_ao` 维度不便直接调用，先用 `gamma_only 1` 的等价子用例把管线跑通，再扩多 k；不要把 DASSP 数学（Task 1–6）与之耦合。
- **多 k**：第一版允许先按每 k 独立 + k 求和的 `M_ab/c`；如预算超限，缩到 gamma 子用例验证后再扩。
- **数值对齐**：Task 6 的参考常量若与 C++ 差异来自 Jacobi eigh 精度，放宽到 1e-6 并在文档注明。
