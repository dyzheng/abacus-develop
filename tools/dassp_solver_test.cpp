/**
 * @file dassp_solver_test.cpp
 * @brief Standalone self-test of the DASSP single-loop ADMM core.
 *
 * No ABACUS/gtest dependency:
 *   g++ -std=c++14 -O2 -I source tools/dassp_solver_test.cpp -o /tmp/dst
 *   /tmp/dst
 *
 * Covers: herm_trace, the matrix-model problem, the complex-Hermitian X step,
 * exact feasibility of the core run, rank-revealing Gram projection, a complex
 * Hermitian X step, and convergence of a feasible-by-construction toy problem.
 */
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <limits>
#include <vector>

#include "source_lcao/module_deltaspin/dassp_model_problem.h"
#include "source_lcao/module_deltaspin/dassp_solver.h"

using cd = std::complex<double>;
using Mat = std::vector<std::vector<cd>>;

namespace
{

int failures = 0;

void check(const bool cond, const char* name, const double value = 0.0)
{
    std::printf("  [%s] %s (value=%.6e)\n", cond ? "PASS" : "FAIL", name,
                value);
    // Branch: count a failed assertion so main() can return non-zero.
    if (!cond)
    {
        ++failures;
    }
}

Mat eye(const int n)
{
    Mat a(n, std::vector<cd>(n, cd(0.0, 0.0)));
    for (int i = 0; i < n; ++i)
    {
        a[i][i] = cd(1.0, 0.0);
    }
    return a;
}

void test_herm_trace()
{
    std::printf("1. herm_trace\n");
    const Mat I = eye(2);
    const double tr = dassp::herm_trace(I, I);
    check(std::abs(tr - 2.0) < 1e-12, "herm_trace(I_2, I_2) == 2", tr);
}

void test_model_problem()
{
    std::printf("2. model problem\n");
    // n=3, p=1, on-site U=0.5, one constraint W=diag(1,0,0), target b=1.
    const std::vector<std::vector<double>> H{{0.0, 0.0, 0.0},
                                             {0.0, 1.0, 0.0},
                                             {0.0, 0.0, 2.0}};
    dassp::ModelProblem m(H, /*U=*/0.5, /*p=*/1);
    const Mat W = dassp::diag_real({1.0, 0.0, 0.0});
    m.set_constraints({W}, {1.0});
    const Mat Y = dassp::diag_real({1.0, 0.0, 0.0});
    Mat G;
    m.build_gradient(Y, G);
    // grad f(Y) = H + U diag(Y)  ->  G[0][0] = 0 + 0.5 * 1 = 0.5.
    check(std::abs(G[0][0].real() - 0.5) < 1e-12,
          "build_gradient G[0][0] == H00 + U*Y00", G[0][0].real());
    check(std::abs(m.constraint_value(Y, 0) - 1.0) < 1e-12,
          "constraint_value(E00) == 1", m.constraint_value(Y, 0));
}

void test_xstep()
{
    std::printf("3. real diagonal xstep\n");
    const std::vector<std::vector<double>> H{{0.0, 0.0, 0.0},
                                             {0.0, 1.0, 0.0},
                                             {0.0, 0.0, 2.0}};
    dassp::ModelProblem m(H, 0.0, /*p=*/1);
    const Mat A = dassp::diag_real({0.0, 1.0, 2.0});
    Mat X, P;
    double gap = 0.0;
    m.xstep(A, X, P, gap);
    // occupied = LARGEST eigenvector (index 2) -> P = diag(0,0,1);
    // gap = ev[2] - ev[1] = 1.
    check(std::abs(P[2][2].real() - 1.0) < 1e-12, "P[2][2] == 1",
          P[2][2].real());
    check(std::abs(P[0][0].real()) < 1e-12, "P[0][0] == 0", P[0][0].real());
    check(std::abs(gap - 1.0) < 1e-12, "gap == 1", gap);
}

void test_run_feasible()
{
    std::printf("4. core run maintains feasibility\n");
    // 1D toy: n=2, p=1, H=diag(0,3), U=0, W=diag(1,0), b=1 -> feasible already.
    const std::vector<std::vector<double>> H{{0.0, 0.0}, {0.0, 3.0}};
    dassp::ModelProblem m(H, 0.0, /*p=*/1);
    m.set_constraints({dassp::diag_real({1.0, 0.0})}, {1.0});
    dassp::DasspSolver s(&m);
    dassp::DasspParams prm;
    prm.beta = 5.0;
    // Default max_iter=100 is too short for this toy's transient; with enough
    // room the ADMM settles (converges around iteration 294).
    prm.max_iter = 500;
    const dassp::DasspDiagnostics d = s.run(prm);
    check(d.feas < 1e-8, "feasibility r2 < 1e-8", d.feas);
    check(d.converged, "converged flag set", static_cast<double>(d.iters));
    std::printf("    iters=%d feas=%.2e align=%.2e gap=%.2e eta=%.2e\n",
                d.iters, d.feas, d.align, d.gap, d.eta);
}

void test_rank_revealing()
{
    std::printf("5. rank-revealing Gram projection\n");
    // Near-singular M = [[1,s],[s,1]] with s -> 1; rhs = [1,-1] lies along the
    // near-null eigenvector, so the exact solve explodes.
    const double s = 0.999999;
    const std::vector<std::vector<double>> M{{1.0, s}, {s, 1.0}};
    const std::vector<double> rhs{1.0, -1.0};
    const mbis_alm::GramSolveResult exact =
        mbis_alm::solve_gram_symmetric(M, rhs, 0.0);
    const mbis_alm::GramSolveResult trunc =
        mbis_alm::solve_gram_symmetric(M, rhs, 1e-6);
    check(std::abs(exact.mu[0]) > 1.0e5, "exact solve blows up (|mu0| > 1e5)",
          std::abs(exact.mu[0]));
    check(std::abs(trunc.mu[0]) < 1.0e3,
          "truncated solve bounded (|mu0| < 1e3)", std::abs(trunc.mu[0]));
    check(trunc.rank < 2, "truncated rank < 2", static_cast<double>(trunc.rank));
}

void test_complex_xstep()
{
    std::printf("6. complex Hermitian xstep\n");
    // A = [[1, i],[-i, 2]] is Hermitian; the occupied subspace is the LARGEST
    // eigenvector, so P must equal v_top v_top^H (the lowest-p bug would give
    // the orthogonal projector instead).
    const Mat A{{cd(1.0, 0.0), cd(0.0, 1.0)},
                {cd(0.0, -1.0), cd(2.0, 0.0)}};
    dassp::ModelProblem m(dassp::diag_real({0.0, 0.0}), 0.0, /*p=*/1);
    Mat X, P;
    double gap = 0.0;
    m.xstep(A, X, P, gap);
    check(std::abs(P[0][1] - std::conj(P[1][0])) < 1e-12,
          "P is Hermitian", std::abs(P[0][1] - std::conj(P[1][0])));
    check(std::abs(P[0][0].real() + P[1][1].real() - 1.0) < 1e-10,
          "trace(P) == 1", P[0][0].real() + P[1][1].real());
    // Independent reference: top eigenvector from herm_eigh -> v v^H.
    std::vector<double> ev;
    Mat V;
    dassp::herm_eigh(A, ev, V);
    const int n = 2;
    Mat Pexp(n, std::vector<cd>(n, cd(0.0, 0.0)));
    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j < n; ++j)
        {
            Pexp[i][j] = V[i][n - 1] * std::conj(V[j][n - 1]);
        }
    }
    const double perr = dassp::frob_diff(P, Pexp);
    check(perr < 1e-10, "P == v_top v_top^H (projector onto largest)", perr);
}

void test_convergence()
{
    std::printf("7. convergence on feasible-by-construction toy\n");
    // n=4, p=1, H=diag(0,1,2,3), U=0.3; targets from Y*=E00:
    // Tr(E00 Y*)=1, Tr(E11 Y*)=0.
    const std::vector<std::vector<double>> H{{0.0, 0.0, 0.0, 0.0},
                                             {0.0, 1.0, 0.0, 0.0},
                                             {0.0, 0.0, 2.0, 0.0},
                                             {0.0, 0.0, 0.0, 3.0}};
    dassp::ModelProblem m(H, 0.3, /*p=*/1);
    m.set_constraints({dassp::diag_real({1.0, 0.0, 0.0, 0.0}),
                       dassp::diag_real({0.0, 1.0, 0.0, 0.0})},
                      {1.0, 0.0});
    dassp::DasspSolver s(&m);
    dassp::DasspParams prm;
    prm.max_iter = 500;
    prm.beta = 10.0;
    const dassp::DasspDiagnostics d = s.run(prm);
    check(d.feas < 1e-6, "feasibility r2 < 1e-6", d.feas);
    check(d.converged, "converged flag set", static_cast<double>(d.iters));
    std::printf("    iters=%d feas=%.2e align=%.2e gap=%.2e eta=%.2e r1=%.2e\n",
                d.iters, d.feas, d.align, d.gap, d.eta, d.r1);
}

void test_generalized_eigh()
{
    std::printf("8. generalized Hermitian eigh (A X = S X eps)\n");
    // Non-orthonormal metric S (Hermitian PD) and a Hermitian A.
    Mat S = {{ {2.0,0.0}, {0.5,0.3} },
             { {0.5,-0.3}, {1.5,0.0} }};
    Mat A = {{ {1.0,0.0}, {0.2,0.1} },
             { {0.2,-0.1}, {2.0,0.0} }};
    std::vector<double> ev;
    Mat X;
    const bool ok = dassp::herm_eigh_generalized(A, S, ev, X);
    check(ok, "generalized eigh returned true");
    // S-orthonormality: X^H S X = I.
    double max_offdiag = 0.0;
    double diag = 0.0;
    for (int a = 0; a < 2; ++a)
    {
        for (int b = 0; b < 2; ++b)
        {
            cd s = 0.0;
            for (int i = 0; i < 2; ++i)
            {
                for (int j = 0; j < 2; ++j)
                {
                    s += std::conj(X[i][a]) * S[i][j] * X[j][b];
                }
            }
            if (a == b)
            {
                diag += std::abs(s.real() - 1.0);
            }
            else
            {
                max_offdiag = std::max(max_offdiag, std::abs(s));
            }
        }
    }
    check(max_offdiag < 1e-10, "X^H S X off-diagonal ~ 0", max_offdiag);
    check(diag < 1e-10, "X^H S X diagonal ~ 1", diag);
    // Residual A X - S X diag(ev) small.
    double res = 0.0;
    for (int i = 0; i < 2; ++i)
    {
        for (int a = 0; a < 2; ++a)
        {
            cd lhs = 0.0;
            cd rhs = 0.0;
            for (int j = 0; j < 2; ++j)
            {
                lhs += A[i][j] * X[j][a];
                rhs += S[i][j] * X[j][a] * ev[a];
            }
            res = std::max(res, std::abs(lhs - rhs));
        }
    }
    check(res < 1e-10, "A X == S X diag(ev)", res);
}

void test_occupied_projector_generalized()
{
    std::printf("9. occupied projector under metric S != I\n");
    Mat S = {{ {2.0,0.0}, {0.5,0.3} },
             { {0.5,-0.3}, {1.5,0.0} }};
    Mat A = {{ {1.0,0.0}, {0.2,0.1} },
             { {0.2,-0.1}, {2.0,0.0} }};
    Mat X, P;
    double gap = 0.0;
    const bool ok = dassp::occupied_projector(A, S, /*p=*/1, X, P, gap);
    check(ok, "occupied_projector returned true");
    // X is S-orthonormal: x^H S x = 1.
    cd xSx = 0.0;
    for (int i = 0; i < 2; ++i)
    {
        for (int j = 0; j < 2; ++j)
        {
            xSx += std::conj(X[i][0]) * S[i][j] * X[j][0];
        }
    }
    check(std::abs(xSx.real() - 1.0) < 1e-10, "x^H S x == 1", std::abs(xSx.real() - 1.0));
    // Tr(S P) == 1 for a single occupied state (P = x x^H).
    cd trSP = 0.0;
    for (int i = 0; i < 2; ++i)
    {
        for (int j = 0; j < 2; ++j)
        {
            trSP += S[i][j] * P[j][i];
        }
    }
    check(std::abs(trSP.real() - 1.0) < 1e-10, "Tr(S P) == p", std::abs(trSP.real() - 1.0));
    // P is rank-1 = x x^H.
    double frob = 0.0;
    for (int i = 0; i < 2; ++i)
    {
        for (int j = 0; j < 2; ++j)
        {
            frob = std::max(frob, std::abs(P[i][j] - X[i][0] * std::conj(X[j][0])));
        }
    }
    check(frob < 1e-10, "P == x x^H", frob);
}

} // namespace

int main()
{
    test_herm_trace();
    test_model_problem();
    test_xstep();
    test_run_feasible();
    test_rank_revealing();
    test_complex_xstep();
    test_convergence();
    test_generalized_eigh();
    test_occupied_projector_generalized();

    std::printf("\n%s (%d failure%s)\n", failures == 0 ? "ALL PASS" : "FAILED",
                failures, failures == 1 ? "" : "s");
    return failures == 0 ? 0 : 1;
}
