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

void test_response_metric()
{
    std::printf("10. chi0 response metric\n");
    // Diagonal H with eigenbasis e_i; occupations 1,1,0,0 from Y.
    const Mat H = dassp::diag_real({0.0, 1.0, 2.0, 3.0});
    const Mat Y = dassp::diag_real({1.0, 1.0, 0.0, 0.0});
    Mat G = dassp::zero_mat(4);
    // Diagonal plus occupied-occupied, virtual-virtual, and occ-virt entries.
    G[0][0] = cd(0.2, 0.0);
    G[1][1] = cd(-0.3, 0.0);
    G[2][2] = cd(0.5, 0.0);
    G[3][3] = cd(0.1, 0.0);
    const cd pairs[6][2] = {{cd(0.7, 0.2), cd(0.7, 0.2)},
                             {cd(-0.4, 0.6), cd(-0.4, 0.6)},
                             {cd(1.1, -0.3), cd(1.1, -0.3)},
                             {cd(-0.5, 0.8), cd(-0.5, 0.8)},
                             {cd(0.9, 0.1), cd(0.9, 0.1)},
                             {cd(0.3, -0.7), cd(0.3, -0.7)}};
    // Fill explicit Hermitian pairs: 01 (occ-occ), 23 (virt-virt), 02,03,12,13.
    G[0][1] = pairs[0][0];
    G[1][0] = std::conj(pairs[0][0]);
    G[2][3] = pairs[1][0];
    G[3][2] = std::conj(pairs[1][0]);
    G[0][2] = pairs[2][0];
    G[2][0] = std::conj(pairs[2][0]);
    G[0][3] = pairs[3][0];
    G[3][0] = std::conj(pairs[3][0]);
    G[1][2] = pairs[4][0];
    G[2][1] = std::conj(pairs[4][0]);
    G[1][3] = pairs[5][0];
    G[3][1] = std::conj(pairs[5][0]);

    const Mat R = dassp::response_metric_apply(H, Y, G, 0.0);
    Mat Rexp = dassp::zero_mat(4);
    const double ev[4] = {0.0, 1.0, 2.0, 3.0};
    const double occ[4] = {1.0, 1.0, 0.0, 0.0};
    for (int i = 0; i < 4; ++i)
    {
        for (int j = 0; j < 4; ++j)
        {
            // Branch: only pairs with different occupations respond.
            if (i != j && std::fabs(occ[i] - occ[j]) > 1e-14)
            {
                const double coef = (occ[i] - occ[j]) / (ev[j] - ev[i]);
                Rexp[i][j] = coef * G[i][j];
            }
        }
    }
    const double err = dassp::frob_diff(R, Rexp);
    check(err < 1e-10, "R(G) matches (f_i-f_j)/(eps_j-eps_i) G_ij", err);
    // Trace of the density response must vanish.
    const double trR = std::abs(dassp::herm_trace(dassp::identity_mat(4), R));
    check(trR < 1e-10, "Tr(R(G)) == 0", trR);
    // Descent inner product <G,R(G)> = sum coef |G_ij|^2 > 0, so Y -= eta R
    // decreases the energy (Tr(G*(-R)) < 0).
    const double gr = dassp::herm_trace(G, R);
    check(gr > 0.0, "<G,R(G)> > 0 (descent direction)", gr);
    // Occ-occ/virt-virt blocks must be annihilated in the H eigenbasis.
    Mat Gsame = dassp::zero_mat(4);
    Gsame[0][1] = cd(1.0, 0.2);
    Gsame[1][0] = std::conj(Gsame[0][1]);
    Gsame[2][3] = cd(0.8, -0.1);
    Gsame[3][2] = std::conj(Gsame[2][3]);
    const Mat Rsame = dassp::response_metric_apply(H, Y, Gsame, 0.0);
    check(dassp::frob_diff(Rsame, dassp::zero_mat(4)) < 1e-12,
          "same-occupation blocks give zero response",
          dassp::frob_diff(Rsame, dassp::zero_mat(4)));
}

void test_response_metric_regularization()
{
    std::printf("11. chi0 degenerate-pair regularization\n");
    const Mat H = dassp::diag_real({0.0, 0.0, 2.0});
    const Mat Y = dassp::diag_real({1.0, 0.0, 0.0});
    Mat G = dassp::zero_mat(3);
    G[0][1] = cd(1.0, 0.0);
    G[1][0] = cd(1.0, 0.0);
    const Mat R0 = dassp::response_metric_apply(H, Y, G, 0.0);
    check(std::isfinite(std::abs(R0[0][1].real())) && std::abs(R0[0][1]) < 1e-12,
          "zero denominator without regularization gives zero", std::abs(R0[0][1]));
    const double reg = 1e-3;
    const Mat Rreg = dassp::response_metric_apply(H, Y, G, reg);
    check(std::isfinite(std::abs(Rreg[0][1].real())),
          "regularized degenerate response is finite", std::abs(Rreg[0][1]));
    check(std::abs(Rreg[0][1].real() - 1.0 / reg) < 1e-6,
          "regularized coefficient uses denominator floor", Rreg[0][1].real());
}

void test_response_metric_generalized()
{
    std::printf("12. generalized-metric chi0 response (S != I)\n");
    // Lower-triangular Cholesky factor L; S = L L^H; build AO quantities from
    // their orthonormal tilde-basis counterparts.
    Mat L = dassp::zero_mat(2);
    L[0][0] = cd(2.0, 0.0);
    L[1][0] = cd(0.5, 0.1);
    L[1][1] = cd(1.3, 0.0);
    const Mat S = dassp::mat_mul(L, dassp::mat_conj_transpose(L));
    const Mat Ht = dassp::diag_real({-1.0, 2.0});
    const Mat Yt = dassp::diag_real({0.8, 0.2});
    const double temperature = 0.3;
    Mat Gt = dassp::zero_mat(2);
    Gt[0][0] = cd(0.3, 0.0);
    Gt[1][1] = cd(-0.4, 0.0);
    Gt[0][1] = cd(1.0, 0.2);
    Gt[1][0] = std::conj(Gt[0][1]);
    const Mat Linv = dassp::forward_solve_lower(L, eye(2));
    const Mat LinvH = dassp::mat_conj_transpose(Linv);
    const Mat Lh = dassp::mat_conj_transpose(L);
    const Mat H_AO = dassp::mat_mul(dassp::mat_mul(L, Ht), Lh);
    const Mat Y_AO = dassp::mat_mul(dassp::mat_mul(LinvH, Yt), Linv);
    const Mat G_AO = dassp::mat_mul(dassp::mat_mul(L, Gt), Lh);
    const Mat Rt = dassp::response_metric_apply(Ht, Yt, Gt, 0.0, temperature);
    const Mat Rexp = dassp::mat_mul(dassp::mat_mul(LinvH, Rt), Linv);
    Mat Rgen;
    const bool ok = dassp::response_metric_apply_generalized(H_AO, S, Y_AO, G_AO,
                                                             Rgen, 0.0, temperature);
    check(ok, "generalized response_metric returned true");
    const double err = dassp::frob_diff(Rgen, Rexp);
    check(err < 1e-9, "generalized response matches tilde-basis reference", err);
    // Cached S-orthonormal basis path: diagonalize (H_AO,S) once and reuse X.
    std::vector<double> evX;
    Mat XH;
    const bool ok2 = dassp::herm_eigh_generalized(H_AO, S, evX, XH);
    check(ok2, "generalized eigensolve for S-basis metric succeeded");
    const Mat Rbas = dassp::response_metric_apply_s_basis(XH, evX, S, Y_AO, G_AO,
                                                          0.0, temperature);
    const double err2 = dassp::frob_diff(Rbas, Rexp);
    check(err2 < 1e-9, "S-basis cached metric matches tilde reference", err2);
}

void test_tangent_and_retraction()
{
    std::printf("13. Grassmann tangent projection and unitary retraction\n");
    Mat G = dassp::zero_mat(3);
    G[0][1] = cd(1.0, 0.0);
    G[1][0] = cd(1.0, 0.0);
    G[0][2] = cd(0.0, 0.0);
    G[2][0] = cd(0.0, 0.0);
    G[1][1] = cd(1.0, 0.0);
    G[1][2] = cd(1.0, 0.0);
    G[2][1] = cd(1.0, 0.0);
    G[2][2] = cd(2.0, 0.0);
    const Mat P = dassp::diag_real({0.0, 0.0, 1.0});
    Mat Q = dassp::identity_mat(3);
    for (int i = 0; i < 3; ++i)
    {
        for (int j = 0; j < 3; ++j)
        {
            Q[i][j] -= P[i][j];
        }
    }
    const Mat Gperp = dassp::tangent_projector_gradient(G, P);
    const double block_err = std::max(
        dassp::frob_diff(dassp::mat_mul(dassp::mat_mul(P, Gperp), P),
                         dassp::zero_mat(3)),
        dassp::frob_diff(dassp::mat_mul(dassp::mat_mul(Q, Gperp), Q),
                         dassp::zero_mat(3)));
    check(block_err < 1e-10, "tangent gradient has zero occ-occ/virt-virt blocks",
          block_err);
    const Mat K = dassp::tangent_generator(G, P);
    const Mat Kh = dassp::mat_conj_transpose(K);
    double anti = 0.0;
    for (int i = 0; i < 3; ++i)
    {
        for (int j = 0; j < 3; ++j)
        {
            anti = std::max(anti, std::abs(K[i][j] + Kh[i][j]));
        }
    }
    check(anti < 1e-10, "tangent generator is anti-Hermitian", anti);

    const double step = 0.1;
    Mat Kstep = dassp::zero_mat(3);
    for (int i = 0; i < 3; ++i)
    {
        for (int j = 0; j < 3; ++j)
        {
            Kstep[i][j] = step * K[i][j];
        }
    }
    const Mat Pnew = dassp::retract_unitary(P, Kstep);
    const Mat PnewH = dassp::mat_conj_transpose(Pnew);
    check(dassp::frob_diff(Pnew, PnewH) < 1e-10, "retracted P is Hermitian",
          dassp::frob_diff(Pnew, PnewH));
    const Mat P2 = dassp::mat_mul(Pnew, Pnew);
    check(dassp::frob_diff(P2, Pnew) < 1e-10, "retraction preserves idempotency",
          dassp::frob_diff(P2, Pnew));
    const double trP = std::real(dassp::herm_trace(dassp::identity_mat(3), Pnew));
    check(std::abs(trP - 1.0) < 1e-10, "retraction preserves trace", trP);
    const double E0 = dassp::herm_trace(G, P);
    const double E1 = dassp::herm_trace(G, Pnew);
    check(E1 < E0 - 1e-8, "retraction step lowers <G,P>", E1 - E0);
}

void test_trace_constraint_projection()
{
    std::printf("14. electron-number affine projection (W0 = I and W0 = S)\n");
    // Orthonormal basis: W0 = I fixes Tr(Y), W1 fixes Y00.
    Mat Y = dassp::diag_real({0.2, 0.3});
    std::vector<Mat> W = {dassp::identity_mat(2), dassp::diag_real({1.0, 0.0})};
    std::vector<double> b = {1.5, 0.4};
    std::vector<std::vector<double>> M(2, std::vector<double>(2, 0.0));
    for (int a = 0; a < 2; ++a)
    {
        for (int c = 0; c < 2; ++c)
        {
            M[a][c] = dassp::herm_trace(W[a], W[c]);
        }
    }
    dassp::affine_project(Y, W, b, M, 0.0);
    const double trY = std::real(dassp::herm_trace(W[0], Y));
    check(std::abs(trY - 1.5) < 1e-10, "I constraint fixes Tr(Y)=1.5", trY);
    check(std::abs(Y[0][0].real() - 0.4) < 1e-10, "W1 constraint fixes Y00=0.4",
          Y[0][0].real());

    // Non-orthogonal basis: W0 = S fixes Tr(S Y) = N_e.
    Mat L = dassp::zero_mat(2);
    L[0][0] = cd(1.7, 0.0);
    L[1][0] = cd(0.4, 0.2);
    L[1][1] = cd(1.2, 0.0);
    const Mat S = dassp::mat_mul(L, dassp::mat_conj_transpose(L));
    const Mat Y0 = dassp::diag_real({0.1, 0.7});
    const double nelec = dassp::herm_trace(S, Y0);
    Mat Yp = dassp::diag_real({0.3, 0.2});
    const std::vector<Mat> Wg = {S};
    const std::vector<double> bg = {nelec};
    const std::vector<std::vector<double>> Mg = {{dassp::herm_trace(S, S)}};
    dassp::affine_project(Yp, Wg, bg, Mg, 0.0);
    const double nelec_after = dassp::herm_trace(S, Yp);
    check(std::abs(nelec_after - nelec) < 1e-10,
          "S constraint preserves Tr(S Y)", nelec_after - nelec);
}

void test_model_metric_hook()
{
    std::printf("15. model metric hook (identity vs chi0)\n");
    const std::vector<std::vector<double>> H{{0.0, 1.0, 0.0},
                                             {1.0, 0.0, 0.0},
                                             {0.0, 0.0, 2.0}};
    dassp::ModelProblem m(H, 0.3, /*p=*/1);
    Mat Y = dassp::zero_mat(3);
    Y[0][0] = cd(0.6, 0.0);
    Y[1][1] = cd(0.4, 0.0);
    Mat G = dassp::zero_mat(3);
    G[0][1] = cd(1.0, 0.0);
    G[1][0] = cd(1.0, 0.0);
    G[2][2] = cd(0.2, 0.0);
    // Default: identity metric.
    Mat out_default;
    m.precondition_gradient(Y, G, out_default);
    check(dassp::frob_diff(out_default, G) < 1e-12,
          "default precondition_gradient is identity",
          dassp::frob_diff(out_default, G));
    // Enabled: chi0 response in the H eigenbasis.
    const double reg = 1e-8;
    m.set_metric(true, reg);
    Mat out_metric;
    m.precondition_gradient(Y, G, out_metric);
    Mat Hc = dassp::zero_mat(3);
    Hc[0][1] = cd(1.0, 0.0);
    Hc[1][0] = cd(1.0, 0.0);
    Hc[2][2] = cd(2.0, 0.0);
    const Mat ref = dassp::response_metric_apply(Hc, Y, G, reg);
    check(dassp::frob_diff(out_metric, ref) < 1e-12,
          "enabled precondition_gradient matches chi0",
          dassp::frob_diff(out_metric, ref));

    // Solver branch: no constraints + top eigenprojector warm start -> the
    // metric path runs and converges immediately (trivial fixed point).
    dassp::ModelProblem m2(H, 0.0, 1);
    m2.set_constraints({}, {});
    m2.set_metric(true, reg);
    dassp::DasspSolver s(&m2);
    dassp::DasspParams prm;
    prm.max_iter = 5;
    prm.use_metric = true;
    const dassp::DasspDiagnostics d = s.run(prm);
    check(d.converged && d.feas < 1e-10,
          "solver use_metric branch runs and converges on trivial model",
          static_cast<double>(d.iters));
}

void test_diagonal_occupation_response()
{
    std::printf("16. finite-temperature diagonal occupation response\n");
    const Mat H = dassp::diag_real({0.0, 1.0, 2.0});
    const Mat Y = dassp::diag_real({0.8, 0.5, 0.2});
    Mat G = dassp::zero_mat(3);
    G[0][0] = cd(1.0, 0.0);
    G[1][1] = cd(2.0, 0.0);
    G[2][2] = cd(0.0, 0.0);
    const double T = 0.5;
    const double f[3] = {0.8, 0.5, 0.2};
    const double g[3] = {f[0] * (1.0 - f[0]) / T, f[1] * (1.0 - f[1]) / T,
                         f[2] * (1.0 - f[2]) / T};
    const double sum_g = g[0] + g[1] + g[2];
    const double dmu = (g[0] * 1.0 + g[1] * 2.0 + g[2] * 0.0) / sum_g;
    const Mat R = dassp::response_metric_apply(H, Y, G, 0.0, T);
    double max_err = 0.0;
    for (int i = 0; i < 3; ++i)
    {
        const double expected = g[i] * (std::real(G[i][i]) - dmu);
        max_err = std::max(max_err, std::abs(R[i][i].real() - expected));
    }
    check(max_err < 1e-12, "diagonal response R_ii = g_i (G_ii - dmu)", max_err);
    const double trR = std::real(dassp::herm_trace(dassp::identity_mat(3), R));
    check(std::abs(trR) < 1e-12, "fixed-N diagonal response has Tr(R)=0", trR);
    const double gr = dassp::herm_trace(G, R);
    check(gr > 0.0, "diagonal response is a descent direction", gr);
    // Branch check: zero temperature (metallic occupancy derivative disabled)
    // must drop the diagonal response for a purely diagonal gradient.
    const Mat R0 = dassp::response_metric_apply(H, Y, G, 0.0, 0.0);
    check(dassp::frob_diff(R0, dassp::zero_mat(3)) < 1e-12,
          "temperature <= 0 disables diagonal occupation response",
          dassp::frob_diff(R0, dassp::zero_mat(3)));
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
    test_response_metric();
    test_response_metric_regularization();
    test_response_metric_generalized();
    test_tangent_and_retraction();
    test_trace_constraint_projection();
    test_model_metric_hook();
    test_diagonal_occupation_response();

    std::printf("\n%s (%d failure%s)\n", failures == 0 ? "ALL PASS" : "FAILED",
                failures, failures == 1 ? "" : "s");
    return failures == 0 ? 0 : 1;
}
