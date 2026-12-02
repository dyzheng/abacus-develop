/**
 * @file dassp_projection_test.cpp
 * @brief Standalone self-test of the DASSP projection/dual core (M3a).
 *
 * No ABACUS/gtest dependency:
 *   g++ -std=c++14 -O2 -I source tools/dassp_projection_test.cpp -o /tmp/dpt
 *   /tmp/dpt
 *
 * Checks:
 *   1. well-conditioned solve is exact;
 *   2. a near-singular Gram: the plain solve explodes, the rank-revealing solve
 *      bounds mu and leaves the infeasible component as an explicit residual;
 *   3. gauge_fix removes the partition-of-unity common shift;
 *   4. adapt_beta stiffens/softens on the documented residual trends.
 */
#include <cmath>
#include <cstdio>
#include <vector>

#include "source_estate/module_mbis_alm/dassp_projection.h"

using namespace mbis_alm;

namespace
{
int failures = 0;

void check(const bool cond, const char* name, const double value = 0.0)
{
    std::printf("  [%s] %s (value=%.3e)\n", cond ? "PASS" : "FAIL", name, value);
    // Branch: count a failed assertion.
    if (!cond)
    {
        ++failures;
    }
}

std::vector<std::vector<double>> matmul(const std::vector<std::vector<double>>& A,
                                        const std::vector<std::vector<double>>& B)
{
    const int n = static_cast<int>(A.size());
    const int k = static_cast<int>(B.size());
    const int m = static_cast<int>(B[0].size());
    std::vector<std::vector<double>> C(n, std::vector<double>(m, 0.0));
    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j < m; ++j)
        {
            for (int p = 0; p < k; ++p)
            {
                C[i][j] += A[i][p] * B[p][j];
            }
        }
    }
    return C;
}

} // namespace

int main()
{
    // ---- 1. well-conditioned exact solve ----
    std::printf("1. identity solve\n");
    {
        const std::vector<std::vector<double>> M{{1.0, 0.0, 0.0},
                                                 {0.0, 1.0, 0.0},
                                                 {0.0, 0.0, 1.0}};
        const std::vector<double> rhs{1.0, 2.0, 3.0};
        const GramSolveResult r = solve_gram_symmetric(M, rhs, 0.0);
        check(std::abs(r.mu[0] - 1.0) < 1e-12 && std::abs(r.mu[2] - 3.0) < 1e-12,
              "mu == rhs", r.residual);
        check(r.residual < 1e-12, "residual ~ 0", r.residual);
        check(r.rank == 3, "full rank", r.rank);
    }

    // ---- 2. near-singular Gram (LICQ failure) ----
    std::printf("2. near-singular Gram\n");
    {
        // Q = rotation in the xy plane; eigenvalues {1e-7, 1, 1e-3}.
        const double c = 0.6, s = 0.8;
        const std::vector<std::vector<double>> Q{{c, -s, 0.0},
                                                 {s, c, 0.0},
                                                 {0.0, 0.0, 1.0}};
        const std::vector<std::vector<double>> Qt{{c, s, 0.0},
                                                  {-s, c, 0.0},
                                                  {0.0, 0.0, 1.0}};
        const std::vector<std::vector<double>> D{{1e-7, 0.0, 0.0},
                                                 {0.0, 1.0, 0.0},
                                                 {0.0, 0.0, 1e-3}};
        const std::vector<std::vector<double>> M = matmul(matmul(Q, D), Qt);
        // rhs has a 0.5 component along the near-null eigenvector (0.6, 0.8, 0).
        const std::vector<double> rhs{0.3, 0.4, 0.01};

        const GramSolveResult exact = solve_gram_symmetric(M, rhs, 0.0);
        const GramSolveResult trunc = solve_gram_symmetric(M, rhs, 1e-5);
        double exact_norm = 0.0, trunc_norm = 0.0;
        for (double v : exact.mu) exact_norm = std::max(exact_norm, std::abs(v));
        for (double v : trunc.mu) trunc_norm = std::max(trunc_norm, std::abs(v));

        check(exact_norm > 1e5, "plain solve explodes", exact_norm);
        check(trunc_norm < 1e3, "truncated solve bounded", trunc_norm);
        check(trunc.rank == 2, "truncated drops one direction", trunc.rank);
        // The dropped component is (v0 . rhs) v0 = 0.5*(0.6,0.8,0), whose
        // inf-norm (the residual metric) is 0.4.
        check(std::abs(trunc.residual - 0.4) < 1e-6,
              "residual == infeasible component (inf-norm)", trunc.residual);
    }

    // ---- 3. gauge fix ----
    std::printf("3. gauge fix\n");
    {
        const std::vector<double> mu{1.0, 2.0, 3.0};
        const std::vector<double> g = gauge_fix(mu);
        const bool ok = std::abs(g[0] + 1.0) < 1e-12 && std::abs(g[1]) < 1e-12
            && std::abs(g[2] - 1.0) < 1e-12;
        check(ok, "centered == [-1, 0, 1]", g[2]);
    }

    // ---- 4. beta adaptation ----
    std::printf("4. beta adaptation\n");
    {
        check(adapt_beta(1.0, 0.1, 1.0, 1.0) == 2.0,
              "r2 stalled + r1 improved -> raise beta");
        check(adapt_beta(1.0, 1.0, 1.0, 0.1) == 0.5,
              "r1 stalled + r2 improved -> lower beta");
        check(adapt_beta(1.0, 0.1, 1.0, 0.1) == 1.0,
              "both improving -> keep beta");
    }

    // ---- 5. cross-check on the real M2 grid Gram (sigma=60) ----
    // M_ab = int w_a w_b dV for the overlapping Gaussian fragments on the O3
    // cube; cond ~ 2.1e6.  Python (tools/mbis_dassp_licq.py, rcond=1e-6) gives
    // max|mu| = 5.5983e1 and residual = 4.9993e-1 for rhs = [-0.5, 0.5, 0].
    std::printf("5. real M2 grid Gram (sigma=60)\n");
    {
        const std::vector<std::vector<double>> M{
            {3.7538858624e+02, 3.7500152105e+02, 3.7519040072e+02},
            {3.7500152105e+02, 3.7461788311e+02, 3.7480210542e+02},
            {3.7519040072e+02, 3.7480210542e+02, 3.7499535129e+02}};
        const std::vector<double> rhs{-0.5, 0.5, 0.0};
        const GramSolveResult exact = solve_gram_symmetric(M, rhs, 0.0);
        const GramSolveResult trunc = solve_gram_symmetric(M, rhs, 1e-6);
        double exact_norm = 0.0, trunc_norm = 0.0;
        for (double v : exact.mu) exact_norm = std::max(exact_norm, std::abs(v));
        for (double v : trunc.mu) trunc_norm = std::max(trunc_norm, std::abs(v));
        check(exact_norm > 1e2, "plain solve large", exact_norm);
        check(std::abs(trunc_norm - 5.5983e1) < 5.0, "matches Python max|mu|",
              trunc_norm);
        check(std::abs(trunc.residual - 4.9993e-1) < 1e-3,
              "matches Python residual", trunc.residual);
    }

    std::printf("\n%s (%d failure%s)\n", failures == 0 ? "ALL PASS" : "FAILED",
                failures, failures == 1 ? "" : "s");
    return failures == 0 ? 0 : 1;
}
