/**
 * @file constraint_dassp_test.cpp
 * @brief Standalone self-test of the constraint-loop DASSP diagnostics (M3b).
 *
 *   g++ -std=c++14 -O2 -I source tools/constraint_dassp_test.cpp -o /tmp/cdt
 *   /tmp/cdt
 *
 * Checks the Gram build from per-constraint weights, the condition number, and
 * the rank-revealing residual on (a) three well-separated fragments and
 * (b) the measured M2 sigma=60 Gram.
 */
#include <cmath>
#include <cstdio>
#include <vector>

#include "source_estate/module_constraint/constraint_dassp.h"

using namespace constraint;

namespace
{
int failures = 0;

void check(const bool cond, const char* name, const double value = 0.0)
{
    std::printf("  [%s] %s (value=%.4e)\n", cond ? "PASS" : "FAIL", name, value);
    // Branch: tally a failed assertion.
    if (!cond)
    {
        ++failures;
    }
}

// Three normalized 1-D Gaussian fragments on [0,1].
std::vector<std::vector<double>> gaussian_cw(const int n, const double sigma)
{
    const double centers[3] = {0.15, 0.5, 0.85};
    std::vector<std::vector<double>> g(3, std::vector<double>(n, 0.0));
    for (int a = 0; a < 3; ++a)
    {
        for (int i = 0; i < n; ++i)
        {
            const double x = (i + 0.5) / n;
            const double d = x - centers[a];
            g[a][i] = std::exp(-d * d / (2.0 * sigma * sigma));
        }
    }
    std::vector<std::vector<double>> w(3, std::vector<double>(n, 0.0));
    for (int i = 0; i < n; ++i)
    {
        const double s = g[0][i] + g[1][i] + g[2][i];
        for (int a = 0; a < 3; ++a)
        {
            w[a][i] = (s > 1e-300) ? g[a][i] / s : 0.0;
        }
    }
    return w;
}

} // namespace

int main()
{
    const int n = 300;
    const double dV = 1.0 / n;

    // ---- 1. well-separated fragments: well conditioned, residual representable ----
    std::printf("1. well-separated fragments (sigma=0.03)\n");
    {
        const auto cw = gaussian_cw(n, 0.03);
        const auto M = dassp_local_gram(cw, dV);
        const double cond = dassp_condition(M);
        const std::vector<double> Q{0.0, 0.0, 0.0};
        const std::vector<double> target{-0.5, 0.5, 0.0};
        const std::vector<double> mu{1.0, 2.0, 3.0};
        const DasspDiagnostics d = dassp_diagnose(M, Q, target, mu, 1e-6);
        check(cond < 1e2, "cond small", cond);
        check(d.rank == 3, "full rank", d.rank);
        check(d.dropped_residual < 1e-6, "residual representable", d.dropped_residual);
        check(std::abs(d.mu_gauge[0] + 1.0) < 1e-12
                  && std::abs(d.mu_gauge[2] - 1.0) < 1e-12,
              "gauge mu == [-1,0,1]", d.mu_gauge[2]);
    }

    // ---- 2. overlapping fragments: ill conditioned, residual partly dropped ----
    std::printf("2. overlapping fragments (sigma=2.0)\n");
    {
        const auto cw = gaussian_cw(n, 2.0);
        const auto M = dassp_local_gram(cw, dV);
        const double cond = dassp_condition(M);
        const std::vector<double> Q{0.0, 0.0, 0.0};
        const std::vector<double> target{-0.5, 0.5, 0.0};
        const std::vector<double> mu{1.0, 2.0, 3.0};
        const DasspDiagnostics d = dassp_diagnose(M, Q, target, mu, 1e-6);
        check(cond > 1e3, "cond large", cond);
        check(d.dropped_residual > 1e-3, "residual partially unrepresentable",
              d.dropped_residual);
    }

    // ---- 3. measured M2 sigma=60 Gram: cond ~ 2.1e6, residual ~ 0.4999 ----
    std::printf("3. measured M2 Gram (sigma=60)\n");
    {
        const std::vector<std::vector<double>> M{
            {3.7538858624e+02, 3.7500152105e+02, 3.7519040072e+02},
            {3.7500152105e+02, 3.7461788311e+02, 3.7480210542e+02},
            {3.7519040072e+02, 3.7480210542e+02, 3.7499535129e+02}};
        const double cond = dassp_condition(M);
        const std::vector<double> Q{0.0, 0.0, 0.0};
        const std::vector<double> target{-0.5, 0.5, 0.0};
        const std::vector<double> mu{1.0, 2.0, 3.0};
        const DasspDiagnostics d = dassp_diagnose(M, Q, target, mu, 1e-6);
        check(cond > 1e5 && cond < 1e7, "cond matches M2 (~2.1e6)", cond);
        check(d.rank == 2, "one direction dropped", d.rank);
        check(std::abs(d.dropped_residual - 0.4999) < 1e-3,
              "residual matches M2 (~0.4999)", d.dropped_residual);
    }

    std::printf("\n%s (%d failure%s)\n", failures == 0 ? "ALL PASS" : "FAILED",
                failures, failures == 1 ? "" : "s");
    return failures == 0 ? 0 : 1;
}
