#ifndef CONSTRAINT_DASSP_H
#define CONSTRAINT_DASSP_H

/**
 * @file constraint_dassp.h
 * @brief Diagnostic / projection helpers connecting the DASSP core to the
 *        real-space constraint weights.
 *
 * M3b (diagnostic-only first stage).  The constraint Gram is built from the
 * same per-constraint weight field the observer integrates,
 *     M_ab = int w_a(r) w_b(r) dr = dV * sum_ir cw_a[ir] cw_b[ir],
 * so the LICQ conditioning reported here is exactly the one the Y-step
 * projection M mu = -c would see.  The combined solve / gauge / rank reveal
 * lives in module_mbis_alm/dassp_projection.h (M3a).
 *
 * This header is header-only and STL-only (beyond the M3a core), so it can be
 * unit-tested standalone; the caller is responsible for the MPI pool reduction
 * of the Gram entries (the observer uses the same reduce_pool on Q).
 */

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

#include "source_estate/module_mbis_alm/dassp_projection.h"

namespace constraint
{

struct DasspDiagnostics
{
    double cond = 0.0;                 ///< cond(M); inf when exactly singular
    int rank = 0;                      ///< controllable directions kept (rcond)
    double dropped_residual = 0.0;     ///< ||M mu - rhs||_inf for rhs = t - Q
    std::vector<double> mu_gauge;      ///< current mu with its mean removed
};

/// Local (rank) part of M_ab; the caller pool-reduces the entries.
inline std::vector<std::vector<double>> dassp_local_gram(
    const std::vector<std::vector<double>>& cw, const double dV)
{
    const int m = static_cast<int>(cw.size());
    std::vector<std::vector<double>> M(m, std::vector<double>(m, 0.0));
    // Branch: no constraints -> empty Gram.
    if (m == 0)
    {
        return M;
    }
    const std::size_t n = cw[0].size();
    for (int a = 0; a < m; ++a)
    {
        for (int b = a; b < m; ++b)
        {
            double s = 0.0;
            for (std::size_t ir = 0; ir < n; ++ir)
            {
                s += cw[a][ir] * cw[b][ir];
            }
            s *= dV;
            M[a][b] = s;
            M[b][a] = s;
        }
    }
    return M;
}

/// cond(M) from the symmetric eigenvalues (inf when a direction is exactly 0).
inline double dassp_condition(const std::vector<std::vector<double>>& M)
{
    const int m = static_cast<int>(M.size());
    // Branch: empty Gram has no condition number.
    if (m == 0)
    {
        return 0.0;
    }
    std::vector<double> ev;
    std::vector<std::vector<double>> V;
    mbis_alm::jacobi_eigh(M, ev, V);
    double lmax = 0.0;
    double lmin = std::numeric_limits<double>::infinity();
    for (int i = 0; i < m; ++i)
    {
        const double a = std::abs(ev[i]);
        lmax = std::max(lmax, a);
        lmin = std::min(lmin, a);
    }
    // Branch: exactly singular -> report infinity rather than a huge finite.
    if (lmin <= 0.0)
    {
        return std::numeric_limits<double>::infinity();
    }
    return lmax / lmin;
}

/**
 * @brief Diagnose the constraint Gram against the current residual.
 *
 * rhs = target - Q is the correction the affine projection would have to
 * supply.  A rank-revealing solve drops the directions the fragment overlap
 * makes uncontrollable; dropped_residual is the part that cannot be enforced
 * (the "not independently representable" signal of M2).  mu_gauge is the
 * partition-of-unity gauge-fixed multiplier, for reporting only.
 */
inline DasspDiagnostics dassp_diagnose(
    const std::vector<std::vector<double>>& M,
    const std::vector<double>& Q,
    const std::vector<double>& target,
    const std::vector<double>& mu,
    const double rcond)
{
    DasspDiagnostics out;
    const int m = static_cast<int>(M.size());
    // Branch: no constraints -> nothing to diagnose.
    if (m == 0)
    {
        return out;
    }
    out.cond = dassp_condition(M);
    out.mu_gauge = mbis_alm::gauge_fix(mu);
    // Guard: Q/target must carry one entry per constraint.
    if (static_cast<int>(Q.size()) != m || static_cast<int>(target.size()) != m)
    {
        return out;
    }
    std::vector<double> rhs(m, 0.0);
    for (int a = 0; a < m; ++a)
    {
        rhs[a] = target[a] - Q[a];
    }
    const mbis_alm::GramSolveResult r
        = mbis_alm::solve_gram_symmetric(M, rhs, rcond);
    out.rank = r.rank;
    out.dropped_residual = r.residual;
    return out;
}

} // namespace constraint

#endif
