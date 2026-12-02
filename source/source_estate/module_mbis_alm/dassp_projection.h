#ifndef MODULE_MBIS_ALM_DASSP_PROJECTION_H
#define MODULE_MBIS_ALM_DASSP_PROJECTION_H

/**
 * @file dassp_projection.h
 * @brief Portable core of the DASSP Y-step projection and dual helpers.
 *
 * The DASSP Y step keeps feasibility exactly by projecting onto the affine set
 *     Tr(W_a Y) = b_a          <=>   M mu = rhs,  M_ab = Tr(W_a W_b)
 * (Su, Hu, Liu, Hu, arXiv:2608.05682, eqs. 4.4-4.5).  When the fragments overlap
 * heavily the constraint directions become nearly linearly dependent (LICQ
 * failure): the Gram M is ill-conditioned and a plain solve produces huge
 * multipliers and unphysical densities.  The rank-revealing (truncated-SVD)
 * solve keeps the controllable directions exact and leaves only the truly
 * infeasible component as an explicit residual.
 *
 * The multiplier of a partition-of-unity constraint set (sum_A W_A = I) is only
 * defined up to a common shift (adding c to every mu adds c*I to the effective
 * Hamiltonian, which leaves its eigenvectors invariant).  gauge_fix() removes
 * that free shift for reporting and comparison.
 *
 * Header-only, STL-only, so it can be unit-tested without the ABACUS build and
 * later called from the constraint loop (M3b).
 */

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

namespace mbis_alm
{

/// Symmetric Jacobi eigen-decomposition (A = V diag(ev) V^T). Small m only.
inline void jacobi_eigh(std::vector<std::vector<double>> A,
                        std::vector<double>& ev,
                        std::vector<std::vector<double>>& V,
                        const int max_sweeps = 100,
                        const double tol = 1e-14)
{
    const int m = static_cast<int>(A.size());
    V.assign(m, std::vector<double>(m, 0.0));
    for (int i = 0; i < m; ++i)
    {
        V[i][i] = 1.0;
    }
    for (int sweep = 0; sweep < max_sweeps; ++sweep)
    {
        double off = 0.0;
        for (int p = 0; p < m; ++p)
        {
            for (int q = p + 1; q < m; ++q)
            {
                off += A[p][q] * A[p][q];
            }
        }
        // Branch: converged when the off-diagonal block is negligible.
        if (off < tol * tol)
        {
            break;
        }
        for (int p = 0; p < m; ++p)
        {
            for (int q = p + 1; q < m; ++q)
            {
                // Branch: skip a pair already (numerically) diagonal.
                if (std::abs(A[p][q]) < 1e-300)
                {
                    continue;
                }
                const double theta = (A[q][q] - A[p][p]) / (2.0 * A[p][q]);
                const double t = (theta >= 0.0 ? 1.0 : -1.0)
                    / (std::abs(theta) + std::sqrt(theta * theta + 1.0));
                const double c = 1.0 / std::sqrt(t * t + 1.0);
                const double s = t * c;
                for (int k = 0; k < m; ++k)
                {
                    const double akp = A[k][p];
                    const double akq = A[k][q];
                    A[k][p] = c * akp - s * akq;
                    A[k][q] = s * akp + c * akq;
                }
                for (int k = 0; k < m; ++k)
                {
                    const double apk = A[p][k];
                    const double aqk = A[q][k];
                    A[p][k] = c * apk - s * aqk;
                    A[q][k] = s * apk + c * aqk;
                }
                for (int k = 0; k < m; ++k)
                {
                    const double vkp = V[k][p];
                    const double vkq = V[k][q];
                    V[k][p] = c * vkp - s * vkq;
                    V[k][q] = s * vkp + c * vkq;
                }
            }
        }
    }
    ev.assign(m, 0.0);
    for (int i = 0; i < m; ++i)
    {
        ev[i] = A[i][i];
    }
}

struct GramSolveResult
{
    std::vector<double> mu;
    double residual = 0.0;  ///< ||M mu - rhs||_inf (infeasible component when truncated)
    int rank = 0;           ///< number of kept (controllable) directions
};

/**
 * @brief Solve M mu = rhs for a symmetric M.
 *
 * rcond <= 0: keep every direction (exact solve; singular directions blow up).
 * rcond  > 0: drop |lambda| < rcond * max|lambda| (rank-revealing truncated
 *             inverse); the dropped component shows up in result.residual.
 */
inline GramSolveResult solve_gram_symmetric(
    const std::vector<std::vector<double>>& M,
    const std::vector<double>& rhs,
    const double rcond = 0.0)
{
    const int m = static_cast<int>(rhs.size());
    GramSolveResult out;
    out.mu.assign(m, 0.0);
    if (m == 0)
    {
        out.rank = 0;
        return out;
    }

    std::vector<double> ev;
    std::vector<std::vector<double>> V;
    jacobi_eigh(M, ev, V);

    double lmax = 0.0;
    for (int i = 0; i < m; ++i)
    {
        lmax = std::max(lmax, std::abs(ev[i]));
    }
    double threshold = 1e-300;
    // Branch: rank-revealing mode enables the relative singular-value cut.
    if (rcond > 0.0)
    {
        threshold = rcond * lmax;
    }

    // mu = V diag(1/lambda_kept) V^T rhs.
    std::vector<double> proj(m, 0.0);
    for (int i = 0; i < m; ++i)
    {
        double s = 0.0;
        for (int k = 0; k < m; ++k)
        {
            s += V[k][i] * rhs[k];
        }
        proj[i] = s;
    }
    out.rank = 0;
    for (int i = 0; i < m; ++i)
    {
        // Branch: keep only controllable directions.
        if (std::abs(ev[i]) > threshold && std::abs(ev[i]) > 0.0)
        {
            proj[i] /= ev[i];
            ++out.rank;
        }
        else
        {
            proj[i] = 0.0;
        }
    }
    for (int k = 0; k < m; ++k)
    {
        double s = 0.0;
        for (int i = 0; i < m; ++i)
        {
            s += V[k][i] * proj[i];
        }
        out.mu[k] = s;
    }

    // residual = M mu - rhs
    out.residual = 0.0;
    for (int i = 0; i < m; ++i)
    {
        double s = 0.0;
        for (int j = 0; j < m; ++j)
        {
            s += M[i][j] * out.mu[j];
        }
        out.residual = std::max(out.residual, std::abs(s - rhs[i]));
    }
    return out;
}

/// Remove the free common shift of a partition-of-unity multiplier vector.
inline std::vector<double> gauge_fix(const std::vector<double>& mu)
{
    const int m = static_cast<int>(mu.size());
    std::vector<double> out(m, 0.0);
    if (m == 0)
    {
        return out;
    }
    double mean = 0.0;
    for (int i = 0; i < m; ++i)
    {
        mean += mu[i];
    }
    mean /= m;
    for (int i = 0; i < m; ++i)
    {
        out[i] = mu[i] - mean;
    }
    return out;
}

/**
 * @brief Penalty adaptation from the two DASSP residuals.
 *
 * r1 = stationarity/alignment residual, r2 = feasibility residual.  r2 stalling
 * while r1 still drops -> increase beta; r1 stalling while r2 is fine ->
 * decrease beta.  Returns a multiplicative factor in [0.5, 2.0].
 */
inline double adapt_beta(const double r1_prev, const double r1,
                         const double r2_prev, const double r2)
{
    const double eps = 1e-300;
    const double r1_gain = (r1_prev + eps) / (r1 + eps);  // >1 means improved
    const double r2_gain = (r2_prev + eps) / (r2 + eps);
    // Branch: feasibility stalled, stationarity improved -> stiffen (raise beta).
    if (r2_gain < 1.01 && r1_gain > 1.1)
    {
        return 2.0;
    }
    // Branch: stationarity stalled, feasibility improved -> soften (lower beta).
    if (r1_gain < 1.01 && r2_gain > 1.1)
    {
        return 0.5;
    }
    // Branch: both (or neither) improving -> keep the current penalty.
    return 1.0;
}

} // namespace mbis_alm

#endif
