#ifndef DASSP_SOLVER_H
#define DASSP_SOLVER_H

/**
 * @file dassp_solver.h
 * @brief Self-contained, STL-only core of the DASSP single-loop ADMM.
 *
 * Implements the X/Y/Lambda three-step of Su, Hu, Liu, Hu (arXiv:2608.05682)
 * with update steps that match tools/mbis_dassp_explore.py::dassp, on dense
 * complex Hermitian matrices.  The problem-specific pieces (gradient, X step)
 * are supplied by a DasspProblem adapter, so this file stays independent of
 * LCAO.  One deliberate difference: the warm start is a single
 * xstep(grad(0)) followed by an affine projection, not the prototype's
 * fixed_point_projector, so trajectories may differ on the non-convex transient
 * (the fixed point / feasibility behavior is unchanged).
 *
 * The constraint Gram M_ab = Tr(W_a W_b) and rhs c_a = Tr(W_a G) are real for
 * Hermitian W_a/G, so the rank-revealing projection core in dassp_projection.h
 * is reused unchanged.
 *
 * Header-only so it can be unit-tested without the ABACUS build.
 */

#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <utility>
#include <vector>

#include "source_estate/module_mbis_alm/dassp_projection.h"

namespace dassp
{

using cd = std::complex<double>;
using Mat = std::vector<std::vector<cd>>;

/// Real part of Tr(A^H B) for row-major dense matrices.
/// For Hermitian A this equals Tr(A B).  Used for the constraint Gram
/// M_ab = Tr(W_a W_b) and the rhs c_a = Tr(W_a G).
inline double herm_trace(const Mat& A, const Mat& B)
{
    const int n = static_cast<int>(A.size());
    double s = 0.0;
    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j < n; ++j)
        {
            // A Hermitian: conj(A_ij) = A_ji, so this is Tr(A B) divided into
            // its real part (the only physically meaningful piece).
            s += std::real(std::conj(A[i][j]) * B[i][j]);
        }
    }
    return s;
}

/// Frobenius norm of the difference A - B.
inline double frob_diff(const Mat& A, const Mat& B)
{
    const int n = static_cast<int>(A.size());
    double s = 0.0;
    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j < n; ++j)
        {
            s += std::norm(A[i][j] - B[i][j]);
        }
    }
    return std::sqrt(s);
}

/// n x n zero matrix.
inline Mat zero_mat(const int n)
{
    return Mat(n, std::vector<cd>(n, cd(0.0, 0.0)));
}

/// Real diagonal matrix diag(d) embedded in the complex Mat type.
inline Mat diag_real(const std::vector<double>& d)
{
    const int n = static_cast<int>(d.size());
    Mat a(n, std::vector<cd>(n, cd(0.0, 0.0)));
    for (int i = 0; i < n; ++i)
    {
        a[i][i] = cd(d[i], 0.0);
    }
    return a;
}

/// Constraint value Tr(W_a Y) (real part).
inline double constraint_value(const Mat& W, const Mat& Y)
{
    return herm_trace(W, Y);
}

/// Identity matrix I_n (orthonormal metric for the matrix model).
inline Mat identity_mat(const int n)
{
    return diag_real(std::vector<double>(n, 1.0));
}

/**
 * @brief Eigen-decomposition of a dense Hermitian matrix via complex Jacobi.
 *
 * Returns ascending eigenvalues in @p ev; the columns of @p V are the matching
 * eigenvectors, so A V = V diag(ev) and A = V diag(ev) V^H.  A is taken by value
 * (it is destroyed in the sweep).  Only intended for small n (model n <= ~80).
 */
inline void herm_eigh(Mat A, std::vector<double>& ev, Mat& V)
{
    const int n = static_cast<int>(A.size());
    V.assign(n, std::vector<cd>(n, cd(0.0, 0.0)));
    for (int i = 0; i < n; ++i)
    {
        V[i][i] = cd(1.0, 0.0);
    }
    ev.assign(n, 0.0);
    // Branch: nothing to diagonalize for an empty matrix.
    if (n == 0)
    {
        return;
    }

    const int max_sweeps = 100;
    const double tol = 1e-14;
    for (int sweep = 0; sweep < max_sweeps; ++sweep)
    {
        double off = 0.0;
        for (int p = 0; p < n; ++p)
        {
            for (int q = p + 1; q < n; ++q)
            {
                off += std::norm(A[p][q]);
            }
        }
        // Branch: converged once the off-diagonal mass is negligible.
        if (off < tol * tol)
        {
            break;
        }

        bool rotated = false;
        for (int p = 0; p < n; ++p)
        {
            for (int q = p + 1; q < n; ++q)
            {
                const cd z = A[p][q];
                const double r = std::abs(z);
                // Branch: skip a pair that is already numerically diagonal.
                if (r < 1e-300)
                {
                    continue;
                }
                const double a = A[p][p].real();
                const double b = A[q][q].real();
                // Phase that makes the (p,q) entry real and positive.
                const cd phase = z / r;
                // Real Jacobi angle for the 2x2 symmetric block [[a,r],[r,b]].
                const double theta = (b - a) / (2.0 * r);
                const double t = (theta >= 0.0 ? 1.0 : -1.0)
                    / (std::abs(theta) + std::sqrt(theta * theta + 1.0));
                const double c = 1.0 / std::sqrt(t * t + 1.0);
                const double s = t * c;
                // Combined 2x2 unitary G = Phi * M with Phi = diag(phase, 1)
                // and M = [[c, s], [-s, c]]; G^H A G zeroes the (p,q) entry.
                const cd g00 = phase * c;
                const cd g01 = phase * s;
                const cd g10 = cd(-s, 0.0);
                const cd g11 = cd(c, 0.0);
                // Right-multiply A by G (update columns p, q).
                for (int k = 0; k < n; ++k)
                {
                    const cd ap = A[k][p];
                    const cd aq = A[k][q];
                    A[k][p] = ap * g00 + aq * g10;
                    A[k][q] = ap * g01 + aq * g11;
                }
                // Left-multiply by G^H (update rows p, q).
                for (int k = 0; k < n; ++k)
                {
                    const cd bp = A[p][k];
                    const cd bq = A[q][k];
                    A[p][k] = std::conj(g00) * bp + std::conj(g10) * bq;
                    A[q][k] = std::conj(g01) * bp + std::conj(g11) * bq;
                }
                // Accumulate eigenvectors: V <- V G.
                for (int k = 0; k < n; ++k)
                {
                    const cd vp = V[k][p];
                    const cd vq = V[k][q];
                    V[k][p] = vp * g00 + vq * g10;
                    V[k][q] = vp * g01 + vq * g11;
                }
                rotated = true;
            }
        }
        // Branch: a sweep with no rotation means A is already diagonal.
        if (!rotated)
        {
            break;
        }
    }

    for (int i = 0; i < n; ++i)
    {
        ev[i] = A[i][i].real();
    }
    // Sort eigenvalues ascending and keep the eigenvectors aligned with them.
    std::vector<int> idx(n);
    for (int i = 0; i < n; ++i)
    {
        idx[i] = i;
    }
    std::sort(idx.begin(), idx.end(), [&ev](const int x, const int y) {
        return ev[x] < ev[y];
    });
    std::vector<double> ev_sorted(n);
    Mat V_sorted(n, std::vector<cd>(n, cd(0.0, 0.0)));
    for (int k = 0; k < n; ++k)
    {
        ev_sorted[k] = ev[idx[k]];
        for (int i = 0; i < n; ++i)
        {
            V_sorted[i][k] = V[i][idx[k]];
        }
    }
    ev.swap(ev_sorted);
    V.swap(V_sorted);
}

/**
 * @brief Cholesky factorization S = L L^H of a Hermitian positive-definite S.
 *
 * Returns false when a pivot is non-positive (S not numerically PD). A tiny
 * relative regularization is applied to the diagonal so an overlap matrix with
 * round-off eigenvalues near zero still factorizes; the caller should treat a
 * false return as "metric unreliable".
 */
inline bool cholesky_lower(const Mat& S, Mat& L, const double reg = 1e-12)
{
    const int n = static_cast<int>(S.size());
    L.assign(n, std::vector<cd>(n, cd(0.0, 0.0)));
    double trace = 0.0;
    for (int i = 0; i < n; ++i)
    {
        trace += S[i][i].real();
    }
    const double floor = (trace > 0.0 ? reg * trace / n : reg);
    for (int j = 0; j < n; ++j)
    {
        double d = S[j][j].real();
        for (int k = 0; k < j; ++k)
        {
            d -= std::norm(L[j][k]);
        }
        // Branch: a tiny/negative pivot means S is at best semi-definite; nudge
        // it by a fraction of the average diagonal so a genuine round-off zero
        // still factorizes, but leave well-conditioned pivots untouched (so an
        // exact S = I stays exact and does not bias the eigenpairs).
        if (d <= floor)
        {
            d += floor;
        }
        // Branch: still non-positive after the nudge -> S is not PD; refuse.
        if (d <= 0.0)
        {
            return false;
        }
        L[j][j] = cd(std::sqrt(d), 0.0);
        // Branch: fill the strictly lower column j (S = L L^H).
        for (int i = j + 1; i < n; ++i)
        {
            cd s = S[i][j];
            for (int k = 0; k < j; ++k)
            {
                s -= L[i][k] * std::conj(L[j][k]);
            }
            L[i][j] = s / L[j][j];
        }
    }
    return true;
}

/// @brief Solve L X = B (forward substitution), L lower-triangular.
inline Mat forward_solve_lower(const Mat& L, const Mat& B)
{
    const int n = static_cast<int>(L.size());
    const int m = (n > 0 ? static_cast<int>(B[0].size()) : 0);
    Mat X(n, std::vector<cd>(m, cd(0.0, 0.0)));
    for (int col = 0; col < m; ++col)
    {
        for (int i = 0; i < n; ++i)
        {
            cd s = B[i][col];
            for (int k = 0; k < i; ++k)
            {
                s -= L[i][k] * X[k][col];
            }
            X[i][col] = s / L[i][i];
        }
    }
    return X;
}

/// @brief Solve L^H X = B (back substitution), L lower-triangular.
inline Mat back_solve_lower_herm(const Mat& L, const Mat& B)
{
    const int n = static_cast<int>(L.size());
    const int m = (n > 0 ? static_cast<int>(B[0].size()) : 0);
    Mat X(n, std::vector<cd>(m, cd(0.0, 0.0)));
    for (int col = 0; col < m; ++col)
    {
        for (int i = n - 1; i >= 0; --i)
        {
            cd s = B[i][col];
            for (int k = i + 1; k < n; ++k)
            {
                s -= std::conj(L[k][i]) * X[k][col];
            }
            X[i][col] = s / std::conj(L[i][i]);
        }
    }
    return X;
}

/**
 * @brief Generalized Hermitian eigenproblem A X = S X diag(ev), S>0.
 *
 * Reduces to the standard problem via the Cholesky factor S = L L^H:
 *   C = L^{-1} A L^{-H},  eigh(C) -> (ev, W),  X = L^{-H} W.
 * Eigenvectors are S-orthonormal (X^H S X = I). Returns false if S is not
 * positive definite (X, ev left empty).
 */
inline bool herm_eigh_generalized(const Mat& A, const Mat& S,
                                  std::vector<double>& ev, Mat& X)
{
    const int n = static_cast<int>(A.size());
    ev.clear();
    X.clear();
    // Branch: empty problem has nothing to solve.
    if (n == 0)
    {
        return true;
    }
    Mat L;
    // Branch: S must be positive definite; otherwise the metric is unusable.
    if (!cholesky_lower(S, L))
    {
        return false;
    }
    // C = L^{-1} A L^{-H}. First M1 = L^{-1} A, then C = M1 L^{-H}.
    const Mat M1 = forward_solve_lower(L, A);
    // C = M1 L^{-H}  <=>  C^H = L^{-1} M1^H  <=>  C = (L^{-1} M1^H)^H.
    Mat M1h(n, std::vector<cd>(n, cd(0.0, 0.0)));
    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j < n; ++j)
        {
            M1h[i][j] = std::conj(M1[j][i]);
        }
    }
    const Mat R = forward_solve_lower(L, M1h);
    Mat C(n, std::vector<cd>(n, cd(0.0, 0.0)));
    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j < n; ++j)
        {
            C[i][j] = std::conj(R[j][i]);
        }
    }
    // Symmetrize to kill round-off asymmetry before Jacobi.
    for (int i = 0; i < n; ++i)
    {
        for (int j = i + 1; j < n; ++j)
        {
            const cd avg = 0.5 * (C[i][j] + std::conj(C[j][i]));
            C[i][j] = avg;
            C[j][i] = std::conj(avg);
        }
        C[i][i] = cd(C[i][i].real(), 0.0);
    }
    Mat W;
    herm_eigh(C, ev, W);
    // X = L^{-H} W.
    X = back_solve_lower_herm(L, W);
    return true;
}

/**
 * @brief Occupied projector from a generalized eigenproblem (metric S).
 *
 * Solves A X = S X diag(ev), takes the LARGEST p eigenvectors (Y is the
 * occupied projector, so its occupied modes are the largest eigenvectors of
 * A = Y + (1-delta)/beta*Lambda), and returns
 *   P  = sum_k w_k x_k x_k^H   (w defaults to 1 per occupied state),
 *   gap = ev[n-p] - ev[n-p-1]  (inf when p==n or p==0).
 * Centralizes the largest-p / gap / projector logic so the model and the LCAO
 * adapters share one tested implementation. Returns false if S is not PD.
 *
 * @param weights optional occupation weights (size p); empty -> all ones.
 */
inline bool occupied_projector(const Mat& A, const Mat& S, const int p,
                               Mat& X, Mat& P, double& gap,
                               const std::vector<double>& weights = {})
{
    std::vector<double> ev;
    Mat V;
    X.clear();
    P.clear();
    gap = 0.0;
    const int n = static_cast<int>(A.size());
    // Branch: S not positive definite -> the metric is unusable.
    if (!herm_eigh_generalized(A, S, ev, V))
    {
        return false;
    }
    // Branch: no occupied states -> empty projector, no gap.
    if (p <= 0)
    {
        gap = std::numeric_limits<double>::infinity();
        return true;
    }
    // Branch: full occupancy has no occupied/virtual gap.
    gap = (p < n) ? (ev[n - p] - ev[n - p - 1])
                  : std::numeric_limits<double>::infinity();
    X.assign(n, std::vector<cd>(p, cd(0.0, 0.0)));
    for (int i = 0; i < n; ++i)
    {
        for (int k = 0; k < p; ++k)
        {
            X[i][k] = V[i][n - p + k];
        }
    }
    P.assign(n, std::vector<cd>(n, cd(0.0, 0.0)));
    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j < n; ++j)
        {
            cd s = 0.0;
            for (int k = 0; k < p; ++k)
            {
                // Branch: apply the per-state occupation weight when supplied.
                const double w = weights.empty() ? 1.0 : weights[k];
                s += w * X[i][k] * std::conj(X[j][k]);
            }
            P[i][j] = s;
        }
    }
    return true;
}

/// Matrix product C = A B for dense matrices (no dimensions checked beyond
/// the inner size; returns an empty matrix when any dimension is zero).
inline Mat mat_mul(const Mat& A, const Mat& B)
{
    const int n = static_cast<int>(A.size());
    const int k = (n > 0) ? static_cast<int>(A[0].size()) : 0;
    const int m = (B.empty() ? 0 : static_cast<int>(B[0].size()));
    Mat C(n, std::vector<cd>(m, cd(0.0, 0.0)));
    // Branch: empty product has no entries to accumulate.
    if (n == 0 || k == 0 || m == 0)
    {
        return C;
    }
    for (int i = 0; i < n; ++i)
    {
        for (int l = 0; l < k; ++l)
        {
            const cd a = A[i][l];
            // Branch: skip exact zeros to keep model tests fast.
            if (a == cd(0.0, 0.0))
            {
                continue;
            }
            for (int j = 0; j < m; ++j)
            {
                C[i][j] += a * B[l][j];
            }
        }
    }
    return C;
}

/// Conjugate transpose A^H (returns an empty matrix for A empty).
inline Mat mat_conj_transpose(const Mat& A)
{
    const int n = static_cast<int>(A.size());
    const int m = (n > 0) ? static_cast<int>(A[0].size()) : 0;
    Mat out(m, std::vector<cd>(n, cd(0.0, 0.0)));
    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j < m; ++j)
        {
            out[j][i] = std::conj(A[i][j]);
        }
    }
    return out;
}

/// Hermitian symmetrization: H <- (H + H^H)/2.
inline void hermitian_symmetrize(Mat& H)
{
    const int n = static_cast<int>(H.size());
    for (int i = 0; i < n; ++i)
    {
        H[i][i] = cd(std::real(H[i][i]), 0.0);
        for (int j = i + 1; j < n; ++j)
        {
            const cd avg = 0.5 * (H[i][j] + std::conj(H[j][i]));
            H[i][j] = avg;
            H[j][i] = std::conj(avg);
        }
    }
}

/**
 * @brief Independent-particle density response metric chi_0 applied to G.
 *
 * Diagonalizes the Hermitian one-particle operator H (eigenvalues ev, columns
 * of V) and reads occupations f_i from the diagonal of Y in that eigenbasis.
 * Returns R(G) with matrix elements in the H eigenbasis
 *
 *   [R(G)]_ij = (f_i - f_j) / (ev_j - ev_i) * G_ij   (i != j),
 *   [R(G)]_ii = 0.
 *
 * This is the missing "Fock -> density" metric: the descent step is
 * Y <- Y - eta * R(G), so eta is dimensionless while R(G) has the units of a
 * density response (G [Ry] divided by ev [Ry]). Degenerate pairs are
 * regularized with a denominator floor eps_reg (0 = no regularization).
 *
 * Finite-temperature / metallic extension (temperature > 0): adds the diagonal
 * occupation response at fixed electron number,
 *
 *   g_i = f_i (1 - f_i) / temperature   (Fermi-Dirac -df/deps),
 *   dmu = sum_i g_i G_ii / sum_i g_i,
 *   [R(G)]_ii = g_i (G_ii - dmu),
 *
 * so sum_i [R(G)]_ii = 0 (number conservation) and
 * <G,R(G)>_diag = sum_i g_i (G_ii - dmu)^2 >= 0. With temperature <= 0 only
 * the orbital-rotation (occupied-virtual) response is kept (integer T=0 case).
 */
inline Mat response_metric_apply(const Mat& H, const Mat& Y, const Mat& G,
                                 const double eps_reg = 0.0,
                                 const double temperature = 0.0)
{
    const int n = static_cast<int>(H.size());
    Mat out = zero_mat(n);
    // Branch: nothing to transform for an empty matrix.
    if (n == 0)
    {
        return out;
    }
    std::vector<double> ev;
    Mat V;
    herm_eigh(H, ev, V);
    const Mat Vh = mat_conj_transpose(V);
    const Mat Gt = mat_mul(Vh, mat_mul(G, V));
    const Mat Yt = mat_mul(Vh, mat_mul(Y, V));
    std::vector<double> occ(n, 0.0);
    for (int i = 0; i < n; ++i)
    {
        occ[i] = std::real(Yt[i][i]);
    }
    Mat Rt = zero_mat(n);
    for (int i = 0; i < n; ++i)
    {
        for (int j = i + 1; j < n; ++j)
        {
            double dE = ev[j] - ev[i];
            // Branch: regularize near-degenerate denominators when requested.
            // The floor keeps a fixed positive orientation for the pair i<j,
            // and the Hermitian partner is filled from the same coefficient so
            // the response remains symmetric even at exact degeneracy.
            if (eps_reg > 0.0 && std::fabs(dE) < eps_reg)
            {
                dE = (dE < 0.0 ? -eps_reg : eps_reg);
            }
            // Branch: exactly zero denominator without regularization -> drop.
            if (std::fabs(dE) < 1e-300)
            {
                continue;
            }
            const double coef = (occ[i] - occ[j]) / dE;
            Rt[i][j] = coef * Gt[i][j];
            Rt[j][i] = std::conj(Rt[i][j]);
        }
    }
    // Branch: finite-temperature diagonal occupation response with fixed-N
    // projection; disabled at zero temperature (integer occupations).
    if (temperature > 0.0)
    {
        std::vector<double> g(n, 0.0);
        double sum_g = 0.0;
        for (int i = 0; i < n; ++i)
        {
            const double f = std::min(1.0, std::max(0.0, occ[i]));
            g[i] = f * (1.0 - f) / temperature;
            sum_g += g[i];
        }
        // Branch: only project when at least one level has finite occupation
        // derivative (otherwise there is no diagonal metallic response).
        if (sum_g > 1e-300)
        {
            double num = 0.0;
            for (int i = 0; i < n; ++i)
            {
                num += g[i] * std::real(Gt[i][i]);
            }
            const double dmu = num / sum_g;
            for (int i = 0; i < n; ++i)
            {
                Rt[i][i] = cd(g[i] * (std::real(Gt[i][i]) - dmu), 0.0);
            }
        }
    }
    out = mat_mul(V, mat_mul(Rt, Vh));
    hermitian_symmetrize(out);
    return out;
}

/**
 * @brief Generalized-metric version of response_metric_apply (S != I).
 *
 * Uses S = L L^H and the orthonormal representation
 *   H_tilde = L^{-1} H L^{-H},  G_tilde = L^{-1} G L^{-H},
 *   Y_tilde = L^H Y L,
 * applies response_metric_apply in the tilde basis, and transforms the
 * density response back as R_AO = L^{-H} R_tilde L^{-1}.
 * Returns false when S is not positive definite.
 */
inline bool response_metric_apply_generalized(const Mat& H, const Mat& S,
                                              const Mat& Y, const Mat& G,
                                              Mat& out, const double eps_reg = 0.0,
                                              const double temperature = 0.0)
{
    const int n = static_cast<int>(H.size());
    out.clear();
    // Branch: empty problem has an empty response.
    if (n == 0)
    {
        out = zero_mat(0);
        return true;
    }
    Mat L;
    // Branch: overlap must be positive definite for the generalized metric.
    if (!cholesky_lower(S, L))
    {
        return false;
    }
    // Operator/density-gradient transform: L^{-1} A L^{-H} for Hermitian A.
    auto to_tilde_op = [&](const Mat& A) {
        const Mat A1 = forward_solve_lower(L, A);
        return forward_solve_lower(L, mat_conj_transpose(A1));
    };
    // Density transform back: L^{-H} B L^{-1} for Hermitian B.
    auto from_tilde_density = [&](const Mat& Bt) {
        const Mat C = back_solve_lower_herm(L, Bt);
        return back_solve_lower_herm(L, mat_conj_transpose(C));
    };
    const Mat Ht = to_tilde_op(H);
    const Mat Gt = to_tilde_op(G);
    // Density transform forward: Y_tilde = L^H Y L.
    const Mat Lh = mat_conj_transpose(L);
    const Mat Yt = mat_mul(Lh, mat_mul(Y, L));
    const Mat Rt = response_metric_apply(Ht, Yt, Gt, eps_reg, temperature);
    out = from_tilde_density(Rt);
    hermitian_symmetrize(out);
    return true;
}

/**
 * @brief χ0 metric applied directly in an S-orthonormal eigenbasis X.
 *
 * Avoids re-diagonalizing H in LCAO adiabatic loops: the caller supplies the
 * S-orthonormal eigenvectors X (columns) and eigenvalues ev of H, e.g. from
 * the generalized eigensolver. Matrix elements are
 *   G_eig = X^H G X,
 *   f_i   = [X^H S Y S X]_ii,
 * and the response is returned as X R_eig X^H. For an orthonormal S = I this
 * reduces to response_metric_apply(H,Y,G) in the eigenbasis of H.
 */
inline Mat response_metric_apply_s_basis(const Mat& X, const std::vector<double>& ev,
                                         const Mat& S, const Mat& Y, const Mat& G,
                                         const double eps_reg = 0.0,
                                         const double temperature = 0.0)
{
    const int n = static_cast<int>(X.size());
    Mat out = zero_mat(n);
    // Branch: empty basis has an empty response.
    if (n == 0)
    {
        return out;
    }
    const Mat Xh = mat_conj_transpose(X);
    const Mat G_eig = mat_mul(Xh, mat_mul(G, X));
    const Mat SX = mat_mul(S, X);
    const Mat SXh = mat_conj_transpose(SX);
    const Mat Y_eig = mat_mul(SXh, mat_mul(Y, SX));
    std::vector<double> occ(n, 0.0);
    for (int i = 0; i < n; ++i)
    {
        occ[i] = std::real(Y_eig[i][i]);
    }
    Mat R_eig = zero_mat(n);
    for (int i = 0; i < n; ++i)
    {
        for (int j = i + 1; j < n; ++j)
        {
            double dE = ev[j] - ev[i];
            // Branch: regularize near-degenerate denominators when requested.
            if (eps_reg > 0.0 && std::fabs(dE) < eps_reg)
            {
                dE = (dE < 0.0 ? -eps_reg : eps_reg);
            }
            // Branch: drop an exactly degenerate pair without regularization.
            if (std::fabs(dE) < 1e-300)
            {
                continue;
            }
            const double coef = (occ[i] - occ[j]) / dE;
            R_eig[i][j] = coef * G_eig[i][j];
            R_eig[j][i] = std::conj(R_eig[i][j]);
        }
    }
    // Branch: finite-temperature diagonal occupation response with fixed-N
    // projection (same form as response_metric_apply).
    if (temperature > 0.0)
    {
        std::vector<double> g(n, 0.0);
        double sum_g = 0.0;
        for (int i = 0; i < n; ++i)
        {
            const double f = std::min(1.0, std::max(0.0, occ[i]));
            g[i] = f * (1.0 - f) / temperature;
            sum_g += g[i];
        }
        // Branch: add the diagonal response only when it is nonzero.
        if (sum_g > 1e-300)
        {
            double num = 0.0;
            for (int i = 0; i < n; ++i)
            {
                num += g[i] * std::real(G_eig[i][i]);
            }
            const double dmu = num / sum_g;
            for (int i = 0; i < n; ++i)
            {
                R_eig[i][i] = cd(g[i] * (std::real(G_eig[i][i]) - dmu), 0.0);
            }
        }
    }
    out = mat_mul(X, mat_mul(R_eig, Xh));
    hermitian_symmetrize(out);
    return out;
}

/// Tangent-space (occupied-virtual) projection of a Hermitian gradient G at a
/// projector P (orthonormal basis): Q G P + P G Q with Q = I - P.
inline Mat tangent_projector_gradient(const Mat& G, const Mat& P)
{
    const int n = static_cast<int>(G.size());
    Mat Q = identity_mat(n);
    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j < n; ++j)
        {
            Q[i][j] -= P[i][j];
        }
    }
    const Mat QG = mat_mul(Q, G);
    const Mat PG = mat_mul(P, G);
    Mat out = zero_mat(n);
    const Mat QGP = mat_mul(QG, P);
    const Mat PGQ = mat_mul(PG, Q);
    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j < n; ++j)
        {
            out[i][j] = QGP[i][j] + PGQ[i][j];
        }
    }
    hermitian_symmetrize(out);
    return out;
}

/// Anti-Hermitian Grassmann generator for descent: P(eta)=e^{eta K} P e^{-eta K}
/// with K = P G Q - Q G P (so K = -(QGP-PGQ), K^H = -K).
inline Mat tangent_generator(const Mat& G, const Mat& P)
{
    const int n = static_cast<int>(G.size());
    Mat Q = identity_mat(n);
    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j < n; ++j)
        {
            Q[i][j] -= P[i][j];
        }
    }
    const Mat QGP = mat_mul(Q, mat_mul(G, P));
    const Mat PGQ = mat_mul(P, mat_mul(G, Q));
    Mat K = zero_mat(n);
    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j < n; ++j)
        {
            K[i][j] = PGQ[i][j] - QGP[i][j];
        }
    }
    return K;
}

/// Exponential of an anti-Hermitian K: A = i K is Hermitian, so
/// exp(K) = V diag(exp(-i ev)) V^H with A = V diag(ev) V^H.
inline Mat unitary_exp_antihermitian(const Mat& K)
{
    const int n = static_cast<int>(K.size());
    Mat A = zero_mat(n);
    const cd imag_unit(0.0, 1.0);
    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j < n; ++j)
        {
            A[i][j] = imag_unit * K[i][j];
        }
    }
    hermitian_symmetrize(A);
    std::vector<double> ev;
    Mat V;
    herm_eigh(A, ev, V);
    const Mat Vh = mat_conj_transpose(V);
    Mat D = zero_mat(n);
    for (int i = 0; i < n; ++i)
    {
        D[i][i] = std::polar(1.0, -ev[i]);
    }
    return mat_mul(V, mat_mul(D, Vh));
}

/// Unitary retraction D' = U D U^H with U = exp(K), preserving spectrum
/// (idempotency, trace and positivity of a density matrix).
inline Mat retract_unitary(const Mat& D, const Mat& K)
{
    const Mat U = unitary_exp_antihermitian(K);
    const Mat Uh = mat_conj_transpose(U);
    Mat out = mat_mul(U, mat_mul(D, Uh));
    hermitian_symmetrize(out);
    return out;
}

/**
 * @brief Abstract problem the ADMM solver drives.
 *
 * An adapter (matrix model or LCAO) supplies the pieces that depend on the
 * physics:
 *   build_gradient(Y, G): G = grad f(Y)  (model: H + U diag(Y); KS: Fock H(Y))
 *   xstep(A, X, P, gap):  X = occupied subspace of A, P = X w X^H,
 *                         gap = eps_p - eps_{p-1}
 *   precondition_gradient(Y, G, out): optional density-response metric R(G)
 *                         (default identity; e.g. chi_0 from response_metric_apply)
 */
class DasspProblem
{
  public:
    virtual ~DasspProblem() = default;
    virtual int n() const = 0;  ///< basis dimension
    virtual int p() const = 0;  ///< number of occupied states
    virtual const std::vector<Mat>& W() const = 0;   ///< constraint matrices
    virtual const std::vector<double>& b() const = 0;  ///< constraint targets
    virtual void build_gradient(const Mat& Y, Mat& G) = 0;
    virtual void xstep(const Mat& A, Mat& X, Mat& P, double& gap) = 0;
    virtual void precondition_gradient(const Mat& Y, const Mat& G, Mat& out) const
    {
        (void)Y;
        // Branch/default: identity metric preserves the original model.
        out = G;
    }
};

/// Euclidean projection of Y onto Tr(W_a Y) = b_a in the W-span direction.
/// c_a = Tr(W_a Y); rhs = b - c; mu = M^-1 rhs; Y += sum_a mu_a W_a.
inline void affine_project(Mat& Y,
                           const std::vector<Mat>& W,
                           const std::vector<double>& b,
                           const std::vector<std::vector<double>>& M,
                           const double rcond)
{
    const int m = static_cast<int>(W.size());
    // Branch: no constraints means Y is already feasible.
    if (m == 0)
    {
        return;
    }
    std::vector<double> rhs(m, 0.0);
    for (int a = 0; a < m; ++a)
    {
        rhs[a] = b[a] - herm_trace(W[a], Y);
    }
    const mbis_alm::GramSolveResult gs =
        mbis_alm::solve_gram_symmetric(M, rhs, rcond);
    const int n = static_cast<int>(Y.size());
    for (int a = 0; a < m; ++a)
    {
        for (int i = 0; i < n; ++i)
        {
            for (int j = 0; j < n; ++j)
            {
                Y[i][j] += gs.mu[a] * W[a][i][j];
            }
        }
    }
}

/// Apply the orthogonal projector (I - X X^H) to every column of V (n x q).
inline Mat apply_orth_proj(const Mat& X, const Mat& V)
{
    const int n = static_cast<int>(V.size());
    const int q = (n > 0) ? static_cast<int>(V[0].size()) : 0;
    const int p = (n > 0) ? static_cast<int>(X[0].size()) : 0;
    Mat out(n, std::vector<cd>(q, cd(0.0, 0.0)));
    // xhv = X^H V  (p x q), shared across rows.
    Mat xhv(p, std::vector<cd>(q, cd(0.0, 0.0)));
    for (int l = 0; l < p; ++l)
    {
        for (int c = 0; c < q; ++c)
        {
            cd s(0.0, 0.0);
            for (int j = 0; j < n; ++j)
            {
                s += std::conj(X[j][l]) * V[j][c];
            }
            xhv[l][c] = s;
        }
    }
    for (int i = 0; i < n; ++i)
    {
        for (int c = 0; c < q; ++c)
        {
            cd s = V[i][c];
            for (int l = 0; l < p; ++l)
            {
                s -= X[i][l] * xhv[l][c];
            }
            out[i][c] = s;
        }
    }
    return out;
}

/// Solve a Hermitian PSD system G mu = rhs via a rank-revealing eigen
/// pseudo-inverse (drops |lambda| < rcond*max|lambda|).  Small m only.
inline std::vector<cd> solve_herm_psd(Mat G, const std::vector<cd>& rhs,
                                      const double rcond)
{
    const int m = static_cast<int>(rhs.size());
    std::vector<cd> mu(m, cd(0.0, 0.0));
    // Branch: empty system has the trivial solution.
    if (m == 0)
    {
        return mu;
    }
    std::vector<double> ev;
    Mat V;
    herm_eigh(G, ev, V);
    double lmax = 0.0;
    for (int i = 0; i < m; ++i)
    {
        lmax = std::max(lmax, std::abs(ev[i]));
    }
    const double threshold = (rcond > 0.0) ? rcond * lmax : 0.0;
    // proj = V^H rhs, scaled by 1/lambda on the kept directions.
    std::vector<cd> proj(m, cd(0.0, 0.0));
    for (int i = 0; i < m; ++i)
    {
        cd s(0.0, 0.0);
        for (int k = 0; k < m; ++k)
        {
            s += std::conj(V[k][i]) * rhs[k];
        }
        // Branch: keep only numerically controllable directions.
        if (std::abs(ev[i]) > threshold && std::abs(ev[i]) > 0.0)
        {
            proj[i] = s / ev[i];
        }
        else
        {
            proj[i] = cd(0.0, 0.0);
        }
    }
    for (int k = 0; k < m; ++k)
    {
        cd s(0.0, 0.0);
        for (int i = 0; i < m; ++i)
        {
            s += V[k][i] * proj[i];
        }
        mu[k] = s;
    }
    return mu;
}

/**
 * @brief Prototype KKT stationarity residual.
 *
 * r1 = min_mu || (I - P)(grad(Y) + sum_a mu_a W_a) X ||_F, with P = X X^H and
 * mu a fresh least-squares fit of the constraint directions
 * (I - P) W_a X against -(I - P) grad(Y) X.  Mirrors
 * tools/mbis_dassp_explore.py::kkt_residual (diagnostic only).
 */
inline double kkt_residual(const Mat& F, const Mat& X,
                           const std::vector<Mat>& W)
{
    const int n = static_cast<int>(X.size());
    // Branch: no occupied columns -> no stationarity residual to measure.
    if (n == 0)
    {
        return 0.0;
    }
    const int p = static_cast<int>(X[0].size());
    // Branch: empty occupied subspace -> trivial residual.
    if (p == 0)
    {
        return 0.0;
    }
    const int m = static_cast<int>(W.size());
    // g = (I-P) F X ; A_a = (I-P) W_a X.
    Mat FX(n, std::vector<cd>(p, cd(0.0, 0.0)));
    for (int i = 0; i < n; ++i)
    {
        for (int c = 0; c < p; ++c)
        {
            cd s(0.0, 0.0);
            for (int j = 0; j < n; ++j)
            {
                s += F[i][j] * X[j][c];
            }
            FX[i][c] = s;
        }
    }
    const Mat g = apply_orth_proj(X, FX);
    std::vector<Mat> Acols(m);
    for (int a = 0; a < m; ++a)
    {
        Mat WX(n, std::vector<cd>(p, cd(0.0, 0.0)));
        for (int i = 0; i < n; ++i)
        {
            for (int c = 0; c < p; ++c)
            {
                cd s(0.0, 0.0);
                for (int j = 0; j < n; ++j)
                {
                    s += W[a][i][j] * X[j][c];
                }
                WX[i][c] = s;
            }
        }
        Acols[a] = apply_orth_proj(X, WX);
    }
    // Normal equations A^H A mu = -A^H g (m x m Hermitian PSD).
    Mat gram(m, std::vector<cd>(m, cd(0.0, 0.0)));
    std::vector<cd> rhs(m, cd(0.0, 0.0));
    for (int a = 0; a < m; ++a)
    {
        for (int b = 0; b < m; ++b)
        {
            cd s(0.0, 0.0);
            for (int i = 0; i < n; ++i)
            {
                for (int c = 0; c < p; ++c)
                {
                    s += std::conj(Acols[a][i][c]) * Acols[b][i][c];
                }
            }
            gram[a][b] = s;
        }
        cd s(0.0, 0.0);
        for (int i = 0; i < n; ++i)
        {
            for (int c = 0; c < p; ++c)
            {
                s += std::conj(Acols[a][i][c]) * g[i][c];
            }
        }
        rhs[a] = -s;
    }
    const std::vector<cd> mu = solve_herm_psd(gram, rhs, 1e-12);
    // res = g + sum_a mu_a A_a ; r1 = ||res||_F.
    double r1sq = 0.0;
    for (int i = 0; i < n; ++i)
    {
        for (int c = 0; c < p; ++c)
        {
            cd s = g[i][c];
            for (int a = 0; a < m; ++a)
            {
                s += mu[a] * Acols[a][i][c];
            }
            r1sq += std::norm(s);
        }
    }
    return std::sqrt(r1sq);
}

/// ADMM knobs, defaults matching the prototype.
struct DasspParams
{
    double beta = 20.0;
    double delta = 1e-10;
    double tau = 0.2;
    double eta_min = 1e-6;
    double eta_max = 10.0;
    int max_iter = 100;
    double feas_tol = 1e-6;
    double align_tol = 1e-6;
    double rcond = 1e-6;  ///< rank-revealing Gram; <= 0 -> exact solve
    bool bb = true;       ///< alternate Barzilai-Borwein step for eta
    bool use_metric = false;  ///< apply problem-supplied density response metric
};

/// Per-run diagnostics (gauge-fixed multiplier plus residuals for reporting).
struct DasspDiagnostics
{
    int iters = 0;
    int rank = 0;
    double feas = 1e300;
    double align = 1e300;
    double r1 = 1e300;
    double gap = 0.0;
    double eta = 0.0;
    bool converged = false;
    std::vector<double> mu;
};

/**
 * @brief DASSP single-loop solver (X/Y/Lambda ADMM).
 *
 * run() uses update steps matching tools/mbis_dassp_explore.py::dassp, but a
 * single-xstep warm start instead of the prototype's fixed_point_projector.
 * It holds the iterates Y_ (density) and Lam_ (dual) so callers can inspect
 * the final state.
 */
class DasspSolver
{
  public:
    explicit DasspSolver(DasspProblem* prob) : prob_(prob) {}

    DasspDiagnostics run(const DasspParams& prm);

    const Mat& Y() const { return Y_; }
    const Mat& Lambda() const { return Lam_; }

  private:
    DasspProblem* prob_;
    Mat Y_;
    Mat Lam_;
};

inline DasspDiagnostics DasspSolver::run(const DasspParams& prm)
{
    DasspDiagnostics diag;
    const int n = prob_->n();
    const std::vector<Mat>& W = prob_->W();
    const std::vector<double>& b = prob_->b();
    const int m = static_cast<int>(W.size());

    // Cache the constraint Gram M_ab = Tr(W_a W_b) once (fixed constraints).
    std::vector<std::vector<double>> M(m, std::vector<double>(m, 0.0));
    for (int a = 0; a < m; ++a)
    {
        for (int c = 0; c < m; ++c)
        {
            M[a][c] = herm_trace(W[a], W[c]);
        }
    }

    // Initial feasible density: the occupied (largest-p) projector of
    // grad f(0), then projected onto the affine constraint set.
    Mat G_init;
    Mat X_init;
    Mat P_init;
    double gap_init = 0.0;
    prob_->build_gradient(zero_mat(n), G_init);
    prob_->xstep(G_init, X_init, P_init, gap_init);
    Y_ = P_init;
    affine_project(Y_, W, b, M, prm.rcond);

    Lam_ = zero_mat(n);
    // Branch: with the density response metric R(G) already dimensionless,
    // eta starts at an O(1) damping factor instead of 1/beta (1/Ry).
    double eta = prm.use_metric ? 1.0 : 1.0 / prm.beta;
    bool bb_toggle = true;
    bool have_prev = false;
    Mat Y_prev;
    Mat step_prev;
    double align = std::numeric_limits<double>::infinity();

    std::vector<double> muhat(m, 0.0);
    int rank_last = 0;
    Mat X_last;
    double gap_last = 0.0;

    for (int k = 0; k < prm.max_iter; ++k)
    {
        // ---- X step: principal p-subspace of A = Y + (1-delta)/beta Lambda ----
        Mat A = Y_;
        const double dual_coef = (1.0 - prm.delta) / prm.beta;
        for (int i = 0; i < n; ++i)
        {
            for (int j = 0; j < n; ++j)
            {
                A[i][j] += dual_coef * Lam_[i][j];
            }
        }
        Mat X;
        Mat P;
        double gap = 0.0;
        prob_->xstep(A, X, P, gap);
        // Alignment residual between the current density and the projection.
        align = frob_diff(Y_, P);

        // ---- Y step: projected gradient of the augmented Lagrangian ----
        Mat G0;
        prob_->build_gradient(Y_, G0);
        Mat G = G0;
        for (int i = 0; i < n; ++i)
        {
            for (int j = 0; j < n; ++j)
            {
                G[i][j] += (1.0 - prm.delta) * Lam_[i][j]
                    + prm.beta * (Y_[i][j] - P[i][j]);
            }
        }

        // Multiplier that removes the constraint-normal part of G.
        std::vector<double> rhs(m, 0.0);
        for (int a = 0; a < m; ++a)
        {
            rhs[a] = -herm_trace(W[a], G);
        }
        const mbis_alm::GramSolveResult gs =
            mbis_alm::solve_gram_symmetric(M, rhs, prm.rcond);
        muhat = gs.mu;
        rank_last = gs.rank;
        Mat Ghat = G;
        for (int a = 0; a < m; ++a)
        {
            for (int i = 0; i < n; ++i)
            {
                for (int j = 0; j < n; ++j)
                {
                    Ghat[i][j] += muhat[a] * W[a][i][j];
                }
            }
        }

        // ---- Density response metric (optional) ----
        // Default step is Ghat (identity metric). When enabled, the problem
        // maps the Fock-like gradient to a dimensionless density step R(Ghat).
        Mat step = Ghat;
        // Branch: apply the problem-supplied density response metric.
        if (prm.use_metric)
        {
            prob_->precondition_gradient(Y_, Ghat, step);
        }

        // ---- Clipped alternate Barzilai-Borwein step for eta ----
        if (prm.bb && have_prev)
        {
            double sy = 0.0;
            double ss = 0.0;
            double yy = 0.0;
            for (int i = 0; i < n; ++i)
            {
                for (int j = 0; j < n; ++j)
                {
                    const cd s = Y_[i][j] - Y_prev[i][j];
                    const cd yv = step[i][j] - step_prev[i][j];
                    sy += std::real(std::conj(s) * yv);
                    ss += std::norm(s);
                    yy += std::norm(yv);
                }
            }
            // Branch: only update eta on positive curvature with nonzero norms.
            if (sy > 1e-14 && ss > 0.0 && yy > 0.0)
            {
                eta = bb_toggle ? (ss / sy) : (sy / yy);
                bb_toggle = !bb_toggle;
            }
            // Keep the step inside the safety interval regardless of branch.
            eta = std::min(std::max(eta, prm.eta_min), prm.eta_max);
        }

        Y_prev = Y_;
        step_prev = step;
        have_prev = true;
        X_last = X;
        gap_last = gap;

        // ---- Y update + exact feasibility re-projection ----
        for (int i = 0; i < n; ++i)
        {
            for (int j = 0; j < n; ++j)
            {
                Y_[i][j] -= eta * step[i][j];
            }
        }
        affine_project(Y_, W, b, M, prm.rcond);

        // ---- Dual (Lambda) update ----
        for (int i = 0; i < n; ++i)
        {
            for (int j = 0; j < n; ++j)
            {
                Lam_[i][j] = (1.0 - prm.delta) * Lam_[i][j]
                    + prm.tau * prm.beta * (Y_[i][j] - P[i][j]);
            }
        }

        // ---- Feasibility and diagnostics ----
        double feas = 0.0;
        for (int a = 0; a < m; ++a)
        {
            feas = std::max(feas, std::abs(herm_trace(W[a], Y_) - b[a]));
        }
        diag.iters = k + 1;
        diag.feas = feas;
        diag.align = align;
        diag.eta = eta;
        diag.rank = rank_last;
        // Branch: both residuals below tol -> declare convergence and stop.
        if (align < prm.align_tol && feas < prm.feas_tol)
        {
            diag.converged = true;
            break;
        }
    }

    // Report the gauge-fixed multiplier of the last iteration.
    diag.mu = mbis_alm::gauge_fix(muhat);
    // Report the last measured p/p+1 gap (0 if max_iter == 0, no iterations).
    diag.gap = gap_last;
    // Branch: only measure the KKT residual if we actually stored an iterate.
    if (!X_last.empty())
    {
        Mat F_final;
        prob_->build_gradient(Y_, F_final);
        diag.r1 = kkt_residual(F_final, X_last, W);
    }
    return diag;
}

} // namespace dassp

#endif
