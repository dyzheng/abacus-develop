#include "spin_constrain.h"
#include "ensemble_occupation.h"
#include "ensemble_gate.h"
#include <fstream>
#include <iomanip>

#include "source_base/tool_title.h"
#include "source_base/global_variable.h"
#include "source_io/module_parameter/parameter.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <random>
#include <vector>

/**
 * @file dassp_loop.cpp
 * @brief Entry point for the DASSP SCF-level single loop.
 *
 * @details This file hosts (progressively) the density-matrix DASSP single loop
 * that replaces the nested BFGS lambda optimization in DeltaSpin. The full
 * single loop needs an SCF-level refactor (arbitrary-AO generalized eigensolve
 * of A = Y + (1-delta)/beta*Lambda, DMR write-back, and a charge-self-consistent
 * H(Y) rebuild each iteration); see
 * docs/superpowers/specs/2026-12-08-dassp-scf-single-loop-refactor-design.md.
 *
 * Current stage (S3b, read-only plumbing validation): the validated ADMM core
 * lives in dassp_solver.h. Two opt-in, read-only diagnostics exercise the real
 * LCAO data path without changing mu/energies/convergence:
 *   ABA_DASSP_PROBE=1  -> density-matrix constraint Gram diagonal Tr(P_a P_a).
 *   ABA_DASSP_XCHECK=1 -> generalized eigensolve H(k) X = S(k) X eps on the real
 *                         non-collinear Hamiltonian, checking the X-step linear
 *                         algebra (residual + orthonormality + vs pelec->ekb).
 * Afterwards the entry still falls back to BFGS so the physics is unchanged.
 */

#ifdef __LCAO

#include "source_lcao/module_operator_lcao/dspin_lcao.h"
#include "source_lcao/module_deltaspin/dassp_solver.h"
#include "source_lcao/module_hcontainer/hcontainer_funcs.h"
#include "source_hamilt/hamilt.h"
#include "source_hamilt/matrixblock.h"
#include "source_hsolver/diago_iter_assist.h"
#include "source_base/module_external/blas_connector.h"
#include "source_estate/occupy.h"
#include "source_pw/module_pwdft/onsite_proj.h"
#include "source_estate/elecstate_pw.h"

namespace
{

using dspin_zc = std::complex<double>;
using dspin_zvec = std::vector<dspin_zc>;

/// Gaussian/MP/cold/Fermi smearing occupation matching Occupy::wgauss.
double dspin_wgauss(const double x, const int n)
{
    const double maxarg = 200.0;
    // Branch: Fermi-Dirac smearing.
    if (n == -99)
    {
        // Branch: asymptotic saturation at large |x|.
        if (x < -maxarg) { return 0.0; }
        if (x > maxarg) { return 1.0; }
        return 1.0 / (1.0 + std::exp(-x));
    }
    // Branch: Marzari-Vanderbilt cold smearing.
    if (n == -1)
    {
        const double xp = x - 1.0 / std::sqrt(2.0);
        const double arg = std::min(maxarg, xp * xp);
        return 0.5 * std::erf(xp)
            + 1.0 / std::sqrt(2.0 * 3.14159265358979323846) * std::exp(-arg) + 0.5;
    }
    double wga = 0.5 * (1.0 - std::erf(-x));
    // Branch: Gaussian smearing (order 0).
    if (n == 0)
    {
        return wga;
    }
    // Branch: Methfessel-Paxton higher orders.
    const double arg = std::min(maxarg, x * x);
    double hp = std::exp(-arg);
    double h0 = 1.0;
    double h1 = -2.0 * x;
    double a = 1.0 / std::sqrt(3.14159265358979323846);
    int ni = 0;
    for (int i = 0; i < n; ++i)
    {
        a = -a / (static_cast<double>(i + 1) * 4.0);
        wga += a * h1 * hp;
        ++ni;
        h0 = 2.0 * (-x) * h1 - 2.0 * static_cast<double>(ni) * h0;
        ++ni;
        h1 = 2.0 * (-x) * h0 - 2.0 * static_cast<double>(ni) * h1;
    }
    return wga;
}

/// Hermitian symmetrization for dense column-major n x n matrices.
void dspin_hsym_flat(dspin_zvec& A, const int n)
{
    for (int i = 0; i < n; ++i)
    {
        A[static_cast<size_t>(i) + static_cast<size_t>(i) * n]
            = dspin_zc(std::real(A[static_cast<size_t>(i) + static_cast<size_t>(i) * n]), 0.0);
        for (int j = i + 1; j < n; ++j)
        {
            const dspin_zc avg = 0.5 * (A[static_cast<size_t>(i) + static_cast<size_t>(j) * n]
                + std::conj(A[static_cast<size_t>(j) + static_cast<size_t>(i) * n]));
            A[static_cast<size_t>(i) + static_cast<size_t>(j) * n] = avg;
            A[static_cast<size_t>(j) + static_cast<size_t>(i) * n] = std::conj(avg);
        }
    }
}

/// Re<Tr(A^H B)> for dense column-major n x n matrices.
double dspin_dot_herm_flat(const dspin_zvec& A, const dspin_zvec& B, const int n)
{
    (void)n;
    double s = 0.0;
    const size_t nn = A.size();
    for (size_t idx = 0; idx < nn; ++idx)
    {
        s += std::real(std::conj(A[idx]) * B[idx]);
    }
    return s;
}

/// Column-major dense GEMM wrapper C = op(A) op(B).
void dspin_gemm_cm(const char ta, const char tb,
                   const dspin_zvec& A, const dspin_zvec& B,
                   dspin_zvec& C, const int n)
{
    C.assign(static_cast<size_t>(n) * n, dspin_zc(0.0, 0.0));
    BlasConnector::gemm_cm(ta, tb, n, n, n, dspin_zc(1.0, 0.0),
                           A.data(), n, B.data(), n, dspin_zc(0.0, 0.0),
                           C.data(), n);
}

/// Dense generalized Hermitian eigensolve M V = S V diag(ev), V^H S V = I.
void dspin_diag_generalized_flat(const dspin_zvec& M, const dspin_zvec& S,
                                 std::vector<double>& ev, dspin_zvec& V,
                                 const int n)
{
    dspin_zvec Mwork = M;
    dspin_zvec Swork = S;
    ev.assign(n, 0.0);
    V.assign(static_cast<size_t>(n) * n, dspin_zc(0.0, 0.0));
    hsolver::DiagoIterAssist<dspin_zc>::diag_hegvd(
        n, n, Mwork.data(), Swork.data(), n, ev.data(), V.data());
}

/// Dense standard Hermitian eigensolve M V = V diag(ev) (using S = I).
void dspin_diag_hermitian_flat(const dspin_zvec& M,
                               std::vector<double>& ev, dspin_zvec& V,
                               const int n)
{
    dspin_zvec Mwork = M;
    dspin_zvec Swork(static_cast<size_t>(n) * n, dspin_zc(0.0, 0.0));
    for (int i = 0; i < n; ++i)
    {
        Swork[static_cast<size_t>(i) + static_cast<size_t>(i) * n] = dspin_zc(1.0, 0.0);
    }
    ev.assign(n, 0.0);
    V.assign(static_cast<size_t>(n) * n, dspin_zc(0.0, 0.0));
    hsolver::DiagoIterAssist<dspin_zc>::diag_hegvd(
        n, n, Mwork.data(), Swork.data(), n, ev.data(), V.data());
}

/// Lower-triangular Cholesky S = L L^H for dense column-major Hermitian PD S.
bool dspin_cholesky_lower_flat(const dspin_zvec& S, dspin_zvec& L, const int n)
{
    L.assign(static_cast<size_t>(n) * n, dspin_zc(0.0, 0.0));
    double trace = 0.0;
    for (int i = 0; i < n; ++i)
    {
        trace += std::real(S[static_cast<size_t>(i) + static_cast<size_t>(i) * n]);
    }
    const double floor = (trace > 0.0 ? 1e-12 * trace / n : 1e-12);
    for (int j = 0; j < n; ++j)
    {
        double d = std::real(S[static_cast<size_t>(j) + static_cast<size_t>(j) * n]);
        for (int k = 0; k < j; ++k)
        {
            const dspin_zc ljk = L[static_cast<size_t>(j) + static_cast<size_t>(k) * n];
            d -= std::norm(ljk);
        }
        // Branch: guard a non-positive pivot by a tiny diagonal floor.
        if (d <= floor)
        {
            d += floor;
        }
        // Branch: non-PD overlap cannot be factorized.
        if (d <= 0.0)
        {
            return false;
        }
        L[static_cast<size_t>(j) + static_cast<size_t>(j) * n] = dspin_zc(std::sqrt(d), 0.0);
        for (int i = j + 1; i < n; ++i)
        {
            dspin_zc s = S[static_cast<size_t>(i) + static_cast<size_t>(j) * n];
            for (int k = 0; k < j; ++k)
            {
                s -= L[static_cast<size_t>(i) + static_cast<size_t>(k) * n]
                    * std::conj(L[static_cast<size_t>(j) + static_cast<size_t>(k) * n]);
            }
            L[static_cast<size_t>(i) + static_cast<size_t>(j) * n]
                = s / L[static_cast<size_t>(j) + static_cast<size_t>(j) * n];
        }
    }
    return true;
}

/// Invert a dense lower-triangular L (column-major) into Linv = L^{-1}.
void dspin_invert_lower_flat(const dspin_zvec& L, dspin_zvec& Linv, const int n)
{
    Linv.assign(static_cast<size_t>(n) * n, dspin_zc(0.0, 0.0));
    for (int col = 0; col < n; ++col)
    {
        for (int i = 0; i < n; ++i)
        {
            dspin_zc s = (i == col) ? dspin_zc(1.0, 0.0) : dspin_zc(0.0, 0.0);
            for (int k = col; k < i; ++k)
            {
                s -= L[static_cast<size_t>(i) + static_cast<size_t>(k) * n]
                    * Linv[static_cast<size_t>(k) + static_cast<size_t>(col) * n];
            }
            Linv[static_cast<size_t>(i) + static_cast<size_t>(col) * n]
                = s / L[static_cast<size_t>(i) + static_cast<size_t>(i) * n];
        }
    }
}

/// Standard Hermitian chi0 metric in an orthonormal basis X:
/// G_eig = X^H G X, Y_eig = X^H Y X, R = X R_eig X^H.
void dspin_metric_apply_std_flat(const dspin_zvec& X,
                                 const std::vector<double>& ev,
                                 const dspin_zvec& Y,
                                 const dspin_zvec& G,
                                 dspin_zvec& R,
                                 const int n,
                                 const double eps_reg)
{
    dspin_zvec T;
    dspin_zvec Geig;
    dspin_gemm_cm('C', 'N', X, G, T, n);
    dspin_gemm_cm('N', 'N', T, X, Geig, n);
    dspin_zvec Yeig;
    dspin_gemm_cm('C', 'N', X, Y, T, n);
    dspin_gemm_cm('N', 'N', T, X, Yeig, n);
    std::vector<double> occ(n, 0.0);
    for (int i = 0; i < n; ++i)
    {
        occ[i] = std::real(Yeig[static_cast<size_t>(i) + static_cast<size_t>(i) * n]);
    }
    dspin_zvec Reig(static_cast<size_t>(n) * n, dspin_zc(0.0, 0.0));
    for (int i = 0; i < n; ++i)
    {
        for (int j = i + 1; j < n; ++j)
        {
            double dE = ev[j] - ev[i];
            // Branch: regularize near-degenerate denominators.
            if (eps_reg > 0.0 && std::fabs(dE) < eps_reg)
            {
                dE = (dE < 0.0 ? -eps_reg : eps_reg);
            }
            // Branch: drop an exactly zero denominator.
            if (std::fabs(dE) < 1e-300)
            {
                continue;
            }
            const double coef = (occ[i] - occ[j]) / dE;
            const dspin_zc val = coef * Geig[static_cast<size_t>(i) + static_cast<size_t>(j) * n];
            Reig[static_cast<size_t>(i) + static_cast<size_t>(j) * n] = val;
            Reig[static_cast<size_t>(j) + static_cast<size_t>(i) * n] = std::conj(val);
        }
    }
    dspin_gemm_cm('N', 'N', X, Reig, T, n);
    dspin_gemm_cm('N', 'C', T, X, R, n);
    dspin_hsym_flat(R, n);
}

/// Chi0 metric with fixed reference occupations in an orthonormal eigenbasis:
/// G_eig = X^H G X, R = X R_eig X^H with
/// R_eig,ij = (occ_i - occ_j)/(ev_j - ev_i) G_eig,ij.
void dspin_metric_apply_std_fixed_occ_flat(const dspin_zvec& X,
                                           const std::vector<double>& ev,
                                           const std::vector<double>& occ,
                                           const dspin_zvec& G,
                                           dspin_zvec& R,
                                           const int n,
                                           const double eps_reg)
{
    dspin_zvec T;
    dspin_zvec Geig;
    dspin_gemm_cm('C', 'N', X, G, T, n);
    dspin_gemm_cm('N', 'N', T, X, Geig, n);
    dspin_zvec Reig(static_cast<size_t>(n) * n, dspin_zc(0.0, 0.0));
    for (int i = 0; i < n; ++i)
    {
        for (int j = i + 1; j < n; ++j)
        {
            double dE = ev[j] - ev[i];
            // Branch: regularize near-degenerate denominators.
            if (eps_reg > 0.0 && std::fabs(dE) < eps_reg)
            {
                dE = (dE < 0.0 ? -eps_reg : eps_reg);
            }
            // Branch: drop an exactly zero denominator.
            if (std::fabs(dE) < 1e-300)
            {
                continue;
            }
            const double coef = (occ[i] - occ[j]) / dE;
            const dspin_zc val = coef * Geig[static_cast<size_t>(i) + static_cast<size_t>(j) * n];
            Reig[static_cast<size_t>(i) + static_cast<size_t>(j) * n] = val;
            Reig[static_cast<size_t>(j) + static_cast<size_t>(i) * n] = std::conj(val);
        }
    }
    dspin_gemm_cm('N', 'N', X, Reig, T, n);
    dspin_gemm_cm('N', 'C', T, X, R, n);
    dspin_hsym_flat(R, n);
}

/// Cached chi0 metric in the S-orthonormal eigenbasis X (flat column-major,
/// orbital-rotation response with fixed occupations). No finite-T diagonal
/// term here: electron number is enforced by the global W0=S affine projection
/// in the inner loop.
void dspin_metric_apply_s_basis_flat(const dspin_zvec& X,
                                     const std::vector<double>& ev,
                                     const dspin_zvec& S,
                                     const dspin_zvec& Y,
                                     const dspin_zvec& G,
                                     dspin_zvec& R,
                                     const int n,
                                     const double eps_reg)
{
    dspin_zvec T;
    dspin_zvec Geig;
    // G_eig = X^H G X.
    dspin_gemm_cm('C', 'N', X, G, T, n);
    dspin_gemm_cm('N', 'N', T, X, Geig, n);
    // SX = S X; Y_eig = (SX)^H Y (SX).
    dspin_zvec SX;
    dspin_gemm_cm('N', 'N', S, X, SX, n);
    dspin_zvec Ytmp;
    dspin_zvec Yeig;
    dspin_gemm_cm('C', 'N', SX, Y, Ytmp, n);
    dspin_gemm_cm('N', 'N', Ytmp, SX, Yeig, n);
    std::vector<double> occ(n, 0.0);
    for (int i = 0; i < n; ++i)
    {
        occ[i] = std::real(Yeig[static_cast<size_t>(i) + static_cast<size_t>(i) * n]);
    }
    dspin_zvec Reig(static_cast<size_t>(n) * n, dspin_zc(0.0, 0.0));
    for (int i = 0; i < n; ++i)
    {
        for (int j = i + 1; j < n; ++j)
        {
            double dE = ev[j] - ev[i];
            // Branch: regularize near-degenerate denominators.
            if (eps_reg > 0.0 && std::fabs(dE) < eps_reg)
            {
                dE = (dE < 0.0 ? -eps_reg : eps_reg);
            }
            // Branch: drop an exactly zero denominator.
            if (std::fabs(dE) < 1e-300)
            {
                continue;
            }
            const double coef = (occ[i] - occ[j]) / dE;
            const dspin_zc val = coef * Geig[static_cast<size_t>(i) + static_cast<size_t>(j) * n];
            Reig[static_cast<size_t>(i) + static_cast<size_t>(j) * n] = val;
            Reig[static_cast<size_t>(j) + static_cast<size_t>(i) * n] = std::conj(val);
        }
    }
    // R = X Reig X^H.
    dspin_gemm_cm('N', 'N', X, Reig, T, n);
    dspin_gemm_cm('N', 'C', T, X, R, n);
    dspin_hsym_flat(R, n);
}

} // namespace

#include "ensemble_scf.inc"

// Forward declaration of the complex<double> specialization so calls from the
// run_dassp_loop specialization below resolve to the explicit definition later
// in this file instead of instantiating the primary template.
template <>
void spinconstrain::SpinConstrain<std::complex<double>>::run_dassp_lcao_inner(int outer_step);

/// @brief DASSP single-loop entry (TK=complex<double>): diagnostics + BFGS fallback.
template <>
void spinconstrain::SpinConstrain<std::complex<double>>::run_dassp_loop(int outer_step)
{
    ModuleBase::TITLE("module_deltaspin", "run_dassp_loop");

    // Branch: opt-in density-matrix Gram probe (on-site Tr(P_a P_a)).
    if (std::getenv("ABA_DASSP_PROBE") != nullptr && this->nspin_ == 4
        && this->p_operator != nullptr)
    {
        auto* op = static_cast<hamilt::DeltaSpin<
            hamilt::OperatorLCAO<std::complex<double>, std::complex<double>>>*>(
            this->p_operator);
        const auto& clist = op->get_constraint_atom_list();
        int ncon = 0;
        double max_onsite = 0.0;
        double sum_onsite = 0.0;
        for (int iat = 0; iat < this->get_nat(); ++iat)
        {
            // Branch: only constrained atoms carry a W_a projector.
            if (!clist[iat])
            {
                continue;
            }
            ++ncon;
            const auto* pre = op->get_pre_hr(iat);
            double fro2 = 0.0;
            for (int iap = 0; iap < static_cast<int>(pre->size_atom_pairs()); ++iap)
            {
                auto& ap = pre->get_atom_pair(iap);
                const int sz = ap.get_size();
                for (int ir = 0; ir < ap.get_R_size(); ++ir)
                {
                    const std::complex<double>* d = ap.get_pointer(ir);
                    for (int i = 0; i < sz; ++i)
                    {
                        fro2 += std::norm(d[i]);
                    }
                }
            }
            max_onsite = std::max(max_onsite, fro2);
            sum_onsite += fro2;
        }
        GlobalV::ofs_running
            << "[dassp-probe] outer=" << outer_step << " constraints=" << ncon
            << " maxTr(WaWa)=" << max_onsite << " sumTr(WaWa)=" << sum_onsite
            << " (on-site Gram diag; cross-atom ~0 -> cond(M) benign)\n";
    }

    // Branch: opt-in spinor W_a(k) / Q_a layout check (dimension-guarded).
    // Diagnostic only: folds each constrained atom's orbital projector pre_hr[a]
    // to k-space, contracts it with the spinor DMK via sigma_z, and compares
    // Q_a = Tr(W_a Y) against Mi_[a].z. Both spinor layouts are tried. Every
    // dimension is checked against the HContainer/DMK sizes before use so a
    // mismatch is reported rather than silently overflowing a buffer.
    if (std::getenv("ABA_DASSP_WCHECK") != nullptr && this->nspin_ == 4
        && outer_step == 1 && this->p_operator != nullptr && this->dm_ != nullptr
        && this->ParaV != nullptr && this->npol_ == 2)
    {
        auto* op = static_cast<hamilt::DeltaSpin<
            hamilt::OperatorLCAO<std::complex<double>, std::complex<double>>>*>(
            this->p_operator);
        const auto& clist = op->get_constraint_atom_list();
        const int nrow = this->ParaV->nrow;
        const int nrow_dmk = this->dm_->get_DMK_nrow();
        const int ncol_dmk = this->dm_->get_DMK_ncol();
        const int ld = nrow_dmk;
        GlobalV::ofs_running << "[dassp-wcheck] dims nrow=" << nrow << " nrow_dmk=" << nrow_dmk
                             << " ncol_dmk=" << ncol_dmk << " npol=" << this->npol_
                             << "\n";
        // Branch: only fully serial, square, even-spinor DMK is handled here.
        if (nrow_dmk == nrow && ncol_dmk == nrow
            && nrow == this->ParaV->get_global_row_size())
        {
            // pre_hr is spinor-dimensioned (nbasis == nrow), so W_a folds at
            // the full spinor size and Q_a = Re Tr(W_a(k) Y(k)) is direct.
            const int nk = this->kv_.get_nks();
            this->cal_mi_lcao(0);
            std::vector<double> Qa(static_cast<int>(this->Mi_.size()), 0.0);
            for (int ik = 0; ik < nk; ++ik)
            {
                const std::complex<double>* Y = this->dm_->get_DMK_pointer(ik);
                // Empirically the DMK already carries the k-point
                // occupation/weight, so the moment sum uses unit weight per k
                // (using kv_.wk here undershoots by ~n_k; verified on Fe2).
                const double wk = 1.0;
                for (int iat = 0; iat < this->get_nat(); ++iat)
                {
                    // Branch: only constrained atoms carry a projector.
                    if (!clist[iat])
                    {
                        continue;
                    }
                    const auto* pre = op->get_pre_hr(iat);
                    const int nb = pre->get_nbasis();
                    // Guard: folding writes an nb x nb k-space block; the DMK is
                    // nrow x nrow. They must agree (both spinor-dimensioned).
                    if (nb != nrow)
                    {
                        GlobalV::ofs_running
                            << "[dassp-wcheck] iat=" << iat
                            << " skip: pre_hr nbasis=" << nb << " != nrow=" << nrow
                            << "\n";
                        continue;
                    }
                    std::vector<std::complex<double>> Pk(
                        static_cast<size_t>(nb) * nb, 0.0);
                    folding_HR(*pre, Pk.data(), this->kv_.kvec_d[ik], nb, 1);
                    // Mz = Re Tr((sigma_z x P) Y): weight the two spin blocks
                    // of the spinor-stored projector by +1 (up) / -1 (down).
                    // QA uses interleaved layout (spinor = 2*orb + spin),
                    // QB uses spin-major (spinor = orb + spin*n_ao).
                    for (int r = 0; r < nb; ++r)
                    {
                        for (int c = 0; c < nb; ++c)
                        {
                            const std::complex<double> W =
                                Pk[static_cast<size_t>(r) + static_cast<size_t>(c) * nb];
                            const std::complex<double> Ycr =
                                Y[static_cast<size_t>(c) + static_cast<size_t>(r) * ld];
                            const double reWY = std::real(W * Ycr);
                            // Interleaved layout (spinor = 2*orb + spin):
                            // same spin parity -> up(+1) / down(-1); the cross
                            // spin blocks do not enter Mz.
                            const bool rUP = (r % 2 == 0);
                            const bool cUP = (c % 2 == 0);
                            if (rUP == cUP)
                            {
                                Qa[iat] += wk * (rUP ? 1.0 : -1.0) * reWY;
                            }
                        }
                    }
                }
            }
            for (int iat = 0; iat < this->get_nat(); ++iat)
            {
                if (!clist[iat])
                {
                    continue;
                }
                const double err = std::abs(Qa[iat] - this->Mi_[iat].z);
                GlobalV::ofs_running
                    << "[dassp-wcheck] iat=" << iat << " Mi_z=" << this->Mi_[iat].z
                    << " Qz_interleaved=" << Qa[iat] << " absErr=" << err
                    << " (spinor W_a=pre_hr folded, sigma_z weighted)\n";
            }
        }
    }

    // Branch: opt-in Y-step math validation. Computes, on the real density, the
    // operator Gram diagonal M_aa = sum_k Re Tr(P_a P_a), the moment Q_z, the
    // target b_z, and the affine-projection multiplier mu = (b - Q)/M_aa for
    // z-only constraints. Shows the Y-step quantities are well-posed before the
    // density write-back is wired. Read-only; falls back afterwards.
    if (std::getenv("ABA_DASSP_YSTEP") != nullptr && this->nspin_ == 4
        && outer_step == 1 && this->p_operator != nullptr && this->dm_ != nullptr
        && this->ParaV != nullptr && this->npol_ == 2)
    {
        auto* op = static_cast<hamilt::DeltaSpin<
            hamilt::OperatorLCAO<std::complex<double>, std::complex<double>>>*>(
            this->p_operator);
        const auto& clist = op->get_constraint_atom_list();
        const int nrow = this->ParaV->nrow;
        const int ld = this->dm_->get_DMK_nrow();
        // Branch: z-only, serial, square, even-spinor constraints only.
        bool zonly = true;
        for (int iat = 0; iat < this->get_nat(); ++iat)
        {
            if (clist[iat] && iat < static_cast<int>(this->constrain_.size()))
            {
                const auto& cr = this->constrain_[iat];
                if (cr.x != 0 || cr.y != 0 || cr.z == 0)
                {
                    zonly = false;
                }
            }
        }
        if (zonly && nrow == ld && this->ParaV->ncol == nrow
            && nrow % 2 == 0 && nrow == this->ParaV->get_global_row_size())
        {
            const int nk = this->kv_.get_nks();
            this->cal_mi_lcao(0);
            std::vector<double> Qz(static_cast<int>(this->Mi_.size()), 0.0);
            std::vector<double> Maa(static_cast<int>(this->Mi_.size()), 0.0);
            for (int ik = 0; ik < nk; ++ik)
            {
                const std::complex<double>* Y = this->dm_->get_DMK_pointer(ik);
                for (int iat = 0; iat < this->get_nat(); ++iat)
                {
                    if (!clist[iat])
                    {
                        continue;
                    }
                    const auto* pre = op->get_pre_hr(iat);
                    const int nb = pre->get_nbasis();
                    if (nb != nrow)
                    {
                        continue;
                    }
                    std::vector<std::complex<double>> Pk(
                        static_cast<size_t>(nb) * nb, 0.0);
                    folding_HR(*pre, Pk.data(), this->kv_.kvec_d[ik], nb, 1);
                    for (int r = 0; r < nb; ++r)
                    {
                        for (int c = 0; c < nb; ++c)
                        {
                            const std::complex<double> W =
                                Pk[static_cast<size_t>(r) + static_cast<size_t>(c) * nb];
                            // M_aa accumulates Re Tr(P_a P_a) = sum |P_a|^2.
                            Maa[iat] += std::norm(W);
                            // Qz = sigma_z-weighted trace against the DMK.
                            const bool rUP = (r % 2 == 0);
                            const bool cUP = (c % 2 == 0);
                            if (rUP == cUP)
                            {
                                const std::complex<double> Ycr =
                                    Y[static_cast<size_t>(c) + static_cast<size_t>(r) * ld];
                                Qz[iat] += (rUP ? 1.0 : -1.0) * std::real(W * Ycr);
                            }
                        }
                    }
                }
            }
            for (int iat = 0; iat < this->get_nat(); ++iat)
            {
                if (!clist[iat])
                {
                    continue;
                }
                const double bz = this->target_mag_[iat].z;
                const double mu_aff = (Maa[iat] > 1e-30)
                                          ? (bz - Qz[iat]) / Maa[iat] : 0.0;
                GlobalV::ofs_running
                    << "[dassp-ystep] iat=" << iat << " Qz=" << Qz[iat]
                    << " bz=" << bz << " Maa=" << Maa[iat]
                    << " mu_affine=(b-Q)/M=" << mu_aff << "\n";
            }
        }
    }

    // Branch: opt-in X-step validation on the real generalized KS problem.
    // This checks dassp::herm_eigh_generalized on the actual H(k), S(k) without
    // touching the density matrix: it must reproduce H X = S X diag(ev) and
    // X^H S X = I, and (sanity) match the SCF eigenvalues pelec->ekb. Serial/dense
    // only (nrow == global row size); skipped otherwise.
    if (std::getenv("ABA_DASSP_XCHECK") != nullptr && this->nspin_ == 4
        && outer_step == 1
        && this->p_hamilt != nullptr && this->ParaV != nullptr && this->pelec != nullptr)
    {
        const int nlocal = this->ParaV->nrow;
        const int nglobal = this->ParaV->get_global_row_size();
        const int nk = this->kv_.get_nks();
        // Branch: only the serial/dense case is supported by this check.
        if (nlocal == nglobal && nk > 0)
        {
            auto* ht = static_cast<hamilt::Hamilt<std::complex<double>>*>(
                this->p_hamilt);
            const int nb = std::min(nlocal, this->pelec->ekb.nc);
            double max_res = 0.0;
            double max_orth = 0.0;
            double max_deig = 0.0;
            for (int ik = 0; ik < nk; ++ik)
            {
                ht->updateHk(ik);
                hamilt::MatrixBlock<std::complex<double>> hmat, smat;
                ht->matrix(hmat, smat);
                dassp::Mat H(nlocal, std::vector<dassp::cd>(nlocal, 0.0));
                dassp::Mat S(nlocal, std::vector<dassp::cd>(nlocal, 0.0));
                for (int i = 0; i < nlocal; ++i)
                {
                    for (int j = 0; j < nlocal; ++j)
                    {
                        H[i][j] = hmat.p[i + j * nlocal];
                        S[i][j] = smat.p[i + j * nlocal];
                    }
                }
                std::vector<double> ev;
                dassp::Mat X;
                // Branch: a non-PD overlap is a hard skip, not a crash.
                if (!dassp::herm_eigh_generalized(H, S, ev, X))
                {
                    continue;
                }
                // Residual ||H X - S X diag(ev)||_max and S-orthonormality.
                for (int i = 0; i < nlocal; ++i)
                {
                    for (int a = 0; a < nlocal; ++a)
                    {
                        dassp::cd lhs = 0.0;
                        dassp::cd rhs = 0.0;
                        for (int j = 0; j < nlocal; ++j)
                        {
                            lhs += H[i][j] * X[j][a];
                            rhs += S[i][j] * X[j][a] * ev[a];
                        }
                        max_res = std::max(max_res, std::abs(lhs - rhs));
                    }
                }
                // S-orthonormality in O(n^3): form G = X^H (S X), compare to I.
                dassp::Mat SX(nlocal, std::vector<dassp::cd>(nlocal, 0.0));
                for (int i = 0; i < nlocal; ++i)
                {
                    for (int b = 0; b < nlocal; ++b)
                    {
                        dassp::cd s = 0.0;
                        for (int j = 0; j < nlocal; ++j)
                        {
                            s += S[i][j] * X[j][b];
                        }
                        SX[i][b] = s;
                    }
                }
                for (int a = 0; a < nlocal; ++a)
                {
                    for (int b = 0; b < nlocal; ++b)
                    {
                        dassp::cd s = 0.0;
                        for (int i = 0; i < nlocal; ++i)
                        {
                            s += std::conj(X[i][a]) * SX[i][b];
                        }
                        const double target = (a == b) ? 1.0 : 0.0;
                        max_orth = std::max(max_orth, std::abs(s.real() - target));
                    }
                }
                // Sanity vs the SCF eigenvalues (same H -> should agree).
                for (int ib = 0; ib < nb; ++ib)
                {
                    max_deig = std::max(max_deig,
                                        std::abs(ev[ib] - this->pelec->ekb(ik, ib)));
                }
            }
            GlobalV::ofs_running
                << "[dassp-xcheck] outer=" << outer_step << " nk=" << nk
                << " nlocal=" << nlocal << " maxResidual=" << max_res
                << " maxOrthErr=" << max_orth << " max|ev-ekb|=" << max_deig
                << " (generalized X-step on real H,S)\n";
        }
    }

    // Branch: opt-in constraint-operator convention check (ABA_DASSP_WCONV=1).
    // Compares the actual DeltaSpin Hamiltonian contribution dH for a unit z
    // constraint with the folded pre_hr matrix W_AO (sigma_z-weighted) and its
    // transpose, confirming the operator direction used in H_eff = H + lambda W.
    if (std::getenv("ABA_DASSP_WCONV") != nullptr && this->nspin_ == 4
        && this->p_operator != nullptr && this->p_hamilt != nullptr
        && this->ParaV != nullptr && outer_step == 1)
    {
        const int nloc = this->ParaV->nrow;
        // Branch: only serial square dense matrices are compared here.
        if (nloc == this->ParaV->get_global_row_size() && nloc % 2 == 0)
        {
            auto* op_w = static_cast<hamilt::DeltaSpin<
                hamilt::OperatorLCAO<std::complex<double>, std::complex<double>>>*>(
                this->p_operator);
            auto* ht_w = static_cast<hamilt::Hamilt<std::complex<double>>*>(this->p_hamilt);
            const auto& clist = op_w->get_constraint_atom_list();
            int cat = -1;
            for (int iat = 0; iat < this->get_nat(); ++iat)
            {
                // Branch: pick the first constrained atom.
                if (clist[iat]) { cat = iat; break; }
            }
            // Branch: needs a constrained atom to build the unit perturbation.
            if (cat >= 0)
            {
                const std::vector<ModuleBase::Vector3<double>> lambda_old = this->lambda_;
                this->penalty_.assign(this->get_nat(),
                    ModuleBase::Vector3<double>(0.0, 0.0, 0.0));
                this->lambda_.assign(this->get_nat(),
                    ModuleBase::Vector3<double>(0.0, 0.0, 0.0));
                op_w->update_lambda();
                ht_w->updateHk(0);
                hamilt::MatrixBlock<std::complex<double>> hm0, sm0;
                ht_w->matrix(hm0, sm0);
                std::vector<std::complex<double>> H0(hm0.p, hm0.p + static_cast<size_t>(nloc) * nloc);

                int wcomp = 2;
                if (const char* e = std::getenv("ABA_DASSP_WCONV_COMP"))
                {
                    wcomp = std::atoi(e);
                }
                if (wcomp < 0 || wcomp > 2) { wcomp = 2; }
                this->lambda_[cat][wcomp] = 1.0;
                op_w->update_lambda();
                ht_w->updateHk(0);
                hamilt::MatrixBlock<std::complex<double>> hm1, sm1;
                ht_w->matrix(hm1, sm1);
                std::vector<std::complex<double>> dH(static_cast<size_t>(nloc) * nloc, 0.0);
                for (size_t idx = 0; idx < dH.size(); ++idx)
                {
                    dH[idx] = hm1.p[idx] - H0[idx];
                }

                // Fold W_AO = sigma_comp (x) P_a and its transpose; compare.
                const auto* pre = op_w->get_pre_hr(cat);
                const int nb = pre->get_nbasis();
                if (nb == nloc)
                {
                    std::vector<std::complex<double>> Pk(
                        static_cast<size_t>(nb) * nb, 0.0);
                    folding_HR(*pre, Pk.data(), this->kv_.kvec_d[0], nb, 1);
                    std::vector<std::complex<double>> WAO(
                        static_cast<size_t>(nloc) * nloc, 0.0);
                    std::vector<std::complex<double>> WAT(
                        static_cast<size_t>(nloc) * nloc, 0.0);
                    std::complex<double> sig[2][2] = {
                        {std::complex<double>(0.0, 0.0), std::complex<double>(0.0, 0.0)},
                        {std::complex<double>(0.0, 0.0), std::complex<double>(0.0, 0.0)}};
                    if (wcomp == 0)
                    {
                        sig[0][1] = 1.0;
                        sig[1][0] = 1.0;
                    }
                    else if (wcomp == 1)
                    {
                        // Matched to the DeltaSpin convention (transpose of the
                        // standard sigma_y, verified by ABA_DASSP_WCONV).
                        sig[0][1] = std::complex<double>(0.0, 1.0);
                        sig[1][0] = std::complex<double>(0.0, -1.0);
                    }
                    else
                    {
                        sig[0][0] = 1.0;
                        sig[1][1] = -1.0;
                    }
                    const int norb = nloc / 2;
                    for (int mu = 0; mu < norb; ++mu)
                    {
                        for (int nu = 0; nu < norb; ++nu)
                        {
                            // Spinor pre_hr is I_2 (x) P in the interleaved layout.
                            const std::complex<double> Porb =
                                Pk[static_cast<size_t>(2 * mu) + static_cast<size_t>(2 * nu) * nb];
                            for (int s = 0; s < 2; ++s)
                            {
                                for (int t = 0; t < 2; ++t)
                                {
                                    WAO[static_cast<size_t>(2 * mu + s)
                                        + static_cast<size_t>(2 * nu + t) * nloc]
                                        = sig[s][t] * Porb;
                                }
                            }
                        }
                    }
                    for (int i = 0; i < nloc; ++i)
                    {
                        for (int j = 0; j < nloc; ++j)
                        {
                            WAT[static_cast<size_t>(i) + static_cast<size_t>(j) * nloc]
                                = WAO[static_cast<size_t>(j) + static_cast<size_t>(i) * nloc];
                        }
                    }
                    auto frob_diff_vec = [&](const std::vector<std::complex<double>>& A,
                                             const std::vector<std::complex<double>>& B) {
                        double s = 0.0;
                        for (size_t idx = 0; idx < A.size(); ++idx)
                        {
                            s += std::norm(A[idx] - B[idx]);
                        }
                        return std::sqrt(s);
                    };
                    double max_dh = 0.0;
                    for (auto v : dH) { max_dh = std::max(max_dh, std::abs(v)); }
                    // Compare k-space moment pairings Tr(W_AO Y) vs Tr(W_AO^T Y)
                    // using the stored DMK (Y) to check complex transpose effect.
                    const std::complex<double>* y0 = this->dm_->get_DMK_pointer(0);
                    double tr_wao = 0.0;
                    double tr_wat = 0.0;
                    for (int i = 0; i < nloc; ++i)
                    {
                        for (int j = 0; j < nloc; ++j)
                        {
                            const std::complex<double> yji =
                                y0[static_cast<size_t>(j) + static_cast<size_t>(i) * nloc];
                            tr_wao += std::real(
                                WAO[static_cast<size_t>(i) + static_cast<size_t>(j) * nloc] * yji);
                            tr_wat += std::real(
                                WAT[static_cast<size_t>(i) + static_cast<size_t>(j) * nloc] * yji);
                        }
                    }
                    GlobalV::ofs_running
                        << "[dassp-wconv] cat=" << cat << " nloc=" << nloc
                        << " max|dH|=" << max_dh
                        << " Tr(WAO*Y)=" << tr_wao
                        << " Tr(WAO^T*Y)=" << tr_wat
                        << " err_W_AO=" << frob_diff_vec(dH, WAO)
                        << " err_W_AO^T=" << frob_diff_vec(dH, WAT)
                        << " err_W_conj=" << frob_diff_vec(
                            dH, [&]() {
                                std::vector<std::complex<double>> Wc(WAO.size());
                                for (size_t idx = 0; idx < WAO.size(); ++idx)
                                {
                                    Wc[idx] = std::conj(WAO[idx]);
                                }
                                return Wc;
                            }())
                        << "\n";
                }
                // Restore the original constraint state and H.
                this->lambda_ = lambda_old;
                op_w->update_lambda();
                ht_w->updateHk(0);
            }
        }
    }

    // Branch: opt-in real-LCAO adapter validation (D5a, read-only). Exercises
    // the real dense A=Y and H generalized X-step data path, spinor W_a(k),
    // global constraint Gram, the cached chi0 metric in the S-orthonormal
    // eigenbasis, and the global affine projection including the electron
    // number constraint W0=S. Nothing is written back; BFGS still runs below.
    if (std::getenv("ABA_DASSP_ADAPTER") != nullptr && this->nspin_ == 4
        && this->npol_ == 2 && outer_step == 1
        && this->p_operator != nullptr && this->dm_ != nullptr
        && this->p_hamilt != nullptr && this->ParaV != nullptr)
    {
        const int nloc = this->ParaV->nrow;
        const int ld = this->dm_->get_DMK_nrow();
        const int nc = this->dm_->get_DMK_ncol();
        const int nk = this->kv_.get_nks();
        // Branch: only serial, square, even spinor dense DMK is handled here.
        const bool dense_ok = (nloc == this->ParaV->get_global_row_size()
            && ld == nloc && nc == nloc && nloc % 2 == 0 && nk > 0);
        auto* op = static_cast<hamilt::DeltaSpin<
            hamilt::OperatorLCAO<std::complex<double>, std::complex<double>>>*>(
            this->p_operator);
        const auto& clist = op->get_constraint_atom_list();
        std::vector<int> cats;
        bool z_only = true;
        for (int iat = 0; iat < this->get_nat(); ++iat)
        {
            // Branch: collect only constrained atoms and verify z-only masks.
            if (clist[iat])
            {
                if (iat < static_cast<int>(this->constrain_.size()))
                {
                    const auto& cr = this->constrain_[iat];
                    if (cr.x != 0 || cr.y != 0 || cr.z == 0)
                    {
                        z_only = false;
                    }
                }
                cats.push_back(iat);
            }
        }
        // Branch: run the adapter validation only for the supported layout.
        if (dense_ok && z_only && !cats.empty())
        {
            const int mcon = static_cast<int>(cats.size());
            const int ld_dmk = ld;
            auto* ht = static_cast<hamilt::Hamilt<std::complex<double>>*>(this->p_hamilt);
            const double eps_reg = 1e-6;
            const double smearing_T = PARAM.inp.smearing_sigma;
            std::vector<dassp::Mat> Hk(nk), Sk(nk), Yk(nk);
            std::vector<std::vector<dassp::Mat>> Wk(
                nk, std::vector<dassp::Mat>(mcon));
            std::vector<dassp::Mat> Xhk(nk);
            std::vector<std::vector<double>> evhk(nk);
            double max_res_h = 0.0;
            double max_orth_h = 0.0;
            double max_res_a = 0.0;
            double max_orth_a = 0.0;
            double min_eig_a = 1e300;
            double max_eig_a = -1e300;

            // Helper: diagonalize dense generalized (M,S) with LAPACK zhegvd
            // and return the max residual / S-orthonormality errors.
            auto diag_and_check = [&](const dassp::Mat& M, const dassp::Mat& Sm,
                                      std::vector<double>& ev, dassp::Mat& X,
                                      double& res_err, double& orth_err) {
                std::vector<dassp::cd> mflat(static_cast<size_t>(nloc) * nloc);
                std::vector<dassp::cd> sflat(static_cast<size_t>(nloc) * nloc);
                std::vector<dassp::cd> vflat(static_cast<size_t>(nloc) * nloc);
                for (int i = 0; i < nloc; ++i)
                {
                    for (int j = 0; j < nloc; ++j)
                    {
                        mflat[i + j * nloc] = M[i][j];
                        sflat[i + j * nloc] = Sm[i][j];
                    }
                }
                ev.assign(nloc, 0.0);
                hsolver::DiagoIterAssist<std::complex<double>>::diag_hegvd(
                    nloc, nloc, mflat.data(), sflat.data(), nloc,
                    ev.data(), vflat.data());
                X.assign(nloc, std::vector<dassp::cd>(nloc, dassp::cd(0.0, 0.0)));
                for (int i = 0; i < nloc; ++i)
                {
                    for (int j = 0; j < nloc; ++j)
                    {
                        X[i][j] = vflat[i + j * nloc];
                    }
                }
                const dassp::Mat MX = dassp::mat_mul(M, X);
                const dassp::Mat SX = dassp::mat_mul(Sm, X);
                res_err = 0.0;
                for (int i = 0; i < nloc; ++i)
                {
                    for (int a = 0; a < nloc; ++a)
                    {
                        const dassp::cd rhs = SX[i][a] * ev[a];
                        res_err = std::max(res_err, std::abs(MX[i][a] - rhs));
                    }
                }
                const dassp::Mat Xh = dassp::mat_conj_transpose(X);
                const dassp::Mat Gram = dassp::mat_mul(Xh, SX);
                orth_err = 0.0;
                for (int a = 0; a < nloc; ++a)
                {
                    for (int b = 0; b < nloc; ++b)
                    {
                        const double target = (a == b) ? 1.0 : 0.0;
                        orth_err = std::max(orth_err, std::abs(Gram[a][b] - target));
                    }
                }
            };

            for (int ik = 0; ik < nk; ++ik)
            {
                ht->updateHk(ik);
                hamilt::MatrixBlock<std::complex<double>> hmat, smat;
                ht->matrix(hmat, smat);
                dassp::Mat H = dassp::zero_mat(nloc);
                dassp::Mat S = dassp::zero_mat(nloc);
                dassp::Mat Y = dassp::zero_mat(nloc);
                const std::complex<double>* yptr =
                    this->dm_->get_DMK_pointer(ik);
                for (int i = 0; i < nloc; ++i)
                {
                    for (int j = 0; j < nloc; ++j)
                    {
                        H[i][j] = hmat.p[i + j * nloc];
                        S[i][j] = smat.p[i + j * nloc];
                        Y[i][j] = yptr[i + j * ld_dmk];
                    }
                }
                // Branch: restore exact Hermiticity against round-off.
                dassp::hermitian_symmetrize(H);
                dassp::hermitian_symmetrize(S);
                dassp::hermitian_symmetrize(Y);

                // Build W_a(k) = sigma_z (x) P_a(k) for the z-only constraints
                // using the verified interleaved spinor parity convention.
                for (int a = 0; a < mcon; ++a)
                {
                    const auto* pre = op->get_pre_hr(cats[a]);
                    const int nb = pre->get_nbasis();
                    dassp::Mat W = dassp::zero_mat(nloc);
                    // Branch: projector dimension must match the spinor DMK.
                    if (nb != nloc)
                    {
                        continue;
                    }
                    std::vector<std::complex<double>> Pk(
                        static_cast<size_t>(nb) * nb, 0.0);
                    folding_HR(*pre, Pk.data(), this->kv_.kvec_d[ik], nb, 1);
                    for (int i = 0; i < nloc; ++i)
                    {
                        for (int j = 0; j < nloc; ++j)
                        {
                            const bool i_up = (i % 2 == 0);
                            const bool j_up = (j % 2 == 0);
                            // Branch: sigma_z only couples equal spin blocks.
                            if (i_up == j_up)
                            {
                                W[i][j] = (i_up ? 1.0 : -1.0)
                                    * Pk[i + j * nb];
                            }
                        }
                    }
                    dassp::hermitian_symmetrize(W);
                    Wk[ik][a] = W;
                }
                Hk[ik] = H;
                Sk[ik] = S;
                Yk[ik] = Y;

                // Generalized H,S and A=Y,S eigenproblems (LAPACK zhegvd).
                std::vector<double> ev_h;
                dassp::Mat X_h;
                double rh = 0.0, oh = 0.0;
                diag_and_check(H, S, ev_h, X_h, rh, oh);
                max_res_h = std::max(max_res_h, rh);
                max_orth_h = std::max(max_orth_h, oh);
                Xhk[ik] = X_h;
                evhk[ik] = ev_h;

                std::vector<double> ev_a;
                dassp::Mat X_a;
                double ra = 0.0, oa = 0.0;
                diag_and_check(Y, S, ev_a, X_a, ra, oa);
                max_res_a = std::max(max_res_a, ra);
                max_orth_a = std::max(max_orth_a, oa);
                for (int i = 0; i < nloc; ++i)
                {
                    min_eig_a = std::min(min_eig_a, ev_a[i]);
                    max_eig_a = std::max(max_eig_a, ev_a[i]);
                }
            }

            // Global constraint Gram, current moments, and targets.
            std::vector<double> bvec(mcon, 0.0);
            std::vector<double> Qvec(mcon, 0.0);
            std::vector<double> cvec(mcon, 0.0);
            std::vector<std::vector<double>> Mcon(
                mcon, std::vector<double>(mcon, 0.0));
            for (int a = 0; a < mcon; ++a)
            {
                bvec[a] = this->target_mag_[cats[a]].z;
            }
            for (int ik = 0; ik < nk; ++ik)
            {
                for (int a = 0; a < mcon; ++a)
                {
                    Qvec[a] += dassp::herm_trace(Wk[ik][a], Yk[ik]);
                    cvec[a] += dassp::herm_trace(Wk[ik][a], Hk[ik]);
                    for (int b = 0; b < mcon; ++b)
                    {
                        Mcon[a][b] += dassp::herm_trace(Wk[ik][a], Wk[ik][b]);
                    }
                }
            }
            double q_res = 0.0;
            for (int a = 0; a < mcon; ++a)
            {
                q_res = std::max(q_res, std::abs(Qvec[a] - bvec[a]));
            }

            // Constraint-normal projection of G_k = H_k over all k (global
            // scalar multiplier muhat).
            std::vector<double> rhs(mcon, 0.0);
            for (int a = 0; a < mcon; ++a)
            {
                rhs[a] = -cvec[a];
            }
            const mbis_alm::GramSolveResult gs =
                mbis_alm::solve_gram_symmetric(Mcon, rhs, 1e-8);
            std::vector<dassp::Mat> Ghat(nk);
            for (int ik = 0; ik < nk; ++ik)
            {
                Ghat[ik] = Hk[ik];
                for (int a = 0; a < mcon; ++a)
                {
                    for (int i = 0; i < nloc; ++i)
                    {
                        for (int j = 0; j < nloc; ++j)
                        {
                            Ghat[ik][i][j] += gs.mu[a] * Wk[ik][a][i][j];
                        }
                    }
                }
            }
            double proj_res = 0.0;
            for (int a = 0; a < mcon; ++a)
            {
                double v = 0.0;
                for (int ik = 0; ik < nk; ++ik)
                {
                    v += dassp::herm_trace(Wk[ik][a], Ghat[ik]);
                }
                proj_res = std::max(proj_res, std::abs(v));
            }

            // Cached chi0 response metric in the H,S eigenbasis for every k.
            std::vector<dassp::Mat> Rk(nk);
            double descent = 0.0;
            double norm_r = 0.0;
            for (int ik = 0; ik < nk; ++ik)
            {
                Rk[ik] = dassp::response_metric_apply_s_basis(
                    Xhk[ik], evhk[ik], Sk[ik], Yk[ik], Ghat[ik],
                    eps_reg, smearing_T);
                descent += dassp::herm_trace(Ghat[ik], Rk[ik]);
                for (int i = 0; i < nloc; ++i)
                {
                    for (int j = 0; j < nloc; ++j)
                    {
                        norm_r += std::norm(Rk[ik][i][j]);
                    }
                }
            }
            norm_r = std::sqrt(norm_r);

            // Global affine projection of Ynew = Y - R onto the moment
            // constraints and the electron number W0 = S (target N_e).
            double nelec = 0.0;
            for (int ik = 0; ik < nk; ++ik)
            {
                nelec += dassp::herm_trace(Sk[ik], Yk[ik]);
            }
            const int mext = mcon + 1;
            std::vector<std::vector<double>> Mext(
                mext, std::vector<double>(mext, 0.0));
            std::vector<double> bext(mext, 0.0);
            for (int a = 0; a < mcon; ++a)
            {
                bext[a] = bvec[a];
                for (int b = 0; b < mcon; ++b)
                {
                    Mext[a][b] = Mcon[a][b];
                }
                double cross = 0.0;
                for (int ik = 0; ik < nk; ++ik)
                {
                    cross += dassp::herm_trace(Wk[ik][a], Sk[ik]);
                }
                Mext[a][mcon] = cross;
                Mext[mcon][a] = cross;
            }
            bext[mcon] = nelec;
            double m_ss = 0.0;
            for (int ik = 0; ik < nk; ++ik)
            {
                m_ss += dassp::herm_trace(Sk[ik], Sk[ik]);
            }
            Mext[mcon][mcon] = m_ss;

            std::vector<dassp::Mat> Ynew(nk);
            for (int ik = 0; ik < nk; ++ik)
            {
                Ynew[ik] = dassp::zero_mat(nloc);
                for (int i = 0; i < nloc; ++i)
                {
                    for (int j = 0; j < nloc; ++j)
                    {
                        Ynew[ik][i][j] = Yk[ik][i][j] - Rk[ik][i][j];
                    }
                }
                dassp::hermitian_symmetrize(Ynew[ik]);
            }
            std::vector<double> cext(mext, 0.0);
            for (int a = 0; a < mcon; ++a)
            {
                for (int ik = 0; ik < nk; ++ik)
                {
                    cext[a] += dassp::herm_trace(Wk[ik][a], Ynew[ik]);
                }
            }
            for (int ik = 0; ik < nk; ++ik)
            {
                cext[mcon] += dassp::herm_trace(Sk[ik], Ynew[ik]);
            }
            std::vector<double> rhs_ext(mext, 0.0);
            for (int a = 0; a < mext; ++a)
            {
                rhs_ext[a] = bext[a] - cext[a];
            }
            const mbis_alm::GramSolveResult gs_ext =
                mbis_alm::solve_gram_symmetric(Mext, rhs_ext, 1e-10);
            for (int ik = 0; ik < nk; ++ik)
            {
                for (int a = 0; a < mcon; ++a)
                {
                    for (int i = 0; i < nloc; ++i)
                    {
                        for (int j = 0; j < nloc; ++j)
                        {
                            Ynew[ik][i][j] += gs_ext.mu[a] * Wk[ik][a][i][j];
                        }
                    }
                }
                for (int i = 0; i < nloc; ++i)
                {
                    for (int j = 0; j < nloc; ++j)
                    {
                        Ynew[ik][i][j] += gs_ext.mu[mcon] * Sk[ik][i][j];
                    }
                }
                dassp::hermitian_symmetrize(Ynew[ik]);
            }
            double feas_after = 0.0;
            for (int a = 0; a < mcon; ++a)
            {
                double v = 0.0;
                for (int ik = 0; ik < nk; ++ik)
                {
                    v += dassp::herm_trace(Wk[ik][a], Ynew[ik]);
                }
                feas_after = std::max(feas_after, std::abs(v - bvec[a]));
            }
            double nelec_after = 0.0;
            for (int ik = 0; ik < nk; ++ik)
            {
                nelec_after += dassp::herm_trace(Sk[ik], Ynew[ik]);
            }
            double dy_norm = 0.0;
            for (int ik = 0; ik < nk; ++ik)
            {
                for (int i = 0; i < nloc; ++i)
                {
                    for (int j = 0; j < nloc; ++j)
                    {
                        dy_norm += std::norm(Ynew[ik][i][j] - Yk[ik][i][j]);
                    }
                }
            }
            dy_norm = std::sqrt(dy_norm);

            GlobalV::ofs_running
                << "[dassp-adapter] outer=" << outer_step
                << " nk=" << nk << " nloc=" << nloc << " mcon=" << mcon
                << " maxResH=" << max_res_h << " maxOrthH=" << max_orth_h
                << " maxResA=" << max_res_a << " maxOrthA=" << max_orth_a
                << " eigA=[" << min_eig_a << "," << max_eig_a << "]"
                << " Qres=" << q_res << " gramRank=" << gs.rank
                << " projRes=" << proj_res
                << " descent=" << descent << " normR=" << norm_r
                << " smearingT=" << smearing_T
                << " feasAfter=" << feas_after
                << " traceErrAfter=" << std::abs(nelec_after - nelec)
                << " dYnorm=" << dy_norm << "\n";
        }
        else
        {
            GlobalV::ofs_running
                << "[dassp-adapter] outer=" << outer_step
                << " skipped (dense_ok=" << dense_ok << " z_only=" << z_only
                << " mcon=" << cats.size() << ")\n";
        }
    }

    // Branch: real LCAO DASSP/dense-lambda inner single loop (default for
    // sc_lambda_strategy=dassp on supported non-collinear layouts). Unsupported
    // cases fall back to the legacy BFGS path inside the method.
    if (this->nspin_ == 4 && this->npol_ == 2 && this->p_hamilt != nullptr
        && this->dm_ != nullptr && this->ParaV != nullptr
        && this->pelec != nullptr)
    {
        this->run_dassp_lcao_inner(outer_step);
        return;
    }

    // Branch: the SCF-level DASSP single loop is not implemented yet. Announce
    // and delegate to the legacy BFGS loop so the run still converges to a
    // physically valid result (never a silent no-op or unvalidated update).
    ModuleBase::WARNING("DeltaSpin",
        "sc_lambda_strategy=dassp: the SCF-level DASSP single loop is not yet "
        "implemented in this build; falling back to the BFGS lambda loop. "
        "The validated ADMM core lives in dassp_solver.h; LCAO plumbing is "
        "pending (see docs/superpowers/specs/"
        "2026-12-08-dassp-scf-single-loop-refactor-design.md).");
    this->run_lambda_loop(outer_step);
}

/// @brief Fixed-H inner DASSP single-loop solver for real LCAO data.
template <>
void spinconstrain::SpinConstrain<std::complex<double>>::run_dassp_lcao_inner(int outer_step)
{
    ModuleBase::TITLE("module_deltaspin", "run_dassp_lcao_inner");
    const int nat = this->get_nat();
    const int nloc = this->ParaV->nrow;
    const int ld = this->dm_->get_DMK_nrow();
    const int nc = this->dm_->get_DMK_ncol();
    const int nk = this->kv_.get_nks();
    const int nbands = this->pelec->wg.nc;
    // Branch: validate the dense serial non-collinear layout before touching
    // the constraint potential or density matrix.
    const bool layout_ok = (nloc == this->ParaV->get_global_row_size()
        && ld == nloc && nc == nloc && nloc % 2 == 0 && nk > 0
        && nbands > 0);
    auto* op = static_cast<hamilt::DeltaSpin<
        hamilt::OperatorLCAO<std::complex<double>, std::complex<double>>>*>(
        this->p_operator);
    const auto& clist = op->get_constraint_atom_list();
    std::vector<int> cats;
    // Flattened constraint list: one entry per constrained atom component
    // (0=x, 1=y, 2=z), so W_a = sigma_alpha (x) P_atom.
    std::vector<std::pair<int, int>> comps;
    bool proj_ok = true;
    for (int iat = 0; iat < nat; ++iat)
    {
        // Branch: collect constrained atoms and their active spin components.
        if (clist[iat])
        {
            if (iat < static_cast<int>(this->constrain_.size()))
            {
                for (int ic = 0; ic < 3; ++ic)
                {
                    // Branch: only constrained spin components are added.
                    if (this->constrain_[iat][ic] != 0)
                    {
                        comps.push_back(std::make_pair(iat, ic));
                    }
                }
            }
            // Branch: projector dimensions must match the spinor DMK.
            if (op->get_pre_hr(iat) == nullptr
                || op->get_pre_hr(iat)->get_nbasis() != nloc)
            {
                proj_ok = false;
            }
            cats.push_back(iat);
        }
    }
    // Branch: unsupported layout -> legacy BFGS fallback (explicit log).
    if (!layout_ok || !proj_ok || comps.empty())
    {
        GlobalV::ofs_running
            << "[dassp-inner] outer=" << outer_step
            << " unsupported layout -> falling back to BFGS"
            << " (layout_ok=" << layout_ok
            << " proj_ok=" << proj_ok << " mcon=" << comps.size() << ")\n";
        this->run_lambda_loop(outer_step);
        return;
    }
    const int mcon = static_cast<int>(comps.size());
    const int p = std::min(nbands, nloc);

    // Parse opt-in tuning knobs from INPUT / environment overrides.
    double beta = PARAM.inp.dassp_beta;
    if (const char* e = std::getenv("ABA_DASSP_BETA")) { beta = std::atof(e); }
    double delta = PARAM.inp.dassp_delta;
    if (const char* e = std::getenv("ABA_DASSP_DELTA")) { delta = std::atof(e); }
    double tau = PARAM.inp.dassp_tau;
    if (const char* e = std::getenv("ABA_DASSP_TAU")) { tau = std::atof(e); }
    int max_inner = 12;
    if (const char* e = std::getenv("ABA_DASSP_LOOP_ITERS")) { max_inner = std::atoi(e); }
    // Default inner solver: dense fixed-H constrained diagonalization with
    // self-consistent occupations (no ADMM loop needed). Set
    // ABA_DASSP_DENSE_LAMBDA=0 to fall back to the experimental ADMM loop.
    bool use_dense_lambda = true;
    if (const char* e = std::getenv("ABA_DASSP_DENSE_LAMBDA"))
    {
        const std::string val(e);
        use_dense_lambda = !(val == "0" || val == "false" || val == "off");
    }
    // Branch: skip the ADMM loop when the dense lambda solver is active.
    if (use_dense_lambda)
    {
        max_inner = 0;
    }
    double align_tol = 1e-2;
    if (const char* e = std::getenv("ABA_DASSP_ALIGN_TOL")) { align_tol = std::atof(e); }
    double trust_frac = 0.05;
    if (const char* e = std::getenv("ABA_DASSP_TRUST")) { trust_frac = std::atof(e); }
    double eps_reg = 1e-4;
    if (const char* e = std::getenv("ABA_DASSP_EPS_REG")) { eps_reg = std::atof(e); }
    bool use_chi0 = true;
    if (const char* e = std::getenv("ABA_DASSP_METRIC"))
    {
        use_chi0 = (std::string(e) == "chi0");
    }
    bool use_exact_ystep = false;
    if (const char* e = std::getenv("ABA_DASSP_YSTEP"))
    {
        use_exact_ystep = (std::string(e) == "exact");
    }
    // Branch: constraint-operator pairing convention for the inner loop.
    // The default "wao" pairing (W_AO directly, with the wk-rescaled density)
    // empirically matches the code's cal_mi_lcao/DMR convention (direct-write
    // Mi == target to machine precision) and DeltaSpin's H_eff = H + lambda W;
    // "wd" uses the transposed W_AO^T for comparison.
    bool use_wao_pairing = true;
    if (const char* e = std::getenv("ABA_DASSP_PAIRING"))
    {
        use_wao_pairing = (std::string(e) != "wd");
    }
    const double feas_tol = this->sc_thr_;

    // Reset acceleration state and construct pure-KS H_k (lambda + penalty = 0)
    // so the DASSP functional f(Y) is the unconstrained KS energy.
    this->acceleration_active_ = false;
    this->acceleration_subspace_built_ = false;
    this->subspace_just_activated_ = false;
    this->free_lcao_subspace_cache();
    this->last_dassp_qres_ = 0.0;
    const auto lambda_prev_inner = this->lambda_;
    this->penalty_.assign(nat, ModuleBase::Vector3<double>(0.0, 0.0, 0.0));
    this->lambda_.assign(nat, ModuleBase::Vector3<double>(0.0, 0.0, 0.0));
    op->update_lambda();
    auto* ht = static_cast<hamilt::Hamilt<std::complex<double>>*>(this->p_hamilt);

    using dspin_zc = std::complex<double>;
    using dspin_zvec = std::vector<dspin_zc>;
    // All per-k matrices below live in the orthonormal tilde representation:
    //   Dtilde = L^H Y_AO L,  Wtilde = L^{-1} W_AO L^{-H},
    //   Htilde = L^{-1} H_AO L^{-H}, with S = L L^H.
    // The X-step and chi0 metric then use the standard Hermitian inner product.
    std::vector<dspin_zvec> Hk(nk), Yk(nk), Lk(nk), Linvk(nk);
    std::vector<std::vector<dspin_zvec>> Wk(
        nk, std::vector<dspin_zvec>(mcon));
    std::vector<dspin_zvec> Xhk(nk);
    std::vector<std::vector<double>> evhk(nk);
    std::vector<std::vector<double>> occref(nk);
    std::vector<std::vector<double>> occw(nk);
    std::vector<double> wks(nk, 1.0);

    for (int ik = 0; ik < nk; ++ik)
    {
        // Per-k weight: DMK already carries wk; divide it out so the DASSP
        // density has standard [0,1] occupation weights (projector-like P).
        double wk = 1.0;
        if (ik < static_cast<int>(this->kv_.wk.size()))
        {
            wk = this->kv_.wk[ik];
        }
        // Branch: guard a non-positive k weight.
        if (!(wk > 1e-12))
        {
            wk = 1.0;
        }
        wks[ik] = wk;
        ht->updateHk(ik);
        hamilt::MatrixBlock<std::complex<double>> hmat, smat;
        ht->matrix(hmat, smat);
        dspin_zvec H_ao(hmat.p, hmat.p + static_cast<size_t>(nloc) * nloc);
        dspin_zvec S_ao(smat.p, smat.p + static_cast<size_t>(nloc) * nloc);
        dspin_zvec Y_ao(static_cast<size_t>(nloc) * nloc, dspin_zc(0.0, 0.0));
        const std::complex<double>* yptr = this->dm_->get_DMK_pointer(ik);
        for (size_t idx = 0; idx < Y_ao.size(); ++idx)
        {
            Y_ao[idx] = yptr[idx];
        }
        dspin_hsym_flat(H_ao, nloc);
        dspin_hsym_flat(S_ao, nloc);
        dspin_hsym_flat(Y_ao, nloc);
        // ABACUS DMK stores the transpose of the standard density matrix
        // (psi1 = conj(psi)*wg, psi2 = psi -> DMK = psi1 psi2^T = D^T).
        // Work with the standard density D so the generalized metric and
        // energy gradient (Tr(H D)) have their usual covariant forms.
        dspin_zvec D_ao(static_cast<size_t>(nloc) * nloc, dspin_zc(0.0, 0.0));
        for (int i = 0; i < nloc; ++i)
        {
            for (int j = 0; j < nloc; ++j)
            {
                D_ao[static_cast<size_t>(i) + static_cast<size_t>(j) * nloc]
                    = Y_ao[static_cast<size_t>(j) + static_cast<size_t>(i) * nloc] / wk;
            }
        }
        dspin_zvec L;
        // Branch: a non-PD overlap is unsupported -> fall back to BFGS.
        if (!dspin_cholesky_lower_flat(S_ao, L, nloc))
        {
            GlobalV::ofs_running << "[dassp-inner] outer=" << outer_step
                                 << " non-PD overlap at ik=" << ik
                                 << " -> falling back to BFGS\n";
            this->run_lambda_loop(outer_step);
            return;
        }
        dspin_zvec Linv;
        dspin_invert_lower_flat(L, Linv, nloc);
        Linvk[ik] = Linv;
        dspin_zvec tmp;
        dspin_zvec Ht;
        // Htilde = wk * Linv H_ao Linv^H (gradient wrt the wk-rescaled density).
        dspin_gemm_cm('N', 'N', Linv, H_ao, tmp, nloc);
        dspin_gemm_cm('N', 'C', tmp, Linv, Ht, nloc);
        for (size_t idx = 0; idx < Ht.size(); ++idx)
        {
            Ht[idx] *= wk;
        }
        dspin_hsym_flat(Ht, nloc);
        // Dtilde = L^H D_ao L.
        dspin_zvec Yt;
        dspin_gemm_cm('C', 'N', L, D_ao, tmp, nloc);
        dspin_gemm_cm('N', 'N', tmp, L, Yt, nloc);
        dspin_hsym_flat(Yt, nloc);

        // Build W_a(k) = sigma_alpha (x) P_atom(k) in AO and transform to tilde.
        // Cache the folded orbital projector per constrained atom (one per ik).
        std::vector<std::vector<std::complex<double>>> folded_proj(nat);
        std::vector<bool> has_folded(nat, false);
        for (int a = 0; a < mcon; ++a)
        {
            const int iat = comps[a].first;
            const int ic = comps[a].second;
            // Branch: fold the atom projector once and reuse for all components.
            if (!has_folded[iat])
            {
                const auto* pre = op->get_pre_hr(iat);
                const int nb = pre->get_nbasis();
                folded_proj[iat].assign(static_cast<size_t>(nb) * nb, 0.0);
                folding_HR(*pre, folded_proj[iat].data(),
                           this->kv_.kvec_d[ik], nb, 1);
                has_folded[iat] = true;
            }
            const auto& Pk = folded_proj[iat];
            const int nb = nloc;
            std::complex<double> sig[2][2] = {
                {std::complex<double>(0.0, 0.0), std::complex<double>(0.0, 0.0)},
                {std::complex<double>(0.0, 0.0), std::complex<double>(0.0, 0.0)}};
            // Branch: Pauli matrices in the DeltaSpin convention (y transposed,
            // verified by ABA_DASSP_WCONV on real Fe2 H(k)).
            if (ic == 0)
            {
                sig[0][1] = 1.0;
                sig[1][0] = 1.0;
            }
            else if (ic == 1)
            {
                sig[0][1] = std::complex<double>(0.0, 1.0);
                sig[1][0] = std::complex<double>(0.0, -1.0);
            }
            else
            {
                sig[0][0] = 1.0;
                sig[1][1] = -1.0;
            }
            dspin_zvec W_ao(static_cast<size_t>(nloc) * nloc, dspin_zc(0.0, 0.0));
            const int norb = nloc / 2;
            for (int mu = 0; mu < norb; ++mu)
            {
                for (int nu = 0; nu < norb; ++nu)
                {
                    // pre_hr is spin-identity in the interleaved spinor layout:
                    // spin-0 block carries the orbital projector P_{mu,nu}.
                    const std::complex<double> Porb =
                        Pk[static_cast<size_t>(2 * mu) + static_cast<size_t>(2 * nu) * nb];
                    for (int s = 0; s < 2; ++s)
                    {
                        for (int t = 0; t < 2; ++t)
                        {
                            W_ao[static_cast<size_t>(2 * mu + s)
                                + static_cast<size_t>(2 * nu + t) * nloc]
                                = sig[s][t] * Porb;
                        }
                    }
                }
            }
            dspin_hsym_flat(W_ao, nloc);
            // Moment Tr(W_ao Y) = Tr(W_ao D^T) = Tr(W_ao^T D), so the
            // constraint operator in the standard-density variable is W_ao^T.
            // The opt-in "wao" pairing instead uses W_ao directly to match the
            // DeltaSpin Hamiltonian convention H_eff = H + lambda W_ao.
            dspin_zvec Wp(static_cast<size_t>(nloc) * nloc, dspin_zc(0.0, 0.0));
            if (use_wao_pairing)
            {
                Wp = W_ao;
            }
            else
            {
                for (int i = 0; i < nloc; ++i)
                {
                    for (int j = 0; j < nloc; ++j)
                    {
                        Wp[static_cast<size_t>(i) + static_cast<size_t>(j) * nloc]
                            = W_ao[static_cast<size_t>(j) + static_cast<size_t>(i) * nloc];
                    }
                }
            }
            // Wtilde = wk * Linv Wp Linv^H (constraint value invariant).
            dspin_zvec Wt;
            dspin_gemm_cm('N', 'N', Linv, Wp, tmp, nloc);
            dspin_gemm_cm('N', 'C', tmp, Linv, Wt, nloc);
            for (size_t idx = 0; idx < Wt.size(); ++idx)
            {
                Wt[idx] *= wk;
            }
            dspin_hsym_flat(Wt, nloc);
            Wk[ik][a] = Wt;
        }
        Hk[ik] = Ht;
        Yk[ik] = Yt;
        Lk[ik].assign(static_cast<size_t>(nloc) * nloc, dspin_zc(0.0, 0.0));

        // The ensemble spectral step does not use a frozen chi0 metric.
        if (std::getenv("ABA_ENSEMBLE")) continue;
        // Fixed-H orthonormal eigenbasis for the cached chi0 metric.
        dspin_diag_hermitian_flat(Hk[ik], evhk[ik], Xhk[ik], nloc);
        // Reference occupations f_i = [X^H D X]_ii for the linearized metric.
        occref[ik].assign(nloc, 0.0);
        {
            dspin_zvec Xh = Xhk[ik];
            for (int i = 0; i < nloc; ++i)
            {
                for (int j = i + 1; j < nloc; ++j)
                {
                    const dspin_zc tmp = std::conj(Xh[static_cast<size_t>(i) + static_cast<size_t>(j) * nloc]);
                    Xh[static_cast<size_t>(i) + static_cast<size_t>(j) * nloc]
                        = std::conj(Xh[static_cast<size_t>(j) + static_cast<size_t>(i) * nloc]);
                    Xh[static_cast<size_t>(j) + static_cast<size_t>(i) * nloc] = tmp;
                }
            }
            dspin_zvec tmp;
            dspin_zvec Dg;
            dspin_gemm_cm('N', 'N', Xh, Yk[ik], tmp, nloc);
            dspin_gemm_cm('N', 'N', tmp, Xhk[ik], Dg, nloc);
            for (int i = 0; i < nloc; ++i)
            {
                occref[ik][i] = std::real(
                    Dg[static_cast<size_t>(i) + static_cast<size_t>(i) * nloc]);
            }
            // Enforce a physical, positive-semidefinite chi0 metric: occupations
            // are clamped to [0,1] and made non-increasing with ascending band
            // energy (removes numerical noise/small negative virtual occupations
            // that would otherwise flip the sign of the response coefficient).
            for (int i = 0; i < nloc; ++i)
            {
                occref[ik][i] = std::min(1.0, std::max(0.0, occref[ik][i]));
                if (occref[ik][i] < 1e-12)
                {
                    occref[ik][i] = 0.0;
                }
                if (i > 0 && occref[ik][i] > occref[ik][i - 1])
                {
                    occref[ik][i] = occref[ik][i - 1];
                }
            }
            // Branch: optional debug of occupations vs band energies.
            if (ik == 0 && std::getenv("ABA_DASSP_DEBUG") != nullptr)
            {
                GlobalV::ofs_running << "[dassp-debug] occref(ev):";
                for (int i = 0; i < nloc; ++i)
                {
                    if (i < 6 || i == 8 || i == 30 || i == 36 || i == 50 || i > nloc - 4)
                    {
                        GlobalV::ofs_running << " (" << evhk[ik][i] << ","
                                             << occref[ik][i] << ")";
                    }
                }
                GlobalV::ofs_running << "\n";
            }
        }

        // Frozen sorted occupation weights for the X-step projector P.
        occw[ik].resize(p, 0.0);
        for (int ib = 0; ib < p; ++ib)
        {
            occw[ik][ib] = this->pelec->wg(ik, ib) / wk;
        }
        std::sort(occw[ik].begin(), occw[ik].end());
    }

    // Dedicated full-space spinor experiment. One fixed-ion case per process.
    if (std::getenv("ABA_ENSEMBLE"))
    {
        static ensfe::Solver solver;
        ensfe::Real b,mi;
        for (auto c:comps) {
            b.push_back(this->target_mag_[c.first][c.second]);
            mi.push_back(this->Mi_[c.first][c.second]);
        }
        ensfe::Real axis_dir(3, 0.0);
        for (int ia = 0; ia < this->get_nat(); ++ia)
        {
            const auto& tv = this->target_mag_[ia];
            const double tnorm = std::sqrt(tv.x * tv.x + tv.y * tv.y + tv.z * tv.z);
            if (tnorm > 1e-12)
            {
                axis_dir = {tv.x, tv.y, tv.z};
                break;
            }
        }
        solver.advance(outer_step,Yk,Hk,Wk,b,wks,nloc,PARAM.inp.nelec,
                       PARAM.inp.smearing_sigma,Occupy::gaussian_type,this->get_drho(),mi,axis_dir);
        // Only the initial KS step uses the native band arrays. Rebuild the
        // band contraction and generalized entropy directly from the full D.
        this->pelec->f_en.eband=ensfe::dot(Hk,Yk,wks);
        this->pelec->f_en.demet=solver.demet;
        // Report the chemical potential of the certified constrained refill.
        if (ensemble_certified() && (solver.ex || ensfe::option("ENS_VERIFY", 0.) != 0.))
        {
            this->pelec->eferm.ef = solver.efermi;
        }
        for (int ik=0;ik<nk;++ik)
        {
            dspin_zvec t,ao;
            dspin_gemm_cm('C','N',Linvk[ik],Yk[ik],t,nloc);
            dspin_gemm_cm('N','N',t,Linvk[ik],ao,nloc);
            dspin_hsym_flat(ao,nloc);
            auto* dmk=this->dm_->get_DMK_pointer(ik);
            for (int j=0;j<nloc;++j)
                for (int i=0;i<nloc;++i) dmk[i+j*nloc]=wks[ik]*ao[j+i*nloc];
        }
        this->dm_->cal_DMR();
        this->cal_mi_lcao(0);
        mi.clear();
        for (auto c:comps) mi.push_back(this->Mi_[c.first][c.second]);
        this->last_dassp_qres_=ensfe::error(mi,b);
        std::vector<ModuleBase::Vector3<double>> lforce(
            nat, ModuleBase::Vector3<double>(0.0, 0.0, 0.0));
        if (static_cast<int>(solver.last_lam.size()) == mcon)
        {
            for (int a = 0; a < mcon; ++a)
            {
                lforce[comps[a].first][comps[a].second] = solver.last_lam[a];
            }
            this->set_dassp_force_lambda(lforce);
        }
        return;
    }

    // Physical electron number under the wk-rescaled density: N_e = sum_k wk Tr(Dtilde_k).
    double nelec_phys = 0.0;
    for (int ik = 0; ik < nk; ++ik)
    {
        for (int i = 0; i < nloc; ++i)
        {
            nelec_phys += wks[ik] * std::real(
                Yk[ik][static_cast<size_t>(i) + static_cast<size_t>(i) * nloc]);
        }
    }

    // Branch: optional reachability diagnostic for the fixed-weight manifold
    // P = X W X^H: bounds of Tr(W_a P) over all S-orthonormal X.
    if (std::getenv("ABA_DASSP_DEBUG") != nullptr)
    {
        for (int a = 0; a < mcon; ++a)
        {
            double max_sum = 0.0;
            double min_sum = 0.0;
            for (int ik = 0; ik < nk; ++ik)
            {
                std::vector<double> ev_w;
                dspin_zvec Vw;
                dspin_diag_hermitian_flat(Wk[ik][a], ev_w, Vw, nloc);
                // occw[ik] is already ascending (size p <= nloc).
                for (int j = 0; j < p; ++j)
                {
                    max_sum += occw[ik][j] * ev_w[nloc - p + j];
                    min_sum += occw[ik][j] * ev_w[p - 1 - j];
                }
            }
            GlobalV::ofs_running << "[dassp-debug] reach a=" << a
                                 << " b=" << this->target_mag_[comps[a].first][comps[a].second]
                                 << " range=[" << min_sum << "," << max_sum << "]\n";
        }
    }

    // Initial electron number and moment targets; build the extended Gram
    // matrix for constraints {W_a} + {W0 = I, b0 = N_e = Tr(Dtilde)}.
    std::vector<double> bvec(mcon, 0.0);
    for (int a = 0; a < mcon; ++a)
    {
        bvec[a] = this->target_mag_[comps[a].first][comps[a].second];
    }
    double nelec = 0.0;
    for (int ik = 0; ik < nk; ++ik)
    {
        for (int i = 0; i < nloc; ++i)
        {
            nelec += std::real(Yk[ik][static_cast<size_t>(i) + static_cast<size_t>(i) * nloc]);
        }
    }
    const int mext = mcon + 1;
    std::vector<std::vector<double>> Mext(
        mext, std::vector<double>(mext, 0.0));
    for (int a = 0; a < mcon; ++a)
    {
        for (int b = 0; b < mcon; ++b)
        {
            double s = 0.0;
            for (int ik = 0; ik < nk; ++ik)
            {
                s += dspin_dot_herm_flat(Wk[ik][a], Wk[ik][b], nloc);
            }
            Mext[a][b] = s;
        }
        double cross = 0.0;
        for (int ik = 0; ik < nk; ++ik)
        {
            for (int i = 0; i < nloc; ++i)
            {
                cross += std::real(Wk[ik][a][static_cast<size_t>(i) + static_cast<size_t>(i) * nloc]);
            }
        }
        Mext[a][mcon] = cross;
        Mext[mcon][a] = cross;
    }
    Mext[mcon][mcon] = static_cast<double>(nk) * nloc;
    std::vector<double> bext(mext, 0.0);
    for (int a = 0; a < mcon; ++a)
    {
        bext[a] = bvec[a];
    }
    bext[mcon] = nelec;

    // Global energy scale so the ADMM penalty beta is dimensionless and
    // comparable to the paper's O(1) model (real Fe2 has ||H|| ~ 1e2 Ry).
    double e_scale = 0.0;
    for (int ik = 0; ik < nk; ++ik)
    {
        for (int i = 0; i < nloc; ++i)
        {
            e_scale = std::max(e_scale, std::fabs(evhk[ik][i]));
        }
    }
    if (e_scale < 1e-12)
    {
        e_scale = 1.0;
    }
    std::vector<dspin_zvec> Hsk(nk);
    std::vector<std::vector<double>> ev_scaled(nk);
    for (int ik = 0; ik < nk; ++ik)
    {
        Hsk[ik] = Hk[ik];
        for (size_t idx = 0; idx < Hsk[ik].size(); ++idx)
        {
            Hsk[ik][idx] /= e_scale;
        }
        ev_scaled[ik].resize(nloc);
        for (int i = 0; i < nloc; ++i)
        {
            ev_scaled[ik][i] = evhk[ik][i] / e_scale;
        }
    }
    GlobalV::ofs_running << "[dassp-inner] outer=" << outer_step
                         << " energy_scale=" << e_scale << "\n";

    // Helper: exact global affine projection of a per-k tilde density onto
    // moment constraints + electron number (I).
    auto affine_project_Y = [&](std::vector<dspin_zvec>& Yv,
                                std::vector<double>* mu_out = nullptr) {
        std::vector<double> caff(mext, 0.0);
        for (int a = 0; a < mcon; ++a)
        {
            for (int ik = 0; ik < nk; ++ik)
            {
                caff[a] += dspin_dot_herm_flat(Wk[ik][a], Yv[ik], nloc);
            }
        }
        for (int ik = 0; ik < nk; ++ik)
        {
            for (int i = 0; i < nloc; ++i)
            {
                caff[mcon] += std::real(
                    Yv[ik][static_cast<size_t>(i) + static_cast<size_t>(i) * nloc]);
            }
        }
        std::vector<double> rhs_aff(mext, 0.0);
        for (int a = 0; a < mext; ++a)
        {
            rhs_aff[a] = bext[a] - caff[a];
        }
        const mbis_alm::GramSolveResult gs_aff =
            mbis_alm::solve_gram_symmetric(Mext, rhs_aff, 1e-10);
        if (mu_out != nullptr)
        {
            *mu_out = gs_aff.mu;
        }
        for (int ik = 0; ik < nk; ++ik)
        {
            for (int a = 0; a < mcon; ++a)
            {
                for (size_t idx = 0; idx < Yv[ik].size(); ++idx)
                {
                    Yv[ik][idx] += gs_aff.mu[a] * Wk[ik][a][idx];
                }
            }
            for (int i = 0; i < nloc; ++i)
            {
                Yv[ik][static_cast<size_t>(i) + static_cast<size_t>(i) * nloc]
                    += dspin_zc(gs_aff.mu[mcon], 0.0);
            }
            dspin_hsym_flat(Yv[ik], nloc);
        }
    };

    // Precompute the metric-weighted constraint Gram K_ab = <W_a, R(W_b)>
    // and R(W_b) for the scaled-energy constraint tangent projection. For the
    // chi0 metric the trace constraint direction I is in the kernel (R(I)=0),
    // so its row/column is zero and the rank-revealing solve drops it.
    std::vector<std::vector<dspin_zvec>> RWext(
        nk, std::vector<dspin_zvec>(mext));
    std::vector<std::vector<double>> Kmetric(
        mext, std::vector<double>(mext, 0.0));
    const double eps_scaled = eps_reg / e_scale;
    for (int ik = 0; ik < nk; ++ik)
    {
        for (int a = 0; a < mext; ++a)
        {
            dspin_zvec Wmat;
            // Branch: last extended constraint is the identity (trace).
            if (a < mcon)
            {
                Wmat = Wk[ik][a];
            }
            else
            {
                Wmat.assign(static_cast<size_t>(nloc) * nloc, dspin_zc(0.0, 0.0));
                for (int i = 0; i < nloc; ++i)
                {
                    Wmat[static_cast<size_t>(i) + static_cast<size_t>(i) * nloc]
                        = dspin_zc(1.0, 0.0);
                }
            }
            if (use_chi0)
            {
                dspin_metric_apply_std_fixed_occ_flat(
                    Xhk[ik], ev_scaled[ik], occref[ik], Wmat,
                    RWext[ik][a], nloc, eps_scaled);
            }
            else
            {
                RWext[ik][a] = Wmat;
            }
        }
    }
    for (int a = 0; a < mext; ++a)
    {
        for (int b = 0; b < mext; ++b)
        {
            double val = 0.0;
            for (int ik = 0; ik < nk; ++ik)
            {
                // Branch: inner product with I is the matrix trace.
                if (a < mcon)
                {
                    val += dspin_dot_herm_flat(Wk[ik][a], RWext[ik][b], nloc);
                }
                else
                {
                    for (int i = 0; i < nloc; ++i)
                    {
                        val += std::real(RWext[ik][b][
                            static_cast<size_t>(i) + static_cast<size_t>(i) * nloc]);
                    }
                }
            }
            Kmetric[a][b] = val;
        }
    }

    // Initial Y must be feasible (projected onto constraints + electron number)
    // before starting ADMM; the X-step projector P from the initial density may
    // not yet satisfy the target moments.
    affine_project_Y(Yk);

    std::vector<double> muhat(mext, 0.0);
    double align_rel = 1.0;
    double feas = 1.0;
    double last_eta = 0.0;
    bool converged = false;
    int last_it = 0;

    for (int it = 0; it < max_inner; ++it)
    {
        last_it = it;
        // ---- X step: P_k = sum w_j x_j x_j^H from A = Y + (1-delta)/beta L ----
        std::vector<dspin_zvec> Pk(nk);
        double norm_y2 = 0.0;
        double diff2 = 0.0;
        const double dual_coef = (1.0 - delta) / beta;
        for (int ik = 0; ik < nk; ++ik)
        {
            dspin_zvec A = Yk[ik];
            for (size_t idx = 0; idx < A.size(); ++idx)
            {
                A[idx] += dual_coef * Lk[ik][idx];
            }
            std::vector<double> ev_a;
            dspin_zvec VA;
            dspin_diag_hermitian_flat(A, ev_a, VA, nloc);
            Pk[ik].assign(static_cast<size_t>(nloc) * nloc, dspin_zc(0.0, 0.0));
            for (int col = 0; col < p; ++col)
            {
                const int ecol = nloc - p + col;
                const double w = occw[ik][col];
                // Branch: zero-occupation virtual modes do not enter P.
                if (w == 0.0)
                {
                    continue;
                }
                for (int i = 0; i < nloc; ++i)
                {
                    const dspin_zc vi = VA[static_cast<size_t>(i) + static_cast<size_t>(ecol) * nloc];
                    for (int j = 0; j < nloc; ++j)
                    {
                        Pk[ik][static_cast<size_t>(i) + static_cast<size_t>(j) * nloc]
                            += w * vi * std::conj(VA[static_cast<size_t>(j) + static_cast<size_t>(ecol) * nloc]);
                    }
                }
            }
            dspin_hsym_flat(Pk[ik], nloc);
            // Branch: optional debug of the X-step spectrum vs frozen weights.
            if (it == 0 && ik == 0 && std::getenv("ABA_DASSP_DEBUG") != nullptr)
            {
                GlobalV::ofs_running << "[dassp-debug] ev_a top/bottom:";
                for (int j = 0; j < nloc; ++j)
                {
                    if (j < 5 || j >= nloc - 5)
                    {
                        GlobalV::ofs_running << " " << ev_a[j];
                    }
                }
                GlobalV::ofs_running << " | occw:";
                for (int j = 0; j < std::min(p, 8); ++j)
                {
                    GlobalV::ofs_running << " " << occw[ik][j];
                }
                GlobalV::ofs_running << " ... ";
                for (int j = std::max(0, p - 4); j < p; ++j)
                {
                    GlobalV::ofs_running << " " << occw[ik][j];
                }
                GlobalV::ofs_running << "\n";
            }
            for (size_t idx = 0; idx < Yk[ik].size(); ++idx)
            {
                norm_y2 += std::norm(Yk[ik][idx]);
                diff2 += std::norm(Yk[ik][idx] - Pk[ik][idx]);
            }
        }
        align_rel = std::sqrt(diff2 / std::max(norm_y2, 1e-30));
        const double norm_y = std::sqrt(norm_y2);
        // Branch: optional diagnostic of projector feasibility (moments of P).
        double feas_p = 0.0;
        if (std::getenv("ABA_DASSP_DEBUG") != nullptr)
        {
            for (int a = 0; a < mcon; ++a)
            {
                double qp = 0.0;
                for (int ik = 0; ik < nk; ++ik)
                {
                    qp += dspin_dot_herm_flat(Wk[ik][a], Pk[ik], nloc);
                }
                feas_p = std::max(feas_p, std::abs(qp - bvec[a]));
            }
            GlobalV::ofs_running << "[dassp-debug] it=" << it
                                 << " feasP=" << feas_p
                                 << " QP0=" << (mcon > 0 ? dspin_dot_herm_flat(Wk[0][0], Pk[0], nloc) : 0.0)
                                 << "\n";
        }

        // ---- Y step: G_k = H_k/E_scale + (1-delta)L_k + beta(Y_k - P_k) ----
        std::vector<dspin_zvec> G(nk);
        for (int ik = 0; ik < nk; ++ik)
        {
            G[ik] = Hsk[ik];
            for (size_t idx = 0; idx < G[ik].size(); ++idx)
            {
                G[ik][idx] += (1.0 - delta) * Lk[ik][idx]
                    + beta * (Yk[ik][idx] - Pk[ik][idx]);
            }
            dspin_hsym_flat(G[ik], nloc);
        }

        // Constraint-normal projection of G over all k (moments + trace).
        std::vector<double> cext(mext, 0.0);
        for (int a = 0; a < mcon; ++a)
        {
            for (int ik = 0; ik < nk; ++ik)
            {
                cext[a] += dspin_dot_herm_flat(Wk[ik][a], G[ik], nloc);
            }
        }
        for (int ik = 0; ik < nk; ++ik)
        {
            for (int i = 0; i < nloc; ++i)
            {
                cext[mcon] += std::real(
                    G[ik][static_cast<size_t>(i) + static_cast<size_t>(i) * nloc]);
            }
        }
        std::vector<double> rhs_proj(mext, 0.0);
        for (int a = 0; a < mext; ++a)
        {
            rhs_proj[a] = -cext[a];
        }
        const mbis_alm::GramSolveResult gs_proj =
            mbis_alm::solve_gram_symmetric(Mext, rhs_proj, 1e-8);
        muhat = gs_proj.mu;

        std::vector<dspin_zvec> Ghat(nk);
        for (int ik = 0; ik < nk; ++ik)
        {
            Ghat[ik] = G[ik];
            for (int a = 0; a < mcon; ++a)
            {
                for (size_t idx = 0; idx < Ghat[ik].size(); ++idx)
                {
                    Ghat[ik][idx] += muhat[a] * Wk[ik][a][idx];
                }
            }
            for (int i = 0; i < nloc; ++i)
            {
                Ghat[ik][static_cast<size_t>(i) + static_cast<size_t>(i) * nloc]
                    += dspin_zc(muhat[mcon], 0.0);
            }
            dspin_hsym_flat(Ghat[ik], nloc);
        }

        // Branch: exact Y-block minimization for the quadratic augmented
        // Lagrangian with linearized f(Y) = Tr(H̃ D̃):
        //   Y* = P - (H̃ + (1-delta)Λ)/beta  projected onto constraints.
        // Useful as a fast/stable reference for the ADMM fixed-point and λ.
        if (use_exact_ystep)
        {
            std::vector<dspin_zvec> Yexact(nk);
            for (int ik = 0; ik < nk; ++ik)
            {
                Yexact[ik].resize(static_cast<size_t>(nloc) * nloc);
                for (size_t idx = 0; idx < Yexact[ik].size(); ++idx)
                {
                    Yexact[ik][idx] = Pk[ik][idx]
                        - (Hsk[ik][idx] + (1.0 - delta) * Lk[ik][idx]) / beta;
                }
                dspin_hsym_flat(Yexact[ik], nloc);
            }
            std::vector<double> mu_aff(mext, 0.0);
            affine_project_Y(Yexact, &mu_aff);
            // Physical multiplier estimate from the exact-Y affine shift:
            // (H̃ + (1-δ)Λ̃)/β = Σ mu_aff W, so λ_aff = -E_scale β mu_aff
            // (we also log + for sign cross-check).
            std::vector<double> muhat_aff(mcon, 0.0);
            for (int a = 0; a < mcon; ++a)
            {
                muhat_aff[a] = -beta * mu_aff[a];
            }
            if (std::getenv("ABA_DASSP_DEBUG") != nullptr)
            {
                GlobalV::ofs_running << "[dassp-debug] it=" << it
                                     << " muhat=" << (mcon > 0 ? e_scale * muhat[0] : 0.0)
                                     << " muhat_aff=" << (mcon > 0 ? e_scale * muhat_aff[0] : 0.0)
                                     << " (2nd: " << (mcon > 1 ? e_scale * muhat[1] : 0.0)
                                     << "," << (mcon > 1 ? e_scale * muhat_aff[1] : 0.0)
                                     << ")\n";
            }
            Yk.swap(Yexact);
            feas = 0.0;
            for (int a = 0; a < mcon; ++a)
            {
                double q = 0.0;
                for (int ik = 0; ik < nk; ++ik)
                {
                    q += dspin_dot_herm_flat(Wk[ik][a], Yk[ik], nloc);
                }
                feas = std::max(feas, std::abs(q - bvec[a]));
            }
            for (int ik = 0; ik < nk; ++ik)
            {
                for (size_t idx = 0; idx < Lk[ik].size(); ++idx)
                {
                    Lk[ik][idx] = (1.0 - delta) * Lk[ik][idx]
                        + tau * beta * (Yk[ik][idx] - Pk[ik][idx]);
                }
                dspin_hsym_flat(Lk[ik], nloc);
            }
            GlobalV::ofs_running
                << "[dassp-inner] outer=" << outer_step << " it=" << it
                << " (exactY) align=" << align_rel << " feas=" << feas
                << " mu0=" << (mcon > 0 ? e_scale * muhat[0] : 0.0)
                << " mu1=" << (mcon > 1 ? e_scale * muhat[1] : 0.0)
                << "\n";
            // Branch: convergence check on the exact-Y path.
            if (it >= 1 && align_rel < align_tol && feas < feas_tol)
            {
                converged = true;
                break;
            }
            continue;
        }

        // Metric-weighted constrained gradient step:
        //   Rg = R(G),  K alpha = W^T Rg,  dir = Rg - sum_a alpha_a R(W_a),
        // so dir is tangent to all affine constraints and
        // <G, dir> = <G - W alpha, R(G - W alpha)> >= 0 (descent).
        std::vector<dspin_zvec> Rg(nk);
        for (int ik = 0; ik < nk; ++ik)
        {
            // Branch: chi0 response metric (default) or plain identity metric.
            if (use_chi0)
            {
                dspin_metric_apply_std_fixed_occ_flat(
                    Xhk[ik], ev_scaled[ik], occref[ik], G[ik], Rg[ik],
                    nloc, eps_scaled);
            }
            else
            {
                Rg[ik] = G[ik];
            }
        }
        std::vector<double> cR(mext, 0.0);
        for (int a = 0; a < mext; ++a)
        {
            for (int ik = 0; ik < nk; ++ik)
            {
                // Branch: inner product with I is the matrix trace.
                if (a < mcon)
                {
                    cR[a] += dspin_dot_herm_flat(Wk[ik][a], Rg[ik], nloc);
                }
                else
                {
                    for (int i = 0; i < nloc; ++i)
                    {
                        cR[a] += std::real(Rg[ik][
                            static_cast<size_t>(i) + static_cast<size_t>(i) * nloc]);
                    }
                }
            }
        }
        std::vector<double> alpha_m(mext, 0.0);
        // Branch: solve the metric-weighted constraint Gram system.
        if (mext > 0)
        {
            const mbis_alm::GramSolveResult gs_metric =
                mbis_alm::solve_gram_symmetric(Kmetric, cR, 1e-10);
            alpha_m = gs_metric.mu;
        }
        std::vector<dspin_zvec> Rk(nk);
        double norm_r2 = 0.0;
        double norm_g2 = 0.0;
        double dot_gr = 0.0;
        for (int ik = 0; ik < nk; ++ik)
        {
            Rk[ik] = Rg[ik];
            for (int a = 0; a < mext; ++a)
            {
                for (size_t idx = 0; idx < Rk[ik].size(); ++idx)
                {
                    Rk[ik][idx] -= alpha_m[a] * RWext[ik][a][idx];
                }
            }
            dspin_hsym_flat(Rk[ik], nloc);
            dot_gr += dspin_dot_herm_flat(G[ik], Rk[ik], nloc);
            for (size_t idx = 0; idx < Rk[ik].size(); ++idx)
            {
                norm_r2 += std::norm(Rk[ik][idx]);
                norm_g2 += std::norm(G[ik][idx]);
            }
        }
        double obj_tr = 0.0;
        for (int ik = 0; ik < nk; ++ik)
        {
            obj_tr += dspin_dot_herm_flat(Hk[ik], Yk[ik], nloc);
        }
        const double norm_r = std::sqrt(norm_r2);
        const double eta_cap = (norm_r > 1e-30)
            ? std::min(1.0, trust_frac * norm_y / norm_r) : 0.0;
        // Exact minimizer of the quadratic augmented-Lagrangian model along
        // the metric direction: L(eta) = L0 - eta*dotGR + eta^2 beta/2 ||R||^2.
        double eta = eta_cap;
        // Branch: use the model optimum when it is positive and well-defined.
        if (dot_gr > 0.0 && beta * norm_r2 > 1e-30)
        {
            eta = std::min(eta_cap, dot_gr / (beta * norm_r2));
        }

        // Evaluate the scaled augmented Lagrangian (P fixed) for the current
        // and trial densities; the Y step should not increase it.
        auto eval_L = [&](const std::vector<dspin_zvec>& D) {
            double val = 0.0;
            for (int ik = 0; ik < nk; ++ik)
            {
                val += dspin_dot_herm_flat(Hsk[ik], D[ik], nloc);
                for (size_t idx = 0; idx < D[ik].size(); ++idx)
                {
                    const dspin_zc lam_eff = (1.0 - delta) * Lk[ik][idx];
                    const dspin_zc diff = D[ik][idx] - Pk[ik][idx];
                    val += std::real(std::conj(lam_eff) * diff)
                        + 0.5 * beta * std::norm(diff);
                }
            }
            return val;
        };
        const double L_current = eval_L(Yk);

        // Backtracking line search on the augmented Lagrangian after exact
        // affine re-projection; shrink eta until the model decreases.
        std::vector<dspin_zvec> Ynew(nk);
        bool accepted = false;
        for (int ls = 0; ls < 8; ++ls)
        {
            Ynew.resize(nk);
            for (int ik = 0; ik < nk; ++ik)
            {
                Ynew[ik] = Yk[ik];
                for (size_t idx = 0; idx < Ynew[ik].size(); ++idx)
                {
                    Ynew[ik][idx] -= eta * Rk[ik][idx];
                }
                dspin_hsym_flat(Ynew[ik], nloc);
            }
            affine_project_Y(Ynew);
            const double L_trial = eval_L(Ynew);
            // Branch: optional debug of the line-search trial.
            if (it == 0 && ls == 0 && std::getenv("ABA_DASSP_DEBUG") != nullptr)
            {
                double tan_res = 0.0;
                for (int a = 0; a < mcon; ++a)
                {
                    double v = 0.0;
                    for (int ik = 0; ik < nk; ++ik)
                    {
                        v += dspin_dot_herm_flat(Wk[ik][a], Rk[ik], nloc);
                    }
                    tan_res = std::max(tan_res, std::fabs(v));
                }
                GlobalV::ofs_running << "[dassp-debug] L_current=" << L_current
                                     << " L_trial(eta=" << eta << ")=" << L_trial
                                     << " tan=" << tan_res << " dotGR=" << dot_gr
                                     << "\n";
            }
            // Branch: accept a sufficient decrease or a tiny step floor.
            if (L_trial <= L_current - 1e-12 * std::max(1.0, std::fabs(L_current))
                || eta <= 1e-8)
            {
                accepted = true;
                break;
            }
            eta *= 0.5;
        }
        // Branch: if no trial decreased L, fall back to the final tiny step.
        if (!accepted)
        {
            Ynew = Yk;
        }
        last_eta = eta;
        Yk.swap(Ynew);

        // Feasibility of moment constraints after the projection.
        feas = 0.0;
        for (int a = 0; a < mcon; ++a)
        {
            double q = 0.0;
            for (int ik = 0; ik < nk; ++ik)
            {
                q += dspin_dot_herm_flat(Wk[ik][a], Yk[ik], nloc);
            }
            feas = std::max(feas, std::abs(q - bvec[a]));
        }

        // Dual Lambda update.
        for (int ik = 0; ik < nk; ++ik)
        {
            for (size_t idx = 0; idx < Lk[ik].size(); ++idx)
            {
                Lk[ik][idx] = (1.0 - delta) * Lk[ik][idx]
                    + tau * beta * (Yk[ik][idx] - Pk[ik][idx]);
            }
            dspin_hsym_flat(Lk[ik], nloc);
        }

        GlobalV::ofs_running
            << "[dassp-inner] outer=" << outer_step << " it=" << it
            << " align=" << align_rel << " feas=" << feas
            << " eta=" << eta << " normR=" << norm_r
            << " normG=" << std::sqrt(norm_g2) << " dotGR=" << dot_gr
            << " obj=" << obj_tr
            << " objScaled=" << obj_tr / e_scale
            << " mu0=" << (mcon > 0 ? e_scale * muhat[0] : 0.0)
            << (mcon > 1 ? " mu1=" : "") << (mcon > 1 ? e_scale * muhat[1] : 0.0)
            << "\n";

        // Branch: fixed-point reached (relative alignment + feasibility).
        if (it >= 1 && align_rel < align_tol && feas < feas_tol)
        {
            converged = true;
            break;
        }
    }

    // Branch: optional write-back of the final feasible tilde density to the
    // ABACUS DMK/DMR and direct moment check (bypassing the lambda/KS path) to
    // validate the S-transform and constraint operator conventions.
    if (std::getenv("ABA_DASSP_WRITE_DM") != nullptr)
    {
        for (int ik = 0; ik < nk; ++ik)
        {
            // D_AO = Linv^H Dtilde Linv; DMK = D_AO^T.
            dspin_zvec tmp_dm;
            dspin_zvec D_ao;
            dspin_gemm_cm('C', 'N', Linvk[ik], Yk[ik], tmp_dm, nloc);
            dspin_gemm_cm('N', 'N', tmp_dm, Linvk[ik], D_ao, nloc);
            dspin_hsym_flat(D_ao, nloc);
            std::complex<double>* dmk = this->dm_->get_DMK_pointer(ik);
            for (int i = 0; i < nloc; ++i)
            {
                for (int j = 0; j < nloc; ++j)
                {
                    // Restore the DMK k-weight convention: DMK = wk * D^T.
                    dmk[static_cast<size_t>(i) + static_cast<size_t>(j) * nloc]
                        = wks[ik] * D_ao[static_cast<size_t>(j) + static_cast<size_t>(i) * nloc];
                }
            }
        }
        this->dm_->cal_DMR();
        this->cal_mi_lcao(0);
        GlobalV::ofs_running << "[dassp-inner] direct-write Mi:";
        for (int a = 0; a < mcon; ++a)
        {
            const int iat = comps[a].first;
            const int ic = comps[a].second;
            GlobalV::ofs_running << " atom=" << iat << " comp=" << ic
                                 << " Mi=" << this->Mi_[iat][ic]
                                 << " target=" << this->target_mag_[iat][ic];
        }
        GlobalV::ofs_running << "\n";
    }

    // KKT least-squares multiplier extraction from the final DASSP density:
    // build the unweighted support projector P0 from the active eigenvalues of
    // the weighted density and solve
    //   min_lambda || (I - P0) (H + sum_a lambda_a W_a) P0 ||_F^2.
    // This gives the physical constrained-KS lambda directly from H, avoiding
    // contamination from the ADMM dual/penalty in muhat.
    std::vector<double> lambda_kkt(mcon, 0.0);
    bool have_kkt = false;
    if (std::getenv("ABA_DASSP_KKT_LAMBDA") != nullptr)
    {
        double occ_thr = 1e-2;
        if (const char* e = std::getenv("ABA_DASSP_KKT_OCC_THR"))
        {
            occ_thr = std::atof(e);
        }
        std::vector<std::vector<double>> Gkk(
            mcon, std::vector<double>(mcon, 0.0));
        std::vector<double> rhsk(mcon, 0.0);
        std::vector<int> active_cnt(nk, 0);
        std::vector<dspin_zvec> RHstore;
        std::vector<std::vector<dspin_zvec>> RWstore;
        for (int ik = 0; ik < nk; ++ik)
        {
            std::vector<double> evd;
            dspin_zvec Vd;
            dspin_diag_hermitian_flat(Yk[ik], evd, Vd, nloc);
            // Build unweighted support projector P0 and Q = I - P0.
            dspin_zvec P0(static_cast<size_t>(nloc) * nloc, dspin_zc(0.0, 0.0));
            for (int j = 0; j < nloc; ++j)
            {
                // Branch: only active (occupied-support) density modes enter P0.
                if (evd[j] > occ_thr)
                {
                    ++active_cnt[ik];
                    for (int i = 0; i < nloc; ++i)
                    {
                        const dspin_zc vi = Vd[static_cast<size_t>(i) + static_cast<size_t>(j) * nloc];
                        for (int l = 0; l < nloc; ++l)
                        {
                            P0[static_cast<size_t>(i) + static_cast<size_t>(l) * nloc]
                                += vi * std::conj(Vd[static_cast<size_t>(l) + static_cast<size_t>(j) * nloc]);
                        }
                    }
                }
            }
            dspin_zvec Q(static_cast<size_t>(nloc) * nloc, dspin_zc(0.0, 0.0));
            for (int i = 0; i < nloc; ++i)
            {
                Q[static_cast<size_t>(i) + static_cast<size_t>(i) * nloc] = dspin_zc(1.0, 0.0);
            }
            for (size_t idx = 0; idx < Q.size(); ++idx)
            {
                Q[idx] -= P0[idx];
            }
            // Residual R(M) = Q M P0.
            dspin_zvec tmp, QH, RP;
            dspin_gemm_cm('N', 'N', P0, P0, tmp, nloc); // no-op placeholder
            dspin_gemm_cm('N', 'N', Q, Hk[ik], tmp, nloc);
            dspin_gemm_cm('N', 'N', tmp, P0, QH, nloc);
            std::vector<dspin_zvec> RW(mcon);
            for (int a = 0; a < mcon; ++a)
            {
                dspin_gemm_cm('N', 'N', Q, Wk[ik][a], tmp, nloc);
                dspin_gemm_cm('N', 'N', tmp, P0, RW[a], nloc);
            }
            for (int a = 0; a < mcon; ++a)
            {
                for (int b = 0; b < mcon; ++b)
                {
                    Gkk[a][b] += dspin_dot_herm_flat(RW[a], RW[b], nloc);
                }
                rhsk[a] -= dspin_dot_herm_flat(RW[a], QH, nloc);
            }
            RHstore.push_back(QH);
            RWstore.push_back(RW);
        }
        {
            GlobalV::ofs_running << "[dassp-inner] kkt active_cnt:";
            for (int ik = 0; ik < nk; ++ik)
            {
                GlobalV::ofs_running << " " << active_cnt[ik];
            }
            GlobalV::ofs_running << "\n";
        }
        // Branch: solve the small KKT normal equations when well-posed.
        if (mcon > 0)
        {
            const mbis_alm::GramSolveResult gs_kkt =
                mbis_alm::solve_gram_symmetric(Gkk, rhsk, 1e-10);
            for (int a = 0; a < mcon; ++a)
            {
                lambda_kkt[a] = gs_kkt.mu[a];
            }
            have_kkt = true;
            // Compare KKT residuals for lambda_kkt and lambda_mu = e_scale*muhat.
            double res_kkt = 0.0;
            double res_mu = 0.0;
            for (int ik = 0; ik < nk; ++ik)
            {
                dspin_zvec R1 = RHstore[ik];
                dspin_zvec R2 = RHstore[ik];
                for (int a = 0; a < mcon; ++a)
                {
                    const double l1 = lambda_kkt[a];
                    const double l2 = e_scale * muhat[a];
                    for (size_t idx = 0; idx < R1.size(); ++idx)
                    {
                        R1[idx] += l1 * RWstore[ik][a][idx];
                        R2[idx] += l2 * RWstore[ik][a][idx];
                    }
                }
                res_kkt += dspin_dot_herm_flat(R1, R1, nloc);
                res_mu += dspin_dot_herm_flat(R2, R2, nloc);
            }
            GlobalV::ofs_running << "[dassp-inner] kkt lambda:";
            for (int a = 0; a < mcon; ++a)
            {
                GlobalV::ofs_running << " " << lambda_kkt[a];
            }
            GlobalV::ofs_running << " rank=" << gs_kkt.rank
                                 << " res_kkt=" << std::sqrt(res_kkt)
                                 << " res_mu=" << std::sqrt(res_mu)
                                 << " mu_phys:";
            for (int a = 0; a < mcon; ++a)
            {
                GlobalV::ofs_running << " " << e_scale * muhat[a];
            }
            GlobalV::ofs_running << std::endl;
        }
    }

    // Branch: dense fixed-H constrained diagonalization (opt-in
    // ABA_DASSP_DENSE_LAMBDA=1) to extract the physical lambda by Newton on
    // Q(lambda)=target using the frozen occupation weights and the same
    // tilde (Hk, Wk) used by the ADMM loop.
    std::vector<double> lambda_dense(mcon, 0.0);
    bool have_dense = false;
    if (use_dense_lambda && mcon > 0)
    {
        std::vector<double> lam(mcon, 0.0);
        // Branch: warm-start dense lambda from the previous outer SCF
        // multiplier (default) to cut Newton iterations; ABA_DASSP_DENSE_WARM=0
        // restores a cold start, and any other value uses the ADMM muhat.
        if (const char* e = std::getenv("ABA_DASSP_DENSE_WARM"))
        {
            const std::string val(e);
            // Branch: explicit cold start requested.
            if (val == "0" || val == "false" || val == "off")
            {
                // Keep lam at zero.
            }
            else
            {
                // Branch: warm start from the ADMM multiplier.
                for (int a = 0; a < mcon; ++a)
                {
                    lam[a] = e_scale * muhat[a];
                }
            }
        }
        else
        {
            // Branch: default warm start from the previous outer multiplier.
            double sign_prev = 1.0;
            if (const char* e = std::getenv("ABA_DASSP_LAMBDA_SIGN"))
            {
                sign_prev = std::atof(e);
            }
            if (std::fabs(sign_prev) > 1e-12)
            {
                for (int a = 0; a < mcon; ++a)
                {
                    lam[a] = lambda_prev_inner[comps[a].first][comps[a].second] / sign_prev;
                }
            }
        }
        double qres = 1e300;
        std::vector<dspin_zvec> Dlast(nk);
        std::vector<std::vector<double>> Jbroyd(
            mcon, std::vector<double>(mcon, 0.0));
        std::vector<double> lam_prev(mcon, 0.0);
        std::vector<double> Q_prev(mcon, 0.0);
        bool have_J = false;
        // Branch: reuse the previous outer SCF Jacobian as the initial
        // susceptibility guess to avoid finite-difference evaluations.
        if (this->dassp_dense_J_valid_
            && static_cast<int>(this->dassp_dense_J_cache_.size()) == mcon)
        {
            Jbroyd = this->dassp_dense_J_cache_;
            have_J = true;
        }
        bool have_prev = false;
        // Evaluate Q(lam), D(lam) with self-consistent smearing occupations
        // (global chemical potential across all k, fixed physical N_e).
        auto eval_q = [&](const std::vector<double>& lam_in,
                              std::vector<dspin_zvec>& Dout,
                              std::vector<double>& Qout) {
                std::vector<std::vector<double>> ev_store(nk);
                std::vector<dspin_zvec> V_store(nk);
                double emin = 1e300;
                double emax = -1e300;
                for (int ik = 0; ik < nk; ++ik)
                {
                    dspin_zvec Heff = Hk[ik];
                    for (int a = 0; a < mcon; ++a)
                    {
                        for (size_t idx = 0; idx < Heff.size(); ++idx)
                        {
                            Heff[idx] += lam_in[a] * Wk[ik][a][idx];
                        }
                    }
                    dspin_hsym_flat(Heff, nloc);
                    std::vector<double> ev;
                    dspin_zvec V;
                    dspin_diag_hermitian_flat(Heff, ev, V, nloc);
                    // H_eff is wk-scaled; recover physical eigenvalues.
                    for (int i = 0; i < nloc; ++i)
                    {
                        ev[i] /= wks[ik];
                        emin = std::min(emin, ev[i]);
                        emax = std::max(emax, ev[i]);
                    }
                    ev_store[ik] = ev;
                    V_store[ik] = V;
                }
                double sigma = PARAM.inp.smearing_sigma;
                if (!(sigma > 1e-12))
                {
                    sigma = 1e-3;
                }
                const int gtype = Occupy::gaussian_type;
                auto sum_occ = [&](const double mu) {
                    double s = 0.0;
                    for (int ik = 0; ik < nk; ++ik)
                    {
                        for (int i = 0; i < nloc; ++i)
                        {
                            s += wks[ik] * dspin_wgauss(
                                (mu - ev_store[ik][i]) / sigma, gtype);
                        }
                    }
                    return s;
                };
                double lo = emin - 20.0 * sigma;
                double hi = emax + 20.0 * sigma;
                // Branch: bisection for the Fermi level matching N_e.
                for (int bi = 0; bi < 100; ++bi)
                {
                    const double mid = 0.5 * (lo + hi);
                    // Branch: occupation increases with mu.
                    if (sum_occ(mid) < nelec_phys)
                    {
                        lo = mid;
                    }
                    else
                    {
                        hi = mid;
                    }
                }
                const double mu_e = 0.5 * (lo + hi);
                std::vector<double> Qsum(mcon, 0.0);
                for (int ik = 0; ik < nk; ++ik)
                {
                    dspin_zvec D(static_cast<size_t>(nloc) * nloc, dspin_zc(0.0, 0.0));
                    const auto& V = V_store[ik];
                    const auto& ev = ev_store[ik];
                    for (int j = 0; j < nloc; ++j)
                    {
                        const double w = std::min(1.0, std::max(0.0,
                            dspin_wgauss((mu_e - ev[j]) / sigma, gtype)));
                        // Branch: negligible occupations do not enter D.
                        if (w < 1e-12)
                        {
                            continue;
                        }
                        for (int i = 0; i < nloc; ++i)
                        {
                            const dspin_zc vi = V[static_cast<size_t>(i) + static_cast<size_t>(j) * nloc];
                            for (int k2 = 0; k2 < nloc; ++k2)
                            {
                                D[static_cast<size_t>(i) + static_cast<size_t>(k2) * nloc]
                                    += w * vi * std::conj(V[static_cast<size_t>(k2) + static_cast<size_t>(j) * nloc]);
                            }
                        }
                    }
                    dspin_hsym_flat(D, nloc);
                    Dout[ik] = D;
                    for (int a = 0; a < mcon; ++a)
                    {
                        Qsum[a] += dspin_dot_herm_flat(Wk[ik][a], D, nloc);
                    }
                }
                Qout = Qsum;
        };
        std::vector<double> Q;
        eval_q(lam, Dlast, Q);
        for (int nit = 0; nit < 15; ++nit)
        {
            qres = 0.0;
            std::vector<double> res(mcon, 0.0);
            for (int a = 0; a < mcon; ++a)
            {
                res[a] = Q[a] - bvec[a];
                qres = std::max(qres, std::abs(res[a]));
            }
            GlobalV::ofs_running << "[dassp-dense] nit=" << nit
                                 << " qres=" << qres;
            for (int a = 0; a < mcon; ++a)
            {
                GlobalV::ofs_running << " lam" << a << "=" << lam[a]
                                     << " Q" << a << "=" << Q[a];
            }
            GlobalV::ofs_running << "\n";
            // Branch: converged when max moment residual is below sc_thr.
            if (qres < this->sc_thr_)
            {
                have_dense = true;
                break;
            }
            // Jacobian J_ab = dQ_a / dlam_b: finite differences only on the
            // first iteration, then rank-1 Broyden updates.
            if (!have_J)
            {
                const double dlam = 1e-4;
                for (int b = 0; b < mcon; ++b)
                {
                    std::vector<double> lamp = lam;
                    lamp[b] += dlam;
                    std::vector<dspin_zvec> Dp(nk);
                    std::vector<double> Qp;
                    eval_q(lamp, Dp, Qp);
                    for (int a = 0; a < mcon; ++a)
                    {
                        Jbroyd[a][b] = (Qp[a] - Q[a]) / dlam;
                    }
                }
                // Symmetrize J (should be symmetric susceptibility).
                for (int a = 0; a < mcon; ++a)
                {
                    for (int b = a + 1; b < mcon; ++b)
                    {
                        const double avg = 0.5 * (Jbroyd[a][b] + Jbroyd[b][a]);
                        Jbroyd[a][b] = avg;
                        Jbroyd[b][a] = avg;
                    }
                }
                have_J = true;
            }
            else if (have_prev)
            {
                double dlam2 = 0.0;
                std::vector<double> dlamv(mcon, 0.0);
                std::vector<double> dq(mcon, 0.0);
                for (int a = 0; a < mcon; ++a)
                {
                    dlamv[a] = lam[a] - lam_prev[a];
                    dq[a] = Q[a] - Q_prev[a];
                    dlam2 += dlamv[a] * dlamv[a];
                }
                // Branch: apply the rank-1 secant update when the step is nonzero.
                if (dlam2 > 1e-20)
                {
                    std::vector<double> Jd(mcon, 0.0);
                    for (int a = 0; a < mcon; ++a)
                    {
                        for (int b = 0; b < mcon; ++b)
                        {
                            Jd[a] += Jbroyd[a][b] * dlamv[b];
                        }
                    }
                    for (int a = 0; a < mcon; ++a)
                    {
                        const double diff = (dq[a] - Jd[a]) / dlam2;
                        for (int b = 0; b < mcon; ++b)
                        {
                            Jbroyd[a][b] += diff * dlamv[b];
                        }
                    }
                    // Re-symmetrize after the rank-1 update.
                    for (int a = 0; a < mcon; ++a)
                    {
                        for (int b = a + 1; b < mcon; ++b)
                        {
                            const double avg = 0.5 * (Jbroyd[a][b] + Jbroyd[b][a]);
                            Jbroyd[a][b] = avg;
                            Jbroyd[b][a] = avg;
                        }
                    }
                }
            }
            std::vector<std::vector<double>> J = Jbroyd;
            std::vector<double> rhs_n(mcon, 0.0);
            for (int a = 0; a < mcon; ++a)
            {
                rhs_n[a] = -res[a];
            }
            const mbis_alm::GramSolveResult gs_n =
                mbis_alm::solve_gram_symmetric(J, rhs_n, 1e-10);
            // Backtracking line search on the moment residual (damped Newton),
            // with a Levenberg-Marquardt fallback when the Newton direction
            // fails to reduce the residual.
            std::vector<double> delta(gs_n.mu.begin(), gs_n.mu.end());
            bool accepted = false;
            auto attempt_delta = [&](const std::vector<double>& d_try,
                                      bool force_last) -> bool {
                bool finite_delta = true;
                for (double v : d_try)
                {
                    if (!std::isfinite(v))
                    {
                        finite_delta = false;
                        break;
                    }
                }
                // Branch: reject non-finite directions before line search.
                if (!finite_delta)
                {
                    return false;
                }
                double alpha = 1.0;
                std::vector<double> lam_last;
                std::vector<dspin_zvec> D_last;
                std::vector<double> Q_last;
                double q_last = qres;
                for (int ls = 0; ls < 10; ++ls)
                {
                    std::vector<double> lam_try = lam;
                    for (int a = 0; a < mcon; ++a)
                    {
                        lam_try[a] += alpha * d_try[a];
                    }
                    std::vector<dspin_zvec> Dtry(nk);
                    std::vector<double> Qtry;
                    eval_q(lam_try, Dtry, Qtry);
                    double qtry = 0.0;
                    for (int a = 0; a < mcon; ++a)
                    {
                        qtry = std::max(qtry, std::abs(Qtry[a] - bvec[a]));
                    }
                    // Branch: accept the first step that strictly reduces
                    // max|Q-target|.
                    if (qtry < qres)
                    {
                        lam_prev = lam;
                        Q_prev = Q;
                        lam.swap(lam_try);
                        Dlast.swap(Dtry);
                        Q.swap(Qtry);
                        qres = qtry;
                        have_prev = true;
                        return true;
                    }
                    lam_last = lam_try;
                    D_last = Dtry;
                    Q_last = Qtry;
                    q_last = qtry;
                    alpha *= 0.5;
                }
                // Branch: last-resort forced small step (legacy escape
                // behavior) only when explicitly requested after LM fallback.
                if (force_last && !lam_last.empty())
                {
                    lam_prev = lam;
                    Q_prev = Q;
                    lam.swap(lam_last);
                    Dlast.swap(D_last);
                    Q.swap(Q_last);
                    qres = q_last;
                    have_prev = true;
                    return true;
                }
                return false;
            };
            accepted = attempt_delta(delta, false);
            // Branch: Levenberg-Marquardt fallback with adaptive damping.
            if (!accepted)
            {
                double max_diag = 1e-30;
                for (int a = 0; a < mcon; ++a)
                {
                    double diag = 0.0;
                    for (int c = 0; c < mcon; ++c)
                    {
                        diag += J[a][c] * J[a][c];
                    }
                    max_diag = std::max(max_diag, diag);
                }
                const double rels[] = {1e-8, 1e-6, 1e-4, 1e-2, 1.0};
                for (double rel : rels)
                {
                    const double mu_lm = std::max(1e-30, rel * max_diag);
                    std::vector<std::vector<double>> Jtj(
                        mcon, std::vector<double>(mcon, 0.0));
                    std::vector<double> rhs_lm(mcon, 0.0);
                    for (int a = 0; a < mcon; ++a)
                    {
                        for (int b = 0; b < mcon; ++b)
                        {
                            double s = 0.0;
                            for (int c = 0; c < mcon; ++c)
                            {
                                s += J[c][a] * J[c][b];
                            }
                            Jtj[a][b] = s;
                        }
                        Jtj[a][a] += mu_lm;
                        double sr = 0.0;
                        for (int c = 0; c < mcon; ++c)
                        {
                            sr += J[c][a] * res[c];
                        }
                        rhs_lm[a] = -sr;
                    }
                    const mbis_alm::GramSolveResult gs_lm =
                        mbis_alm::solve_gram_symmetric(Jtj, rhs_lm, 1e-12);
                    std::vector<double> delta_lm(gs_lm.mu.begin(), gs_lm.mu.end());
                    if (attempt_delta(delta_lm, false))
                    {
                        accepted = true;
                        GlobalV::ofs_running
                            << "[dassp-dense] lm_fallback nit=" << nit
                            << " mu=" << mu_lm << "\n";
                        break;
                    }
                }
            }
            // Branch: preserve legacy escape behavior if both Newton/LM failed;
            // tag it so downstream diagnosis can distinguish it from progress.
            if (!accepted)
            {
                accepted = attempt_delta(delta, true);
                if (accepted)
                {
                    GlobalV::ofs_running
                        << "[dassp-dense] no_improve_forced nit=" << nit << "\n";
                }
            }
            have_dense = true;
            // Branch: no progress along Newton or LM directions -> stop.
            if (!accepted)
            {
                break;
            }
        }
        for (int a = 0; a < mcon; ++a)
        {
            lambda_dense[a] = lam[a];
        }
        // Branch: persist the latest Jacobian for warm-starting the next outer SCF.
        if (have_J)
        {
            this->dassp_dense_J_cache_ = Jbroyd;
            this->dassp_dense_J_valid_ = true;
        }
        Yk.swap(Dlast);
        this->last_dassp_qres_ = qres;
        GlobalV::ofs_running << "[dassp-dense] final lam:";
        for (int a = 0; a < mcon; ++a)
        {
            GlobalV::ofs_running << " " << lambda_dense[a];
        }
        GlobalV::ofs_running << " qres=" << qres << "\n";
    }

    // Write the physical multiplier lambda = muhat (moments only) and clear
    // the penalty channel; then perform one KS solve under H_KS + lambda W so
    // psi/eigenvalues/DMR/charge are consistent with existing outputs.
    double lambda_sign = 1.0;
    if (const char* e = std::getenv("ABA_DASSP_LAMBDA_SIGN"))
    {
        lambda_sign = std::atof(e);
    }
    this->lambda_.assign(nat, ModuleBase::Vector3<double>(0.0, 0.0, 0.0));
    for (int a = 0; a < mcon; ++a)
    {
        // Branch: prefer the dense fixed-H Newton lambda (default).
        double lam = e_scale * muhat[a];
        if (have_dense && use_dense_lambda)
        {
            lam = lambda_dense[a];
        }
        else if (have_kkt && std::getenv("ABA_DASSP_KKT_LAMBDA") != nullptr)
        {
            lam = lambda_kkt[a];
        }
        this->lambda_[comps[a].first][comps[a].second] = lambda_sign * lam;
    }
    this->penalty_.assign(nat, ModuleBase::Vector3<double>(0.0, 0.0, 0.0));
    this->acceleration_active_ = false;
    this->acceleration_subspace_built_ = false;
    this->subspace_just_activated_ = false;
    this->free_lcao_subspace_cache();
    this->cal_mw_from_lambda(0);
    this->update_psi_charge(this->lambda_.data(), true, true);

    // Branch: experimental direct dense-constrained DM write-back. Instead of
    // using the final KS solve density as the outer fixed-point output, write
    // the fixed-H dense constrained tilde density Yk back to DMK/DMR so the
    // outer mixer sees an exactly feasible constrained density matrix.
    bool dense_dm_writeback = (std::getenv("ABA_DASSP_WRITE_DENSE_DM") != nullptr);
    const char* dmk_proj_env = std::getenv("ABA_DASSP_OUTER_DMK");
    // Branch: pulay_proj mode couples DMK-space Pulay with dense constrained
    // output writeback so mixed inputs remain on the constraint manifold.
    if (dmk_proj_env != nullptr
        && std::string(dmk_proj_env) == "pulay_proj")
    {
        dense_dm_writeback = true;
    }
    if (have_dense && use_dense_lambda && dense_dm_writeback)
    {
        for (int ik = 0; ik < nk; ++ik)
        {
            dspin_zvec tmp_dm;
            dspin_zvec D_ao;
            dspin_gemm_cm('C', 'N', Linvk[ik], Yk[ik], tmp_dm, nloc);
            dspin_gemm_cm('N', 'N', tmp_dm, Linvk[ik], D_ao, nloc);
            dspin_hsym_flat(D_ao, nloc);
            std::complex<double>* dmk = this->dm_->get_DMK_pointer(ik);
            for (int i = 0; i < nloc; ++i)
            {
                for (int j = 0; j < nloc; ++j)
                {
                    dmk[static_cast<size_t>(i) + static_cast<size_t>(j) * nloc]
                        = wks[ik] * D_ao[static_cast<size_t>(j) + static_cast<size_t>(i) * nloc];
                }
            }
        }
        this->dm_->cal_DMR();
        this->cal_mi_lcao(0);
        GlobalV::ofs_running << "[dassp-inner] dense-write Mi:";
        for (int a = 0; a < mcon; ++a)
        {
            const int iat = comps[a].first;
            const int ic = comps[a].second;
            GlobalV::ofs_running << " atom=" << iat << " comp=" << ic
                                 << " Mi=" << this->Mi_[iat][ic]
                                 << " target=" << this->target_mag_[iat][ic];
        }
        GlobalV::ofs_running << "\n";
    }

    GlobalV::ofs_running
        << "[dassp-inner] outer=" << outer_step
        << " final converged=" << (converged ? "yes" : "no")
        << " iters=" << last_it + 1
        << " align=" << align_rel << " feas=" << feas
        << " eta=" << last_eta;
    for (int a = 0; a < mcon; ++a)
    {
        const int iat = comps[a].first;
        const int ic = comps[a].second;
        GlobalV::ofs_running << " lambda[" << iat << "," << ic << "]="
                             << this->lambda_[iat][ic]
                             << " Mi[" << iat << "," << ic << "]="
                             << this->Mi_[iat][ic];
    }
    GlobalV::ofs_running << "\n";
}

/// @brief DASSP density-space Y-step (TK=complex<double>): exact-feasibility
/// projection of the DMK onto the constrained moments (single-loop, nspin=4).
template <>
void spinconstrain::SpinConstrain<std::complex<double>>::run_dassp_density_step()
{
    ModuleBase::TITLE("module_deltaspin", "run_dassp_density_step");

    // Branch: only the serial, non-collinear, square spinor-DMK case is handled.
    if (this->nspin_ != 4 || this->npol_ != 2 || this->p_operator == nullptr
        || this->dm_ == nullptr || this->ParaV == nullptr)
    {
        return;
    }
    const int nrow = this->ParaV->nrow;
    const int ld = this->dm_->get_DMK_nrow();
    const int ncol = this->dm_->get_DMK_ncol();
    // Branch: distributed/odd layouts are not covered by this dense path.
    if (nrow % 2 != 0 || ld != nrow || ncol != nrow
        || nrow != this->ParaV->get_global_row_size())
    {
        return;
    }
    // Branch: only z-only constraints are projected here (multi-component
    // sigma_x/sigma_y directions are a future extension).
    auto* op = static_cast<hamilt::DeltaSpin<
        hamilt::OperatorLCAO<std::complex<double>, std::complex<double>>>*>(
        this->p_operator);
    const auto& clist = op->get_constraint_atom_list();
    for (int iat = 0; iat < this->get_nat(); ++iat)
    {
        if (!clist[iat] || iat >= static_cast<int>(this->constrain_.size()))
        {
            continue;
        }
        const auto& cr = this->constrain_[iat];
        if (cr.x != 0 || cr.y != 0 || cr.z == 0)
        {
            return;
        }
    }

    const int nk = this->kv_.get_nks();
    const int nat = this->get_nat();
    // Moments from the current (post-solve) DMR.
    this->cal_mi_lcao(0);
    // Operator Gram diagonal M_aa = sum_k Re Tr(P_a P_a) and moments Q_a.
    std::vector<double> Maa(nat, 0.0);
    std::vector<double> Qz(nat, 0.0);
    for (int ik = 0; ik < nk; ++ik)
    {
        const std::complex<double>* Y = this->dm_->get_DMK_pointer(ik);
        for (int iat = 0; iat < nat; ++iat)
        {
            if (!clist[iat])
            {
                continue;
            }
            const auto* pre = op->get_pre_hr(iat);
            const int nb = pre->get_nbasis();
            if (nb != nrow)
            {
                return;  // unexpected projector size -> skip the whole step
            }
            std::vector<std::complex<double>> Pk(
                static_cast<size_t>(nb) * nb, 0.0);
            folding_HR(*pre, Pk.data(), this->kv_.kvec_d[ik], nb, 1);
            for (int r = 0; r < nb; ++r)
            {
                for (int c = 0; c < nb; ++c)
                {
                    const std::complex<double> W =
                        Pk[static_cast<size_t>(r) + static_cast<size_t>(c) * nb];
                    Maa[iat] += std::norm(W);
                    // sigma_z-weighted moment trace (interleaved spinor layout).
                    const bool rUP = (r % 2 == 0);
                    const bool cUP = (c % 2 == 0);
                    if (rUP == cUP)
                    {
                        const std::complex<double> Ycr =
                            Y[static_cast<size_t>(c) + static_cast<size_t>(r) * ld];
                        Qz[iat] += (rUP ? 1.0 : -1.0) * std::real(W * Ycr);
                    }
                }
            }
        }
    }

    // Affine-projection multiplier mu_a = (b_a - Q_a)/M_aa (exact feasibility in
    // the density space: one projection closes Tr(W_a Y) to the target).
    std::vector<double> mu(nat, 0.0);
    for (int iat = 0; iat < nat; ++iat)
    {
        if (clist[iat] && Maa[iat] > 1e-30)
        {
            mu[iat] = (this->target_mag_[iat].z - Qz[iat]) / Maa[iat];
        }
    }

    // Apply Y <- Y + sum_a mu_a (sigma_z (x) P_a): weight the same-parity spinor
    // blocks by sign(r) and leave cross-spin blocks untouched (sigma_z diagonal).
    for (int ik = 0; ik < nk; ++ik)
    {
        std::complex<double>* Y = this->dm_->get_DMK_pointer(ik);
        for (int iat = 0; iat < nat; ++iat)
        {
            if (!clist[iat] || mu[iat] == 0.0)
            {
                continue;
            }
            const auto* pre = op->get_pre_hr(iat);
            const int nb = pre->get_nbasis();
            if (nb != nrow)
            {
                continue;
            }
            std::vector<std::complex<double>> Pk(
                static_cast<size_t>(nb) * nb, 0.0);
            folding_HR(*pre, Pk.data(), this->kv_.kvec_d[ik], nb, 1);
            for (int r = 0; r < nb; ++r)
            {
                for (int c = 0; c < nb; ++c)
                {
                    const bool rUP = (r % 2 == 0);
                    const bool cUP = (c % 2 == 0);
                    // Branch: only the diagonal sigma_z spin blocks contribute.
                    if (rUP == cUP)
                    {
                        Y[static_cast<size_t>(r) + static_cast<size_t>(c) * ld]
                            += mu[iat] * (rUP ? 1.0 : -1.0)
                               * Pk[static_cast<size_t>(r) + static_cast<size_t>(c) * nb];
                    }
                }
            }
        }
    }
    // Fold the projected DMK back to the real-space DMR.
    this->dm_->cal_DMR();
}


/// @brief Fixed-H inner ALM lambda optimization (opt-in via ABA_ALM_INNER).
///
/// @details Solves the constrained moment equation M(v) = target inside the
/// fixed-H inner lambda loop using an augmented Lagrangian. The Lagrange
/// multiplier mu lives in lambda_ and the state-dependent penalty offset
/// p = k (M - target) lives in penalty_; the DeltaSpin operator applies the
/// absolute total coefficient v = lambda_ + penalty_ through its difference
/// channel (v - v_save), which prevents the penalty from corrupting the
/// incremental lambda_save bookkeeping.
///
/// The penalty gain k is derived from a controlled finite-difference
/// susceptibility measurement at fixed H:
///   chi_dir = <r, DeltaM> / <r, Delta_v>  (negative definite)
///   k       = kappa / |chi_dir|,          0 < kappa < 1
/// Each outer ALM step solves the subproblem p = k (M(mu + p) - target) with
/// a Newton-accelerated fixed-point update, then absorbs the converged total
/// potential into lambda_ (mu_new = mu + p, penalty -> 0). For a linear
/// response this contracts the residual by the factor 1/(1 + kappa).
template <>
void spinconstrain::SpinConstrain<std::complex<double>>::run_lambda_loop_alm(int outer_step,
		bool rerun)
{
    ModuleBase::TITLE("module_deltaspin", "run_lambda_loop_alm");
    const int nat = this->get_nat();

    // Branch: unsupported/incomplete state -> reset the penalty channel and
    // return without touching the density (safe no-op).
    if (nat <= 0 || this->lambda_.size() != static_cast<size_t>(nat)
        || this->constrain_.size() != static_cast<size_t>(nat)
        || this->target_mag_.size() != static_cast<size_t>(nat)
        || this->Mi_.size() != static_cast<size_t>(nat))
    {
        this->penalty_.assign(0, ModuleBase::Vector3<double>(0.0, 0.0, 0.0));
        return;
    }

    // Branch: reset subspace-acceleration state (this path always uses full
    // fixed-H controlled diagonalizations; legacy acceleration stays opt-in).
    this->acceleration_active_ = false;
    this->acceleration_subspace_built_ = false;
    this->subspace_just_activated_ = false;
    this->free_lcao_subspace_cache();

    // Penalty gain kappa = k * |chi| in (0, 1) for a stable subproblem map.
    double kappa = 0.8;
    if (const char* e = std::getenv("ABA_ALM_INNER_KAPPA"))
    {
        const double v = std::atof(e);
        // Branch: accept only a stable kappa in (0, 1).
        if (v > 0.0 && v < 1.0)
        {
            kappa = v;
        }
    }
    int max_sub = 2;
    if (const char* e = std::getenv("ABA_ALM_INNER_SUB"))
    {
        const int v = std::atoi(e);
        // Branch: bound the subproblem fixed-point iterations.
        if (v >= 1 && v <= 20)
        {
            max_sub = v;
        }
    }
    const double sub_tol = 1e-8;

    // Use the strict sc_thr_ in this controlled fixed-H path (legacy adaptive
    // drop threshold is intentionally not applied here).
    this->current_sc_thr_ = this->sc_thr_;

    // Initialize the separate penalty channel to zero.
    this->penalty_.assign(nat, ModuleBase::Vector3<double>(0.0, 0.0, 0.0));

    // Residual vectors r = M - target (only constrained components are kept).
    std::vector<ModuleBase::Vector3<double>> r(nat, ModuleBase::Vector3<double>(0.0, 0.0, 0.0));
    double rms = 0.0;
    double maxres = 0.0;

    // Helper: fill r and compute RMS (divided by nat, matching legacy
    // check_rms_stop) plus max residual over constrained components.
    auto compute_residual = [&](std::vector<ModuleBase::Vector3<double>>& out,
                                double& out_rms, double& out_max) {
        out.assign(nat, ModuleBase::Vector3<double>(0.0, 0.0, 0.0));
        double sum2 = 0.0;
        double mx = 0.0;
        for (int iat = 0; iat < nat; ++iat)
        {
            for (int ic = 0; ic < 3; ++ic)
            {
                // Branch: only constrained spin components enter the residual.
                if (this->constrain_[iat][ic] != 0)
                {
                    const double q = this->Mi_[iat][ic] - this->target_mag_[iat][ic];
                    out[iat][ic] = q;
                    sum2 += q * q;
                    mx = std::max(mx, std::fabs(q));
                }
            }
        }
        out_rms = std::sqrt(sum2 / static_cast<double>(nat));
        out_max = mx;
    };

    // Helper: masked Euclidean dot product over constrained components.
    auto dot_masked = [&](const std::vector<ModuleBase::Vector3<double>>& a,
                          const std::vector<ModuleBase::Vector3<double>>& b) {
        double s = 0.0;
        for (int iat = 0; iat < nat; ++iat)
        {
            for (int ic = 0; ic < 3; ++ic)
            {
                // Branch: skip unconstrained components in the inner product.
                if (this->constrain_[iat][ic] != 0)
                {
                    s += a[iat][ic] * b[iat][ic];
                }
            }
        }
        return s;
    };

    // Evaluate the initial controlled moments at the current total coefficient
    // v = lambda_ (penalty is zero).
    this->cal_mw_from_lambda(-1);
    compute_residual(r, rms, maxres);

    GlobalV::ofs_running << "[dassp-alm-inner] outer=" << outer_step
                         << " init rms=" << rms << " maxres=" << maxres
                         << " alpha_trial=" << this->alpha_trial_ << "\n";

    // Flatten the constrained atom/components (mcon <= 3*nat) so the fixed-H
    // susceptibility can be represented as a small dense matrix.
    std::vector<std::pair<int, int>> comps;
    for (int iat = 0; iat < nat; ++iat)
    {
        for (int ic = 0; ic < 3; ++ic)
        {
            // Branch: collect only constrained spin components.
            if (this->constrain_[iat][ic] != 0)
            {
                comps.push_back(std::make_pair(iat, ic));
            }
        }
    }
    const int mcon = static_cast<int>(comps.size());

    // Full-matrix gain for small constraint counts; scalar directional gain
    // fallback for large mcon (avoids O(mcon) controlled diagonalizations).
    bool use_matrix_gain = false;
    std::vector<double> gain_inv;
    std::vector<std::vector<double>> gain_vec;
    double k_gain = kappa * this->alpha_trial_;
    double chi_dir = 0.0;
    double newton_denom = 1.0 + kappa;

    // K(r) = p_target: either kappa * (-chi)^+ r (full matrix) or k_scalar * r.
    auto apply_gain = [&](const std::vector<ModuleBase::Vector3<double>>& rv) {
        std::vector<ModuleBase::Vector3<double>> out(
            nat, ModuleBase::Vector3<double>(0.0, 0.0, 0.0));
        // Branch: matrix gain uses the measured fixed-H susceptibility inverse.
        if (use_matrix_gain)
        {
            std::vector<double> rflat(mcon, 0.0);
            std::vector<double> tmp(mcon, 0.0);
            std::vector<double> y(mcon, 0.0);
            for (int i = 0; i < mcon; ++i)
            {
                rflat[i] = rv[comps[i].first][comps[i].second];
            }
            for (int k = 0; k < mcon; ++k)
            {
                double s = 0.0;
                for (int i = 0; i < mcon; ++i)
                {
                    s += gain_vec[i][k] * rflat[i];
                }
                tmp[k] = s * gain_inv[k];
            }
            for (int i = 0; i < mcon; ++i)
            {
                double s = 0.0;
                for (int k = 0; k < mcon; ++k)
                {
                    s += gain_vec[i][k] * tmp[k];
                }
                y[i] = s;
            }
            for (int i = 0; i < mcon; ++i)
            {
                out[comps[i].first][comps[i].second] = kappa * y[i];
            }
        }
        else
        {
            // Branch: scalar gain multiplies the masked residual directly.
            for (int i = 0; i < mcon; ++i)
            {
                out[comps[i].first][comps[i].second] =
                    k_gain * rv[comps[i].first][comps[i].second];
            }
        }
        return out;
    };

    // Branch: only measure susceptibility if the residual is not converged.
    if (rms >= this->sc_thr_ && mcon > 0)
    {
        const std::vector<ModuleBase::Vector3<double>> Mi_base = this->Mi_;
        const int max_full_components = 12;
        double dv_step = this->alpha_trial_;
        // Branch: guard a non-positive trial step scale.
        if (!(dv_step > 0.0))
        {
            dv_step = 1e-3;
        }
        // Branch: keep the probe change inside the per-step sccut restriction.
        if (this->restrict_current_ > 0.0
            && dv_step > 0.1 * this->restrict_current_)
        {
            dv_step = 0.1 * this->restrict_current_;
        }

        // Branch: full susceptibility matrix when the number of constrained
        // components is small enough (one controlled solve per column).
        if (mcon <= max_full_components && dv_step > 1e-12)
        {
            std::vector<std::vector<double>> chi(
                mcon, std::vector<double>(mcon, 0.0));
            for (int j = 0; j < mcon; ++j)
            {
                // Probe column j by applying a pure penalty step on component j
                // (lambda_ stays at the current Lagrange multiplier mu).
                this->penalty_.assign(nat, ModuleBase::Vector3<double>(0.0, 0.0, 0.0));
                this->penalty_[comps[j].first][comps[j].second] = dv_step;
                this->cal_mw_from_lambda(outer_step * 100 + 10 + j);
                for (int i = 0; i < mcon; ++i)
                {
                    const double mi_probe =
                        this->Mi_[comps[i].first][comps[i].second];
                    const double mi0 =
                        Mi_base[comps[i].first][comps[i].second];
                    chi[i][j] = (mi_probe - mi0) / dv_step;
                }
            }
            // Restore the state at mu (penalty channel back to zero).
            this->penalty_.assign(nat, ModuleBase::Vector3<double>(0.0, 0.0, 0.0));
            this->cal_mw_from_lambda(outer_step * 100 + 90);
            compute_residual(r, rms, maxres);

            // Symmetrize and form Mneg = -chi (positive definite for -chi>0).
            std::vector<std::vector<double>> chi_sym(
                mcon, std::vector<double>(mcon, 0.0));
            dassp::Mat negchi(mcon, std::vector<dassp::cd>(mcon, dassp::cd(0.0, 0.0)));
            for (int i = 0; i < mcon; ++i)
            {
                for (int j = 0; j < mcon; ++j)
                {
                    chi_sym[i][j] = 0.5 * (chi[i][j] + chi[j][i]);
                    negchi[i][j] = dassp::cd(-chi_sym[i][j], 0.0);
                }
            }
            std::vector<double> ev;
            dassp::Mat V;
            dassp::herm_eigh(negchi, ev, V);
            double emax = 0.0;
            for (int k = 0; k < mcon; ++k)
            {
                emax = std::max(emax, ev[k]);
            }
            // Branch: accept the matrix gain only when -chi is positive.
            if (emax > 1e-12)
            {
                use_matrix_gain = true;
                gain_inv.assign(mcon, 0.0);
                gain_vec.assign(mcon, std::vector<double>(mcon, 0.0));
                const double rcond = 1e-8;
                for (int k = 0; k < mcon; ++k)
                {
                    for (int i = 0; i < mcon; ++i)
                    {
                        gain_vec[i][k] = std::real(V[i][k]);
                    }
                    // Branch: drop unresponsive or numerically negative modes.
                    if (ev[k] > rcond * emax)
                    {
                        gain_inv[k] = 1.0 / ev[k];
                    }
                }
                // Directional Rayleigh susceptibility along the initial residual
                // (used for diagnostics and scalar-step logging).
                std::vector<double> rflat(mcon, 0.0);
                double rabs = 0.0;
                for (int i = 0; i < mcon; ++i)
                {
                    rflat[i] = r[comps[i].first][comps[i].second];
                    rabs += rflat[i] * rflat[i];
                }
                double rchi = 0.0;
                for (int i = 0; i < mcon; ++i)
                {
                    double s = 0.0;
                    for (int j = 0; j < mcon; ++j)
                    {
                        s += chi_sym[i][j] * rflat[j];
                    }
                    rchi += rflat[i] * s;
                }
                // Branch: compute a scalar diagnostic only when r is nonzero.
                if (rabs > 0.0)
                {
                    chi_dir = rchi / rabs;
                }
                // Branch: fall back to a conservative scalar gain if the
                // directional susceptibility is not negative.
                if (chi_dir < -1e-12)
                {
                    k_gain = kappa / (-chi_dir);
                }
                else
                {
                    k_gain = kappa * this->alpha_trial_;
                    chi_dir = 0.0;
                }
                newton_denom = 1.0 + kappa;
            }
        }

        // Branch: scalar directional fallback (large mcon or invalid matrix).
        if (!use_matrix_gain)
        {
            std::vector<ModuleBase::Vector3<double>> dv(
                nat, ModuleBase::Vector3<double>(0.0, 0.0, 0.0));
            double dvmax = 0.0;
            for (int c = 0; c < mcon; ++c)
            {
                const int iat = comps[c].first;
                const int ic = comps[c].second;
                dv[iat][ic] = this->alpha_trial_ * r[iat][ic];
                dvmax = std::max(dvmax, std::fabs(dv[iat][ic]));
            }
            // Branch: clip the scalar probe to the per-step restriction.
            if (this->restrict_current_ > 0.0 && dvmax > this->restrict_current_)
            {
                const double scale = this->restrict_current_ / dvmax;
                for (int c = 0; c < mcon; ++c)
                {
                    dv[comps[c].first][comps[c].second] *= scale;
                }
                dvmax = this->restrict_current_;
            }
            // Branch: only run the scalar probe when it is meaningful.
            if (dvmax > 1e-12)
            {
                this->penalty_ = dv;
                this->cal_mw_from_lambda(outer_step * 100 + 91);
                std::vector<ModuleBase::Vector3<double>> r_probe(
                    nat, ModuleBase::Vector3<double>(0.0, 0.0, 0.0));
                double rms_probe = 0.0;
                double max_probe = 0.0;
                compute_residual(r_probe, rms_probe, max_probe);
                std::vector<ModuleBase::Vector3<double>> dr(
                    nat, ModuleBase::Vector3<double>(0.0, 0.0, 0.0));
                for (int iat = 0; iat < nat; ++iat)
                {
                    for (int ic = 0; ic < 3; ++ic)
                    {
                        dr[iat][ic] = r_probe[iat][ic] - r[iat][ic];
                    }
                }
                const double chi_num = dot_masked(r, dr);
                const double chi_den = dot_masked(r, dv);
                // Branch: valid susceptibility must be negative.
                if (chi_den != 0.0 && chi_num / chi_den < -1e-12)
                {
                    chi_dir = chi_num / chi_den;
                    k_gain = kappa / (-chi_dir);
                    newton_denom = 1.0 - k_gain * chi_dir;
                }
                else
                {
                    k_gain = kappa * this->alpha_trial_;
                    newton_denom = 1.0 + kappa;
                }
                // Restore the state at mu.
                this->penalty_.assign(nat, ModuleBase::Vector3<double>(0.0, 0.0, 0.0));
                this->cal_mw_from_lambda(outer_step * 100 + 92);
                compute_residual(r, rms, maxres);
            }
        }

        GlobalV::ofs_running << "[dassp-alm-inner] outer=" << outer_step
                             << " probe gain_mode=" << (use_matrix_gain ? "matrix" : "scalar")
                             << " mcon=" << mcon
                             << " chi_dir=" << chi_dir
                             << " k=" << k_gain
                             << " rms_after_probe=" << rms << "\n";
    }

    bool converged = (rms < this->sc_thr_);
    int alm_iter = 0;
    int stall_count = 0;
    double prev_rms = std::numeric_limits<double>::infinity();

    // Outer ALM loop. At entry lambda_ holds the current total multiplier and
    // penalty_ is zero; r is the residual at that total coefficient.
    for (; !converged && alm_iter < this->nsc_; ++alm_iter)
    {
        // Subproblem: solve p = k_gain * (M(lambda_ + p) - target) for the
        // penalty offset p, evaluating M with the total coefficient applied
        // through the separate lambda_ / penalty_ channels.
        std::vector<ModuleBase::Vector3<double>> p(
            nat, ModuleBase::Vector3<double>(0.0, 0.0, 0.0));
        std::vector<ModuleBase::Vector3<double>> r_sub = r;
        int sub_solves = 0;

        for (int sub = 0; sub < max_sub; ++sub)
        {
            // Fixed-point target p_target = K(r_sub) on constrained components,
            // where K = kappa * (-chi)^+ for the full matrix gain or a scalar.
            std::vector<ModuleBase::Vector3<double>> p_target = apply_gain(r_sub);
            double diff_max = 0.0;
            double target_max = 0.0;
            for (int iat = 0; iat < nat; ++iat)
            {
                for (int ic = 0; ic < 3; ++ic)
                {
                    // Branch: penalty offset only acts on constrained components.
                    if (this->constrain_[iat][ic] != 0)
                    {
                        diff_max = std::max(diff_max,
                            std::fabs(p_target[iat][ic] - p[iat][ic]));
                        target_max = std::max(target_max, std::fabs(p_target[iat][ic]));
                    }
                }
            }
            // Branch: subproblem fixed point reached -> stop without re-solving.
            if (target_max == 0.0 || diff_max <= sub_tol * target_max)
            {
                break;
            }

            // Newton-accelerated fixed-point update for p. For the matrix gain
            // K = kappa*(-chi)^{-1}, G'(p) = I - K*chi = (1+kappa) I; the
            // scalar fallback stores its matching denominator in newton_denom.
            std::vector<ModuleBase::Vector3<double>> p_new(
                nat, ModuleBase::Vector3<double>(0.0, 0.0, 0.0));
            double pmax = 0.0;
            for (int iat = 0; iat < nat; ++iat)
            {
                for (int ic = 0; ic < 3; ++ic)
                {
                    // Branch: update only constrained components.
                    if (this->constrain_[iat][ic] != 0)
                    {
                        p_new[iat][ic] = p[iat][ic]
                            + (p_target[iat][ic] - p[iat][ic]) / newton_denom;
                        pmax = std::max(pmax, std::fabs(p_new[iat][ic]));
                    }
                }
            }
            // Branch: clip the penalty offset to the per-step lambda restriction.
            const double pcap = (this->restrict_current_ > 0.0)
                ? this->restrict_current_ : 0.2;
            if (pmax > pcap)
            {
                const double scale = pcap / pmax;
                for (int iat = 0; iat < nat; ++iat)
                {
                    for (int ic = 0; ic < 3; ++ic)
                    {
                        p_new[iat][ic] *= scale;
                    }
                }
            }

            // Apply total coefficient v = lambda_ + p_new through the separate
            // penalty channel (lambda_ remains the Lagrange multiplier mu).
            p = p_new;
            this->penalty_ = p;
            this->cal_mw_from_lambda(alm_iter * max_sub + sub);
            ++sub_solves;
            compute_residual(r_sub, rms, maxres);
        }

        // Absorb the converged total potential into lambda_ and clear the
        // penalty channel: total applied coefficient is unchanged because the
        // DeltaSpin operator's lambda_save already equals lambda_old + p.
        for (int iat = 0; iat < nat; ++iat)
        {
            for (int ic = 0; ic < 3; ++ic)
            {
                // Branch: unconstrained components carry zero penalty.
                if (this->constrain_[iat][ic] != 0)
                {
                    this->lambda_[iat][ic] += p[iat][ic];
                }
            }
        }
        this->penalty_.assign(nat, ModuleBase::Vector3<double>(0.0, 0.0, 0.0));
        r = r_sub;
        compute_residual(r, rms, maxres);

        GlobalV::ofs_running << "[dassp-alm-inner] outer=" << outer_step
                             << " alm=" << alm_iter
                             << " sub_solves=" << sub_solves
                             << " k=" << k_gain << " chi_dir=" << chi_dir
                             << " rms=" << rms << " maxres=" << maxres << "\n";

        // Branch: convergence declared on the strict target threshold.
        if (rms < this->sc_thr_)
        {
            converged = true;
            break;
        }
        // Branch: stop if the fixed-H response stalls (e.g. a soft/unresponsive
        // susceptibility mode at the current H). The next SCF outer step gets a
        // fresh Hamiltonian and re-measures the response.
        if (rms > 0.999 * prev_rms)
        {
            ++stall_count;
        }
        else
        {
            stall_count = 0;
        }
        prev_rms = rms;
        // Branch: five consecutive non-progress steps -> abort this inner solve.
        if (stall_count >= 5)
        {
            GlobalV::ofs_running << "[dassp-alm-inner] outer=" << outer_step
                                 << " stalled at rms=" << rms << "\n";
            break;
        }
    }

    // Ensure the separate penalty channel is cleared and the operator total
    // equals lambda_ before handing the state back to the SCF loop.
    this->penalty_.assign(nat, ModuleBase::Vector3<double>(0.0, 0.0, 0.0));
    this->update_psi_charge(this->lambda_.data(), rerun, true);

    GlobalV::ofs_running << "[dassp-alm-inner] outer=" << outer_step
                         << " final converged=" << (converged ? "yes" : "no")
                         << " iterations=" << alm_iter
                         << " rms=" << rms << " maxres=" << maxres
                         << " k=" << k_gain << "\n";
}

/// @brief Augmented-Lagrangian single-loop constraint step (TK=complex<double>).
/// Injects v_con = sum_a [mu_a + k(Q_a - t_a)] W_a each SCF iteration and
/// advances the outer multiplier mu_a += k(Q_a - t_a). The SCF's own mixing
/// supplies the density-response metric, so no nested lambda loop is needed.
template <>
void spinconstrain::SpinConstrain<std::complex<double>>::run_alm_scf_step(int iter)
{
    ModuleBase::TITLE("module_deltaspin", "run_alm_scf_step");
    const int nat = this->get_nat();
    // Branch: seed the outer multiplier on the first call of a run.
    if (!this->alm_initialized_)
    {
        this->alm_mu_.assign(nat, ModuleBase::Vector3<double>(0.0, 0.0, 0.0));
        this->alm_initialized_ = true;
    }
    // The outer ALM path uses only the Lagrange multiplier in lambda_; clear
    // any residual penalty channel so the total applied coefficient is lambda_.
    this->penalty_.assign(nat, ModuleBase::Vector3<double>(0.0, 0.0, 0.0));
    // Moments from the current (previous-iteration) density matrix.
    this->cal_mi_lcao(iter);
    // Penalty gain k (Ry/uB) with experiment override; damped injection
    // fraction kd = k/(1+k) keeps the feedback inside the SCF mixing radius.
    double k0 = PARAM.inp.sc_alm_k;
    if (const char* e = std::getenv("ABA_ALM_K"))
    {
        k0 = std::atof(e);
    }
    // Branch: guard a non-positive penalty -> no constraint feedback.
    if (k0 <= 0.0)
    {
        return;
    }
    const double kd = k0 / (1.0 + k0);
    double maxres = 0.0;
    for (int iat = 0; iat < nat; ++iat)
    {
        // Branch: skip atoms the constraint list does not cover.
        if (iat >= static_cast<int>(this->constrain_.size()))
        {
            continue;
        }
        const auto cr = this->constrain_[iat];
        const auto q = this->Mi_[iat];
        const auto t = this->target_mag_[iat];
        ModuleBase::Vector3<double> d(0.0, 0.0, 0.0);
        // Branch: only the constrained spin components receive a penalty term.
        if (cr.x)
        {
            d.x = kd * (q.x - t.x);
            maxres = std::max(maxres, std::abs(q.x - t.x));
        }
        if (cr.y)
        {
            d.y = kd * (q.y - t.y);
            maxres = std::max(maxres, std::abs(q.y - t.y));
        }
        if (cr.z)
        {
            d.z = kd * (q.z - t.z);
            maxres = std::max(maxres, std::abs(q.z - t.z));
        }
        // Outer dual update: mu <- mu + kd*r (== injected v_con coefficient).
        this->alm_mu_[iat] = this->alm_mu_[iat] + d;
        this->lambda_[iat] = this->alm_mu_[iat];
    }
    // Apply the updated constraint potential to the DeltaSpin operator; the SCF
    // solve below then feels v_con and converges the constrained density.
    this->set_lambda(this->lambda_);
    // Branch: flag the operator so the upcoming H build re-applies lambda.
    if (this->p_operator != nullptr)
    {
        if (this->nspin_ == 4)
        {
            static_cast<hamilt::DeltaSpin<hamilt::OperatorLCAO<
                std::complex<double>, std::complex<double>>>*>(this->p_operator)
                ->update_lambda();
        }
        else if (this->nspin_ == 2)
        {
            static_cast<hamilt::DeltaSpin<hamilt::OperatorLCAO<
                std::complex<double>, double>>*>(this->p_operator)
                ->update_lambda();
        }
    }
    // Branch: the moment target is met -> flag convergence for the esolver.
    if (!this->mag_converged() && maxres < this->sc_thr_)
    {
        this->set_mag_converged(true);
    }
    GlobalV::ofs_running << "[dassp-alm] iter=" << iter << " maxres=" << maxres
                         << " k=" << k0 << "\n";
}


template <>
void spinconstrain::SpinConstrain<std::complex<double>>::sync_dassp_lambda_operator()
{
    if (this->p_operator != nullptr)
    {
        static_cast<hamilt::DeltaSpin<hamilt::OperatorLCAO<
            std::complex<double>, std::complex<double>>>*>(this->p_operator)
            ->update_lambda();
    }
}

template <>
void spinconstrain::SpinConstrain<std::complex<double>>::run_dassp_pw_inner(int outer_step)
{
    ModuleBase::TITLE("module_deltaspin", "run_dassp_pw_inner");

    // Reject unsupported layouts before any double-precision orbital cast.
    if ((ensfe::option("ENS_ROT", 0.) > 0. || ensfe::option("ENS_EX", 0.) != 0.)
        && (PARAM.inp.precision != "double" || PARAM.inp.device != "cpu"))
    {
        throw std::invalid_argument("Moving PW DASSP requires double CPU wave functions");
    }

    // Branch: only the double-precision CPU complex PW spinor path is
    // supported by the dense ensemble algebra. Unsupported layouts fall back
    // to the legacy BFGS lambda loop (never silently skip the constraint).
    const bool spinor4 = (this->nspin_ == 4 && this->npol_ == 2);
    const bool collinear2 = (this->nspin_ == 2 && this->npol_ == 1);
    if (!(spinor4 || collinear2)
        || PARAM.inp.basis_type != "pw"
        || PARAM.inp.device != "cpu"
        || this->psi == nullptr || this->p_hamilt == nullptr
        || this->pelec == nullptr || this->pelec->klist == nullptr)
    {
        GlobalV::ofs_running
            << "[dassp-pw-ensemble] unsupported layout (nspin=" << this->nspin_
            << " npol=" << this->npol_
            << " basis=" << PARAM.inp.basis_type
            << " device=" << PARAM.inp.device
            << ") -> falling back to BFGS\n";
        this->run_lambda_loop(outer_step);
        return;
    }

    auto* psi_t = static_cast<psi::Psi<std::complex<double>>*>(this->psi);
    auto* ht = static_cast<hamilt::Hamilt<std::complex<double>>*>(this->p_hamilt);
    auto* onsite_p = projectors::OnsiteProjector<double, base_device::DEVICE_CPU>::get_instance();
    if (onsite_p == nullptr)
    {
        GlobalV::ofs_running
            << "[dassp-pw-ensemble] missing OnsiteProjector -> falling back to BFGS\n";
        this->run_lambda_loop(outer_step);
        return;
    }

    const int nbands = psi_t->get_nbands();
    const int nk = psi_t->get_nk();
    const int nat = this->get_nat();
    const int nkb = onsite_p->get_tot_nproj();
    const int* nh_iat = &onsite_p->get_nh(0);
    if (nbands <= 0 || nk <= 0 || nat <= 0 || nkb <= 0
        || static_cast<int>(this->constrain_.size()) != nat
        || static_cast<int>(this->target_mag_.size()) != nat)
    {
        GlobalV::ofs_running
            << "[dassp-pw-ensemble] invalid dimensions nbands=" << nbands
            << " nk=" << nk << " nat=" << nat << " nkb=" << nkb
            << " constrain=" << this->constrain_.size()
            << " target=" << this->target_mag_.size()
            << " -> falling back to BFGS\n";
        this->run_lambda_loop(outer_step);
        return;
    }

    // Keep a separate PW frame for the split state. ENS_ROT may update
    // this frame. Writing back physical psi/wg must not rotate it.
    static psi::Psi<std::complex<double>> fixed_psi;
    static std::vector<dspin_zvec> Dfixed;
    if (outer_step == 1)
    {
        fixed_psi = *psi_t;
        Dfixed.clear();
    }
    if (fixed_psi.get_nk() != nk || fixed_psi.get_nbands() < nbands)
    {
        fixed_psi = *psi_t;
        Dfixed.clear();
    }


#include "ensemble_pw_orbitals.inc"

    // Branch: collinear PW (nspin=2, npol=1). Pair spin-up/down k channels
    // into one block-diagonal spinor subspace so the same ensemble solver
    // handles total electron count and z-moment constraints.
    if (collinear2)
    {
        this->penalty_.assign(nat, ModuleBase::Vector3<double>(0.0, 0.0, 0.0));
        this->lambda_.assign(nat, ModuleBase::Vector3<double>(0.0, 0.0, 0.0));

        // Pair each spin-up k with the spin-down k carrying the same k vector.
        std::vector<int> up_idx, dn_idx;
        for (int ik = 0; ik < nk; ++ik)
        {
            if (this->get_spin_sign(ik) > 0) up_idx.push_back(ik);
            else dn_idx.push_back(ik);
        }
        if (up_idx.size() != dn_idx.size() || up_idx.empty())
        {
            GlobalV::ofs_running
                << "[dassp-pw-ensemble] cannot pair spin channels -> falling back to BFGS\n";
            this->run_lambda_loop(outer_step);
            return;
        }
        const int npair = static_cast<int>(up_idx.size());
        std::vector<int> up_match(npair, -1);
        std::vector<bool> used_dn(npair, false);
        for (int iu = 0; iu < npair; ++iu)
        {
            const auto& ku = this->kv_.kvec_d[up_idx[iu]];
            int best = -1;
            double bestd = 1e30;
            for (int id = 0; id < npair; ++id)
            {
                if (used_dn[id]) continue;
                const auto& kd = this->kv_.kvec_d[dn_idx[id]];
                const double ddx = ku.x - kd.x, ddy = ku.y - kd.y, ddz = ku.z - kd.z;
                const double dd = ddx*ddx + ddy*ddy + ddz*ddz;
                if (dd < bestd) { bestd = dd; best = id; }
            }
            if (best < 0) { this->run_lambda_loop(outer_step); return; }
            up_match[iu] = best;
            used_dn[best] = true;
        }

        std::vector<std::pair<int, int>> zcomps;
        for (int iat = 0; iat < nat; ++iat)
        {
            if (this->constrain_[iat].z != 0)
                zcomps.push_back(std::make_pair(iat, 2));
        }
        if (zcomps.empty())
        {
            this->run_lambda_loop(outer_step);
            return;
        }
        const int mcon2 = static_cast<int>(zcomps.size());
        const int nbands_out = nbands;
        int nsub = nbands_out;
        if (const char* e = std::getenv("ENS_PW_SUB"))
        {
            const int v = std::atoi(e);
            if (v > nsub) nsub = v;
        }
        // Optional internal PW subspace expansion by low-energy plane-wave
        // complement vectors orthogonalized to the current KS subspace.
        if (outer_step == 1 && nsub > nbands_out
            && fixed_psi.get_nbands() != nsub)
        {
            static std::vector<int> ngk_store;
            ngk_store.assign(nk, 0);
            for (int ik = 0; ik < nk; ++ik) ngk_store[ik] = (this->pw_wfc_ != nullptr)
                ? this->pw_wfc_->npwk[ik] : fixed_psi.get_ngk(ik);
            const std::vector<int>& ngkvec = ngk_store;
            psi::Psi<std::complex<double>> expanded(nk, nsub, fixed_psi.get_nbasis(),
                                                    ngk_store, fixed_psi.get_k_first());
            std::mt19937 rng(12345);
            std::normal_distribution<double> nd(0.0, 1.0);
            for (int ik = 0; ik < nk; ++ik)
            {
                fixed_psi.fix_k(ik);
                expanded.fix_k(ik);
                const int dmax = fixed_psi.get_nbasis();
                const int ng = ngkvec[ik];
                std::complex<double>* dstp = expanded.get_pointer();
                const std::complex<double>* srcp = fixed_psi.get_pointer();
                for (int ib = 0; ib < nbands_out; ++ib)
                    for (int ig = 0; ig < dmax; ++ig)
                        dstp[static_cast<size_t>(ib) * dmax + ig]
                            = srcp[static_cast<size_t>(ib) * dmax + ig];
                std::vector<int> order(ng);
                for (int ig = 0; ig < ng; ++ig) order[ig] = ig;
                const double* gk2tab = (this->pw_wfc_ != nullptr)
                    ? this->pw_wfc_->get_gk2_data<double>() : nullptr;
                if (gk2tab != nullptr && this->pw_wfc_->npwk_max > 0)
                {
                    const double* gk2k = gk2tab + static_cast<size_t>(ik)
                        * this->pw_wfc_->npwk_max;
                    std::sort(order.begin(), order.end(),
                              [&](int a, int b) { return gk2k[a] < gk2k[b]; });
                }
                int pos = 0;
                for (int ib = nbands_out; ib < nsub; ++ib)
                {
                    bool placed = false;
                    while (pos < ng && !placed)
                    {
                        const int cand = order[pos++];
                        for (int ig = 0; ig < dmax; ++ig) dstp[ib*dmax+ig] = 0.0;
                        dstp[ib*dmax+cand] = 1.0;
                        for (int pass = 0; pass < 2; ++pass)
                        {
                            for (int jb = 0; jb < ib; ++jb)
                            {
                                std::complex<double> ov(0.0, 0.0);
                                for (int ig = 0; ig < dmax; ++ig)
                                    ov += std::conj(dstp[jb*dmax+ig]) * dstp[ib*dmax+ig];
                                for (int ig = 0; ig < dmax; ++ig)
                                    dstp[ib*dmax+ig] -= ov * dstp[jb*dmax+ig];
                            }
                        }
                        double norm2 = 0.0;
                        for (int ig = 0; ig < dmax; ++ig)
                            norm2 += std::norm(dstp[ib*dmax+ig]);
                        if (norm2 > 1e-10)
                        {
                            const double inv = 1.0 / std::sqrt(norm2);
                            for (int ig = 0; ig < dmax; ++ig)
                                dstp[ib*dmax+ig] *= inv;
                            placed = true;
                        }
                    }
                    if (!placed)
                    {
                        for (int ig = 0; ig < dmax; ++ig) dstp[ib*dmax+ig] = 0.0;
                        for (int ig = 0; ig < ng; ++ig)
                            dstp[ib*dmax+ig] = std::complex<double>(nd(rng), nd(rng));
                        for (int jb = 0; jb < ib; ++jb)
                        {
                            std::complex<double> ov(0.0, 0.0);
                            for (int ig = 0; ig < dmax; ++ig)
                                ov += std::conj(dstp[jb*dmax+ig]) * dstp[ib*dmax+ig];
                            for (int ig = 0; ig < dmax; ++ig)
                                dstp[ib*dmax+ig] -= ov * dstp[jb*dmax+ig];
                        }
                        double norm2 = 0.0;
                        for (int ig = 0; ig < dmax; ++ig)
                            norm2 += std::norm(dstp[ib*dmax+ig]);
                        const double inv = 1.0 / std::sqrt(std::max(1e-30, norm2));
                        for (int ig = 0; ig < dmax; ++ig)
                            dstp[ib*dmax+ig] *= inv;
                    }
                }
            }
            fixed_psi = expanded;
            GlobalV::ofs_running << "[dassp-pw-ensemble] nspin2 subspace expanded nsub="
                                 << nsub << " (nbands=" << nbands_out << ")\n";
        }
        const int nloc = 2 * nsub;
        std::vector<dspin_zvec> Hp(npair), Yp(npair);
        std::vector<std::vector<dspin_zvec>> Wp(
            npair, std::vector<dspin_zvec>(mcon2));
        std::vector<double> wpair(npair, 1.0);
        const int size_becp1 = nsub * nkb;
        this->zero_Mi();

        for (int p = 0; p < npair; ++p)
        {
            const int iku = up_idx[p];
            const int ikd = dn_idx[up_match[p]];
            double wu = (iku < static_cast<int>(this->kv_.wk.size())) ? this->kv_.wk[iku] : 1.0;
            double wd = (ikd < static_cast<int>(this->kv_.wk.size())) ? this->kv_.wk[ikd] : 1.0;
            if (!(wu > 1e-12)) wu = 1.0;
            if (!(wd > 1e-12)) wd = 1.0;
            if (std::abs(wu - wd) > 1e-8)
            {
                GlobalV::ofs_running
                    << "[dassp-pw-ensemble] spin k weights differ (" << wu << "," << wd
                    << ") -> falling back to BFGS\n";
                this->run_lambda_loop(outer_step);
                return;
            }
            wpair[p] = wu;

            std::vector<std::vector<std::complex<double>>> becp(2);
            std::vector<dspin_zvec> hsub(2), ssub(2);
            const int ks[2] = {iku, ikd};
            for (int is = 0; is < 2; ++is)
            {
                fixed_psi.fix_k(ks[is]);
                ht->updateHk(ks[is]);
                hsub[is].assign(static_cast<size_t>(nsub) * nsub, 0.0);
                ssub[is].assign(static_cast<size_t>(nsub) * nsub, 0.0);
                hsolver::DiagoIterAssist<std::complex<double>>::cal_hs_subspace(
                    ht, fixed_psi, hsub[is].data(), ssub[is].data());
                const auto* becp_ptr = onsite_p->get_becp();
                becp[is].assign(size_becp1, 0.0);
                if (becp_ptr != nullptr)
                    std::copy(becp_ptr, becp_ptr + size_becp1, becp[is].begin());
                dspin_hsym_flat(hsub[is], nsub);
            }

            Hp[p].assign(static_cast<size_t>(nloc) * nloc, 0.0);
            for (int i = 0; i < nsub; ++i)
                for (int j = 0; j < nsub; ++j)
                {
                    Hp[p][static_cast<size_t>(i) + static_cast<size_t>(j) * nloc]
                        = hsub[0][static_cast<size_t>(i) + static_cast<size_t>(j) * nsub];
                    Hp[p][static_cast<size_t>(nsub + i) + static_cast<size_t>(nsub + j) * nloc]
                        = hsub[1][static_cast<size_t>(i) + static_cast<size_t>(j) * nsub];
                }
            dspin_hsym_flat(Hp[p], nloc);

            for (int a = 0; a < mcon2; ++a)
            {
                std::vector<ModuleBase::Vector3<double>> unit(
                    nat, ModuleBase::Vector3<double>(0.0, 0.0, 0.0));
                unit[zcomps[a].first].z = 1.0;
                std::vector<dspin_zvec> hpart(2);
                for (int is = 0; is < 2; ++is)
                {
                    hpart[is].assign(static_cast<size_t>(nsub) * nsub, 0.0);
                    this->calculate_delta_hcc(hpart[is].data(), becp[is].data(), unit.data(),
                                              nsub, nkb, nh_iat, ks[is], false);
                    dspin_hsym_flat(hpart[is], nsub);
                }
                Wp[p][a].assign(static_cast<size_t>(nloc) * nloc, 0.0);
                for (int i = 0; i < nsub; ++i)
                    for (int j = 0; j < nsub; ++j)
                    {
                        Wp[p][a][static_cast<size_t>(i) + static_cast<size_t>(j) * nloc]
                            = hpart[0][static_cast<size_t>(i) + static_cast<size_t>(j) * nsub];
                        Wp[p][a][static_cast<size_t>(nsub + i) + static_cast<size_t>(nsub + j) * nloc]
                            = hpart[1][static_cast<size_t>(i) + static_cast<size_t>(j) * nsub];
                    }
                dspin_hsym_flat(Wp[p][a], nloc);
            }

            if (outer_step == 1 || static_cast<int>(Dfixed.size()) <= p)
            {
                Yp[p].assign(static_cast<size_t>(nloc) * nloc, 0.0);
                for (int i = 0; i < nbands_out; ++i)
                {
                    double fu = std::min(1.0, std::max(0.0, this->pelec->wg(iku, i) / wpair[p]));
                    double fd = std::min(1.0, std::max(0.0, this->pelec->wg(ikd, i) / wpair[p]));
                    Yp[p][static_cast<size_t>(i) + static_cast<size_t>(i) * nloc]
                        = std::complex<double>(fu, 0.0);
                    Yp[p][static_cast<size_t>(nsub + i)
                        + static_cast<size_t>(nsub + i) * nloc]
                        = std::complex<double>(fd, 0.0);
                }
            }
            else
            {
                Yp[p] = Dfixed[p];
            }
        }

        ensfe::Real b2;
        for (const auto& c : zcomps) b2.push_back(this->target_mag_[c.first].z);
        ensfe::Real axis2(3, 0.0);
        for (int p = 0; p < npair; ++p)
        {
            for (auto& z : Hp[p]) z *= wpair[p];
            for (int a = 0; a < mcon2; ++a)
                for (auto& z : Wp[p][a]) z *= wpair[p];
        }
        this->zero_Mi();
        const auto mib = ensfe::moments(Yp, Wp);
        ensfe::Real mi2 = mib;
        for (int a = 0; a < mcon2; ++a)
            this->Mi_[zcomps[a].first].z = mi2[a];
        double nelec_eff = 0.0;
        for (int p = 0; p < npair; ++p)
            for (int i = 0; i < nloc; ++i)
                nelec_eff += wpair[p] * std::real(
                    Yp[p][static_cast<size_t>(i) + static_cast<size_t>(i) * nloc]);

        static ensfe::Solver solver2;
        std::vector<int> ids;
        // Track the physical k-point index of each spin block.
        for (int p = 0; p < npair; ++p)
        {
            ids.push_back(up_idx[p]);
            ids.push_back(dn_idx[up_match[p]]);
        }
        adapt(solver2, solver2.ex ? solver2.physical : Yp, Hp, Wp, b2, wpair, zcomps, ids, nloc);
        solver2.advance(outer_step, Yp, Hp, Wp, b2, wpair, nloc,
                        moving_frame ? PARAM.inp.nelec : nelec_eff, PARAM.inp.smearing_sigma,
                        Occupy::gaussian_type, this->get_drho(), mi2, axis2);
        retract(solver2);
        move_y(solver2, Yp, zcomps, b2, wpair, ids);
        Dfixed = Yp;
        this->pelec->f_en.eband = ensfe::dot(Hp, Yp, wpair);
        this->pelec->f_en.demet = solver2.demet;

        auto* pelec_pw2 = reinterpret_cast<elecstate::ElecStatePW<std::complex<double>,
            base_device::DEVICE_CPU>*>(this->pelec);
        const std::complex<double> one2(1.0, 0.0), zero2(0.0, 0.0);
        for (int p = 0; p < npair; ++p)
        {
            const int iku = up_idx[p];
            const int ikd = dn_idx[up_match[p]];
            const int ks[2] = {iku, ikd};
            for (int is = 0; is < 2; ++is)
            {
                const int off = is * nsub;
                dspin_zvec Dblock(static_cast<size_t>(nsub) * nsub, 0.0);
                for (int i = 0; i < nsub; ++i)
                    for (int j = 0; j < nsub; ++j)
                        Dblock[static_cast<size_t>(i) + static_cast<size_t>(j) * nsub]
                            = Yp[p][static_cast<size_t>(off + i) + static_cast<size_t>(off + j) * nloc];
                dspin_hsym_flat(Dblock, nsub);
                std::vector<double> evals;
                dspin_zvec C;
                dspin_diag_hermitian_flat(Dblock, evals, C, nsub);
                // Keep the nbands_out largest occupations/eigenvectors for the
                // actual PW wavefunction storage (tails beyond that are tiny).
                dspin_zvec Csel(static_cast<size_t>(nsub) * nbands_out, 0.0);
                for (int ib = 0; ib < nbands_out; ++ib)
                {
                    const int src_col = nsub - nbands_out + ib;
                    for (int ir = 0; ir < nsub; ++ir)
                        Csel[static_cast<size_t>(ir) + static_cast<size_t>(ib) * nsub]
                            = C[static_cast<size_t>(ir) + static_cast<size_t>(src_col) * nsub];
                }

                fixed_psi.fix_k(ks[is]);
                psi_t->fix_k(ks[is]);
                const int dmin = fixed_psi.get_current_ngk();
                const int dmax = fixed_psi.get_nbasis();
                const int dmax_out = psi_t->get_nbasis();
                dspin_zvec newpsi(static_cast<size_t>(dmin) * nbands_out, 0.0);
                BlasConnector::gemm_cm('N', 'N', dmin, nbands_out, nsub,
                                       one2, fixed_psi.get_pointer(), dmax,
                                       Csel.data(), nsub, zero2, newpsi.data(), dmin);
                for (int ib = 0; ib < nbands_out; ++ib)
                {
                    std::complex<double>* dst = psi_t->get_pointer()
                        + static_cast<size_t>(ib) * dmax_out;
                    const std::complex<double>* src = newpsi.data()
                        + static_cast<size_t>(ib) * dmin;
                    for (int ig = 0; ig < dmin; ++ig) dst[ig] = src[ig];
                    // The affine trial Y can have signed eigenvalues. The physical
                    // audit and DA write back bounded occupations.
                    const double value = evals[nsub - nbands_out + ib];
                    const double f = solver2.ex && !solver2.auditing ? value : std::min(1.0, std::max(0.0, value));
                    this->pelec->wg(ks[is], ib) = wpair[p] * f;
                }
            }
        }

        this->zero_Mi();
        const auto mnew = ensfe::moments(Yp, Wp);
        for (int a = 0; a < mcon2; ++a)
            this->Mi_[zcomps[a].first].z = mnew[a];
        mi2.clear();
        for (const auto& c : zcomps) mi2.push_back(this->Mi_[c.first].z);
        this->last_dassp_qres_ = ensfe::error(mi2, b2);
        pelec_pw2->psiToRho(*psi_t);
        check_native(solver2, Yp, Wp, b2, wpair, ids);
        return;
    }

    // Flattened constraint list: one entry per constrained atom component
    // (0=x, 1=y, 2=z), matching the LCAO ensemble convention.
    std::vector<std::pair<int, int>> comps;
    for (int iat = 0; iat < nat; ++iat)
    {
        for (int ic = 0; ic < 3; ++ic)
        {
            // Branch: only active constraint components are included.
            if (this->constrain_[iat][ic] != 0)
            {
                comps.push_back(std::make_pair(iat, ic));
            }
        }
    }
    if (comps.empty())
    {
        this->run_lambda_loop(outer_step);
        return;
    }
    const int mcon = static_cast<int>(comps.size());
    const int nbands_out = nbands;
    int nsub = nbands_out;
    if (const char* e = std::getenv("ENS_PW_SUB"))
    {
        const int v = std::atoi(e);
        if (v > nsub) nsub = v;
    }
    if (outer_step == 1 && nsub > nbands_out
        && fixed_psi.get_nbands() != nsub)
    {
        static std::vector<int> ngk_store;
        ngk_store.assign(nk, 0);
        for (int ik = 0; ik < nk; ++ik) ngk_store[ik] = (this->pw_wfc_ != nullptr)
            ? this->pw_wfc_->npwk[ik] : fixed_psi.get_ngk(ik);
        const int dmax0 = fixed_psi.get_nbasis();
        psi::Psi<std::complex<double>> expanded(nk, nsub, dmax0,
                                                ngk_store, fixed_psi.get_k_first());
        std::mt19937 rng(54321);
        std::normal_distribution<double> nd(0.0, 1.0);
        for (int ik = 0; ik < nk; ++ik)
        {
            fixed_psi.fix_k(ik);
            expanded.fix_k(ik);
            const int dmax = fixed_psi.get_nbasis();
            const int npwx = std::max(1, dmax / 2);
            const int ng = ngk_store[ik];
            std::complex<double>* dstp = expanded.get_pointer();
            const std::complex<double>* srcp = fixed_psi.get_pointer();
            for (int ib = 0; ib < nbands_out; ++ib)
                for (int ig = 0; ig < dmax; ++ig)
                    dstp[static_cast<size_t>(ib) * dmax + ig]
                        = srcp[static_cast<size_t>(ib) * dmax + ig];
            std::vector<int> order(ng);
            for (int ig = 0; ig < ng; ++ig) order[ig] = ig;
            const double* gk2tab = (this->pw_wfc_ != nullptr)
                ? this->pw_wfc_->get_gk2_data<double>() : nullptr;
            if (gk2tab != nullptr && this->pw_wfc_->npwk_max > 0)
            {
                const double* gk2k = gk2tab + static_cast<size_t>(ik)
                    * this->pw_wfc_->npwk_max;
                std::sort(order.begin(), order.end(),
                          [&](int a, int b) { return gk2k[a] < gk2k[b]; });
            }
            int ib = nbands_out;
            for (int pos = 0; pos < ng && ib < nsub; ++pos)
            {
                for (int spin = 0; spin < 2 && ib < nsub; ++spin)
                {
                    bool placed = false;
                    for (int trial = 0; trial < 2 && !placed; ++trial)
                    {
                        for (int ig = 0; ig < dmax; ++ig) dstp[ib*dmax+ig] = 0.0;
                        if (trial == 0)
                            dstp[ib*dmax + spin*npwx + order[pos]] = 1.0;
                        else
                            for (int ig = 0; ig < ng; ++ig)
                                dstp[ib*dmax + spin*npwx + ig]
                                    = std::complex<double>(nd(rng), nd(rng));
                        for (int pass = 0; pass < 2; ++pass)
                        {
                            for (int jb = 0; jb < ib; ++jb)
                            {
                                std::complex<double> ov(0.0, 0.0);
                                for (int ig = 0; ig < dmax; ++ig)
                                    ov += std::conj(dstp[jb*dmax+ig])
                                        * dstp[ib*dmax+ig];
                                for (int ig = 0; ig < dmax; ++ig)
                                    dstp[ib*dmax+ig] -= ov * dstp[jb*dmax+ig];
                            }
                        }
                        double norm2 = 0.0;
                        for (int ig = 0; ig < dmax; ++ig)
                            norm2 += std::norm(dstp[ib*dmax+ig]);
                        if (norm2 > 1e-10)
                        {
                            const double inv = 1.0 / std::sqrt(norm2);
                            for (int ig = 0; ig < dmax; ++ig)
                                dstp[ib*dmax+ig] *= inv;
                            placed = true;
                        }
                    }
                    if (placed) ++ib;
                }
            }
            while (ib < nsub)
            {
                for (int ig = 0; ig < dmax; ++ig) dstp[ib*dmax+ig] = 0.0;
                for (int spin = 0; spin < 2; ++spin)
                    for (int ig = 0; ig < ng; ++ig)
                        dstp[ib*dmax + spin*npwx + ig]
                            = std::complex<double>(nd(rng), nd(rng));
                for (int jb = 0; jb < ib; ++jb)
                {
                    std::complex<double> ov(0.0, 0.0);
                    for (int ig = 0; ig < dmax; ++ig)
                        ov += std::conj(dstp[jb*dmax+ig]) * dstp[ib*dmax+ig];
                    for (int ig = 0; ig < dmax; ++ig)
                        dstp[ib*dmax+ig] -= ov * dstp[jb*dmax+ig];
                }
                double norm2 = 0.0;
                for (int ig = 0; ig < dmax; ++ig)
                    norm2 += std::norm(dstp[ib*dmax+ig]);
                const double inv = 1.0 / std::sqrt(std::max(1e-30, norm2));
                for (int ig = 0; ig < dmax; ++ig) dstp[ib*dmax+ig] *= inv;
                ++ib;
            }
        }
        fixed_psi = expanded;
        GlobalV::ofs_running << "[dassp-pw-ensemble] nspin4 subspace expanded nsub="
                             << nsub << " (nbands=" << nbands_out << ")\\n";
    }

    // The ensemble spectral problem uses the pure Kohn-Sham H(D); constraints
    // are handled by the split/dual variables, so reset DeltaSpin lambda here.
    this->penalty_.assign(nat, ModuleBase::Vector3<double>(0.0, 0.0, 0.0));
    this->lambda_.assign(nat, ModuleBase::Vector3<double>(0.0, 0.0, 0.0));

    std::vector<dspin_zvec> Hk(nk), Yk(nk);
    std::vector<std::vector<dspin_zvec>> Wk(nk, std::vector<dspin_zvec>(mcon));
    std::vector<std::vector<std::complex<double>>> becp_save(nk);
    std::vector<double> wks(nk, 1.0);
    const int size_becp = nsub * nkb * 2;

    this->zero_Mi();
    for (int ik = 0; ik < nk; ++ik)
    {
        fixed_psi.fix_k(ik);
        double wk = 1.0;
        if (ik < static_cast<int>(this->kv_.wk.size()) && this->kv_.wk[ik] > 1e-12)
        {
            wk = this->kv_.wk[ik];
        }
        wks[ik] = wk;

        ht->updateHk(ik);
        std::vector<std::complex<double>> hcc(
            static_cast<size_t>(nsub) * nsub, std::complex<double>(0.0, 0.0));
        std::vector<std::complex<double>> scc(
            static_cast<size_t>(nsub) * nsub, std::complex<double>(0.0, 0.0));
        hsolver::DiagoIterAssist<std::complex<double>>::cal_hs_subspace(
            ht, fixed_psi, hcc.data(), scc.data());

        // The hPsi call above refreshed OnsiteProjector's becp for this k and
        // current psi. Copy it because the next k overwrites the shared buffer.
        const auto* becp_ptr = onsite_p->get_becp();
        becp_save[ik].assign(size_becp, std::complex<double>(0.0, 0.0));
        if (becp_ptr != nullptr)
        {
            std::copy(becp_ptr, becp_ptr + size_becp, becp_save[ik].begin());
        }

        // Subspace H in the orthonormal psi basis (S_psi = I for PW).
        Hk[ik] = hcc;
        dspin_hsym_flat(Hk[ik], nsub);

        // Density matrix D_k in the fixed PW subspace basis. First call builds
        // it from the KS occupations; later calls reuse the previous physical D.
        if (outer_step == 1 || static_cast<int>(Dfixed.size()) <= ik)
        {
            Yk[ik].assign(static_cast<size_t>(nsub) * nsub,
                          std::complex<double>(0.0, 0.0));
            for (int ib = 0; ib < nbands_out; ++ib)
            {
                double f = this->pelec->wg(ik, ib) / wk;
                f = std::min(1.0, std::max(0.0, f));
                Yk[ik][static_cast<size_t>(ib) + static_cast<size_t>(ib) * nsub]
                    = std::complex<double>(f, 0.0);
            }
        }
        else
        {
            Yk[ik] = Dfixed[ik];
        }

        // Constraint operators W_a(k) = becp^H sigma_alpha(atom) becp in the
        // same psi subspace. Reuse the established PW DeltaSpin convention.
        for (int a = 0; a < mcon; ++a)
        {
            std::vector<std::complex<double>> htmp(
                static_cast<size_t>(nsub) * nsub, std::complex<double>(0.0, 0.0));
            std::vector<ModuleBase::Vector3<double>> unit(
                nat, ModuleBase::Vector3<double>(0.0, 0.0, 0.0));
            unit[comps[a].first][comps[a].second] = 1.0;
            this->calculate_delta_hcc(htmp.data(), becp_save[ik].data(), unit.data(),
                                      nsub, nkb, nh_iat, ik, false);
            Wk[ik][a] = htmp;
            dspin_hsym_flat(Wk[ik][a], nsub);
        }

    }

    ensfe::Real b;
    for (const auto& c : comps)
    {
        b.push_back(this->target_mag_[c.first][c.second]);
    }
    // An ordinary PW basis has no alternating spin labels.
    ensfe::Real axis_dir(3, 0.0);
    // ENS_ALIGN arranges alternating spin labels in the local band frame.
    if (lockaxis) axis_dir[2] = 1.;

    // Pass wk-weighted H and W (ensemble_scf divides H by wk internally,
    // while moments use the weighted W). Yk is the unweighted subspace D_k.
    for (int ik = 0; ik < nk; ++ik)
    {
        for (auto& z : Hk[ik]) z *= wks[ik];
        for (int a = 0; a < mcon; ++a)
        {
            for (auto& z : Wk[ik][a]) z *= wks[ik];
        }
    }

    // Current moments before the spectral step, computed consistently from
    // the same weighted constraint operators and subspace density matrix.
    this->zero_Mi();
    const auto mi_before = ensfe::moments(Yk, Wk);
    ensfe::Real mi = mi_before;
    for (int a = 0; a < mcon; ++a)
    {
        const int iat = comps[a].first;
        const int ic = comps[a].second;
        if (ic == 0) this->Mi_[iat].x = mi[a];
        else if (ic == 1) this->Mi_[iat].y = mi[a];
        else this->Mi_[iat].z = mi[a];
    }

    static ensfe::Solver solver;
    std::vector<int> ids4(nk);
    for (int p = 0; p < nk; ++p) ids4[p] = p;
    adapt(solver, solver.ex ? solver.physical : Yk, Hk, Wk, b, wks, comps, ids4, nsub);
    solver.advance(outer_step, Yk, Hk, Wk, b, wks, nsub,
                   PARAM.inp.nelec, PARAM.inp.smearing_sigma,
                   Occupy::gaussian_type, this->get_drho(), mi, axis_dir);

    retract(solver);
    move_y(solver, Yk, comps, b, wks, ids4);
    Dfixed = Yk;
    // Hk was divided by wk inside advance; it is now the unweighted pure KS
    // subspace Hamiltonian. Compute the ensemble band energy from H and D.
    this->pelec->f_en.eband = ensfe::dot(Hk, Yk, wks);
    this->pelec->f_en.demet = solver.demet;

    auto* pelec_pw = reinterpret_cast<elecstate::ElecStatePW<std::complex<double>,
        base_device::DEVICE_CPU>*>(this->pelec);

    const std::complex<double> one(1.0, 0.0);
    const std::complex<double> zero(0.0, 0.0);
    for (int ik = 0; ik < nk; ++ik)
    {
        // Diagonalize the new subspace density matrix to obtain an orthonormal
        // orbital rotation and occupations for PW psi/wg write-back.
        std::vector<double> evals;
        dspin_zvec C;
        dspin_diag_hermitian_flat(Yk[ik], evals, C, nsub);
        dspin_zvec Csel(static_cast<size_t>(nsub) * nbands_out, 0.0);
        for (int ib = 0; ib < nbands_out; ++ib)
        {
            const int src_col = nsub - nbands_out + ib;
            for (int ir = 0; ir < nsub; ++ir)
                Csel[static_cast<size_t>(ir) + static_cast<size_t>(ib) * nsub]
                    = C[static_cast<size_t>(ir) + static_cast<size_t>(src_col) * nsub];
        }

        fixed_psi.fix_k(ik);
        psi_t->fix_k(ik);
        const int dmin = fixed_psi.get_current_ngk();
        const int dmax = fixed_psi.get_nbasis();
        const int dmax_out = psi_t->get_nbasis();
        dspin_zvec newpsi(static_cast<size_t>(dmin) * nbands_out,
                          std::complex<double>(0.0, 0.0));
        BlasConnector::gemm_cm('N', 'N', dmin, nbands_out, nsub,
                               one, fixed_psi.get_pointer(), dmax,
                               Csel.data(), nsub, zero, newpsi.data(), dmin);
        for (int ib = 0; ib < nbands_out; ++ib)
        {
            std::complex<double>* dst = psi_t->get_pointer() + static_cast<size_t>(ib) * dmax_out;
            const std::complex<double>* src = newpsi.data() + static_cast<size_t>(ib) * dmin;
            for (int ig = 0; ig < dmin; ++ig)
            {
                dst[ig] = src[ig];
            }
            // The affine trial Y can have signed eigenvalues. The physical
            // audit and DA write back bounded occupations.
            const double value = evals[nsub - nbands_out + ib];
            const double f = solver.ex && !solver.auditing ? value : std::min(1.0, std::max(0.0, value));
            this->pelec->wg(ik, ib) = wks[ik] * f;
        }
        // Approximate band energies for output in the new orbital basis.
        dspin_zvec HC(static_cast<size_t>(nsub) * nbands_out, 0.0);
        BlasConnector::gemm_cm('N', 'N', nsub, nbands_out, nsub,
                               one, Hk[ik].data(), nsub,
                               Csel.data(), nsub, zero, HC.data(), nsub);
        dspin_zvec Hnew(static_cast<size_t>(nbands_out) * nbands_out, 0.0);
        BlasConnector::gemm_cm('C', 'N', nbands_out, nbands_out, nsub,
                               one, Csel.data(), nsub,
                               HC.data(), nsub, zero, Hnew.data(), nbands_out);
        for (int ib = 0; ib < nbands_out; ++ib)
        {
            this->pelec->ekb(ik, ib) = std::real(
                Hnew[static_cast<size_t>(ib) + static_cast<size_t>(ib) * nbands_out]);
        }
    }

    // Update moments and residuals from the new physical density.
    this->zero_Mi();
    const auto moment = ensfe::moments(Yk, Wk);
    for (int a = 0; a < mcon; ++a)
    {
        const int iat = comps[a].first;
        const int ic = comps[a].second;
        if (ic == 0) this->Mi_[iat].x = moment[a];
        else if (ic == 1) this->Mi_[iat].y = moment[a];
        else this->Mi_[iat].z = moment[a];
    }
    mi.clear();
    for (const auto& c : comps) mi.push_back(this->Mi_[c.first][c.second]);
    this->last_dassp_qres_ = ensfe::error(mi, b);

    pelec_pw->psiToRho(*psi_t);
    check_native(solver, Yk, Wk, b, wks, ids4);
}

#endif // __LCAO