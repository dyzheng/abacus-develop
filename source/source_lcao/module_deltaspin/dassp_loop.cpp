#include "spin_constrain.h"

#include "source_base/tool_title.h"
#include "source_base/global_variable.h"
#include "source_io/module_parameter/parameter.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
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

#endif // __LCAO