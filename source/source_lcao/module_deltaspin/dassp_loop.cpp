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

#endif // __LCAO
