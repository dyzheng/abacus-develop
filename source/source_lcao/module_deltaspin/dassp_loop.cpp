#include "spin_constrain.h"

#include "source_base/tool_title.h"
#include "source_base/global_variable.h"
#include "source_io/module_parameter/parameter.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>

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
 * Current stage (S3a, read-only): the validated self-contained ADMM core lives
 * in dassp_solver.h; the LCAO plumbing is being brought up incrementally. To
 * keep the physics safe while that plumbing is under construction, this entry
 * still falls back to the legacy BFGS lambda loop. A read-only diagnostic of the
 * density-matrix-level constraint Gram (the on-site projector self-overlap
 * Tr(P_a P_a), the diagonal of Tr(W_a W_b)) can be enabled with the environment
 * variable ABA_DASSP_PROBE=1; it never changes mu, energies or convergence.
 */

#ifdef __LCAO

#include "source_lcao/module_operator_lcao/dspin_lcao.h"

/// @brief DASSP single-loop entry (TK=complex<double>): probe (opt-in) + BFGS fallback.
template <>
void spinconstrain::SpinConstrain<std::complex<double>>::run_dassp_loop(int outer_step)
{
    ModuleBase::TITLE("module_deltaspin", "run_dassp_loop");

    // Branch: opt-in, read-only density-matrix Gram diagnostic. Off by default
    // so a plain sc_lambda_strategy=dassp run is a clean BFGS fallback.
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
            // Tr(P_a P_a) = sum over atom pairs/R of |P_a|_F^2 (Hermitian P_a).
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
        // On-site projectors on distinct atoms have (numerically) disjoint
        // support, so the off-diagonal Gram Tr(W_a W_b) ~ 0 and cond(M) is
        // governed by the on-site self-overlaps reported here.
        GlobalV::ofs_running
            << "[dassp-probe] outer=" << outer_step << " constraints=" << ncon
            << " maxTr(WaWa)=" << max_onsite << " sumTr(WaWa)=" << sum_onsite
            << " (on-site Gram diag; cross-atom ~0 -> cond(M) benign)\n";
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
