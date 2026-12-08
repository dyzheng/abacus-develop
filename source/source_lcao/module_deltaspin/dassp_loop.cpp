#include "spin_constrain.h"

#include "source_base/tool_title.h"
#include "source_io/module_parameter/parameter.h"

/**
 * @file dassp_loop.cpp
 * @brief Entry point for the DASSP SCF-level single loop (skeleton).
 *
 * @details This file will host the density-matrix DASSP single loop that
 * replaces the nested BFGS lambda optimization in DeltaSpin. The full single
 * loop needs an SCF-level refactor (arbitrary-AO generalized eigensolve of
 * A = Y + (1-delta)/beta*Lambda, DMR write-back, and a charge-self-consistent
 * H(Y) rebuild each iteration); see
 * docs/superpowers/specs/2026-12-08-dassp-scf-single-loop-refactor-design.md.
 *
 * In this build the single loop is NOT yet implemented. To avoid silently
 * changing the physics when a user selects sc_lambda_strategy=dassp, this
 * skeleton prints an explicit notice and falls back to the legacy BFGS lambda
 * loop (run_lambda_loop). The self-contained DASSP ADMM core already exists in
 * dassp_solver.h (validated by tools/dassp_solver_test.cpp); only the LCAO
 * plumbing is pending.
 */

#ifdef __LCAO

/// @brief DASSP single-loop entry (TK=complex<double>): skeleton -> BFGS fallback.
template <>
void spinconstrain::SpinConstrain<std::complex<double>>::run_dassp_loop(int outer_step)
{
    ModuleBase::TITLE("module_deltaspin", "run_dassp_loop");
    // Branch: the SCF-level DASSP single loop is not implemented in this build.
    // Announce once per outer step and delegate to the legacy BFGS loop so the
    // run still converges to a physically valid result (never a silent no-op or
    // an unvalidated density update).
    ModuleBase::WARNING("DeltaSpin",
        "sc_lambda_strategy=dassp: the SCF-level DASSP single loop is not yet "
        "implemented in this build; falling back to the BFGS lambda loop. "
        "The validated ADMM core lives in dassp_solver.h; LCAO plumbing is "
        "pending (see docs/superpowers/specs/"
        "2026-12-08-dassp-scf-single-loop-refactor-design.md).");
    this->run_lambda_loop(outer_step);
}

#endif // __LCAO
