#ifndef CONSTRAINT_IO_H
#define CONSTRAINT_IO_H

#include <string>
#include <vector>

#include "source_cell/unitcell.h"

namespace constraint
{

// One constraint (fragment): a target charge plus the atoms whose Becke
// weights define the constraint observable.
struct ConstraintTarget
{
    double value = 0.0;       // target in e (delta or absolute semantics)
    std::vector<int> atoms;   // fragment: global atom indices
};

// Fully validated constraint configuration (architecture layer M7).
struct ConstraintConfig
{
    bool enabled = false;
    std::string type = "charge";        // phase 1: only "charge"
    std::string weight_type = "becke";  // "becke" | "hirshfeld"
    std::string target_mode = "delta";  // "delta" | "absolute"
    double mu_max = 5.0;                // Ry, cap on |mu|
    double thr = 1e-4;                  // e, per-constraint convergence
    double step_max = 0.05;             // Ry, cap on |dmu| per outer step
    double step_probe = 0.0;            // Ry, first-step cap; 0 = use step_max
    double kappa_min = 0.3;             // smallest kept |dQ/dmu| (secant guard)
    // Ry, online energy branch-guard tolerance.  -1 at configure time means
    // "auto" (spin -> 1e-3 Ry, charge / all-fixed -> 0); the stored value is
    // always resolved to >= 0.  0 disables the guard.  When > 0 the outer
    // loop fuses as BRANCH_FLIP as soon as the constrained total energy drops
    // more than this below the unconstrained reference energy of the same run
    // (see ConstraintLoop::set_scf_energy).
    double branch_tol = 0.0;
    // M3 C2: adaptive trust-region outer solver (default off = legacy
    // component secant, bit-identical).
    bool trust_region = false;
    // M3 C3: relaxed drho during the outer probe and a strict final SCF.
    bool progressive_scf = false;
    // M3 E1: roll back a step that jumps the total magnetization.
    bool mag_anchor = false;
    double mag_tol = 0.5; // mu_B
    // M2 C1: reuse mu / secant history across MD/relax ionic steps.
    bool warm_start = true;
    // Dual-iteration schedule (plan 2026-09-11-dual-iteration-strategy.md):
    //   "outer" (default): the SCF converges fully, then one M4 secant step.
    //   "inner": inside the SCF, once drho < inner_thr the observable is read
    //     and mu is updated in-iteration (DeltaSpin lambda_loop lineage); the
    //     charge-mixing history is reset and the SCF continues, with a settle
    //     check before a run may report CONVERGED.
    std::string mu_schedule = "outer";
    double inner_thr = 1e-3; // INNER drho gate (ignored when schedule=outer)
    int inner_nmax = 20;     // INNER mu-update budget (ignored when outer)
    // Module A (M1): passive dipole reporting (plan 2026-10-20).  Observation
    // only; the outer loop never reads these.  dipole_report=false (default)
    // keeps the historical output byte-identical.
    bool dipole_report = false;
    std::string dipole_frame = "molecular"; // "molecular" | "saw"
    double dipole_saw_pos_max = -1.0;       // -1 = auto lowest-density plane
    double dipole_saw_pos_dec = 0.1;        // fractional decay width
    // Per-atom MBIS basin dipole report (pure observation, default off).
    bool mbis_atom_dipole = false;
    std::vector<ConstraintTarget> targets;
    // M4 (module D) ALM schedule.
    double alm_k = 0.0; // 0 = auto (0.5/|chi|); >0 = explicit global k (Ry/e)
    // M4 scheduling pack.
    bool trust_carry_jacobian = false;
    bool budget_freeze = true;
    bool warm_start_running = true;
    // S3: replace the grid-density observable/injection with the LCAO
    // target-space allocation operator.  Set by the LCAO esolver after its
    // basis-specific guards; the loop still owns the reference/ALM schedule.
    bool allocation_mode = false;
    // Allocation homotopy: A_i(lambda) = Q_i + lambda Q_c W_i Q_c.
    double alloc_complement_ramp = 1.0;
    // FD response layer (allocation): full-space Jacobian seed via SCF probes.
    bool alloc_fd_jacobian = false;
    double alloc_fd_step = 0.005; // Ry
    // M5: DASSP diagnostics (observation-only; default off = legacy output).
    bool dassp_diag = false;
    double dassp_rcond = 1.0e-6;
};

enum class ConfigStatus
{
    DISABLED, // constraint switch off: nothing to do
    OK,       // validated, ready to run
    ERROR     // guard triggered: caller must WARNING_QUIT with 'error'
};

/**
 * @brief Build and guard the constraint configuration (M7).
 *
 * Semantic guards (never silently run a wrong calculation):
 *  - weight_type outside becke/hirshfeld -> ERROR
 *  - type != "charge"/"spin" -> ERROR (legacy v1 target files only: a v2
 *    file carries a per-constraint "type" and the run-level type only warns)
 *  - type == "spin" && nspin != 2 -> ERROR (the spin channel reads and
 *    injects the spin-difference density and requires a two-channel run)
 *  - no targets parsed      -> ERROR (no implicit constraint without target)
 *  - target_mode == "absolute" -> non-fatal WARNING (calibration scale
 *    differs from delta: charges ~0.2-0.3 e vs ~e shifts)
 *  - mu_max / thr sanity    -> ERROR
 *  - step_max / step_probe sanity -> ERROR (step_max > 0, and 0 <= step_probe
 *    <= step_max; the probe is a sub-cap for the history-free first step)
 *  - branch_tol sanity      -> ERROR (>= 0; 0 disables the guard)
 *  - mu_schedule            -> ERROR unless "outer" / "inner" / "alm"
 *  - INNER schedule only    -> ERROR unless inner_thr > 0 and inner_nmax > 0
 *    (the schedule must receive positive values; an unusable inner loop would
 *    otherwise silently behave like outer or trip the budget immediately)
 *
 * @param target_file_content Content of the target JSON file (empty string
 *        when no file is configured).
 * @param nat Number of atoms, used to validate fragment indices.
 */
ConfigStatus configure_constraint(ConstraintConfig& cfg,
                                  const bool enabled,
                                  const std::string& type,
                                  const std::string& weight_type,
                                  const std::string& target_mode,
                                  const std::string& target_file_content,
                                  const double mu_max,
                                  const double thr,
                                  const int nat,
                                  const int nspin,
                                  std::string& error);

// Read a target file into a string; returns false with 'error' set on IO
// failure.
bool read_target_file(const std::string& path,
                      std::string& content,
                      std::string& error);

// Minimal JSON-subset parser for the target file:
//   { "targets": [v0, v1, ...],
//     "atoms": [[a, b], [c], ...] }        (nested fragments, optional)
// or "atoms": [a, b, c] (flat per-atom fragment list).
// Without "atoms", fragment i defaults to atom i.  Returns false with a
// message on structural errors.
bool parse_target_file(const std::string& content,
                       std::vector<ConstraintTarget>& targets,
                       std::string& error);

// ---------------------------------------------------------------------------
// Stage A mixed (charge + spin) constraint model (architecture layer M7).
// A single constraint list may now mix observable kinds; each entry carries
// its own fragment, density channel and per-constraint multiplier cap.
// ---------------------------------------------------------------------------

// Observable kind of one constraint.  Charge and spin use Becke fragment
// weights; dipole is the global stage-C coordinate (saw or molecular) whose
// weight is the derivative of the dipole with respect to the density.
enum class ConstraintKind
{
    Charge, // Q = int w (rho_up + rho_dn)
    Spin,   // Q = int w (rho_up - rho_dn); requires nspin == 2
    Dipole  // Q = p_axis (saw/molecular; one global constraint only)
};

// Per-constraint density read / potential injection signs.  Built only by
// build_channel_profile() and never hand-filled, so the three shared (w,
// chan) consumers (observer / injector / force kernel) can not drift apart.
struct ChannelProfile
{
    int read_up = 0;     // observer: coefficient of rho_up in Q
    int read_dn = 0;     // observer: coefficient of rho_dn in Q
    double inj_up = 0.0; // injector: coefficient of +mu*w on v_eff(up)
    double inj_dn = 0.0; // injector: coefficient of +mu*w on v_eff(dn)
};

// One validated constraint of the mixed list.  Internal order == JSON order
// (a v1 conversion keeps the "targets" order); the audit line keeps
// c[0..N-1] and gains a "kind=" tag in A4.
struct ConstraintSpec
{
    ConstraintKind kind = ConstraintKind::Charge;
    std::vector<int> atoms; // Becke fragment (global atom indices)
    ChannelProfile chan;    // == build_channel_profile(kind) (factory only)
    double target = 0.0;    // delta/absolute semantics set by the run-level
                            // target_mode (A0 D1: target_mode stays run-level)
    // Non-collinear spin targets are vectors.  The scalar `target` above is
    // kept as the z-component (and as the legacy mirror for collinear runs)
    // so every pre-existing scalar consumer stays valid.
    ModuleBase::Vector3<double> target_vec{0.0, 0.0, 0.0};
    bool target_vector = false; // true when the file supplied a 3-vector
    double mu_max = 5.0;    // per-constraint cap; omitted -> run-level cap
    // M2 C4 (fixed-mu productization): "fixed_mu" in a v2 file pins this
    // component; the outer loop does not run.  The field is all-or-none
    // across the list (configure guard), so mixed dynamics can not happen.
    bool fixed_mu = false;
    double fixed_mu_value = 0.0; // Ry
    // Non-collinear fixed multipliers are three-vectors.  fixed_mu_value is
    // the z-component mirror, exactly as for target above.
    ModuleBase::Vector3<double> fixed_mu_vec{0.0, 0.0, 0.0};
    bool fixed_mu_vector = false; // true when the file supplied a 3-vector
    // Direct-constrained-start initial multiplier (used when
    // constraint_start_constrained=true).  Not fixed: the outer loop still
    // adjusts mu toward the absolute target.
    bool initial_mu_set = false;
    double initial_mu_value = 0.0; // Ry
    ModuleBase::Vector3<double> initial_mu_vec{0.0, 0.0, 0.0};
    bool initial_mu_vector = false;
    // Module B (M5): dipole-coordinate frame.  Only meaningful for
    // kind == Dipole.  The target is in e*Bohr after configure_from_inputs
    // has resolved an optional unit="V" through the cell area.
    std::string dipole_frame = "saw"; // "saw" | "molecular"
    int dipole_axis = 2;              // 0=x, 1=y, 2=z (saw: z only)
    double dipole_saw_pos = -1.0;     // fractional z; -1 = auto plane
    double dipole_saw_pos_dec = 0.1;  // fractional decay width
    std::string dipole_unit = "ebohr"; // "ebohr" | "V" (V: saw only)
};

// Build the fully validated constraint configuration from the global INPUT
// (M7) plus the per-atom covalent-radius partition radii.  Shared by the PW
// and LCAO esolvers so both basis channels observe identical guards,
// defaults and radii (phase-1 technical debt: this ~50-line block used to
// be duplicated in each before_scf).
//
// 'specs' is the fully validated per-constraint list (kind / atoms / chan /
// target / per-constraint mu_max) that the stage-A outer loop consumes —
// the legacy single-type 'cfg' mirror can not express a mixed kind list or
// heterogeneous caps, so the specs output is the authority (A4 wiring).
//
// Returns ConfigStatus::DISABLED when the constraint switch is off (caller
// may skip arming the loop), OK after a successful build, or ERROR with a
// human-readable message in 'error' (caller must WARNING_QUIT).  'radii'
// is filled with one radius per global atom (Bohr) only on success.
ConfigStatus configure_from_inputs(ConstraintConfig& cfg,
                                   std::vector<ConstraintSpec>& specs,
                                   const UnitCell& ucell,
                                   std::vector<double>& radii,
                                   std::string& error);

// File-format tag reported by the parser / configuration core.
enum class ConstraintFileFormat
{
    V1, // legacy {"targets": [...], "atoms": ...} + run-level type
    V2  // new {"constraints": [{type, target, atoms?, mu_max?}, ...]}
};

/**
 * @brief Derive the channel profile from a constraint kind (A0 D4 factory).
 *
 * charge: reads rho_up + rho_dn and injects +mu*w into both spin channels;
 * spin: reads rho_up - rho_dn and injects +mu*w / -mu*w into the up / down
 * channels (DeltaSpin semantics).  The factory is the single source of these
 * signs; ConstraintSpec.chan must always equal build_channel_profile(kind).
 */
ChannelProfile build_channel_profile(ConstraintKind kind);

/**
 * @brief Kind -> run-level type string ("charge" | "spin").
 *
 * Shared by the legacy cfg mirror (cfg.type vocabulary), the audit
 * serialization (M5 kind= token) and diagnostics.  Single source so the
 * machine-readable kind label can never drift from the config vocabulary.
 */
const char* kind_to_type_string(ConstraintKind kind);

/**
 * @brief Parse a target-file content into validated ConstraintSpecs.
 *
 * Accepts both file formats: the v2 "constraints" list natively, and the
 * legacy v1 "targets" file auto-converted (kind = channel of the run-level
 * "type", mu_max = the run-level cap; a deprecation warning is recorded).
 * Per-constraint guards: unknown type (incl. "dipole") -> error; spin under
 * nspin != 2 -> error; missing/empty/out-of-range atoms -> error; mu_max
 * <= 0 -> error; an empty list -> error.  Duplicate (kind, atoms) entries
 * (same observable measured twice, near-collinear) produce a warning.
 *
 * @param run_type    Run-level constraint_type.  Only meaningful for v1
 *                    files (kind of the whole list); must be "charge"/"spin".
 * @param run_mu_max  Fallback cap for constraints that omit "mu_max".
 * @param format      Filled with the detected file format.
 * @param warnings    Human-readable warnings (deprecation / duplicates),
 *                    one entry each; never fatal.
 * @return false with 'error' set on structural or guard failure.
 */
bool parse_constraint_file(const std::string& content,
                           const std::string& run_type,
                           const double run_mu_max,
                           const int nat,
                           const int nspin,
                           std::vector<ConstraintSpec>& specs,
                           ConstraintFileFormat& format,
                           std::vector<std::string>& warnings,
                           std::string& error);

// Extended core of configure_constraint: also emits the fully validated
// ConstraintSpec list and the non-fatal warnings (v1 deprecation, v2
// "supersede" of the run-level type, absolute-mode calibration, duplicate
// near-collinear entries).  Stage-A wiring: configure_from_inputs uses this
// core and prints the warnings once per run; the overload above is kept as
// the legacy single-channel entry (all pre-A1 tests exercise it unchanged).
ConfigStatus configure_constraint(ConstraintConfig& cfg,
                                  std::vector<ConstraintSpec>& specs,
                                  std::vector<std::string>& warnings,
                                  const bool enabled,
                                  const std::string& type,
                                  const std::string& weight_type,
                                  const std::string& target_mode,
                                  const std::string& target_file_content,
                                  const double mu_max,
                                  const double thr,
                                  const double step_max,
                                  const double step_probe,
                                  const double branch_tol,
                                  const int nat,
                                  const int nspin,
                                  std::string& error,
                                  const std::string& mu_schedule = "outer",
                                  const double inner_thr = 1e-3,
                                  const int inner_nmax = 20);
} // namespace constraint
#endif
