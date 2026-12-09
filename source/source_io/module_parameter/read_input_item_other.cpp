#include "source_base/global_function.h"
#include "source_base/tool_quit.h"
#include "read_input.h"
#include "read_input_tool.h"

#include <algorithm>
#include <cstring>
#include <iostream>

namespace ModuleIO
{
void ReadInput::item_others()
{
    // NOTE: The order of add_item() calls below determines the parameter order
    // in the generated documentation (docs/advanced/input_files/input-main.md).
    // Please preserve this ordering when adding new parameters.
    // non-collinear spin-constrained
    {
        Input_Item item("sc_mag_switch");
        item.annotation = "switch to control spin-constrained DFT";
        item.category = "Spin-Constrained DFT";
        item.type = "Boolean";
        item.description = "Switch to control spin-constrained DFT calculation";
        item.default_value = "False";
        item.unit = "";
        item.availability = "";
        read_sync_bool(input.sc_mag_switch);
        item.check_value = [](const Input_Item& item, const Parameter& para) {
            if (para.input.sc_mag_switch)
            {
//                ModuleBase::WARNING_QUIT("ReadInput",
//                                         "This feature is not stable yet and might lead to "
//                                         "erroneous results.\n"
//                                         " Please wait for the official release version.");
                // if (para.input.nspin != 4 && para.input.nspin != 2)
                // {
                //     ModuleBase::WARNING_QUIT("ReadInput", "nspin must be 2 or
                //     4 when sc_mag_switch > 0");
                // }
                // if (para.input.calculation != "scf")
                // {
                //     ModuleBase::WARNING_QUIT("ReadInput", "calculation must
                //     be scf when sc_mag_switch > 0");
                // }
                // if (para.input.nupdown > 0.0)
                // {
                //     ModuleBase::WARNING_QUIT("ReadInput", "nupdown should not
                //     be set when sc_mag_switch > 0");
                // }
            }
        };
        this->add_item(item);
    }
    {
        Input_Item item("decay_grad_switch");
        item.annotation = "switch to control gradient break condition";
        item.category = "Spin-Constrained DFT";
        item.type = "Boolean";
        item.description = "Switch to control gradient break condition in spin-constrained DFT";
        item.default_value = "False";
        item.unit = "";
        item.availability = "";
        read_sync_bool(input.decay_grad_switch);
        this->add_item(item);
    }
    {
        Input_Item item("sc_thr");
        item.annotation = "Convergence criterion of spin-constrained iteration (RMS) in uB";
        item.category = "Spin-Constrained DFT";
        item.type = "Real";
        item.description = "Convergence criterion of spin-constrained iteration (RMS) in uB";
        item.default_value = "1.0e-6";
        item.unit = "uB";
        item.availability = "sc_mag_switch is true";
        read_sync_double(input.sc_thr);
        item.check_value = [](const Input_Item& item, const Parameter& para) {
            if (para.input.sc_thr < 0)
            {
                ModuleBase::WARNING_QUIT("ReadInput", "sc_thr must >= 0");
            }
        };
        this->add_item(item);
    }
    {
        Input_Item item("nsc");
        item.annotation = "Maximal number of spin-constrained iteration";
        item.category = "Spin-Constrained DFT";
        item.type = "Integer";
        item.description = "Maximal number of spin-constrained iteration";
        item.default_value = "5";
        item.unit = "";
        item.availability = "sc_mag_switch is true";
        read_sync_int(input.nsc);
        item.check_value = [](const Input_Item& item, const Parameter& para) {
            if (para.input.nsc <= 0)
            {
                ModuleBase::WARNING_QUIT("ReadInput", "nsc must > 0");
            }
        };
        this->add_item(item);
    }
    {
        Input_Item item("nsc_min");
        item.annotation = "Minimum number of spin-constrained iteration";
        item.category = "Spin-Constrained DFT";
        item.type = "Integer";
        item.description = "Minimum number of spin-constrained iteration";
        item.default_value = "2";
        item.unit = "";
        item.availability = "sc_mag_switch is true";
        read_sync_int(input.nsc_min);
        item.check_value = [](const Input_Item& item, const Parameter& para) {
            if (para.input.nsc_min <= 0)
            {
                ModuleBase::WARNING_QUIT("ReadInput", "nsc_min must > 0");
            }
        };
        this->add_item(item);
    }
    {
        Input_Item item("alpha_trial");
        item.annotation = "Initial trial step size for lambda in eV/uB^2";
        item.category = "Spin-Constrained DFT";
        item.type = "Real";
        item.description = "Initial trial step size for lambda in eV/uB^2";
        item.default_value = "0.01";
        item.unit = "eV/uB^2";
        item.availability = "sc_mag_switch is true";
        read_sync_double(input.alpha_trial);
        item.check_value = [](const Input_Item& item, const Parameter& para) {
            if (para.input.alpha_trial <= 0)
            {
                ModuleBase::WARNING_QUIT("ReadInput", "alpha_trial must > 0");
            }
        };
        this->add_item(item);
    }
    {
        Input_Item item("sccut");
        item.annotation = "Maximal step size for lambda in eV/uB";
        item.category = "Spin-Constrained DFT";
        item.type = "Real";
        item.description = "Maximal step size for lambda in eV/uB";
        item.default_value = "3.0";
        item.unit = "eV/uB";
        item.availability = "sc_mag_switch is true";
        read_sync_double(input.sccut);
        item.check_value = [](const Input_Item& item, const Parameter& para) {
            if (para.input.sccut <= 0)
            {
                ModuleBase::WARNING_QUIT("ReadInput", "sccut must > 0");
            }
        };
        this->add_item(item);
    }
    {
        Input_Item item("sc_drop_thr");
        item.annotation = "Convergence criterion ratio of lambda iteration in Spin-constrained DFT";
        item.category = "Spin-Constrained DFT";
        item.type = "Real";
        item.description = "Convergence criterion ratio of lambda iteration in Spin-constrained DFT";
        item.default_value = "1.0e-3";
        item.unit = "";
        item.availability = "sc_mag_switch is true";
        read_sync_double(input.sc_drop_thr);
        this->add_item(item);
    }
    {
        Input_Item item("sc_scf_thr");
        item.annotation = "Density error threshold for inner loop of spin-constrained SCF";
        item.category = "Spin-Constrained DFT";
        item.type = "Real";
        item.description = "When the charge density error drho falls below sc_scf_thr, the DeltaSpin lambda optimization loop is activated. Should be 10-100x larger than scf_thr. Only used when sc_scf_thr_mode=\"threshold\". For other activation modes, use sc_scf_thr_mode=\"immediate\" or sc_scf_thr_mode=\"off\" instead.";
        item.default_value = "10";
        item.unit = "";
        item.availability = "sc_mag_switch is true";
        read_sync_double(input.sc_scf_thr);
        item.check_value = [](const Input_Item& item, const Parameter& para) {
            if (para.input.sc_scf_thr <= 0.0)
            {
                ModuleBase::WARNING_QUIT("ReadInput", "sc_scf_thr must > 0.0");
            }
        };
        this->add_item(item);
    }
    {
        Input_Item item("sc_scf_thr_mode");
        item.annotation = "controls when the DeltaSpin lambda loop is activated";
        item.category = "Spin-Constrained DFT";
        item.type = "String";
        item.description = R"(Controls when the DeltaSpin lambda loop is activated.
* threshold: activate when drho < sc_scf_thr. The lambda loop starts once the charge density is reasonably stable.
* immediate (default): activate from the first iteration with valid wavefunctions (iter>=2). Used for PW basis where the first iteration cannot compute initial magnetic moments. Replaces the old convention of setting sc_scf_thr=10.0.
* off: never activate the lambda loop. Lambda values are loaded from the STRU file and used as constant constraints without optimization. Replaces the old convention of setting sc_scf_thr=1e-10.)";
        item.default_value = "immediate";
        item.unit = "";
        item.availability = "sc_mag_switch is true";
        read_sync_string(input.sc_scf_thr_mode);
        item.check_value = [](const Input_Item& item, const Parameter& para) {
            if (para.input.sc_scf_thr_mode != "threshold" && para.input.sc_scf_thr_mode != "immediate" && para.input.sc_scf_thr_mode != "off")
            {
                ModuleBase::WARNING_QUIT("ReadInput", "sc_scf_thr_mode must be threshold, immediate, or off");
            }
        };
        this->add_item(item);
    }
    {
        Input_Item item("sc_direction_only");
        item.annotation = "only optimize the direction of magnetization";
        item.category = "Spin-Constrained DFT";
        item.type = "Boolean";
        item.description = R"(When true, only the direction of the magnetic moment is constrained to the target direction, while the magnitude is allowed to vary freely. This is useful for studying magnetic anisotropy or when the magnitude of the moment is determined by the electronic structure rather than an external constraint.

When false (default), both the direction and magnitude of the magnetic moment are constrained to the target values.)";
        item.default_value = "False";
        item.unit = "";
        item.availability = "sc_mag_switch is true";
        read_sync_bool(input.sc_direction_only);
        this->add_item(item);
    }
    {
        Input_Item item("sc_lambda_strategy");
        item.annotation = "lambda update strategy for spin-constrained DFT";
        item.category = "Spin-Constrained DFT";
        item.type = "String";
        item.description = R"(Lambda update strategy for spin-constrained DFT:
* bfgs: BFGS quasi-Newton method
* linear_scan: linear sweep of lambda for testing magnetic moment response
* dassp: density-matrix DASSP single loop (experimental skeleton; currently
  falls back to BFGS with a printed notice -- see module_deltaspin/dassp_loop.cpp)";
        item.default_value = "bfgs";
        item.unit = "";
        item.availability = "sc_mag_switch is true";
        read_sync_string(input.sc_lambda_strategy);
        item.check_value = [](const Input_Item& item, const Parameter& para) {
            // Branch: accept the three known strategies; anything else is a
            // loud input error (never silently fall through to bfgs).
            // Branch: accept the known strategies (bfgs default, linear_scan,
            // dassp experimental, alm augmented-Lagrangian single loop).
            if (para.input.sc_lambda_strategy != "bfgs"
                && para.input.sc_lambda_strategy != "linear_scan"
                && para.input.sc_lambda_strategy != "dassp"
                && para.input.sc_lambda_strategy != "alm")
            {
                ModuleBase::WARNING_QUIT("ReadInput",
                    "sc_lambda_strategy must be bfgs, linear_scan, dassp or alm");
            }
        };
        this->add_item(item);
    }
    // Branch: DASSP-only parameters (ignored unless sc_lambda_strategy=dassp).
    {
        Input_Item item("dassp_beta");
        item.annotation = "ADMM penalty parameter beta for the DASSP single loop";
        item.category = "Spin-Constrained DFT";
        item.type = "Real";
        item.description = "ADMM penalty parameter beta for the DASSP single loop "
                           "(sc_lambda_strategy=dassp). Ignored otherwise.";
        item.default_value = "20.0";
        item.unit = "";
        item.availability = "sc_lambda_strategy is dassp";
        read_sync_double(input.dassp_beta);
        this->add_item(item);
    }
    {
        Input_Item item("dassp_delta");
        item.annotation = "ADMM damping delta for the DASSP single loop";
        item.category = "Spin-Constrained DFT";
        item.type = "Real";
        item.description = "ADMM damping delta for the DASSP single loop "
                           "(sc_lambda_strategy=dassp). Ignored otherwise.";
        item.default_value = "1e-10";
        item.unit = "";
        item.availability = "sc_lambda_strategy is dassp";
        read_sync_double(input.dassp_delta);
        this->add_item(item);
    }
    {
        Input_Item item("dassp_tau");
        item.annotation = "ADMM dual step tau for the DASSP single loop";
        item.category = "Spin-Constrained DFT";
        item.type = "Real";
        item.description = "ADMM dual step tau for the DASSP single loop "
                           "(sc_lambda_strategy=dassp). Ignored otherwise.";
        item.default_value = "0.2";
        item.unit = "";
        item.availability = "sc_lambda_strategy is dassp";
        read_sync_double(input.dassp_tau);
        this->add_item(item);
    }
    {
        Input_Item item("dassp_max_iter");
        item.annotation = "max DASSP outer iterations per SCF run";
        item.category = "Spin-Constrained DFT";
        item.type = "Integer";
        item.description = "Maximum number of DASSP outer iterations per SCF run "
                           "(sc_lambda_strategy=dassp). Ignored otherwise.";
        item.default_value = "100";
        item.unit = "";
        item.availability = "sc_lambda_strategy is dassp";
        read_sync_int(input.dassp_max_iter);
        this->add_item(item);
    }
    // Branch: ALM single-loop penalty gain (sc_lambda_strategy=alm only).
    {
        Input_Item item("sc_alm_k");
        item.annotation = "ALM single-loop penalty gain k (Ry/uB)";
        item.category = "Spin-Constrained DFT";
        item.type = "Real";
        item.description = "Penalty gain k (Ry/uB) for the augmented-Lagrangian "
                           "single loop (sc_lambda_strategy=alm). Each SCF "
                           "iteration injects v_con = mu + k(Q-t) and advances mu; "
                           "0.05 is stable for Bcc-Fe2, larger k stiffens the "
                           "in-SCF feedback (may plateau or diverge). Ignored "
                           "otherwise.";
        item.default_value = "0.05";
        item.unit = "Ry/uB";
        item.availability = "sc_lambda_strategy is alm";
        read_sync_double(input.sc_alm_k);
        this->add_item(item);
    }
    {
        Input_Item item("sc_dir_phase1_steps");
        item.annotation = "Phase 1 iterations for direction_only collinear strategy";
        item.category = "Spin-Constrained DFT";
        item.type = "Integer";
        item.description = R"(Number of SCF iterations for Phase 1 (magnitude constraint) in the direction_only two-phase strategy for collinear (nspin=2) calculations. During Phase 1, direction_only projection is temporarily disabled so BFGS can constrain the magnetic moment magnitude. After Phase 1, lambda decays and the system relaxes naturally. Minimum: 2.)";
        item.default_value = "5";
        item.unit = "";
        item.availability = "sc_mag_switch is true and sc_direction_only is true and nspin=2";
        read_sync_int(input.sc_dir_phase1_steps);
        item.check_value = [](const Input_Item& item, const Parameter& para) {
            if (para.input.sc_dir_phase1_steps < 2)
            {
                ModuleBase::WARNING_QUIT("ReadInput", "sc_dir_phase1_steps must >= 2");
            }
        };
        this->add_item(item);
    }
    {
        Input_Item item("sc_scan_lambda_start");
        item.annotation = "start value for linear lambda scan (eV/uB)";
        item.category = "Spin-Constrained DFT";
        item.type = "Float";
        item.description = "Starting lambda value for linear_scan strategy. Only used when sc_lambda_strategy=linear_scan.";
        item.default_value = "0.0";
        item.unit = "eV/uB";
        item.availability = "sc_lambda_strategy is linear_scan";
        read_sync_double(input.sc_scan_lambda_start);
        this->add_item(item);
    }
    {
        Input_Item item("sc_scan_lambda_end");
        item.annotation = "end value for linear lambda scan (eV/uB)";
        item.category = "Spin-Constrained DFT";
        item.type = "Float";
        item.description = "Ending lambda value for linear_scan strategy. Only used when sc_lambda_strategy=linear_scan.";
        item.default_value = "1.0";
        item.unit = "eV/uB";
        item.availability = "sc_lambda_strategy is linear_scan";
        read_sync_double(input.sc_scan_lambda_end);
        this->add_item(item);
    }
    {
        Input_Item item("sc_scan_steps");
        item.annotation = "number of steps for linear lambda scan";
        item.category = "Spin-Constrained DFT";
        item.type = "Integer";
        item.description = "Number of lambda values to scan. Only used when sc_lambda_strategy=linear_scan.";
        item.default_value = "20";
        item.unit = "";
        item.availability = "sc_lambda_strategy is linear_scan";
        read_sync_int(input.sc_scan_steps);
        this->add_item(item);
    }
    {
        Input_Item item("sc_strategy");
        item.annotation = "DeltaSpin execution strategy for LCAO basis";
        item.category = "Spin-Constrained DFT";
        item.type = "String";
        item.description = R"(Execution strategy controlling how DeltaSpin solves the lambda loop:
* normal (default): use full diagonalization initially, switch to subspace acceleration once RMS < sc_acceleration_rms_thr (default threshold: 1e-2 uB)
* fast: use subspace diagonalization from the first lambda step (skips full diagonalization after initialization)
* accuracy: always use full HSolverLCAO diagonalization (no acceleration)

This parameter automatically sets sc_acceleration_mode and sc_acceleration_rms_thr. If you need fine-grained control, set sc_strategy=normal and override sc_acceleration_mode/sc_acceleration_rms_thr manually.)";
        item.default_value = "normal";
        item.unit = "";
        item.availability = "sc_mag_switch is true";
        read_sync_string(input.sc_strategy);
        item.check_value = [](const Input_Item& item, const Parameter& para) {
            const std::string& strategy = para.input.sc_strategy;
            if (strategy != "normal" && strategy != "fast" && strategy != "accuracy") {
                ModuleBase::WARNING_QUIT("ReadInput", "sc_strategy must be normal, fast, or accuracy");
            }
        };
        this->add_item(item);
    }
    {
        Input_Item item("sc_acceleration_mode");
        item.annotation = "acceleration mode for spin-constrained DFT";
        item.category = "Spin-Constrained DFT";
        item.type = "String";
        item.description = R"(Acceleration mode for converged lambda loop (usually set automatically by sc_strategy):
* off: no acceleration, always use full HSolverLCAO diagonalization
* first_order: use first-order eigenvalue response (fastest, requires RMS < sc_acceleration_rms_thr)
* subspace: use subspace diagonalization with wavefunction rotation (faster, requires RMS < sc_acceleration_rms_thr)

When sc_strategy=normal, this is auto-set to subspace. When sc_strategy=fast, this is auto-set to subspace with a large threshold. When sc_strategy=accuracy, this is auto-set to off.
Manual override is allowed: if sc_acceleration_mode is explicitly set, it takes precedence over sc_strategy.)";
        item.default_value = "off";
        item.unit = "";
        item.availability = "sc_mag_switch is true and basis_type=lcao";
        read_sync_string(input.sc_acceleration_mode);
        item.check_value = [](const Input_Item& item, const Parameter& para) {
            const std::string& mode = para.input.sc_acceleration_mode;
            if (mode != "off" && mode != "first_order" && mode != "subspace") {
                ModuleBase::WARNING_QUIT("ReadInput", "sc_acceleration_mode must be off, first_order, or subspace");
            }
        };
        this->add_item(item);
    }
    {
        Input_Item item("sc_acceleration_rms_thr");
        item.annotation = "RMS threshold for acceleration activation";
        item.category = "Spin-Constrained DFT";
        item.type = "Real";
        item.description = "RMS threshold (uB) to activate acceleration mode. Must be > 0 to enable. The acceleration activates once RMS < sc_acceleration_rms_thr. Default: 1e-2 uB for sc_strategy=normal, 1e10 for sc_strategy=fast. If explicitly set, overrides the sc_strategy default.";
        item.default_value = "-1.0";
        item.unit = "uB";
        item.availability = "sc_mag_switch is true and sc_acceleration_mode is not off";
        read_sync_double(input.sc_acceleration_rms_thr);
        this->add_item(item);
    }

    // Quasiatomic Orbital analysis
    {
        Input_Item item("qo_switch");
        item.annotation = "switch to control quasiatomic orbital analysis";
        item.category = "Quasiatomic Orbital (QO) analysis";
        item.type = "Boolean";
        item.description = "Whether to let ABACUS output QO analysis required files";
        item.default_value = "False";
        item.unit = "";
        item.availability = "";
        read_sync_bool(input.qo_switch);
        this->add_item(item);
    }
    {
        Input_Item item("qo_basis");
        item.annotation = "type of QO basis function: hydrogen: hydrogen-like "
                          "basis, pswfc: read basis from pseudopotential";
        item.category = "Quasiatomic Orbital (QO) analysis";
        item.type = "String";
        item.description = R"(Type of QO basis function:
* hydrogen: hydrogen-like basis
* pswfc: read basis from pseudopotential
* szv: single-zeta valence basis)";
        item.default_value = "szv";
        item.unit = "";
        item.availability = "";
        read_sync_string(input.qo_basis);
        this->add_item(item);
    }
    {
        Input_Item item("qo_strategy");
        item.annotation = "strategy to generate generate radial orbitals";
        item.category = "Quasiatomic Orbital (QO) analysis";
        item.type = "Vector of String (1 or n values where n is the number of atomic types)";
        item.description = "Strategy to generate radial orbitals for QO analysis. For hydrogen: energy-valence, for pswfc and szv: all";
        item.default_value = "for hydrogen: energy-valence, for pswfc and szv: all";
        item.unit = "";
        item.availability = "";
        item.read_value = [](const Input_Item& item, Parameter& para) {
            size_t count = item.get_size();
            for (int i = 0; i < count; i++)
            {
                para.input.qo_strategy.push_back(item.str_values[i]);
            }
        };
        item.reset_value = [](const Input_Item& item, Parameter& para) {
            if (para.input.qo_strategy.size() != para.input.ntype)
            {
                if (para.input.qo_strategy.size() == 1)
                {
                    para.input.qo_strategy.resize(para.input.ntype, para.input.qo_strategy[0]);
                }
                else
                {
                    std::string default_strategy;
                    if (para.input.qo_basis == "hydrogen")
                    {
                        default_strategy = "energy-valence";
                    }
                    else if ((para.input.qo_basis == "pswfc") || (para.input.qo_basis == "szv"))
                    {
                        default_strategy = "all";
                    }
                    else
                    {
                        ModuleBase::WARNING_QUIT("ReadInput",
                                                 "When setting default values for qo_strategy, "
                                                 "unexpected/unknown "
                                                 "qo_basis is found. Please check it.");
                    }
                    para.input.qo_strategy.resize(para.input.ntype, default_strategy);
                }
            }
        };
        sync_stringvec(input.qo_strategy, para.input.ntype, "all");
        this->add_item(item);
    }
    {
        Input_Item item("qo_screening_coeff");
        item.annotation = "rescale the shape of radial orbitals";
        item.category = "Quasiatomic Orbital (QO) analysis";
        item.type = "Vector of Real (n values where n is the number of atomic types; 1 value allowed for qo_basis=pswfc)";
        item.description = "The screening coefficient for each atom type to rescale the shape of radial orbitals";
        item.default_value = "0.1";
        item.unit = "Bohr^-1";
        item.availability = "";
        item.read_value = [](const Input_Item& item, Parameter& para) {
            size_t count = item.get_size();
            for (int i = 0; i < count; i++)
            {
                para.input.qo_screening_coeff.push_back(std::stod(item.str_values[i]));
            }
        };
        item.reset_value = [](const Input_Item& item, Parameter& para) {
            if (!item.is_read())
            {
                return;
            }
            if (para.input.qo_screening_coeff.size() != para.input.ntype)
            {
                if (para.input.qo_basis == "pswfc")
                {
                    double default_screening_coeff
                        = (para.input.qo_screening_coeff.size() == 1) ? para.input.qo_screening_coeff[0] : 0.1;
                    para.input.qo_screening_coeff.resize(para.input.ntype, default_screening_coeff);
                }
                else
                {
                    ModuleBase::WARNING_QUIT("ReadInput",
                                             "qo_screening_coeff should have the same number of "
                                             "elements as ntype");
                }
            }
        };
        item.check_value = [](const Input_Item& item, const Parameter& para) {
            for (auto screen_coeff: para.input.qo_screening_coeff)
            {
                if (screen_coeff < 0)
                {
                    ModuleBase::WARNING_QUIT("ReadInput",
                                             "screening coefficient must >= 0 "
                                             "to tune the pswfc decay");
                }
                if (std::fabs(screen_coeff) < 1e-6)
                {
                    ModuleBase::WARNING_QUIT("ReadInput",
                                             "every low screening coefficient might yield very high "
                                             "computational cost");
                }
            }
        };
        sync_doublevec(input.qo_screening_coeff, para.input.ntype, 0.1);
        this->add_item(item);
    }
    {
        Input_Item item("qo_thr");
        item.annotation = "accuracy for evaluating cutoff radius of QO basis function";
        item.category = "Quasiatomic Orbital (QO) analysis";
        item.type = "Real";
        item.description = "The convergence threshold determining the cutoff of generated orbital. Lower threshold will yield orbital with larger cutoff radius.";
        item.default_value = "1.0e-6";
        item.unit = "";
        item.availability = "";
        read_sync_double(input.qo_thr);
        item.check_value = [](const Input_Item& item, const Parameter& para) {
            if (para.input.qo_thr > 1e-6)
            {
                ModuleBase::WARNING("ReadInput",
                                    "too high the convergence threshold might "
                                    "yield unacceptable result");
            }
        };
        this->add_item(item);
    }

    // PEXSI
    {
        Input_Item item("pexsi_npole");
        item.annotation = "Number of poles in expansion";
        item.category = "PEXSI";
        item.type = "Integer";
        item.description = "The number of poles used in the pole expansion method, should be a even number.";
        item.default_value = "40";
        item.unit = "";
        item.availability = "";
        read_sync_int(input.pexsi_npole);
        this->add_item(item);
    }
    {
        Input_Item item("pexsi_inertia");
        item.annotation = "Whether inertia counting is used at the very "
                          "beginning of PEXSI process";
        item.category = "PEXSI";
        item.type = "Boolean";
        item.description = "Whether inertia counting is used at the very beginning.";
        item.default_value = "True";
        item.unit = "";
        item.availability = "";
        read_sync_bool(input.pexsi_inertia);
        this->add_item(item);
    }
    {
        Input_Item item("pexsi_nmax");
        item.annotation = "Maximum number of PEXSI iterations after each "
                          "inertia counting procedure";
        item.category = "PEXSI";
        item.type = "Integer";
        item.description = "Maximum number of PEXSI iterations after each inertia counting procedure.";
        item.default_value = "80";
        item.unit = "";
        item.availability = "";
        read_sync_int(input.pexsi_nmax);
        this->add_item(item);
    }
    {
        Input_Item item("pexsi_comm");
        item.annotation = "Whether to construct PSelInv communication pattern";
        item.category = "PEXSI";
        item.type = "Boolean";
        item.description = "Whether to construct PSelInv communication pattern.";
        item.default_value = "True";
        item.unit = "";
        item.availability = "";
        read_sync_bool(input.pexsi_comm);
        this->add_item(item);
    }
    {
        Input_Item item("pexsi_storage");
        item.annotation = "Storage space used by the Selected Inversion "
                          "algorithm for symmetric matrices";
        item.category = "PEXSI";
        item.type = "Boolean";
        item.description = "Whether to use symmetric storage space used by the Selected Inversion algorithm for symmetric matrices.";
        item.default_value = "True";
        item.unit = "";
        item.availability = "";
        read_sync_bool(input.pexsi_storage);
        this->add_item(item);
    }
    {
        Input_Item item("pexsi_ordering");
        item.annotation = "Ordering strategy for factorization and selected inversion";
        item.category = "PEXSI";
        item.type = "Integer";
        item.description = "Ordering strategy for factorization and selected inversion. 0: Parallel ordering using ParMETIS, 1: Sequential ordering using METIS, 2: Multiple minimum degree ordering";
        item.default_value = "0";
        item.unit = "";
        item.availability = "";
        read_sync_int(input.pexsi_ordering);
        this->add_item(item);
    }
    {
        Input_Item item("pexsi_row_ordering");
        item.annotation = "Row permutation strategy for factorization and "
                          "selected inversion, 0: NoRowPerm, 1: LargeDiag";
        item.category = "PEXSI";
        item.type = "Integer";
        item.description = "Row permutation strategy for factorization and selected inversion, 0: No row permutation, 1: Make the diagonal entry of the matrix larger than the off-diagonal entries.";
        item.default_value = "1";
        item.unit = "";
        item.availability = "";
        read_sync_int(input.pexsi_row_ordering);
        this->add_item(item);
    }
    {
        Input_Item item("pexsi_nproc");
        item.annotation = "Number of processors for parmetis";
        item.category = "PEXSI";
        item.type = "Integer";
        item.description = "Number of processors for PARMETIS. Only used if pexsi_ordering == 0.";
        item.default_value = "1";
        item.unit = "";
        item.availability = "";
        read_sync_int(input.pexsi_nproc);
        this->add_item(item);
    }
    {
        Input_Item item("pexsi_symm");
        item.annotation = "Matrix symmetry";
        item.category = "PEXSI";
        item.type = "Boolean";
        item.description = "Whether the matrix is symmetric.";
        item.default_value = "True";
        item.unit = "";
        item.availability = "";
        read_sync_bool(input.pexsi_symm);
        this->add_item(item);
    }
    {
        Input_Item item("pexsi_trans");
        item.annotation = "Whether to transpose";
        item.category = "PEXSI";
        item.type = "Boolean";
        item.description = "Whether to factorize the transpose of the matrix.";
        item.default_value = "False";
        item.unit = "";
        item.availability = "";
        read_sync_bool(input.pexsi_trans);
        this->add_item(item);
    }
    {
        Input_Item item("pexsi_method");
        item.annotation = "pole expansion method, 1: Cauchy Contour Integral, "
                          "2: Moussa optimized method";
        item.category = "PEXSI";
        item.type = "Integer";
        item.description = "The pole expansion method to be used. 1 for Cauchy Contour Integral method, 2 for Moussa optimized method.";
        item.default_value = "1";
        item.unit = "";
        item.availability = "";
        read_sync_int(input.pexsi_method);
        this->add_item(item);
    }
    {
        Input_Item item("pexsi_nproc_pole");
        item.annotation = "Number of processes used by each pole";
        item.category = "PEXSI";
        item.type = "Integer";
        item.description = "The point parallelizaion of PEXSI. Recommend two points parallelization.";
        item.default_value = "1";
        item.unit = "";
        item.availability = "";
        read_sync_int(input.pexsi_nproc_pole);
        this->add_item(item);
    }
    {
        Input_Item item("pexsi_temp");
        item.annotation = "Temperature, in the same unit as H";
        item.category = "PEXSI";
        item.type = "Real";
        item.description = "Temperature in Fermi-Dirac distribution, in Ry, should have the same effect as the smearing sigma when smearing method is set to Fermi-Dirac.";
        item.default_value = "0.015";
        item.unit = "";
        item.availability = "";
        read_sync_double(input.pexsi_temp);
        this->add_item(item);
    }
    {
        Input_Item item("pexsi_gap");
        item.annotation = "Spectral gap";
        item.category = "PEXSI";
        item.type = "Real";
        item.description = "Spectral gap, this can be set to be 0 in most cases.";
        item.default_value = "0";
        item.unit = "";
        item.availability = "";
        read_sync_double(input.pexsi_gap);
        this->add_item(item);
    }
    {
        Input_Item item("pexsi_delta_e");
        item.annotation = "An upper bound for the spectral radius of S^{-1} H";
        item.category = "PEXSI";
        item.type = "Real";
        item.description = "Upper bound for the spectral radius of S^{-1}H.";
        item.default_value = "20";
        item.unit = "";
        item.availability = "";
        read_sync_double(input.pexsi_delta_e);
        this->add_item(item);
    }
    {
        Input_Item item("pexsi_mu_lower");
        item.annotation = "Initial guess of lower bound for mu";
        item.category = "PEXSI";
        item.type = "Real";
        item.description = "Initial guess of lower bound for mu.";
        item.default_value = "-10";
        item.unit = "";
        item.availability = "";
        read_sync_double(input.pexsi_mu_lower);
        this->add_item(item);
    }
    {
        Input_Item item("pexsi_mu_upper");
        item.annotation = "Initial guess of upper bound for mu";
        item.category = "PEXSI";
        item.type = "Real";
        item.description = "Initial guess of upper bound for mu.";
        item.default_value = "10";
        item.unit = "";
        item.availability = "";
        read_sync_double(input.pexsi_mu_upper);
        this->add_item(item);
    }
    {
        Input_Item item("pexsi_mu");
        item.annotation = "Initial guess for mu (for the solver)";
        item.category = "PEXSI";
        item.type = "Real";
        item.description = "Initial guess for mu (for the solver).";
        item.default_value = "0";
        item.unit = "";
        item.availability = "";
        read_sync_double(input.pexsi_mu);
        this->add_item(item);
    }
    {
        Input_Item item("pexsi_mu_thr");
        item.annotation = "Stopping criterion in terms of the chemical "
                          "potential for the inertia counting procedure";
        item.category = "PEXSI";
        item.type = "Real";
        item.description = "Stopping criterion in terms of the chemical potential for the inertia counting procedure.";
        item.default_value = "0.05";
        item.unit = "";
        item.availability = "";
        read_sync_double(input.pexsi_mu_thr);
        this->add_item(item);
    }
    {
        Input_Item item("pexsi_mu_expand");
        item.annotation = "If the chemical potential is not in the initial "
                          "interval, the interval is expanded by "
                          "muInertiaExpansion";
        item.category = "PEXSI";
        item.type = "Real";
        item.description = "If the chemical potential is not in the initial interval, the interval is expanded by this value.";
        item.default_value = "0.3";
        item.unit = "";
        item.availability = "";
        read_sync_double(input.pexsi_mu_expand);
        this->add_item(item);
    }
    {
        Input_Item item("pexsi_mu_guard");
        item.annotation = "Safe guard criterion in terms of the chemical potential to "
                          "reinvoke the inertia counting procedure";
        item.category = "PEXSI";
        item.type = "Real";
        item.description = "Safe guard criterion in terms of the chemical potential to reinvoke the inertia counting procedure.";
        item.default_value = "0.2";
        item.unit = "";
        item.availability = "";
        read_sync_double(input.pexsi_mu_guard);
        this->add_item(item);
    }
    {
        Input_Item item("pexsi_elec_thr");
        item.annotation = "Stopping criterion of the PEXSI iteration in terms "
                          "of the number of electrons compared to "
                          "numElectronExact";
        item.category = "PEXSI";
        item.type = "Real";
        item.description = "Stopping criterion of the PEXSI iteration in terms of the number of electrons compared to numElectronExact.";
        item.default_value = "0.001";
        item.unit = "";
        item.availability = "";
        read_sync_double(input.pexsi_elec_thr);
        this->add_item(item);
    }
    {
        Input_Item item("pexsi_zero_thr");
        item.annotation = "if the absolute value of matrix element is less "
                          "than ZERO_Limit, it will be considered as 0";
        item.category = "PEXSI";
        item.type = "Real";
        item.description = "if the absolute value of CCS matrix element is less than this value, it will be considered as zero.";
        item.default_value = "1e-10";
        item.unit = "";
        item.availability = "";
        read_sync_double(input.pexsi_zero_thr);
        this->add_item(item);
    }

    // Only for Test
    {
        Input_Item item("out_alllog");
        item.annotation = "output information for each processor, when parallel";
        item.category = "Output information";
        item.type = "Boolean";
        item.description = "Whether to print information into individual logs from all ranks in an MPI run.\n* True: Information from each rank will be written into individual files named OUT.{calculation}_{suffix}/running_${calculation}.log.";
        item.default_value = "False";
        item.unit = "";
        item.availability = "";
        read_sync_bool(input.out_alllog);
        this->add_item(item);
    }
    {
        Input_Item item("nurse");
        item.annotation = "for coders";
        item.category = "Variables useful for debugging";
        item.type = "Integer";
        item.description = "Debugging flag for developers";
        item.default_value = "0";
        item.unit = "";
        item.availability = "";
        read_sync_int(input.nurse);
        this->add_item(item);
    }
    {
        Input_Item item("t_in_h");
        item.annotation = "calculate the kinetic energy or not";
        item.category = "Variables useful for debugging";
        item.type = "Boolean";
        item.description = R"(Specify whether to include kinetic term in obtaining the Hamiltonian matrix.
* 0: No.
* 1: Yes.)";
        item.default_value = "1";
        item.unit = "";
        item.availability = "";
        read_sync_bool(input.t_in_h);
        this->add_item(item);
    }
    {
        Input_Item item("vl_in_h");
        item.annotation = "calculate the local potential or not";
        item.category = "Variables useful for debugging";
        item.type = "Boolean";
        item.description = R"(Specify whether to include local pseudopotential term in obtaining the Hamiltonian matrix.
* 0: No.
* 1: Yes.)";
        item.default_value = "1";
        item.unit = "";
        item.availability = "";
        read_sync_bool(input.vl_in_h);
        this->add_item(item);
    }
    {
        Input_Item item("vnl_in_h");
        item.annotation = "calculate the nonlocal potential or not";
        item.category = "Variables useful for debugging";
        item.type = "Boolean";
        item.description = R"(Specify whether to include non-local pseudopotential term in obtaining the Hamiltonian matrix.
* 0: No.
* 1: Yes.)";
        item.default_value = "1";
        item.unit = "";
        item.availability = "";
        read_sync_bool(input.vnl_in_h);
        this->add_item(item);
    }
    {
        Input_Item item("vh_in_h");
        item.annotation = "calculate the hartree potential or not";
        item.category = "Variables useful for debugging";
        item.type = "Boolean";
        item.description = R"(Specify whether to include Hartree potential term in obtaining the Hamiltonian matrix.
* 0: No.
* 1: Yes.)";
        item.default_value = "1";
        item.unit = "";
        item.availability = "";
        read_sync_bool(input.vh_in_h);
        this->add_item(item);
    }
    {
        Input_Item item("vion_in_h");
        item.annotation = "calculate the local ionic potential or not";
        item.category = "Variables useful for debugging";
        item.type = "Boolean";
        item.description = R"(Specify whether to include local ionic potential term in obtaining the Hamiltonian matrix.
* 0: No.
* 1: Yes.)";
        item.default_value = "1";
        item.unit = "";
        item.availability = "";
        read_sync_bool(input.vion_in_h);
        this->add_item(item);
    }
    {
        Input_Item item("test_force");
        item.annotation = "test the force";
        item.category = "Variables useful for debugging";
        item.type = "Boolean";
        item.description = R"(Specify whether to output the detailed components in forces.
* 0: No.
* 1: Yes.)";
        item.default_value = "0";
        item.unit = "";
        item.availability = "";
        read_sync_bool(input.test_force);
        this->add_item(item);
    }
    {
        Input_Item item("test_stress");
        item.annotation = "test the stress";
        item.category = "Variables useful for debugging";
        item.type = "Boolean";
        item.description = R"(Specify whether to output the detailed components in stress.
* 0: No.
* 1: Yes.)";
        item.default_value = "0";
        item.unit = "";
        item.availability = "";
        read_sync_bool(input.test_stress);
        this->add_item(item);
    }
    {
        Input_Item item("test_skip_ewald");
        item.annotation = "whether to skip ewald";
        item.category = "Variables useful for debugging";
        item.type = "Boolean";
        item.description = R"(Specify whether to skip the calculation of the ewald energy.
* 0: No.
* 1: Yes.)";
        item.default_value = "0";
        item.unit = "";
        item.availability = "";
        read_sync_bool(input.test_skip_ewald);
        this->add_item(item);
    }
    {
        Input_Item item("ri_hartree_benchmark");
        item.annotation = "whether to use the RI approximation for the Hartree term in LR-TDDFT for benchmark (with FHI-aims/ABACUS read-in style)";
        item.category = "Linear Response TDDFT";
        item.type = "String";
        item.description = "Whether to use the RI approximation for the Hartree term in LR-TDDFT for benchmark (with FHI-aims/ABACUS read-in style)";
        item.default_value = "none";
        item.unit = "";
        item.availability = "";
        read_sync_string(input.ri_hartree_benchmark);
        this->add_item(item);
    }
    {
        Input_Item item("aims_nbasis");
        item.annotation = "the number of basis functions for each atom type used in FHI-aims (for benchmark)";
        item.category = "Linear Response TDDFT";
        item.type = "A number(ntype) of Integers";
        item.description = "Atomic basis set size for each atom type (with the same order as in STRU) in FHI-aims.";
        item.default_value = "{} (empty list, where ABACUS use its own basis set size)";
        item.unit = "";
        item.availability = "ri_hartree_benchmark = aims";
        item.read_value = [](const Input_Item& item, Parameter& para) {
            size_t count = item.get_size();
            for (int i = 0; i < count; i++)
            {
                para.input.aims_nbasis.push_back(std::stod(item.str_values[i]));
            }
            };
        sync_intvec(input.aims_nbasis, para.input.aims_nbasis.size(), 0);
        this->add_item(item);
    }

    // RDMFT, added by jghan, 2024-10-16
    {
        Input_Item item("rdmft");
        item.annotation = "whether to perform rdmft calculation, default is false";
        item.category = "Reduced Density Matrix Functional Theory";
        item.type = "Boolean";
        item.description = "Whether to perform rdmft calculation (reduced density matrix funcional theory)";
        item.default_value = "false";
        item.unit = "";
        item.availability = "";
        read_sync_bool(input.rdmft);
        this->add_item(item);
        item.check_value = [](const Input_Item& item, const Parameter& para) {
            if (para.input.rdmft && para.input.nspin == 4)
            {
                ModuleBase::WARNING_QUIT("ReadInput", "rdmft is not available for nspin = 4");
            }
        };
    }
    {
        Input_Item item("rdmft_power_alpha");
        item.annotation = "the alpha parameter of power-functional, g(occ_number) = occ_number^alpha"
                          " used in exx-type functionals such as muller and power";
        item.category = "Reduced Density Matrix Functional Theory";
        item.type = "Real";
        item.description = "The alpha parameter of power-functional(or other exx-type/hybrid functionals) which used in RDMFT, g(occ_number) = occ_number^alpha";
        item.default_value = "0.656";
        item.unit = "";
        item.availability = "";
        read_sync_double(input.rdmft_power_alpha);
        item.reset_value = [](const Input_Item& item, Parameter& para) {
            if( para.input.dft_functional == "hf" || para.input.dft_functional == "pbe0" )
            {
                para.input.rdmft_power_alpha = 1.0;
            }
            else if( para.input.dft_functional == "muller" )
            {
                para.input.rdmft_power_alpha = 0.5;
            }
        };
        item.check_value = [](const Input_Item& item, const Parameter& para) {
            if( (para.input.rdmft_power_alpha < 0) || (para.input.rdmft_power_alpha > 1) )
            {
                ModuleBase::WARNING_QUIT("ReadInput", "rdmft_power_alpha should be greater than 0.0 and less than 1.0");
            }
        };
        this->add_item(item);
    }

    // EXX PW by rhx0820, 2025-03-10
    {
        Input_Item item("exxace");
        item.annotation = "whether to perform ace calculation in exxpw";
        item.category = "Exact Exchange (PW)";
        item.type = "Boolean";
        item.description = R"(Whether to use the ACE method (https://doi.org/10.1021/acs.jctc.6b00092) to accelerate the calculation the Fock exchange matrix. Should be set to true most of the time.
* True: Use the ACE method to calculate the Fock exchange operator.
* False: Use the traditional method to calculate the Fock exchange operator.)";
        item.default_value = "True";
        item.unit = "";
        item.availability = "exx_separate_loop==True.";
        read_sync_bool(input.exxace);
        this->add_item(item);
    }
    {
        Input_Item item("exx_gamma_extrapolation");
        item.annotation = "whether to perform gamma extrapolation in exxpw";
        item.category = "Exact Exchange (PW)";
        item.type = "Boolean";
        item.description = "Whether to use the gamma point extrapolation method to calculate the Fock exchange operator. See https://doi.org/10.1103/PhysRevB.79.205114 for details. Should be set to true most of the time.";
        item.default_value = "True";
        item.unit = "";
        item.availability = "";
        read_sync_bool(input.exx_gamma_extrapolation);
        this->add_item(item);
    }
    {
        Input_Item item("ecutexx");
        item.annotation = "energy cutoff for exx calculation, Ry";
        item.category = "Exact Exchange (PW)";
        item.type = "Real";
        item.description = "The energy cutoff for EXX (Fock) exchange operator in plane wave basis calculations. Reducing ecutexx below ecutrho may significantly accelerate EXX computations. This speed improvement comes with a reduced numerical accuracy in the exchange energy calculation.";
        item.default_value = "same as ecutrho";
        item.unit = "Ry";
        item.availability = "";
        read_sync_double(input.ecutexx);
        item.check_value = [](const Input_Item& item, const Parameter& para) {
            if (para.input.ecutexx < 0)
            {
                ModuleBase::WARNING_QUIT("ReadInput", "ecutexx must >= 0");
            }
        };
        this->add_item(item);
    }

    {
        Input_Item item("exx_thr_type");
        item.annotation = "threshold type for exx outer loop, energy or density";
        item.category = "Exact Exchange (PW)";
        item.type = "String";
        item.description = R"(The type of threshold used to judge whether the outer loop has converged in the separate loop EXX calculation.
* energy: use the change of exact exchange energy to judge convergence.
* density: if the change of charge density difference between two successive outer loop iterations is seen as converged according to scf_thr, then the outer loop is seen as converged.)";
        item.default_value = "density";
        item.unit = "";
        item.availability = "";
        read_sync_string(input.exx_thr_type);
        item.check_value = [](const Input_Item& item, const Parameter& para) {
            std::string thr_type = para.input.exx_thr_type;
            std::transform(thr_type.begin(), thr_type.end(), thr_type.begin(), ::tolower);
            if (thr_type != "energy" && thr_type != "density")
            {
                ModuleBase::WARNING_QUIT("ReadInput", "exx_thr_type should be energy or density");
            }
        };
        this->add_item(item);
    }
    {
        Input_Item item("exx_ene_thr");
        item.annotation = "threshold for exx outer loop when exx_thr_type = energy";
        item.category = "Exact Exchange (PW)";
        item.type = "Real";
        item.description = "The threshold for the change of exact exchange energy to judge convergence of the outer loop in the separate loop EXX calculation.";
        item.default_value = "1e-5";
        item.unit = "Ry";
        item.availability = "exx_thr_type==energy";
        read_sync_double(input.exx_ene_thr);
        item.check_value = [](const Input_Item& item, const Parameter& para) {
            if (para.input.exx_ene_thr <= 0)
            {
                ModuleBase::WARNING_QUIT("ReadInput", "exx_ene_thr must > 0");
            }
        };
        this->add_item(item);
    }
    // DeltaP atomic polarization
    {
        Input_Item item("deltap_switch");
        item.annotation = "switch to enable DeltaP atomic polarization decomposition";
        item.category = "DeltaP";
        item.type = "Boolean";
        item.description = "Switch to enable DeltaP atomic polarization decomposition";
        item.default_value = "False";
        item.unit = "";
        item.availability = "";
        read_sync_bool(input.deltap_switch);
        this->add_item(item);
    }
    {
        Input_Item item("deltap_rm");
        item.annotation = "SMO radius for overlap computation (Bohr)";
        item.category = "DeltaP";
        item.type = "Real";
        item.description = "SMO radius for overlap computation (Bohr)";
        item.default_value = "3.0";
        item.unit = "Bohr";
        item.availability = "deltap_switch is true";
        read_sync_double(input.deltap_rm);
        this->add_item(item);
    }
    {
        Input_Item item("deltap_gdir");
        item.annotation = "polarization direction: 1=x, 2=y, 3=z";
        item.category = "DeltaP";
        item.type = "Integer";
        item.description = "Polarization direction: 1=x, 2=y, 3=z";
        item.default_value = "3";
        item.unit = "";
        item.availability = "deltap_switch is true";
        read_sync_int(input.deltap_gdir);
        item.check_value = [](const Input_Item& item, const Parameter& para) {
            if (para.input.deltap_gdir < 1 || para.input.deltap_gdir > 3)
            {
                ModuleBase::WARNING_QUIT("ReadInput", "deltap_gdir must be 1, 2, or 3");
            }
        };
        this->add_item(item);
    }
    {
        Input_Item item("deltap_dk_fd");
        item.annotation = "finite-difference delta-k for T0 validation";
        item.category = "DeltaP";
        item.type = "Real";
        item.description = "Finite-difference delta-k for Berry connection validation";
        item.default_value = "1.0e-6";
        item.unit = "";
        item.availability = "deltap_switch is true";
        read_sync_double(input.deltap_dk_fd);
        this->add_item(item);
    }
    {
        Input_Item item("deltap_gauge_mode");
        item.annotation = "gauge fixing mode for Berry connection continuity";
        item.category = "DeltaP";
        item.type = "String";
        item.description = "Gauge fixing mode: 'none' (default) or 'smo_anchored'";
        item.default_value = "none";
        item.unit = "";
        item.availability = "deltap_switch is true";
        read_sync_string(input.deltap_gauge_mode);
        item.check_value = [](const Input_Item& item, const Parameter& para) {
            if (para.input.deltap_gauge_mode != "none" && para.input.deltap_gauge_mode != "smo_anchored")
            {
                ModuleBase::WARNING_QUIT("ReadInput", "deltap_gauge_mode must be 'none' or 'smo_anchored'");
            }
        };
        this->add_item(item);
    }
    {
        Input_Item item("deltap_anchor_thr");
        item.annotation = "threshold for anchor SMO re-selection";
        item.category = "DeltaP";
        item.type = "Real";
        item.description = "Threshold for anchor SMO re-selection";
        item.default_value = "1.0e-8";
        item.unit = "";
        item.availability = "deltap_switch is true and deltap_gauge_mode is smo_anchored";
        read_sync_double(input.deltap_anchor_thr);
        this->add_item(item);
    }
    {
        Input_Item item("deltap_method");
        item.annotation = "P^I computation method";
        item.category = "DeltaP";
        item.type = "String";
        item.description = "Method for atomic polarization: 'berry_connection' (Berry phase integral) or 'wannier' (SMO-projected Wannier via SVD)";
        item.default_value = "berry_connection";
        item.unit = "";
        item.availability = "deltap_switch is true";
        read_sync_string(input.deltap_method);
        item.check_value = [](const Input_Item& item, const Parameter& para) {
            if (para.input.deltap_method != "berry_connection" && para.input.deltap_method != "wannier")
            {
                ModuleBase::WARNING_QUIT("ReadInput", "deltap_method must be 'berry_connection' or 'wannier'");
            }
        };
        this->add_item(item);
    }
    {
        Input_Item item("deltap_corr");
        item.annotation = "enable DeltaP Hamiltonian correction for constrained DFT";
        item.category = "DeltaP";
        item.type = "Boolean";
        item.description = "Enable SCF constraint: H^lambda = -sum_I lambda_I * tau^I_alpha * P^I.  CAUTION: constraint forces are approximate (H_HK contribution missing); relax/MD with deltap_corr is experimental.";
        item.default_value = "False";
        item.unit = "";
        item.availability = "deltap_switch is true";
        read_sync_bool(input.deltap_corr);
        this->add_item(item);
    }
    {
        Input_Item item("deltap_lambda_step");
        item.annotation = "Lagrange multiplier update step size";
        item.category = "DeltaP";
        item.type = "Real";
        item.description = "Step size for lambda gradient descent: lambda += step * (gamma - target)";
        item.default_value = "0.5";
        item.unit = "";
        item.availability = "deltap_corr is true";
        read_sync_double(input.deltap_lambda_step);
        this->add_item(item);
    }
    {
        Input_Item item("deltap_target_file");
        item.annotation = "file with per-atom target Berry phase for SCF constraint";
        item.category = "DeltaP";
        item.type = "String";
        item.description = "File with per-atom target Berry phase gamma^I (one value per line, nat lines)";
        item.default_value = "";
        item.unit = "";
        item.availability = "deltap_corr is true";
        read_sync_string(input.deltap_target_file);
        this->add_item(item);
    }
    {
        Input_Item item("deltap_lambda_init");
        item.annotation = "initial lambda for all atoms (testing)";
        item.category = "DeltaP";
        item.type = "Real";
        item.description = "Initial Lagrange multiplier value for all atoms (for lambda sweep tests)";
        item.default_value = "0.0";
        item.unit = "";
        item.availability = "deltap_corr is true";
        read_sync_double(input.deltap_lambda_init);
        this->add_item(item);
    }
    {
        Input_Item item("deltap_lambda_init_file");
        item.annotation = "file with per-atom initial lambda";
        item.category = "DeltaP";
        item.type = "String";
        item.description = "File with per-atom initial Lagrange multiplier (one value per line, nat lines; overrides deltap_lambda_init)";
        item.default_value = "";
        item.unit = "";
        item.availability = "deltap_corr is true";
        read_sync_string(input.deltap_lambda_init_file);
        this->add_item(item);
    }
    {
        Input_Item item("deltap_lambda_mixing");
        item.annotation = "damping factor for lambda update";
        item.category = "DeltaP";
        item.type = "Real";
        item.description = "Lambda mixing factor: lambda_new = beta * lambda_from_BFGS + (1-beta) * lambda_old. 1 = full step (default), 0 = frozen, 0.5 = half-damped.";
        item.default_value = "1.0";
        item.unit = "";
        item.availability = "deltap_corr is true";
        read_sync_double(input.deltap_lambda_mixing);
        this->add_item(item);
    }
    {
        Input_Item item("deltap_inner_nmax");
        item.annotation = "max inner lambda optimization iterations (0=two-phase)";
        item.category = "DeltaP";
        item.type = "Integer";
        item.description = "Max inner lambda optimization steps. 0 = two-phase threshold mode (lambda updated once at Phase 2, then frozen).";
        item.default_value = "0";
        item.unit = "";
        item.availability = "deltap_corr is true";
        read_sync_int(input.deltap_inner_nmax);
        this->add_item(item);
    }
    {
        Input_Item item("deltap_inner_thr");
        item.annotation = "drho threshold for inner loop activation";
        item.category = "DeltaP";
        item.type = "Real";
        item.description = "Charge density error threshold below which the inner lambda optimization loop activates. Analogous to sc_scf_thr in DeltaSpin.";
        item.default_value = "1.0e-4";
        item.unit = "";
        item.availability = "deltap_corr is true";
        read_sync_double(input.deltap_inner_thr);
        this->add_item(item);
    }
    {
        Input_Item item("deltap_conv_thr");
        item.annotation = "|gamma-target| convergence threshold";
        item.category = "DeltaP";
        item.type = "Real";
        item.description = "Inner loop convergence threshold: stops when max|gamma_I - target_I| < deltap_conv_thr.";
        item.default_value = "1.0e-3";
        item.unit = "";
        item.availability = "deltap_corr is true";
        read_sync_double(input.deltap_conv_thr);
        this->add_item(item);
    }
    {
        Input_Item item("deltap_constraint_mode");
        item.annotation = "constraint mode: per-atom or total sum";
        item.category = "DeltaP";
        item.type = "String";
        item.description = "per_atom: constrain each atom's gamma individually. total: constrain the sum Sigma_i gamma_I to a single target.";
        item.default_value = "per_atom";
        item.unit = "";
        item.availability = "deltap_corr is true";
        read_sync_string(input.deltap_constraint_mode);
        this->add_item(item);
    }
    {
        Input_Item item("deltap_constraint_matrix");
        item.annotation = "path to linear constraint matrix file";
        item.category = "DeltaP";
        item.type = "String";
        item.description = "File defining constraint matrix C and targets t: C*gamma = t. Overrides deltap_constraint_mode when set.";
        item.default_value = "";
        item.unit = "";
        item.availability = "deltap_corr is true";
        read_sync_string(input.deltap_constraint_matrix);
        this->add_item(item);
    }
    {
        Input_Item item("deltap_observable");
        item.annotation = "SCF constraint variable: operator or gamma";
        item.category = "DeltaP";
        item.type = "String";
        item.description = "operator (default, Route A+): constrain the per-atom operator observable Gamma_I = Gamma_I^HR + Gamma_I^HK via a proxy target t_Gamma. gamma: legacy Wilson-loop Berry phase constraint (gamma_I vs t_I).";
        item.default_value = "operator";
        item.unit = "";
        item.availability = "deltap_corr is true";
        read_sync_string(input.deltap_observable);
        item.check_value = [](const Input_Item& item, const Parameter& para) {
            if (para.input.deltap_observable != "operator"
                && para.input.deltap_observable != "gamma")
            {
                ModuleBase::WARNING_QUIT("ReadInput",
                    "deltap_observable must be 'operator' or 'gamma'");
            }
        };
        this->add_item(item);
    }
    {
        Input_Item item("deltap_drive");
        item.annotation = "Route A+ lambda-driving signal: proxy or gamma";
        item.category = "DeltaP";
        item.type = "String";
        item.description = "Route A+ operator-mode lambda-driving signal. proxy (default): the lambda residual drives Gamma against the t_Gamma proxy target (calibrated by the outer-loop secant). gamma: the lambda residual drives the reported branch-continuous gamma directly against t_gamma — the t_Gamma/secant translation layer is retired (T-4'). The escon accounting escon = -lambda*Gamma and the force identity E' = E_KS(psi*) are properties of the accounting, not of the driving signal, so gamma-drive preserves the O(lambda) leakage structure. Legacy gamma mode (deltap_observable=gamma) is locked to gamma.";
        item.default_value = "proxy";
        item.unit = "";
        item.availability = "deltap_corr is true";
        read_sync_string(input.deltap_drive);
        item.check_value = [](const Input_Item& item, const Parameter& para) {
            if (para.input.deltap_drive != "proxy" && para.input.deltap_drive != "gamma")
            {
                ModuleBase::WARNING_QUIT("ReadInput",
                    "deltap_drive must be 'proxy' or 'gamma'");
            }
        };
        this->add_item(item);
    }
    {
        Input_Item item("deltap_operator_mode");
        item.annotation = "Route A+ constraint operator: proxy, hk, or ow";
        item.category = "DeltaP";
        item.type = "String";
        item.description = "Route A+ operator-mode constraint operator (T-6', EFC L3.1). proxy (default): the on-site projector is weighted by the geometric proxy tau_alpha(I) (H_HR = lambda*tau*P_hat, the historical Route A+ operator). hk (F-2b, 2026-08-13): H_HR is OFF; the constraint is the discrete Berry-connection term H_HK = lambda * sym[(i/2) S_dk C_R C_L^dagger] only (the HK-only field mode; escon = -lambda*Gamma^HK keeps E' = E_KS(psi*) exact). F-2b verdict: energy channel OK (|lambda|<=0.007 Ry window), force channel NOT a true field force (matched-mu deviation ~26% at |lambda|=0.01, lever ratio 17.7x; relax needs force-level EFC). F-8 (2026-08-17): hk-mode stress implemented (serial; H_HK stress, V-H7/Maxwell-verified); ow: the exact weight-channel operator O_w = theta_n * P_hat with band-resolved Wilson phase theta_n (the SMO projector P_hat weighted per band); H_HR is replaced by H_ow = sum_n theta_n * (P_lambda*C) * C^dagger at every k of the constraint string. The O_w operator is the functional derivative of the gamma weight channel, so the lambda-to-gamma coupling (dgamma/dlambda) is no longer diluted by the tau proxy (V-H3' acceptance: dgamma/dlambda >= 3 rad/Ry, gamma-hold FD residual < 0.02 eV/A). EXPERIMENTAL: hk/ow modes are research switches (hk stress serial-only, ow stress undefined — MPI/ow + cal_stress rejected by WARNING_QUIT); legacy gamma mode (deltap_observable=gamma) ignores this switch (zero regression).";
        item.default_value = "proxy";
        item.unit = "";
        item.availability = "deltap_corr is true";
        read_sync_string(input.deltap_operator_mode);
        item.check_value = [](const Input_Item& item, const Parameter& para) {
            if (para.input.deltap_operator_mode != "proxy"
                && para.input.deltap_operator_mode != "hk"
                && para.input.deltap_operator_mode != "ow")
            {
                ModuleBase::WARNING_QUIT("ReadInput",
                    "deltap_operator_mode must be 'proxy', 'hk', or 'ow'");
            }
        };
        this->add_item(item);
    }
    {
        Input_Item item("deltap_secant");
        item.annotation = "outer-loop t_Gamma secant: on or off";
        item.category = "DeltaP";
        item.type = "String";
        item.description = "on (default): update the proxy target t_Gamma via the outer-loop secant so the measured gamma converges to t_gamma. off: freeze t_Gamma (used for T3 disp+- legs, which only re-converge lambda against a frozen t_Gamma).";
        item.default_value = "on";
        item.unit = "";
        item.availability = "deltap_corr is true";
        read_sync_string(input.deltap_secant);
        item.check_value = [](const Input_Item& item, const Parameter& para) {
            if (para.input.deltap_secant != "on" && para.input.deltap_secant != "off")
            {
                ModuleBase::WARNING_QUIT("ReadInput",
                    "deltap_secant must be 'on' or 'off'");
            }
        };
        this->add_item(item);
    }
    {
        Input_Item item("deltap_proxy_target_file");
        item.annotation = "file with per-atom proxy targets t_Gamma";
        item.category = "DeltaP";
        item.type = "String";
        item.description = "File with per-atom proxy target t_Gamma (one value per line, nat lines). Overrides the t_Gamma = t_gamma first-round init; used to freeze the secant-calibrated t_Gamma across geometries (T3).";
        item.default_value = "";
        item.unit = "";
        item.availability = "deltap_corr is true";
        read_sync_string(input.deltap_proxy_target_file);
        this->add_item(item);
    }
    {
        Input_Item item("deltap_outer_nmax");
        item.annotation = "fixed-geometry outer-loop secant steps (scf)";
        item.category = "DeltaP";
        item.type = "Integer";
        item.description = "Max fixed-geometry outer-loop secant steps for single-point (scf) runs. 0 (default): legacy single-fire secant at SCF convergence. >0: the first SCF is a free lambda=0 run measuring the natural (Gamma,gamma); after each secant t_Gamma update the SCF loop re-runs until |gamma-t_gamma| <= deltap_outer_thr or the step budget is exhausted.";
        item.default_value = "0";
        item.unit = "";
        item.availability = "deltap_corr is true";
        read_sync_int(input.deltap_outer_nmax);
        this->add_item(item);
    }
    {
        Input_Item item("deltap_outer_thr");
        item.annotation = "outer-loop |gamma-t_gamma| convergence (rad)";
        item.category = "DeltaP";
        item.type = "Double";
        item.description = "Fixed-geometry outer-loop convergence threshold on |gamma-t_gamma|_inf (rad). Default 1e-2.";
        item.default_value = "1e-2";
        item.unit = "";
        item.availability = "deltap_corr is true";
        read_sync_double(input.deltap_outer_thr);
        this->add_item(item);
    }
    {
        Input_Item item("deltap_branch_anchor");
        item.annotation = "gamma branch anchor: continuity or target";
        item.category = "DeltaP";
        item.type = "String";
        item.description = "Branch anchor for the reported per-atom gamma. continuity (default, Route A+ operator mode): gamma is anchored to the previous measurement (branch.dat / W_prev_) so it is branch-continuous; the target only initializes the branch when no reference exists. target: the target-aware selection (legacy gamma mode; locked to target when deltap_observable is gamma, zero regression).";
        item.default_value = "continuity";
        item.unit = "";
        item.availability = "deltap_corr is true";
        read_sync_string(input.deltap_branch_anchor);
        item.check_value = [](const Input_Item& item, const Parameter& para) {
            if (para.input.deltap_branch_anchor != "continuity"
                && para.input.deltap_branch_anchor != "target")
            {
                ModuleBase::WARNING_QUIT("ReadInput",
                    "deltap_branch_anchor must be 'continuity' or 'target'");
            }
        };
        this->add_item(item);
    }
    {
        Input_Item item("deltap_inner_scheme");
        item.annotation = "inner-loop lambda update: cg or jacobi";
        item.category = "DeltaP";
        item.type = "String";
        item.description = "Inner-loop lambda update scheme. cg (default): scalar-alpha Fletcher-Reeves conjugate gradient — the historical single line-search, one alpha for all atoms. jacobi (T-7', 2026-08-13): per-component secant (diagonal Jacobian) — each atom gets its own secant step alpha_opt[i] = alpha_trial[i]·(-r_i·dr_i)/dr_i^2, so opposite-sign per-atom residual components no longer contaminate each other's step (single-alpha sign flips broke the ow gamma-drive inner loop, T3' a2; and the proxy 0.98-target secant, T-2). Both drive modes (proxy/gamma) benefit. Constraint-matrix mode stays on the scalar-CG path (coupled components).";
        item.default_value = "cg";
        item.unit = "";
        item.availability = "deltap_corr is true";
        read_sync_string(input.deltap_inner_scheme);
        item.check_value = [](const Input_Item& item, const Parameter& para) {
            if (para.input.deltap_inner_scheme != "cg"
                && para.input.deltap_inner_scheme != "jacobi")
            {
                ModuleBase::WARNING_QUIT("ReadInput",
                    "deltap_inner_scheme must be 'cg' or 'jacobi'");
            }
        };
        this->add_item(item);
    }
    // real-space weight constraint (phase 1: PW charge constraints)
    {
        Input_Item item("constraint");
        item.annotation = "enable real-space weight charge constraint";
        item.category = "Constraint";
        item.type = "Boolean";
        item.description = "Switch to enable the real-space weight constraint framework (phase 1: PW basis + Becke weights, charge channel). When true, a constraint target file must be provided via constraint_target_file.";
        item.default_value = "False";
        item.unit = "";
        item.availability = "basis_type is pw";
        read_sync_bool(input.constraint);
        this->add_item(item);
    }
    {
        Input_Item item("constraint_type");
        item.annotation = "constraint type";
        item.category = "Constraint";
        item.type = "String";
        item.description = "Type of the constraint observable. Phase 1 supports only charge.";
        item.default_value = "charge";
        item.unit = "";
        item.availability = "constraint is true";
        read_sync_string(input.constraint_type);
        this->add_item(item);
    }
    {
        Input_Item item("constraint_weight_type");
        item.annotation = "partition weight recipe";
        item.category = "Constraint";
        item.type = "String";
        item.description = "Weight recipe for the real-space partition: becke (heteronuclear size-adjusted Becke) or hirshfeld (periodic promolecule-density ratio with a C2 window and an explicit remainder channel).";
        item.default_value = "becke";
        item.unit = "";
        item.availability = "constraint is true";
        read_sync_string(input.constraint_weight_type);
        this->add_item(item);
    }
    {
        Input_Item item("constraint_target_file");
        item.annotation = "constraint target JSON file";
        item.category = "Constraint";
        item.type = "String";
        item.description = "JSON file with per-fragment charge targets, e.g. {\"targets\": [0.1, -0.1], \"atoms\": [[0], [1]]}. With constraint_target_mode=delta the values are charge shifts in e; with absolute they are target charges in e.";
        item.default_value = "";
        item.unit = "";
        item.availability = "constraint is true";
        read_sync_string(input.constraint_target_file);
        this->add_item(item);
    }
    {
        Input_Item item("constraint_target_mode");
        item.annotation = "target semantics: delta or absolute";
        item.category = "Constraint";
        item.type = "String";
        item.description = "delta (default): targets are shifts from the reference charges; absolute: targets are absolute charges (different calibration scale, prints an explicit warning).";
        item.default_value = "delta";
        item.unit = "";
        item.availability = "constraint is true";
        read_sync_string(input.constraint_target_mode);
        this->add_item(item);
    }
    {
        Input_Item item("constraint_mu_max");
        item.annotation = "cap on the Lagrange multiplier magnitude";
        item.category = "Constraint";
        item.type = "Real";
        item.description = "Hard cap on |mu| in Ry for the outer constraint loop; a component pinned at the cap with a flat residual plateau fuses the run as unreachable.";
        item.default_value = "5.0";
        item.unit = "Ry";
        item.availability = "constraint is true";
        read_sync_double(input.constraint_mu_max);
        this->add_item(item);
    }
    {
        Input_Item item("constraint_thr");
        item.annotation = "constraint convergence threshold";
        item.category = "Constraint";
        item.type = "Real";
        item.description = "Per-constraint convergence threshold in e for the outer loop (|Q_alpha - target_alpha| < constraint_thr).";
        item.default_value = "1.0e-4";
        item.unit = "e";
        item.availability = "constraint is true";
        read_sync_double(input.constraint_thr);
        this->add_item(item);
    }
    {
        Input_Item item("constraint_step_max");
        item.annotation = "cap on the per-step multiplier update";
        item.category = "Constraint";
        item.type = "Real";
        item.description = "Cap on |dmu| per outer step, per constraint (Ry). Lower it when a single large step tears the SCF out of the reference branch (soft/stiff correlated channels: one 0.05 Ry step at dQ/dmu ~ 24 e/Ry moves Q by more than 1 e).";
        item.default_value = "0.05";
        item.unit = "Ry";
        item.availability = "constraint is true";
        read_sync_double(input.constraint_step_max);
        this->add_item(item);
    }
    {
        Input_Item item("constraint_step_probe");
        item.annotation = "first-step multiplier cap (history-free step)";
        item.category = "Constraint";
        item.type = "Real";
        item.description = "Cap on |dmu| for the FIRST step of each constraint only, before any secant slope has been measured (Ry). The first step otherwise falls back to the conservative kappa_min slope and therefore always sits at the full step_max cap, which is the classic branch-flip overshoot; set this small so the secant gets a local slope first, then let step_max govern. 0 (default) keeps the legacy behaviour (probe = step_max).";
        item.default_value = "0.0";
        item.unit = "Ry";
        item.availability = "constraint is true";
        read_sync_double(input.constraint_step_probe);
        this->add_item(item);
    }
    {
        Input_Item item("constraint_kappa_min");
        item.annotation = "smallest kept |dQ/dmu| (secant guard)";
        item.category = "Constraint";
        item.type = "Real";
        item.description = "Lower bound on the measured secant response |dQ/dmu| used by the multiplier update (e/Ry). The default 0.3 assumes a soft channel; a stiff channel (|dQ/dmu| < 0.3) is then over-corrected in the conservative direction and the outer loop crawls (one step_max-sized move per SCF). Lower this so the real slope drives the Newton/secant jump (e.g. 0.02 for MBIS LiCl dQ/dmu ~ 0.036).";
        item.default_value = "0.3";
        item.unit = "e/Ry";
        item.availability = "constraint is true";
        read_sync_double(input.constraint_kappa_min);
        this->add_item(item);
    }
    {
        Input_Item item("constraint_branch_tol");
        item.annotation = "energy branch-guard tolerance (-1 = auto, 0 = off)";
        item.category = "Constraint";
        item.type = "Real";
        item.description = "Online branch guard tolerance in Ry. -1 (default) = auto: any spin constraint (non-fixed) selects 1e-3 Ry, charge and all-fixed lists select 0. An explicit 0 disables the guard. When > 0, at every converged SCF the constrained total energy E_tot = E_KS + sum_a mu_a(Q_a - t_a) is compared with the reference (mu = 0) energy E_ref of the same run; if E_tot drops more than this tolerance BELOW E_ref, the run is fused as BRANCH_FLIP (the SCF left the reference electronic branch, so the targets are not validated) instead of silently reporting CONVERGED. Only catches downward branch flips (a flipped state lying above E_ref is not detected). Recommended setting: a few times the SCF energy noise but far below the expected constraint energy rise 0.5*|delta|*|mu*| (FeO II-1: 0.044 eV at delta = 0.1 uB -> use ~1e-3 Ry).";
        item.default_value = "-1.0";
        item.unit = "Ry";
        item.availability = "constraint is true";
        read_sync_double(input.constraint_branch_tol);
        this->add_item(item);
    }
    {
        Input_Item item("constraint_trust_region");
        item.annotation = "adaptive trust-region outer steps (C2)";
        item.category = "Constraint";
        item.type = "Boolean";
        item.description = "Enable the C2 trust-region outer solver. Each proposed step is scored by rho = actual / predicted residual reduction: rho > 0.5 doubles the radius (cap 1 Ry), rho < 0.1 halves it and rolls the step back. With multiple constraints the component secant is upgraded to a Broyden rank-one Jacobian so charge/spin coupling is handled. Off (default) keeps the legacy component-secant path bit-identical; constraint_step_max is then the initial trust radius.";
        item.default_value = "False";
        item.unit = "";
        item.availability = "constraint is true";
        read_sync_bool(input.constraint_trust_region);
        this->add_item(item);
    }
    {
        Input_Item item("constraint_progressive_scf");
        item.annotation = "relax drho during the outer probe, tighten for the final step (C3)";
        item.category = "Constraint";
        item.type = "Boolean";
        item.description = "Enable C3 progressive SCF tightening. During the outer probe (CONSTRAINED phase, outer schedule, not fixed and not the warm-start probe) the drho convergence gate is relaxed to max(1e-5, 100*scf_thr), because the secant only needs relative Q accuracy. Once max|Q-target| < 10*constraint_thr the multiplier is frozen and the SCF is rerun at the strict scf_thr. Off (default) keeps the historical per-iteration gate. INNER/fixed/REFERENCE/warm-probe iterations always use the strict scf_thr.";
        item.default_value = "False";
        item.unit = "";
        item.availability = "constraint is true";
        read_sync_bool(input.constraint_progressive_scf);
        this->add_item(item);
    }
    {
        Input_Item item("constraint_mag_anchor");
        item.annotation = "roll back a step that jumps the total magnetization (E1)";
        item.category = "Constraint";
        item.type = "Boolean";
        item.description = "Enable E1 magnetic branch anchoring (nspin=2 only, requires constraint_trust_region). The total magnetization is recorded at each geometry's reference (or warm-start first converged) point; if a later constrained SCF moves it by more than constraint_mag_tol, the pending multiplier step is rejected through the trust region and re-walked with a smaller radius. Off (default) leaves the magnetic state unguarded.";
        item.default_value = "False";
        item.unit = "";
        item.availability = "constraint is true";
        read_sync_bool(input.constraint_mag_anchor);
        this->add_item(item);
    }
    {
        Input_Item item("constraint_mag_tol");
        item.annotation = "allowed total-magnetization jump for E1 (mu_B)";
        item.category = "Constraint";
        item.type = "Real";
        item.description = "E1 magnetic-anchor tolerance in mu_B: a constrained SCF whose |TMAG - TMAG_ref| exceeds this value triggers a trust-region rollback. Default 0.5. Ignored when constraint_mag_anchor=false.";
        item.default_value = "0.5";
        item.unit = "mu_B";
        item.availability = "constraint is true";
        read_sync_double(input.constraint_mag_tol);
        this->add_item(item);
    }
    {
        Input_Item item("constraint_mu_schedule");
        item.annotation = "mu update schedule: outer or inner";
        item.category = "Constraint";
        item.type = "String";
        item.description = "Where the Lagrange multiplier is updated. outer (default): the SCF runs to full convergence and one M4 secant step is taken per converged SCF (bit-identical to the pre-dual-iteration behaviour). inner (DeltaSpin lambda_loop lineage): inside the SCF, once drho drops below constraint_inner_thr the observable is read and mu is updated during the iteration, the charge-mixing history is reset (mix_reset), and the SCF continues; convergence additionally requires the target to still hold after the density has settled (settle check).";
        item.default_value = "outer";
        item.unit = "";
        item.availability = "constraint is true";
        read_sync_string(input.constraint_mu_schedule);
        this->add_item(item);
    }
    {
        Input_Item item("constraint_dassp_diag");
        item.annotation = "report DASSP Gram conditioning in the constraint audit";
        item.category = "Constraint";
        item.type = "Boolean";
        item.description = "Opt-in, observation-only DASSP diagnostics. When true, the constraint audit line additionally reports condM (condition number of the real-space constraint Gram M_ab=int w_a w_b), rank (controllable directions at constraint_dassp_rcond), dropRes (the part of the target residual that the fragment overlap makes uncontrollable) and muGauge (the multiplier with its partition-of-unity common shift removed). It never changes mu, the energies or the convergence decision; false (default) keeps the legacy output byte-identical.";
        item.default_value = "False";
        item.unit = "";
        item.availability = "constraint is true";
        read_sync_bool(input.constraint_dassp_diag);
        this->add_item(item);
    }
    {
        Input_Item item("constraint_dassp_rcond");
        item.annotation = "rank-revealing cut for the DASSP diagnostic";
        item.category = "Constraint";
        item.type = "Real";
        item.description = "Relative singular-value cut for the DASSP diagnostic's rank-revealing Gram solve. Directions with |lambda| < rcond*max|lambda| are treated as uncontrollable (dropped from rank, their residual reported in dropRes). Only used when constraint_dassp_diag=true. Default 1e-6; a real-MBIS run typically shows condM of a few, far below any meaningful cut.";
        item.default_value = "1.0e-6";
        item.unit = "";
        item.availability = "constraint_dassp_diag is true";
        read_sync_double(input.constraint_dassp_rcond);
        this->add_item(item);
    }
    {
        Input_Item item("constraint_inner_thr");
        item.annotation = "drho gate for the INNER mu schedule";
        item.category = "Constraint";
        item.type = "Real";
        item.description = "Density-residual gate for the INNER schedule: mu is only updated on SCF iterations whose drho is below this value (the observable on a still-drifting density is mixing noise, not Q(mu)). Default 1e-3. Ignored when constraint_mu_schedule=outer.";
        item.default_value = "1.0e-3";
        item.unit = "";
        item.availability = "constraint is true";
        read_sync_double(input.constraint_inner_thr);
        this->add_item(item);
    }
    {
        Input_Item item("constraint_inner_nmax");
        item.annotation = "max INNER mu updates before falling back to OUTER";
        item.category = "Constraint";
        item.type = "Integer";
        item.description = "Safety budget for the INNER schedule: the maximum number of in-SCF mu updates in one run. When exhausted the loop logs a loud warning and falls back to the OUTER schedule for the remainder (never spins forever). Raise it for scans that need many outer steps (a run needing N outer steps also needs about N inner updates). Ignored when constraint_mu_schedule=outer.";
        item.default_value = "20";
        item.unit = "";
        item.availability = "constraint is true";
        read_sync_int(input.constraint_inner_nmax);
        this->add_item(item);
    }
    {
        Input_Item item("constraint_warm_start");
        item.annotation = "warm start the constraint multiplier across ionic steps";
        item.category = "Constraint";
        item.type = "Boolean";
        item.description = "MD/relax only. true (default): the first ionic step runs the full free reference SCF, later steps rebuild the geometry but keep mu, the secant slope and the CONSTRAINED phase (one outer update per step instead of a fresh reference). false: every ionic step restarts from the free reference. Single-point calculation=scf is unaffected.";
        item.default_value = "True";
        item.unit = "";
        item.availability = "constraint is true";
        read_sync_bool(input.constraint_warm_start);
        this->add_item(item);
    }
    {
        Input_Item item("constraint_alm_k");
        item.annotation = "ALM penalty gain k (Ry/e); 0 = auto";
        item.category = "Constraint";
        item.type = "Real";
        item.description = "Augmented-Lagrangian penalty gain. 0 (default): auto-set per component to k*|chi| = 7.5 with chi the measured density response dQ/dmu (cold: one probe SCF; warm: carried secant slope). >0: explicit global k for every component, clamped to [0.1, 100] with a warning. Only used when constraint_mu_schedule=alm.";
        item.default_value = "0.0";
        item.unit = "Ry/e";
        item.availability = "constraint_mu_schedule is alm";
        read_sync_double(input.constraint_alm_k);
        this->add_item(item);
    }
    {
        Input_Item item("constraint_trust_carry_jacobian");
        item.annotation = "carry the Broyden Jacobian across ionic steps";
        item.category = "Constraint";
        item.type = "Boolean";
        item.description = "trust_region only. false (default): each warm-started geometry resets the Jacobian to the diagonal carried slope (legacy). true: the full Broyden Jacobian (including fragment couplings) is carried across ionic steps; the trust-region rho score rejects and relearns a stale model.";
        item.default_value = "False";
        item.unit = "";
        item.availability = "constraint_trust_region is true";
        read_sync_bool(input.constraint_trust_carry_jacobian);
        this->add_item(item);
    }
    {
        Input_Item item("constraint_budget_freeze");
        item.annotation = "freeze mu instead of starting a doomed final update";
        item.category = "Constraint";
        item.type = "Boolean";
        item.description = "true (default): when the remaining SCF budget (scf_nmax) cannot cover another mu-update rebuild (estimated from the previous rebuild cost) and the residual is already below 10*constraint_thr, the outer loop freezes mu at the current converged SCF and reports RUNNING (budget) with a usable converged frame instead of exhausting scf_nmax on a doomed update.";
        item.default_value = "True";
        item.unit = "";
        item.availability = "constraint is true";
        read_sync_bool(input.constraint_budget_freeze);
        this->add_item(item);
    }
    {
        Input_Item item("constraint_warm_start_running");
        item.annotation = "allow warm start from near-converged RUNNING frames";
        item.category = "Constraint";
        item.type = "Boolean";
        item.description = "true (default): an ionic frame that ended RUNNING with max residual < 10*constraint_thr (budget-limited, not physics-limited) may warm-start the next frame (mu/J carried, rebind at the first convergence) instead of forcing an expensive cold reference restart.";
        item.default_value = "True";
        item.unit = "";
        item.availability = "constraint_warm_start is true";
        read_sync_bool(input.constraint_warm_start_running);
        this->add_item(item);
    }
    {
        Input_Item item("constraint_dipole_report");
        item.annotation = "report the molecular / saw-frame dipole alongside the fragment charges";
        item.category = "Constraint";
        item.type = "Boolean";
        item.description = "When true, the final constraint report adds a dipole block: the molecular-frame dipole p (e*Bohr and Debye), the dipole-derived charge transfer q_dip (e), and (frame=saw) the potential drop deltaV = 4*pi*p_saw/A (V). Pure observation; the constraint dynamics is unchanged. Default false keeps the historical output byte-identical.";
        item.default_value = "False";
        item.unit = "";
        item.availability = "constraint is true";
        read_sync_bool(input.constraint_dipole_report);
        this->add_item(item);
    }
    {
        Input_Item item("constraint_dipole_frame");
        item.annotation = "dipole frame: molecular or saw";
        item.category = "Constraint";
        item.type = "String";
        item.description = "molecular (default): p = sum Z*R - int rho*r dr about the ionic charge center (origin-independent for neutral cells). saw: saw-function-referenced p_z for periodic slabs (the decay plane must sit in a low-density region; deltaV is reported). Only read when constraint_dipole_report is true.";
        item.default_value = "molecular";
        item.unit = "";
        item.availability = "constraint_dipole_report is true";
        read_sync_string(input.constraint_dipole_frame);
        this->add_item(item);
    }
    {
        Input_Item item("constraint_dipole_saw_pos_max");
        item.annotation = "saw maximum position (fractional z)";
        item.category = "Constraint";
        item.type = "Real";
        item.description = "Fractional z of the saw maximum; the decay (jump) plane occupies [pos_max, pos_max+pos_dec] and must lie in a low-density region. -1 (default) auto-places it at the lowest plane-averaged density plane, resolved on the first SCF iteration of each geometry.";
        item.default_value = "-1.0";
        item.unit = "";
        item.availability = "constraint_dipole_frame is saw";
        read_sync_double(input.constraint_dipole_saw_pos_max);
        this->add_item(item);
    }
    {
        Input_Item item("constraint_dipole_saw_pos_dec");
        item.annotation = "saw decay width (fractional z)";
        item.category = "Constraint";
        item.type = "Real";
        item.description = "Fractional width of the saw decay region; must be in (0, 0.5].";
        item.default_value = "0.1";
        item.unit = "";
        item.availability = "constraint_dipole_frame is saw";
        read_sync_double(input.constraint_dipole_saw_pos_dec);
        this->add_item(item);
    }
    {
        Input_Item item("constraint_alloc_switch");
        item.annotation = "enable the LCAO unified-allocation constraint";
        item.category = "Constraint";
        item.type = "Boolean";
        item.description = "When true, constrain the selected NAO target-space moments with the unified allocation operator A_i = Q_i + Q_c W_i Q_c. The ALM observable is the full allocation trace n_i = Tr[(D_up+D_dn)K_i] for charge constraints and m_i = Tr[(D_up-D_dn)K_i] for spin constraints; n_T/m_T remain read-only diagnostics. Requires gamma-only collinear LCAO. The target shell is selected by constraint_alloc_target_l; constraint targets use the usual delta/absolute semantics and the existing outer/ALM schedules.";
        item.default_value = "False";
        item.unit = "";
        item.availability = "constraint is true and basis_type = lcao";
        read_sync_bool(input.constraint_alloc_switch);
        this->add_item(item);
    }
    {
        Input_Item item("constraint_mbis_images");
        item.annotation = "MBIS: periodic image layers for the pro-density sum";
        item.category = "Constraint";
        item.type = "Integer";
        item.description = "Number of periodic cell image layers summed in the MBIS pro-density (0 = direct atoms only). Needed for small/conventional cells whose atoms sit on the cell boundary (e.g. bcc). Note the image lattice is the input cell lattice; the module also auto-detects lattice translations (e.g. the bcc body-centre) so equivalent atoms stay equivalent.";
        item.default_value = "0";
        item.unit = "";
        item.availability = "constraint_weight_type = mbis";
        read_sync_int(input.constraint_mbis_images);
        this->add_item(item);
    }
    {
        Input_Item item("constraint_mbis_cutoff");
        item.annotation = "MBIS: radial cutoff (Bohr) for the pro-density sum";
        item.category = "Constraint";
        item.type = "Real";
        item.description = "Radial cutoff (Bohr) applied to every periodic image in the MBIS Slater pro-density. The default 10 Bohr keeps the iteration tractable; charged or diffuse systems whose density extends into the vacuum may need a larger value so the MBIS partition still covers (nearly) the whole cell. Runs are warned when the sum of observed charges differs from nelec.";
        item.default_value = "10.0";
        item.unit = "Bohr";
        item.availability = "constraint_weight_type = mbis";
        read_sync_double(input.constraint_mbis_cutoff);
        this->add_item(item);
    }
    {
        Input_Item item("constraint_mbis_tol");
        item.annotation = "MBIS: fixed-point population tolerance";
        item.category = "Constraint";
        item.type = "Real";
        item.description = "Convergence tolerance on the per-atom MBIS populations in the Picard fixed point. The default 1e-8 is conservative; 1e-6 is usually enough for constraint targets at the 1e-3 level and saves iterations.";
        item.default_value = "1e-8";
        item.unit = "";
        item.availability = "constraint_weight_type = mbis";
        read_sync_double(input.constraint_mbis_tol);
        this->add_item(item);
    }
    {
        Input_Item item("constraint_mbis_max_iter");
        item.annotation = "MBIS: fixed-point iteration cap";
        item.category = "Constraint";
        item.type = "Integer";
        item.description = "Maximum Picard iterations for the MBIS fixed point. Warm starts typically converge in 10-50; the default 200 is a safety cap.";
        item.default_value = "200";
        item.unit = "";
        item.availability = "constraint_weight_type = mbis";
        read_sync_int(input.constraint_mbis_max_iter);
        this->add_item(item);
    }
    {
        Input_Item item("constraint_mbis_defer_reference");
        item.annotation = "MBIS: build weights only on the converged reference density";
        item.category = "Constraint";
        item.type = "Boolean";
        item.description = "When true (default), the MBIS weights are not rebuilt on every reference-phase SCF iteration; they are built once when the reference SCF converges, which is the density that defines the reference charge. This removes O(SCF steps) MBIS builds. Set false to reproduce the historical per-iteration rebuild.";
        item.default_value = "True";
        item.unit = "";
        item.availability = "constraint_weight_type = mbis";
        read_sync_bool(input.constraint_mbis_defer_reference);
        this->add_item(item);
    }
    {
        Input_Item item("constraint_mbis_atom_dipole");
        item.annotation = "MBIS: report per-atom basin dipoles (p_A, D_A)";
        item.category = "Constraint";
        item.type = "Boolean";
        item.description = "When true, the final constraint report adds a per-atom MBIS basin dipole block: N_A, q_A, p_A = int w_A rho (r-R_A), D_A = q_A R_A - p_A, and the partition identity residual. Pure observation; the constraint dynamics and charges are unchanged. Default false keeps the historical output byte-identical.";
        item.default_value = "False";
        item.unit = "";
        item.availability = "constraint_weight_type = mbis";
        read_sync_bool(input.constraint_mbis_atom_dipole);
        this->add_item(item);
    }
    {
        Input_Item item("constraint_start_constrained");
        item.annotation = "start directly in the constrained phase with an initial mu";
        item.category = "Constraint";
        item.type = "Boolean";
        item.description = "When true, skip the free mu=0 reference SCF and enter the constrained phase from the first SCF using the per-constraint `initial_mu` (target file) as the starting multiplier. Requires constraint_target_mode=absolute and constraint_branch_tol=0. This avoids the charge sloshing of a free stretched/dissociating system; the outer loop still adjusts mu to the absolute target.";
        item.default_value = "False";
        item.unit = "";
        item.availability = "constraint is true and constraint_target_mode = absolute";
        read_sync_bool(input.constraint_start_constrained);
        this->add_item(item);
    }
    {
        Input_Item item("constraint_alloc_report");
        item.annotation = "print the LCAO unified-allocation target/complement audit";
        item.category = "Constraint";
        item.type = "Boolean";
        item.description = "When true, after each SCF frame print the read-only ALLOC block: the selected NAO target orbitals (constraint_alloc_target_l), n_T/m_T, the complementary n_c/m_c, and the sum-rule audit. Requires a gamma-only collinear LCAO density matrix; periodic multi-k and non-collinear runs are reported as skipped. Pure observation; default false keeps the historical output byte-identical.";
        item.default_value = "False";
        item.unit = "";
        item.availability = "constraint is true";
        read_sync_bool(input.constraint_alloc_report);
        this->add_item(item);
    }
    {
        Input_Item item("constraint_alloc_target_l");
        item.annotation = "angular momentum of the LCAO allocation target orbitals";
        item.category = "Constraint";
        item.type = "Integer";
        item.description = "NAO angular momentum selected as the unified-allocation target set on every atom that carries such a shell (default 2 = d orbitals). The actual selected atom:orbital list is printed next to the ALLOC result.";
        item.default_value = "2";
        item.unit = "";
        item.availability = "constraint_alloc_report or constraint_alloc_switch is true";
        read_sync_int(input.constraint_alloc_target_l);
        this->add_item(item);
    }
    {
        Input_Item item("constraint_alloc_subspace_rotation");
        item.annotation = "PW allocation: rotate psi in the occupied subspace after a mu move";
        item.category = "Constraint";
        item.type = "Boolean";
        item.description = "When true, a change of the PW allocation multiplier triggers one fixed-density diagonalization of the current nbands x nbands subspace before the next SCF eigensolve (the DeltaSpin lineage). The rotated psi is written back with updated eigenvalues, occupations and density, so the new multiplier is absorbed without restarting Davidson from the old state. This costs one batched hPsi per k-point, not a full SCF re-convergence; default false keeps the historical outer-only behaviour.";
        item.default_value = "False";
        item.unit = "";
        item.availability = "constraint is true and basis_type = pw";
        read_sync_bool(input.constraint_alloc_subspace_rotation);
        this->add_item(item);
    }
    {
        Input_Item item("constraint_alloc_subspace_iterations");
        item.annotation = "PW allocation: fixed-density mu iterations per rotation";
        item.category = "Constraint";
        item.type = "Integer";
        item.description = "Maximum number of (subspace rotation, allocation observable, multiplier update) cycles executed at fixed density after a PW allocation mu move. 1 is the single warm-start rotation; 2-8 emulate the DeltaSpin inner lambda loop and can remove several full SCF restarts. The loop stops early when the residual reaches constraint_thr. Ignored when constraint_alloc_subspace_rotation is false.";
        item.default_value = "1";
        item.unit = "";
        item.availability = "constraint is true and basis_type = pw";
        read_sync_int(input.constraint_alloc_subspace_iterations);
        this->add_item(item);
    }
    {
        Input_Item item("constraint_alloc_fold_potential");
        item.annotation = "PW allocation: fuse the local constraint potential into Veff";
        item.category = "Constraint";
        item.type = "Boolean";
        item.description = "When true (default), the PW allocation local potential sum_i mu_i w_i is added to the effective potential inside the existing Veff plane-wave transform. The allocation operator then adds only the target-projector correction terms, eliminating one reciprocal-to-real-to-reciprocal transform per band. Fe2 A/B: identical iterations/ETOT, per-hPsi 7.00 -> 3.93 ms (1.78x), wall 16 -> 13 s; LiCl charge A/B identical q/ETOT. It has no effect when the allocation operator is inactive or the weight and Veff grids differ; set false to keep the pre-2026-10-29 split-transform path.";
        item.default_value = "True";
        item.unit = "";
        item.availability = "constraint is true and basis_type = pw";
        read_sync_bool(input.constraint_alloc_fold_potential);
        this->add_item(item);
    }
    {
        Input_Item item("constraint_alloc_complement_ramp");
        item.annotation = "PW allocation: complement-channel homotopy lambda";
        item.category = "Constraint";
        item.type = "Real";
        item.description = "Homotopy weight of the complement channel: A_i(lambda) = Q_i + lambda * Q_c W_i Q_c, and q = q_T + lambda q_c. 1.0 (default) is the full allocation; 0.0 constrains only the orthogonalized target-shell projector (DeltaSpin-like, small q_c makes the later lambda->1 correction gentle); intermediate values interpolate. The observable and the injected potential use the same lambda.";
        item.default_value = "1.0";
        item.unit = "";
        item.availability = "constraint_alloc_switch is true";
        read_sync_double(input.constraint_alloc_complement_ramp);
        this->add_item(item);
    }
    {
        Input_Item item("constraint_alloc_fd_jacobian");
        item.annotation = "PW allocation: finite-difference full-space Jacobian seed";
        item.category = "Constraint";
        item.type = "Boolean";
        item.description = "When true, the first constrained step is replaced by one SCF probe per constraint component at mu = +h e_i (h = constraint_alloc_fd_step, Ry).  The probes build the full-space Jacobian dQ/dmu (which includes the density response, unlike the frozen-density J0), then one Newton step starts the constrained phase.  Costs n_c extra SCF convergences; intended for small n_c. Default false.";
        item.default_value = "False";
        item.unit = "";
        item.availability = "constraint_alloc_switch is true";
        read_sync_bool(input.constraint_alloc_fd_jacobian);
        this->add_item(item);
    }
    {
        Input_Item item("constraint_alloc_fd_step");
        item.annotation = "PW allocation: FD Jacobian probe step in Ry";
        item.category = "Constraint";
        item.type = "Real";
        item.description = "Multiplier perturbation used by constraint_alloc_fd_jacobian probes (mu = +h e_i, Ry). Small enough to stay on the reference branch, large enough to beat the SCF noise.";
        item.default_value = "0.005";
        item.unit = "Ry";
        item.availability = "constraint_alloc_fd_jacobian is true";
        read_sync_double(input.constraint_alloc_fd_step);
        this->add_item(item);
    }
    {
        Input_Item item("constraint_alloc_exact_subspace");
        item.annotation = "PW allocation: solve mu in the exact A_i band subspace";
        item.category = "Constraint";
        item.type = "Boolean";
        item.description = "Experimental PW diagnostic. When true, the allocation warm start builds H_sub, S_sub, and <psi_m|A_i|psi_n> once for the current density, then updates mu by subspace diagonalization without rebuilding the Hamiltonian. The fixed-density observable omits the density response, so on Fe2 this path does not reproduce DeltaSpin-like outer convergence and can stall or abort with more than one inner trial. Requires constraint_alloc_subspace_rotation; default False keeps the production one-step rotation path.";
        item.default_value = "False";
        item.unit = "";
        item.availability = "constraint is true, basis_type = pw, and constraint_alloc_switch is true";
        read_sync_bool(input.constraint_alloc_exact_subspace);
        this->add_item(item);
    }
    {
        Input_Item item("constraint_alloc_full_residual_accept");
        item.annotation = "PW allocation: fixed-density predictor, full-space acceptance";
        item.category = "Constraint";
        item.type = "Boolean";
        item.description = "Experimental PW allocation safeguard. When true, the exact-subspace fast path evaluates the frozen-density observable only as a diagnostic predictor and never commits it to the outer MuSolver or to the Hamiltonian trial. The committed outer multiplier is kept for the stage-2 full-space solve, and only the full-space Q from iter_finish updates trust/Broyden history and convergence. This prevents the fixed-density Q from polluting the outer model; it is a correctness baseline, not a speedup. Requires constraint_alloc_subspace_rotation and is most useful with constraint_alloc_exact_subspace; default false keeps the previous diagnostic path.";
        item.default_value = "False";
        item.unit = "";
        item.availability = "constraint is true, basis_type = pw, and constraint_alloc_switch is true";
        read_sync_bool(input.constraint_alloc_full_residual_accept);
        this->add_item(item);
    }
    {
        Input_Item item("constraint_alloc_jacobian_probe");
        item.annotation = "PW allocation: finite-difference J0 vs outer Jacobian diagnostic";
        item.category = "Constraint";
        item.type = "Boolean";
        item.description = "Diagnostic only. When true (with constraint_alloc_exact_subspace), the exact-subspace path perturbs each multiplier by +/-h at the current density, measures the frozen-density observable, and prints J0 = dQ_sub/dmu next to the outer Broyden Jacobian built from full-space Q. The relative Frobenius difference is written to the running log. It does not change the multiplier, the trial, or the observable used by the outer solver. Default false.";
        item.default_value = "False";
        item.unit = "";
        item.availability = "constraint is true, basis_type = pw, and constraint_alloc_exact_subspace is true";
        read_sync_bool(input.constraint_alloc_jacobian_probe);
        this->add_item(item);
    }
    {
        Input_Item item("deltap_branch_write");
        item.annotation = "persist deltap_branch.dat: true or false";
        item.category = "DeltaP";
        item.type = "Bool";
        item.description = "true (default): save the converged branch state to deltap_branch.dat at SCF convergence so the next run anchors to it. false: keep the existing deltap_branch.dat reference untouched (T-9' guard) — required for multi-geometry / finite-difference runs, where every geometry must anchor to the SAME calibrated reference. Silent overwrites of this state file broke A/B comparability twice (07-30, T4a).";
        item.default_value = "true";
        item.unit = "";
        item.availability = "deltap_corr is true";
        read_sync_bool(input.deltap_branch_write);
        this->add_item(item);
    }
}
} // namespace ModuleIO
