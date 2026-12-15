#include "charge_mixing.h"

#include "source_io/module_parameter/parameter.h"
#include "source_base/module_mixing/broyden_mixing.h"
#include "source_base/module_mixing/pulay_mixing.h"
#include "source_base/parallel_common.h"
#include "source_base/timer.h"
#include "source_hamilt/module_xc/xc_functional.h"

Charge_Mixing::Charge_Mixing()
{
    this->mixing = nullptr;
    this->mixing_highf = nullptr;
}

Charge_Mixing::~Charge_Mixing()
{
    if(this->mixing != nullptr)
	{
		delete this->mixing;
		this->mixing = nullptr;
	}

	if(this->mixing_tau_obj != nullptr)
	{
		delete this->mixing_tau_obj;
		this->mixing_tau_obj = nullptr;
	}

	if(this->mixing_highf != nullptr)
	{
		delete this->mixing_highf;
        this->mixing_highf = nullptr;
	}
}

void Charge_Mixing::set_mixing(const std::string& mixing_mode_in,
                               const double& mixing_beta_in,
                               const int& mixing_ndim_in,
                               const double& mixing_gg0_in,
                               const bool& mixing_tau_in,
                               const double& mixing_beta_mag_in,
                               const double& mixing_gg0_mag_in,
                               const double& mixing_gg0_min_in,
                               const double& mixing_angle_in,
                               const bool& mixing_dmr_in,
                               double& omega_in,
                               double& tpiba_in)
{
    // get private mixing parameters
    this->mixing_mode = mixing_mode_in;
    this->mixing_beta = mixing_beta_in;
    this->mixing_beta_mag = mixing_beta_mag_in;
    this->mixing_ndim = mixing_ndim_in;
    this->mixing_gg0 = mixing_gg0_in;
    this->mixing_tau = mixing_tau_in;
    this->mixing_gg0_mag = mixing_gg0_mag_in;
    this->mixing_gg0_min = mixing_gg0_min_in;
    this->mixing_angle = mixing_angle_in;
    this->mixing_dmr = mixing_dmr_in;
    this->omega = &omega_in;
    this->tpiba = &tpiba_in;

    // Branch: single-precision noncollinear meta-GGA.
    // The float32 wavefunctions introduce noise into rho/tau; with the usual
    // 0.2/0.4 Broyden betas this can drive the nspin=4 SCF into the wrong
    // nonmagnetic basin. r2SCAN-L tolerates 0.1, while plain SCAN needs 0.05
    // in the same Fe2 test. Keep double precision and PBE paths unchanged;
    // the user can still choose a smaller beta explicitly.
    const bool single_precision_nspin4_meta
        = (PARAM.inp.precision == "single")
          && (PARAM.inp.nspin == 4)
          && (XC_Functional::get_func_type() == 3);
    if (single_precision_nspin4_meta)
    {
        const bool is_r2scanl = (PARAM.inp.dft_functional.find("R2SCANL") != std::string::npos)
                             || (PARAM.inp.dft_functional.find("r2scanl") != std::string::npos);
        const double beta_cap = is_r2scanl ? 0.1 : 0.05;
        this->mixing_beta = std::min(this->mixing_beta, beta_cap);
        this->mixing_beta_mag = std::min(this->mixing_beta_mag, beta_cap);
        GlobalV::ofs_running << " single-precision nspin=4 meta-GGA: capping"
                             << " mixing_beta=" << this->mixing_beta
                             << ", mixing_beta_mag=" << this->mixing_beta_mag << std::endl;
        const std::string fragile_warning =
            "\n WARNING: single-precision noncollinear meta-GGA SCF is numerically fragile.\n"
            "   float32 noise in rho/tau/Laplacian is amplified by large k-point counts and\n"
            "   too-low ecutwfc, and can cause SCF stagnation or magnetization collapse.\n"
            "   Prefer precision double and a well-converged ecutwfc.\n";
        GlobalV::ofs_warning << fragile_warning;
        GlobalV::ofs_running << fragile_warning;
    }

    // Adaptive damping is enabled by default for noncollinear spin (nspin=4).
    // The smooth residual-ratio controller is the default; legacy hard halving
    // and the optional per-channel controller remain selectable by env var.
    this->adaptive_damping = (PARAM.inp.nspin == 4);
    this->adaptive_base_beta = this->mixing_beta;
    this->adaptive_base_beta_mag = this->mixing_beta_mag;
    this->adaptive_base_beta_tau = this->mixing_beta;
    this->adaptive_beta_scale = 1.0;
    this->adaptive_beta_tau_scale = 1.0;
    this->adaptive_prev_residual = -1.0;
    this->adaptive_prev_dkin = -1.0;
    this->adaptive_good_steps = 0;
    this->adaptive_tau_good_steps = 0;
    if (this->adaptive_damping)
    {
        GlobalV::ofs_running << " adaptive damping enabled for nspin=4"
                             << " (default scheme: smooth, override: ABACUS_ADAPT_SCHEME)"
                             << std::endl;
    }

    // check the paramters
    if (this->mixing_beta > 1.0 || this->mixing_beta < 0.0)
    {
        ModuleBase::WARNING_QUIT("Charge_Mixing", "You'd better set mixing_beta to [0.0, 1.0]!");
    }
    // Branch: magnetic (collinear or noncollinear) calculations.
    // mixing_beta_mag multiplies the magnetic residual in the mixer
    // (out = in + mixing_beta_mag * sres). Setting it to zero freezes the
    // magnetization channel while the magnetic residual still enters the
    // shared Broyden fit, which corrupts the whole update. On Fe2 we measured
    // the resulting collapse: AMAG 2.0 -> 0.7 -> 0, DRHO 0.1 -> 30 -> 50,
    // DKIN -> 0, and (with harsher settings) "Can't find even an electron!".
    // Negative values were rejected before; now reject zero as well, because
    // it is never a valid choice for a magnetic calculation.
    if (PARAM.inp.nspin >= 2 && this->mixing_beta_mag <= 0.0)
    {
        ModuleBase::WARNING_QUIT(
            "Charge_Mixing",
            "mixing_beta_mag must be > 0 for a magnetic calculation (nspin>=2).\n"
            "    Setting mixing_beta_mag = 0 freezes the magnetization channel: the\n"
            "    magnetic density is never updated while it still enters the Broyden\n"
            "    fit, so the charge density can collapse and ABACUS aborts with\n"
            "    'Can't find even an electron!'. Use a positive value instead, e.g.\n"
            "    mixing_beta_mag = 0.1-0.2 (default: 4*mixing_beta, capped at 1.6).");
    }
    // Noncollinear meta-GGA is much more sensitive to the magnetic mixing than
    // collinear GGA. A2 evidence shows that the magnetization channel should
    // NOT get the charge-style Kerker filter; with a small beta_mag and
    // adaptive damping this is the fast path.
    if (PARAM.inp.nspin == 4
        && (XC_Functional::get_func_type() == 3 || XC_Functional::get_func_type() == 5)
        && (this->mixing_beta_mag > 0.5 || PARAM.inp.mixing_gg0_mag > 0.1))
    {
        const std::string warning =
            "\n WARNING: noncollinear meta-GGA SCF detected.\n"
            "   Recommended magnetic mixing: mixing_beta_mag ~ 0.1-0.2,\n"
            "   mixing_gg0_mag = 0 (no charge-style Kerker on |m|),\n"
            "   mixing_ndim >= 16, mixing_tau 1.\n"
            "   Applying magnetic Kerker (gg0_mag > 0.1) is the slow path.\n";
        GlobalV::ofs_warning << warning;
        std::cout << warning;
    }

    if (!(this->mixing_mode == "plain" || this->mixing_mode == "broyden" || this->mixing_mode == "pulay"))
    {
        ModuleBase::WARNING_QUIT("Charge_Mixing", "This Mixing mode is not implemended yet,coming soon.");
    }

    // print into running.log
    //GlobalV::ofs_running << "\n\n";
    GlobalV::ofs_running << "\n";
    GlobalV::ofs_running << " >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>"
           ">>>>" << std::endl;
    GlobalV::ofs_running << " |                                                                 "
           "   |" << std::endl;
    GlobalV::ofs_running << " | Setup charge mixing parameters                                  "
           "   |" << std::endl;
    GlobalV::ofs_running << " |                                                                 "
           "   |" << std::endl;
    GlobalV::ofs_running << " <<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<"
           "<<<<" << std::endl;
    GlobalV::ofs_running << "\n";


    ModuleBase::GlobalFunc::OUT(GlobalV::ofs_running, "mixing_type", this->mixing_mode);
    ModuleBase::GlobalFunc::OUT(GlobalV::ofs_running, "mixing_beta", this->mixing_beta);
    ModuleBase::GlobalFunc::OUT(GlobalV::ofs_running, "mixing_gg0", this->mixing_gg0);
    ModuleBase::GlobalFunc::OUT(GlobalV::ofs_running, "mixing_gg0_min", PARAM.inp.mixing_gg0_min);

    if (PARAM.inp.nspin==2 || PARAM.inp.nspin==4)
    {
        ModuleBase::GlobalFunc::OUT(GlobalV::ofs_running, "mixing_beta_mag", this->mixing_beta_mag);
        ModuleBase::GlobalFunc::OUT(GlobalV::ofs_running, "mixing_gg0_mag", PARAM.inp.mixing_gg0_mag);
    }
    if (PARAM.inp.mixing_angle > 0)
    {
        ModuleBase::GlobalFunc::OUT(GlobalV::ofs_running, "mixing_angle", PARAM.inp.mixing_angle);
    }

    ModuleBase::GlobalFunc::OUT(GlobalV::ofs_running, "mixing_ndim", this->mixing_ndim);

    return;
}

void Charge_Mixing::adapt_mixing(const double residual, const double dkin)
{
    if (!this->adaptive_damping || residual <= 0.0)
    {
        return;
    }

    const char* scheme_env = std::getenv("ABACUS_ADAPT_SCHEME");
    const std::string scheme = (scheme_env == nullptr) ? "smooth" : scheme_env;
    const bool smooth_scheme = (scheme == "smooth" || scheme == "channel");
    const bool channel_scheme = (scheme == "channel");

    auto set_charge_betas = [&](const double scale) {
        this->mixing_beta = this->adaptive_base_beta * scale;
        this->mixing_beta_mag = this->adaptive_base_beta_mag * scale;
    };

    if (this->adaptive_prev_residual > 0.0)
    {
        const double ratio = residual / this->adaptive_prev_residual;

        if (smooth_scheme)
        {
            // Continuous ratio controller: reduce/increase smoothly instead of
            // the binary halving used by the legacy path.
            if (ratio > 1.0)
            {
                const double factor = std::max(0.5, std::min(0.95, std::sqrt(1.0 / ratio)));
                this->adaptive_beta_scale = std::max(0.25, this->adaptive_beta_scale * factor);
                set_charge_betas(this->adaptive_beta_scale);
                this->adaptive_good_steps = 0;
            }
            else if (ratio < 0.8)
            {
                const double factor = std::min(1.1, std::pow(0.8 / ratio, 0.25));
                this->adaptive_beta_scale = std::min(1.0, this->adaptive_beta_scale * factor);
                set_charge_betas(this->adaptive_beta_scale);
            }
        }
        else
        {
            // Legacy A/B path: residual grows by >50% -> halve the betas.
            if (ratio > 1.5)
            {
                this->adaptive_beta_scale = std::max(0.25, 0.5 * this->adaptive_beta_scale);
                set_charge_betas(this->adaptive_beta_scale);
                this->adaptive_good_steps = 0;
                GlobalV::ofs_running << " WARNING: SCF residual increased from "
                                     << this->adaptive_prev_residual << " to " << residual
                                     << "; adaptive damping reduces mixing_beta to " << this->mixing_beta
                                     << " and mixing_beta_mag to " << this->mixing_beta_mag << std::endl;
            }
            else if (ratio < 0.7)
            {
                ++this->adaptive_good_steps;
                if (this->adaptive_good_steps >= 2 && this->adaptive_beta_scale < 1.0)
                {
                    this->adaptive_beta_scale = std::min(1.0, 1.1 * this->adaptive_beta_scale);
                    set_charge_betas(this->adaptive_beta_scale);
                    this->adaptive_good_steps = 0;
                    GlobalV::ofs_running << " adaptive damping increases mixing_beta to "
                                         << this->mixing_beta << " and mixing_beta_mag to "
                                         << this->mixing_beta_mag << std::endl;
                }
            }
            else
            {
                this->adaptive_good_steps = 0;
            }
        }
    }
    else if (smooth_scheme)
    {
        // First step: no history yet.
    }
    this->adaptive_prev_residual = residual;

    if (channel_scheme && this->mixing_tau && this->mixing_tau_obj != nullptr && dkin > 0.0)
    {
        // The tau residual has a different scale from DRHO. Give it an
        // independent scale and update the independent tau mixer directly.
        if (this->adaptive_prev_dkin > 0.0)
        {
            const double ratio = dkin / this->adaptive_prev_dkin;
            if (ratio > 1.5)
            {
                this->adaptive_beta_tau_scale = std::max(0.25, 0.5 * this->adaptive_beta_tau_scale);
                this->mixing_tau_obj->mixing_beta = this->adaptive_base_beta_tau * this->adaptive_beta_tau_scale;
                this->adaptive_tau_good_steps = 0;
                GlobalV::ofs_running << " adaptive tau damping reduces mixing_beta_tau to "
                                     << this->mixing_tau_obj->mixing_beta << std::endl;
            }
            else if (ratio < 0.7)
            {
                ++this->adaptive_tau_good_steps;
                if (this->adaptive_tau_good_steps >= 2 && this->adaptive_beta_tau_scale < 1.0)
                {
                    this->adaptive_beta_tau_scale = std::min(1.0, 1.1 * this->adaptive_beta_tau_scale);
                    this->mixing_tau_obj->mixing_beta = this->adaptive_base_beta_tau * this->adaptive_beta_tau_scale;
                    this->adaptive_tau_good_steps = 0;
                }
            }
            else
            {
                this->adaptive_tau_good_steps = 0;
            }
        }
        this->adaptive_prev_dkin = dkin;
    }
}

void Charge_Mixing::init_mixing()
{
    // this init should be called at the 1-st iteration of each scf loop

    ModuleBase::TITLE("Charge_Mixing", "init_mixing");
    ModuleBase::timer::start("Charge_Mixing", "init_mixing");

    // (re)construct mixing object
    if (this->mixing_mode == "broyden")
    {
        delete this->mixing;
        this->mixing = new Base_Mixing::Broyden_Mixing(this->mixing_ndim, this->mixing_beta);
    }
    else if (this->mixing_mode == "plain")
    {
        delete this->mixing;
        this->mixing = new Base_Mixing::Plain_Mixing(this->mixing_beta);
    }
    else if (this->mixing_mode == "pulay")
    {
        delete this->mixing;
        this->mixing = new Base_Mixing::Pulay_Mixing(this->mixing_ndim, this->mixing_beta);
    }
    else
    {
        ModuleBase::WARNING_QUIT("Charge_Mixing", "This Mixing mode is not implemended yet,coming soon.");
    }

    // Tau is mixed with its own Broyden/DIIS history. Sharing the rho
    // coefficients would force the kinetic-density residual through a
    // preconditioner/least-squares fit built for the charge channel.
    if ((XC_Functional::get_ked_flag()) && mixing_tau)
    {
        delete this->mixing_tau_obj;
        if (this->mixing_mode == "broyden")
        {
            this->mixing_tau_obj = new Base_Mixing::Broyden_Mixing(this->mixing_ndim, this->mixing_beta);
        }
        else if (this->mixing_mode == "pulay")
        {
            this->mixing_tau_obj = new Base_Mixing::Pulay_Mixing(this->mixing_ndim, this->mixing_beta);
        }
        else
        {
            this->mixing_tau_obj = new Base_Mixing::Plain_Mixing(this->mixing_beta);
        }
    }

    if ( PARAM.globalv.double_grid)
    {
        // ONLY smooth part of charge density is mixed by specific mixing method
        // The high_frequency part is mixed by plain mixing method.
        delete this->mixing_highf;
        this->mixing_highf = new Base_Mixing::Plain_Mixing(this->mixing_beta);
    }

    // allocate memory for mixing data, if exists, free it first and then allocate new memory
    // initailize rho_mdata
    if (PARAM.inp.scf_thr_type == 1)
    {  
        if (PARAM.inp.nspin == 4 && PARAM.inp.mixing_angle > 0 )
        {
            this->mixing->init_mixing_data(this->rho_mdata,
                                        this->rhopw->npw * 2,
                                        sizeof(std::complex<double>));
        }
        else
        {
            this->mixing->init_mixing_data(this->rho_mdata,
                                        this->rhopw->npw * PARAM.inp.nspin,
                                        sizeof(std::complex<double>));
        }
    }
    else
    {
        if (PARAM.inp.nspin == 4 && PARAM.inp.mixing_angle > 0 )
        {
            this->mixing->init_mixing_data(this->rho_mdata, this->rhopw->nrxx * 2, sizeof(double));
        }
        else
        {
            this->mixing->init_mixing_data(this->rho_mdata, this->rhopw->nrxx * PARAM.inp.nspin, sizeof(double));
        }
    }
    
    // initailize tau_mdata with its own mixer
    if ((XC_Functional::get_ked_flag()) && mixing_tau && this->mixing_tau_obj != nullptr)
    {
        if (PARAM.inp.scf_thr_type == 1)
        {
            this->mixing_tau_obj->init_mixing_data(this->tau_mdata,
                                                   this->rhopw->npw * PARAM.inp.nspin,
                                                   sizeof(std::complex<double>));
        }
        else
        {
            this->mixing_tau_obj->init_mixing_data(this->tau_mdata,
                                                   this->rhopw->nrxx * PARAM.inp.nspin,
                                                   sizeof(double));
        }
    }

    ModuleBase::timer::end("Charge_Mixing", "init_mixing");

    return;
}

void Charge_Mixing::set_rhopw(ModulePW::PW_Basis* rhopw_in, ModulePW::PW_Basis* rhodpw_in)
{
    this->rhopw = rhopw_in;
    this->rhodpw = rhodpw_in;
}

void Charge_Mixing::mix_reset()
{
    this->mixing->reset();
    this->rho_mdata.reset();
    // initailize tau_mdata
    if ((XC_Functional::get_ked_flag()) && mixing_tau)
    {
        this->tau_mdata.reset();
        if (this->mixing_tau_obj != nullptr)
        {
            this->mixing_tau_obj->reset();
        }
    }
}

void Charge_Mixing::damp_after_reject()
{
    const double floor_beta = 0.01;
    this->mixing_beta = std::max(floor_beta, 0.5 * this->mixing_beta);
    this->mixing_beta_mag = std::max(floor_beta, 0.5 * this->mixing_beta_mag);
    this->adaptive_base_beta = std::max(floor_beta, 0.5 * this->adaptive_base_beta);
    this->adaptive_base_beta_mag = std::max(floor_beta, 0.5 * this->adaptive_base_beta_mag);
    this->adaptive_beta_scale = 1.0;
    this->adaptive_base_beta_tau = std::max(floor_beta, 0.5 * this->adaptive_base_beta_tau);
    this->adaptive_beta_tau_scale = 1.0;
    if (this->mixing_tau_obj != nullptr)
    {
        this->mixing_tau_obj->mixing_beta = std::max(floor_beta, 0.5 * this->mixing_tau_obj->mixing_beta);
    }
}

bool Charge_Mixing::handle_mixed_density(Charge* chr)
{
    double mixed_sum = 0.0;
    double mixed_min = 0.0;
    if (chr->check_mixed_density(mixed_sum, mixed_min))
    {
        return true;
    }
    const std::string msg
        = " WARNING: rejected pathological mixed density (sum_rho=" + std::to_string(mixed_sum)
          + ", rho_min=" + std::to_string(mixed_min)
          + "); restoring previous density, resetting mixing, halving beta.";
    GlobalV::ofs_warning << msg << std::endl;
    GlobalV::ofs_running << msg << std::endl;
    chr->restore_rho_from_save();
    this->mix_reset();
    this->damp_after_reject();
    return false;
}

bool Charge_Mixing::if_scf_oscillate(const int iteration, const double drho, const int iternum_used, const double threshold)
{
    ModuleBase::TITLE("Charge_Mixing", "if_scf_oscillate");

    if(this->_drho_history.size() == 0)
    {
        this->_drho_history.resize(PARAM.inp.scf_nmax);
    }

    // add drho into history
    this->_drho_history[iteration - 1] = drho;

    if(threshold >= 0) // close the function
    {
        return false;
    }

    // check if the history is long enough
    if(iteration < iternum_used + this->mixing_restart_last)
    {
        return false;
    }

    // calculate the slope of the last iternum_used iterations' drho
    double slope = 0.0;

    // Least Squares Method
    // this part is too short, so I do not design it as a free function in principle
    double sumX = 0, sumY = 0, sumXY = 0, sumXX = 0;
    for (int i = iteration - iternum_used; i < iteration; i++)
    {
        sumX += i;
        sumY += std::log10(this->_drho_history[i]);
        sumXY += i * std::log10(this->_drho_history[i]);
        sumXX += i * i;
    }
    double numerator = iternum_used * sumXY - sumX * sumY;
    double denominator = iternum_used * sumXX - sumX * sumX;
    if (denominator == 0) {
        return false;
    }
    slope =  numerator / denominator;

    // if the slope is less than the threshold, return true
    if(slope > threshold)
    {
        return true;
    }

    return false;
}

void Charge_Mixing::allocate_mixing_uom(int uom_size)
{
    ModuleBase::TITLE("Charge_Mixing", "allocate_mixing_uom");
    ModuleBase::timer::start("Charge_Mixing", "allocate_mixing_uom");
    ModuleBase::timer::end("Charge_Mixing", "allocate_mixing_uom");
    // For nspin=2, uom_size already includes both spin channels
    // (eff_pot_pw.size() = pot_index * 2 for nspin=2)
    // So uom_fold should always be 1
    this->mixing->init_mixing_data(this->uom_mdata, uom_size, sizeof(double));
    this->uom_mdata.reset();
    ModuleBase::timer::start("Charge_Mixing", "allocate_mixing_uom");
    ModuleBase::timer::end("Charge_Mixing", "allocate_mixing_uom");
    return;
}

void Charge_Mixing::mix_uom(std::vector<double>& uom_in, std::vector<double>& uom_save_in)
{
    ModuleBase::TITLE("Charge_Mixing", "mix_uom");
    ModuleBase::timer::start("Charge_Mixing", "mix_uom");
    ModuleBase::timer::end("Charge_Mixing", "mix_uom");
    double* uom_value_out = uom_in.data();
    double* uom_value_in = uom_save_in.data();
    // For all nspin cases, uom_array layout is already fully sized
    // and mixing operates on the entire array
    this->mixing->push_data(this->uom_mdata, uom_value_in, uom_value_out, nullptr, false);
    this->mixing->mix_data(this->uom_mdata, uom_value_out);
    ModuleBase::timer::start("Charge_Mixing", "mix_uom");
    ModuleBase::timer::end("Charge_Mixing", "mix_uom");
    return;
}
