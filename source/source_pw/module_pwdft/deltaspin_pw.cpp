#include "source_pw/module_pwdft/deltaspin_pw.h"
#include "source_lcao/module_deltaspin/spin_constrain.h"
#include "source_estate/module_charge/charge_mixing.h"
#include "source_io/module_parameter/parameter.h"
#include <type_traits>

namespace pw
{

namespace
{

template <typename TK>
bool run_deltaspin_lambda_loop_impl(const int iter, const double drho, const Input_para& inp)
{
    if (!inp.sc_mag_switch)
    {
        return false;
    }

    spinconstrain::SpinConstrain<TK>& sc = spinconstrain::SpinConstrain<TK>::getScInstance();

    if constexpr (std::is_same<TK, std::complex<double>>::value)
    {
        if (inp.sc_lambda_strategy == "dassp")
        {
            // Branch: synchronous PW DASSP advances lambda once per outer SCF
            // and always lets the normal full-PW HSolver run below.
            if (inp.sc_scf_thr_mode == "off")
            {
                return false;
            }
            if (iter >= 1)
            {
                const bool use_now = inp.sc_scf_thr_mode != "threshold"
                    || drho < inp.sc_scf_thr || sc.mag_converged();
                if (use_now)
                {
                    sc.set_drho(drho);
                    if (!sc.run_dassp_pw_step(iter, drho))
                    {
                        return true;
                    }
                }
            }
            return false;
        }
    }

    if (inp.sc_lambda_strategy == "linear_scan")
    {
        sc.set_drho(drho);
        sc.run_lambda_linear_scan(iter);
        return true;
    }

    if (inp.sc_scf_thr_mode == "immediate")
    {
        // "immediate" mode: activate lambda loop from second SCF iteration.
        // First iteration (iter=0) is skipped because initial wavefunctions
        // are not available to compute initial magnetic moments.
        if (iter >= 1)
        {
            sc.set_drho(drho);
            sc.run_lambda_loop(iter - 1);
            if (!sc.mag_converged()) { sc.set_mag_converged(true); }
            return true;
        }
        return false;
    }

    if (inp.sc_scf_thr_mode == "off")
    {
        // "off" mode: never activate the lambda loop.
        // Lambda values are loaded from STRU and used as constant constraints.
        // Replaces the old convention of setting sc_scf_thr=1e-10.
        return false;
    }

    // "threshold" mode: activate when drho < sc_scf_thr
    // drho > 0 excludes iterations where drho has not been computed.
    if (!sc.mag_converged() && drho > 0 && drho < inp.sc_scf_thr)
    {
        sc.set_drho(drho);
        sc.run_lambda_loop(iter - 1);
        sc.set_mag_converged(true);
        return true;
    }
    else if (sc.mag_converged())
    {
        sc.set_drho(drho);
        sc.run_lambda_loop(iter - 1);
        return true;
    }

    return false;
}

template <typename TK>
void check_deltaspin_oscillation_impl(const int iter,
                                      const double drho,
                                      Charge_Mixing* p_chgmix,
                                      const Input_para& inp)
{
    /// Return if DeltaSpin is not enabled
    if (!inp.sc_mag_switch)
    {
        return;
    }

    /// Get the singleton instance of SpinConstrain
    spinconstrain::SpinConstrain<TK>& sc = spinconstrain::SpinConstrain<TK>::getScInstance();

    /// Check if higher magnetization precision is needed
    if (!sc.higher_mag_prec)
    {
        /// Detect SCF oscillation
        sc.higher_mag_prec = p_chgmix->if_scf_oscillate(iter, drho, inp.sc_os_ndim, inp.scf_os_thr);

        /// If oscillation detected, set mixing restart step for next iteration
        if (sc.higher_mag_prec)
        {
            p_chgmix->mixing_restart_step = iter + 1;
        }
    }
}

} // namespace

bool run_deltaspin_lambda_loop(const int iter, const double drho, const Input_para& inp)
{
    if (inp.precision == "single")
    {
        return run_deltaspin_lambda_loop_impl<std::complex<float>>(iter, drho, inp);
    }
    return run_deltaspin_lambda_loop_impl<std::complex<double>>(iter, drho, inp);
}

void check_deltaspin_oscillation(const int iter,
                                 const double drho,
                                 Charge_Mixing* p_chgmix,
                                 const Input_para& inp)
{
    if (inp.precision == "single")
    {
        check_deltaspin_oscillation_impl<std::complex<float>>(iter, drho, p_chgmix, inp);
        return;
    }
    check_deltaspin_oscillation_impl<std::complex<double>>(iter, drho, p_chgmix, inp);
}

}
