#include "source_lcao/module_deltaspin/ensemble_gate.h"
#include "source_estate/module_charge/chgmixing.h"
#include "source_estate/update_pot.h"
#include "source_lcao/module_dftu/dftu.h"
#include "source_lcao/module_deltaspin/spin_constrain.h"
#include "source_base/parallel_reduce.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <string>
#include <vector>

namespace
{
// Branch: experimental DASSP outer mixing state. It is only used when
// ABA_DASSP_OUTER_MIX is set and keeps its own Anderson/Pulay history so that
// legacy Charge_Mixing (default broyden/pulay) is untouched.
struct DasspOuterMixState
{
    std::vector<std::vector<double>> x_hist;
    std::vector<std::vector<double>> f_hist;
    double prev_drho = -1.0;
    double alpha_scale = 1.0;
    int restart_count = 0;
    std::vector<double> drho_hist;
    bool fallback_to_default = false;
    double last_pulay_gain = 1.0;
    int plateau_signals = 0;
};

DasspOuterMixState& dassp_outer_mix_state()
{
    static DasspOuterMixState state;
    return state;
}

std::string dassp_env_string(const char* name)
{
    const char* value = std::getenv(name);
    return value == nullptr ? std::string() : std::string(value);
}

double dassp_env_double(const char* name, double fallback)
{
    const std::string value = dassp_env_string(name);
    if (value.empty())
    {
        return fallback;
    }
    return std::atof(value.c_str());
}

int dassp_env_int(const char* name, int fallback)
{
    const std::string value = dassp_env_string(name);
    if (value.empty())
    {
        return fallback;
    }
    return std::atoi(value.c_str());
}

// Branch: solve the augmented Pulay system with diagonal regularization.
// Returns false if the system is singular so the caller can fall back to the
// linear damped step rather than corrupting the density with huge coefficients.
bool dassp_solve_pulay_coeff(const std::vector<std::vector<double>>& gram,
                             std::vector<double>& coeff,
                             double reg_scale = 1e-10)
{
    const int m = static_cast<int>(gram.size());
    if (m <= 0)
    {
        return false;
    }
    double diag_max = 1e-30;
    for (int i = 0; i < m; ++i)
    {
        diag_max = std::max(diag_max, std::abs(gram[i][i]));
    }
    const double reg = std::max(1e-30, reg_scale) * diag_max;
    std::vector<std::vector<double>> a(m + 1, std::vector<double>(m + 2, 0.0));
    for (int i = 0; i < m; ++i)
    {
        for (int j = 0; j < m; ++j)
        {
            a[i][j] = gram[i][j];
        }
        a[i][i] += reg;
        a[i][m] = 1.0;
        a[m][i] = 1.0;
    }
    a[m][m] = 0.0;
    a[m][m + 1] = 1.0;
    // Branch: Gauss-Jordan elimination with partial pivoting for m <= ndim.
    for (int col = 0; col <= m; ++col)
    {
        int pivot = col;
        for (int row = col + 1; row <= m; ++row)
        {
            if (std::abs(a[row][col]) > std::abs(a[pivot][col]))
            {
                pivot = row;
            }
        }
        if (std::abs(a[pivot][col]) < 1e-14)
        {
            return false;
        }
        if (pivot != col)
        {
            std::swap(a[pivot], a[col]);
        }
        const double inv = 1.0 / a[col][col];
        for (int j = col; j <= m + 1; ++j)
        {
            a[col][j] *= inv;
        }
        for (int row = 0; row <= m; ++row)
        {
            if (row == col)
            {
                continue;
            }
            const double factor = a[row][col];
            if (std::abs(factor) < 1e-30)
            {
                continue;
            }
            for (int j = col; j <= m + 1; ++j)
            {
                a[row][j] -= factor * a[col][j];
            }
        }
    }
    coeff.resize(m);
    for (int i = 0; i < m; ++i)
    {
        coeff[i] = a[i][m + 1];
        if (!std::isfinite(coeff[i]))
        {
            return false;
        }
    }
    return true;
}

// Branch: write a new density into Charge and synchronize rho/rhog/rho_save.
// The old output density is retained in rho_save to mirror Charge_Mixing.
void dassp_commit_rho(Charge& chr, int nspin, int nrxx,
                      const std::vector<double>& rho_new,
                      const std::vector<double>& rho_old_out)
{
    for (int is = 0; is < nspin; ++is)
    {
        double* dst_save = chr.rho_save[is];
        const double* src_old = rho_old_out.data() + static_cast<size_t>(is) * nrxx;
        for (int ir = 0; ir < nrxx; ++ir)
        {
            dst_save[ir] = src_old[ir];
        }
    }
    for (int is = 0; is < nspin; ++is)
    {
        double* dst = chr.rho[is];
        const double* src = rho_new.data() + static_cast<size_t>(is) * nrxx;
        for (int ir = 0; ir < nrxx; ++ir)
        {
            dst[ir] = src[ir];
        }
        chr.rhopw->real2recip(dst, chr.rhog[is]);
    }
}

// Branch: DASSP-specific experimental outer mixer. Returns true when it
// handled the density update. Modes are read from ABA_DASSP_OUTER_MIX:
//   off / none: keep the output density (direct constrained fixed point)
//   damped: linear mixing with ABA_DASSP_OUTER_ALPHA / _ALPHA_MAG
//   pulay: Anderson/Pulay mixing every step
//   periodic_pulay: damped steps with Pulay every ABA_DASSP_OUTER_PERIOD
// ABA_DASSP_OUTER_MAG_MIX=0 keeps the spin components at the DASSP output
// (no magnetic density mixing); default mixes them with alpha_mag.
bool dassp_outer_mix_rho(Charge& chr, Charge_Mixing* p_chgmix, int iter, double drho)
{
    const std::string mode = dassp_env_string("ABA_DASSP_OUTER_MIX");
    if (mode.empty() || mode == "default")
    {
        return false;
    }
    auto& state_pre = dassp_outer_mix_state();
    const std::string fb_env = dassp_env_string("ABA_DASSP_OUTER_FALLBACK");
    const bool enable_fallback = (fb_env == "1" || fb_env == "true" || fb_env == "on");
    const int fallback_iter = dassp_env_int("ABA_DASSP_OUTER_FALLBACK_ITER", 0);
    // Branch: forced fallback iteration for testing the A9 switch mechanism.
    if (fallback_iter > 0 && iter >= fallback_iter && !state_pre.fallback_to_default)
    {
        state_pre.fallback_to_default = true;
        GlobalV::ofs_running << "[dassp-mix] forced fallback to default iter="
                             << iter << " drho=" << drho << "\n";
        return false;
    }
    // Branch: A9 three-signal plateau/oscillation detector. Signals:
    // (1) log-drho slope over last 10 steps, (2) Pulay residual gain, and
    // (3) sign-change/autocorrelation of drho increments. Trigger fallback
    // only when explicitly enabled and the density criterion is not met.
    if (enable_fallback && iter > 15 && !state_pre.fallback_to_default)
    {
        const auto& h = state_pre.drho_hist;
        if (h.size() >= 10)
        {
            const int m = 10;
            const int offset = static_cast<int>(h.size()) - m;
            double sx = 0.0, sy = 0.0, sxx = 0.0, sxy = 0.0;
            int signs = 0;
            for (int i = 0; i < m; ++i)
            {
                const double x = static_cast<double>(i);
                const double y = std::log10(std::max(1e-30, h[offset + i]));
                sx += x; sy += y; sxx += x * x; sxy += x * y;
                if (i > 0)
                {
                    const double d0 = h[offset + i] - h[offset + i - 1];
                    const double d1 = (i > 1) ? h[offset + i - 1] - h[offset + i - 2] : 0.0;
                    if (d0 * d1 < 0.0) { ++signs; }
                }
            }
            const double denom = m * sxx - sx * sx;
            const double slope = (std::abs(denom) > 1e-30)
                ? (m * sxy - sx * sy) / denom : 0.0;
            const bool flat = std::abs(slope) < 0.01;
            const bool high_gain = state_pre.last_pulay_gain > 0.92;
            const bool oscillatory = signs >= 5;
            const bool above_thr = (drho > 5.0 * PARAM.inp.scf_thr);
            // Branch: require a flat residual plateau above the convergence
            // threshold; oscillatory/gain are logged as corroborating signals
            // but do not trigger alone (avoids false positives on 27_Z).
            if (flat && above_thr)
            {
                state_pre.plateau_signals++;
                if (state_pre.plateau_signals >= 3)
                {
                    state_pre.fallback_to_default = true;
                    GlobalV::ofs_running
                        << "[dassp-mix] auto plateau fallback iter=" << iter
                        << " drho=" << drho
                        << " slope=" << slope
                        << " gain=" << state_pre.last_pulay_gain
                        << " signs=" << signs << "\n";
                    return false;
                }
            }
            else
            {
                state_pre.plateau_signals = 0;
            }
        }
    }
    if (state_pre.fallback_to_default)
    {
        return false;
    }
    auto& state = dassp_outer_mix_state();
    state.drho_hist.push_back(drho);
    if (state.drho_hist.size() > 20)
    {
        state.drho_hist.erase(state.drho_hist.begin());
    }
    const int nspin = PARAM.inp.nspin;
    const int nrxx = chr.rhopw->nrxx;
    const size_t total = static_cast<size_t>(nspin) * nrxx;
    std::vector<double> x_in(total);
    std::vector<double> x_out(total);
    for (int is = 0; is < nspin; ++is)
    {
        for (int ir = 0; ir < nrxx; ++ir)
        {
            x_in[static_cast<size_t>(is) * nrxx + ir] = chr.rho_save[is][ir];
            x_out[static_cast<size_t>(is) * nrxx + ir] = chr.rho[is][ir];
        }
    }
    if (iter == 1)
    {
        state.x_hist.clear();
        state.f_hist.clear();
        state.prev_drho = -1.0;
        state.alpha_scale = 1.0;
        state.restart_count = 0;
        state.drho_hist.clear();
        state.fallback_to_default = false;
        state.last_pulay_gain = 1.0;
        state.plateau_signals = 0;
    }
    const double alpha_base = dassp_env_double("ABA_DASSP_OUTER_ALPHA", 0.4);
    double alpha_mag_base = dassp_env_double("ABA_DASSP_OUTER_ALPHA_MAG", alpha_base);
    const std::string mag_env = dassp_env_string("ABA_DASSP_OUTER_MAG_MIX");
    const bool mag_mix = !(mag_env == "0" || mag_env == "false" || mag_env == "off");
    if (!mag_mix)
    {
        alpha_mag_base = 1.0;
    }
    const std::string sg_env = dassp_env_string("ABA_DASSP_OUTER_SAFEGUARD");
    const bool safeguard = !(sg_env == "0" || sg_env == "false" || sg_env == "off");
    const double restart_ratio = std::max(1.2, dassp_env_double("ABA_DASSP_OUTER_RESTART_RATIO", 4.0));
    // Branch: residual safeguard adapts the step and only clears Pulay
    // history for severe/non-finite residual growth; moderate growth keeps
    // the history so Anderson acceleration can still use its secant data.
    if (safeguard && iter > 1)
    {
        if (!std::isfinite(drho))
        {
            state.alpha_scale = std::max(0.1, 0.5 * state.alpha_scale);
            state.x_hist.clear();
            state.f_hist.clear();
            state.restart_count++;
            GlobalV::ofs_running << "[dassp-mix] safeguard nonfinite iter=" << iter
                                 << " alpha_scale=" << state.alpha_scale << "\n";
        }
        else if (state.prev_drho > 0.0 && drho > restart_ratio * state.prev_drho)
        {
            state.alpha_scale = std::max(0.1, 0.5 * state.alpha_scale);
            state.x_hist.clear();
            state.f_hist.clear();
            state.restart_count++;
            GlobalV::ofs_running << "[dassp-mix] safeguard restart iter=" << iter
                                 << " drho=" << drho
                                 << " alpha_scale=" << state.alpha_scale
                                 << "\n";
        }
        else if (state.prev_drho > 0.0 && drho > 1.2 * state.prev_drho)
        {
            state.alpha_scale = std::max(0.2, 0.9 * state.alpha_scale);
        }
        else if (state.prev_drho > 0.0 && drho < 0.9 * state.prev_drho)
        {
            state.alpha_scale = std::min(1.5, 1.05 * state.alpha_scale);
        }
    }
    if (iter > 1 || state.prev_drho < 0.0)
    {
        state.prev_drho = drho;
    }
    const double alpha = alpha_base * state.alpha_scale;
    const double alpha_mag = alpha_mag_base * state.alpha_scale;
    // Branch: direct constrained fixed point (no density mixing).
    if (mode == "off" || mode == "none")
    {
        dassp_commit_rho(chr, nspin, nrxx, x_out, x_out);
        return true;
    }
    // Branch: linear damped mixing.
    std::vector<double> x_new = x_in;
    if (mode == "damped")
    {
        std::vector<double> f_damped(total);
        for (size_t i = 0; i < total; ++i)
        {
            f_damped[i] = x_out[i] - x_in[i];
        }
        const std::string k_env = dassp_env_string("ABA_DASSP_OUTER_KERKER");
        const bool use_kerker = !(k_env == "0" || k_env == "false" || k_env == "off");
        if (use_kerker)
        {
            p_chgmix->precondition_rho_real(f_damped.data());
        }
        for (int is = 0; is < nspin; ++is)
        {
            const double a = (is == 0) ? alpha : alpha_mag;
            for (int ir = 0; ir < nrxx; ++ir)
            {
                const size_t idx = static_cast<size_t>(is) * nrxx + ir;
                x_new[idx] = x_in[idx] + a * f_damped[idx];
            }
        }
        dassp_commit_rho(chr, nspin, nrxx, x_new, x_out);
        return true;
    }
    // Branch: Pulay/Anderson history for pulay and periodic_pulay modes.
    if (mode != "pulay" && mode != "periodic_pulay" && mode != "split_pulay"
        && mode != "lowrank")
    {
        return false;
    }
    const int ndim = (mode == "lowrank")
        ? std::max(2, std::min(20, dassp_env_int("ABA_DASSP_OUTER_NDIM", 4)))
        : std::max(2, std::min(20, dassp_env_int("ABA_DASSP_OUTER_NDIM", 8)));
    const double reg_scale = (mode == "lowrank")
        ? dassp_env_double("ABA_DASSP_OUTER_REG", 1e-6)
        : dassp_env_double("ABA_DASSP_OUTER_REG", 1e-10);
    const int period = (mode == "periodic_pulay")
        ? std::max(1, dassp_env_int("ABA_DASSP_OUTER_PERIOD", 3)) : 1;
    std::vector<double> f(total);
    for (size_t i = 0; i < total; ++i)
    {
        f[i] = x_out[i] - x_in[i];
    }
    const std::string k_env = dassp_env_string("ABA_DASSP_OUTER_KERKER");
    const bool use_kerker = !(k_env == "0" || k_env == "false" || k_env == "off");
    if (use_kerker)
    {
        p_chgmix->precondition_rho_real(f.data());
    }
    // Branch: non-Pulay steps in proper Periodic Pulay use a damped linear
    // step and do not enter the Pulay history; history is pushed only on
    // periodic extrapolation steps.
    if (period > 1 && (iter % period) != 0)
    {
        for (int is = 0; is < nspin; ++is)
        {
            const double a = (is == 0) ? alpha : alpha_mag;
            for (int ir = 0; ir < nrxx; ++ir)
            {
                const size_t idx = static_cast<size_t>(is) * nrxx + ir;
                x_new[idx] = x_in[idx] + a * f[idx];
            }
        }
        dassp_commit_rho(chr, nspin, nrxx, x_new, x_out);
        return true;
    }
    state.x_hist.push_back(x_in);
    state.f_hist.push_back(f);
    while (static_cast<int>(state.x_hist.size()) > ndim)
    {
        state.x_hist.erase(state.x_hist.begin());
        state.f_hist.erase(state.f_hist.begin());
    }
    // Branch: A7 prototype residual decomposition. Charge and magnetic
    // residual blocks get independent Pulay coefficients, approximating a
    // Gonze-style normal/tangent residual split at the density-grid level.
    if (mode == "split_pulay")
    {
        const int m_split = static_cast<int>(state.f_hist.size());
        auto solve_block = [&](bool spin_block, std::vector<double>& coeff_out) {
            std::vector<std::vector<double>> gram(
                m_split, std::vector<double>(m_split, 0.0));
            for (int i = 0; i < m_split; ++i)
            {
                for (int j = i; j < m_split; ++j)
                {
                    double dot = 0.0;
                    for (int is = (spin_block ? 1 : 0);
                         is < (spin_block ? nspin : 1); ++is)
                    {
                        for (int ir = 0; ir < nrxx; ++ir)
                        {
                            const size_t idx = static_cast<size_t>(is) * nrxx + ir;
                            dot += state.f_hist[i][idx] * state.f_hist[j][idx];
                        }
                    }
#ifdef __MPI
                    Parallel_Reduce::reduce_pool(dot);
#endif
                    gram[i][j] = dot;
                    gram[j][i] = dot;
                }
            }
            return dassp_solve_pulay_coeff(gram, coeff_out, reg_scale);
        };
        std::vector<double> coeff_c;
        std::vector<double> coeff_m;
        const bool ok_c = solve_block(false, coeff_c);
        const bool ok_m = (nspin > 1) ? solve_block(true, coeff_m) : true;
        if (!ok_c || !ok_m)
        {
            for (int is = 0; is < nspin; ++is)
            {
                const double a = (is == 0) ? alpha : alpha_mag;
                for (int ir = 0; ir < nrxx; ++ir)
                {
                    const size_t idx = static_cast<size_t>(is) * nrxx + ir;
                    x_new[idx] = x_in[idx] + a * f[idx];
                }
            }
            dassp_commit_rho(chr, nspin, nrxx, x_new, x_out);
            return true;
        }
        for (int is = 0; is < nspin; ++is)
        {
            const double a = (is == 0) ? alpha : alpha_mag;
            const std::vector<double>& cf = (is == 0) ? coeff_c : coeff_m;
            for (int ir = 0; ir < nrxx; ++ir)
            {
                const size_t idx = static_cast<size_t>(is) * nrxx + ir;
                double xmix = 0.0;
                double fmix = 0.0;
                for (int i = 0; i < m_split; ++i)
                {
                    xmix += cf[i] * state.x_hist[i][idx];
                    fmix += cf[i] * state.f_hist[i][idx];
                }
                if (is > 0 && !mag_mix)
                {
                    x_new[idx] = x_out[idx];
                }
                else
                {
                    x_new[idx] = xmix + a * fmix;
                }
            }
        }
        dassp_commit_rho(chr, nspin, nrxx, x_new, x_out);
        return true;
    }
    const int m = static_cast<int>(state.f_hist.size());
    std::vector<std::vector<double>> gram(m, std::vector<double>(m, 0.0));
    const bool use_spin_in_gram = mag_mix;
    for (int i = 0; i < m; ++i)
    {
        for (int j = i; j < m; ++j)
        {
            double dot = 0.0;
            for (int is = 0; is < nspin; ++is)
            {
                if (is > 0 && !use_spin_in_gram)
                {
                    continue;
                }
                for (int ir = 0; ir < nrxx; ++ir)
                {
                    const size_t idx = static_cast<size_t>(is) * nrxx + ir;
                    dot += state.f_hist[i][idx] * state.f_hist[j][idx];
                }
            }
#ifdef __MPI
            Parallel_Reduce::reduce_pool(dot);
#endif
            gram[i][j] = dot;
            gram[j][i] = dot;
        }
    }
    std::vector<double> coeff;
    const bool solved = dassp_solve_pulay_coeff(gram, coeff, reg_scale);
    double coeff_max = 0.0;
    for (const double c : coeff)
    {
        if (std::isfinite(c))
        {
            coeff_max = std::max(coeff_max, std::abs(c));
        }
        else
        {
            coeff_max = 1e100;
        }
    }
    // Branch: fall back to a damped step if Pulay coefficients are unavailable
    // or numerically explosive; reset the contaminated history.
    if (!solved || coeff_max > 1000.0)
    {
        state.x_hist.clear();
        state.f_hist.clear();
        state.restart_count++;
        GlobalV::ofs_running << "[dassp-mix] coeff fallback iter=" << iter
                             << " solved=" << (solved ? 1 : 0)
                             << " coeff_max=" << coeff_max << "\n";
        for (int is = 0; is < nspin; ++is)
        {
            const double a = (is == 0) ? alpha : alpha_mag;
            for (int ir = 0; ir < nrxx; ++ir)
            {
                const size_t idx = static_cast<size_t>(is) * nrxx + ir;
                x_new[idx] = x_in[idx] + a * f[idx];
            }
        }
        dassp_commit_rho(chr, nspin, nrxx, x_new, x_out);
        return true;
    }
    // Branch: map Pulay coefficients back to the density vectors.
    std::vector<double> x_hist_mix(total, 0.0);
    std::vector<double> f_mix(total, 0.0);
    for (int i = 0; i < m; ++i)
    {
        for (size_t idx = 0; idx < total; ++idx)
        {
            x_hist_mix[idx] += coeff[i] * state.x_hist[i][idx];
            f_mix[idx] += coeff[i] * state.f_hist[i][idx];
        }
    }
    double fmix2 = 0.0;
    double flast2 = 0.0;
    for (size_t idx = 0; idx < total; ++idx)
    {
        fmix2 += f_mix[idx] * f_mix[idx];
        flast2 += state.f_hist[m - 1][idx] * state.f_hist[m - 1][idx];
    }
    state.last_pulay_gain = (flast2 > 1e-30) ? std::sqrt(fmix2 / flast2) : 1.0;
    for (int is = 0; is < nspin; ++is)
    {
        const double a = (is == 0) ? alpha : alpha_mag;
        for (int ir = 0; ir < nrxx; ++ir)
        {
            const size_t idx = static_cast<size_t>(is) * nrxx + ir;
            // Branch: keep constrained spin output unchanged when magnetic
            // density mixing is explicitly disabled.
            if (is > 0 && !mag_mix)
            {
                x_new[idx] = x_out[idx];
            }
            else
            {
                x_new[idx] = x_hist_mix[idx] + a * f_mix[idx];
            }
        }
    }
    dassp_commit_rho(chr, nspin, nrxx, x_new, x_out);
    return true;
}
} // namespace

void module_charge::chgmixing_ks(const int iter, // scf iteration number
		UnitCell& ucell,
		elecstate::ElecState* pelec, 
        Charge &chr, // charge density
        Charge_Mixing* p_chgmix, // charge mixing class
        const int nrxx, // charge density
        double &drho, // charge density deviation
        bool &oscillate_esolver, // whether the esolver has oscillation of charge density
        bool &conv_esolver,
        const double &hsolver_error,
        const double &scf_thr,
        const double &scf_ene_thr,
        const bool converged_u, // mohan add 2025-11-06
		const Input_para& inp) // input parameters
{

    if (PARAM.globalv.ks_run)
    {
        // mixing will restart at p_chgmix->mixing_restart steps
        if (drho <= inp.mixing_restart && inp.mixing_restart > 0.0
            && p_chgmix->mixing_restart_step > iter)
        {
            p_chgmix->mixing_restart_step = iter + 1;
        }

        if (inp.scf_os_stop) // if oscillation is detected, SCF will stop
        {
            oscillate_esolver = p_chgmix->if_scf_oscillate(iter, drho, 
               inp.scf_os_ndim, inp.scf_os_thr);
        }

        // drho will be 0 at p_chgmix->mixing_restart step, which is
        // not ground state
        bool not_restart_step = !(iter == p_chgmix->mixing_restart_step && inp.mixing_restart > 0.0);

        conv_esolver = (drho < scf_thr && not_restart_step && converged_u);

        // Branch: DASSP nspin=4 joint convergence gate. A converged density
        // residual alone is not sufficient when the latest fixed-H constraint
        // solve still violates sc_thr.
        const bool legacy_ens = std::getenv("ABA_ENSEMBLE") != nullptr
            || (PARAM.inp.basis_type == "pw"
                && std::getenv("PW_DASSP_MODE") != nullptr
                && std::string(std::getenv("PW_DASSP_MODE")) == "ensemble");
        const bool pw_sync_dassp = PARAM.inp.basis_type == "pw"
            && inp.sc_lambda_strategy == "dassp" && !legacy_ens;
        if (conv_esolver && PARAM.inp.sc_mag_switch
            && inp.sc_lambda_strategy == "dassp"
            && (inp.nspin == 4 || legacy_ens || pw_sync_dassp))
        {
            spinconstrain::SpinConstrain<std::complex<double>>& sc_gate
                = spinconstrain::SpinConstrain<std::complex<double>>::getScInstance();
            // Recompute moments from the just-solved full PW orbitals so the
            // gate never accepts a one-step-lagged residual.
            double qres = sc_gate.get_last_dassp_qres();
            bool cert_ok = true;
            if (pw_sync_dassp)
            {
                sc_gate.cal_mi_pw();
                qres = 0.0;
                const auto& mi = sc_gate.get_Mi();
                const auto& tm = sc_gate.get_target_mag();
                const auto& cr = sc_gate.get_constrain();
                for (size_t iat = 0; iat < mi.size(); ++iat)
                {
                    for (int ic = 0; ic < 3; ++ic)
                    {
                        // Only constrained components enter the moment gate.
                        if (cr[iat][ic] != 0)
                        {
                            qres = std::max(qres, std::abs(mi[iat][ic] - tm[iat][ic]));
                        }
                    }
                }
                sc_gate.set_last_dassp_qres(qres);
            }
            else
            {
                cert_ok = !(legacy_ens && !ensemble_certified());
            }
            if (!cert_ok || qres >= inp.sc_thr)
            {
                conv_esolver = false;
                GlobalV::ofs_running
                    << "[dassp-outer] density_ok=1 constraint_ok=0 qres="
                    << qres << " -> hold SCF\n";
            }
        }

        // add energy threshold for SCF convergence
        if (scf_ene_thr > 0.0)
        {
            // calculate energy of output charge density
            elecstate::update_pot(ucell, pelec, chr, conv_esolver);
            pelec->cal_energies(2); // 2 means Kohn-Sham functional
            // now, etot_old is the energy of input density, while etot is the energy of output density
            pelec->f_en.etot_delta = pelec->f_en.etot - pelec->f_en.etot_old;
            // output etot_delta
            GlobalV::ofs_running << " DeltaE_womix = " << pelec->f_en.etot_delta * ModuleBase::Ry_to_eV << " eV"
                                 << std::endl;
            if (iter > 1 && conv_esolver == 1) // only check when density is converged
            {
                // update the convergence flag
                conv_esolver
                    = (std::abs(pelec->f_en.etot_delta * ModuleBase::Ry_to_eV) < scf_ene_thr);
            }
        }

        // If drho < hsolver_error in the first iter or drho < scf_thr, we
        // do not change rho.
        if (drho < hsolver_error || conv_esolver || inp.calculation == "nscf")
        {
            if (drho < hsolver_error)
            {
                GlobalV::ofs_warning << " drho < hsolver_error, keep "
                                        "charge density unchanged."
                                     << std::endl;
            }
        }
        else
        {
            //----------charge mixing---------------
            // mixing will restart after p_chgmix->mixing_restart
            // steps
            if (inp.mixing_restart > 0 && iter == p_chgmix->mixing_restart_step - 1
                && drho <= inp.mixing_restart)
            {
                // do not mix charge density
            }
            else
            {
                // Branch: DASSP nspin=4 experimental outer mixer. Default
                // (env unset) keeps the legacy Charge_Mixing behavior.
                bool dassp_handled = false;
                const char* dmk_env = std::getenv("ABA_DASSP_OUTER_DMK");
                const bool dmk_mode = (dmk_env != nullptr
                    && std::string(dmk_env) != "0"
                    && std::string(dmk_env) != "false"
                    && std::string(dmk_env) != "off");
                if (PARAM.inp.sc_mag_switch
                    && inp.sc_lambda_strategy == "dassp"
                    && inp.nspin == 4)
                {
                    // Branch: DMK mixing is performed in ESolver_KS_LCAO
                    // iter_finish; skip the real-space rho mix here.
                    if (dmk_mode)
                    {
                        dassp_handled = true;
                    }
                    else
                    {
                        dassp_handled = dassp_outer_mix_rho(chr, p_chgmix, iter, drho);
                    }
                }
                // With a moving collinear frame H must consume exactly the
                // density emitted by the ensemble step. A Broyden update
                // here would change the state used for the next residual.
                if (legacy_ens && inp.nspin == 2 && PARAM.inp.basis_type == "pw"
                    && inp.sc_mag_switch && inp.sc_lambda_strategy == "dassp"
                    && dassp_env_double("ENS_ROT", 0.0) > 0.0
                    && dassp_env_string("ABA_DASSP_OUTER_MIX") == "off")
                {
                    dassp_handled = true;
                }
                if (!dassp_handled)
                {
                    p_chgmix->mix_rho(&chr); // update chr->rho by mixing
                }
            }
            if (inp.scf_thr_type == 2)
            {
                chr.renormalize_rho(); // renormalize rho in R-space would
                                                  // induce a error in K-space
            }
            //----------charge mixing done-----------
        }
	}

#ifdef __MPI
    MPI_Bcast(&drho, 1, MPI_DOUBLE, 0, BP_WORLD);

    // change MPI_DOUBLE to MPI_C_BOOL, mohan 2025-04-13
    MPI_Bcast(&conv_esolver, 1, MPI_C_BOOL, 0, BP_WORLD);

    assert(nrxx>=0); // mohan add 2025-10-18
    MPI_Bcast(chr.rho[0], nrxx, MPI_DOUBLE, 0, BP_WORLD);
#endif

    // mohan move the following code here, 2025-10-18
    // SCF restart information
    if (PARAM.inp.mixing_restart > 0
        && iter == p_chgmix->mixing_restart_step - 1
        && iter != PARAM.inp.scf_nmax)
    {
        p_chgmix->mixing_restart_last = iter;
        std::cout << " SCF restart after this step!" << std::endl;
    }

    return;
}


void module_charge::chgmixing_ks_pw(const int iter, // scf iteration number
        Charge_Mixing* p_chgmix, // charge mixing class
        Plus_U &dftu, // mohan add 2025-11-06
		const Input_para& inp) // input parameters
{
    ModuleBase::TITLE("module_charge", "chgmixing_ks_pw");

    if (iter == 1)
    {
        p_chgmix->init_mixing();
        p_chgmix->mixing_restart_step = inp.scf_nmax + 1;
        if (inp.dft_plus_u && inp.mixing_dftu)
        {
            // enable mixing_dftu for DFT+U occupation mixing
            dftu.enable_mixing();
            // allocate memory for uom_mdata
            p_chgmix->allocate_mixing_uom(dftu.get_size_eff_pot_pw());
        }
    }

    // For mixing restart
    if (iter == p_chgmix->mixing_restart_step && inp.mixing_restart > 0.0)
    {
        p_chgmix->init_mixing();
        p_chgmix->mixing_restart_count++;

        if (inp.dft_plus_u)
        {
            if (dftu.uramping > 0.01 && !dftu.u_converged())
            {
                p_chgmix->mixing_restart_step = inp.scf_nmax + 1;
            }
            if (dftu.uramping > 0.01)
            {
                bool do_uramping = true;
                if (inp.sc_mag_switch)
                {
                    spinconstrain::SpinConstrain<std::complex<double>>& sc
                        = spinconstrain::SpinConstrain<std::complex<double>>::getScInstance();
                    if (!sc.mag_converged()) // skip uramping if mag not converged
                    {
						do_uramping = false;
					}
				}
				if (do_uramping)
				{
					dftu.uramping_update(); // update U by uramping if uramping > 0.01
					std::cout << " U-Ramping! Current U = ";
					for (int i = 0; i < dftu.get_num_u_types(); i++)
					{
						std::cout << dftu.get_hubbard_u(i) * ModuleBase::Ry_to_eV << " ";
					}
					std::cout << " eV " << std::endl;
				}
			}
		}
	}

    return;
}

void module_charge::chgmixing_ks_lcao(const int iter, // scf iteration number
        Charge_Mixing* p_chgmix, // charge mixing class
        Plus_U &dftu, // mohan add 2025-11-06
        const int nnr, // dimension of density matrix
		const Input_para& inp) // input parameters
{
    ModuleBase::TITLE("module_charge", "chgmixing_ks_lcao");

    if (iter == 1)
    {
        p_chgmix->mix_reset(); // init mixing
        p_chgmix->mixing_restart_step = inp.scf_nmax + 1;
        p_chgmix->mixing_restart_count = 0;
        // enable mixing_dftu for DFT+U occupation mixing
        if (inp.dft_plus_u && inp.mixing_dftu)
        {
            dftu.enable_mixing();
        }
        // this output will be removed once the feeature is stable
        if (dftu.uramping > 0.01)
        {
            std::cout << " U-Ramping! Current U = ";
            for (int i = 0; i < dftu.get_num_u_types(); i++)
            {
                std::cout << dftu.get_hubbard_u(i) * ModuleBase::Ry_to_eV << " ";
            }
            std::cout << " eV " << std::endl;
        }
    }

    // for mixing restart
    if (iter == p_chgmix->mixing_restart_step && inp.mixing_restart > 0.0)
    {
        p_chgmix->init_mixing();
        p_chgmix->mixing_restart_count++;
        if (inp.dft_plus_u)
        {
            dftu.uramping_update(); // update U by uramping if uramping > 0.01
            if (dftu.uramping > 0.01)
            {
                std::cout << " U-Ramping! Current U = ";
                for (int i = 0; i < dftu.get_num_u_types(); i++)
                {
                    std::cout << dftu.get_hubbard_u(i) * ModuleBase::Ry_to_eV << " ";
                }
                std::cout << " eV " << std::endl;
            }
            if (dftu.uramping > 0.01 && !dftu.u_converged())
            {
                p_chgmix->mixing_restart_step = inp.scf_nmax + 1;
            }
        }
        if (inp.mixing_dmr) // for mixing_dmr
        {
            // allocate memory for dmr_mdata
            p_chgmix->allocate_mixing_dmr(nnr);
        }
    }
}
