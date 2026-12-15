#ifdef __LIBXC

#include "xc_functional.h"
#include "libxc_abacus.h"
#include "source_estate/module_charge/charge.h"
#include "source_base/global_variable.h"
#include "source_io/module_parameter/parameter.h"
#include "source_base/parallel_reduce.h"
#include "source_base/timer.h"
#include "source_base/tool_quit.h"
#include "source_base/tool_title.h"
#ifdef __EXX
#include "source_hamilt/module_xc/exx_info.h"
#endif

#include <xc.h>

#include <algorithm>
#include <vector>
#include <complex>
#include <cmath>

namespace
{
struct NcggaTauPoint
{
    double tau_up = 0.0;
    double tau_dn = 0.0;
    double val_up = 0.0;
    double val_dn = 0.0;
    double pos_deriv_up = 1.0;
    double pos_deriv_dn = 1.0;
};

// Smooth-blended spin kinetic densities consistent with the smooth clipping
// weight w = dc/da (w=0 unsaturated, w=1 saturated).
inline NcggaTauPoint make_ncgga_tau_point(const double tau_trace,
                                          const double tau_proj,
                                          const double w)
{
    const double raw_up = 0.25 * (tau_trace + tau_proj);
    const double raw_dn = 0.25 * (tau_trace - tau_proj);
    const double scale = 0.25 * (tau_trace > 0.0 ? tau_trace : 0.0);
    const double delta = 1.0e-6 * scale + 1.0e-30;
    const double su = std::sqrt(raw_up * raw_up + delta * delta);
    const double sd = std::sqrt(raw_dn * raw_dn + delta * delta);
    NcggaTauPoint p;
    p.val_up = 0.5 * (raw_up + su);
    p.val_dn = 0.5 * (raw_dn + sd);
    p.pos_deriv_up = 0.5 * (1.0 + raw_up / su);
    p.pos_deriv_dn = 0.5 * (1.0 + raw_dn / sd);
    p.tau_up = (1.0 - w) * p.val_up + w * 0.5 * tau_trace;
    p.tau_dn = (1.0 - w) * p.val_dn;
    return p;
}
} // namespace

void XC_Functional_Libxc::gradcorr_ncgga_sf_libxc(const std::vector<int>& func_id,
                                                  const std::size_t nrxx,
                                                  const double tpiba,
                                                  const Charge* const chr,
                                                  const std::map<int, double>* scaling_factor,
                                                  const double hybrid_alpha,
                                                  const double hse_omega,
                                                  std::vector<double>& stress_gga)
{
    constexpr int nspin = 2;
    stress_gga.assign(9, 0.0);

    std::vector<xc_func_type> funcs = XC_Functional_Libxc::init_func(func_id, XC_POLARIZED, hybrid_alpha, hse_omega);
    bool has_gga = false;
    for (const xc_func_type& func: funcs)
    {
        has_gga = has_gga || func.info->family == XC_FAMILY_GGA || func.info->family == XC_FAMILY_HYB_GGA;
    }
    if (!has_gga)
    {
        XC_Functional_Libxc::finish_func(funcs);
        return;
    }

    // This is the same forward graph used by v_xc_libxc: the local spin map,
    // FFT gradients of the mapped densities, and the sigma invariants are constructed
    // once and shared by all Libxc components.
    const XC_Functional_Libxc::NclSfDiscreteData sf_data
        = XC_Functional_Libxc::make_ncl_sf_discrete_data(nrxx, tpiba, chr, true);
    const std::vector<double>& rho = sf_data.rho;
    const std::vector<double> sigma = XC_Functional_Libxc::convert_sigma(sf_data.spin_gradient);
    std::vector<double> aggregate_dsigma(3 * nrxx, 0.0);

    for (xc_func_type& func: funcs)
    {
        if (func.info->family != XC_FAMILY_GGA && func.info->family != XC_FAMILY_HYB_GGA)
        {
            continue;
        }

        constexpr double rho_threshold = 1.0e-6;
        constexpr double grho_threshold = 1.0e-10;
        xc_func_set_dens_threshold(&func, rho_threshold);
        const std::vector<double> sgn
            = XC_Functional_Libxc::cal_sgn(rho_threshold, grho_threshold, func, nspin, nrxx, rho, sigma);
        std::vector<double> exc(nrxx);
        std::vector<double> vrho(nspin * nrxx);
        std::vector<double> vsigma(3 * nrxx);
        constexpr int nr_batch_size = 1024;
#ifdef _OPENMP
#pragma omp parallel for schedule(static, nr_batch_size)
#endif
        for (int ir_start = 0; ir_start < static_cast<int>(nrxx); ir_start += nr_batch_size)
        {
            const int ir_end = std::min(ir_start + nr_batch_size, static_cast<int>(nrxx));
            const int nrxx_thread = ir_end - ir_start;
            xc_gga_exc_vxc(&func,
                           nrxx_thread,
                           rho.data() + ir_start * nspin,
                           sigma.data() + ir_start * 3,
                           exc.data() + ir_start,
                           vrho.data() + ir_start * nspin,
                           vsigma.data() + ir_start * 3);
        }

        double factor = 1.0;
        if (scaling_factor != nullptr)
        {
            const std::map<int, double>::const_iterator entry = scaling_factor->find(func.info->number);
            if (entry != scaling_factor->end())
            {
                factor = entry->second;
            }
        }
        for (std::size_t ir = 0; ir < nrxx; ++ir)
        {
            const std::size_t sigma_index = 3 * ir;
            aggregate_dsigma[sigma_index]
                += factor * vsigma[sigma_index] * sgn[ir * nspin];
            aggregate_dsigma[sigma_index + 1]
                += factor * vsigma[sigma_index + 1] * sgn[ir * nspin] * sgn[ir * nspin + 1];
            aggregate_dsigma[sigma_index + 2]
                += factor * vsigma[sigma_index + 2] * sgn[ir * nspin + 1];
        }
    }

    // For g_s = G_h N_s(x), a reciprocal-metric variation at fixed real-grid
    // density values changes G_h while holding N_s(x) fixed. The gradient-metric
    // contribution is sum_s h_s,l g_s,m, with h_s = df/dg_s built from the
    // accumulated vsigma.
#ifdef _OPENMP
#pragma omp parallel
    {
        std::vector<double> local_stress(9, 0.0);
#pragma omp for schedule(static, 512)
        for (std::size_t ir = 0; ir < nrxx; ++ir)
        {
            const std::size_t sigma_index = 3 * ir;
            const ModuleBase::Vector3<double>& grad_up = sf_data.spin_gradient[0][ir];
            const ModuleBase::Vector3<double>& grad_down = sf_data.spin_gradient[1][ir];
            const ModuleBase::Vector3<double> h_up
                = ModuleBase::e2
                  * (2.0 * aggregate_dsigma[sigma_index] * grad_up + aggregate_dsigma[sigma_index + 1] * grad_down);
            const ModuleBase::Vector3<double> h_down
                = ModuleBase::e2
                  * (2.0 * aggregate_dsigma[sigma_index + 2] * grad_down + aggregate_dsigma[sigma_index + 1] * grad_up);
            const double grad_up_component[3] = {grad_up.x, grad_up.y, grad_up.z};
            const double grad_down_component[3] = {grad_down.x, grad_down.y, grad_down.z};
            const double h_up_component[3] = {h_up.x, h_up.y, h_up.z};
            const double h_down_component[3] = {h_down.x, h_down.y, h_down.z};
            for (int l = 0; l < 3; ++l)
            {
                for (int m = 0; m <= l; ++m)
                {
                    local_stress[l * 3 + m]
                        += h_up_component[l] * grad_up_component[m] + h_down_component[l] * grad_down_component[m];
                }
            }
        }
#pragma omp critical(libxc_ncgga_stress_reduce)
        {
            for (int l = 0; l < 3; ++l)
            {
                for (int m = 0; m <= l; ++m)
                {
                    stress_gga[l * 3 + m] += local_stress[l * 3 + m];
                }
            }
        }
    }
#else
    for (std::size_t ir = 0; ir < nrxx; ++ir)
    {
        const std::size_t sigma_index = 3 * ir;
        const ModuleBase::Vector3<double>& grad_up = sf_data.spin_gradient[0][ir];
        const ModuleBase::Vector3<double>& grad_down = sf_data.spin_gradient[1][ir];
        const ModuleBase::Vector3<double> h_up
            = ModuleBase::e2
              * (2.0 * aggregate_dsigma[sigma_index] * grad_up + aggregate_dsigma[sigma_index + 1] * grad_down);
        const ModuleBase::Vector3<double> h_down
            = ModuleBase::e2
              * (2.0 * aggregate_dsigma[sigma_index + 2] * grad_down + aggregate_dsigma[sigma_index + 1] * grad_up);
        const double grad_up_component[3] = {grad_up.x, grad_up.y, grad_up.z};
        const double grad_down_component[3] = {grad_down.x, grad_down.y, grad_down.z};
        const double h_up_component[3] = {h_up.x, h_up.y, h_up.z};
        const double h_down_component[3] = {h_down.x, h_down.y, h_down.z};
        for (int l = 0; l < 3; ++l)
        {
            for (int m = 0; m <= l; ++m)
            {
                stress_gga[l * 3 + m]
                    += h_up_component[l] * grad_up_component[m] + h_down_component[l] * grad_down_component[m];
            }
        }
    }
#endif

    XC_Functional_Libxc::finish_func(funcs);
}

// Gradient- and Laplacian-metric stress of the gga_grad=2 noncollinear
// meta-GGA LCA graph. The tau (kinetic) part of the stress is handled
// separately by stress_mgga, so only vsigma and vlapl enter here.
void XC_Functional_Libxc::gradcorr_ncl_meta_lca(const std::vector<int>& func_id,
                                                const std::size_t nrxx,
                                                const double tpiba,
                                                const Charge* const chr,
                                                const std::map<int, double>* scaling_factor,
                                                const double hybrid_alpha,
                                                const double hse_omega,
                                                std::vector<double>& stress_gga)
{
    constexpr int nspin = 2;
    stress_gga.assign(9, 0.0);

    const bool need_laplacian = XC_Functional::get_need_laplacian();
    const bool is_hybrid_mgga = (XC_Functional::get_func_type() == 5);

    // Same forward graph as v_xc_meta_nspin4_lca: mapped spin densities,
    // their gradients/Laplacian and the projected kinetic density.
    std::vector<ModuleXC::NcggaSpinMapPoint> spin_map(nrxx);
    std::vector<double> rho(nrxx * nspin);
    std::vector<double> tau(nrxx * nspin);
#ifdef _OPENMP
#pragma omp parallel for schedule(static, 1024)
#endif
    for (int ir = 0; ir < static_cast<int>(nrxx); ++ir)
    {
        const std::array<double, 3> magnetization
            = {{chr->rho[1][ir], chr->rho[2][ir], chr->rho[3][ir]}};
        const ModuleXC::NcggaRadialPoint radial
            = ModuleXC::make_ncgga_radial_point(magnetization, ModuleXC::ncgga_lca_radial_eta());
        spin_map[ir] = ModuleXC::make_ncgga_spin_map_point(
            chr->rho[0][ir] + chr->rho_core[ir], radial);
        rho[ir * nspin] = spin_map[ir].spin_density[0];
        rho[ir * nspin + 1] = spin_map[ir].spin_density[1];

        const double tau_trace = chr->kin_r[0][ir];
        double tau_proj = 0.0;
        // Use the C2-regularized direction u(m) = grad S_eta(m) (equals m/|m|
        // above the splice and vanishes smoothly at m=0). Its exact Jacobian
        // is used in the reverse, making the tau projection variational.
        for (int i = 0; i < 3; ++i)
        {
            tau_proj += radial.gradient[i] * chr->kin_r[i + 1][ir];
        }
        const double w = spin_map[ir].clip_derivative_a;
        const NcggaTauPoint tp = make_ncgga_tau_point(tau_trace, tau_proj, w);
        tau[ir * nspin] = tp.tau_up;
        tau[ir * nspin + 1] = tp.tau_dn;
    }

    std::vector<std::vector<ModuleBase::Vector3<double>>> gdr;
    std::vector<double> lapl;
    XC_Functional_Libxc::cal_gdr_and_lapl(nspin, nrxx, rho, tpiba, chr, gdr, lapl, need_laplacian);
    const std::vector<double> sigma = XC_Functional_Libxc::convert_sigma(gdr);

    // Low-density handling is delegated to Libxc's density threshold below.
    // The former hard sgn mask was not variational (its derivative was dropped
    // from the potential), so it is replaced by sgn == 1 everywhere.
    std::vector<double> sgn(nrxx * nspin, 1.0);

    std::vector<double> aggregate_dsigma(3 * nrxx, 0.0);
    std::vector<double> aggregate_vlapl(nspin * nrxx, 0.0);

    std::vector<xc_func_type> funcs
        = XC_Functional_Libxc::init_func(func_id, XC_POLARIZED, hybrid_alpha, hse_omega);
    for (xc_func_type& func : funcs)
    {
        // Let Libxc apply a smooth low-density cutoff consistently to the
        // energy and its derivatives.
        xc_func_set_dens_threshold(&func, 1.0e-8);
        std::vector<double> exc(nrxx);
        std::vector<double> vrho(nspin * nrxx);
        std::vector<double> vsigma(3 * nrxx);
        std::vector<double> vlapl(nspin * nrxx, 0.0);

        constexpr int nr_batch_size = 1024;
        if (func.info->family == XC_FAMILY_MGGA || func.info->family == XC_FAMILY_HYB_MGGA)
        {
            std::vector<double> vtau(nspin * nrxx);
#ifdef _OPENMP
#pragma omp parallel for schedule(static, nr_batch_size)
#endif
            for (int ir_start = 0; ir_start < static_cast<int>(nrxx); ir_start += nr_batch_size)
            {
                const int ir_end = std::min(ir_start + nr_batch_size, static_cast<int>(nrxx));
                const int nrxx_thread = ir_end - ir_start;
                xc_mgga_exc_vxc(&func,
                                nrxx_thread,
                                rho.data() + ir_start * nspin,
                                sigma.data() + ir_start * 3,
                                lapl.data() + ir_start * nspin,
                                tau.data() + ir_start * nspin,
                                exc.data() + ir_start,
                                vrho.data() + ir_start * nspin,
                                vsigma.data() + ir_start * 3,
                                vlapl.data() + ir_start * nspin,
                                vtau.data() + ir_start * nspin);
            }
        }
        else if (func.info->family == XC_FAMILY_GGA || func.info->family == XC_FAMILY_HYB_GGA)
        {
#ifdef _OPENMP
#pragma omp parallel for schedule(static, nr_batch_size)
#endif
            for (int ir_start = 0; ir_start < static_cast<int>(nrxx); ir_start += nr_batch_size)
            {
                const int ir_end = std::min(ir_start + nr_batch_size, static_cast<int>(nrxx));
                const int nrxx_thread = ir_end - ir_start;
                xc_gga_exc_vxc(&func,
                               nrxx_thread,
                               rho.data() + ir_start * nspin,
                               sigma.data() + ir_start * 3,
                               exc.data() + ir_start,
                               vrho.data() + ir_start * nspin,
                               vsigma.data() + ir_start * 3);
            }
        }
        else
        {
            continue;
        }

        double factor = 1.0;
        if (scaling_factor != nullptr)
        {
            const std::map<int, double>::const_iterator entry = scaling_factor->find(func.info->number);
            if (entry != scaling_factor->end())
            {
                factor = entry->second;
            }
        }
        if (is_hybrid_mgga && func.info->number == XC_MGGA_X_SCAN)
        {
            factor *= (1.0 - hybrid_alpha);
        }

        for (std::size_t ir = 0; ir < nrxx; ++ir)
        {
            const std::size_t sigma_index = 3 * ir;
            aggregate_dsigma[sigma_index]
                += factor * vsigma[sigma_index] * sgn[ir * nspin];
            aggregate_dsigma[sigma_index + 1]
                += factor * vsigma[sigma_index + 1] * sgn[ir * nspin] * sgn[ir * nspin + 1];
            aggregate_dsigma[sigma_index + 2]
                += factor * vsigma[sigma_index + 2] * sgn[ir * nspin + 1];
            aggregate_vlapl[ir * nspin] += factor * vlapl[ir * nspin] * sgn[ir * nspin];
            aggregate_vlapl[ir * nspin + 1] += factor * vlapl[ir * nspin + 1] * sgn[ir * nspin + 1];
        }
    }
    XC_Functional_Libxc::finish_func(funcs);

    // Gradient-metric stress: sigma_lm += h_up,l g_up,m + h_down,l g_down,m.
#ifdef _OPENMP
#pragma omp parallel
    {
        std::vector<double> local_stress(9, 0.0);
#pragma omp for schedule(static, 512)
        for (std::size_t ir = 0; ir < nrxx; ++ir)
        {
            const std::size_t sigma_index = 3 * ir;
            const ModuleBase::Vector3<double>& grad_up = gdr[0][ir];
            const ModuleBase::Vector3<double>& grad_down = gdr[1][ir];
            const ModuleBase::Vector3<double> h_up
                = ModuleBase::e2
                  * (2.0 * aggregate_dsigma[sigma_index] * grad_up
                     + aggregate_dsigma[sigma_index + 1] * grad_down);
            const ModuleBase::Vector3<double> h_down
                = ModuleBase::e2
                  * (2.0 * aggregate_dsigma[sigma_index + 2] * grad_down
                     + aggregate_dsigma[sigma_index + 1] * grad_up);
            const double grad_up_component[3] = {grad_up.x, grad_up.y, grad_up.z};
            const double grad_down_component[3] = {grad_down.x, grad_down.y, grad_down.z};
            const double h_up_component[3] = {h_up.x, h_up.y, h_up.z};
            const double h_down_component[3] = {h_down.x, h_down.y, h_down.z};
            for (int l = 0; l < 3; ++l)
            {
                for (int m = 0; m <= l; ++m)
                {
                    local_stress[l * 3 + m]
                        += h_up_component[l] * grad_up_component[m]
                           + h_down_component[l] * grad_down_component[m];
                }
            }
        }
#pragma omp critical(libxc_ncl_meta_stress_reduce)
        {
            for (int l = 0; l < 3; ++l)
            {
                for (int m = 0; m <= l; ++m)
                {
                    stress_gga[l * 3 + m] += local_stress[l * 3 + m];
                }
            }
        }
    }
#else
    for (std::size_t ir = 0; ir < nrxx; ++ir)
    {
        const std::size_t sigma_index = 3 * ir;
        const ModuleBase::Vector3<double>& grad_up = gdr[0][ir];
        const ModuleBase::Vector3<double>& grad_down = gdr[1][ir];
        const ModuleBase::Vector3<double> h_up
            = ModuleBase::e2
              * (2.0 * aggregate_dsigma[sigma_index] * grad_up
                 + aggregate_dsigma[sigma_index + 1] * grad_down);
        const ModuleBase::Vector3<double> h_down
            = ModuleBase::e2
              * (2.0 * aggregate_dsigma[sigma_index + 2] * grad_down
                 + aggregate_dsigma[sigma_index + 1] * grad_up);
        const double grad_up_component[3] = {grad_up.x, grad_up.y, grad_up.z};
        const double grad_down_component[3] = {grad_down.x, grad_down.y, grad_down.z};
        const double h_up_component[3] = {h_up.x, h_up.y, h_up.z};
        const double h_down_component[3] = {h_down.x, h_down.y, h_down.z};
        for (int l = 0; l < 3; ++l)
        {
            for (int m = 0; m <= l; ++m)
            {
                stress_gga[l * 3 + m]
                    += h_up_component[l] * grad_up_component[m]
                       + h_down_component[l] * grad_down_component[m];
            }
        }
    }
#endif

    // Laplacian-metric stress (same spectral form used by the collinear
    // v_xc_meta stress path), applied to each mapped spin density.
    if (need_laplacian)
    {
        const int ng = chr->rhopw->npw;
        const double tpiba2 = tpiba * tpiba;
        std::vector<std::complex<double>> rho_g(chr->rhopw->nmaxgr);
        std::vector<std::complex<double>> vlapl_g(chr->rhopw->nmaxgr);

        for (int is = 0; is < nspin; ++is)
        {
            for (std::size_t ir = 0; ir < nrxx; ++ir)
            {
                rho_g[ir] = std::complex<double>(rho[ir * nspin + is], 0.0);
                vlapl_g[ir] = std::complex<double>(aggregate_vlapl[ir * nspin + is], 0.0);
            }
            chr->rhopw->real2recip(rho_g.data(), rho_g.data());
            chr->rhopw->real2recip(vlapl_g.data(), vlapl_g.data());
            for (int l = 0; l < 3; ++l)
            {
                for (int m = 0; m <= l; ++m)
                {
                    double sum = 0.0;
                    for (int ig = 0; ig < ng; ++ig)
                    {
                        const double g_prod = chr->rhopw->gcar[ig][l] * chr->rhopw->gcar[ig][m] * tpiba2;
                        sum += g_prod
                               * (rho_g[ig].real() * vlapl_g[ig].real()
                                  + rho_g[ig].imag() * vlapl_g[ig].imag());
                    }
                    stress_gga[l * 3 + m]
                        -= 2.0 * static_cast<double>(chr->rhopw->nxyz) * ModuleBase::e2 * sum;
                }
            }
        }
    }
}

std::tuple<double,double,ModuleBase::matrix> XC_Functional_Libxc::v_xc_libxc(		// Peize Lin update for nspin==4 at 2023.01.14
        const std::vector<int> &func_id,
        const int &nrxx, // number of real-space grid
        const double &omega, // volume of cell
        const double tpiba,
        const Charge* const chr,
        const int nspin_in,
        const bool domag,
        const bool domag_z,
        const std::map<int, double>* scaling_factor,
        const double hybrid_alpha,
        const double hse_omega)
{
    ModuleBase::TITLE("XC_Functional_Libxc","v_xc_libxc");
    ModuleBase::timer::start("XC_Functional_Libxc","v_xc_libxc");

    const int nspin =
        (nspin_in == 1 || ( nspin_in ==4 && !domag && !domag_z))
        ? 1 : 2;

    // For nspin=4 with noncollinear magnetism, gga_grad=2 selects the
    // regularized mapped-density local-collinear graph; gga_grad=0/1 keeps the
    // original collinear algorithm.
    const bool has_mag = domag || domag_z;
    const bool use_lca = (nspin_in == 4) && has_mag && PARAM.inp.gga_grad == 2;

    //----------------------------------------------------------
    // xc_func_type is defined in Libxc package
    // to understand the usage of xc_func_type,
    // use can check on website, for example:
    // https://www.tddft.org/programs/libxc/manual/libxc-5.1.x/
    //----------------------------------------------------------

    std::vector<xc_func_type> funcs = XC_Functional_Libxc::init_func(
        /* func_id = */ func_id, 
        /* xc_polarized = */ (1==nspin) ? XC_UNPOLARIZED : XC_POLARIZED,
        /* hybrid_alpha = */ hybrid_alpha,
        /* hse_omega = */ hse_omega);

    const bool is_gga = [&funcs]()
    {
        for( xc_func_type &func : funcs )
        {
            switch( func.info->family )
            {
                case XC_FAMILY_GGA:
                case XC_FAMILY_HYB_GGA:
                    return true;
            }
        }
        return false;
    }();

    // converting rho
    std::vector<double> rho;
    std::vector<double> amag;
    XC_Functional_Libxc::NclSfDiscreteData sf_data;
    // Use the explicit `nspin_in` argument rather than PARAM.inp.nspin so
    // that unit tests calling this routine directly (with nspin_in=1/2 while
    // PARAM.inp.nspin keeps its default) take the collinear conversion path.
    if(nspin_in == 1 || nspin_in == 2)
    {
        rho = XC_Functional_Libxc::convert_rho(nspin, nrxx, chr);
    }
    else if(use_lca)
    {
        // gga_grad=2 uses one complete local map for both the Libxc density
        // input and the mapped-density FFT-gradient graph. LDA-only functionals
        // need the same local map but do not pay for gradients.
        sf_data = XC_Functional_Libxc::make_ncl_sf_discrete_data(nrxx, tpiba, chr, is_gga);
        rho = sf_data.rho;
    }
    else
    {
        std::tuple<std::vector<double>,std::vector<double>> rho_amag = XC_Functional_Libxc::convert_rho_amag_nspin4(nspin, nrxx, chr);
        rho = std::get<0>(std::move(rho_amag));
        amag = std::get<1>(std::move(rho_amag));
    }

    std::vector<std::vector<ModuleBase::Vector3<double>>> gdr;
    std::vector<double> sigma;
    if(is_gga)
    {
        if(use_lca)
        {
            gdr = sf_data.spin_gradient;
        }
        else
        {
            gdr = XC_Functional_Libxc::cal_gdr(nspin, nrxx, rho, tpiba, chr);
        }
        sigma = XC_Functional_Libxc::convert_sigma(gdr);
    }

    double etxc = 0.0;
    double vtxc = 0.0;
    ModuleBase::matrix v(use_lca ? 4 : nspin, nrxx);
    std::vector<double> sf_drho;
    std::vector<double> sf_dsigma;
    if(use_lca)
    {
        sf_drho.assign(nrxx * nspin, 0.0);
        if(is_gga)
        {
            sf_dsigma.assign(nrxx * 3, 0.0);
        }
    }

    for( xc_func_type &func : funcs )
    {
        // thresholds: same convention as Quantum ESPRESSO's libxc interface
        // (XClib/xc_wrapper_gga.f90): exc and vrho are evaluated down to
        // rho_threshold_lda, while only the vsigma (gradient) term is
        // suppressed below rho_threshold_gga / grho_threshold_gga
        constexpr double rho_threshold_lda = 1E-10;
        constexpr double rho_threshold_gga = 1E-6;
        constexpr double grho_threshold_gga = 1E-10;

        // Keep the regularized mode's weighted-energy contract. The legacy
        // path uses upstream's separate density and gradient cutoffs.
        xc_func_set_dens_threshold(&func, use_lca ? rho_threshold_gga : rho_threshold_lda);

        // sgn for threshold masks
        const std::pair<std::vector<double>,std::vector<double>> sgn = XC_Functional_Libxc::cal_sgn_vxc(
            rho_threshold_lda, rho_threshold_gga, grho_threshold_gga, func, nspin, nrxx, rho, sigma);
        const std::vector<double> energy_mask = use_lca
            ? XC_Functional_Libxc::cal_sgn(rho_threshold_gga, grho_threshold_gga, func, nspin, nrxx, rho, sigma)
            : sgn.first;

        std::vector<double> exc   ( nrxx                    );
        std::vector<double> vrho  ( nrxx * nspin            );
        std::vector<double> vsigma( nrxx * ((1==nspin)?1:3) );

        ModuleBase::timer::start("Libxc","xc_lda/gga_exc_vxc");
        switch( func.info->family )
        {
            case XC_FAMILY_LDA:
            {
                constexpr int nr_batch_size = 1024;
                #ifdef _OPENMP
                #pragma omp parallel for schedule(static, nr_batch_size)
                #endif
                for( int ir_start = 0; ir_start < nrxx; ir_start += nr_batch_size )
                {
                    const int ir_end = std::min(ir_start + nr_batch_size, nrxx);
                    const int nrxx_thread = ir_end - ir_start;
                    xc_lda_exc_vxc(
                        &func,
                        nrxx_thread,
                        rho.data() + ir_start * nspin,
                        exc.data() + ir_start,
                        vrho.data() + ir_start * nspin );
                }
                break;
            }
            case XC_FAMILY_GGA:
            case XC_FAMILY_HYB_GGA:
            {
                constexpr int nr_batch_size = 1024;
                #ifdef _OPENMP
                #pragma omp parallel for schedule(static, nr_batch_size)
                #endif
                for( int ir_start = 0; ir_start < nrxx; ir_start += nr_batch_size )
                {
                    const int ir_end = std::min(ir_start + nr_batch_size, nrxx);
                    const int nrxx_thread = ir_end - ir_start;
                    xc_gga_exc_vxc(
                        &func,
                        nrxx_thread,
                        rho.data() + ir_start * nspin,
                        sigma.data() + ir_start * ((1==nspin)?1:3),
                        exc.data() + ir_start,
                        vrho.data() + ir_start * nspin,
                        vsigma.data() + ir_start * ((1==nspin)?1:3) );
                }
                break;
            }
            default:
            {
                throw std::domain_error("func.info->family ="+std::to_string(func.info->family)
                    +" unfinished in "+std::string(__FILE__)+" line "+std::to_string(__LINE__));
        
            }
        }
        ModuleBase::timer::end("Libxc","xc_lda/gga_exc_vxc");

        // added by jghan, 2024-10-10
        double factor = 1.0;
        if( scaling_factor )
        {
            auto pair_factor = scaling_factor->find(func.info->number);
            if( pair_factor != scaling_factor->end() )
                { factor = pair_factor->second; }
        }

        // time factor is added by jghan, 2024-10-10
        etxc += XC_Functional_Libxc::convert_etxc(nspin, nrxx, energy_mask, rho, exc) * factor;
        if(use_lca)
        {
            for(std::size_t ir = 0; ir < nrxx; ++ir)
            {
                sf_drho[ir * nspin] += factor * vrho[ir * nspin] * energy_mask[ir * nspin];
                sf_drho[ir * nspin + 1] += factor * vrho[ir * nspin + 1] * energy_mask[ir * nspin + 1];
                if(is_gga)
                {
                    const std::size_t sigma_index = 3 * ir;
                    sf_dsigma[sigma_index] += factor * vsigma[sigma_index] * energy_mask[ir * nspin];
                    sf_dsigma[sigma_index + 1] += factor * vsigma[sigma_index + 1]
                        * energy_mask[ir * nspin] * energy_mask[ir * nspin + 1];
                    sf_dsigma[sigma_index + 2] += factor * vsigma[sigma_index + 2] * energy_mask[ir * nspin + 1];
                }
            }
        }
        else
        {
            const std::pair<double,ModuleBase::matrix> vtxc_v = XC_Functional_Libxc::convert_vtxc_v(
                func, nspin, nrxx,
                sgn.first, sgn.second, rho, gdr,
                vrho, vsigma,
                tpiba, chr);
            vtxc += std::get<0>(vtxc_v) * factor;
            v += std::get<1>(vtxc_v) * factor;
        }
    } // end for( xc_func_type &func : funcs )

    if(use_lca)
    {
        v = XC_Functional_Libxc::reverse_ncl_sf_discrete(nrxx, sf_data, sf_drho, sf_dsigma, tpiba, chr);
        vtxc = 0.0;
        for(std::size_t ir = 0; ir < nrxx; ++ir)
        {
            for(int channel = 0; channel < 4; ++channel)
            {
                vtxc += v(channel, ir) * chr->rho[channel][ir];
            }
        }
    }
    else if(4==nspin_in)
    {
        v = XC_Functional_Libxc::convert_v_nspin4(nrxx, chr, amag, v);
    }

    //-------------------------------------------------
    // for MPI, reduce the exchange-correlation energy
    //-------------------------------------------------
    #ifdef __MPI
    Parallel_Reduce::reduce_pool(etxc);
    Parallel_Reduce::reduce_pool(vtxc);
    #endif

    etxc *= omega / chr->rhopw->nxyz;
    vtxc *= omega / chr->rhopw->nxyz;

    XC_Functional_Libxc::finish_func(funcs);

    ModuleBase::timer::end("XC_Functional_Libxc","v_xc_libxc");
    return std::make_tuple( etxc, vtxc, std::move(v) );
}


//the interface to libxc xc_mgga_exc_vxc(xc_func,n,rho,grho,laplrho,tau,e,v1,v2,v3,v4)
//xc_func : LIBXC data type, contains information on xc functional
//n: size of array, nspin*nnr
//rho,grho,laplrho: electron density, its gradient and laplacian
//tau(kin_r): kinetic energy density
//e: energy density
//v1-v4: derivative of energy density w.r.t rho, gradient, laplacian and tau
//v1 and v2 are combined to give v; v4 goes into vofk

//XC_POLARIZED, XC_UNPOLARIZED: internal flags used in LIBXC, denote the polarized(nspin=1) or unpolarized(nspin=2) calculations, definition can be found in xc.h from LIBXC

// Noncollinear (nspin=4) meta-GGA via the gga_grad=2 regularized projected
// local-collinear (LCA) map, extended with the kinetic density tau and the
// density Laplacian lapl = nabla^2 rho required by (r2)SCAN-L.
static std::tuple<double,double,ModuleBase::matrix,ModuleBase::matrix>
v_xc_meta_nspin4_lca(
    const std::vector<int> &func_id,
    const int &nrxx,
    const double &omega,
    const double tpiba,
    const Charge* const chr,
    const double hybrid_alpha,
    const double hse_omega)
{
    constexpr int nspin = 2;
    constexpr int nchannel = 4;

    double etxc = 0.0;
    ModuleBase::matrix v(nchannel, nrxx);
    ModuleBase::matrix vofk(nchannel, nrxx);

    const bool need_laplacian = XC_Functional::get_need_laplacian();
    const bool is_hybrid_mgga = (XC_Functional::get_func_type() == 5);

    // ---- forward: rho_sigma, grad, laplacian, tau from the LCA map ----
    std::vector<ModuleXC::NcggaSpinMapPoint> spin_map(nrxx);
    std::vector<double> rho(nrxx * nspin);
    std::vector<double> tau(nrxx * nspin);
    // Cached smooth_pos values/derivatives for the tau reverse chain rule.
    std::vector<double> tau_val_up(nrxx), tau_val_dn(nrxx);
    std::vector<double> tau_pos_deriv_up(nrxx), tau_pos_deriv_dn(nrxx);
#ifdef _OPENMP
#pragma omp parallel for schedule(static, 1024)
#endif
    for (int ir = 0; ir < nrxx; ++ir)
    {
        const std::array<double, 3> magnetization
            = {{chr->rho[1][ir], chr->rho[2][ir], chr->rho[3][ir]}};
        const ModuleXC::NcggaRadialPoint radial
            = ModuleXC::make_ncgga_radial_point(magnetization, ModuleXC::ncgga_lca_radial_eta());
        spin_map[ir] = ModuleXC::make_ncgga_spin_map_point(
            chr->rho[0][ir] + chr->rho_core[ir], radial);
        rho[ir * nspin] = spin_map[ir].spin_density[0];
        rho[ir * nspin + 1] = spin_map[ir].spin_density[1];

        // tau_s = (tau_trace +/- u(m) . tau_vec) / 4, u(m) = grad S_eta(m).
        // ABACUS stores kin_r = sum_s |grad psi_s|^2; libxc expects tau = |grad psi|^2/2.
        const double tau_trace = chr->kin_r[0][ir];
        double tau_proj = 0.0;
        // Use the C2-regularized direction u(m) = grad S_eta(m) (equals m/|m|
        // above the splice and vanishes smoothly at m=0). Its exact Jacobian
        // is used in the reverse, making the tau projection variational.
        for (int i = 0; i < 3; ++i)
        {
            tau_proj += radial.gradient[i] * chr->kin_r[i + 1][ir];
        }
        // Smoothly blend the tau projection into the saturated assignment using
        // the smooth clipping weight w = dc/da (0 unsaturated, 1 saturated),
        // matching the smooth density clipping and avoiding the old hard jump.
        const double w = spin_map[ir].clip_derivative_a;
        const NcggaTauPoint tp = make_ncgga_tau_point(tau_trace, tau_proj, w);
        tau[ir * nspin] = tp.tau_up;
        tau[ir * nspin + 1] = tp.tau_dn;
        tau_val_up[ir] = tp.val_up;
        tau_val_dn[ir] = tp.val_dn;
        tau_pos_deriv_up[ir] = tp.pos_deriv_up;
        tau_pos_deriv_dn[ir] = tp.pos_deriv_dn;
    }

    std::vector<std::vector<ModuleBase::Vector3<double>>> gdr;
    std::vector<double> lapl;
    XC_Functional_Libxc::cal_gdr_and_lapl(nspin, nrxx, rho, tpiba, chr, gdr, lapl, need_laplacian);
    const std::vector<double> sigma = XC_Functional_Libxc::convert_sigma(gdr);

    std::vector<double> drho(nrxx * nspin, 0.0);
    std::vector<double> dsigma(nrxx * 3, 0.0);
    std::vector<double> dtau(nrxx * nspin, 0.0);
    std::vector<double> dlapl(nrxx * nspin, 0.0);

    // Low-density handling is delegated to Libxc's density threshold below.
    // The former hard sgn mask was not variational (its derivative was dropped
    // from the potential), so it is replaced by sgn == 1 everywhere.
    std::vector<double> sgn(nrxx * nspin, 1.0);

    std::vector<xc_func_type> funcs = XC_Functional_Libxc::init_func(
        func_id, XC_POLARIZED, hybrid_alpha, hse_omega);

    for (xc_func_type &func : funcs)
    {
        // Let Libxc apply a smooth low-density cutoff consistently to the
        // energy and its derivatives.
        xc_func_set_dens_threshold(&func, 1.0e-8);
        std::vector<double> exc(nrxx);
        std::vector<double> vrho(nrxx * nspin);
        std::vector<double> vsigma(nrxx * 3);
        std::vector<double> vlapl(nrxx * nspin);
        std::vector<double> vtau(nrxx * nspin);

        constexpr int nr_batch_size = 1024;
#ifdef _OPENMP
#pragma omp parallel for schedule(static, nr_batch_size)
#endif
        for (int ir_start = 0; ir_start < nrxx; ir_start += nr_batch_size)
        {
            const int ir_end = std::min(ir_start + nr_batch_size, nrxx);
            const int nrxx_thread = ir_end - ir_start;
            xc_mgga_exc_vxc(
                &func,
                nrxx_thread,
                rho.data() + ir_start * nspin,
                sigma.data() + ir_start * 3,
                lapl.data() + ir_start * nspin,
                tau.data() + ir_start * nspin,
                exc.data() + ir_start,
                vrho.data() + ir_start * nspin,
                vsigma.data() + ir_start * 3,
                vlapl.data() + ir_start * nspin,
                vtau.data() + ir_start * nspin);
        }

        double factor = 1.0;
        if (is_hybrid_mgga && func.info->number == XC_MGGA_X_SCAN)
        {
            factor = (1.0 - hybrid_alpha);
        }

        for (int is = 0; is < nspin; ++is)
        {
#ifdef _OPENMP
#pragma omp parallel for reduction(+ : etxc) schedule(static, 256)
#endif
            for (int ir = 0; ir < nrxx; ++ir)
            {
                etxc += ModuleBase::e2 * factor * exc[ir] * rho[ir * nspin + is] * sgn[ir * nspin + is];
            }
        }

        for (int is = 0; is < nspin; ++is)
        {
#ifdef _OPENMP
#pragma omp parallel for schedule(static, 512)
#endif
            for (int ir = 0; ir < nrxx; ++ir)
            {
                const double sg = sgn[ir * nspin + is];
                drho[ir * nspin + is] += factor * vrho[ir * nspin + is] * sg;
                dtau[ir * nspin + is] += factor * vtau[ir * nspin + is] * sg;
                dlapl[ir * nspin + is] += factor * vlapl[ir * nspin + is] * sg;
            }
        }
#ifdef _OPENMP
#pragma omp parallel for schedule(static, 512)
#endif
        for (int ir = 0; ir < nrxx; ++ir)
        {
            dsigma[ir * 3] += factor * vsigma[ir * 3] * sgn[ir * nspin];
            dsigma[ir * 3 + 1]
                += factor * vsigma[ir * 3 + 1] * sgn[ir * nspin] * sgn[ir * nspin + 1];
            dsigma[ir * 3 + 2] += factor * vsigma[ir * 3 + 2] * sgn[ir * nspin + 1];
        }
    }
    XC_Functional_Libxc::finish_func(funcs);

    // ---- reverse: map the two spin derivatives back to (n, mx, my, mz) ----
#ifdef _OPENMP
#pragma omp parallel for schedule(static, 512)
#endif
    for (int ir = 0; ir < nrxx; ++ir)
    {
        for (int channel = 0; channel < nchannel; ++channel)
        {
            v(channel, ir) = ModuleBase::e2
                             * (spin_map[ir].jacobian(0, channel) * drho[ir * nspin]
                                + spin_map[ir].jacobian(1, channel) * drho[ir * nspin + 1]);
        }
    }

    std::vector<ModuleBase::Vector3<double>> h_up(nrxx);
    std::vector<ModuleBase::Vector3<double>> h_down(nrxx);
#ifdef _OPENMP
#pragma omp parallel for schedule(static, 512)
#endif
    for (int ir = 0; ir < nrxx; ++ir)
    {
        h_up[ir] = ModuleBase::e2
                   * (2.0 * dsigma[ir * 3] * gdr[0][ir] + dsigma[ir * 3 + 1] * gdr[1][ir]);
        h_down[ir] = ModuleBase::e2
                     * (2.0 * dsigma[ir * 3 + 2] * gdr[1][ir] + dsigma[ir * 3 + 1] * gdr[0][ir]);
    }
    std::vector<double> div_up(nrxx);
    std::vector<double> div_down(nrxx);
    XC_Functional::grad_dot(h_up.data(), div_up.data(), chr->rhopw, tpiba);
    XC_Functional::grad_dot(h_down.data(), div_down.data(), chr->rhopw, tpiba);
#ifdef _OPENMP
#pragma omp parallel for schedule(static, 512)
#endif
    for (int ir = 0; ir < nrxx; ++ir)
    {
        for (int channel = 0; channel < nchannel; ++channel)
        {
            v(channel, ir) -= spin_map[ir].jacobian(0, channel) * div_up[ir]
                              + spin_map[ir].jacobian(1, channel) * div_down[ir];
        }
    }

    // laplacian term: v += e2 * J * nabla^2(vlapl_sigma). Use the same
    // spectral operator as the energy (variational consistency); an FD kernel
    // is only allowed if it is also used in the energy and stress.
    if (need_laplacian)
    {
        const int ng = chr->rhopw->npw;
        const double tpiba2 = tpiba * tpiba;
        std::vector<double> lap_r(nrxx);
        std::vector<std::complex<double>> lap_g(ng);
        std::vector<double> lapv(nrxx * nspin, 0.0);
        for (int is = 0; is < nspin; ++is)
        {
            for (int ir = 0; ir < nrxx; ++ir)
            {
                lap_r[ir] = dlapl[ir * nspin + is];
            }
            chr->rhopw->real2recip(lap_r.data(), lap_g.data());
            for (int ig = 0; ig < ng; ++ig)
            {
                double g2 = 0.0;
                for (int i = 0; i < 3; ++i)
                {
                    g2 += chr->rhopw->gcar[ig][i] * chr->rhopw->gcar[ig][i];
                }
                lap_g[ig] *= -g2 * tpiba2;
            }
            chr->rhopw->recip2real(lap_g.data(), lap_r.data());
            for (int ir = 0; ir < nrxx; ++ir)
            {
                lapv[ir * nspin + is] = lap_r[ir];
            }
        }
#ifdef _OPENMP
#pragma omp parallel for schedule(static, 512)
#endif
        for (int ir = 0; ir < nrxx; ++ir)
        {
            for (int channel = 0; channel < nchannel; ++channel)
            {
                v(channel, ir) += ModuleBase::e2
                                  * (spin_map[ir].jacobian(0, channel) * lapv[ir * nspin]
                                     + spin_map[ir].jacobian(1, channel) * lapv[ir * nspin + 1]);
            }
        }
    }

    // Tau potential and density chain-rule terms. The forward tau_s is a smooth
    // function of T = tau_trace, P = u(m).tau_vec and the smooth saturation
    // weight w = dc/da:
    //   tau_up = (1-w)*smooth_pos((T+P)/4) + w*T/2,
    //   tau_dn = (1-w)*smooth_pos((T-P)/4).
    // Effective derivatives in Ry units (e2 = 2):
    //   A = dE/dT = vu*((1-w)*s_u/2 + w) + vd*(1-w)*s_d/2,
    //   B = dE/dP = (1-w)*(vu*s_u - vd*s_d)/2,
    //   C = dE/dw = 2*(vu*(T/2 - val_u) - vd*val_d).
    // vofk = A*I + B*(m_hat.sigma); v gains B*(dP/dm) and C*(dw/drho, dw/dm).
#ifdef _OPENMP
#pragma omp parallel for schedule(static, 512)
#endif
    for (int ir = 0; ir < nrxx; ++ir)
    {
        const double vu = dtau[ir * nspin];
        const double vd = dtau[ir * nspin + 1];
        const double w = spin_map[ir].clip_derivative_a;
        const double omw = 1.0 - w;
        const double s_up = tau_pos_deriv_up[ir];
        const double s_dn = tau_pos_deriv_dn[ir];
        const double T = chr->kin_r[0][ir];
        const double A = vu * (omw * s_up * 0.5 + w) + vd * (omw * s_dn * 0.5);
        const double B = 0.5 * omw * (vu * s_up - vd * s_dn);
        const double C = 2.0 * (vu * (0.5 * T - tau_val_up[ir]) - vd * tau_val_dn[ir]);
        vofk(0, ir) = A;
        const auto& radial = spin_map[ir].radial;
        // The tau operator coefficient dual to kin_r[i+1] is dE/d(kin_r_vec_i)
        // = B * dP/d(kin_r_vec_i), and P = sum_i (grad S_eta)_i kin_r_vec_i
        // (forward tau_proj uses radial.gradient). Use radial.gradient here,
        // not radial.direction: they coincide only for |m| >= eta, while in
        // the C2 splice region |m| < eta the gradient is the exact dual.
        for (int i = 0; i < 3; ++i)
        {
            vofk(i + 1, ir) = B * radial.gradient[i];
        }
        // Chain rule through P = u(m).tau_vec (m derivative via Hessian of S_eta).
        const double kin_vec[3]
            = {chr->kin_r[1][ir], chr->kin_r[2][ir], chr->kin_r[3][ir]};
        for (int j = 0; j < 3; ++j)
        {
            double vj = 0.0;
            for (int i = 0; i < 3; ++i)
            {
                vj += radial.jacobian(i, j) * kin_vec[i];
            }
            v(j + 1, ir) += B * vj;
        }
        // Chain rule through the smooth saturation weight w(rho, m).
        if (C != 0.0)
        {
            v(0, ir) += C * spin_map[ir].clip_derivative2_a * spin_map[ir].density_sign;
            for (int j = 0; j < 3; ++j)
            {
                v(j + 1, ir) += C * spin_map[ir].clip_derivative2_r * radial.gradient[j];
            }
        }
    }

    double vtxc = 0.0;
#ifdef _OPENMP
#pragma omp parallel for collapse(2) reduction(+ : vtxc) schedule(static, 256)
#endif
    for (int channel = 0; channel < nchannel; ++channel)
    {
        for (int ir = 0; ir < nrxx; ++ir)
        {
            vtxc += v(channel, ir) * chr->rho[channel][ir];
        }
    }

#ifdef __MPI
    Parallel_Reduce::reduce_pool(etxc);
    Parallel_Reduce::reduce_pool(vtxc);
#endif
    etxc *= omega / chr->rhopw->nxyz;
    vtxc *= omega / chr->rhopw->nxyz;

    return std::make_tuple(etxc, vtxc, std::move(v), std::move(vofk));
}

// [etxc, vtxc, v, vofk] = XC_Functional::v_xc(...)
std::tuple<double,double,ModuleBase::matrix,ModuleBase::matrix> XC_Functional_Libxc::v_xc_meta(
    const std::vector<int> &func_id,
    const int &nrxx, // number of real-space grid
    const double &omega, // volume of cell
    const double tpiba,
    const Charge* const chr,
    const int nspin,
    const double hybrid_alpha,
    const double hse_omega)
{
    ModuleBase::TITLE("XC_Functional_Libxc","v_xc_meta");
    ModuleBase::timer::start("XC_Functional_Libxc","v_xc_meta");

    if (nspin == 4 && PARAM.inp.gga_grad == 2)
    {
        std::tuple<double,double,ModuleBase::matrix,ModuleBase::matrix> result
            = v_xc_meta_nspin4_lca(func_id, nrxx, omega, tpiba, chr, hybrid_alpha, hse_omega);
        ModuleBase::timer::end("XC_Functional_Libxc","v_xc_meta");
        return result;
    }

    // Noncollinear meta-GGA is only implemented by the LCA (gga_grad=2) graph.
    // Any other gga_grad would fall through to the collinear spin-channel code
    // below, which interprets the four rho components as four spin densities.
    if (nspin == 4)
    {
        ModuleBase::WARNING_QUIT(
            "v_xc_meta", "noncollinear meta-GGA is only implemented for gga_grad = 2");
    }

    //output of the subroutine
    double etxc = 0.0;
    double vtxc = 0.0;
    ModuleBase::matrix v(nspin,nrxx);
    ModuleBase::matrix vofk(nspin,nrxx);
    ModuleBase::matrix voflapl(nspin,nrxx);

    //----------------------------------------------------------
    // xc_func_type is defined in Libxc package
    // to understand the usage of xc_func_type,
    // use can check on website, for example:
    // https://www.tddft.org/programs/libxc/manual/libxc-5.1.x/
    //----------------------------------------------------------
    std::vector<xc_func_type> funcs = XC_Functional_Libxc::init_func(
        /* func_id = */ func_id, 
        /* xc_polarized = */ (1==nspin) ? XC_UNPOLARIZED:XC_POLARIZED,
        /* hybrid_alpha = */ hybrid_alpha,
        /* hse_omega = */ hse_omega);

    const std::vector<double> rho = XC_Functional_Libxc::convert_rho(nspin, nrxx, chr);
    const bool need_laplacian = XC_Functional::get_need_laplacian();
    std::vector<std::vector<ModuleBase::Vector3<double>>> gdr;
    std::vector<double> lapl;
    XC_Functional_Libxc::cal_gdr_and_lapl(nspin, nrxx, rho, tpiba, chr, gdr, lapl, need_laplacian);
    const std::vector<double> sigma = XC_Functional_Libxc::convert_sigma(gdr);

    //converting kin_r
    std::vector<double> kin_r;
    kin_r.resize(nrxx*nspin);
#ifdef _OPENMP
#pragma omp parallel for collapse(2) schedule(static, 1024)
#endif
    for( int is=0; is<nspin; ++is )
    {
        for( int ir=0; ir<nrxx; ++ir )
        {
            kin_r[ir*nspin+is] = chr->kin_r[is][ir] / 2.0;
        }
    }

    std::vector<double> exc    ( nrxx                    );
    std::vector<double> vrho   ( nrxx * nspin            );
    std::vector<double> vsigma ( nrxx * ((1==nspin)?1:3) );
    std::vector<double> vtau   ( nrxx * nspin            );
    std::vector<double> vlapl  ( nrxx * nspin            );

    // sgn for threshold mask
    std::vector<double> sgn( nrxx * nspin);
#ifdef _OPENMP
#pragma omp parallel for schedule(static, 1024)
#endif
    for(int i = 0; i < nrxx * nspin; ++i)
    {
        sgn[i] = 1.0;
    }

    // Low-density handling is delegated to Libxc's density threshold. The
    // former hard sgn mask was not variational; sgn stays 1 everywhere so the
    // energy and its derivatives correspond to the same discrete functional.

    for ( xc_func_type &func : funcs )
    {
        assert(func.info->family == XC_FAMILY_MGGA);
        xc_func_set_dens_threshold(&func, 1.0e-8);

        ModuleBase::timer::start("Libxc","xc_mgga_exc_vxc");
        constexpr int nr_batch_size = 1024;
        #ifdef _OPENMP
        #pragma omp parallel for schedule(static, nr_batch_size)
        #endif
        for( int ir_start = 0; ir_start < nrxx; ir_start += nr_batch_size )
        {
            const int ir_end = std::min(ir_start + nr_batch_size, nrxx);
            const int nrxx_thread = ir_end - ir_start;
            xc_mgga_exc_vxc(
                &func,
                nrxx_thread,
                rho.data() + ir_start * nspin,
                sigma.data() + ir_start * ((1==nspin)?1:3),
                lapl.data() + ir_start * nspin,
                kin_r.data() + ir_start * nspin,
                exc.data() + ir_start,
                vrho.data() + ir_start * nspin,
                vsigma.data() + ir_start * ((1==nspin)?1:3),
                vlapl.data() + ir_start * nspin,
                vtau.data() + ir_start * nspin);
        }
        ModuleBase::timer::end("Libxc","xc_mgga_exc_vxc");

        //process etxc
        for( int is=0; is!=nspin; ++is )
        {
#ifdef _OPENMP
#pragma omp parallel for reduction(+:etxc) schedule(static, 256)
#endif
            for( int ir=0; ir< nrxx; ++ir )
            {
#ifdef __EXX
                if (func.info->number == XC_MGGA_X_SCAN && XC_Functional::get_func_type() == 5)
                {
                    exc[ir] *= (1.0 - XC_Functional::get_hybrid_alpha());
                }
#endif
                etxc += ModuleBase::e2 * exc[ir] * rho[ir*nspin+is]  * sgn[ir*nspin+is];
            }
        }

        //process vtxc
#ifdef _OPENMP
#pragma omp parallel for collapse(2) reduction(+:vtxc) schedule(static, 256)
#endif
        for( int is=0; is<nspin; ++is )
        {
            for( int ir=0; ir< nrxx; ++ir )
            {
#ifdef __EXX
                if (func.info->number == XC_MGGA_X_SCAN && XC_Functional::get_func_type() == 5)
                {
                    vrho[ir*nspin+is] *= (1.0 - XC_Functional::get_hybrid_alpha());
                }
#endif
                const double v_tmp = ModuleBase::e2 * vrho[ir*nspin+is]  * sgn[ir*nspin+is];
                v(is,ir) += v_tmp;
                vtxc += v_tmp * chr->rho[is][ir];
            }
        }

        //process vsigma
        std::vector<std::vector<ModuleBase::Vector3<double>>> h(
            nspin,
            std::vector<ModuleBase::Vector3<double>>(nrxx) );
        if( 1==nspin )
        {
#ifdef _OPENMP
#pragma omp parallel for schedule(static, 1024)
#endif
            for( int ir=0; ir< nrxx; ++ir )
            {
#ifdef __EXX
                if (func.info->number == XC_MGGA_X_SCAN && XC_Functional::get_func_type() == 5)
                {
                    vsigma[ir] *= (1.0 - XC_Functional::get_hybrid_alpha());
                }
#endif
                h[0][ir] = 2.0 * gdr[0][ir] * vsigma[ir] * 2.0 * sgn[ir];
            }
        }
        else
        {
#ifdef _OPENMP
#pragma omp parallel for schedule(static, 64)
#endif
            for( int ir=0; ir< nrxx; ++ir )
            {
#ifdef __EXX
                if (func.info->number == XC_MGGA_X_SCAN && XC_Functional::get_func_type() == 5)
                {
                    vsigma[ir*3]   *= (1.0 - XC_Functional::get_hybrid_alpha());
                    vsigma[ir*3+1] *= (1.0 - XC_Functional::get_hybrid_alpha());
                    vsigma[ir*3+2] *= (1.0 - XC_Functional::get_hybrid_alpha());
                }
#endif
                h[0][ir] = 2.0 * (gdr[0][ir] * vsigma[ir*3  ] * sgn[ir*2  ] * 2.0
                                + gdr[1][ir] * vsigma[ir*3+1] * sgn[ir*2]   * sgn[ir*2+1]);
                h[1][ir] = 2.0 * (gdr[1][ir] * vsigma[ir*3+2] * sgn[ir*2+1] * 2.0
                                + gdr[0][ir] * vsigma[ir*3+1] * sgn[ir*2]   * sgn[ir*2+1]);
            }
        }

        // define two dimensional array dh [ nspin, nrxx ]
        std::vector<std::vector<double>> dh(nspin, std::vector<double>( nrxx));
        for( int is=0; is!=nspin; ++is )
        {
            XC_Functional::grad_dot( h[is].data(),
                dh[is].data(), chr->rhopw,
                tpiba);
        }

        double rvtxc = 0.0;
#ifdef _OPENMP
#pragma omp parallel for collapse(2) reduction(+:rvtxc) schedule(static, 256)
#endif
        for( int is=0; is<nspin; ++is )
        {
            for( int ir=0; ir< nrxx; ++ir )
            {
                // Use the valence-only density (chr->rho), not the total
                // density (rho, which includes the NLCC core charge). vtxc
                // must be \int v_xc * rho_valence so that the stress
                // decomposition -(etxc - vtxc)/omega + stress_cc stays
                // consistent; weighting the vsigma term by the total density
                // double-counts the core contribution and shifts the diagonal
                // analytical stress of meta-GGA + NLCC calculations.
                rvtxc += dh[is][ir] * chr->rho[is][ir];
                v(is,ir) -= dh[is][ir];
            }
        }
        vtxc -= rvtxc;

        //process vtau and vlapl
#ifdef _OPENMP
#pragma omp parallel for collapse(2) schedule(static, 1024)
#endif
        for( int is=0; is<nspin; ++is )
        {
            for( int ir=0; ir< nrxx; ++ir )
            {
#ifdef __EXX
                if (func.info->number == XC_MGGA_X_SCAN && XC_Functional::get_func_type() == 5)
                {
                    vtau[ir*nspin+is] *= (1.0 - XC_Functional::get_hybrid_alpha());
                    vlapl[ir*nspin+is] *= (1.0 - XC_Functional::get_hybrid_alpha());
                }
#endif
                vofk(is,ir) += vtau[ir*nspin+is]  * sgn[ir*nspin+is];
                voflapl(is,ir) += vlapl[ir*nspin+is] * sgn[ir*nspin+is];
            }
        }
    }

    // v_xc += nabla^2(vlapl) where vlapl = d(rho*eps_xc)/d(nabla^2 rho)
    if (need_laplacian)
    {
        const int ng = chr->rhopw->npw;
        const double tpiba2 = tpiba * tpiba;
        std::vector<double> lapl_r(nrxx);
        std::vector<std::complex<double>> lapl_g(ng);
        for (int is = 0; is < voflapl.nr; is++)
        {
            for (int ir = 0; ir < nrxx; ir++)
            {
                lapl_r[ir] = voflapl(is, ir);
            }
            chr->rhopw->real2recip(lapl_r.data(), lapl_g.data());
            for (int ig = 0; ig < ng; ig++)
            {
                double g2 = 0.0;
                for (int i = 0; i < 3; i++)
                {
                    g2 += chr->rhopw->gcar[ig][i] * chr->rhopw->gcar[ig][i];
                }
                lapl_g[ig] *= -g2 * tpiba2;
            }
            chr->rhopw->recip2real(lapl_g.data(), lapl_r.data());
            for (int ir = 0; ir < nrxx; ir++)
            {
                double vlapl_corr = ModuleBase::e2 * lapl_r[ir];
                v(is, ir) += vlapl_corr;
                vtxc += vlapl_corr * chr->rho[is][ir];
            }
        }
    }

    //-------------------------------------------------
    // for MPI, reduce the exchange-correlation energy
    //-------------------------------------------------
#ifdef __MPI
    Parallel_Reduce::reduce_pool(etxc);
    Parallel_Reduce::reduce_pool(vtxc);
#endif

    etxc *= omega / chr->rhopw->nxyz;
    vtxc *= omega / chr->rhopw->nxyz;

    XC_Functional_Libxc::finish_func(funcs);

    ModuleBase::timer::end("XC_Functional_Libxc","v_xc_meta");
    return std::make_tuple( etxc, vtxc, std::move(v), std::move(vofk) );
}

#endif
