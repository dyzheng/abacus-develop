#include "xc_ncgga_radial.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <stdexcept>

namespace ModuleXC
{

double NcggaRadialPoint::jacobian(const int row, const int column) const
{
    const double identity = (row == column) ? 1.0 : 0.0;
    return transverse_hessian * identity + (radial_hessian - transverse_hessian) * direction[row] * direction[column];
}

NcggaRadialPoint make_ncgga_radial_point(const std::array<double, 3>& magnetization, const double eta)
{
    if (!(eta > 0.0))
    {
        throw std::invalid_argument("noncollinear GGA radial eta must be positive");
    }

    NcggaRadialPoint point;
    const double magnitude = std::sqrt(magnetization[0] * magnetization[0] + magnetization[1] * magnetization[1]
                                       + magnetization[2] * magnetization[2]);
    if (magnitude == 0.0)
    {
        return point;
    }

    for (int component = 0; component < 3; ++component)
    {
        point.direction[component] = magnetization[component] / magnitude;
    }

    if (magnitude < eta)
    {
        const double x = magnitude / eta;
        const double x2 = x * x;
        const double x3 = x2 * x;
        point.value = eta * x3 * (3.0 * x2 - 8.0 * x + 6.0);
        point.transverse_hessian = x * (15.0 * x2 - 32.0 * x + 18.0) / eta;
        point.radial_hessian = x * (60.0 * x2 - 96.0 * x + 36.0) / eta;
    }
    else
    {
        point.value = magnitude;
        point.transverse_hessian = 1.0 / magnitude;
        point.radial_hessian = 0.0;
    }

    for (int component = 0; component < 3; ++component)
    {
        point.gradient[component] = point.transverse_hessian * magnetization[component];
    }
    return point;
}

double ncgga_lca_radial_eta()
{
    // Diagnostic override to study the stiffness of the C2 radial splice.
    const char* env = std::getenv("ABACUS_NCGGA_ETA");
    if (env != nullptr)
    {
        const double value = std::atof(env);
        if (value > 0.0)
        {
            return value;
        }
    }
    return 1.0e-3;
}

double NcggaSpinMapPoint::jacobian(const int spin, const int channel) const
{
    const double spin_sign = (spin == 0) ? 1.0 : -1.0;
    if (channel == 0)
    {
        // d(rho_spin)/dn = 0.5 * da/dn * (1 +/- dc/da); da/dn = density_sign.
        return 0.5 * density_sign * (1.0 + spin_sign * clip_derivative_a);
    }
    // d(rho_spin)/dm_j = 0.5 * (+/-) * dc/dr * dr/dm_j.
    return 0.5 * spin_sign * clip_derivative_r * radial.gradient[channel - 1];
}

NcggaSpinMapPoint make_ncgga_spin_map_point(const double total_density, const NcggaRadialPoint& radial)
{
    NcggaSpinMapPoint point;
    point.radial = radial;
    // Do not silently rectify a negative total density via |rho|: that flips
    // density_sign and hides an unphysical (diverged) density. Clamp to zero so
    // vacuum/negative regions map to zero spin densities with zero Jacobian.
    point.absolute_density = std::max(0.0, total_density);
    point.density_sign = total_density > 0.0 ? 1.0 : 0.0;
    point.saturated = !(radial.value < point.absolute_density);

    // Smooth clipping c = smooth_min(r, a) = r - srelu(r - a), where
    // srelu(z) = 0.5*(z + sqrt(z^2 + d^2)) and d = eps*(a+r) (scale-invariant).
    // Far from r=a this equals min(r,a) to O(eps^2); across r=a it removes the
    // hard kink so the potential Jacobian stays continuous.
    const double a = point.absolute_density;
    const double r = radial.value;
    const double z = r - a;
    // eps must be small enough that the far-field deviation ~eps^2*a/4 stays
    // below the collinear-limit (nspin4 vs nspin2) tolerance (~1e-10).
    constexpr double eps = 1.0e-6;
    const double d = eps * (a + r) + 1.0e-30;
    const double s = std::sqrt(z * z + d * d);
    const double c = r - 0.5 * (z + s);
    const double u = (z + eps * d) / s;
    const double v = (z - eps * d) / s;
    point.clipped_magnitude = std::max(0.0, c);
    point.clip_derivative_r = 0.5 * (1.0 - u);
    point.clip_derivative_a = 0.5 * (1.0 + v);
    // Second derivatives of c: w = c_a, dw/da = c_aa, dw/dr = c_ar.
    point.clip_derivative2_r = 0.5 * ((1.0 - eps * eps) - v * u) / s;
    point.clip_derivative2_a = 0.5 * ((-1.0 - eps * eps) + v * v) / s;
    point.spin_density[0] = 0.5 * (a + point.clipped_magnitude);
    point.spin_density[1] = 0.5 * (a - point.clipped_magnitude);
    return point;
}

} // namespace ModuleXC
