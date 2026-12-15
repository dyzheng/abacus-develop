#include "gtest/gtest.h"

#include <array>
#include <cmath>
#include <random>

#include "../xc_ncgga_radial.h"

namespace
{
double spin_comp(const double total_density, const std::array<double, 3>& m, const int spin, const double eta)
{
    const ModuleXC::NcggaRadialPoint rad = ModuleXC::make_ncgga_radial_point(m, eta);
    const ModuleXC::NcggaSpinMapPoint p = ModuleXC::make_ncgga_spin_map_point(total_density, rad);
    return p.spin_density[spin];
}
} // namespace

TEST(NcggaRadial, UnsaturatedMatchesHardMin)
{
    // r=0.1 << a=1.0, so the smooth clipping should reproduce min(r,a)=r.
    const double a = 1.0;
    const std::array<double, 3> m = {{0.0, 0.0, 0.1}};
    const double eta = 1.0e-3;
    const ModuleXC::NcggaRadialPoint rad = ModuleXC::make_ncgga_radial_point(m, eta);
    const ModuleXC::NcggaSpinMapPoint p = ModuleXC::make_ncgga_spin_map_point(a, rad);
    EXPECT_NEAR(p.spin_density[0], 0.5 * (a + 0.1), 1e-9);
    EXPECT_NEAR(p.spin_density[1], 0.5 * (a - 0.1), 1e-9);
    EXPECT_NEAR(p.jacobian(0, 0), 0.5, 1e-6);
    EXPECT_NEAR(p.jacobian(1, 0), 0.5, 1e-6);
    EXPECT_NEAR(p.jacobian(0, 3), 0.5, 1e-4);
    EXPECT_NEAR(p.jacobian(1, 3), -0.5, 1e-4);
}

TEST(NcggaRadial, SaturatedClampsToDensity)
{
    // |m| = 2 > a = 0.5: down density and its magnetization derivative vanish.
    const double a = 0.5;
    const std::array<double, 3> m = {{0.0, 0.0, 2.0}};
    const ModuleXC::NcggaRadialPoint rad = ModuleXC::make_ncgga_radial_point(m, 1.0e-3);
    const ModuleXC::NcggaSpinMapPoint p = ModuleXC::make_ncgga_spin_map_point(a, rad);
    EXPECT_TRUE(p.saturated);
    EXPECT_NEAR(p.spin_density[0], a, 1e-4);
    EXPECT_NEAR(p.spin_density[1], 0.0, 1e-4);
    EXPECT_NEAR(p.jacobian(0, 0), 1.0, 1e-3);
    EXPECT_NEAR(p.jacobian(1, 0), 0.0, 1e-3);
    EXPECT_NEAR(p.jacobian(0, 3), 0.0, 1e-3);
    EXPECT_NEAR(p.jacobian(1, 3), 0.0, 1e-3);
}

TEST(NcggaRadial, NegativeDensityClampsToZero)
{
    const double a = -1.0;
    const std::array<double, 3> m = {{0.0, 0.0, 0.5}};
    const ModuleXC::NcggaRadialPoint rad = ModuleXC::make_ncgga_radial_point(m, 1.0e-3);
    const ModuleXC::NcggaSpinMapPoint p = ModuleXC::make_ncgga_spin_map_point(a, rad);
    EXPECT_NEAR(p.spin_density[0], 0.0, 1e-12);
    EXPECT_NEAR(p.spin_density[1], 0.0, 1e-12);
    EXPECT_NEAR(p.jacobian(0, 0), 0.0, 1e-12);
    EXPECT_NEAR(p.jacobian(1, 0), 0.0, 1e-12);
}

TEST(NcggaRadial, HomogeneousDegreeOneOutsideSplice)
{
    // For |m| > eta the radial map is linear and the smooth clipping/positive
    // part are homogeneous degree 1, so rho_s(s*a, s*m) = s*rho_s(a, m). This
    // is what makes the mapped-density XC stress formula exact under strain
    // outside the |m| < eta C2 splice region.
    std::mt19937 gen(777);
    std::uniform_real_distribution<double> ud(0.0, 1.0);
    const double eta = 1.0e-3;
    int checked = 0;
    for (int trial = 0; trial < 4000; ++trial)
    {
        std::array<double, 3> m = {{ud(gen) * 2 - 1, ud(gen) * 2 - 1, ud(gen) * 2 - 1}};
        const double mmag = std::sqrt(m[0] * m[0] + m[1] * m[1] + m[2] * m[2]);
        if (mmag <= 2.0 * eta)
        {
            continue;
        }
        const double a = ud(gen) * 2.0 + 0.01;
        auto value = [&](const double scale, const int spin) {
            const std::array<double, 3> ms = {{m[0] * scale, m[1] * scale, m[2] * scale}};
            const ModuleXC::NcggaRadialPoint rad = ModuleXC::make_ncgga_radial_point(ms, eta);
            return ModuleXC::make_ncgga_spin_map_point(a * scale, rad).spin_density[spin];
        };
        for (const double scale : {0.5, 2.0})
        {
            for (int spin = 0; spin < 2; ++spin)
            {
                EXPECT_NEAR(value(scale, spin), scale * value(1.0, spin), 1e-12 * (1.0 + scale * a));
            }
        }
        ++checked;
    }
    EXPECT_GT(checked, 1000);
}

TEST(NcggaRadial, JacobianMatchesFiniteDifference)
{
    std::mt19937 gen(12345);
    std::uniform_real_distribution<double> ud(0.0, 1.0);
    const double h = 1e-7;
    for (const double eta : {1.0e-3, 1.0e-2})
    {
        for (int trial = 0; trial < 2000; ++trial)
        {
            std::array<double, 3> m = {{ud(gen) * 2 - 1, ud(gen) * 2 - 1, ud(gen) * 2 - 1}};
            const double rho = ud(gen) * 2.0 + 1e-3;
            const ModuleXC::NcggaRadialPoint rad = ModuleXC::make_ncgga_radial_point(m, eta);
            const ModuleXC::NcggaSpinMapPoint p = ModuleXC::make_ncgga_spin_map_point(rho, rad);
            for (int spin = 0; spin < 2; ++spin)
            {
                const double fd_rho
                    = (spin_comp(rho + h, m, spin, eta) - spin_comp(rho - h, m, spin, eta)) / (2.0 * h);
                EXPECT_NEAR(p.jacobian(spin, 0), fd_rho, 1e-5) << "rho spin=" << spin;
                for (int j = 0; j < 3; ++j)
                {
                    std::array<double, 3> mp = m;
                    std::array<double, 3> mm = m;
                    mp[j] += h;
                    mm[j] -= h;
                    const double fd
                        = (spin_comp(rho, mp, spin, eta) - spin_comp(rho, mm, spin, eta)) / (2.0 * h);
                    EXPECT_NEAR(p.jacobian(spin, j + 1), fd, 2e-4) << "m spin=" << spin << " j=" << j;
                }
            }
            // Second derivatives of the smooth clipping: w = clip_derivative_a,
            // dw/da = clip_derivative2_a, dw/dr = clip_derivative2_r. Skip the
            // ultra-narrow boundary layer where the smoothing width is smaller
            // than the finite-difference step.
            const bool away_from_boundary = std::abs(rad.value - rho) > 1.0e-3;
            if (away_from_boundary && rho - h > 0.0)
            {
                auto w_at_rho = [&](const double td) {
                    const ModuleXC::NcggaRadialPoint rt = ModuleXC::make_ncgga_radial_point(m, eta);
                    return ModuleXC::make_ncgga_spin_map_point(td, rt).clip_derivative_a;
                };
                const double fd_da = (w_at_rho(rho + h) - w_at_rho(rho - h)) / (2.0 * h);
                EXPECT_NEAR(p.clip_derivative2_a, fd_da, 1.0e-2 * (1.0 + std::abs(fd_da)));
            }
            const double mmag = std::sqrt(m[0] * m[0] + m[1] * m[1] + m[2] * m[2]);
            if (away_from_boundary && mmag > 2.0 * eta + h)
            {
                auto w_at_m = [&](const std::array<double, 3>& mv) {
                    const ModuleXC::NcggaRadialPoint rt = ModuleXC::make_ncgga_radial_point(mv, eta);
                    return ModuleXC::make_ncgga_spin_map_point(rho, rt).clip_derivative_a;
                };
                std::array<double, 3> mplus = m;
                std::array<double, 3> mminus = m;
                const double scale_p = (mmag + h) / mmag;
                const double scale_m = (mmag - h) / mmag;
                for (int k = 0; k < 3; ++k)
                {
                    mplus[k] *= scale_p;
                    mminus[k] *= scale_m;
                }
                const double fd_dr = (w_at_m(mplus) - w_at_m(mminus)) / (2.0 * h);
                EXPECT_NEAR(p.clip_derivative2_r, fd_dr, 1.0e-2 * (1.0 + std::abs(fd_dr)));
            }
        }
    }
}
