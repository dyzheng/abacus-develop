#include <cmath>

#include "../xc_functional.h"
#include "../libxc_abacus.h"
#include "gtest/gtest.h"
#include "xctest.h"
#include "../exx_info.h"
#include "xc3_mock.h"
#include "source_base/matrix.h"
#include "source_io/module_parameter/parameter.h"
#include "../../../source_base/parallel_reduce.h"

/************************************************
*  unit test of functionals
***********************************************/

// For more information of the functions, check the comment of xc_functional.h
// Three functions are tested:
// v_xc, the unified interface of LDA and GGA functionals
// v_xc_libxc, called by v_xc, when we use functionals from LIBXC
// v_xc_meta, unified interface of mGGA functionals

class XCTest_VXC : public XCTest
{
    protected:

        double et1 = 0, vt1 = 0;
        ModuleBase::matrix v1;

        double et2 = 0, vt2 = 0;
        ModuleBase::matrix v2;

        void SetUp()
        {
            // Define variables for parameters
            int nspin1 = 1;
            int nspin2 = 2;
            bool domag = false;
            bool domag_z = false;

            ModulePW::PW_Basis rhopw;
            UnitCell ucell;
            Charge chr;

            rhopw.nrxx = 5;
            rhopw.npw = 5;
            rhopw.nmaxgr = 5;
            rhopw.gcar = new ModuleBase::Vector3<double> [5];
            rhopw.nxyz = 1;

            ucell.tpiba = 1;
            ucell.magnet.lsign_ = true;
            elecstate::cal_ux(ucell, 4);
            ucell.omega = 1;

            chr.rhopw = &(rhopw);
            chr.rho = new double*[4];
            chr.rho[0] = new double[5];
            chr.rho[1] = new double[5];
            chr.rho[2] = new double[5];
            chr.rho[3] = new double[5];
            chr.rhog = new std::complex<double>*[2];
            chr.rhog[0] = new std::complex<double>[5];
            chr.rhog[1] = new std::complex<double>[5];

            chr.rho_core = new double[5];
            chr.rhog_core = new std::complex<double>[5];

            for(int i=0;i<5;i++)
            {
                chr.rho[0][i] = double(i);
                chr.rho[1][i] = 0.1*double(i);
                chr.rho[2][i] = chr.rho[0][i];
                chr.rho[3][i] = chr.rho[1][i];
                chr.rhog[0][i] = chr.rho[0][i];
                chr.rhog[1][i] = chr.rho[1][i];
                chr.rho_core[i] = 0;
                chr.rhog_core[i] = 0;
                rhopw.gcar[i]= 1;
            }

            XC_Functional::set_xc_type("PBE");

            const double hybrid_alpha = XC_Functional::get_hybrid_alpha();
            const double hse_omega = XC_Functional::get_hse_omega();
            std::tuple<double, double, ModuleBase::matrix> etxc_vtxc_v
                = XC_Functional::v_xc(rhopw.nrxx,&chr,&ucell,nspin1,domag,domag_z, 0, hybrid_alpha, hse_omega);
            et1 = std::get<0>(etxc_vtxc_v);
            vt1 = std::get<1>(etxc_vtxc_v);
            v1  = std::get<2>(etxc_vtxc_v);

            etxc_vtxc_v
                = XC_Functional::v_xc(rhopw.nrxx,&chr,&ucell,nspin2,domag,domag_z, 0, hybrid_alpha, hse_omega);
            et2 = std::get<0>(etxc_vtxc_v);
            vt2 = std::get<1>(etxc_vtxc_v);
            v2  = std::get<2>(etxc_vtxc_v);

        }
};

TEST_F(XCTest_VXC, set_xc_type)
{

    EXPECT_NEAR(et1,-22.58755058,1.0e-8);
    EXPECT_NEAR(vt1,-29.58544157,1.0e-8);
    EXPECT_NEAR(v1(0,0),0,1.0e-8);
    EXPECT_NEAR(v1(0,1),-2.10436858,1.0e-8);
    EXPECT_NEAR(v1(0,2),-2.635713084,1.0e-8);
    EXPECT_NEAR(v1(0,3),-3.005351752,1.0e-8);
    EXPECT_NEAR(v1(0,4),-3.298397892,1.0e-8);

    EXPECT_NEAR(et2,-28.97838368,1.0e-8);
    EXPECT_NEAR(vt2,-38.15420234,1.0e-8);
    EXPECT_NEAR(v2(0,0),0,1.0e-8);
    EXPECT_NEAR(v2(0,1),-2.560885436,1.0e-8);
    EXPECT_NEAR(v2(0,2),-3.219339115,1.0e-8);
    EXPECT_NEAR(v2(0,3),-3.678772816,1.0e-8);
    EXPECT_NEAR(v2(0,4),-4.043604077,1.0e-8);
    EXPECT_NEAR(v2(1,0),0,1.0e-8);
    EXPECT_NEAR(v2(1,1),-1.394281236,1.0e-8);
    EXPECT_NEAR(v2(1,2),-1.739033356,1.0e-8);
    EXPECT_NEAR(v2(1,3),-1.97506482,1.0e-8);
    EXPECT_NEAR(v2(1,4),-2.160374198,1.0e-8);

}

class XCTest_VXC_Libxc : public XCTest
{
    protected:

        double et1 = 0, vt1 = 0;
        ModuleBase::matrix v1;

        double et2 = 0, vt2 = 0;
        ModuleBase::matrix v2;

        void SetUp()
        {
            // Define variables for parameters
            int nspin1 = 1;
            int nspin2 = 2;
            bool domag = false;
            bool domag_z = false;

            ModulePW::PW_Basis rhopw;
            UnitCell ucell;
            Charge chr;

            rhopw.nrxx = 5;
            rhopw.npw = 5;
            rhopw.nmaxgr = 5;
            rhopw.gcar = new ModuleBase::Vector3<double> [5];
            rhopw.nxyz = 1;

            ucell.tpiba = 1;
            ucell.magnet.lsign_ = true;
            elecstate::cal_ux(ucell, 4);
            ucell.omega = 1;

            chr.rhopw = &(rhopw);
            chr.rho = new double*[4];
            chr.rho[0] = new double[5];
            chr.rho[1] = new double[5];
            chr.rho[2] = new double[5];
            chr.rho[3] = new double[5];
            chr.rhog = new std::complex<double>*[2];
            chr.rhog[0] = new std::complex<double>[5];
            chr.rhog[1] = new std::complex<double>[5];

            chr.rho_core = new double[5];
            chr.rhog_core = new std::complex<double>[5];

            for(int i=0;i<5;i++)
            {
                chr.rho[0][i] = double(i);
                chr.rho[1][i] = 0.1*double(i);
                chr.rho[2][i] = chr.rho[0][i];
                chr.rho[3][i] = chr.rho[1][i];
                chr.rhog[0][i] = chr.rho[0][i];
                chr.rhog[1][i] = chr.rho[1][i];
                chr.rho_core[i] = 0;
                chr.rhog_core[i] = 0;
                rhopw.gcar[i]= 1;
            }

            XC_Functional::set_xc_type("GGA_X_PBE+GGA_C_PBE");

            const double hybrid_alpha = XC_Functional::get_hybrid_alpha();
            const double hse_omega = XC_Functional::get_hse_omega();
            std::tuple<double, double, ModuleBase::matrix> etxc_vtxc_v
                = XC_Functional::v_xc(rhopw.nrxx,&chr,&ucell,nspin1,domag,domag_z, 0, hybrid_alpha, hse_omega);
            et1 = std::get<0>(etxc_vtxc_v);
            vt1 = std::get<1>(etxc_vtxc_v);
            v1  = std::get<2>(etxc_vtxc_v);

            etxc_vtxc_v
                = XC_Functional::v_xc(rhopw.nrxx,&chr,&ucell,nspin2,domag,domag_z, 0, hybrid_alpha, hse_omega);
            et2 = std::get<0>(etxc_vtxc_v);
            vt2 = std::get<1>(etxc_vtxc_v);
            v2  = std::get<2>(etxc_vtxc_v);

        }
};

TEST_F(XCTest_VXC_Libxc, set_xc_type)
{

    EXPECT_NEAR(et1,-22.58754423,1.0e-8);
    EXPECT_NEAR(vt1,-29.58543393,1.0e-8);
    EXPECT_NEAR(v1(0,0),0,1.0e-8);
    EXPECT_NEAR(v1(0,1),-2.104367948,1.0e-8);
    EXPECT_NEAR(v1(0,2),-2.635712365,1.0e-8);
    EXPECT_NEAR(v1(0,3),-3.005350979,1.0e-8);
    EXPECT_NEAR(v1(0,4),-3.298397079,1.0e-8);

    EXPECT_NEAR(et2,-28.97838189,1.0e-8);
    EXPECT_NEAR(vt2,-38.1541987,1.0e-8);
    EXPECT_NEAR(v2(0,0),0,1.0e-8);
    EXPECT_NEAR(v2(0,1),-2.560885532,1.0e-8);
    EXPECT_NEAR(v2(0,2),-3.219339294,1.0e-8);
    EXPECT_NEAR(v2(0,3),-3.678773042,1.0e-8);
    EXPECT_NEAR(v2(0,4),-4.043604335,1.0e-8);
    EXPECT_NEAR(v2(1,0),0,1.0e-8);
    EXPECT_NEAR(v2(1,1),-1.394276473,1.0e-8);
    EXPECT_NEAR(v2(1,2),-1.739027899,1.0e-8);
    EXPECT_NEAR(v2(1,3),-1.975058937,1.0e-8);
    EXPECT_NEAR(v2(1,4),-2.160368003,1.0e-8);

}

class XCTest_VXC_meta : public XCTest
{
    protected:

        double et1 = 0, vt1 = 0;
        ModuleBase::matrix v1,vtau1;

        double et2 = 0, vt2 = 0;
        ModuleBase::matrix v2,vtau2;

        // Same libxc input, but with the whole density carried by the
        // NLCC core charge instead of the valence density.
        double et1_nlcc = 0;
        double vt1_nlcc = 0;
        ModuleBase::matrix v1_nlcc;

        double et2_nlcc = 0;
        double vt2_nlcc = 0;
        ModuleBase::matrix v2_nlcc;

        void SetUp()
        {
            // Define variables for parameters
            int nspin1 = 1;
            int nspin2 = 2;

            ModulePW::PW_Basis rhopw;
            UnitCell ucell;
            Charge chr;

            rhopw.nrxx = 5;
            rhopw.npw = 5;
            rhopw.nmaxgr = 5;
            rhopw.gcar = new ModuleBase::Vector3<double> [5];
            rhopw.nxyz = 1;

            ucell.tpiba = 1;
            ucell.magnet.lsign_ = true;
            elecstate::cal_ux(ucell, 4);
            ucell.omega = 1;

            chr.rhopw = &(rhopw);
            chr.rho = new double*[2];
            chr.rho[0] = new double[5];
            chr.rho[1] = new double[5];
            chr.rhog = new std::complex<double>*[2];
            chr.rhog[0] = new std::complex<double>[5];
            chr.rhog[1] = new std::complex<double>[5];

            chr.rho_core = new double[5];
            chr.rhog_core = new std::complex<double>[5];

            for(int i=0;i<5;i++)
            {
                chr.rho[0][i] = double(i);
                chr.rho[1][i] = 0.1*double(i);
                chr.rhog[0][i] = chr.rho[0][i];
                chr.rhog[1][i] = chr.rho[1][i];
                chr.rho_core[i] = 0;
                chr.rhog_core[i] = 0;
                rhopw.gcar[i]= 1;
            }

            chr.kin_r = new double*[2];
            chr.kin_r[0] = new double[5];
            chr.kin_r[1] = new double[5];
            chr.kin_r[0][0] = 0;
            chr.kin_r[0][1] = 0.02403590412;
            chr.kin_r[0][2] = 0.01672229351;
            chr.kin_r[0][3] = 0.01340429824;
            chr.kin_r[0][4] = 0.01141731056;
            chr.kin_r[1][0] = 0.5;
            chr.kin_r[1][1] = 0.52403590412;
            chr.kin_r[1][2] = 0.51672229351;
            chr.kin_r[1][3] = 0.51340429824;
            chr.kin_r[1][4] = 0.51141731056;

            XC_Functional::set_xc_type("SCAN");

            const double hybrid_alpha = XC_Functional::get_hybrid_alpha();
            const double hse_omega = XC_Functional::get_hse_omega();
            std::tuple<double, double, ModuleBase::matrix, ModuleBase::matrix> etxc_vtxc_v
                = XC_Functional_Libxc::v_xc_meta(XC_Functional::get_func_id(), rhopw.nrxx,ucell.omega,ucell.tpiba,&chr,nspin1, hybrid_alpha, hse_omega);
            et1 = std::get<0>(etxc_vtxc_v);
            vt1 = std::get<1>(etxc_vtxc_v);
            v1  = std::get<2>(etxc_vtxc_v);
            vtau1 = std::get<3>(etxc_vtxc_v);

            etxc_vtxc_v
                = XC_Functional_Libxc::v_xc_meta(XC_Functional::get_func_id(), rhopw.nrxx,ucell.omega,ucell.tpiba,&chr,nspin2, hybrid_alpha, hse_omega);
            et2 = std::get<0>(etxc_vtxc_v);
            vt2 = std::get<1>(etxc_vtxc_v);
            v2  = std::get<2>(etxc_vtxc_v);
            vtau2 = std::get<3>(etxc_vtxc_v);

            // Second scenario: drop the valence density and let the NLCC core
            // charge carry the whole density. The density handed to libxc
            // (rho, sigma, tau) stays non-trivial, but vtxc = \int v_xc *
            // rho_valence now has to vanish exactly.
            for(int i=0;i<5;i++)
            {
                chr.rho[0][i] = 0;
                chr.rho[1][i] = 0;
                chr.rho_core[i] = double(i);
            }

            etxc_vtxc_v
                = XC_Functional_Libxc::v_xc_meta(XC_Functional::get_func_id(), rhopw.nrxx,ucell.omega,ucell.tpiba,&chr,nspin1, hybrid_alpha, hse_omega);
            et1_nlcc = std::get<0>(etxc_vtxc_v);
            vt1_nlcc = std::get<1>(etxc_vtxc_v);
            v1_nlcc  = std::get<2>(etxc_vtxc_v);

            etxc_vtxc_v
                = XC_Functional_Libxc::v_xc_meta(XC_Functional::get_func_id(), rhopw.nrxx,ucell.omega,ucell.tpiba,&chr,nspin2, hybrid_alpha, hse_omega);
            et2_nlcc = std::get<0>(etxc_vtxc_v);
            vt2_nlcc = std::get<1>(etxc_vtxc_v);
            v2_nlcc  = std::get<2>(etxc_vtxc_v);
        }
};

TEST_F(XCTest_VXC_meta, set_xc_type)
{

    EXPECT_NEAR(et1,-25.13065363,1.0e-8);
    EXPECT_NEAR(vt1,-33.13880774,1.0e-8);
    EXPECT_NEAR(v1(0,0),0,1.0e-8);
    EXPECT_NEAR(v1(0,1),-2.336719556,1.0e-8);
    EXPECT_NEAR(v1(0,2),-2.942649664,1.0e-8);
    EXPECT_NEAR(v1(0,3),-3.36679035,1.0e-8);
    EXPECT_NEAR(v1(0,4),-3.704104452,1.0e-8);
    EXPECT_NEAR(vtau1(0,0),0,1.0e-8);
    EXPECT_NEAR(vtau1(0,1),0.0187099814,1.0e-8);
    EXPECT_NEAR(vtau1(0,2),0.01578002561,1.0e-8);
    EXPECT_NEAR(vtau1(0,3),0.01423896928,1.0e-8);
    EXPECT_NEAR(vtau1(0,4),0.01321861589,1.0e-8);

    EXPECT_NEAR(et2,-32.72218711,1.0e-8);
    EXPECT_NEAR(vt2,-43.31358017,1.0e-8);
    EXPECT_NEAR(v2(0,0),0,1.0e-8);
    EXPECT_NEAR(v2(0,1),-2.901190807,1.0e-8);
    EXPECT_NEAR(v2(0,2),-3.662642983,1.0e-8);
    EXPECT_NEAR(v2(0,3),-4.196098173,1.0e-8);
    EXPECT_NEAR(v2(0,4),-4.620454375,1.0e-8);
    EXPECT_NEAR(v2(1,0),0,1.0e-8);
    EXPECT_NEAR(v2(1,1),-1.285513329,1.0e-8);
    EXPECT_NEAR(v2(1,2),-1.795172177,1.0e-8);
    EXPECT_NEAR(v2(1,3),-2.064035864,1.0e-8);
    EXPECT_NEAR(v2(1,4),-2.275487119,1.0e-8);
    EXPECT_NEAR(vtau2(0,0),0,1.0e-8);
    EXPECT_NEAR(vtau2(0,1),0.01677946177,1.0e-8);
    EXPECT_NEAR(vtau2(0,2),0.01410816304,1.0e-8);
    EXPECT_NEAR(vtau2(0,3),0.01263339482,1.0e-8);
    EXPECT_NEAR(vtau2(0,4),0.01165715023,1.0e-8);
    EXPECT_NEAR(vtau2(1,0),0,1.0e-8);
    EXPECT_NEAR(vtau2(1,1),0.01591158497,1.0e-8);
    EXPECT_NEAR(vtau2(1,2),0.07990709956,1.0e-8);
    EXPECT_NEAR(vtau2(1,3),0.04145463825,1.0e-8);
    EXPECT_NEAR(vtau2(1,4),0.0311787189,1.0e-8);
}


// Regression test for the NLCC (non-linear core correction) handling in
// v_xc_meta. Every contribution to vtxc is weighted by the valence density
// (chr->rho), i.e. vtxc = \int v_xc * rho_valence, so a zero valence density
// must give a vanishing vtxc even when the NLCC core charge keeps the density
// handed to libxc non-trivial. The vsigma (density-gradient) term used to be
// weighted by the total density instead, which left a spurious non-zero vtxc
// and hence a wrong analytical stress for meta-GGA + NLCC pseudopotentials.
TEST_F(XCTest_VXC_meta, vtxc_uses_valence_density)
{
    EXPECT_NEAR(vt1_nlcc,0.0,1.0e-12);
    EXPECT_NEAR(vt2_nlcc,0.0,1.0e-12);

    // The core charge does reach libxc, so the checks above are not vacuous:
    // for nspin==1 the total density is bit-identical to the first scenario,
    // hence etxc has to agree with it exactly.
    EXPECT_GT(std::abs(v1_nlcc(0,1)),1.0e-3);
    EXPECT_GT(std::abs(v2_nlcc(0,1)),1.0e-3);
    EXPECT_NEAR(et1_nlcc,et1,1.0e-12);
    EXPECT_GT(std::abs(et2_nlcc),1.0e-3);
}


// The regularized local-collinear (LCA) nspin=4 meta-GGA path must reduce to
// the collinear nspin=2 path when the magnetization is aligned with z and the
// LCA spin map is unsaturated. This checks the forward (rho, sigma, lapl, tau)
// and reverse (v, vofk) maps of v_xc_meta_nspin4_lca against v_xc_meta nspin=2.
TEST_F(XCTest_VXC_meta, nspin4_collinear_limit_matches_nspin2)
{
    constexpr int nrxx = 5;

    ModulePW::PW_Basis rhopw;
    rhopw.nrxx = nrxx;
    rhopw.npw = nrxx;
    rhopw.nmaxgr = nrxx;
    rhopw.nxyz = 1;
    rhopw.gcar = new ModuleBase::Vector3<double>[nrxx];

    UnitCell ucell;
    ucell.tpiba = 1.0;
    ucell.omega = 1.0;

    // Common collinear densities: spin up/down and their kinetic densities.
    double n_up[nrxx] = {0.0, 0.6, 1.2, 1.8, 2.4};
    double n_dn[nrxx] = {0.0, 0.2, 0.4, 0.6, 0.8};
    double k_up[nrxx] = {0.0, 0.3, 0.6, 0.9, 1.2};
    double k_dn[nrxx] = {0.0, 0.1, 0.2, 0.3, 0.4};
    for (int i = 0; i < nrxx; ++i)
    {
        rhopw.gcar[i] = 1.0;
    }

    XC_Functional::set_xc_type("MGGA_X_R2SCANL+MGGA_C_R2SCANL");
    // The nspin=4 LCA path is gated on gga_grad==2. PARAM.inp is exposed as a
    // const reference; the underlying Input_para is not const, so this test
    // may temporarily override the gating parameter and restore it afterwards.
    const int saved_gga_grad = PARAM.inp.gga_grad;
    const_cast<Input_para&>(PARAM.inp).gga_grad = 2;

    const double hybrid_alpha = XC_Functional::get_hybrid_alpha();
    const double hse_omega = XC_Functional::get_hse_omega();

    // ---- collinear nspin=2 reference ----
    Charge chr2;
    chr2.rhopw = &rhopw;
    chr2.rho = new double*[2];
    chr2.rho[0] = n_up;
    chr2.rho[1] = n_dn;
    chr2.rho_core = new double[nrxx]();
    chr2.kin_r = new double*[2];
    chr2.kin_r[0] = k_up;
    chr2.kin_r[1] = k_dn;

    const auto res2 = XC_Functional_Libxc::v_xc_meta(
        XC_Functional::get_func_id(), nrxx, ucell.omega, ucell.tpiba, &chr2, 2, hybrid_alpha, hse_omega);

    // ---- same state written as nspin=4 (n, mx, my, mz) and 4-component tau ----
    double rho_n[nrxx], rho_mx[nrxx], rho_my[nrxx], rho_mz[nrxx];
    double kin_0[nrxx], kin_1[nrxx], kin_2[nrxx], kin_3[nrxx];
    for (int i = 0; i < nrxx; ++i)
    {
        rho_n[i] = n_up[i] + n_dn[i];
        rho_mx[i] = 0.0;
        rho_my[i] = 0.0;
        rho_mz[i] = n_up[i] - n_dn[i];
        kin_0[i] = k_up[i] + k_dn[i];
        kin_1[i] = 0.0;
        kin_2[i] = 0.0;
        kin_3[i] = k_up[i] - k_dn[i];
    }

    Charge chr4;
    chr4.rhopw = &rhopw;
    chr4.rho = new double*[4];
    chr4.rho[0] = rho_n;
    chr4.rho[1] = rho_mx;
    chr4.rho[2] = rho_my;
    chr4.rho[3] = rho_mz;
    chr4.rho_core = new double[nrxx]();
    chr4.kin_r = new double*[4];
    chr4.kin_r[0] = kin_0;
    chr4.kin_r[1] = kin_1;
    chr4.kin_r[2] = kin_2;
    chr4.kin_r[3] = kin_3;

    const auto res4 = XC_Functional_Libxc::v_xc_meta(
        XC_Functional::get_func_id(), nrxx, ucell.omega, ucell.tpiba, &chr4, 4, hybrid_alpha, hse_omega);

    const ModuleBase::matrix& v2 = std::get<2>(res2);
    const ModuleBase::matrix& vf2 = std::get<3>(res2);
    const ModuleBase::matrix& v4 = std::get<2>(res4);
    const ModuleBase::matrix& vf4 = std::get<3>(res4);

    EXPECT_NEAR(std::get<0>(res4), std::get<0>(res2), 1.0e-10);
    EXPECT_NEAR(std::get<1>(res4), std::get<1>(res2), 1.0e-10);

    for (int ir = 1; ir < nrxx; ++ir)
    {
        // Undo the diagonal collinear spin map: (n,mz) <-> (up,dn).
        EXPECT_NEAR(v4(0, ir) + v4(3, ir), v2(0, ir), 1.0e-10);
        EXPECT_NEAR(v4(0, ir) - v4(3, ir), v2(1, ir), 1.0e-10);
        EXPECT_NEAR(v4(1, ir), 0.0, 1.0e-12);
        EXPECT_NEAR(v4(2, ir), 0.0, 1.0e-12);

        EXPECT_NEAR(vf4(0, ir) + vf4(3, ir), vf2(0, ir), 1.0e-10);
        EXPECT_NEAR(vf4(0, ir) - vf4(3, ir), vf2(1, ir), 1.0e-10);
        EXPECT_NEAR(vf4(1, ir), 0.0, 1.0e-12);
        EXPECT_NEAR(vf4(2, ir), 0.0, 1.0e-12);
    }

    const_cast<Input_para&>(PARAM.inp).gga_grad = saved_gga_grad;
}


// The stress from the gga_grad=2 noncollinear meta-GGA graph must reduce to the
// collinear nspin=2 meta-GGA stress for an m||z density (unsaturated).
TEST_F(XCTest_VXC_meta, nspin4_stress_collinear_limit_matches_nspin2)
{
    constexpr int nrxx = 5;

    ModulePW::PW_Basis rhopw;
    rhopw.nrxx = nrxx;
    rhopw.npw = nrxx;
    rhopw.nmaxgr = nrxx;
    rhopw.nxyz = 1;
    rhopw.gcar = new ModuleBase::Vector3<double>[nrxx];
    for (int i = 0; i < nrxx; ++i)
    {
        rhopw.gcar[i] = 1.0;
    }

    UnitCell ucell;
    ucell.tpiba = 1.0;
    ucell.omega = 1.0;
    ucell.magnet.lsign_ = true;
    elecstate::cal_ux(ucell, 4);

    double n_up[nrxx] = {0.0, 0.6, 1.2, 1.8, 2.4};
    double n_dn[nrxx] = {0.0, 0.2, 0.4, 0.6, 0.8};
    double k_up[nrxx] = {0.0, 0.3, 0.6, 0.9, 1.2};
    double k_dn[nrxx] = {0.0, 0.1, 0.2, 0.3, 0.4};

    XC_Functional::set_xc_type("MGGA_X_R2SCANL+MGGA_C_R2SCANL");
    const int saved_gga_grad = PARAM.inp.gga_grad;
    const_cast<Input_para&>(PARAM.inp).gga_grad = 2;

    // ---- collinear nspin=2 reference ----
    Charge chr2;
    chr2.rhopw = &rhopw;
    chr2.rho = new double*[2];
    chr2.rho[0] = n_up;
    chr2.rho[1] = n_dn;
    chr2.rho_core = new double[nrxx]();
    chr2.rhog = new std::complex<double>*[2];
    chr2.rhog[0] = new std::complex<double>[nrxx]();
    chr2.rhog[1] = new std::complex<double>[nrxx]();
    chr2.rhog_core = new std::complex<double>[nrxx]();
    chr2.kin_r = new double*[2];
    chr2.kin_r[0] = k_up;
    chr2.kin_r[1] = k_dn;

    double et2 = 0.0;
    double vt2 = 0.0;
    ModuleBase::matrix v2(2, nrxx);
    v2.zero_out();
    std::vector<double> stress2;
    XC_Functional::gradcorr(et2, vt2, v2, &chr2, &rhopw, &ucell, stress2,
                            true, 2, false, false, 0, 0.0, 0.0);

    // ---- same state as nspin=4 (n, 0, 0, mz) ----
    double rho_n[nrxx], rho_mx[nrxx], rho_my[nrxx], rho_mz[nrxx];
    double kin_0[nrxx], kin_1[nrxx], kin_2[nrxx], kin_3[nrxx];
    for (int i = 0; i < nrxx; ++i)
    {
        rho_n[i] = n_up[i] + n_dn[i];
        rho_mx[i] = 0.0;
        rho_my[i] = 0.0;
        rho_mz[i] = n_up[i] - n_dn[i];
        kin_0[i] = k_up[i] + k_dn[i];
        kin_1[i] = 0.0;
        kin_2[i] = 0.0;
        kin_3[i] = k_up[i] - k_dn[i];
    }

    Charge chr4;
    chr4.rhopw = &rhopw;
    chr4.rho = new double*[4];
    chr4.rho[0] = rho_n;
    chr4.rho[1] = rho_mx;
    chr4.rho[2] = rho_my;
    chr4.rho[3] = rho_mz;
    chr4.rho_core = new double[nrxx]();
    chr4.rhog = new std::complex<double>*[2];
    chr4.rhog[0] = new std::complex<double>[nrxx]();
    chr4.rhog[1] = new std::complex<double>[nrxx]();
    chr4.rhog_core = new std::complex<double>[nrxx]();
    chr4.kin_r = new double*[4];
    chr4.kin_r[0] = kin_0;
    chr4.kin_r[1] = kin_1;
    chr4.kin_r[2] = kin_2;
    chr4.kin_r[3] = kin_3;

    double et4 = 0.0;
    double vt4 = 0.0;
    ModuleBase::matrix v4(4, nrxx);
    v4.zero_out();
    std::vector<double> stress4;
    XC_Functional::gradcorr(et4, vt4, v4, &chr4, &rhopw, &ucell, stress4,
                            true, 4, true, false, 2, 0.0, 0.0);

    // The two stress paths use slightly different low-density handling
    // (Libxc threshold vs cal_sgn), so allow a 1e-8 window; this is far below
    // any physical significance for the collinear-limit check.
    for (int i = 0; i < 9; ++i)
    {
        EXPECT_NEAR(stress4[i], stress2[i], 1.0e-8);
    }

    const_cast<Input_para&>(PARAM.inp).gga_grad = saved_gga_grad;
}

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    testing::InitGoogleTest(&argc, argv);
    int result = RUN_ALL_TESTS();
    MPI_Finalize();
    return result;
}