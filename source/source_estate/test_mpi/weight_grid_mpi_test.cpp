#include "gtest/gtest.h"

#include <cmath>
#include <memory>
#include <vector>

#define private public
#define protected public
#include "source_base/global_variable.h"
#include "source_base/parallel_global.h"
#include "source_basis/module_pw/pw_basis.h"
#include "source_estate/module_constraint/constraint_dipole.h"
#include "source_estate/module_constraint/constraint_observe.h"
#include "source_estate/module_constraint/weight_grid.h"
#include "source_estate/module_mbis_alm/mbis_alm_gpu.h"
#include "source_io/module_parameter/parameter.h"
#include "../test/prepare_unitcell.h"
#undef private
#undef protected

// Mock symbols required by the cell_info object library in unit tests.
Magnetism::Magnetism()
{
    this->tot_mag = 0.0;
    this->abs_mag = 0.0;
    this->start_mag = nullptr;
}
Magnetism::~Magnetism()
{
    delete[] this->start_mag;
}
InfoNonlocal::InfoNonlocal()
{
}
InfoNonlocal::~InfoNonlocal()
{
}

// H2O in a 10 Bohr cubic box, O at the center, H's mirrored about x=5 Bohr.
static std::unique_ptr<UnitCell> make_h2o_ucell()
{
    UcellTestPrepare utp(
        "cubic", 2, false, false, false, "None",
        1.0,
        {10, 0, 0, 0, 10, 0, 0, 0, 10},
        {"O", "H"}, {"O.upf", "H.upf"}, {"upf201", "upf201"}, {"", ""},
        {1, 2}, {16.0, 1.0}, "Cartesian",
        {5.0, 5.0, 5.0, 6.2, 5.0, 5.0, 3.8, 5.0, 5.0},
        {1, 1, 1, 1, 1, 1, 1, 1, 1}, {0, 0, 0, 0, 0, 0, 0, 0, 0});
    return utp.SetUcellInfo();
}

TEST(WeightGridMpiTest, DistributedMatchesSerial)
{
    PARAM.input.device = "cpu";
    PARAM.input.precision = "double";
    PARAM.input.nspin = 1;
    PARAM.input.nelec = 10.0;
    PARAM.input.basis_type = "pw";
    GlobalV::KPAR = 1;
    Parallel_Global::init_pools(GlobalV::NPROC,
                                GlobalV::MY_RANK,
                                PARAM.input.bndpar,
                                GlobalV::KPAR,
                                GlobalV::NPROC_IN_BNDGROUP,
                                GlobalV::RANK_IN_BPGROUP,
                                GlobalV::MY_BNDGROUP,
                                GlobalV::NPROC_IN_POOL,
                                GlobalV::RANK_IN_POOL,
                                GlobalV::MY_POOL);

    auto ucell = make_h2o_ucell();
    const std::vector<double> radii = {1.5, 0.5, 0.5};

    // Distributed density grid over the whole world pool (non-square mesh).
    ModulePW::PW_Basis rhopw;
    rhopw.initmpi(GlobalV::NPROC_IN_POOL, GlobalV::RANK_IN_POOL, POOL_WORLD);
    rhopw.initgrids(1.0, ucell->latvec, 24, 16, 20);
    rhopw.distribute_r();

    constraint::WeightGrid wg(*ucell, &rhopw, radii, constraint::WeightType::Becke);
    wg.build();
    EXPECT_LT(wg.max_partition_deviation(), 1e-10);

    // Rank 0 additionally builds the full serial reference grid.
    int nat = wg.nat();
    int nxyz = rhopw.nx * rhopw.ny * rhopw.nz;
    std::vector<double> ref(nat * nxyz, 0.0);
    if (GlobalV::MY_RANK == 0)
    {
        ModulePW::PW_Basis refpw;
        refpw.initmpi(1, 0, MPI_COMM_SELF);
        refpw.initgrids(1.0, ucell->latvec, rhopw.nx, rhopw.ny, rhopw.nz);
        refpw.distribute_r();
        constraint::WeightGrid wg_ref(*ucell, &refpw, radii, constraint::WeightType::Becke);
        wg_ref.build();
        const auto& cw = wg_ref.constraint_weights();
        for (int alpha = 0; alpha < nat; ++alpha)
        {
            for (int ir = 0; ir < nxyz; ++ir)
            {
                ref[alpha * nxyz + ir] = cw[alpha][ir];
            }
        }
    }
    MPI_Bcast(ref.data(), static_cast<int>(ref.size()), MPI_DOUBLE, 0, MPI_COMM_WORLD);

    // Every rank checks its local slice against the serial reference using
    // the global index gi = ixy * nz + iz_global.
    const auto& cw = wg.constraint_weights();
    const int nz = rhopw.nz;
    double max_diff = 0.0;
    for (int alpha = 0; alpha < nat; ++alpha)
    {
        for (int ir = 0; ir < rhopw.nrxx; ++ir)
        {
            const int ixy = ir / rhopw.nplane;
            const int iz = rhopw.startz_current + ir % rhopw.nplane;
            const int gi = ixy * nz + iz;
            max_diff = std::max(max_diff, std::abs(cw[alpha][ir] - ref[alpha * nxyz + gi]));
        }
    }
    EXPECT_LT(max_diff, 1e-12);
}

TEST(WeightGridMpiTest, DerivGridMPI)
{
    PARAM.input.device = "cpu";
    PARAM.input.precision = "double";
    PARAM.input.nspin = 1;
    PARAM.input.nelec = 10.0;
    PARAM.input.basis_type = "pw";
    GlobalV::KPAR = 1;
    Parallel_Global::init_pools(GlobalV::NPROC,
                                GlobalV::MY_RANK,
                                PARAM.input.bndpar,
                                GlobalV::KPAR,
                                GlobalV::NPROC_IN_BNDGROUP,
                                GlobalV::RANK_IN_BPGROUP,
                                GlobalV::MY_BNDGROUP,
                                GlobalV::NPROC_IN_POOL,
                                GlobalV::RANK_IN_POOL,
                                GlobalV::MY_POOL);

    auto ucell = make_h2o_ucell();
    const std::vector<double> radii = {1.5, 0.5, 0.5};

    // Distributed density grid over the whole world pool (non-square mesh).
    ModulePW::PW_Basis rhopw;
    rhopw.initmpi(GlobalV::NPROC_IN_POOL, GlobalV::RANK_IN_POOL, POOL_WORLD);
    rhopw.initgrids(1.0, ucell->latvec, 24, 16, 20);
    rhopw.distribute_r();

    constraint::WeightGrid wg(*ucell, &rhopw, radii, constraint::WeightType::Becke);
    wg.build();
    wg.build_derivatives();
    ASSERT_TRUE(wg.derivatives_built());

    // Rank 0 additionally builds the full serial reference derivative grid
    // (layout [alpha][(J*3+d)*nxyz + ir], same as WeightGrid::dw_).
    const int nat = wg.nat();
    const int ncomp = 3 * nat; // (J,d) Cartesian components
    const int nxyz = rhopw.nx * rhopw.ny * rhopw.nz;
    std::vector<double> ref(nat * ncomp * nxyz, 0.0);
    if (GlobalV::MY_RANK == 0)
    {
        ModulePW::PW_Basis refpw;
        refpw.initmpi(1, 0, MPI_COMM_SELF);
        refpw.initgrids(1.0, ucell->latvec, rhopw.nx, rhopw.ny, rhopw.nz);
        refpw.distribute_r();
        constraint::WeightGrid wg_ref(*ucell, &refpw, radii, constraint::WeightType::Becke);
        wg_ref.build();
        wg_ref.build_derivatives();
        const auto& dw = wg_ref.weight_derivatives();
        for (int alpha = 0; alpha < nat; ++alpha)
        {
            for (int c = 0; c < ncomp; ++c)
            {
                for (int ir = 0; ir < nxyz; ++ir)
                {
                    ref[(alpha * ncomp + c) * nxyz + ir] = dw[alpha][c * nxyz + ir];
                }
            }
        }
    }
    MPI_Bcast(ref.data(), static_cast<int>(ref.size()), MPI_DOUBLE, 0, MPI_COMM_WORLD);

    // Every rank checks its local slice against the serial reference using
    // the global index gi = ixy * nz + iz_global.
    const int nz = rhopw.nz;
    double max_diff = 0.0;
    for (int alpha = 0; alpha < nat; ++alpha)
    {
        for (int c = 0; c < ncomp; ++c)
        {
            for (int ir = 0; ir < rhopw.nrxx; ++ir)
            {
                const int ixy = ir / rhopw.nplane;
                const int iz = rhopw.startz_current + ir % rhopw.nplane;
                const int gi = ixy * nz + iz;
                max_diff = std::max(max_diff,
                                    std::abs(wg.weight_derivatives()[alpha][c * rhopw.nrxx + ir]
                                             - ref[(alpha * ncomp + c) * nxyz + gi]));
            }
        }
    }
    EXPECT_LT(max_diff, 1e-12);
}

TEST(WeightGridMpiTest, ObserveReduceConsistent)
{
    PARAM.input.device = "cpu";
    PARAM.input.precision = "double";
    PARAM.input.nspin = 1;
    PARAM.input.nelec = 10.0;
    PARAM.input.basis_type = "pw";
    GlobalV::KPAR = 1;
    Parallel_Global::init_pools(GlobalV::NPROC,
                                GlobalV::MY_RANK,
                                PARAM.input.bndpar,
                                GlobalV::KPAR,
                                GlobalV::NPROC_IN_BNDGROUP,
                                GlobalV::RANK_IN_BPGROUP,
                                GlobalV::MY_BNDGROUP,
                                GlobalV::NPROC_IN_POOL,
                                GlobalV::RANK_IN_POOL,
                                GlobalV::MY_POOL);

    auto ucell = make_h2o_ucell();
    const std::vector<double> radii = {1.5, 0.5, 0.5};

    ModulePW::PW_Basis rhopw;
    rhopw.initmpi(GlobalV::NPROC_IN_POOL, GlobalV::RANK_IN_POOL, POOL_WORLD);
    rhopw.initgrids(1.0, ucell->latvec, 24, 16, 20);
    rhopw.distribute_r();

    constraint::WeightGrid wg(*ucell, &rhopw, radii, constraint::WeightType::Becke);
    wg.build();

    // Constant density rho = 1: Q_alpha = int w_alpha dr, sum = cell volume.
    std::vector<double> rho(rhopw.nrxx, 1.0);
    const double* rho_ptr = rho.data();
    std::vector<double> Q;
    constraint::ConstraintObserver::observe(wg, &rho_ptr, 1, constraint::DensityChannel::Charge, Q);
    const double vol = ucell->omega;

    // reduce_pool is an allreduce: every rank must hold bit-identical Q.
    std::vector<double> Q_all(GlobalV::NPROC * Q.size(), 0.0);
    MPI_Allgather(Q.data(), static_cast<int>(Q.size()), MPI_DOUBLE,
                  Q_all.data(), static_cast<int>(Q.size()), MPI_DOUBLE,
                  MPI_COMM_WORLD);
    for (int r = 0; r < GlobalV::NPROC; ++r)
    {
        for (size_t alpha = 0; alpha < Q.size(); ++alpha)
        {
            EXPECT_DOUBLE_EQ(Q[alpha], Q_all[r * Q.size() + alpha]);
        }
    }
    double qsum = 0.0;
    for (const double q : Q)
    {
        qsum += q;
    }
    EXPECT_NEAR(qsum, vol, 1e-8);
}

// M5: the saw dipole's ionic offset is rank-independent.  It must be added
// after the pool reduction, otherwise a 4-rank run reports Q = integral +
// 4*offset instead of integral + offset.  Comparing against the passive
// observer on every rank pins both the reduction and the weight/offset split.
TEST(WeightGridMpiTest, DipoleObserveReducesOffsetOnce)
{
    PARAM.input.device = "cpu";
    PARAM.input.precision = "double";
    PARAM.input.nspin = 1;
    PARAM.input.nelec = 10.0;
    PARAM.input.basis_type = "pw";
    GlobalV::KPAR = 1;
    Parallel_Global::init_pools(GlobalV::NPROC,
                                GlobalV::MY_RANK,
                                PARAM.input.bndpar,
                                GlobalV::KPAR,
                                GlobalV::NPROC_IN_BNDGROUP,
                                GlobalV::RANK_IN_BPGROUP,
                                GlobalV::MY_BNDGROUP,
                                GlobalV::NPROC_IN_POOL,
                                GlobalV::RANK_IN_POOL,
                                GlobalV::MY_POOL);

    auto ucell = make_h2o_ucell();
    const std::vector<double> radii = {1.5, 0.5, 0.5};
    const double pos_max = 0.7;
    const double pos_dec = 0.1;

    ModulePW::PW_Basis rhopw;
    rhopw.initmpi(GlobalV::NPROC_IN_POOL, GlobalV::RANK_IN_POOL, POOL_WORLD);
    rhopw.initgrids(1.0, ucell->latvec, 24, 16, 20);
    rhopw.distribute_r();

    constraint::WeightGrid wg(*ucell, &rhopw, radii,
                              constraint::WeightType::DipoleSaw, 0.0, 2,
                              pos_max, pos_dec);
    wg.build();

    // A uniform density keeps the check independent of atom-centred
    // quadrature; only the reduction arithmetic is under test.
    std::vector<double> rho(rhopw.nrxx, 0.3);
    const double* rho_ptr = rho.data();
    std::vector<double> Q;
    constraint::ConstraintObserver::observe(wg, &rho_ptr, 1,
                                            constraint::DensityChannel::Charge,
                                            Q);
    ASSERT_EQ(Q.size(), 1u);
    const double expected = constraint::DipoleObserver::saw_dipole(
        *ucell, &rhopw, &rho_ptr, 1, pos_max, pos_dec);
    EXPECT_NEAR(Q[0], expected, 1e-9);

    // reduce_pool is an allreduce: every rank must observe the same value.
    std::vector<double> Q_all(GlobalV::NPROC, 0.0);
    MPI_Allgather(Q.data(), 1, MPI_DOUBLE, Q_all.data(), 1, MPI_DOUBLE,
                  MPI_COMM_WORLD);
    for (const double q : Q_all)
    {
        EXPECT_DOUBLE_EQ(q, Q[0]);
    }
}


int main(int argc, char** argv)
{
    MPI_Init(&argc, &argv);
    MPI_Comm_size(MPI_COMM_WORLD, &GlobalV::NPROC);
    MPI_Comm_rank(MPI_COMM_WORLD, &GlobalV::MY_RANK);
    int result = 0;
    testing::InitGoogleTest(&argc, argv);
    result = RUN_ALL_TESTS();
    MPI_Finalize();
    return result;
}

namespace {
static void fill_h2o_rho(const UnitCell& uc, const ModulePW::PW_Basis& pw,
                         const double sigma, std::vector<double>& rho)
{
    const double R[9] = {5,5,5, 6.2,5,5, 3.8,5,5};
    const double Z[3] = {8,1,1};
    rho.assign(pw.nrxx, 0.0);
    for (int ir = 0; ir < pw.nrxx; ++ir)
    {
        const int i = ir / (pw.ny * pw.nplane);
        const int j = ir / pw.nplane - i * pw.ny;
        const int k = ir % pw.nplane + pw.startz_current;
        const ModuleBase::Vector3<double> rfrac(static_cast<double>(i)/pw.nx,
                                                static_cast<double>(j)/pw.ny,
                                                static_cast<double>(k)/pw.nz);
        const ModuleBase::Vector3<double> rc = rfrac * uc.latvec * uc.lat0;
        double v = 0.0;
        for (int A = 0; A < 3; ++A)
        {
            const double dx = rc.x - R[3*A], dy = rc.y - R[3*A+1], dz = rc.z - R[3*A+2];
            v += Z[A] * std::exp(-(dx*dx + dy*dy + dz*dz) / (2.0*sigma*sigma));
        }
        rho[ir] = v;
    }
}

} // namespace

TEST(WeightGridMpiTest, MbisDistributedMatchesSerial)
{
    PARAM.input.device = "cpu"; PARAM.input.precision = "double";
    PARAM.input.nspin = 1; PARAM.input.nelec = 10.0; PARAM.input.basis_type = "pw";
    GlobalV::KPAR = 1;
    Parallel_Global::init_pools(GlobalV::NPROC, GlobalV::MY_RANK, PARAM.input.bndpar,
        GlobalV::KPAR, GlobalV::NPROC_IN_BNDGROUP, GlobalV::RANK_IN_BPGROUP,
        GlobalV::MY_BNDGROUP, GlobalV::NPROC_IN_POOL, GlobalV::RANK_IN_POOL, GlobalV::MY_POOL);
    auto ucell = make_h2o_ucell();
    const std::vector<double> radii = {1.5, 0.5, 0.5};
    ModulePW::PW_Basis rhopw;
    rhopw.initmpi(GlobalV::NPROC_IN_POOL, GlobalV::RANK_IN_POOL, POOL_WORLD);
    rhopw.initgrids(1.0, ucell->latvec, 24, 16, 20);
    rhopw.distribute_r();
    std::vector<double> rho_local;
    fill_h2o_rho(*ucell, rhopw, 1.5, rho_local);
    constraint::WeightGrid wg(*ucell, &rhopw, radii, constraint::WeightType::MBIS);
    wg.build_mbis(rho_local);

    const int nat = wg.nat();
    const int nxyz = rhopw.nx * rhopw.ny * rhopw.nz;
    std::vector<double> ref(static_cast<std::size_t>(nat) * nxyz, 0.0);
    double ref_maxdev = 0.0;
    if (GlobalV::MY_RANK == 0)
    {
        ModulePW::PW_Basis refpw;
        refpw.initmpi(1, 0, MPI_COMM_SELF);
        refpw.initgrids(1.0, ucell->latvec, rhopw.nx, rhopw.ny, rhopw.nz);
        refpw.distribute_r();
        std::vector<double> rho_full;
        fill_h2o_rho(*ucell, refpw, 1.5, rho_full);
        constraint::WeightGrid wg_ref(*ucell, &refpw, radii, constraint::WeightType::MBIS);
        wg_ref.build_mbis(rho_full);
        const auto& cw = wg_ref.constraint_weights();
        for (int alpha = 0; alpha < nat; ++alpha)
            for (int ir = 0; ir < nxyz; ++ir)
                ref[static_cast<std::size_t>(alpha) * nxyz + ir] = cw[alpha][ir];
        ref_maxdev = wg_ref.max_partition_deviation();
    }
    MPI_Bcast(ref.data(), static_cast<int>(ref.size()), MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Bcast(&ref_maxdev, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    // The MBIS partition-of-unity audit must be pool-global: every rank has to
    // report the same value the serial reference sees, not a rank-local max.
    EXPECT_NEAR(wg.max_partition_deviation(), ref_maxdev, 1e-12);

    const auto& cw = wg.constraint_weights();
    const int nz = rhopw.nz;
    double max_diff = 0.0;
    for (int alpha = 0; alpha < nat; ++alpha)
        for (int ir = 0; ir < rhopw.nrxx; ++ir)
        {
            const int ixy = ir / rhopw.nplane;
            const int iz = rhopw.startz_current + ir % rhopw.nplane;
            const int gi = ixy * nz + iz;
            max_diff = std::max(max_diff,
                std::abs(cw[alpha][ir] - ref[static_cast<std::size_t>(alpha) * nxyz + gi]));
        }
    EXPECT_LT(max_diff, 1e-8);
}

// Distributed device fixed point: each rank keeps its local z-plane block and
// only N/MR are allreduced.  Compare against the serial CPU reference.
TEST(WeightGridMpiTest, MbisDistributedGpuMatchesSerial)
{
    if (!mbis_alm::mbis_gpu_available())
    {
        GTEST_SKIP() << "no GPU visible";
    }
    PARAM.input.device = "gpu"; PARAM.input.precision = "double";
    PARAM.input.nspin = 1; PARAM.input.nelec = 10.0; PARAM.input.basis_type = "pw";
    GlobalV::KPAR = 1;
    Parallel_Global::init_pools(GlobalV::NPROC, GlobalV::MY_RANK, PARAM.input.bndpar,
        GlobalV::KPAR, GlobalV::NPROC_IN_BNDGROUP, GlobalV::RANK_IN_BPGROUP,
        GlobalV::MY_BNDGROUP, GlobalV::NPROC_IN_POOL, GlobalV::RANK_IN_POOL, GlobalV::MY_POOL);
    auto ucell = make_h2o_ucell();
    const std::vector<double> radii = {1.5, 0.5, 0.5};
    ModulePW::PW_Basis rhopw;
    rhopw.initmpi(GlobalV::NPROC_IN_POOL, GlobalV::RANK_IN_POOL, POOL_WORLD);
    rhopw.initgrids(1.0, ucell->latvec, 24, 16, 20);
    rhopw.distribute_r();
    std::vector<double> rho_local;
    fill_h2o_rho(*ucell, rhopw, 1.5, rho_local);
    constraint::WeightGrid wg(*ucell, &rhopw, radii, constraint::WeightType::MBIS);
    wg.build_mbis(rho_local);

    const int nat = wg.nat();
    const int nxyz = rhopw.nx * rhopw.ny * rhopw.nz;
    std::vector<double> ref(static_cast<std::size_t>(nat) * nxyz, 0.0);
    PARAM.input.device = "cpu"; // serial reference on the CPU generic path
    if (GlobalV::MY_RANK == 0)
    {
        ModulePW::PW_Basis refpw;
        refpw.initmpi(1, 0, MPI_COMM_SELF);
        refpw.initgrids(1.0, ucell->latvec, rhopw.nx, rhopw.ny, rhopw.nz);
        refpw.distribute_r();
        std::vector<double> rho_full;
        fill_h2o_rho(*ucell, refpw, 1.5, rho_full);
        constraint::WeightGrid wg_ref(*ucell, &refpw, radii, constraint::WeightType::MBIS);
        wg_ref.build_mbis(rho_full);
        const auto& cw = wg_ref.constraint_weights();
        for (int alpha = 0; alpha < nat; ++alpha)
            for (int ir = 0; ir < nxyz; ++ir)
                ref[static_cast<std::size_t>(alpha) * nxyz + ir] = cw[alpha][ir];
    }
    PARAM.input.device = "gpu";
    MPI_Bcast(ref.data(), static_cast<int>(ref.size()), MPI_DOUBLE, 0, MPI_COMM_WORLD);

    const auto& cw = wg.constraint_weights();
    const int nz = rhopw.nz;
    double max_diff = 0.0;
    for (int alpha = 0; alpha < nat; ++alpha)
        for (int ir = 0; ir < rhopw.nrxx; ++ir)
        {
            const int ixy = ir / rhopw.nplane;
            const int iz = rhopw.startz_current + ir % rhopw.nplane;
            const int gi = ixy * nz + iz;
            max_diff = std::max(max_diff,
                std::abs(cw[alpha][ir] - ref[static_cast<std::size_t>(alpha) * nxyz + gi]));
        }
    EXPECT_LT(max_diff, 1e-8);
}
