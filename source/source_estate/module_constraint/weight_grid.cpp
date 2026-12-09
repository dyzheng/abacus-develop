#include "weight_grid.h"

#include <algorithm>
#include <cmath>
#include <numeric>

#include "constraint_dipole.h"
#include "source_base/global_function.h"
#include "source_base/parallel_comm.h"
#include "source_base/parallel_reduce.h"
#include "source_base/module_grid/partition.h"
#include "source_base/tool_quit.h"
#include "source_estate/module_mbis_alm/mbis_alm.h"
#include "source_estate/module_mbis_alm/mbis_alm_gpu.h"
#include "source_estate/module_mbis_alm/pw_grid_bridge.h"
#include "source_io/module_parameter/parameter.h"

namespace constraint
{
namespace
{

// C2 smootherstep on [0,1] with zero first and second derivatives at both
// ends.  It is used for the finite Hirshfeld image window and for the smooth
// hand-over to the explicit remainder channel.
double smoothstep5(const double x, double* deriv)
{
    // Branch: clamp outside the transition interval so the window is exactly
    // constant in the fully covered and fully empty regions.
    if (x <= 0.0)
    {
        if (deriv != nullptr)
        {
            *deriv = 0.0;
        }
        return 0.0;
    }
    if (x >= 1.0)
    {
        if (deriv != nullptr)
        {
            *deriv = 0.0;
        }
        return 1.0;
    }
    const double x2 = x * x;
    const double x3 = x2 * x;
    if (deriv != nullptr)
    {
        *deriv = 30.0 * x2 * (1.0 - x) * (1.0 - x);
    }
    return x3 * (10.0 + x * (-15.0 + 6.0 * x));
}

// Invert a row-major 3x3 matrix.  The Hirshfeld image bounds need the
// reciprocal lattice vectors; a singular cell has no periodic image list.
bool invert3(const double a[9], double inv[9])
{
    const double det = a[0] * (a[4] * a[8] - a[5] * a[7])
                       - a[1] * (a[3] * a[8] - a[5] * a[6])
                       + a[2] * (a[3] * a[7] - a[4] * a[6]);
    // Branch: a singular lattice cannot define reciprocal bounds.
    if (std::abs(det) < 1e-30)
    {
        return false;
    }
    const double id = 1.0 / det;
    inv[0] = (a[4] * a[8] - a[5] * a[7]) * id;
    inv[1] = (a[2] * a[7] - a[1] * a[8]) * id;
    inv[2] = (a[1] * a[5] - a[2] * a[4]) * id;
    inv[3] = (a[5] * a[6] - a[3] * a[8]) * id;
    inv[4] = (a[0] * a[8] - a[2] * a[6]) * id;
    inv[5] = (a[2] * a[3] - a[0] * a[5]) * id;
    inv[6] = (a[3] * a[7] - a[4] * a[6]) * id;
    inv[7] = (a[1] * a[6] - a[0] * a[7]) * id;
    inv[8] = (a[0] * a[4] - a[1] * a[3]) * id;
    return true;
}

} // namespace

WeightGrid::WeightGrid(const UnitCell& ucell,
                       const ModulePW::PW_Basis* rho_basis,
                       const std::vector<double>& radii,
                       const WeightType type,
                       const double screening_radius,
                       const int dipole_axis,
                       const double dipole_pos_max,
                       const double dipole_pos_dec)
    : ucell_(ucell), rho_basis_(rho_basis), radii_(radii), type_(type),
      screening_radius_(screening_radius), dipole_axis_(dipole_axis),
      dipole_pos_max_(dipole_pos_max), dipole_pos_dec_(dipole_pos_dec)
{
    nat_ = ucell_.nat;
    nrxx_ = rho_basis_->nrxx;
    // Branch A: dipole coordinates are a single global observable; there is
    // exactly one constraint and it spans the whole cell.
    if (is_dipole())
    {
        constraint_atoms_.resize(1);
        constraint_atoms_[0].resize(nat_);
        for (int iat = 0; iat < nat_; ++iat)
        {
            constraint_atoms_[0][iat] = iat;
        }
    }
    // Branch B: Becke fragments keep the one-constraint-per-atom default.
    else
    {
        constraint_atoms_.resize(nat_);
        for (int iat = 0; iat < nat_; ++iat)
        {
            constraint_atoms_[iat] = {iat};
        }
    }
}

void WeightGrid::prepare_hirshfeld_geometry()
{
    hirshfeld_atom_frac_ = atom_fractional_positions();
    hirshfeld_sigma_.assign(nat_, 0.0);
    hirshfeld_cutoff_.assign(nat_, 0.0);
    hirshfeld_charge_.assign(nat_, 0.0);

    double max_cutoff = 0.0;
    int iat = 0;
    for (int it = 0; it < ucell_.ntype; ++it)
    {
        for (int ia = 0; ia < ucell_.atoms[it].na; ++ia)
        {
            // The partition radius supplies the reference-density width.  A
            // floor avoids a zero-width Gaussian for malformed radius input.
            const double sigma = std::max(radii_[iat], 0.25);
            hirshfeld_sigma_[iat] = sigma;
            // Branch A: the common screening radius doubles as a user cutoff
            // for every atom species.
            if (screening_radius_ > 0.0)
            {
                hirshfeld_cutoff_[iat] = screening_radius_;
            }
            // Branch B: default cutoff is three Gaussian widths per atom.
            else
            {
                hirshfeld_cutoff_[iat] = 3.0 * sigma;
            }
            // The pseudo/atomic charge only weights the relative promolecule
            // density; a missing zv falls back to one positive unit.
            hirshfeld_charge_[iat] = std::max(ucell_.atoms[it].ncpp.zv, 1.0);
            max_cutoff = std::max(max_cutoff, hirshfeld_cutoff_[iat]);
            ++iat;
        }
    }

    // Image bounds from the reciprocal lattice: for any translation L,
    // n_i = (L.b_i)/(2 pi), so |n_i| is bounded by
    // (cell span + cutoff) |b_i|/(2 pi).  The extra layer is harmless and
    // makes the sum safe for skewed cells.
    double a[9] = {ucell_.latvec.e11, ucell_.latvec.e12,
                   ucell_.latvec.e13, ucell_.latvec.e21,
                   ucell_.latvec.e22, ucell_.latvec.e23,
                   ucell_.latvec.e31, ucell_.latvec.e32,
                   ucell_.latvec.e33};
    for (double& value : a)
    {
        value *= ucell_.lat0;
    }
    double inv[9];
    int nbound[3] = {1, 1, 1};
    double cell_span = 0.0;
    // Branch: a valid cell gives reciprocal-derived image bounds; a singular
    // cell can only use the nearest image plus a small safety shell.
    if (invert3(a, inv))
    {
        const double twopi = 2.0 * std::acos(-1.0);
        for (int i = 0; i < 8; ++i)
        {
            const int sx = (i & 1) ? 1 : 0;
            const int sy = (i & 2) ? 1 : 0;
            const int sz = (i & 4) ? 1 : 0;
            const double x = sx * a[0] + sy * a[3] + sz * a[6];
            const double y = sx * a[1] + sy * a[4] + sz * a[7];
            const double z = sx * a[2] + sy * a[5] + sz * a[8];
            cell_span = std::max(cell_span, std::sqrt(x * x + y * y + z * z));
        }
        for (int i = 0; i < 3; ++i)
        {
            // B = 2 pi (A^{-1})^T, hence row i of B is column i of inv.
            const double bx = inv[i];
            const double by = inv[3 + i];
            const double bz = inv[6 + i];
            const double bnorm = std::sqrt(bx * bx + by * by + bz * bz);
            nbound[i] = static_cast<int>(
                            std::ceil((2.0 * cell_span + max_cutoff)
                                      * bnorm / twopi))
                        + 2;
        }
    }

    hirshfeld_images_.clear();
    for (int n1 = -nbound[0]; n1 <= nbound[0]; ++n1)
    {
        for (int n2 = -nbound[1]; n2 <= nbound[1]; ++n2)
        {
            for (int n3 = -nbound[2]; n3 <= nbound[2]; ++n3)
            {
                const double x = n1 * a[0] + n2 * a[3] + n3 * a[6];
                const double y = n1 * a[1] + n2 * a[4] + n3 * a[7];
                const double z = n1 * a[2] + n2 * a[5] + n3 * a[8];
                // Keep the translation table across all atomic cutoffs.
                if (std::sqrt(x * x + y * y + z * z)
                    <= 2.0 * cell_span + max_cutoff + 1e-12)
                {
                    hirshfeld_images_.push_back(
                        ModuleBase::Vector3<double>(x, y, z));
                }
            }
        }
    }
}

double WeightGrid::hirshfeld_atom_density(
    const int iat,
    const ModuleBase::Vector3<double>& rfrac,
    ModuleBase::Vector3<double>* grad) const
{
    const ModuleBase::Vector3<double> rcart
        = rfrac * ucell_.latvec * ucell_.lat0;
    const ModuleBase::Vector3<double> ratom
        = hirshfeld_atom_frac_[iat] * ucell_.latvec * ucell_.lat0;
    const double alpha = 1.0 / (2.0 * hirshfeld_sigma_[iat]
                               * hirshfeld_sigma_[iat]);
    const double rc = hirshfeld_cutoff_[iat];
    const double r0 = 0.5 * rc;
    const double width = rc - r0;

    double q = 0.0;
    // Branch: the caller requested the position derivative cache.
    if (grad != nullptr)
    {
        grad->x = 0.0;
        grad->y = 0.0;
        grad->z = 0.0;
    }
    for (const ModuleBase::Vector3<double>& image : hirshfeld_images_)
    {
        const ModuleBase::Vector3<double> d
            = rcart - ratom - image;
        const double r2 = d.norm2();
        // Branch: this periodic image lies outside the compact window.
        if (r2 >= rc * rc)
        {
            continue;
        }
        const double r = std::sqrt(r2);
        double ds = 0.0;
        // Window = 1 - smootherstep((r-r0)/(rc-r0)); its sign is chosen so
        // the density is exactly one inside r0 and exactly zero at rc.
        const double step = smoothstep5((r - r0) / width, &ds);
        const double window = 1.0 - step;
        const double dwindow_dr = -ds / width;
        const double g = std::exp(-alpha * r2);
        q += hirshfeld_charge_[iat] * g * window;
        // Branch: derivative accumulation is requested and the image is not
        // coincident with the grid point (the vector derivative vanishes at
        // r=0 by symmetry).
        if (grad != nullptr && r > 1e-14)
        {
            const double radial = g * (2.0 * alpha * window
                                       - dwindow_dr / r);
            grad->x += hirshfeld_charge_[iat] * radial * d.x;
            grad->y += hirshfeld_charge_[iat] * radial * d.y;
            grad->z += hirshfeld_charge_[iat] * radial * d.z;
        }
    }
    return q;
}

void WeightGrid::build_hirshfeld()
{
    prepare_hirshfeld_geometry();
    w_.assign(nat_, std::vector<double>(nrxx_, 0.0));
    rem_.assign(nrxx_, 0.0);

    double local_maxdev = 0.0;
    double local_maxrem = 0.0;
    std::vector<double> q(nat_, 0.0);
    for (int ir = 0; ir < nrxx_; ++ir)
    {
        double denom = 0.0;
        for (int iat = 0; iat < nat_; ++iat)
        {
            q[iat] = hirshfeld_atom_density(iat, grid_fraction(ir), nullptr);
            denom += q[iat];
        }
        // Explicit remainder: q_rem/qfloor = 1 - smootherstep(denom/qfloor).
        // It is one in vacuum and exactly zero once the atomic promolecule
        // density reaches the floor, so covered regions keep an atom-only
        // partition of unity.
        const double t = denom / hirshfeld_qfloor_;
        const double rem_fraction = 1.0 - smoothstep5(t, nullptr);
        const double qrem = hirshfeld_qfloor_ * rem_fraction;
        const double total = denom + qrem;
        for (int iat = 0; iat < nat_; ++iat)
        {
            w_[iat][ir] = q[iat] / total;
        }
        rem_[ir] = qrem / total;
        local_maxrem = std::max(local_maxrem, rem_[ir]);
        local_maxdev = std::max(local_maxdev,
                                std::abs(denom / total + rem_[ir] - 1.0));
    }

    max_rem_ = local_maxrem;
    maxdev_ = local_maxdev;
#ifdef __MPI
    Parallel_Reduce::reduce_max_pool(rho_basis_->poolnproc, max_rem_);
    Parallel_Reduce::reduce_max_pool(rho_basis_->poolnproc, maxdev_);
#endif

    // Derive fragment-constraint weights exactly as in the Becke backend.
    cw_.assign(constraint_atoms_.size(), std::vector<double>(nrxx_, 0.0));
    for (size_t alpha = 0; alpha < constraint_atoms_.size(); ++alpha)
    {
        for (const int iat : constraint_atoms_[alpha])
        {
            for (int ir = 0; ir < nrxx_; ++ir)
            {
                cw_[alpha][ir] += w_[iat][ir];
            }
        }
    }
}

ModuleBase::Vector3<double> WeightGrid::min_image_displacement(
    const ModuleBase::Vector3<double>& from_frac,
    const ModuleBase::Vector3<double>& to_frac) const
{
    // Wrap the fractional displacement into [-0.5, 0.5) so that the
    // Cartesian displacement is the nearest periodic image.
    double dx = to_frac.x - from_frac.x;
    double dy = to_frac.y - from_frac.y;
    double dz = to_frac.z - from_frac.z;
    auto wrap = [](double v) {
        v -= std::floor(v + 0.5);
        return v;
    };
    const ModuleBase::Vector3<double> disp_frac(wrap(dx), wrap(dy), wrap(dz));
    // Cartesian displacement (Bohr): frac * latvec * lat0.
    return disp_frac * ucell_.latvec * ucell_.lat0;
}

ModuleBase::Vector3<double> WeightGrid::grid_fraction(const int ir) const
{
    // ABACUS real-space index mapping: ir = ixy * nplane + iz_local.
    const int i = ir / (rho_basis_->ny * rho_basis_->nplane);
    const int j = ir / rho_basis_->nplane - i * rho_basis_->ny;
    const int k = ir % rho_basis_->nplane + rho_basis_->startz_current;
    return ModuleBase::Vector3<double>(
        static_cast<double>(i) / rho_basis_->nx,
        static_cast<double>(j) / rho_basis_->ny,
        static_cast<double>(k) / rho_basis_->nz);
}

ModuleBase::Vector3<double> WeightGrid::grid_position(const int ir) const
{
    return grid_fraction(ir) * ucell_.latvec * ucell_.lat0;
}

std::vector<ModuleBase::Vector3<double>>
WeightGrid::atom_fractional_positions() const
{
    // UnitCell stores taud per species; flatten it into the global atom order
    // used by build(), build_derivatives(), and the stress contraction.
    std::vector<ModuleBase::Vector3<double>> taud(nat_);
    int iat_glob = 0;
    for (int it = 0; it < ucell_.ntype; ++it)
    {
        for (int ia = 0; ia < ucell_.atoms[it].na; ++ia)
        {
            taud[iat_glob] = ucell_.atoms[it].taud[ia];
            ++iat_glob;
        }
    }
    return taud;
}

double WeightGrid::weight_strain_derivative(const int alpha,
                                            const int a,
                                            const int b,
                                            const int ir) const
{
    // Guard: the strain derivative needs its derivative cache and two valid
    // Cartesian components.
    if (dwe_.empty() || alpha < 0
        || alpha >= static_cast<int>(dwe_.size()) || a < 0 || a > 2 || b < 0
        || b > 2 || ir < 0 || ir >= nrxx_)
    {
        return 0.0;
    }
    return dwe_[alpha][(a * 3 + b) * nrxx_ + ir];
}

void WeightGrid::build()
{
    // Branch: a dipole coordinate has its own analytic weight source; it
    // does not partition the density and must not run the Becke loop.
    if (is_dipole())
    {
        build_dipole();
        return;
    }
    // Branch: periodic Hirshfeld has its own promolecule-density source and
    // an explicit remainder channel; it must not enter the Becke kernel.
    if (is_hirshfeld())
    {
        build_hirshfeld();
        return;
    }
    // Per-atom fractional (direct) coordinates.
    const std::vector<ModuleBase::Vector3<double>> taud
        = atom_fractional_positions();

    std::vector<double> dRR(nat_ * nat_, 0.0);
    for (int I = 0; I < nat_; ++I)
    {
        for (int J = I + 1; J < nat_; ++J)
        {
            const double d = min_image_displacement(taud[I], taud[J]).norm();
            dRR[I * nat_ + J] = d;
            dRR[J * nat_ + I] = d;
        }
    }

    // Involved-center set (neighbor list).  screening_radius_ <= 0 means all
    // atoms participate at every grid point (exact partition of unity).
    const bool screen = screening_radius_ > 0.0;
    std::vector<int> iR(nat_);
    std::iota(iR.begin(), iR.end(), 0);

    w_.assign(nat_, std::vector<double>(nrxx_, 0.0));
    std::vector<double> drR(nat_);
    std::vector<int> neigh;

    double local_maxdev = 0.0;
    for (int ir = 0; ir < nrxx_; ++ir)
    {
        const ModuleBase::Vector3<double> rpos = grid_position(ir);

        // Distances to every atom (nearest periodic image).
        for (int I = 0; I < nat_; ++I)
        {
            drR[I] = min_image_displacement(taud[I], grid_fraction(ir)).norm();
        }

        if (screen)
        {
            // Neighbor screening: keep only atoms within the cutoff.  An
            // empty neighbor set falls back to all atoms so the partition of
            // unity (and hence charge conservation) is never violated.
            neigh.clear();
            for (int I = 0; I < nat_; ++I)
            {
                if (drR[I] <= screening_radius_)
                {
                    neigh.push_back(I);
                }
            }
            if (neigh.empty())
            {
                neigh = iR;
            }
        }
        else
        {
            neigh = iR;
        }

        double sum = 0.0;
        for (size_t ic = 0; ic < neigh.size(); ++ic)
        {
            const double w = Grid::Partition::w_becke_adjusted(
                nat_, drR.data(), dRR.data(), radii_.data(),
                static_cast<int>(neigh.size()), neigh.data(),
                static_cast<int>(ic));
            w_[neigh[ic]][ir] = w;
            sum += w;
        }
        local_maxdev = std::max(local_maxdev, std::abs(sum - 1.0));
    }

    // Global partition-of-unity audit (no-op in serial builds).
    maxdev_ = local_maxdev;
#ifdef __MPI
    Parallel_Reduce::reduce_max_pool(rho_basis_->poolnproc, maxdev_);
#endif

    // Derive per-constraint weights from per-atom weights.
    cw_.assign(constraint_atoms_.size(), std::vector<double>(nrxx_, 0.0));
    for (size_t alpha = 0; alpha < constraint_atoms_.size(); ++alpha)
    {
        for (const int iat : constraint_atoms_[alpha])
        {
            for (int ir = 0; ir < nrxx_; ++ir)
            {
                cw_[alpha][ir] += w_[iat][ir];
            }
        }
    }
}

void WeightGrid::build_hirshfeld_derivatives()
{
    prepare_hirshfeld_geometry();
    wat_deriv_.assign(nat_, std::vector<double>(nat_ * 3 * nrxx_, 0.0));
    drem_.assign(nat_ * 3 * nrxx_, 0.0);
    // The Hirshfeld strain derivative is not part of S5.2.  Clear the cache so
    // the stress caller cannot mistake an absent derivative for a zero one.
    dwe_.clear();

    std::vector<double> q(nat_, 0.0);
    std::vector<ModuleBase::Vector3<double>> dq(nat_);
    for (int ir = 0; ir < nrxx_; ++ir)
    {
        const ModuleBase::Vector3<double> rfrac = grid_fraction(ir);
        double denom = 0.0;
        for (int iat = 0; iat < nat_; ++iat)
        {
            q[iat] = hirshfeld_atom_density(iat, rfrac, &dq[iat]);
            denom += q[iat];
        }

        const double t = denom / hirshfeld_qfloor_;
        double dstep = 0.0;
        const double rem_fraction = 1.0 - smoothstep5(t, &dstep);
        const double qrem = hirshfeld_qfloor_ * rem_fraction;
        // d q_rem / d denom = -smoothstep'(t); outside the transition this is
        // exactly zero, so the remainder leaves the atom derivative intact.
        const double dqrem_ddenom = -dstep;
        const double total = denom + qrem;
        const double inv_total = 1.0 / total;
        const double inv_total2 = inv_total * inv_total;

        for (int J = 0; J < nat_; ++J)
        {
            // Only atom J's own promolecule density responds directly to
            // R_J; all other atoms respond through the shared denominator.
            const ModuleBase::Vector3<double>& ddenom = dq[J];
            const ModuleBase::Vector3<double> dD
                = (1.0 + dqrem_ddenom) * ddenom;
            for (int iat = 0; iat < nat_; ++iat)
            {
                ModuleBase::Vector3<double> dw(0.0, 0.0, 0.0);
                // Branch: only atom J's own promolecule density responds
                // directly to moving R_J; every atom still responds through
                // the shared denominator.
                if (iat == J)
                {
                    dw = dq[iat] * inv_total;
                }
                dw -= dD * (q[iat] * inv_total2);
                for (int d = 0; d < 3; ++d)
                {
                    wat_deriv_[iat][(J * 3 + d) * nrxx_ + ir] = dw[d];
                }
            }
            ModuleBase::Vector3<double> drem
                = ddenom * (dqrem_ddenom * inv_total)
                  - dD * (qrem * inv_total2);
            for (int d = 0; d < 3; ++d)
            {
                drem_[(J * 3 + d) * nrxx_ + ir] = drem[d];
            }
        }
    }

    // Derive per-constraint derivative grids from the per-atom cache.
    dw_.assign(constraint_atoms_.size(),
               std::vector<double>(nat_ * 3 * nrxx_, 0.0));
    for (size_t alpha = 0; alpha < constraint_atoms_.size(); ++alpha)
    {
        for (const int iat : constraint_atoms_[alpha])
        {
            const std::vector<double>& wd = wat_deriv_[iat];
            std::vector<double>& dalpha = dw_[alpha];
            for (size_t k = 0; k < dalpha.size(); ++k)
            {
                dalpha[k] += wd[k];
            }
        }
    }
}

void WeightGrid::build_dipole()
{
    cw_.assign(1, std::vector<double>(nrxx_, 0.0));
    observable_offset_.assign(1, 0.0);
    const double lz = ucell_.latvec.e33 * ucell_.lat0;
    // Branch A: periodic saw frame.  The density weight is -Lz*s(x), and
    // the ionic part of p_z is Lz*sum Z*s(x_I).
    if (type_ == WeightType::DipoleSaw)
    {
        for (int ir = 0; ir < nrxx_; ++ir)
        {
            const double x = grid_fraction(ir).z;
            cw_[0][ir] = -lz * DipoleObserver::saw(dipole_pos_max_,
                                                   dipole_pos_dec_, x);
        }
        int iat = 0;
        for (int it = 0; it < ucell_.ntype; ++it)
        {
            for (int ia = 0; ia < ucell_.atoms[it].na; ++ia)
            {
                double x = ucell_.atoms[it].taud[ia].z;
                x -= std::floor(x);
                observable_offset_[0]
                    += ucell_.atoms[it].ncpp.zv * lz
                       * DipoleObserver::saw(dipole_pos_max_,
                                             dipole_pos_dec_, x);
                ++iat;
            }
        }
    }
    // Branch B: molecular frame about the Cartesian origin.  Delta semantics
    // subtract the reference dipole, so the charged-cell origin dependence
    // cancels; the raw absolute value keeps this convention in the report.
    else
    {
        for (int ir = 0; ir < nrxx_; ++ir)
        {
            cw_[0][ir] = -grid_position(ir)[dipole_axis_];
        }
        int iat = 0;
        for (int it = 0; it < ucell_.ntype; ++it)
        {
            for (int ia = 0; ia < ucell_.atoms[it].na; ++ia)
            {
                const ModuleBase::Vector3<double> r
                    = ucell_.atoms[it].taud[ia] * ucell_.latvec * ucell_.lat0;
                observable_offset_[0]
                    += ucell_.atoms[it].ncpp.zv * r[dipole_axis_];
                ++iat;
            }
        }
    }
    // A dipole does not form a partition of unity; maxdev has no meaning.
    maxdev_ = 0.0;
}

namespace
{
// Grid point / atom coincidence threshold (Bohr): within this distance the
// Becke weight of the coinciding atom is exactly 1 and every other weight
// exactly 0 (the cell function s(+-1) = {1, 0} with s'(+-1) = 0), so all
// position derivatives vanish identically and the raw kernel would hit a
// 0/0 at mu = +-1.  Treating the point as zero is exact in the limit.
const double k_deriv_eps = 1e-8;
} // namespace

void WeightGrid::build_mbis_derivatives()
{
    // Frozen-partition MBIS derivatives at fixed (N,zeta).
    //   force : d w_alpha/dR_J  = (1_{J in alpha} - w_alpha) zeta_J w_J (r-R_J)/d
    //   strain: d w_alpha/deps_ab = -(1_{J in alpha} - w_alpha) zeta_J w_J (r-R_J)_a (r-R_J)_b / d
    // Matches the module constraint_force / stress kernels.
    if (static_cast<int>(mbis_zeta_.size()) != nat_ || nrxx_ <= 0)
    {
        ModuleBase::WARNING_QUIT("WeightGrid::build_mbis_derivatives",
            "build_mbis(rho) must run before build_derivatives() for MBIS");
    }
    const std::size_t nal = constraint_atoms_.size();
    dw_.assign(nal, std::vector<double>(static_cast<std::size_t>(nat_) * 3
                                        * nrxx_, 0.0));
    dwe_.assign(nal, std::vector<double>(static_cast<std::size_t>(9) * nrxx_, 0.0));
    const std::vector<ModuleBase::Vector3<double>> taud = atom_fractional_positions();
    std::vector<std::vector<char>> in_alpha(nat_, std::vector<char>(nal, 0));
    for (std::size_t a = 0; a < nal; ++a)
        for (const int iat : constraint_atoms_[a])
            if (iat >= 0 && iat < nat_) in_alpha[iat][a] = 1;
    auto comp = [](const ModuleBase::Vector3<double>& v, int k) {
        return (k == 0) ? v.x : (k == 1) ? v.y : v.z;
    };
    for (int ir = 0; ir < nrxx_; ++ir)
    {
        const ModuleBase::Vector3<double> rfrac = grid_fraction(ir);
        for (int J = 0; J < nat_; ++J)
        {
            const ModuleBase::Vector3<double> disp = min_image_displacement(taud[J], rfrac);
            const double d = disp.norm();
            if (d < 1e-12) continue;
            const double zJ = mbis_zeta_[J];
            const double wJ = w_[J][ir];
            const double pref = zJ * wJ / d;    // force factor
            const double prefs = -zJ * wJ / d;  // strain factor (d/deps = v_a v_b / d)
            for (std::size_t a = 0; a < nal; ++a)
            {
                const double coef = (in_alpha[J][a] ? 1.0 : 0.0) - cw_[a][ir];
                const std::size_t base = static_cast<std::size_t>(J * 3) * nrxx_ + ir;
                for (int k = 0; k < 3; ++k) dw_[a][base + k * nrxx_] += coef * pref * comp(disp, k);
                for (int aa = 0; aa < 3; ++aa)
                    for (int bb = 0; bb < 3; ++bb)
                        dwe_[a][static_cast<std::size_t>(aa * 3 + bb) * nrxx_ + ir]
                            += coef * prefs * comp(disp, aa) * comp(disp, bb);
            }
        }
    }
}

namespace
{
// Fill the plain-pointer device description shared by the MBIS force/stress
// contractions.  The per-atom vectors are flattened because the device backend
// takes contiguous arrays.
void fill_mbis_deriv_grid(const UnitCell& ucell,
                          const ModulePW::PW_Basis* rho_basis,
                          const int nat,
                          const int nalpha,
                          const int nrxx,
                          const std::vector<std::vector<double>>& w,
                          const std::vector<std::vector<double>>& cw,
                          const std::vector<std::vector<int>>& constraint_atoms,
                          const std::vector<double>& zeta,
                          const std::vector<double>& dens,
                          const std::vector<double>& mu,
                          const std::vector<ModuleBase::Vector3<double>>& taud,
                          std::vector<double>& w_flat,
                          std::vector<double>& cw_flat,
                          std::vector<double>& taud_flat,
                          std::vector<int>& in_alpha,
                          MbisDerivGrid& g)
{
    w_flat.resize(static_cast<std::size_t>(nat) * nrxx);
    for (int a = 0; a < nat; ++a)
        for (int ir = 0; ir < nrxx; ++ir)
            w_flat[static_cast<std::size_t>(a) * nrxx + ir] = w[a][ir];
    cw_flat.resize(static_cast<std::size_t>(nalpha) * nrxx);
    for (int a = 0; a < nalpha; ++a)
        for (int ir = 0; ir < nrxx; ++ir)
            cw_flat[static_cast<std::size_t>(a) * nrxx + ir] = cw[a][ir];
    taud_flat.resize(static_cast<std::size_t>(nat) * 3);
    for (int a = 0; a < nat; ++a)
    {
        taud_flat[3 * a + 0] = taud[a].x;
        taud_flat[3 * a + 1] = taud[a].y;
        taud_flat[3 * a + 2] = taud[a].z;
    }
    in_alpha.assign(static_cast<std::size_t>(nat) * nalpha, 0);
    for (int alpha = 0; alpha < nalpha; ++alpha)
        for (const int iat : constraint_atoms[alpha])
            if (iat >= 0 && iat < nat)
                in_alpha[static_cast<std::size_t>(iat) * nalpha + alpha] = 1;

    const double lat0 = ucell.lat0;
    g.nat = nat;
    g.nalpha = nalpha;
    g.nrxx = nrxx;
    g.nx = rho_basis->nx;
    g.ny = rho_basis->ny;
    g.nz = rho_basis->nz;
    g.nplane = rho_basis->nplane;
    g.startz_current = rho_basis->startz_current;
    g.cell[0] = ucell.latvec.e11 * lat0;
    g.cell[1] = ucell.latvec.e12 * lat0;
    g.cell[2] = ucell.latvec.e13 * lat0;
    g.cell[3] = ucell.latvec.e21 * lat0;
    g.cell[4] = ucell.latvec.e22 * lat0;
    g.cell[5] = ucell.latvec.e23 * lat0;
    g.cell[6] = ucell.latvec.e31 * lat0;
    g.cell[7] = ucell.latvec.e32 * lat0;
    g.cell[8] = ucell.latvec.e33 * lat0;
    g.taud = taud_flat.data();
    g.w = w_flat.data();
    g.cw = cw_flat.data();
    g.dens = dens.data();
    g.zeta = zeta.data();
    g.in_alpha = in_alpha.data();
    g.mu = mu.data();
    g.dV = rho_basis->omega / static_cast<double>(rho_basis->nxyz);
}
} // namespace

bool WeightGrid::mbis_force_gpu(const std::vector<double>& dens_flat,
                                const std::vector<double>& mu,
                                std::vector<double>& force) const
{
    if (!mbis_gpu_deriv_ || nat_ <= 0 || nrxx_ <= 0
        || dens_flat.size() != static_cast<std::size_t>(nconstraint()) * nrxx_
        || mu.size() != static_cast<std::size_t>(nconstraint()))
    {
        return false;
    }
    std::vector<double> w_flat, cw_flat, taud_flat;
    std::vector<int> in_alpha;
    MbisDerivGrid g;
    fill_mbis_deriv_grid(ucell_, rho_basis_, nat_, nconstraint(), nrxx_, w_, cw_,
                         constraint_atoms_, mbis_zeta_, dens_flat, mu,
                         atom_fractional_positions(), w_flat, cw_flat, taud_flat,
                         in_alpha, g);
    return constraint::mbis_force_gpu(g, force);
}

bool WeightGrid::mbis_stress_gpu(const std::vector<double>& dens_flat,
                                 const std::vector<double>& mu,
                                 std::vector<double>& stress) const
{
    if (!mbis_gpu_deriv_ || nat_ <= 0 || nrxx_ <= 0
        || dens_flat.size() != static_cast<std::size_t>(nconstraint()) * nrxx_
        || mu.size() != static_cast<std::size_t>(nconstraint()))
    {
        return false;
    }
    std::vector<double> w_flat, cw_flat, taud_flat;
    std::vector<int> in_alpha;
    MbisDerivGrid g;
    fill_mbis_deriv_grid(ucell_, rho_basis_, nat_, nconstraint(), nrxx_, w_, cw_,
                         constraint_atoms_, mbis_zeta_, dens_flat, mu,
                         atom_fractional_positions(), w_flat, cw_flat, taud_flat,
                         in_alpha, g);
    return constraint::mbis_stress_gpu(g, stress);
}

void WeightGrid::build_derivatives()
{
    // Branch: the dipole density weight is a fixed function of the grid, not
    // of atomic positions.  Its force comes from the ionic offset derivative
    // instead, so an all-zero derivative grid is exact (and avoids the
    // expensive Becke derivative build).
    if (is_dipole())
    {
        dw_.assign(1, std::vector<double>(nat_ * 3 * nrxx_, 0.0));
        dwe_.clear();
        return;
    }
    // Correctness guard (P0): MBIS weights are density-dependent and, in the
    // constrained phase, FROZEN from the reference density. The production
    // force/stress kernel consumes dw_ = d w_alpha / dR_J. For the frozen MBIS
    // partition the exact derivative (at frozen N,zeta) is
    //   d w_alpha/dR_J = (1_{J in alpha} - w_alpha) * (-zeta_J) * w_J * u_J ,
    //   u_J = (R_J - r)/d_J (periodic minimum image).
    // The MBIS branch below implements this (build_mbis_derivatives, or the
    // direct device contraction). Falling through to the Becke derivative
    // would silently produce a WRONG force/stress for MBIS, so it must never
    // reach the generic path. SCF-only runs never call this.
    if (is_mbis())
    {
        // Branch A: device run with a usable GPU -> arm the direct contraction.
        // The frozen-partition MBIS derivative is closed-form at each grid
        // point, so the force/stress kernels consume w_/cw_ directly and we
        // skip the O(nalpha*nat*3*nrxx) dw_ and O(nalpha*9*nrxx) dwe_ grids.
        if (PARAM.inp.device == "gpu" && mbis_alm::mbis_gpu_available())
        {
            mbis_gpu_deriv_ = true;
            dw_.clear();
            dwe_.clear();
            return;
        }
        // Branch B: CPU fallback -> build the generic derivative grids.
        mbis_gpu_deriv_ = false;
        // Branch: device=gpu was requested but no device backend is usable.
        // The fixed-point path already logs its fallback; report the silent
        // force/stress fallback too, otherwise "ran fine" hides that the
        // device contraction never ran.
        if (PARAM.inp.device == "gpu")
        {
            static bool mbis_gpu_deriv_reported = false;
            if (!mbis_gpu_deriv_reported)
            {
                mbis_gpu_deriv_reported = true;
                GlobalV::ofs_running
                    << "[constraint] WARNING: device=gpu but no GPU backend is "
                       "available; MBIS force/stress derivatives fall back to "
                       "the CPU generic grids\n";
            }
        }
        build_mbis_derivatives();
        return;
    }
    // Branch: the periodic Hirshfeld backend has its own smooth quotient
    // derivative; using the Becke minimum-image kernel here would be wrong.
    if (is_hirshfeld())
    {
        build_hirshfeld_derivatives();
        return;
    }
    // Per-atom fractional (direct) coordinates — same geometry setup as
    // build(): the derivative grid is a pure function of the geometry and
    // must be recomputed together with the weights.
    const std::vector<ModuleBase::Vector3<double>> taud
        = atom_fractional_positions();

    std::vector<double> dRR(nat_ * nat_, 0.0);
    std::vector<double> pair_dir(nat_ * nat_ * 3, 0.0);
    for (int I = 0; I < nat_; ++I)
    {
        for (int J = I + 1; J < nat_; ++J)
        {
            // pair_dir is R_I - R_K for the minimum-image pair, matching the
            // dRR scalar.  It cannot be reconstructed from the grid-centered
            // drR/eR at a periodic boundary.
            const ModuleBase::Vector3<double> disp
                = min_image_displacement(taud[J], taud[I]);
            const double d = disp.norm();
            dRR[I * nat_ + J] = d;
            dRR[J * nat_ + I] = d;
            for (int dd = 0; dd < 3; ++dd)
            {
                const double dir = disp[dd] / d;
                pair_dir[(I * nat_ + J) * 3 + dd] = dir;
                pair_dir[(J * nat_ + I) * 3 + dd] = -dir;
            }
        }
    }

    // Involved-center set (same neighbor rule as build()).
    const bool screen = screening_radius_ > 0.0;
    std::vector<int> iR(nat_);
    std::iota(iR.begin(), iR.end(), 0);

    // Reverse map atom -> constraints, used to distribute each atom center's
    // strain derivative to every fragment constraint that contains it.
    std::vector<std::vector<int>> atom_to_constraint(nat_);
    for (size_t alpha = 0; alpha < constraint_atoms_.size(); ++alpha)
    {
        for (const int iat : constraint_atoms_[alpha])
        {
            atom_to_constraint[iat].push_back(static_cast<int>(alpha));
        }
    }

    // Per-atom derivative cache (zero-initialized; coincident grid points
    // stay zero by the exact argument above).
    wat_deriv_.assign(nat_, std::vector<double>(nat_ * 3 * nrxx_, 0.0));
    dwe_.assign(constraint_atoms_.size(),
                std::vector<double>(9 * nrxx_, 0.0));
    std::vector<double> drR(nat_);
    std::vector<double> eR(nat_ * 3, 0.0);
    std::vector<int> neigh;

    for (int ir = 0; ir < nrxx_; ++ir)
    {
        const ModuleBase::Vector3<double> rfrac = grid_fraction(ir);

        // Distances and direction cosines to every atom (nearest periodic
        // image; eR points from the grid point toward the atom, the M0
        // kernel convention).
        bool on_atom = false;
        for (int I = 0; I < nat_; ++I)
        {
            const ModuleBase::Vector3<double> disp
                = min_image_displacement(taud[I], rfrac);
            drR[I] = disp.norm();
            on_atom = on_atom || drR[I] < k_deriv_eps;
            if (drR[I] > k_deriv_eps)
            {
                // eR points from the grid point toward the atom (the M0
                // kernel convention); min_image_displacement above returns
                // the atom -> grid-point vector, hence the sign flip.
                for (int d = 0; d < 3; ++d)
                {
                    eR[3 * I + d] = -disp[d] / drR[I];
                }
            }
            else
            {
                // Coincident atom: leave eR zero; the point is skipped below.
                for (int d = 0; d < 3; ++d)
                {
                    eR[3 * I + d] = 0.0;
                }
            }
        }

        if (on_atom)
        {
            // Branch A: grid point coincides with an atom.  Every weight
            // derivative vanishes identically (see k_deriv_eps comment);
            // the cached grid is already zero-initialized, so skip the
            // kernel (which would divide 0 by 0 at mu = +-1).
            continue;
        }

        // Branch B: regular grid point — evaluate the M0 kernel for every
        // involved weight center against every atom position.
        if (screen)
        {
            neigh.clear();
            for (int I = 0; I < nat_; ++I)
            {
                if (drR[I] <= screening_radius_)
                {
                    neigh.push_back(I);
                }
            }
            if (neigh.empty())
            {
                neigh = iR;
            }
        }
        else
        {
            neigh = iR;
        }

        for (size_t ic = 0; ic < neigh.size(); ++ic)
        {
            const int iat = neigh[ic];
            for (int J = 0; J < nat_; ++J)
            {
                double dw[3] = {0.0, 0.0, 0.0};
                Grid::Partition::w_becke_adjusted_deriv(
                    nat_, drR.data(), dRR.data(), radii_.data(), eR.data(),
                    pair_dir.data(),
                    static_cast<int>(neigh.size()), neigh.data(),
                    static_cast<int>(ic), J, dw);
                for (int d = 0; d < 3; ++d)
                {
                    wat_deriv_[iat][(J * 3 + d) * nrxx_ + ir] = dw[d];
                }
            }
            double dwe[9] = {0.0, 0.0, 0.0, 0.0, 0.0,
                             0.0, 0.0, 0.0, 0.0};
            Grid::Partition::w_becke_adjusted_strain_deriv(
                nat_, drR.data(), dRR.data(), radii_.data(), eR.data(),
                pair_dir.data(), static_cast<int>(neigh.size()), neigh.data(),
                static_cast<int>(ic), dwe);
            for (const int alpha : atom_to_constraint[iat])
            {
                for (int k = 0; k < 9; ++k)
                {
                    dwe_[alpha][k * nrxx_ + ir] += dwe[k];
                }
            }
        }
    }

    // Derive per-constraint derivative grids from the per-atom cache
    // (fragment constraints: sum the fragment atoms' derivatives).
    dw_.assign(constraint_atoms_.size(), std::vector<double>(nat_ * 3 * nrxx_, 0.0));
    for (size_t alpha = 0; alpha < constraint_atoms_.size(); ++alpha)
    {
        for (const int iat : constraint_atoms_[alpha])
        {
            const std::vector<double>& wd = wat_deriv_[iat];
            std::vector<double>& dalpha = dw_[alpha];
            for (size_t k = 0; k < dalpha.size(); ++k)
            {
                dalpha[k] += wd[k];
            }
        }
    }
}

double WeightGrid::dipole_atom_offset_derivative(const int alpha,
                                                 const int J,
                                                 const int d) const
{
    // Guard: only the single dipole constraint carries an offset.
    if (alpha != 0 || !is_dipole() || J < 0 || J >= nat_ || d < 0 || d > 2)
    {
        return 0.0;
    }
    // Locate the atom in the UnitCell (global iat order).
    int iat = 0;
    for (int it = 0; it < ucell_.ntype; ++it)
    {
        for (int ia = 0; ia < ucell_.atoms[it].na; ++ia)
        {
            // Branch: this is the requested global atom.
            if (iat == J)
            {
                const double zv = ucell_.atoms[it].ncpp.zv;
                // Branch A: molecular offset Z*R_axis -> derivative Z on
                // the selected axis only.
                if (type_ == WeightType::DipoleMolecular)
                {
                    return (d == dipole_axis_) ? zv : 0.0;
                }
                // Branch B: saw offset Lz*Z*s(x) -> Z*ds/dx for z only
                // (d/dz = ds/dx * dx/dz, and Lz*dx/dz = 1).
                if (d == 2)
                {
                    double x = ucell_.atoms[it].taud[ia].z;
                    x -= std::floor(x);
                    return zv * DipoleObserver::saw_slope(
                                    dipole_pos_max_, dipole_pos_dec_, x);
                }
                return 0.0;
            }
            ++iat;
        }
    }
    return 0.0;
}

void WeightGrid::set_dipole_saw_pos(const double pos_max)
{
    // Guard: only the saw source has a movable decay plane.
    if (type_ != WeightType::DipoleSaw)
    {
        return;
    }
    dipole_pos_max_ = pos_max;
    // The old derivative grid (all zeros) is still valid in value, but drop
    // it so a later build_derivatives() cannot be mistaken for the new
    // geometry's cache.
    dw_.clear();
    build();
}

void WeightGrid::set_constraint_atoms(
    const std::vector<std::vector<int>>& atoms)
{
    constraint_atoms_ = atoms;
    // Branch A: per-atom weights not built yet (set before build()).
    // build() derives cw_ from constraint_atoms_ itself, so nothing else to do.
    if (w_.empty())
    {
        return;
    }
    // Branch B: per-atom weights cached (set after build()).
    // Re-derive per-constraint weights from the cached per-atom weights.
    cw_.assign(constraint_atoms_.size(), std::vector<double>(nrxx_, 0.0));
    for (size_t alpha = 0; alpha < constraint_atoms_.size(); ++alpha)
    {
        for (const int iat : constraint_atoms_[alpha])
        {
            for (int ir = 0; ir < nrxx_; ++ir)
            {
                cw_[alpha][ir] += w_[iat][ir];
            }
        }
    }
    // Branch B (derivatives): the per-atom derivative cache is also
    // geometry-derived, so a post-build constraint-map change must re-derive
    // the per-constraint derivative grid the same way.
    if (!wat_deriv_.empty())
    {
        dw_.assign(constraint_atoms_.size(),
                   std::vector<double>(nat_ * 3 * nrxx_, 0.0));
        for (size_t alpha = 0; alpha < constraint_atoms_.size(); ++alpha)
        {
            for (const int iat : constraint_atoms_[alpha])
            {
                const std::vector<double>& wd = wat_deriv_[iat];
                std::vector<double>& dalpha = dw_[alpha];
                for (size_t k = 0; k < dalpha.size(); ++k)
                {
                    dalpha[k] += wd[k];
                }
            }
        }
    }
}

void WeightGrid::build_mbis(const std::vector<double>& rho_total)
{
    // Gather the rank-local density slices into the full FFT grid so the
    // (global) MBIS iteration can run on every pool rank; the weights are
    // scattered back to the rank-local layout afterwards.  The real-space grid
    // is distributed as contiguous z-plane blocks: local ir maps to global
    // nxy*startz_current + ir.
    if (static_cast<int>(rho_total.size()) != rho_basis_->nrxx)
    {
        ModuleBase::WARNING_QUIT("WeightGrid::build_mbis",
            "rho_total must be the rank-local density (size nrxx).");
    }
    // Density index is z-fastest: global ig = ixy*nz + iz, local
    // ir = ixy*nplane + iz_local (see pw_grid_bridge.h / Parallel_Grid::reduce).
    // So gather the rank-local blocks into a concatenated buffer, then reindex
    // (a permutation) into the global z-fastest grid.
    int pool_np = 1, poolrank = 0;
#ifdef __MPI
    pool_np = rho_basis_->poolnproc;
    poolrank = rho_basis_->poolrank;
#endif
    // Device availability decides whether the multi-rank path distributes the
    // MBIS iteration (each rank keeps its local slice and only N/MR are
    // allreduced) instead of gathering everything to the pool root.
    const bool mbis_gpu_ok = (PARAM.inp.device == "gpu"
                              && mbis_alm::mbis_gpu_available());
    const bool distributed_gpu = (pool_np > 1 && mbis_gpu_ok);
    std::vector<double> rho_full;
#ifdef __MPI
    if (pool_np > 1 && !distributed_gpu)
    {
        const int nxy = rho_basis_->nxy;
        const int nz = rho_basis_->nz;
        std::vector<int> counts(pool_np), displs(pool_np);
        int acc = 0;
        for (int ip = 0; ip < pool_np; ++ip)
        {
            const int z0 = rho_basis_->startz[ip];
            const int z1 = (ip + 1 < pool_np) ? rho_basis_->startz[ip + 1] : nz;
            counts[ip] = nxy * (z1 - z0);
            displs[ip] = acc;
            acc += counts[ip];
        }
        // Only the pool root needs the full density (it runs the global MBIS
        // iteration); other ranks just send their slice (no O(nxyz) buffer).
        std::vector<double> rho_cat(poolrank == 0 ? rho_basis_->nxyz : 0, 0.0);
        MPI_Gatherv(rho_total.data(), rho_basis_->nrxx, MPI_DOUBLE,
                    rho_cat.data(), counts.data(), displs.data(), MPI_DOUBLE,
                    0, POOL_WORLD);
        // Branch: the root reindexes the concatenated gather into the global
        // z-fastest grid consumed by compute_mbis.
        if (poolrank == 0)
        {
            rho_full.assign(rho_basis_->nxyz, 0.0);
            for (int ip = 0; ip < pool_np; ++ip)
            {
                const int z0 = rho_basis_->startz[ip];
                const int z1 = (ip + 1 < pool_np) ? rho_basis_->startz[ip + 1] : nz;
                const int npl = z1 - z0;
                const int base = displs[ip];
                for (int ixy = 0; ixy < nxy; ++ixy)
                    for (int izl = 0; izl < npl; ++izl)
                        rho_full[ixy * nz + z0 + izl] = rho_cat[base + ixy * npl + izl];
            }
        }
    }
    else
#endif
    if (!distributed_gpu)
    {
        // Serial pool: local layout already equals the global z-fastest layout.
        rho_full = rho_total;
    }
    int n[3] = {rho_basis_->nx, rho_basis_->ny, rho_basis_->nz};
    mbis_alm::Vec3 a[3];
    a[0] = mbis_alm::Vec3{ucell_.latvec.e11 * ucell_.lat0,
                          ucell_.latvec.e12 * ucell_.lat0,
                          ucell_.latvec.e13 * ucell_.lat0};
    a[1] = mbis_alm::Vec3{ucell_.latvec.e21 * ucell_.lat0,
                          ucell_.latvec.e22 * ucell_.lat0,
                          ucell_.latvec.e23 * ucell_.lat0};
    a[2] = mbis_alm::Vec3{ucell_.latvec.e31 * ucell_.lat0,
                          ucell_.latvec.e32 * ucell_.lat0,
                          ucell_.latvec.e33 * ucell_.lat0};
    const mbis_alm::Grid grid = mbis_alm::make_grid(n, a);

    std::vector<mbis_alm::Vec3> R;
    std::vector<double> Zv;
    R.reserve(nat_);
    Zv.reserve(nat_);
    for (int it = 0; it < ucell_.ntype; ++it)
        for (int ia = 0; ia < ucell_.atoms[it].na; ++ia)
        {
            const ModuleBase::Vector3<double>& t = ucell_.atoms[it].tau[ia];
            R.push_back(mbis_alm::Vec3{t.x * ucell_.lat0, t.y * ucell_.lat0,
                                       t.z * ucell_.lat0});
            Zv.push_back(ucell_.atoms[it].ncpp.zv);
        }
    const std::vector<mbis_alm::Atom> atoms = mbis_alm::make_atoms(R, Zv);

    mbis_alm::MbisConfig cfg;
    cfg.cutoff = PARAM.inp.constraint_mbis_cutoff;  // bohr; input-tunable for charged/diffuse cells
    cfg.max_iter = std::max(1, PARAM.inp.constraint_mbis_max_iter);
    cfg.tol = std::max(1e-14, PARAM.inp.constraint_mbis_tol);
    cfg.damp = 0.5;
    cfg.images = PARAM.inp.constraint_mbis_images;
    cfg.init_zeta = 1.0;
    cfg.warm_N = mbis_N_;
    cfg.warm_zeta = mbis_zeta_;
    // Branch: when the run is on the GPU device, the (pool-root) MBIS fixed
    // point uses the CUDA/HIP backend.  Non-root ranks never reach this code;
    // on a GPU-less node compute_mbis GPU dispatch falls back to the CPU.
    cfg.use_gpu = (PARAM.inp.device == "gpu");
    // Branch: report the backend actually used once per run so a silent CPU
    // fallback (e.g. a GPU-less node with device=gpu) is visible in the log.
    static bool mbis_gpu_reported = false;
    if (cfg.use_gpu && !mbis_gpu_reported && (pool_np == 1 || poolrank == 0))
    {
        mbis_gpu_reported = true;
        if (mbis_alm::mbis_gpu_available())
        {
            // Branch: a multi-rank pool distributes the iteration over the
            // ranks (each rank's GPU handles its local z-plane block).
            if (distributed_gpu)
            {
                GlobalV::ofs_running
                    << "[constraint] MBIS fixed point on GPU (device backend, "
                    << pool_np << " pool ranks)\n";
            }
            else
            {
                GlobalV::ofs_running
                    << "[constraint] MBIS fixed point on GPU (device backend)\n";
            }
        }
        else
        {
            ModuleBase::WARNING("WeightGrid::build_mbis",
                "device=gpu but no GPU backend/device is available; "
                "MBIS falls back to the CPU fixed point");
        }
    }
    // Only the pool root runs the global (and expensive) MBIS iteration.  The
    // per-rank local slices are packed on the root and Scatterv'd, so non-root
    // ranks never hold an O(nxyz) copy of the weights.
    std::vector<double> Nv(nat_, 0.0), zv(nat_, 0.0);
    std::vector<double> w_local(static_cast<std::size_t>(nat_) * nrxx_, 0.0);
    std::vector<double> w_flat; // root only
    const int nxy_s = rho_basis_->nxy;
    const int nz_s = rho_basis_->nz;
#ifdef __MPI
    // Branch: distributed device fixed point (multi-rank pool).  Each rank
    // owns its local z-plane block on its own GPU; only the global population
    // and mean-radius sums are allreduced per iteration.  This avoids the
    // root gather/scatter entirely and uses every rank's GPU.
    if (distributed_gpu)
    {
        std::vector<double> N(nat_, 0.0), zeta(nat_, 0.0);
        const bool have_warm = (static_cast<int>(cfg.warm_N.size()) == nat_
                                && static_cast<int>(cfg.warm_zeta.size()) == nat_);
        for (int a = 0; a < nat_; ++a)
        {
            N[a] = have_warm ? cfg.warm_N[a] : Zv[a];
            zeta[a] = have_warm ? cfg.warm_zeta[a] : cfg.init_zeta;
        }
        // Persistent workspace: upload rho/atoms/images once, then only the
        // current N/zeta crosses the bus in each fixed-point iteration.
        mbis_alm::MbisGpuLocalWorkspace workspace;
        if (!workspace.init(rho_total, grid, rho_basis_->nplane,
                            rho_basis_->startz_current, atoms, cfg))
        {
            ModuleBase::WARNING_QUIT("WeightGrid::build_mbis",
                "distributed MBIS device workspace init failed");
        }
        std::vector<std::vector<double>> w_step;
        std::vector<double> Nloc, MRloc, red(2 * nat_, 0.0);
        for (int it = 0; it < cfg.max_iter; ++it)
        {
            if (!workspace.step(N, zeta, false, w_step, Nloc, MRloc))
            {
                ModuleBase::WARNING_QUIT("WeightGrid::build_mbis",
                    "distributed MBIS device step failed");
            }
            for (int a = 0; a < nat_; ++a)
            {
                red[a] = Nloc[a];
                red[nat_ + a] = MRloc[a];
            }
            MPI_Allreduce(MPI_IN_PLACE, red.data(), 2 * nat_, MPI_DOUBLE,
                          MPI_SUM, POOL_WORLD);
            double res = 0.0;
            std::vector<double> Nn(nat_), zn(nat_);
            for (int a = 0; a < nat_; ++a)
            {
                const double na = red[a];
                const double mr = red[nat_ + a];
                Nn[a] = na;
                zn[a] = (na > 1e-12 && mr > 1e-12) ? 3.0 * na / mr : zeta[a];
                zn[a] = std::max(zn[a], 1e-2);
                res = std::max(res, std::abs(na - N[a]));
            }
            for (int a = 0; a < nat_; ++a)
            {
                N[a] = (1.0 - cfg.damp) * N[a] + cfg.damp * Nn[a];
                zeta[a] = (1.0 - cfg.damp) * zeta[a] + cfg.damp * zn[a];
            }
            if (res < cfg.tol)
            {
                break;
            }
        }
        // Final fill with the converged (damped) parameters.
        if (!workspace.step(N, zeta, true, w_step, Nloc, MRloc))
        {
            ModuleBase::WARNING_QUIT("WeightGrid::build_mbis",
                "distributed MBIS final device step failed");
        }
        for (int a = 0; a < nat_; ++a)
            for (int ir = 0; ir < nrxx_; ++ir)
                w_local[static_cast<std::size_t>(a) * nrxx_ + ir]
                    = w_step[a][static_cast<std::size_t>(ir)];
        Nv = N;
        zv = zeta;
    }
#endif

    if (!distributed_gpu && (pool_np == 1 || poolrank == 0))
    {
        bool got_flat = false;
        // Branch: the device backend can hand the weights back already flat,
        // avoiding the nested-vector (out.w) round-trip in the production path.
        if (cfg.use_gpu && mbis_alm::mbis_gpu_available())
        {
            double D = 0.0;
            got_flat = mbis_alm::compute_mbis_gpu_flat(rho_full, grid, atoms, cfg,
                                                       w_flat, Nv, zv, D);
        }
        if (!got_flat)
        {
            const mbis_alm::MbisState st
                = mbis_alm::compute_mbis(rho_full, grid, atoms, cfg);
            w_flat.assign(static_cast<std::size_t>(nat_) * rho_basis_->nxyz, 0.0);
            for (int iat = 0; iat < nat_; ++iat)
                for (int ig = 0; ig < rho_basis_->nxyz; ++ig)
                    w_flat[static_cast<std::size_t>(iat) * rho_basis_->nxyz + ig]
                        = st.w[iat][ig];
            Nv = st.N;
            zv = st.zeta;
        }
    }
#ifdef __MPI
    if (pool_np > 1 && !distributed_gpu)
    {
        std::vector<int> scounts(pool_np), sdispl(pool_np);
        int acc = 0;
        for (int ip = 0; ip < pool_np; ++ip)
        {
            const int z0 = rho_basis_->startz[ip];
            const int z1 = (ip + 1 < pool_np) ? rho_basis_->startz[ip + 1] : nz_s;
            scounts[ip] = nat_ * nxy_s * (z1 - z0);
            sdispl[ip] = acc;
            acc += scounts[ip];
        }
        // Branch: the root packs each rank's local-layout [iat][local] block.
        std::vector<double> scat(poolrank == 0
                                     ? static_cast<std::size_t>(nat_) * rho_basis_->nxyz
                                     : 0, 0.0);
        if (poolrank == 0)
        {
            for (int ip = 0; ip < pool_np; ++ip)
            {
                const int z0 = rho_basis_->startz[ip];
                const int z1 = (ip + 1 < pool_np) ? rho_basis_->startz[ip + 1] : nz_s;
                const int npl = z1 - z0;
                const int rxx = nxy_s * npl;
                const int dpl = sdispl[ip];
                for (int ixy = 0; ixy < nxy_s; ++ixy)
                    for (int izl = 0; izl < npl; ++izl)
                    {
                        const int ig = ixy * nz_s + z0 + izl;
                        const int loc = ixy * npl + izl;
                        for (int iat = 0; iat < nat_; ++iat)
                            scat[static_cast<std::size_t>(dpl) + iat * rxx + loc]
                                = w_flat[static_cast<std::size_t>(iat) * rho_basis_->nxyz + ig];
                    }
            }
        }
        MPI_Scatterv(scat.data(), scounts.data(), sdispl.data(), MPI_DOUBLE,
                     w_local.data(), nat_ * nrxx_, MPI_DOUBLE, 0, POOL_WORLD);
        MPI_Bcast(Nv.data(), nat_, MPI_DOUBLE, 0, POOL_WORLD);
        MPI_Bcast(zv.data(), nat_, MPI_DOUBLE, 0, POOL_WORLD);
    }
#endif
    if (pool_np == 1 && !distributed_gpu)
    {
        // Serial pool: local layout is already the global z-fastest layout
        // (nrxx == nxyz), so hand the root's packed weights over directly
        // instead of copying nat*nxyz doubles a second time.
        w_local.swap(w_flat);
    }
    mbis_N_ = Nv;
    mbis_zeta_ = zv;

    w_.assign(nat_, std::vector<double>(nrxx_, 0.0));
    rem_.assign(nrxx_, 0.0);
    max_rem_ = 0.0;
    for (int iat = 0; iat < nat_; ++iat)
        for (int ir = 0; ir < nrxx_; ++ir)
            w_[iat][ir] = w_local[static_cast<std::size_t>(iat) * nrxx_ + ir];

    cw_.assign(constraint_atoms_.size(), std::vector<double>(nrxx_, 0.0));
    for (std::size_t alpha = 0; alpha < constraint_atoms_.size(); ++alpha)
        for (const int iat : constraint_atoms_[alpha])
            for (int ir = 0; ir < nrxx_; ++ir)
                cw_[alpha][ir] += w_[iat][ir];

    double local_maxdev = 0.0;
    for (int ir = 0; ir < nrxx_; ++ir)
    {
        double s = 0.0;
        for (int iat = 0; iat < nat_; ++iat)
            s += w_[iat][ir];
        local_maxdev = std::max(local_maxdev, std::abs(s - 1.0));
    }
    maxdev_ = local_maxdev;
    // Rank 0 computes the global MBIS weights but every rank then owns only a
    // z-slab, so maxdev_ is rank-local until reduced.  Match build() and
    // build_hirshfeld() so the POU audit is the same on every rank.
    Parallel_Reduce::reduce_max_pool(rho_basis_->poolnproc, maxdev_);
}

void WeightGrid::init_zero()
{
    w_.assign(nat_, std::vector<double>(nrxx_, 0.0));
    rem_.assign(nrxx_, 0.0);
    max_rem_ = 0.0;
    cw_.assign(constraint_atoms_.size(), std::vector<double>(nrxx_, 0.0));
    maxdev_ = 0.0;
}

bool WeightGrid::basin_dipole_report(const std::vector<double>& rho_total,
                                     BasinDipoleReport& out) const
{
    out = BasinDipoleReport{};
    // Guard: the report needs MBIS weights for this density and a matching
    // local-grid layout.  Anything else is a caller error, not a zero report.
    if (!is_mbis() || nrxx_ <= 0 || nat_ <= 0
        || static_cast<int>(w_.size()) != nat_
        || static_cast<int>(rho_total.size()) != nrxx_)
    {
        return false;
    }

    const double dV = rho_basis_->omega
                      / static_cast<double>(rho_basis_->nxyz);
    const std::vector<ModuleBase::Vector3<double>> taud
        = atom_fractional_positions();

    // Cartesian positions and valence charges in the global atom order used
    // by w_ (species-major, then atom-within-species).
    std::vector<ModuleBase::Vector3<double>> Rcart(nat_);
    std::vector<double> Zv(nat_);
    {
        int iat = 0;
        for (int it = 0; it < ucell_.ntype; ++it)
        {
            for (int ia = 0; ia < ucell_.atoms[it].na; ++ia)
            {
                Rcart[iat] = taud[iat] * ucell_.latvec * ucell_.lat0;
                Zv[iat] = ucell_.atoms[it].ncpp.zv;
                ++iat;
            }
        }
    }

    std::vector<double> N_local(nat_, 0.0);
    std::vector<double> p_local(static_cast<std::size_t>(nat_) * 3, 0.0);
    double nelec_local = 0.0;
    ModuleBase::Vector3<double> rho_r_local{0.0, 0.0, 0.0};

    for (int ir = 0; ir < nrxx_; ++ir)
    {
        const double rho = rho_total[ir];
        // Branch: zero density contributes nothing to any moment.
        if (rho == 0.0)
        {
            continue;
        }
        const ModuleBase::Vector3<double> rpos = grid_position(ir);
        // Periodic-correct displacement uses the minimum image of the grid
        // point relative to each atom (r - R_A wrapped into the nearest cell).
        // taud holds the atom fractional coordinates. For a non-periodic
        // molecule in vacuum this reduces to the direct displacement.
        const ModuleBase::Vector3<double> rfrac = grid_fraction(ir);
        const double c0 = rho * dV;
        nelec_local += c0;
        rho_r_local += c0 * rpos;
        for (int iat = 0; iat < nat_; ++iat)
        {
            const double w = w_[iat][ir];
            // Branch: this atom owns no weight at this grid point.
            if (w == 0.0)
            {
                continue;
            }
            const double c = w * c0;
            N_local[iat] += c;
            // Branch: minimum-image displacement (periodic); equals the direct
            // r - R_A for an isolated/non-wrapping grid point.
            const ModuleBase::Vector3<double> d
                = min_image_displacement(taud[iat], rfrac);
            p_local[static_cast<std::size_t>(iat) * 3 + 0] += c * d.x;
            p_local[static_cast<std::size_t>(iat) * 3 + 1] += c * d.y;
            p_local[static_cast<std::size_t>(iat) * 3 + 2] += c * d.z;
        }
    }

    // Sum the local-grid contributions across the pool.  A single-rank pool
    // (serial runs and unit tests) must not enter MPI_Allreduce, which would
    // abort when MPI is not initialized.
    double rho_r[3] = {rho_r_local.x, rho_r_local.y, rho_r_local.z};
    if (rho_basis_->poolnproc > 1)
    {
        Parallel_Reduce::reduce_pool<double>(N_local.data(), nat_);
        Parallel_Reduce::reduce_pool<double>(p_local.data(),
                                             static_cast<int>(p_local.size()));
        Parallel_Reduce::reduce_pool<double>(&nelec_local, 1);
        Parallel_Reduce::reduce_pool<double>(rho_r, 3);
    }

    out.nat = nat_;
    out.nelec = nelec_local;
    out.atoms.resize(nat_);
    out.sum_N = 0.0;
    out.D_part = ModuleBase::Vector3<double>(0.0, 0.0, 0.0);
    ModuleBase::Vector3<double> ZR(0.0, 0.0, 0.0);
    for (int iat = 0; iat < nat_; ++iat)
    {
        BasinDipole a;
        a.N = N_local[iat];
        a.q = Zv[iat] - a.N;
        a.R = Rcart[iat];
        a.p = ModuleBase::Vector3<double>(
            p_local[static_cast<std::size_t>(iat) * 3 + 0],
            p_local[static_cast<std::size_t>(iat) * 3 + 1],
            p_local[static_cast<std::size_t>(iat) * 3 + 2]);
        a.D = a.q * a.R - a.p;
        out.sum_N += a.N;
        out.D_part += a.D;
        ZR += Zv[iat] * a.R;
        out.atoms[iat] = a;
    }
    const ModuleBase::Vector3<double> rho_r_vec(rho_r[0], rho_r[1], rho_r[2]);
    out.D_direct = ZR - rho_r_vec;
    out.identity_residual = (out.D_part - out.D_direct).norm();
    return true;
}

} // namespace constraint
