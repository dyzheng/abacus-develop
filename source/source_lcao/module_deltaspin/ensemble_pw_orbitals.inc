// Local operations for SpinConstrain::run_dassp_pw_inner. All captures live
// for one SCF call. Leave the original fixed-space calculation untouched
// unless the user requests a moving PW frame.
const bool moving_frame = ensfe::option("ENS_ROT", 0.) > 0.;
// A PW EX step requires the physical orbital residual outside the band subspace.
if (ensfe::option("ENS_EX", 0.) != 0. && !moving_frame)
    throw std::invalid_argument("PW EX-DASSP requires positive ENS_ROT");
// The projection and polar retraction use the full orthonormal CPU wave function.
if (moving_frame
    && (GlobalV::NPROC != 1 || PARAM.globalv.use_uspp || PARAM.inp.lspinorb || PARAM.inp.calculation != "scf"
        || fixed_psi.get_nbands() != nbands || std::getenv("ENS_PW_SUB")))
    throw std::invalid_argument("Moving PW DASSP needs one rank, norm-conserving SCF without SOC or ENS_PW_SUB");
const bool lockaxis = moving_frame && spinor4 && std::getenv("ENS_ALIGN");
const bool xaxis = std::abs(this->target_mag_[0].x) > 1.e-12;
// ENS_ALIGN is a temporary aid limited to the two tested collinear directions.
if (lockaxis)
{
    // Spin partners must occur in pairs with a scheduled release.
    if (nbands % 2 != 0 || std::getenv("ENS_AXIS") == nullptr || std::getenv("ENS_UNLOCK") == nullptr)
        throw std::invalid_argument("ENS_ALIGN requires even band count, ENS_AXIS and ENS_UNLOCK");
    for (const auto& moment: this->target_mag_)
    {
        // A tilted target would be changed by this projection.
        if (std::abs(moment.y) > 1.e-12 || std::abs(xaxis ? moment.z : moment.x) > 1.e-12)
            throw std::invalid_argument("ENS_ALIGN expects all targets along X or Z");
    }
}
auto align_collinear = [&](dspin_zvec& q) {
    int ld = fixed_psi.get_nbasis(), m = ld / 2;
    for (int j = 0; j < nbands; j++)
        for (int i = 0; i < m; i++)
        {
            auto &a = q[j * ld + i], &b = q[j * ld + i + m];
            // Project the spinor on the selected X or Z eigenstate.
            if (xaxis)
            {
                double sign = j % 2 ? -1 : 1;
                a = .5 * (a + sign * b);
                b = sign * a;
            }
            else
            {
                // Adjacent bands carry opposite spin labels.
                if (j % 2)
                    a = 0.;
                else
                    b = 0.;
            }
        }
};
// Construct orthonormal pairs once, then release the alignment before certification.
if (lockaxis && outer_step == 1)
{
    int ld = fixed_psi.get_nbasis(), m = ld / 2;
    for (int ik = 0; ik < nk; ik++)
    {
        fixed_psi.fix_k(ik);
        auto* q = fixed_psi.get_pointer();
        dspin_zvec tmp(ld * nbands);
        for (int j = 0; j < nbands; j += 2)
            for (int b = 0; b < 2; b++)
            {
                double top = -1.;
                for (int a = 0; a < 2; a++)
                {
                    int col = j + a;
                    dspin_zvec v(ld);
                    for (int i = 0; i < m; i++)
                    {
                        // Project the spinor on the selected X or Z eigenstate.
                        if (xaxis)
                        {
                            double sign = b ? -1 : 1;
                            v[i] = .5 * (q[col * ld + i] + sign * q[col * ld + i + m]);
                            v[i + m] = sign * v[i];
                        }
                        else
                            v[i + b * m] = q[col * ld + i + b * m];
                    }
                    for (int pp = 0; pp < 2; pp++)
                        for (int k = b; k < j; k += 2)
                        {
                            std::complex<double> t = 0.;
                            for (int i = 0; i < ld; i++)
                                t += std::conj(tmp[k * ld + i]) * v[i];
                            for (int i = 0; i < ld; i++)
                                v[i] -= t * tmp[k * ld + i];
                        }
                    double norm = 0.;
                    for (auto x: v)
                        norm += std::norm(x);
                    // Keep the better conditioned member of each pair.
                    if (norm > top && norm > 0.)
                    {
                        top = norm;
                        for (int i = 0; i < ld; i++)
                            tmp[(j + b) * ld + i] = v[i] / std::sqrt(top);
                    }
                }
                // Reject an empty spin sector before normalizing.
                if (top < 1e-10)
                    throw std::runtime_error("bad trial polarization");
            }
        std::copy(tmp.begin(), tmp.end(), q);
    }
}
// Form the constrained H(Q) action using ABACUS, remove the
// represented subspace, and supply the orbital update to Anderson.
auto adapt = [&](ensfe::Solver& solver,
                 const ensfe::Mat& d,
                 const ensfe::Mat& h,
                 const ensfe::Fields& ops,
                 const ensfe::Real& b,
                 const ensfe::Real& w,
                 const std::vector<std::pair<int, int>>& comps0,
                 const std::vector<int>& ids,
                 int n) {
    using Z = std::complex<double>;
    const int np = collinear2 ? 2 : 1, r = n / np, ld = fixed_psi.get_nbasis();
    // The first call initializes the physical density, with no rotation.
    if (!moving_frame || outer_step < 2)
        return;
    auto* kb = static_cast<elecstate::ElecStatePW<Z, base_device::DEVICE_CPU>*>(this->pelec)->basis;
    const double alpha = ensfe::option("ENS_ROT", 0.);
    // Saturation must be strictly positive even on virtual orbitals.
    if (!(ensfe::option("ENS_SAT", .03) > 0.))
        throw std::invalid_argument("ENS_SAT must be positive");
    const double occwt = ensfe::option("ENS_OCCWT", 0.0);
    // DA maintains its own affine and dual states.
    if (!solver.ex)
        ensfe::project(solver.y, ops, w, b);
    auto hh = h;
    for (int k = 0; k < hh.size(); k++)
        for (auto& z: hh[k])
            z /= w[k];
    auto g = hh;
    // DA maintains its own affine and dual states.
    if (!solver.ex)
    {
        ensfe::axpy(g, 1, solver.l);
        ensfe::axpy(g, solver.beta, solver.y);
        ensfe::axpy(g, -solver.beta, d);
    }
    ensfe::Real mu;
    // EX fits the field to the current occupied subspace.
    if (solver.ex)
    {
        solver.fit_field(d, hh, ops, w, n);
        mu = solver.ex_mu;
    }
    else
        mu = ensfe::project(g, ops, w, ensfe::Real(b.size(), 0));
    ensfe::add_field(hh, ops, w, mu);
    // Restore the original potential even if a projection check throws.
    struct RestoreLambda
    {
        std::vector<ModuleBase::Vector3<double>>& current;
        std::vector<ModuleBase::Vector3<double>> saved;
        ~RestoreLambda()
        {
            current.swap(saved);
        }
    } restore{this->lambda_, this->lambda_};
    for (int a = 0; a < comps0.size(); a++)
        this->lambda_[comps0[a].first][comps0[a].second] = mu[a];
    solver.qnext.resize(nk);
    solver.dq.resize(nk);
    double err = 0, orth = 0, leak = 0, all = 0;
    const Z zero(0, 0), one(1, 0), minus(-1, 0);
    for (int k = 0; k < w.size(); k++)
        for (int s = 0; s < np; s++)
        {
            int ik = ids.at(np * k + s);
            fixed_psi.fix_k(ik);
            ht->updateHk(ik);
            auto* q = fixed_psi.get_pointer();
            dspin_zvec hq(ld * r), a(r * r), res(ld * r), z(r * r), qnew(ld * r);
            psi::Range rr(1, ik, 0, r - 1);
            hamilt::Operator<Z, base_device::DEVICE_CPU>::hpsi_info info(&fixed_psi, rr, hq.data());
            ht->ops->hPsi(info);
            BlasConnector::gemm_cm('C', 'N', r, r, ld, one, q, ld, hq.data(), ld, zero, a.data(), r);
            BlasConnector::gemm_cm('C', 'N', r, r, ld, one, q, ld, q, ld, zero, z.data(), r);
            dspin_zvec occ(r * r);
            for (int i = 0; i < r; i++)
                for (int j = 0; j < r; j++)
                {
                    const int p = i + j * r, t = i + s * r + (j + s * r) * n;
                    err = std::max(err, std::abs(hh[k][t] - a[p]));
                    orth = std::max(orth, std::abs(z[p] - Z(i == j ? 1. : 0., 0.)));
                    occ[p] = d[k][t];
                }
            BlasConnector::gemm_cm('N', 'N', ld, r, r, minus, q, ld, a.data(), r, one, hq.data(), ld);
            BlasConnector::gemm_cm('N', 'N', ld, r, r, one, hq.data(), ld, occ.data(), r, zero, res.data(), ld);
            // Precondition the movement alone, retain raw occupied leakage for certification.
            dspin_zvec pu, scaled(ld * r), ocp(r * r);
            std::vector<double> ps;
            dspin_diag_hermitian_flat(occ, ps, pu, r);
            const double cutoff = ensfe::option("ENS_SAT", .03);
            for (auto& f: ps)
            {
                f = std::max(f, 0.);
                f = (1. + cutoff) * f / (f + cutoff);
            }
            ensfe::assemble(ocp, pu, ps, r);
            BlasConnector::gemm_cm('N', 'N', ld, r, r, one, hq.data(), ld, ocp.data(), r, zero, scaled.data(), ld);
            // Positive diagonal kinetic preconditioner, project again to
            // the horizontal tangent. Never precondition the stopping norm.
            const double shift = ensfe::option("EX_KE", 0.);
            // Scale the direction only when using the occupied gradient.
            if (shift > 0. && occwt == 1.)
            {
                const int npwx = ld / this->npol_;
                for (int ig = 0; ig < kb->npwk[ik]; ig++)
                {
                    double e = kb->tpiba2 * kb->getgk2(ik, ig);
                    double pre = shift / (shift + e);
                    for (int j = 0; j < r * this->npol_; j++)
                        scaled[ig + j * npwx] *= pre;
                }
                BlasConnector::gemm_cm('C', 'N', r, r, ld, one, q, ld, scaled.data(), ld, zero, z.data(), r);
                BlasConnector::gemm_cm('N', 'N', ld, r, r, minus, q, ld, z.data(), r, one, scaled.data(), ld);
            }
            for (int p = 0; p < ld * r; p++)
            {
                leak += w[k] * std::norm(res[p]);
                all += w[k] * std::norm(hq[p]);
                qnew[p] = q[p] - alpha * (occwt * scaled[p] + (1 - occwt) * hq[p]);
            }
            solver.qnext[ik] = std::move(qnew);
            solver.dq[ik].resize(ld * r);
            for (int p = 0; p < ld * r; p++)
                solver.dq[ik][p] = occwt * scaled[p] + (1 - occwt) * hq[p];
        }

    // Native matrix elements and projected constraints must agree before
    // either direction is used to move the PW frame.
    if (!(err < 1.e-8 && orth < 1.e-8 && std::isfinite(leak)))
        throw std::runtime_error("PW frame or projected Hamiltonian mismatch");
    solver.ext = std::sqrt(leak);
    std::ofstream log("external.tsv", std::ios::app);
    log << std::setprecision(12) << outer_step - 1 << " " << solver.ext << " " << std::sqrt(all) << " " << orth << " "
        << err;
    for (double a: mu)
        log << " " << a;
    log << "\n";
};
// The moving PW basis changes the affine operator, so transport Y
// into the new constraint plane before sending Y to ABACUS.
auto move_y = [&](ensfe::Solver& sol,
                  ensfe::Mat& d,
                  const std::vector<std::pair<int, int>>& comps,
                  const ensfe::Real& b,
                  const ensfe::Real& w,
                  const std::vector<int>& ids) {
    // Only affine EX iterates require transport.
    if (!moving_frame || !sol.ex || sol.auditing || ensemble_certified() || outer_step == 1)
        return;
    const int np = collinear2 ? 2 : 1, r = nbands, n = r * np;
    ensfe::Fields op(w.size(), ensfe::Mat(b.size(), dspin_zvec(n * n)));
    for (int k = 0; k < w.size(); k++)
        for (int t = 0; t < np; t++)
        {
            const int ik = ids[np * k + t];
            fixed_psi.fix_k(ik);
            onsite_p->tabulate_atomic(ik);
            onsite_p->overlap_proj_psi(r * (collinear2 ? 1 : 2), fixed_psi.get_pointer());
            const auto* z = onsite_p->get_becp();
            dspin_zvec copy(z, z + r * nkb * (collinear2 ? 1 : 2));
            for (int a = 0; a < b.size(); a++)
            {
                std::vector<ModuleBase::Vector3<double>> unit(nat, ModuleBase::Vector3<double>(0, 0, 0));
                unit[comps[a].first][comps[a].second] = 1.;
                dspin_zvec p(r * r);
                this->calculate_delta_hcc(p.data(), copy.data(), unit.data(), r, nkb, nh_iat, ik, false);
                dspin_hsym_flat(p, r);
                for (int j = 0; j < r; j++)
                    for (int i = 0; i < r; i++)
                        op[k][a][t * r + i + (t * r + j) * n] = p[i + j * r] * w[k];
            }
        }
    ensfe::project(sol.y, op, w, b);
    d = sol.y;
};
// Reconstruct the density from the actual psi/wg written to ABACUS.
auto check_native = [&](const ensfe::Solver& sol,
                        const ensfe::Mat& d,
                        const ensfe::Fields& op,
                        const ensfe::Real& b,
                        const ensfe::Real& w,
                        const std::vector<int>& ids) {
    // Reconstruct only the final physical state.
    if (!moving_frame || !ensemble_certified())
        return;
    const int np = collinear2 ? 2 : 1, r = nbands, n = r * np, ld = fixed_psi.get_nbasis();
    const std::complex<double> one(1, 0), zero(0, 0);
    ensfe::Mat rt(w.size(), dspin_zvec(n * n));
    double count = 0., orth = 0.;
    for (int k = 0; k < w.size(); ++k)
        for (int t = 0; t < np; ++t)
        {
            const int ik = ids.at(np * k + t);
            fixed_psi.fix_k(ik);
            psi_t->fix_k(ik);
            dspin_zvec z(r * r), a(r * r), g(r * r);
            BlasConnector::gemm_cm('C',
                                   'N',
                                   r,
                                   r,
                                   ld,
                                   one,
                                   fixed_psi.get_pointer(),
                                   ld,
                                   psi_t->get_pointer(),
                                   ld,
                                   zero,
                                   z.data(),
                                   r);
            BlasConnector::gemm_cm('C',
                                   'N',
                                   r,
                                   r,
                                   ld,
                                   one,
                                   psi_t->get_pointer(),
                                   ld,
                                   psi_t->get_pointer(),
                                   ld,
                                   zero,
                                   g.data(),
                                   r);
            auto zw = z;
            for (int j = 0; j < r; j++)
            {
                const double wg = this->pelec->wg(ik, j);
                count += wg;
                for (int i = 0; i < r; i++)
                {
                    zw[i + r * j] *= wg / w[k];
                    orth = std::max(orth, std::abs(g[i + r * j] - (i == j ? one : zero)));
                }
            }
            BlasConnector::gemm_cm('N', 'C', r, r, r, one, zw.data(), r, z.data(), r, zero, a.data(), r);
            for (int j = 0; j < r; j++)
                for (int i = 0; i < r; i++)
                    rt[k][i + t * r + (j + t * r) * n] = a[i + j * r];
        }
    double delta = ensfe::distance(rt, d, w), q = ensfe::error(ensfe::moments(rt, op), b);
    std::ofstream log("native.tsv", std::ios::app);
    log << std::setprecision(15) << outer_step << " " << count << " " << orth << " " << delta << " " << q << " "
        << sol.efermi << "\n";
    // Verify the bounded occupations survived the native writeback.
    if (!(delta < 1.e-8 && q < 1.e-4 && orth < 1.e-9 && std::abs(count - PARAM.inp.nelec) < 1.e-9))
        throw std::runtime_error("PW native writeback inconsistent");
    // E_Fermi was left at the initial KS result. Report the constrained refill.
    this->pelec->eferm.ef = sol.efermi;
};
// Return every accepted orbital step to the Stiefel manifold by polar retraction.
auto retract = [&](ensfe::Solver& solver) {
    // Leave the last certified physical state fixed.
    if (!moving_frame || ensemble_certified() || solver.qnext.empty())
        return;
    const int ld = fixed_psi.get_nbasis(), r = nbands;
    dspin_zvec z(r * r), u;
    std::vector<double> spec;
    const std::complex<double> one(1, 0), zero(0, 0);
    for (int ik = 0; ik < nk; ik++)
    {
        fixed_psi.fix_k(ik);
        auto& qnew = solver.qnext[ik];
        // Stop restoring collinearity after release.
        if (lockaxis && !solver.axis.empty())
            align_collinear(qnew);
        BlasConnector::gemm_cm('C', 'N', r, r, ld, one, qnew.data(), ld, qnew.data(), ld, zero, z.data(), r);
        dspin_diag_hermitian_flat(z, spec, u, r);
        for (auto& v: spec)
        {
            // Do not silently propagate a singular orbital frame.
            if (!(v > 1e-14))
                throw std::runtime_error("PW DASSP rank deficient orbital frame");
            v = 1. / std::sqrt(v);
        }
        ensfe::assemble(z, u, spec, r);
        BlasConnector::gemm_cm('N',
                               'N',
                               ld,
                               r,
                               r,
                               one,
                               qnew.data(),
                               ld,
                               z.data(),
                               r,
                               zero,
                               fixed_psi.get_pointer(),
                               ld);
    }
};
