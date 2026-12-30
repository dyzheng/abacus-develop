// Included after the dense ABACUS BLAS and diagonalization helpers.
namespace ensfe
{
using Mat = std::vector<dspin_zvec>;
using Real = std::vector<double>;
using Fields = std::vector<Mat>; // input [k][component][column-major index]
inline double option(const char* name, double d)
{
    const auto p = std::getenv(name);
    return p ? std::stod(p) : d;
}
inline double dot(const Mat& x, const Mat& y, const Real& w)
{
    double r = 0;
    for (int k = 0; k < w.size(); ++k)
        r += w[k] * dspin_dot_herm_flat(x[k], y[k], 0);
    return r;
}
inline void axpy(Mat& z, double alpha, const Mat& y)
{
    for (int k = 0; k < z.size(); ++k)
        for (int i = 0; i < z[k].size(); ++i)
            z[k][i] += alpha * y[k][i];
}
inline double norm(const Mat& x, const Real& w)
{
    return std::sqrt(dot(x, x, w));
}
inline double distance(Mat x, const Mat& y, const Real& w)
{
    axpy(x, -1, y);
    return norm(x, w);
}
inline double infnorm(const Real& x)
{
    double r = 0;
    for (auto v: x)
        r = std::max(r, std::abs(v));
    return r;
}
inline Real moments(const Mat& d, const Fields& ops)
{
    // ops includes w_k, while D, H and the matrix dual are unweighted.
    Real y(ops.front().size());
    for (int k = 0; k < d.size(); ++k)
        for (int a = 0; a < y.size(); ++a)
            y[a] += dspin_dot_herm_flat(d[k], ops[k][a], 0);
    return y;
}
inline void add_field(Mat& x, const Fields& ops, const Real& w, const Real& lam)
{
    for (int k = 0; k < x.size(); ++k)
        for (int a = 0; a < lam.size(); ++a)
            for (int i = 0; i < x[k].size(); ++i)
                x[k][i] += ops[k][a][i] * (lam[a] / w[k]);
}
inline double error(const Real& x, const Real& target)
{
    Real r = x;
    for (int i = 0; i < x.size(); ++i)
        r[i] -= target[i];
    return infnorm(r);
}
inline Real project(Mat& x, const Fields& ops, const Real& w, const Real& b)
{
    Real lam = moments(x, ops);
    const int m = b.size();
    std::vector<Real> l(m, Real(m));
    for (int i = 0; i < m; ++i)
    {
        lam[i] = b[i] - lam[i];
        for (int j = 0; j <= i; ++j)
        {
            double c = 0;
            for (int k = 0; k < w.size(); ++k)
                c += dspin_dot_herm_flat(ops[k][i], ops[k][j], 0) / w[k];
            for (int r = 0; r < j; ++r)
                c -= l[i][r] * l[j][r];
            // Reject linearly dependent constraints before applying the constraint projection.
            if (i == j && !(c > 1e-13))
                throw std::runtime_error("singular Gram matrix");
            l[i][j] = i == j ? std::sqrt(c) : c / l[j][j];
        }
        for (int j = 0; j < i; ++j)
            lam[i] -= l[i][j] * lam[j];
        lam[i] /= l[i][i];
    }
    for (int i = m - 1; i >= 0; --i)
    {
        for (int j = i + 1; j < m; ++j)
            lam[i] -= l[j][i] * lam[j];
        lam[i] /= l[i][i];
    }
    add_field(x, ops, w, lam);
    return lam;
}
inline void assemble(dspin_zvec& d, const dspin_zvec& u, const Real& f, int n)
{
    dspin_zvec uf = u;
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < n; ++i)
            uf[i + j * n] *= f[j];
    dspin_gemm_cm('N', 'C', uf, u, d, n);
    dspin_hsym_flat(d, n);
}

struct Solver
{
    // ENS_EX=0 selects DASSP. ENS_EX=5 selects the improved DASSP
    // variant (EX-DASSP) for LCAO and moving PW subspaces.
    int ex = static_cast<int>(option("ENS_EX", 0));
    Real ex_mu;
    double ex_stat = 0.;
    double ext = 0.; // Occupation-weighted residual outside the PW subspace.
    Mat y, l, prev_g, s, prev_d;
    double nu = 0, demet = 0, ne_err = 0;
    int step = 0;
    double beta = option("ABA_DASSP_BETA", 2.), tau = option("ABA_DASSP_TAU", 0.2);
    double cap = option("ENS_CAP", 0.6 / beta), tol = option("ENS_KKT", 1e-6);
    double ctol = option("ENS_SPLIT", 1e-6);
    double efermi = 0;
    int released = -1, unlocked = -1;
    double moved_y = 0, moved_l = 0;
    std::vector<Real> saved_f, init_f;
    int partial = 0;
    Real axis, last_lam;
    double removed = 0;
    // Optional symmetry restoration for collinear targets without SOC.
    // Leave H(D) and the entire KKT test unprojected.
    void restore(Mat& blocks, int n)
    {
        const dspin_zc im(0, 1);
        const auto nx = axis[0], ny = axis[1], nz = axis[2];
        for (auto& x: blocks)
            for (int j = 0; j < n; j += 2)
                for (int i = 0; i < n; i += 2)
                {
                    const int t = i + j * n;
                    const auto avg = 0.5 * (x[t] + x[t + n + 1]);
                    const auto spin
                        = 0.5 * (nz * (x[t] - x[t + n + 1]) + (nx - im * ny) * x[t + n] + (nx + im * ny) * x[t + 1]);
                    x[t] = avg + nz * spin;
                    x[t + n + 1] = avg - nz * spin;
                    x[t + n] = (nx + im * ny) * spin;
                    x[t + 1] = (nx - im * ny) * spin;
                }
    }
    // Frozen-spectrum control only. This minimizes over orbits of the
    // initial KS eigenvalues and is not the thermal proximal problem.
    ensemble::OccResult frozen(const Real& w, double ne, double sigma, int type)
    {
        ensemble::OccResult o;
        o.f = init_f;
        o.nu = 0;
        o.demet = 0;
        double count = 0;
        for (int k = 0; k < w.size(); ++k)
        {
            std::reverse(o.f[k].begin(), o.f[k].end());
            for (auto& f: o.f[k])
            {
                f = std::max(0., std::min(1., f));
                count += f * w[k];
                // Skip saturated levels whose entropy is negligible to avoid endpoint logarithms.
                if (f < 1.e-13 || f > 1. - 1.e-13)
                    continue;
                double lo = -40, hi = 40;
                for (int i = 0; i < 85; ++i)
                {
                    const double x = (lo + hi) / 2;
                    // The filling increases with x, so raise the lower bound for too few electrons and lower the upper
                    // bound otherwise.
                    if (dspin_wgauss(x, type) < f)
                        lo = x;
                    else
                        hi = x;
                }
                // Use the entropy matching the chosen smearing so the control energy uses the same convention.
                o.demet += sigma * w[k]
                           * (type == 0 ? -std::exp(-lo * lo) / (2 * std::sqrt(std::acos(-1.)))
                                        : f * std::log(f) + (1 - f) * std::log1p(-f));
            }
        }
        o.ne_error = std::abs(count - ne);
        return o;
    }
    void spectral(Mat& d, const Real& w, int n, double ne, double sigma, int type)
    {
        Mat u(d.size());
        std::vector<Real> a(d.size());
        d = y;
        axpy(d, 1 / beta, l);
        for (int k = 0; k < w.size(); ++k)
            dspin_diag_hermitian_flat(d[k], a[k], u[k], n);
        // Freeze the initial spectrum only for the control run. Otherwise vary all levels at a shared electron count.
        const auto o = (!ex && std::getenv("ENS_FROZEN")) ? frozen(w, ne, sigma, type)
                                                          : ensemble::solve_occ(a, w, ne, beta, sigma, type, nu);
        nu = o.nu;
        demet = o.demet;
        ne_err = o.ne_error;
        saved_f = o.f;
        partial = 0;
        for (int k = 0; k < w.size(); ++k)
        {
            assemble(d[k], u[k], o.f[k], n);
            for (auto f: o.f[k])
                partial += (f > 1.e-6 && f < 1. - 1.e-6);
        }
        // Roundoff in a degenerate spinor eigenspace can seed transverse modes.
        // Apply the requested spin symmetry only on the designated fixtures and measure the correction.
        if (!axis.empty())
        {
            auto raw = d;
            restore(d, n);
            removed = distance(raw, d, w);
        }
        // DA tests the physical density on the next SCF call. EX keeps a
        // separate physical density because the next SCF input is normally Y.
        if (!ex)
            prev_d = d;
    }
    double abb(const Mat& g, const Real& w)
    {
        double eta = 0.01;
        // Use odd BB1 and even BB2 on the projected, weighted gradient.
        // The first step has no gradient difference, so keep the initial step size until two gradients are available.
        if (!prev_g.empty())
        {
            Mat z = g;
            axpy(z, -1, prev_g);
            const double sz = std::abs(dot(s, z, w)), ss = dot(s, s, w), zz = dot(z, z, w);

            // EX can have very small but well resolved projected differences.
            // A zero denominator leaves the initial step in place.
            if (ex)
            {
                const double den = step % 2 ? sz : zz;
                // Do not divide by a subnormal secant product.
                if (den > std::numeric_limits<double>::min())
                    eta = (step % 2 ? ss : sz) / den;
            }
            // Retain the original DA denominator floor for reproducibility.
            else
            {
                eta = step % 2 ? ss / std::max(1.e-32, sz) : sz / std::max(1.e-32, zz);
            }
        }
        prev_g = g;
        return std::min(cap, std::max(1.e-6, eta));
    }
    bool verify(const Mat& d,
                Mat h,
                const Real& lam,
                const Fields& ops,
                const Real& b,
                const Real& w,
                int n,
                double ne,
                double sigma,
                int type)
    {
        // Refill the ordinary constrained KS states without feeding them back into the iteration.
        add_field(h, ops, w, lam);
        std::vector<Real> a(w.size());
        Mat u(w.size()), ref(w.size());
        double lo = 1e12, hi = -lo;
        for (int k = 0; k < w.size(); ++k)
        {
            dspin_diag_hermitian_flat(h[k], a[k], u[k], n);
            lo = std::min(lo, a[k].front() - 40 * sigma);
            hi = std::max(hi, a[k].back() + 40 * sigma);
        }
        for (int it = 0; it < 80; ++it)
        {
            double mid = 0.5 * (lo + hi), count = 0;
            for (int k = 0; k < w.size(); ++k)
                for (auto v: a[k])
                    count += w[k] * dspin_wgauss((mid - v) / sigma, type);
            // Raise the trial Fermi level for an electron deficit and lower it for an excess.
            if (count < ne)
                lo = mid;
            else
                hi = mid;
        }
        efermi = 0.5 * (lo + hi);
        for (int k = 0; k < w.size(); ++k)
        {
            for (auto& v: a[k])
                v = dspin_wgauss((efermi - v) / sigma, type);
            assemble(ref[k], u[k], a[k], n);
        }
        const double fill_error = distance(ref, d, w);
        const double fill_moment = error(moments(ref, ops), b);
        std::ofstream os("verify.tsv", std::ios::app);
        os << std::setprecision(15) << (ex ? step : step + 1) << ' ' << nu << ' ' << efermi << ' ' << fill_error << ' '
           << fill_moment;
        for (auto v: lam)
            os << ' ' << v;
        std::ofstream occ("final_occupation.tsv");
        occ << "k index weight f_first_KS f_spectral f_verified\n";
        for (int k = 0; k < w.size(); ++k)
            for (int i = 0; i < n; ++i)
                occ << std::setprecision(16) << k << ' ' << i << ' ' << w[k] << ' ' << init_f[k][i] << ' '
                    << saved_f[k][n - 1 - i] << ' ' << a[k][i] << '\n';
        os << '\n';
        return fill_error < 1.e-4 && fill_moment < 1.e-4;
    }

    // PW provides a trial orbital frame and its residual. Both are empty in LCAO.
    Mat qnext, dq;
    struct History
    {
        Mat y, l, g, r, q, dq;
    };
    std::vector<History> past;
    std::vector<Real> gram;
    // Optional Anderson/DIIS on the joint split state, never on physical occupations.
    // The residual at a state is (G_tan/beta,Y-D). Reapply the same current
    // ABB step to all history columns when combining their images.
    void accelerate(const Mat& d, const Mat& y0, const Mat& g, const Real& w, double eta, int depth)
    {
        // Drop the oldest column when memory is full.
        if (past.size() >= depth)
        {
            past.erase(past.begin());
            gram.erase(gram.begin());
            for (auto& row: gram)
                row.erase(row.begin());
        }
        Mat r = y0;
        axpy(r, -1, d);

        // EX-DASSP only keeps the state needed for its next extrapolation.
        past.push_back({y0, ex ? Mat{} : l, g, std::move(r), qnext, dq});
        const int m = past.size();
        gram.emplace_back();
        for (int i = 0; i < m; ++i)
        {
            double orbital = 0.;
            for (int k = 0; k < dq.size(); ++k)
            {
                const auto* x = reinterpret_cast<const double*>(past[i].dq[k].data());
                const auto* z = reinterpret_cast<const double*>(dq[k].data());
                double qdot = 0.;
                for (int j = 0; j < 2 * dq[k].size(); ++j)
                    qdot += x[j] * z[j];
                orbital += w[k % w.size()] * qdot;
            }
            const double split_weight = ex ? option("EX_RS", 1.) : 1.;
            const double q = option("ENS_QW", 1.) * orbital / (beta * beta) + dot(past[i].g, g, w) / (beta * beta)
                             + split_weight * dot(past[i].r, past.back().r, w);
            gram[i].push_back(q);
            // Mirror off-diagonal entries only, since the diagonal was already appended above.
            if (i + 1 < m)
                gram.back().push_back(q);
        }
        // The newest row was constructed in chronological order.
        std::vector<Real> a(m, Real(m));
        Real c(m, 1.);
        for (int i = 0; i < m; ++i)
        {
            for (int j = 0; j <= i; ++j)
            {
                double v = gram[i][j];
                // Regularize only the diagonal to stabilize nearly dependent residual histories.
                if (i == j)
                    v += option("ENS_REG", 1e-9) * gram[i][i] + 1e-32;
                for (int k = 0; k < j; ++k)
                    v -= a[i][k] * a[j][k];
                // A nonpositive pivot rules out a real Cholesky factor and makes the DIIS coefficients unreliable.
                if (i == j && !(v > 0))
                    throw std::runtime_error("DIIS factorization");
                a[i][j] = (i == j) ? std::sqrt(v) : v / a[j][j];
            }
            for (int j = 0; j < i; ++j)
                c[i] -= a[i][j] * c[j];
            c[i] /= a[i][i];
        }
        double sum = 0;
        for (int i = m - 1; i >= 0; --i)
        {
            for (int j = i + 1; j < m; ++j)
                c[i] -= a[j][i] * c[j];
            c[i] /= a[i][i];
            sum += c[i];
        }
        // Handle a degenerate normalization via the unaccelerated fallback below.
        if (std::isfinite(sum) && sum != 0.)
            for (auto& x: c)
                x /= sum;
        // Keep an unaccelerated step on an ill-conditioned extrapolation.
        if (!std::isfinite(sum) || sum == 0. || infnorm(c) > 40.)
        {
            c.assign(m, 0);
            c.back() = 1.;
        }

        // Use the same extrapolation for the PW orbitals. The caller applies
        // the polar retraction once, after all history columns are combined.
        for (int k = 0; k < qnext.size(); ++k)
        {
            auto trial = qnext[k];
            for (int i = 0; i < m - 1; ++i)
            {
                // A rejected column contributes no part of the orbital update.
                if (c[i] == 0.)
                    continue;
                for (int j = 0; j < trial.size(); ++j)
                    trial[j] += c[i] * (past[i].q[k][j] - qnext[k][j]);
            }
            qnext[k] = std::move(trial);
        }
        const Mat old_l = ex ? Mat{} : l;
        y = y0;
        for (int i = 0; i < m; ++i)
        {
            const auto& p = past[i];
            for (int k = 0; k < w.size(); ++k)
                for (int t = 0; t < p.y[k].size(); ++t)
                {
                    const auto dy = -eta * p.g[k][t];
                    y[k][t] += c[i] * ((p.y[k][t] - y0[k][t]) + dy);
                    // DA mixes both split variables, with the same ABB step throughout.
                    if (!ex)
                    {
                        const auto dl = (tau * beta) * (p.r[k][t] + dy);
                        l[k][t] += c[i] * ((p.l[k][t] - old_l[k][t]) + dl);
                    }
                }
        }
        s = y;
        axpy(s, -1, y0);
    }

    // D is the physical ensemble density. Save the pre-update split state
    // to evaluate the same split stationarity condition using a fresh H(D).
    Mat physical, lambda_before, y_before;
    double dsplit = 0.;
    bool auditing = false;

    // Determine the field by least squares on [H + sum_a mu_a W_a, D].
    // This keeps fractionally occupied pairs with their actual occupation gaps.
    // For PW this routine is called before the subspace correction. The
    // following density update reuses the same field and orbital residual.
    void fit_field(const Mat& d, const Mat& h, const Fields& ops, const Real& w, int n)
    {
        const int m = static_cast<int>(ops.front().size());
        // EX-DASSP requires at least one target.
        if (m == 0)
            throw std::runtime_error("EX requires a moment constraint");

        dspin_zvec gram_orbit(m * m), gram_field(m * m), vectors;
        Real rhs(m), eigenvalues;
        for (int k = 0; k < d.size(); ++k)
        {
            // The first m commutators contain unweighted moment operators.
            // The last one is the unweighted Hamiltonian commutator.
            Mat comm(m + 1);
            for (int a = 0; a <= m; ++a)
            {
                const auto& op = a < m ? ops[k][a] : h[k];
                const double weight = a < m ? w[k] : 1.;
                dspin_zvec product;
                dspin_gemm_cm('N', 'N', op, d[k], product, n);
                comm[a].resize(n * n);
                for (int i = 0; i < n; ++i)
                    for (int j = 0; j < n; ++j)
                        comm[a][i + n * j] = (product[i + n * j] - std::conj(product[j + n * i])) / weight;
            }
            for (int i = 0; i < m; ++i)
            {
                rhs[i] -= 2 * w[k] * dspin_dot_herm_flat(comm[i], comm[m], n);
                for (int j = 0; j < m; ++j)
                {
                    gram_orbit[i + m * j] += 2 * w[k] * dspin_dot_herm_flat(comm[i], comm[j], n);
                    // Verify independence of the operators once at initialization.
                    if (step == 0)
                        gram_field[i + m * j] += dspin_dot_herm_flat(ops[k][i], ops[k][j], n) / w[k];
                }
            }
        }
        // A rank-deficient constraint basis cannot define a unique field.
        if (step == 0)
        {
            dspin_diag_hermitian_flat(gram_field, eigenvalues, vectors, m);
            // Reject dependent fields separately from degeneracy of the occupied orbit.
            if (!(eigenvalues.front() > 1.e-12 * std::max(1., eigenvalues.back())))
                throw std::runtime_error("EX constraint Gram matrix is singular");
        }
        dspin_diag_hermitian_flat(gram_orbit, eigenvalues, vectors, m);
        // Equal occupations can make an otherwise independent field unobservable.
        if (!(eigenvalues.front() > 1.e-12 * std::max(1., eigenvalues.back())))
            throw std::runtime_error("EX orbital Gram matrix is singular");

        ex_mu.assign(m, 0.);
        for (int i = 0; i < m; ++i)
        {
            dspin_zc coeff = 0.;
            for (int j = 0; j < m; ++j)
                coeff += std::conj(vectors[j + i * m]) * rhs[j];
            for (int j = 0; j < m; ++j)
                ex_mu[j] += (vectors[j + i * m] * coeff).real() / eigenvalues[i];
        }

        // Form the commutator directly to avoid cancellation between
        // quadratic terms at the physical acceptance threshold.
        Mat field = h;
        add_field(field, ops, w, ex_mu);
        double residual2 = 0.;
        for (int k = 0; k < d.size(); ++k)
        {
            dspin_zvec product;
            dspin_gemm_cm('N', 'N', field[k], d[k], product, n);
            for (int i = 0; i < n; ++i)
                for (int j = 0; j < n; ++j)
                    residual2 += 0.5 * w[k] * std::norm(product[i + j * n] - std::conj(product[j + i * n]));
        }
        ex_stat = std::sqrt(residual2);
        std::ofstream log("EXfield.tsv", std::ios::app);
        log << std::setprecision(15) << step << ' ' << auditing << ' ' << eigenvalues.front() << ' '
            << eigenvalues.back() << ' ' << ex_stat;
        for (const auto mu: ex_mu)
            log << ' ' << mu;
        log << '\n';
    }

    // Respect tighter SCF limits when the external driver would keep iterating.
    // Unmodified diagnostic-only DA keeps its original stopping test.
    double rho_limit() const
    {
        return ex || option("ENS_VERIFY", 0.) ? std::min(1.e-6, PARAM.inp.scf_thr) : 1.e-6;
    }

    double moment_limit() const
    {
        return ex || option("ENS_VERIFY", 0.) ? std::min(1.e-4, PARAM.inp.sc_thr) : 1.e-4;
    }

    bool at_target_u(int outer) const
    {
        // Without continuation the input already contains the final Hubbard U.
        if (!std::getenv("ENS_URAMP"))
            return true;
        const int hold = static_cast<int>(option("ENS_HOLD", 140));
        const int length = static_cast<int>(option("ENS_URAMP", 50));
        return outer > hold + 4 * length + 2;
    }

    void clear_history()
    {
        past.clear();
        gram.clear();
        prev_g.clear();
    }

    void unlock_axis()
    {
        axis.clear();
        clear_history();
        unlocked = step;
    }

    void exstep(int outer,
                Mat& d,
                const Mat& h,
                const Fields& ops,
                const Real& b,
                const Real& w,
                int n,
                double ne,
                double sigma,
                int type,
                double drho,
                const Real& mi)
    {
        const double round = distance(auditing ? physical : y, d, w);
        // Moving PW frames must preserve the affine moment constraints.
        if (!dq.empty() && !auditing && error(moments(y, ops), b) > 1.e-8)
            throw std::runtime_error("EX affine transport failed");
        // Reject inconsistent SCF inputs instead of applying a gradient at a different density.
        if (!(round < 1.e-8 && std::isfinite(norm(h, w))))
            throw std::runtime_error("EX invalid density round trip or Hamiltonian");

        // PW has already computed this field in the orbital update. LCAO uses
        // H(Y) for an update and a freshly built H(D) for final certification.
        if (dq.empty())
            fit_field(auditing ? d : physical, h, ops, w, n);
        // At certification the force path needs the fresh physical H(D) field.
        last_lam = ex_mu;
        // This call consumes the unmodified physical density sent at the last
        // candidate step. Never substitute the affine moment error for the true one.
        if (auditing)
        {
            const auto pfmom = moments(physical, ops);
            const double q = error(pfmom, b), qm = error(mi, b);
            Mat g = h;
            axpy(g, 1, lambda_before);
            axpy(g, beta, y_before);
            axpy(g, -beta, d);
            project(g, ops, w, Real(b.size(), 0.));
            const double pstat = norm(g, w);
            const bool passed = verify(d, h, ex_mu, ops, b, w, n, ne, sigma, type) && ext < 1.e-6 && drho >= 0.
                                && drho < rho_limit() && qm < moment_limit() && q < moment_limit()
                                && error(mi, pfmom) < 1.e-8 && pstat < tol && ex_stat < tol && dsplit < ctol
                                && removed < 1.e-9 && ne_err < 1.e-9;
            std::ofstream audit("EXaudit.tsv", std::ios::app);
            audit << std::setprecision(15) << step << ' ' << outer << ' ' << drho << ' ' << q << ' ' << qm << ' '
                  << pstat << ' ' << ex_stat << ' ' << dsplit << ' ' << round << ' ' << removed << ' ' << ne_err << ' '
                  << ext << ' ' << passed << '\n';
            // Preserve the certified physical state for the final ABACUS writeback.
            if (passed)
            {
                ensemble_certified() = true;
                return;
            }
            // An unsuccessful audit is not an optimization step. Resume from
            // the saved affine iterate without applying another PW correction.
            qnext.clear();
            dq.clear();
            auditing = false;
            d = y;
            return;
        }

        // The EX-DASSP spectral step uses
        // Y - F(Y)/beta and updates all occupations at a shared chemical potential.
        l = h;
        add_field(l, ops, w, ex_mu);
        for (auto& k: l)
            for (auto& v: k)
                v = -v;
        lambda_before = l;
        y_before = y;
        removed = 0.;
        const Mat prior = physical;
        spectral(physical, w, n, ne, sigma, type);
        Mat g = y;
        axpy(g, -1, physical);
        project(g, ops, w, Real(b.size(), 0.));
        for (auto& k: g)
            for (auto& v: k)
                v *= beta;
        const double gx = norm(g, w);
        const double eta = abb(g, w);
        s = g;
        for (auto& k: s)
            for (auto& v: k)
                v *= -eta;
        axpy(y, 1, s);
        dsplit = distance(y, physical, w);
        const auto physical_moments = moments(physical, ops);
        const double q = error(physical_moments, b);
        std::ofstream os("ensemble.tsv", std::ios::app);
        os << std::scientific << std::setprecision(12) << step + 1 << ' ' << outer << ' ' << drho << ' ' << q << ' '
           << error(mi, b) << ' ' << gx << ' ' << dsplit << ' ' << eta << ' ' << nu << ' ' << ne_err << ' '
           << error(mi, physical_moments) << ' ' << partial << ' ' << round << ' ' << demet << ' ' << removed << ' '
           << ex_stat << ' ' << distance(physical, prior, w) << ' ' << (!axis.empty()) << '\n';

        const int span = static_cast<int>(option("ENS_CLEAR", 0));
        const int end = static_cast<int>(option("ENS_HOLD", 140)) + 4 * static_cast<int>(option("ENS_URAMP", 50));
        const int after = static_cast<int>(option("EX_AAFULL", -1));
        // Continuation can use a shorter memory than the fixed-U phase.
        const bool final_phase = after >= 0 && step >= end;
        const bool restart
            = final_phase ? (step == end || (after > 0 && (step - end) % after == 0)) : (span > 0 && step % span == 0);
        // Reset only the extrapolation history, preserving the secant step.
        if (restart)
        {
            past.clear();
            gram.clear();
        }
        const int depth = static_cast<int>(option("ENS_ANDERSON", 0));
        // EX extrapolates the affine density and, in PW, the orbital frame.
        if (depth > 1 && step >= option("ENS_START", 2))
            accelerate(physical, y_before, g, w, eta, depth);
        // Suppress roundoff outside the requested collinear subspace.
        if (!axis.empty())
            restore(y, n);
        // In PW the constraint operators move with the orbitals.
        if (!dq.empty())
            project(y, ops, w, b);
        ++step;
        // Only a finite affine iterate may be used for the next H(Y).
        if (!(std::isfinite(gx) && std::isfinite(norm(y, w)) && error(moments(y, ops), b) < 1.e-8))
            throw std::runtime_error("EX affine projection failed");
        const bool target = at_target_u(outer);
        const bool unlock = std::getenv("ENS_UNLOCK") != nullptr;
        // Certify a requested unrestricted run only after removing the axis.
        if (target && unlock && !axis.empty() && gx < 2.e-7 && ext < 2.e-7 && dsplit < 2.e-7 && q < moment_limit()
            && drho < rho_limit())
            unlock_axis();
        // A promising split step schedules a separate H(D) call. Otherwise
        // keep the affine density as the input of the next H(Y) call.
        auditing = target && (!unlock || (unlocked >= 0 && step >= unlocked + 5)) && gx < tol && dsplit < ctol
                   && q < moment_limit() && drho < rho_limit() && removed < 1.e-9 && ext < tol;
        d = auditing ? physical : y;
    }
    void advance(int outer,
                 Mat& d,
                 Mat& h,
                 const Fields& ops,
                 const Real& b,
                 const Real& w,
                 int n,
                 double ne,
                 double sigma,
                 int type,
                 double drho,
                 const Real& mi,
                 Real dir)
    {
        for (int k = 0; k < w.size(); ++k)
            for (auto& z: h[k])
                z /= w[k];
        ensemble_certified() = false;
        // Restrict dispatch to DASSP and EX-DASSP.
        if (ex != 0 && ex != 5)
            throw std::runtime_error("ENS_EX must be 0 or 5");
        // After initialization EX alternates H(Y) updates and H(D) audits.
        if (ex && outer != 1)
        {
            exstep(outer, d, h, ops, b, w, n, ne, sigma, type, drho, mi);
            return;
        }
        // Prepare the first physical density from a single unmodified KS initialization.
        if (outer == 1)
        {
            *this = Solver();
            // Normalize the fixture direction only when spin-axis restoration is requested.
            if (std::getenv("ENS_AXIS"))
            {
                const double normdir = std::sqrt(dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]);
                // Branch: only install an axis when a non-zero target direction exists
                // (e.g. unconstrained first atom in FeO must not divide by zero).
                if (normdir > 1e-12)
                {
                    for (auto& v: dir)
                        v /= normdir;
                    axis = dir;
                }
            }
            // The split step supplies its own SCF density. An additional
            // mixer would make the next Hamiltonian inconsistent with it.
            if (ex || option("ENS_ROT", 0.) > 0. || option("ENS_VERIFY", 0.) != 0.)
            {
                const char* mix = std::getenv("ABA_DASSP_OUTER_MIX");
                // These profiles are limited to independent fixed-ion CPU jobs.
                if (!mix || std::string(mix) != "off" || std::getenv("ABA_DASSP_OUTER_DMK")
                    || PARAM.inp.calculation != "scf" || GlobalV::NPROC != 1 || PARAM.inp.device != "cpu"
                    || PARAM.inp.precision != "double" || PARAM.inp.lspinorb)
                    throw std::invalid_argument("Tuned DASSP requires one double CPU rank, SCF without SOC, "
                                                "ABA_DASSP_OUTER_MIX=off and no DMK mixer");
                // Invalid steps can otherwise prevent the spectral problem from being well posed.
                if (!(beta > 0. && cap > 0. && std::isfinite(beta) && std::isfinite(cap)))
                    throw std::invalid_argument("DASSP beta and cap must be positive and finite");
                // A release cannot be scheduled without a valid symmetry direction.
                if (std::getenv("ENS_UNLOCK") && (axis.empty() || option("ENS_RELEASE", 0.) > 0.))
                    throw std::invalid_argument("ENS_UNLOCK needs an active spin axis and no ENS_RELEASE");
            }
            // One extra eigenspectrum at initialization for a frozen-spectrum diagnostic.
            init_f.resize(w.size());
            for (int k = 0; k < w.size(); ++k)
            {
                dspin_zvec u;
                dspin_diag_hermitian_flat(d[k], init_f[k], u, n);
                std::reverse(init_f[k].begin(), init_f[k].end());
            }
            y = d;
            last_lam = project(y, ops, w, b);

            // EX initializes the physical and affine densities separately.
            // The next call must receive H(Y) before the first spectral step.
            if (ex)
            {
                physical = d;
                d = y;
                std::ofstream os("ensemble.tsv");
                os << "step scf drho q_dmk q_mi_input kkt split eta nu ne_error ndiff_input partial "
                      "roundtrip demet axis_removed orbital_stat d_change use_axis\n";
                return;
            }
            l = h;
            for (auto& block: l)
                for (auto& z: block)
                    z *= -option("ENS_INIT_H", 0.);
            std::ofstream os("ensemble.tsv");
            os << "step scf drho q_dmk q_mi kkt split eta nu ne_error ndiff partial droundtrip demet axis_removed "
                  "axis_y axis_l use_axis";
            for (int i = 0; i < b.size(); ++i)
                os << " m" << i;
            os << '\n';
        }
        // Subsequent calls consume the previous spectral density so the gradient uses the rebuilt Hamiltonian.
        else
        {
            // H and drho now refer to the same physical D emitted by the preceding spectral step.
            const double roundtrip = distance(prev_d, d, w);
            Mat g = h;
            axpy(g, 1, l);
            axpy(g, beta, y);
            axpy(g, -beta, d);
            Real lam = project(g, ops, w, Real(b.size(), 0.));
            last_lam = lam;
            const double eta = abb(g, w), station = norm(g, w);
            const auto m = moments(d, ops);
            const double q = error(m, b), qm = error(mi, b);
            const double ndiff = error(m, mi);
            const Mat y0 = y;
            s = g;
            for (auto& block: s)
                for (auto& z: block)
                    z *= -eta;
            axpy(y, 1, s);
            const double split = distance(y, d, w);
            std::ofstream os("ensemble.tsv", std::ios::app);
            os << std::scientific << std::setprecision(12) << step + 1 << ' ' << outer << ' ' << drho << ' ' << q << ' '
               << qm << ' ' << station << ' ' << split << ' ' << eta << ' ' << nu << ' ' << ne_err << ' ' << ndiff
               << ' ' << partial << ' ' << roundtrip << ' ' << demet << ' ' << removed << ' ' << moved_y << ' '
               << moved_l << ' ' << (!axis.empty());
            for (auto v: mi)
                os << ' ' << v;
            os << '\n';
            // Only accept a fully audited frame, with the actual previous density change.
            const bool pass = at_target_u(outer) && ext < 1.e-6 && drho < rho_limit() && drho >= 0 && q < moment_limit()
                              && qm < moment_limit() && station < tol && split < ctol && ne_err < 1e-9
                              && roundtrip < 1e-8 && ndiff < 1e-8 && removed < 1e-9;
            // Optional continuation: after a tight target, disable both the
            // symmetry restoration and Anderson history for several further steps.
            const int extra = static_cast<int>(option("ENS_RELEASE", 0));
            // Release once only after tighter residual checks so the final steps test the unrestricted iteration.
            if (extra > 0 && released < 0 && station < 1.e-8 && split < 1.e-8 && q < 1.e-7 && drho < 1.e-7)
            {
                released = step;
                axis.clear();
                past.clear();
                gram.clear();
            }
            const bool unlock = std::getenv("ENS_UNLOCK") != nullptr;
            // A moving spin frame requires fresh secant and extrapolation histories on release.
            if (unlock && pass && !axis.empty() && station < 2.e-7 && ext < 2.e-7 && split < 2.e-7)
                unlock_axis();
            bool done = pass && (!unlock || (unlocked >= 0 && step - unlocked >= 5))
                        && (extra == 0 || (released >= 0 && step - released >= extra));
            const bool strict = option("ENS_VERIFY", 0.) != 0.;
            // Preserve DA's diagnostic-only refill unless an independent
            // acceptance test is requested. EX always requires this test.
            if (done || outer % (strict ? 50 : 200) == 0 || released == step
                || (strict && outer == PARAM.inp.scf_nmax - 1)
                || (std::getenv("ENS_FROZEN") && (outer == 100 || outer == PARAM.inp.scf_nmax - 1)))
            {
                const bool verified = verify(d, h, lam, ops, b, w, n, ne, sigma, type);
                done = done && (!strict || verified);
            }
            // Return before another spectral update to preserve the density that passed the stopping criteria.
            if (done)
            {
                // Do not advance past the verified density. The last verification call
                // deliberately writes it unchanged. Use drho from ensemble.tsv.
                ensemble_certified() = true;
                return;
            }
            const int span = static_cast<int>(option("ENS_CLEAR", 0));
            // Periodic resets prevent stale secants in a moving subspace.
            if (span > 0 && step % span == 0)
                clear_history();
            const int depth = static_cast<int>(option("ENS_ANDERSON", 0));
            // Only activate extrapolation if specifically requested.
            if (released < 0 && depth > 1 && step >= option("ENS_START", 2))
                accelerate(d, y0, g, w, eta, depth);
            // During warm-up, after release or without extrapolation, use the ordinary dual ascent step.
            else
            {
                axpy(l, tau * beta, y);
                axpy(l, -tau * beta, d);
            }
            ++step;
        }
        removed = moved_y = moved_l = 0;
        // Restore both split variables only while the symmetry option is active and record both corrections.
        if (!axis.empty())
        {
            Mat raw_y = y, raw_l = l;
            restore(y, n);
            restore(l, n);
            moved_y = distance(y, raw_y, w);
            moved_l = distance(l, raw_l, w);
        }
        spectral(d, w, n, ne, sigma, type);
    }
};
} // namespace ensfe
