#include "spin_constrain.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

#include "source_base/global_variable.h"
#include "source_base/module_external/blas_connector.h"
#include "source_base/tool_title.h"
#include "source_estate/occupy.h"
#include "source_hamilt/hamilt.h"
#include "source_hsolver/diago_iter_assist.h"
#include "source_io/module_parameter/parameter.h"
#include "source_psi/psi.h"
#include "source_pw/module_pwdft/onsite_proj.h"

namespace
{
using cd = std::complex<double>;
using vec = std::vector<cd>;

void hsym(vec& a, int n)
{
    for (int i = 0; i < n; ++i)
    {
        a[i + i * n] = std::real(a[i + i * n]);
        for (int j = i + 1; j < n; ++j)
        {
            const cd v = 0.5 * (a[i + j * n] + std::conj(a[j + i * n]));
            a[i + j * n] = v;
            a[j + i * n] = std::conj(v);
        }
    }
}

double trace_herm(const vec& a, const vec& b)
{
    double s = 0.0;
    for (size_t i = 0; i < a.size(); ++i)
    {
        s += std::real(std::conj(a[i]) * b[i]);
    }
    return s;
}

void diag_herm(const vec& a, int n, std::vector<double>& ev, vec& u)
{
    vec work = a;
    vec s(static_cast<size_t>(n) * n, 0.0);
    for (int i = 0; i < n; ++i) s[i + i * n] = 1.0;
    ev.assign(n, 0.0);
    u.assign(static_cast<size_t>(n) * n, 0.0);
    hsolver::DiagoIterAssist<cd>::diag_hegvd(n, n, work.data(), s.data(), n,
                                             ev.data(), u.data());
}

vec density_from_eig(const vec& u, const std::vector<double>& f, int n)
{
    vec uf = u;
    for (int j = 0; j < n; ++j)
    {
        for (int i = 0; i < n; ++i) uf[i + j * n] *= f[j];
    }
    vec d(static_cast<size_t>(n) * n, 0.0);
    BlasConnector::gemm_cm('N', 'C', n, n, n, cd(1.0, 0.0),
                           uf.data(), n, u.data(), n, cd(0.0, 0.0), d.data(), n);
    hsym(d, n);
    return d;
}

bool solve_linear(std::vector<double> a, std::vector<double> b, std::vector<double>& x)
{
    const int n = static_cast<int>(b.size());
    for (int k = 0; k < n; ++k)
    {
        int piv = k;
        double best = std::abs(a[k * n + k]);
        for (int i = k + 1; i < n; ++i)
        {
            if (std::abs(a[i * n + k]) > best)
            {
                best = std::abs(a[i * n + k]);
                piv = i;
            }
        }
        // Branch: a singular response matrix is rejected so the caller can fall back.
        if (!(best > 1e-14) || !std::isfinite(best)) return false;
        if (piv != k)
        {
            for (int j = k; j < n; ++j) std::swap(a[k * n + j], a[piv * n + j]);
            std::swap(b[k], b[piv]);
        }
        for (int i = k + 1; i < n; ++i)
        {
            const double f = a[i * n + k] / a[k * n + k];
            for (int j = k + 1; j < n; ++j) a[i * n + j] -= f * a[k * n + j];
            b[i] -= f * b[k];
        }
    }
    x.assign(n, 0.0);
    for (int i = n - 1; i >= 0; --i)
    {
        double s = b[i];
        for (int j = i + 1; j < n; ++j) s -= a[i * n + j] * x[j];
        x[i] = s / a[i * n + i];
        if (!std::isfinite(x[i])) return false;
    }
    return true;
}

std::vector<double> invert_linear(std::vector<double> a, int n)
{
    std::vector<double> out(static_cast<size_t>(n) * n, 0.0);
    for (int j = 0; j < n; ++j)
    {
        std::vector<double> e(n, 0.0), col;
        e[j] = 1.0;
        // Branch: leave identity-like fallback if an inverse column fails.
        if (!solve_linear(a, e, col)) return std::vector<double>();
        for (int i = 0; i < n; ++i) out[i * n + j] = col[i];
    }
    return out;
}

std::vector<double> mat_vec(const std::vector<double>& a, const std::vector<double>& x, int n)
{
    std::vector<double> y(n, 0.0);
    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j < n; ++j) y[i] += a[i * n + j] * x[j];
    }
    return y;
}

double smear_occ(double x, int n)
{
    const double cap = 200.0;
    if (n == -99)
    {
        if (x < -cap) return 0.0;
        if (x > cap) return 1.0;
        return 1.0 / (1.0 + std::exp(-x));
    }
    if (n == -1)
    {
        const double xp = x - 1.0 / std::sqrt(2.0);
        return 0.5 * std::erf(xp) + std::exp(-std::min(cap, xp * xp))
            / std::sqrt(2.0 * std::acos(-1.0)) + 0.5;
    }
    double w = 0.5 * (1.0 - std::erf(-x));
    const double e = std::exp(-std::min(cap, x * x));
    double hp = e, h0 = 1.0, h1 = -2.0 * x, a = 1.0 / std::sqrt(std::acos(-1.0));
    for (int i = 0; i < n; ++i)
    {
        a = -a / (4.0 * static_cast<double>(i + 1));
        w += a * h1 * hp;
        h0 = 2.0 * (-x) * h1 - 2.0 * static_cast<double>(i) * h0;
        h1 = 2.0 * (-x) * h0 - 2.0 * static_cast<double>(i + 1) * h1;
    }
    return w;
}

double option_env(const char* name, double fallback)
{
    const char* p = std::getenv(name);
    return (p != nullptr && *p != '\0') ? std::atof(p) : fallback;
}

std::vector<double> subspace_q(
    const std::vector<vec>& h0, const std::vector<std::vector<vec>>& wsub,
    const std::vector<double>& wk, int nbands, int m,
    double nelec_target, double sigma, int gtype,
    const std::vector<double>& lam)
{
    const int nk = static_cast<int>(wk.size());
    std::vector<std::vector<double>> eps(nk);
        std::vector<vec> eig(nk);
        for (int ik = 0; ik < nk; ++ik)
        {
            vec he = h0[ik];
            for (int a = 0; a < m; ++a)
            {
                for (size_t t = 0; t < he.size(); ++t) he[t] += lam[a] * wsub[ik][a][t];
            }
            hsym(he, nbands);
            diag_herm(he, nbands, eps[ik], eig[ik]);
        }
        double lo = 1e100, hi = -1e100;
        for (int ik = 0; ik < nk; ++ik)
        {
            lo = std::min(lo, eps[ik].front());
            hi = std::max(hi, eps[ik].back());
        }
        lo -= 40.0 * sigma;
        hi += 40.0 * sigma;
        for (int it = 0; it < 80; ++it)
        {
            const double mid = 0.5 * (lo + hi);
            double count = 0.0;
            for (int ik = 0; ik < nk; ++ik)
            {
                for (double e : eps[ik])
                    count += wk[ik] * smear_occ((mid - e) / sigma, gtype);
            }
            if (count < nelec_target) lo = mid; else hi = mid;
        }
        const double ef = 0.5 * (lo + hi);
        std::vector<double> q(m, 0.0);
        for (int ik = 0; ik < nk; ++ik)
        {
            std::vector<double> f(nbands);
            for (int i = 0; i < nbands; ++i) f[i] = smear_occ((ef - eps[ik][i]) / sigma, gtype);
            const vec d = density_from_eig(eig[ik], f, nbands);
            for (int a = 0; a < m; ++a) q[a] += wk[ik] * trace_herm(wsub[ik][a], d);
        }
        return q;
    }

struct PwStepState
{
    bool initialized = false;
    int last_outer = 0;
    std::vector<double> lam_state_prev;
    std::vector<double> res_state_prev;
    std::vector<double> b_inv;
    bool has_state_prev = false;
};
}

template <>
bool spinconstrain::SpinConstrain<std::complex<double>>::run_dassp_pw_step(int outer_step, double drho)
{
    ModuleBase::TITLE("module_deltaspin", "run_dassp_pw_step");

    const bool ok_layout = (this->nspin_ == 2 || this->nspin_ == 4)
        && PARAM.inp.basis_type == "pw" && PARAM.inp.device == "cpu"
        && GlobalV::NPROC_IN_POOL == 1
        && this->psi != nullptr && this->p_hamilt != nullptr
        && this->pelec != nullptr && this->pelec->klist != nullptr;
    if (!ok_layout)
    {
        GlobalV::ofs_running << "[dassp-pw] unsupported layout for synchronous step -> BFGS fallback\n";
        this->run_lambda_loop(outer_step);
        return false;
    }

    auto* psi_t = static_cast<psi::Psi<std::complex<double>>*>(this->psi);
    auto* ht = static_cast<hamilt::Hamilt<std::complex<double>>*>(this->p_hamilt);
    auto* onsite = projectors::OnsiteProjector<double, base_device::DEVICE_CPU>::get_instance();
    const int nbands = psi_t->get_nbands();
    const int nk = psi_t->get_nk();
    const int nat = this->get_nat();
    if (onsite == nullptr)
    {
        GlobalV::ofs_running << "[dassp-pw] missing OnsiteProjector -> BFGS fallback\n";
        this->run_lambda_loop(outer_step);
        return false;
    }
    const int nkb = onsite->get_tot_nproj();
    const int* nh = &onsite->get_nh(0);
    if (nbands <= 0 || nk <= 0 || nkb <= 0
        || static_cast<int>(this->constrain_.size()) != nat
        || static_cast<int>(this->target_mag_.size()) != nat)
    {
        GlobalV::ofs_running << "[dassp-pw] invalid subspace dimensions -> BFGS fallback\n";
        this->run_lambda_loop(outer_step);
        return false;
    }

    std::vector<std::pair<int, int>> comps;
    for (int iat = 0; iat < nat; ++iat)
    {
        for (int ic = 0; ic < 3; ++ic)
        {
            // Branch: collinear PW only admits z constraints; noncollinear uses active masks.
            if (this->nspin_ == 2 && ic != 2) continue;
            if (this->constrain_[iat][ic] != 0) comps.push_back({iat, ic});
        }
    }
    const int m = static_cast<int>(comps.size());
    if (m == 0 || m > 32)
    {
        GlobalV::ofs_running << "[dassp-pw] unsupported active constraint count " << m << "\n";
        this->run_lambda_loop(outer_step);
        return false;
    }

    this->zero_Mi();
    this->cal_mi_pw();
    std::vector<double> target(m), mi_full(m), lam_act(m);
    const auto lambda_before = this->lambda_;
    const auto penalty_before = this->penalty_;
    for (int a = 0; a < m; ++a)
    {
        const int iat = comps[a].first;
        const int ic = comps[a].second;
        target[a] = this->target_mag_[iat][ic];
        mi_full[a] = this->Mi_[iat][ic];
        lam_act[a] = lambda_before[iat][ic];
    }
    std::vector<double> r_full(m);
    double q_full = 0.0;
    for (int a = 0; a < m; ++a)
    {
        r_full[a] = mi_full[a] - target[a];
        q_full = std::max(q_full, std::abs(r_full[a]));
    }
    this->last_dassp_qres_ = q_full;

    // Build pure-H0 subspace and projector matrices once at fresh psi_t.
    this->set_lambda(std::vector<ModuleBase::Vector3<double>>(nat, ModuleBase::Vector3<double>(0.0, 0.0, 0.0)));
    this->set_penalty(std::vector<ModuleBase::Vector3<double>>(nat, ModuleBase::Vector3<double>(0.0, 0.0, 0.0)));
    std::vector<vec> h0(nk);
    std::vector<std::vector<vec>> wsub(nk, std::vector<vec>(m));
    std::vector<double> wk(nk, 1.0);

    for (int ik = 0; ik < nk; ++ik)
    {
        psi_t->fix_k(ik);
        ht->updateHk(ik);
        vec htmp(static_cast<size_t>(nbands) * nbands, 0.0);
        vec stmp(static_cast<size_t>(nbands) * nbands, 0.0);
        hsolver::DiagoIterAssist<cd>::cal_hs_subspace(ht, *psi_t, htmp.data(), stmp.data());
        hsym(htmp, nbands);
        h0[ik] = std::move(htmp);
        wk[ik] = (ik < static_cast<int>(this->kv_.wk.size()) && this->kv_.wk[ik] > 1e-12)
            ? this->kv_.wk[ik] : 1.0;
        const cd* becp = onsite->get_becp();

        for (int a = 0; a < m; ++a)
        {
            vec wa(static_cast<size_t>(nbands) * nbands, 0.0);
            std::vector<ModuleBase::Vector3<double>> unit(
                nat, ModuleBase::Vector3<double>(0.0, 0.0, 0.0));
            unit[comps[a].first][comps[a].second] = 1.0;
            this->calculate_delta_hcc(wa.data(), becp, unit.data(), nbands, nkb, nh, ik, false);
            hsym(wa, nbands);
            wsub[ik][a] = std::move(wa);
        }
    }
    // Restore potential state before evaluating trial lambda shifts on H0.
    this->set_lambda(lambda_before);
    this->set_penalty(penalty_before);
    double nelec_target = 0.0;
    for (int ik = 0; ik < nk; ++ik)
        for (int ib = 0; ib < nbands; ++ib) nelec_target += this->pelec->wg(ik, ib);
    if (!(nelec_target > 0.0) || !std::isfinite(nelec_target)) nelec_target = PARAM.inp.nelec;

    const double sigma = std::max(1e-6, PARAM.inp.smearing_sigma);
    const int gtype = Occupy::gaussian_type;

    auto eval_q = [&](const std::vector<double>& lam) -> std::vector<double> {
        return subspace_q(h0, wsub, wk, nbands, m, nelec_target, sigma, gtype, lam);
    };

    const std::vector<double> q_sub0 = eval_q(lam_act);
    double q_sub = 0.0, q_sub_diff = 0.0;
    for (int a = 0; a < m; ++a)
    {
        q_sub = std::max(q_sub, std::abs(q_sub0[a] - target[a]));
        q_sub_diff = std::max(q_sub_diff, std::abs(q_sub0[a] - mi_full[a]));
    }

    // Subspace residual on the current (H_t, psi_t) model: the upcoming
    // full-PW HSolver in this outer step diagonalizes this same H_t.
    std::vector<double> r_step(m, 0.0);
    for (int a = 0; a < m; ++a) r_step[a] = q_sub0[a] - target[a];

    const double fd = option_env("PW_DASSP_FDIFF", 2e-3);
    std::vector<double> jmat(static_cast<size_t>(m) * m, 0.0);
    for (int b = 0; b < m; ++b)
    {
        std::vector<double> lp = lam_act, lm = lam_act;
        lp[b] += fd;
        lm[b] -= fd;
        const auto qp = eval_q(lp);
        const auto qm = eval_q(lm);
        for (int a = 0; a < m; ++a) jmat[a * m + b] = (qp[a] - qm[a]) / (2.0 * fd);
    }
    for (int i = 0; i < m; ++i)
        for (int j = i + 1; j < m; ++j)
        {
            const double v = 0.5 * (jmat[i * m + j] + jmat[j * m + i]);
            jmat[i * m + j] = jmat[j * m + i] = v;
        }

    double diag_mean = 0.0, tr = 0.0;
    for (int i = 0; i < m; ++i) { diag_mean += std::abs(jmat[i * m + i]); tr += jmat[i * m + i]; }
    diag_mean = std::max(diag_mean / m, 1e-3);
    const double reg_shift = std::copysign(option_env("PW_DASSP_REG", 1e-2) * diag_mean, tr);
    for (int i = 0; i < m; ++i) jmat[i * m + i] += reg_shift;
    std::vector<double> b_sub_inv = invert_linear(jmat, m);
    if (b_sub_inv.empty())
    {
        GlobalV::ofs_running << "[dassp-pw] singular subspace Jacobian -> diagonal inverse\n";
        b_sub_inv.assign(static_cast<size_t>(m) * m, 0.0);
        for (int i = 0; i < m; ++i)
        {
            const double d = (std::abs(jmat[i * m + i]) > 1e-8) ? jmat[i * m + i] : reg_shift;
            b_sub_inv[i * m + i] = 1.0 / d;
        }
    }

    static PwStepState st;
    const bool restart = !st.initialized || outer_step <= st.last_outer;
    if (restart)
    {
        st = PwStepState();
        st.initialized = true;
        st.b_inv = b_sub_inv;
    }
    const double bw = std::min(1.0, std::max(0.0, option_env("PW_DASSP_BROYDEN", 0.0)));
    if (bw > 0.0 && !restart && static_cast<int>(st.b_inv.size()) == m * m && st.has_state_prev
        && static_cast<int>(st.lam_state_prev.size()) == m)
    {
        std::vector<double> dx(m), df(m);
        for (int a = 0; a < m; ++a)
        {
            dx[a] = lam_act[a] - st.lam_state_prev[a];
            df[a] = r_step[a] - st.res_state_prev[a];
        }
        const auto u = mat_vec(st.b_inv, df, m);
        double den = 0.0;
        for (int a = 0; a < m; ++a) den += df[a] * df[a];
        if (den > 1e-18)
        {
            for (int i = 0; i < m; ++i)
                for (int j = 0; j < m; ++j)
                    st.b_inv[i * m + j] += (dx[i] - u[i]) * df[j] / den;
        }
    }

    std::vector<double> b_eff(static_cast<size_t>(m) * m, 0.0);
    for (int i = 0; i < m * m; ++i) b_eff[i] = (1.0 - bw) * b_sub_inv[i] + bw * st.b_inv[i];

    std::vector<double> step(m, 0.0);
    for (int i = 0; i < m; ++i)
    {
        double s = 0.0;
        for (int j = 0; j < m; ++j) s -= b_eff[i * m + j] * r_step[j];
        step[i] = s;
    }

    // Safeguard against nonfinite or extreme extrapolation relative to fresh subspace Newton.
    double raw_max = 0.0;
    for (double v : step) raw_max = std::max(raw_max, std::abs(v));
    if (!std::isfinite(raw_max) || raw_max > 5.0)
    {
        for (int i = 0; i < m; ++i)
        {
            double s = 0.0;
            for (int j = 0; j < m; ++j) s -= b_sub_inv[i * m + j] * r_step[j];
            step[i] = s;
        }
    }

    const double alpha = option_env("PW_DASSP_ALPHA", 1.0);
    const double trust = std::max(1e-5, option_env("PW_DASSP_SCCUT", 0.2));
    double lmax = 0.0;
    for (double v : step) lmax = std::max(lmax, std::abs(v));
    const double scale = (lmax > trust) ? (trust / lmax) : 1.0;
    double step_max = 0.0, step_sq = 0.0;
    std::vector<ModuleBase::Vector3<double>> new_lam(nat, ModuleBase::Vector3<double>(0.0, 0.0, 0.0));
    for (int a = 0; a < m; ++a)
    {
        step[a] *= alpha * scale;
        const double la = lam_act[a] + step[a];
        new_lam[comps[a].first][comps[a].second] = la;
        step_max = std::max(step_max, std::abs(step[a]));
        step_sq += step[a] * step[a];
    }

    this->set_lambda(new_lam);
    this->set_penalty(std::vector<ModuleBase::Vector3<double>>(nat, ModuleBase::Vector3<double>(0.0, 0.0, 0.0)));

    st.lam_state_prev = lam_act;
    st.res_state_prev = r_step;
    st.has_state_prev = true;
    st.last_outer = outer_step;

    std::ofstream out("pw_dassp.tsv", restart && outer_step <= 1 ? std::ios::out : std::ios::app);
    if (restart && outer_step <= 1)
        out << "outer drho q_full q_sub q_sub_vs_full lam_step_max lam_step_rms alpha trust\n";
    out.precision(12);
    out << outer_step << ' ' << drho << ' ' << q_full << ' ' << q_sub << ' ' << q_sub_diff
        << ' ' << step_max << ' ' << std::sqrt(step_sq / m) << ' ' << alpha << ' ' << trust << '\n';

    GlobalV::ofs_running << "[dassp-pw] outer=" << outer_step << " drho=" << drho
                         << " q_full=" << q_full << " q_sub=" << q_sub
                         << " q_sub_vs_full=" << q_sub_diff
                         << " dlam_max=" << step_max << std::endl;
    return true;
}
