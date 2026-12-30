#include "spin_constrain.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <vector>

#include "source_base/global_variable.h"
#include "source_base/module_external/blas_connector.h"
#include "source_base/tool_title.h"
#include "source_estate/module_dm/density_matrix.h"
#include "source_estate/occupy.h"
#include "source_hamilt/hamilt.h"
#include "source_hsolver/diago_iter_assist.h"
#include "source_io/module_parameter/parameter.h"
#include "source_lcao/module_operator_lcao/dspin_lcao.h"
#include "source_basis/module_ao/parallel_orbitals.h"

namespace
{
using cd = std::complex<double>;
using vec = std::vector<cd>;

void hsym_l(vec& a, int n)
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

double trh_l(const vec& a, const vec& b)
{
    double s = 0.0;
    for (size_t i = 0; i < a.size(); ++i) s += std::real(std::conj(a[i]) * b[i]);
    return s;
}

void gemm_l(const char ta, const char tb, const vec& a, const vec& b, vec& c, int n)
{
    c.assign(static_cast<size_t>(n) * n, 0.0);
    BlasConnector::gemm_cm(ta, tb, n, n, n, cd(1.0, 0.0), a.data(), n, b.data(), n,
                           cd(0.0, 0.0), c.data(), n);
}

bool chol_lower_l(const vec& s, vec& l, int n)
{
    l.assign(static_cast<size_t>(n) * n, 0.0);
    for (int j = 0; j < n; ++j)
    {
        double d = std::real(s[j + j * n]);
        for (int k = 0; k < j; ++k) d -= std::norm(l[j + k * n]);
        if (d <= 1e-12) return false;
        l[j + j * n] = std::sqrt(d);
        for (int i = j + 1; i < n; ++i)
        {
            cd v = s[i + j * n];
            for (int k = 0; k < j; ++k) v -= l[i + k * n] * std::conj(l[j + k * n]);
            l[i + j * n] = v / l[j + j * n];
        }
    }
    return true;
}

vec inv_lower_l(const vec& l, int n)
{
    vec out(static_cast<size_t>(n) * n, 0.0);
    for (int c = 0; c < n; ++c)
    {
        out[c + c * n] = 1.0 / std::real(l[c + c * n]);
        for (int r = c + 1; r < n; ++r)
        {
            cd s = 0.0;
            for (int k = c; k < r; ++k) s -= l[r + k * n] * out[k + c * n];
            out[r + c * n] = s / l[r + r * n];
        }
    }
    return out;
}

vec tilde_l(const vec& ao, const vec& linv, int n)
{
    vec t, out;
    gemm_l('N', 'N', linv, ao, t, n);
    gemm_l('N', 'C', t, linv, out, n);
    hsym_l(out, n);
    return out;
}

void diag_l(const vec& a, int n, std::vector<double>& ev, vec& u)
{
    vec w = a, s(static_cast<size_t>(n) * n, 0.0);
    for (int i = 0; i < n; ++i) s[i + i * n] = 1.0;
    ev.assign(n, 0.0); u.assign(static_cast<size_t>(n) * n, 0.0);
    hsolver::DiagoIterAssist<cd>::diag_hegvd(n, n, w.data(), s.data(), n, ev.data(), u.data());
}

double occ_l(double x, int n)
{
    if (n == -99) return 1.0 / (1.0 + std::exp(-std::max(-200.0, std::min(200.0, x))));
    return 0.5 * (1.0 + std::erf(x));
}

bool solve_l(std::vector<double> a, std::vector<double> b, std::vector<double>& x)
{
    const int n = static_cast<int>(b.size());
    for (int k = 0; k < n; ++k)
    {
        int p = k;
        for (int i = k + 1; i < n; ++i) if (std::abs(a[i*n+k]) > std::abs(a[p*n+k])) p = i;
        if (std::abs(a[p*n+k]) < 1e-14) return false;
        for (int j = k; j < n; ++j) std::swap(a[k*n+j], a[p*n+j]);
        std::swap(b[k], b[p]);
        for (int i = k + 1; i < n; ++i)
        {
            const double f = a[i*n+k] / a[k*n+k];
            for (int j = k+1; j < n; ++j) a[i*n+j] -= f*a[k*n+j];
            b[i] -= f*b[k];
        }
    }
    x.assign(n, 0.0);
    for (int i = n-1; i >= 0; --i)
    {
        double s = b[i];
        for (int j = i+1; j < n; ++j) s -= a[i*n+j]*x[j];
        x[i] = s/a[i*n+i];
    }
    return true;
}

std::vector<double> invm_l(const std::vector<double>& a, int n)
{
    std::vector<double> out(static_cast<size_t>(n)*n, 0.0);
    for (int j = 0; j < n; ++j)
    {
        std::vector<double> e(n, 0.0), x; e[j] = 1.0;
        if (!solve_l(a, e, x)) return std::vector<double>();
        for (int i = 0; i < n; ++i) out[i*n+j] = x[i];
    }
    return out;
}

double opt_l(const char* k, double d)
{
    const char* p = std::getenv(k); return (p && *p) ? std::atof(p) : d;
}
}

template <>
bool spinconstrain::SpinConstrain<std::complex<double>>::run_dassp_lcao_step(int outer_step, double drho)
{
    ModuleBase::TITLE("module_deltaspin", "run_dassp_lcao_step");
    if (PARAM.inp.basis_type != "lcao" || PARAM.inp.device != "cpu"
        || GlobalV::NPROC_IN_POOL != 1 || this->ParaV == nullptr
        || this->ParaV->nrow != this->ParaV->get_global_row_size()
        || this->p_hamilt == nullptr || this->p_operator == nullptr)
    {
        this->run_lambda_loop(outer_step);
        return false;
    }
    const int nloc = this->ParaV->nrow;
    const int nk = this->kv_.get_nks();
    const int nat = this->get_nat();
    std::vector<std::pair<int, int>> comps;
    for (int iat = 0; iat < nat; ++iat)
        for (int ic = 0; ic < 3; ++ic)
            if (this->nspin_ == 4 ? (this->constrain_[iat][ic] != 0) : (ic == 2 && this->constrain_[iat][2] != 0))
                comps.push_back({iat, ic});
    const int m = static_cast<int>(comps.size());
    if (m == 0 || m > 32 || nk <= 0 || nloc <= 0 || nloc % 2 != 0)
    {
        this->run_lambda_loop(outer_step);
        return false;
    }

    this->cal_mi_lcao(0, false);
    std::vector<double> target(m), mi_full(m), lam_act(m);
    const auto lambda_saved = this->get_sc_lambda();
    for (int a = 0; a < m; ++a)
    {
        target[a] = this->target_mag_[comps[a].first][comps[a].second];
        mi_full[a] = this->Mi_[comps[a].first][comps[a].second];
        lam_act[a] = lambda_saved[comps[a].first][comps[a].second];
    }

    auto* op = static_cast<hamilt::DeltaSpin<hamilt::OperatorLCAO<cd, cd>>*>(this->p_operator);
    auto* ht = static_cast<hamilt::Hamilt<cd>*>(this->p_hamilt);
    auto make_h_ao = [&](const std::vector<ModuleBase::Vector3<double>>& lv, std::vector<vec>& h_ao, std::vector<vec>& s_ao) {
        this->set_lambda(lv);
        op->update_lambda();
        h_ao.assign(nk, vec()); s_ao.assign(nk, vec());
        for (int ik = 0; ik < nk; ++ik)
        {
            ht->updateHk(ik);
            hamilt::MatrixBlock<cd> hm, sm;
            ht->matrix(hm, sm);
            h_ao[ik].assign(hm.p, hm.p + static_cast<size_t>(nloc) * nloc);
            s_ao[ik].assign(sm.p, sm.p + static_cast<size_t>(nloc) * nloc);
            hsym_l(h_ao[ik], nloc); hsym_l(s_ao[ik], nloc);
        }
    };

    std::vector<vec> h0_ao, dummy_s, hu_ao, su_ao;
    std::vector<ModuleBase::Vector3<double>> zlam(nat, ModuleBase::Vector3<double>(0.0, 0.0, 0.0));
    make_h_ao(zlam, h0_ao, dummy_s);
    std::vector<std::vector<vec>> w_ao(nk, std::vector<vec>(m));
    std::vector<vec> lin(nk), linv(nk), h0t(nk);
    std::vector<double> wk(nk, 1.0);
    bool ok_chol = true;
    for (int ik = 0; ik < nk; ++ik)
    {
        wk[ik] = (ik < static_cast<int>(this->kv_.wk.size()) && this->kv_.wk[ik] > 1e-12) ? this->kv_.wk[ik] : 1.0;
        if (!chol_lower_l(dummy_s[ik], lin[ik], nloc)) { ok_chol = false; break; }
        linv[ik] = inv_lower_l(lin[ik], nloc);
        h0t[ik] = tilde_l(h0_ao[ik], linv[ik], nloc);
    }
    for (int a = 0; ok_chol && a < m; ++a)
    {
        std::vector<ModuleBase::Vector3<double>> u = zlam;
        u[comps[a].first][comps[a].second] = 1.0;
        make_h_ao(u, hu_ao, su_ao);
        for (int ik = 0; ik < nk; ++ik)
        {
            vec wa(nloc * nloc, 0.0);
            for (int t = 0; t < nloc * nloc; ++t) wa[t] = hu_ao[ik][t] - h0_ao[ik][t];
            hsym_l(wa, nloc);
            w_ao[ik][a] = tilde_l(wa, linv[ik], nloc);
        }
    }
    this->set_lambda(lambda_saved);
    op->update_lambda();
    if (!ok_chol)
    {
        this->run_lambda_loop(outer_step);
        return false;
    }

    const double sigma = std::max(1e-6, PARAM.inp.smearing_sigma);
    const int gtype = Occupy::gaussian_type;
    const double nelec = PARAM.inp.nelec;
    auto eval_q = [&](const std::vector<double>& lam) {
        std::vector<std::vector<double>> eps(nk); std::vector<vec> u(nk);
        for (int ik = 0; ik < nk; ++ik)
        {
            vec he = h0t[ik];
            for (int a = 0; a < m; ++a) for (size_t t = 0; t < he.size(); ++t) he[t] += lam[a]*w_ao[ik][a][t];
            hsym_l(he, nloc); diag_l(he, nloc, eps[ik], u[ik]);
        }
        double lo = 1e100, hi = -1e100;
        for (int ik = 0; ik < nk; ++ik) { lo = std::min(lo, eps[ik].front()); hi = std::max(hi, eps[ik].back()); }
        lo -= 40*sigma; hi += 40*sigma;
        for (int it = 0; it < 80; ++it)
        {
            const double mid = 0.5*(lo+hi); double cnt = 0.0;
            for (int ik = 0; ik < nk; ++ik) for (double e : eps[ik]) cnt += wk[ik]*occ_l((mid-e)/sigma, gtype);
            if (cnt < nelec) lo = mid; else hi = mid;
        }
        const double ef = 0.5*(lo+hi); std::vector<double> q(m, 0.0);
        for (int ik = 0; ik < nk; ++ik)
        {
            std::vector<double> f(nloc); for (int i = 0; i < nloc; ++i) f[i] = occ_l((ef-eps[ik][i])/sigma, gtype);
            vec uf = u[ik]; for (int j = 0; j < nloc; ++j) for (int i = 0; i < nloc; ++i) uf[i+j*nloc] *= f[j];
            vec d(static_cast<size_t>(nloc)*nloc, 0.0);
            BlasConnector::gemm_cm('N', 'C', nloc, nloc, nloc, cd(1.0,0.0), uf.data(), nloc, u[ik].data(), nloc, cd(0.0,0.0), d.data(), nloc);
            for (int a = 0; a < m; ++a) q[a] += wk[ik]*trh_l(w_ao[ik][a], d);
        }
        return q;
    };

    const auto q0 = eval_q(lam_act);
    std::vector<double> r(m), jm(static_cast<size_t>(m)*m, 0.0);
    double q_sub = 0.0;
    for (int a = 0; a < m; ++a) { r[a] = q0[a] - target[a]; q_sub = std::max(q_sub, std::abs(r[a])); }
    const double fd = opt_l("LC_DASSP_FDIFF", 2e-3);
    for (int b = 0; b < m; ++b)
    {
        auto lp = lam_act, lm = lam_act; lp[b] += fd; lm[b] -= fd;
        const auto qp = eval_q(lp), qm = eval_q(lm);
        for (int a = 0; a < m; ++a) jm[a*m+b] = (qp[a]-qm[a])/(2*fd);
    }
    double tr = 0.0, dm = 0.0;
    for (int i = 0; i < m; ++i) { tr += jm[i*m+i]; dm += std::abs(jm[i*m+i]); }
    dm = std::max(dm/m, 1e-3);
    const double reg = std::copysign(opt_l("LC_DASSP_REG", 1e-2)*dm, tr);
    for (int i = 0; i < m; ++i) jm[i*m+i] += reg;
    auto binv = invm_l(jm, m);
    if (binv.empty()) { this->run_lambda_loop(outer_step); return false; }

    const double alpha = opt_l("LC_DASSP_ALPHA", 0.8), trust = opt_l("LC_DASSP_SCCUT", 0.05);
    std::vector<double> step(m, 0.0);
    for (int i = 0; i < m; ++i) for (int j = 0; j < m; ++j) step[i] -= binv[i*m+j]*r[j];
    double sm = 0.0; for (double v : step) sm = std::max(sm, std::abs(v));
    const double sc = (sm > trust) ? trust/sm : 1.0;
    auto nl = zlam;
    for (int a = 0; a < m; ++a) nl[comps[a].first][comps[a].second] = lam_act[a] + step[a]*alpha*sc;
    this->set_lambda(nl); op->update_lambda();

    GlobalV::ofs_running << "[dassp-lcao] outer=" << outer_step << " drho=" << drho
                         << " q_sub=" << q_sub << " dlam_max=" << sm*alpha*sc << std::endl;
    (void)drho; (void)mi_full;
    return true;
}
