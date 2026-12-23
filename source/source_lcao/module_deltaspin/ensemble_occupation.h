// Spectral proximal update for spinor occupations. All energies share one unit.
// a and the returned f exclude k weights. w and the total electron count include
// any common spin factor. The order of both k points and eigenpairs is retained.
#ifndef ENSEMBLE_OCCUPATION_H
#define ENSEMBLE_OCCUPATION_H

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace ensemble
{
struct OccResult
{
    std::vector<std::vector<double>> f;
    double nu;        // electron-count multiplier of this proximal problem
    double demet;     // sigma * sum_k w[k] sum_i h(f_ki), nonpositive
    double ne_error;  // absolute residual of the electron count
};

namespace occ_detail
{
struct Sum
{
    double s = 0, correction = 0;
    void add(double x)
    {
        const double y = x - correction;
        const double t = s + y;
        correction = (t - s) - y;
        s = t;
    }
};

struct Level
{
    double f, dfdnu, h;
};

// Solve beta*(f-a) + sigma*h'(f) = nu using the smaller tail q=min(f,1-f).
// Let t=|h'(f)|. Then beta*q(t)-sigma*t=b, where q(t)=F(-t).
// Solving for u=t-max(0,-b/sigma) avoids large cancellation in saturated tails.
inline Level level(double a, double nu, double beta, double sigma, bool fd)
{
    const bool upper = std::fma(beta, a - 0.5, nu) > 0;
    // Reflect nearly full levels about half filling to retain their small hole occupations.
    const double b = upper ? std::fma(beta, 1.0 - a, -nu) : std::fma(beta, a, nu);
    const double offset = std::max(0.0, -b / sigma);
    const double target = std::max(0.0, b);
    const double cap = fd ? 750.0 : 28.0;
    // Beyond this tail the occupation correction and its slope underflow in double precision.
    if (offset >= cap) return {upper ? 1.0 : 0.0, 0.0, 0.0};

    double u = 0, lo = 0, hi = cap;
    for (int it = 0; it < 100; ++it)
    {
        const double t = offset + u;
        double q, d, z = 0;
        // For Fermi-Dirac statistics use a nonpositive exponent to avoid overflow.
        if (fd)
        {
            z = std::exp(-t);
            q = z / (1.0 + z);
            d = q * (1.0 - q);
        }
        // For Gaussian smearing erfc retains the small tail lost by subtracting erf from one.
        else
        {
            q = 0.5 * std::erfc(t);
            d = 0.56418958354775628695 * std::exp(-t*t);
        }
        const double slope = beta*d + sigma;
        const double rhs = sigma*u + target;
        const double r = beta*q - rhs;
        const double trial = u + r / slope;
        // Return the occupation, slope and entropy once the residual or the step reaches roundoff.
        if (std::abs(r) <= 8*std::numeric_limits<double>::epsilon() *
                            std::max(beta*q, rhs) || trial == u || (u == 0 && r <= 0))
        {
            const double h = fd ? -std::log1p(z) - t*q : -0.5*d;
            return {upper ? 1.0-q : q, d/slope, h};
        }
        // A positive residual requires a larger tail coordinate because q decreases with u.
        if (r > 0) lo = u;
        // Otherwise the root lies on the smaller-u side of the current bracket.
        else hi = u;
        // Bisect whenever the Newton trial leaves the bracket.
        const double next = (trial > lo && trial < hi) ? trial : lo + 0.5*(hi-lo);
        // Stop if even a bracketed step cannot change the represented tail coordinate.
        if (next == u || offset+next == t)
        {
            const double h = fd ? -std::log1p(z) - t*q : -0.5*d;
            return {upper ? 1.0-q : q, d/slope, h};
        }
        u = next;
    }
    throw std::runtime_error("ensemble: scalar spectral update failed");
}
} // namespace occ_detail

inline OccResult solve_occ(const std::vector<std::vector<double>>& a,
                           const std::vector<double>& w, double ne, double beta,
                           double sigma, int gtype, double nu0)
{
    // The monotone scalar solve requires matching spectra and weights, positive scales and FD or Gaussian smearing.
    if (a.empty() || a.size() != w.size() || (gtype != 0 && gtype != -99)
        || !(sigma > 0) || !(beta > 0) || !std::isfinite(beta)
        || !std::isfinite(sigma) || !std::isfinite(ne))
        throw std::invalid_argument("ensemble: invalid dimensions, scale or smearing");
    const bool fd = gtype == -99;
    OccResult out;
    out.f.resize(a.size());
    double amin = std::numeric_limits<double>::infinity(), amax = -amin;
    occ_detail::Sum capacity;
    for (std::size_t k = 0; k < a.size(); ++k)
    {
        // Negative or nonfinite quadrature weights invalidate the monotone count equation.
        if (!(w[k] >= 0) || !std::isfinite(w[k]))
            throw std::invalid_argument("ensemble: invalid k weight");
        capacity.add(w[k] * a[k].size());
        out.f[k].resize(a[k].size());
        for (double v : a[k])
        {
            // Reject invalid eigenvalues before they enter the root bracket or entropy sum.
            if (!std::isfinite(v)) throw std::invalid_argument("ensemble: nonfinite spectrum");
            // Zero-weight points affect neither the electron count nor its bracket.
            if (w[k] == 0) continue;
            amin = std::min(amin, v);
            amax = std::max(amax, v);
        }
    }
    const double tol = 16*std::numeric_limits<double>::epsilon()*std::max(1.0, ne);
    // The trace constraint cannot be met beyond the weighted band capacity.
    if (!(capacity.s > 0) || !std::isfinite(capacity.s) || ne < 0 || ne > capacity.s + tol)
        throw std::invalid_argument("ensemble: invalid electron count or band capacity");

    // These finite bracketing endpoints saturate every occupation to 0 or 1
    // in double precision. For an empty/full basis nu is only a sentinel.
    const double span = sigma * (fd ? 750.0 : 28.0);
    double lo = -beta*amax - span, hi = beta*(1.0-amin) + span;
    // Reuse the last multiplier only inside the current bracket to keep the first trial bounded.
    double nu = std::isfinite(nu0) && nu0 >= lo && nu0 <= hi ? nu0 : 0.5*(lo+hi);
    // An empty spectrum needs the low endpoint because no finite chemical potential gives exact zero filling.
    if (ne == 0) nu = lo;
    // At full capacity the high endpoint gives unit filling to machine precision.
    if (ne >= capacity.s) nu = hi;
    for (int it = 0; it < 128; ++it)
    {
        occ_detail::Sum count, derivative, entropy;
        for (std::size_t k = 0; k < a.size(); ++k)
        {
            for (std::size_t i = 0; i < a[k].size(); ++i)
            {
                const auto s = occ_detail::level(a[k][i], nu, beta, sigma, fd);
                out.f[k][i] = s.f;
                count.add(w[k] * s.f);
                derivative.add(w[k] * s.dfdnu);
                entropy.add(w[k] * s.h);
            }
        }
        const double err = count.s - ne;
        out.nu = nu;
        out.demet = sigma * entropy.s;
        out.ne_error = std::abs(err);
        // Accept the global multiplier only after summing electrons over all k points.
        if (out.ne_error <= tol) return out;
        // Too many electrons require a smaller multiplier because the count is increasing.
        if (err > 0) hi = nu;
        // Otherwise raise the lower bound to admit more electrons.
        else lo = nu;
        // A vanishing derivative or an out-of-bracket trial triggers bisection.
        const double trial = derivative.s > 0 ? nu - err / derivative.s : hi;
        const double next = (trial > lo && trial < hi) ? trial : lo + 0.5*(hi-lo);
        // The remaining interval may be narrower than the spacing of floating-point multipliers.
        if (next == nu)
        {
            // Accept a stalled solve only within the roundoff allowance and report larger errors below.
            if (out.ne_error <= std::max(1e-12, 8*tol)) return out;
            break;
        }
        nu = next;
    }
    throw std::runtime_error("ensemble: global electron count failed");
}
} // namespace ensemble
#endif
