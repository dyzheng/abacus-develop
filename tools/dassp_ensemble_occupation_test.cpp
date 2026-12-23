// Build with c++ -std=c++14 -O2 -I source tools/dassp_ensemble_occupation_test.cpp -o occ_test
#include "source_lcao/module_deltaspin/ensemble_occupation.h"
#include <cassert>
#include <cstdio>
#include <random>

using Matrix = std::vector<std::vector<double>>;

int main()
{
    const std::vector<double> w{0.125,0.625,0.25};
    const Matrix x{{0,5.5,-0.3,40,-60}, {-15,-1.7,0.5,2.3}, {-0.2,1.,-100,100,-5}};
    const double sigma = 0.01, expected_nu = -0.4321;
    double max_err = 0, max_kkt = 0, max_ne = 0, max_demet = 0;
    std::mt19937_64 rng(4242);
    std::uniform_real_distribution<double> random(-4.0, 4.0);
    for (const int gt : {0,-99})
    {
        for (const double beta : {0.1,1.,5.,20.,100.,1000.})
        {
            Matrix a = x, f = x;
            double ne = 0, demet = 0;
            for (std::size_t k=0;k<w.size();++k)
                for (std::size_t i=0;i<x[k].size();++i)
                {
                    const double t = x[k][i];
                    const double p = gt==0 ? 0.5*std::erfc(-t) : 1/(1+std::exp(-t));
                    f[k][i] = p;
                    a[k][i] = p + (sigma*t-expected_nu)/beta;
                    ne += w[k]*p;
                    const double h = gt==0 ? -std::exp(-t*t)/(2*std::sqrt(std::acos(-1.)))
                        : (p>0 && p<1 ? p*std::log(p)+(1-p)*std::log1p(-p) : 0);
                    demet += w[k]*sigma*h;
                }
            for (double seed : {1e9,0.,expected_nu,-1000.})
            {
                auto o = ensemble::solve_occ(a,w,ne,beta,sigma,gt,seed);
                assert(std::abs(o.nu-expected_nu) < 1e-9);
                max_ne = std::max(max_ne,o.ne_error);
                max_demet = std::max(max_demet,std::abs(o.demet-demet));
                for (std::size_t k=0;k<w.size();++k)
                    for (std::size_t i=0;i<a[k].size();++i)
                        max_err = std::max(max_err, std::abs(o.f[k][i]-f[k][i]));
            }
            for (int r=0;r<64;r++)
            {
                a.assign(3,std::vector<double>(128));
                for (auto& v:a) for(auto& z:v) z = random(rng);
                if (r==0) for(auto& v:a) std::fill(v.begin(),v.end(),0.5);
                const double desired = r==1 ? 0 : (r==2 ? 128. : 32.0 + 2*random(rng));
                auto o = ensemble::solve_occ(a,w,desired,beta,sigma,gt,0);
                assert(std::isfinite(o.nu) && o.demet<=0);
                max_ne = std::max(max_ne,o.ne_error);
                for (std::size_t k=0;k<w.size();++k)
                    for (std::size_t i=0;i<a[k].size();++i)
                    {
                        double p = o.f[k][i];
                        assert(0<=p && p<=1);
                        // Check f=F((nu+beta*(a-f))/sigma) directly, including saturated tails.
                        double t = (o.nu+beta*(a[k][i]-p))/sigma;
                        double q = gt==0 ? 0.5*std::erfc(-t) : 0.5+0.5*std::tanh(0.5*t);
                        max_kkt = std::max(max_kkt,std::abs(q-p));
                    }
            }
        }
    }
    std::printf("max |df| %.4g  |dN| %.4g  |d(demet)| %.4g  |f-F| %.4g\n",
                max_err,max_ne,max_demet,max_kkt);
    assert(max_err<5e-13 && max_ne<1e-12 && max_demet<1e-12 && max_kkt<2e-10);
}
