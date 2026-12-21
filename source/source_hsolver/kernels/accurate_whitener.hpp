#pragma once
#include "rank_revealing.hpp"

namespace davidson_rank {
// Construct a full-rank transformation X with X^H S X = I. No positive
// direction is truncated. A numerically unresolved Gram matrix is rejected.
inline bool make_accurate_whitener(int n, int ld, const C* input_s,
                                    std::vector<C>& transform) {
    if(n<=0 || ld<n) throw std::runtime_error("invalid overlap dimensions");
    std::vector<C> s(size_t(n)*n);
    for(int j=0;j<n;++j) for(int i=0;i<=j;++i) {
        C z=input_s[i+size_t(j)*ld];
        if(!std::isfinite(z.real()) || !std::isfinite(z.imag()))
            throw std::runtime_error("nonfinite accurate overlap");
        if(i==j) z=C(z.real(),0);
        s[i+size_t(j)*n]=z; s[j+size_t(i)*n]=std::conj(z);
    }
    std::vector<double> w;
    hermitian_eigh(s,n,w);
    const double max=w.back();
    if(!std::isfinite(max) || max<=0 || w.front()<=8*std::numeric_limits<double>::epsilon()*max)
        throw std::runtime_error("accurate overlap unresolved; safe restart required");
    if(w.front()>8*std::numeric_limits<float>::epsilon()*max) return false;
    transform.resize(size_t(n)*n);
    // S = U diag(w) U^H  =>  X = U diag(w^-1/2) so that X^H S X = I
    for(int j=0;j<n;++j) {
        const double inv=1.0/std::sqrt(w[j]);
        for(int i=0;i<n;++i) transform[i+size_t(j)*n]=s[i+size_t(j)*n]*inv;
    }
    return true;
}
}
