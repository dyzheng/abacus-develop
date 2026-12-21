#pragma once
#include "rank_revealing.hpp"
#include "overlap_condition.hpp"

namespace davidson_rank {
// Form new columns only, preserving the first nold physical vectors exactly.
// Returns false when the old or added subspace cannot be resolved safely;
// callers must then use the full-space safe fallback, never drop a direction.
inline bool make_incremental_whitener(int n, int ld, int nold,
                                      const C* s, std::vector<C>& tail) {
    if (n <= 0 || ld < n || nold <= 0 || nold >= n) return false;
    const int added = n - nold;
    for (int j=0; j<n; ++j) for (int i=0; i<n; ++i) {
        const C z=s[i+size_t(j)*ld];
        if (!std::isfinite(z.real()) || !std::isfinite(z.imag()))
            throw std::runtime_error("nonfinite incremental overlap");
    }
    std::vector<C> old(size_t(nold)*nold), cross(size_t(nold)*added), block(size_t(added)*added);
    for(int j=0;j<nold;++j) for(int i=0;i<nold;++i) old[i+size_t(j)*nold]=s[i+size_t(j)*ld];
    for(int j=0;j<added;++j) {
        for(int i=0;i<nold;++i) cross[i+size_t(j)*nold]=s[i+size_t(nold+j)*ld];
        for(int i=0;i<added;++i) block[i+size_t(j)*added]=s[nold+i+size_t(nold+j)*ld];
    }
    hermitize(old,nold);

    // Well-conditioned positive old spans can be solved by Cholesky without
    // computing their full eigensystem. Near the boundary, retain the prior
    // eigensolver check and full-space fallback; no direction is discarded.
    std::vector<C> factor=old,z=cross,corr(size_t(added)*added);
    int info=0;
    container::lapackConnector::potrf('U',nold,factor.data(),nold,info);
    if(info<0) throw std::runtime_error("invalid old overlap Cholesky arguments");
    if(info>0) return false;
    const double rcond=condition<C,double>(nold,nold,old.data(),factor.data());
    const double tol=8*std::numeric_limits<float>::epsilon();
    bool solved=false;
    // POCON is an estimate. Use a generous margin for the fast path and
    // retain the original eigensolver for borderline condition numbers.
    if(rcond>100*tol) {
        container::lapackConnector::potrs('U',nold,added,factor.data(),nold,z.data(),nold,info);
        if(info!=0) throw std::runtime_error("old overlap Cholesky solve failed");
        std::vector<C> check(size_t(nold)*added);
        mm('N','N',nold,added,nold,old.data(),nold,z.data(),nold,check.data(),nold);
        double error=0,scale=1;
        for(size_t i=0;i<check.size();++i) {
            error=std::max(error,std::abs(check[i]-cross[i]));
            scale=std::max(scale,std::abs(cross[i]));
        }
        solved=std::isfinite(error) && error<=1e-10*scale;
    }
    if(!solved) {
        std::vector<double> w;
        hermitian_eigh(old,nold,w);
        if (!std::isfinite(w.back()) || w.back()<=0 || w.front()<=tol*w.back()) return false;
        std::vector<C> tmp(size_t(nold)*added);
        mm('C','N',nold,added,nold,old.data(),nold,cross.data(),nold,tmp.data(),nold);
        for(int j=0;j<added;++j) for(int i=0;i<nold;++i) tmp[i+size_t(j)*nold]/=w[i];
        mm('N','N',nold,added,nold,old.data(),nold,tmp.data(),nold,z.data(),nold);
    }
    // Z = S00^-1 S01 and Schur complement S11 - S01^H Z.
    mm('C','N',added,added,nold,cross.data(),nold,z.data(),nold,corr.data(),added);
    for(size_t i=0;i<block.size();++i) block[i]-=corr[i];
    hermitize(block,added);
    std::vector<double> v;
    hermitian_eigh(block,added,v);
    if (!std::isfinite(v.back()) || v.back()<=0 ||
        v.front()<=8*std::numeric_limits<double>::epsilon()*std::max(1.0,v.back())) return false;
    for(int j=0;j<added;++j) for(int i=0;i<added;++i)
        block[i+size_t(j)*added]/=std::sqrt(v[j]);
    std::vector<C> zy(size_t(nold)*added);
    mm('N','N',nold,added,added,z.data(),nold,block.data(),added,zy.data(),nold);
    tail.assign(size_t(n)*added,C(0));
    for(int j=0;j<added;++j) {
        for(int i=0;i<nold;++i) tail[i+size_t(j)*n]=-zy[i+size_t(j)*nold];
        for(int i=0;i<added;++i) tail[nold+i+size_t(j)*n]=block[i+size_t(j)*added];
    }
    return true;
}
}
