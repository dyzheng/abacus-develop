#pragma once
#include "rank_revealing.hpp"

// Prototype: input matrices must have been rebuilt from the actual vectors and
// operator actions with double-precision accumulation. No eigendirections are
// silently removed; a singular or unresolved Gram matrix is reported instead.
namespace davidson_rank {
inline void certified_full_rank(int n, int ld, int requested,
                                const C* input_h, const C* input_s,
                                float* eigenvalue, std::complex<float>* vectors) {
    if (n <= 0 || ld < n || requested <= 0 || requested > n)
        throw std::runtime_error("invalid projected dimensions");
    std::vector<C> h(size_t(n)*n), s(size_t(n)*n);
    for (int j=0;j<n;++j) for (int i=0;i<=j;++i) {
        C a=input_h[i+size_t(j)*ld], b=input_s[i+size_t(j)*ld];
        if (!std::isfinite(a.real()) || !std::isfinite(a.imag()) ||
            !std::isfinite(b.real()) || !std::isfinite(b.imag()))
            throw std::runtime_error("nonfinite accurate projection");
        if(i==j) { a=C(a.real(),0); b=C(b.real(),0); }
        h[i+size_t(j)*n]=a; h[j+size_t(i)*n]=std::conj(a);
        s[i+size_t(j)*n]=b; s[j+size_t(i)*n]=std::conj(b);
    }
    std::vector<C> u=s;
    std::vector<double> overlap;
    hermitian_eigh(u,n,overlap);
    const double threshold=8*std::numeric_limits<double>::epsilon()*overlap.back();
    if (!std::isfinite(overlap.back()) || overlap.back()<=0 || overlap.front()<=threshold)
        throw std::runtime_error("accurate overlap is singular or unresolved; orthogonalize basis");
    std::vector<C> x(size_t(n)*n), hx(size_t(n)*n), a(size_t(n)*n);
    for(int j=0;j<n;++j) for(int i=0;i<n;++i)
        x[i+size_t(j)*n]=u[i+size_t(j)*n]/std::sqrt(overlap[j]);
    mm('N','N',n,n,n,h.data(),n,x.data(),n,hx.data(),n);
    mm('C','N',n,n,n,x.data(),n,hx.data(),n,a.data(),n);
    hermitize(a,n);
    std::vector<double> e; hermitian_eigh(a,n,e);
    std::vector<C> v(size_t(n)*requested);
    mm('N','N',n,requested,n,x.data(),n,a.data(),n,v.data(),n);
    std::fill(vectors,vectors+size_t(ld)*n,std::complex<float>(0));
    for(int j=0;j<requested;++j) {
        if(!std::isfinite(e[j]) || std::abs(e[j])>std::numeric_limits<float>::max())
            throw std::runtime_error("eigenvalue cannot be represented in single precision");
        eigenvalue[j]=static_cast<float>(e[j]);
        for(int i=0;i<n;++i) {
            auto z=v[i+size_t(j)*n];
            if(!std::isfinite(z.real()) || !std::isfinite(z.imag()) ||
               std::abs(z.real())>std::numeric_limits<float>::max() ||
               std::abs(z.imag())>std::numeric_limits<float>::max())
                throw std::runtime_error("eigenvector cannot be represented in single precision");
            vectors[i+size_t(j)*ld]={static_cast<float>(z.real()),static_cast<float>(z.imag())};
            v[i+size_t(j)*n]=C(vectors[i+size_t(j)*ld].real(),vectors[i+size_t(j)*ld].imag());
        }
    }
    std::vector<C> sv(size_t(n)*requested), gram(size_t(requested)*requested);
    mm('N','N',n,requested,n,s.data(),n,v.data(),n,sv.data(),n);
    mm('C','N',requested,requested,n,v.data(),n,sv.data(),n,gram.data(),requested);
    double maxerr=0;
    for(int j=0;j<requested;++j) for(int i=0;i<requested;++i) {
        C z=gram[i+size_t(j)*requested]-(i==j ? C(1,0):C(0,0));
        if(!std::isfinite(z.real()) || !std::isfinite(z.imag()))
            throw std::runtime_error("nonfinite eigenvector overlap");
        maxerr=std::max(maxerr,std::abs(z));
    }
    if(!std::isfinite(maxerr) || maxerr>1e-3)
        throw std::runtime_error("accurate eigenvectors fail overlap check after float cast");
}
}
