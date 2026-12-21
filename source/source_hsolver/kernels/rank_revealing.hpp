#pragma once
#include "source_base/module_container/base/third_party/lapack.h"
#include "source_base/module_container/base/third_party/blas.h"
#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace davidson_rank {
using C = std::complex<double>;

inline void hermitian_eigh(std::vector<C>& a, int n, std::vector<double>& values) {
    const int lwork=std::max(1,2*n+n*n), lrwork=std::max(1,1+5*n+2*n*n), liwork=std::max(1,3+5*n);
    std::vector<C> work(lwork); std::vector<double> rwork(lrwork); std::vector<int> iwork(liwork);
    values.resize(n); int info=0;
    container::lapackConnector::heevd('V','U',n,a.data(),n,values.data(),work.data(),lwork,
                                     rwork.data(),lrwork,iwork.data(),liwork,info);
    if(info!=0) throw std::runtime_error("rank-revealing Hermitian eigensolver failed: info="+std::to_string(info));
}

inline void mm(char ta, char tb, int m, int n, int k, const C* a, int lda,
               const C* b, int ldb, C* out, int ldc) {
    const C one(1,0),zero(0,0);
    container::BlasConnector::gemm(ta,tb,m,n,k,one,a,lda,b,ldb,zero,out,ldc);
}

inline void hermitize(std::vector<C>& a, int n) {
    for (int j=0;j<n;++j) {
        a[j+size_t(j)*n]=C(a[j+size_t(j)*n].real(),0);
        for(int i=0;i<j;++i) {
            C x=(a[i+size_t(j)*n]+std::conj(a[j+size_t(i)*n]))*0.5;
            a[i+size_t(j)*n]=x; a[j+size_t(i)*n]=std::conj(x);
        }
    }
}
} // namespace davidson_rank
