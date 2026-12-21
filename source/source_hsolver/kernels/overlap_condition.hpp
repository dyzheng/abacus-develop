#pragma once
#include "source_base/module_container/base/third_party/lapack.h"
#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <stdexcept>
#include <vector>

namespace davidson_rank {
template<class T> struct Pocon;
template<> struct Pocon<std::complex<float>> {
 static float call(int n,int ld,const std::complex<float>* a,float norm) {
  float r=0;int info=0;std::vector<std::complex<float>> w(2*n);std::vector<float> rw(n);
  container::lapackConnector::pocon('U',n,a,ld,norm,r,w.data(),rw.data(),info);
  if(info)throw std::runtime_error("CPOCON failed");return r;
 }
};
template<> struct Pocon<std::complex<double>> {
 static double call(int n,int ld,const std::complex<double>* a,double norm) {
  double r=0;int info=0;std::vector<std::complex<double>> w(2*n);std::vector<double> rw(n);
  container::lapackConnector::pocon('U',n,a,ld,norm,r,w.data(),rw.data(),info);
  if(info)throw std::runtime_error("ZPOCON failed");return r;
 }
};
template<> struct Pocon<double> {
 static double call(int n,int ld,const double* a,double norm) {
  double r=0;int info=0;std::vector<double> w(3*n);std::vector<int> iw(n);
  container::lapackConnector::pocon('U',n,a,ld,norm,r,w.data(),iw.data(),info);
  if(info)throw std::runtime_error("DPOCON failed");return r;
 }
};
template<class T,class Real>
Real condition(int n,int ld,const T* original_s,const T* factor) {
 std::vector<double> rows(n,0.0);
 for(int j=0;j<n;++j)for(int i=0;i<=j;++i){
  const double x=std::abs(original_s[i+size_t(j)*ld]);
  if(!std::isfinite(x)) throw std::runtime_error("nonfinite overlap");
  rows[i]+=x;if(i!=j)rows[j]+=x;
 }
 const double norm=*std::max_element(rows.begin(),rows.end());
 if(!(norm>0) || norm>std::numeric_limits<Real>::max()) throw std::runtime_error("invalid overlap norm");
 const Real r=Pocon<T>::call(n,ld,factor,static_cast<Real>(norm));
 if(!std::isfinite(r) || r<0)throw std::runtime_error("invalid overlap condition estimate");
 return r;
}
}
