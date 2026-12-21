#include "diago_dav_subspace.h"

#include <type_traits>

#include "diago_iter_assist.h"

#include "source_base/module_device/device.h"
#include "source_base/timer.h"
#include "source_base/tool_quit.h"
#include "source_base/kernels/math_kernel_op.h"
#include "source_base/kernels/dsp/dsp_connector.h"
// #include "source_base/module_container/ATen/kernels/lapack.h"

#include <ATen/kernels/lapack.h>

#include "source_hsolver/kernels/hegvd_op.h"
#include "source_hsolver/kernels/certified_full_rank.hpp"
#include "source_hsolver/kernels/accurate_whitener.hpp"
#include "source_hsolver/kernels/incremental_whitener.hpp"
#include "source_hsolver/kernels/overlap_condition.hpp"
#include "source_hsolver/diag_hs_para.h"
#include "source_hsolver/kernels/bpcg_kernel_op.h" // normalize_op, precondition_op, apply_eigenvalues_op

#include <vector>

#ifdef __MPI
#include <mpi.h>
#include "source_base/parallel_comm.h"
#endif

using namespace hsolver;

template <typename T, typename Device>
Diago_DavSubspace<T, Device>::Diago_DavSubspace(const std::vector<Real>& precondition_in,
                                                const int& nband_in,
                                                const int& nbasis_in,
                                                const int& david_ndim_in,
                                                const double& diag_thr_in,
                                                const int& diag_nmax_in,
                                                const diag_comm_info& diag_comm_in,
                                                const int diag_subspace_in,
                                                const int diago_subspace_bs_in)
    : precondition(precondition_in), n_band(nband_in), dim(nbasis_in), nbase_x(nband_in * david_ndim_in),
      diag_thr(diag_thr_in), iter_nmax(diag_nmax_in), diag_comm(diag_comm_in),
        diag_subspace(diag_subspace_in), diago_subspace_bs(diago_subspace_bs_in)
{
    this->device = base_device::get_device_type(this->ctx);

    this->one = &one_;
    this->zero = &zero_;
    this->neg_one = &neg_one_;

    assert(david_ndim_in > 1);
    assert(david_ndim_in * nband_in < nbasis_in * this->diag_comm.nproc);
    assert(diag_subspace >= 0 && diag_subspace < 3);

    // TODO: Added memory usage statistics

    //<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<
    resmem_complex_op()(this->psi_in_iter, this->nbase_x * this->dim, "DAV::psi_in_iter");
    setmem_complex_op()(this->psi_in_iter, 0, this->nbase_x * this->dim);

    // the product of H and psi in the reduced psi set
    resmem_complex_op()(this->hpsi, this->nbase_x * this->dim, "DAV::hpsi");
    setmem_complex_op()(this->hpsi, 0, this->nbase_x * this->dim);

    // the product of S and psi in the reduced psi set
    resmem_complex_op()(this->spsi, this->nbase_x * this->dim, "DAV::spsi");
    setmem_complex_op()(this->spsi, 0, this->nbase_x * this->dim);

    // Hamiltonian on the reduced psi set
    resmem_complex_op()(this->hcc, this->nbase_x * this->nbase_x, "DAV::hcc");
    setmem_complex_op()(this->hcc, 0, this->nbase_x * this->nbase_x);

    // Overlap on the reduced psi set
    resmem_complex_op()(this->scc, this->nbase_x * this->nbase_x, "DAV::scc");
    setmem_complex_op()(this->scc, 0, this->nbase_x * this->nbase_x);

    // Eigenvectors
    resmem_complex_op()(this->vcc, this->nbase_x * this->nbase_x, "DAV::vcc");
    setmem_complex_op()(this->vcc, 0, this->nbase_x * this->nbase_x);
    //<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<

#if defined(__CUDA) || defined(__ROCM)
    if (this->device == base_device::GpuDevice)
    {
        resmem_real_op()(this->d_precondition, nbasis_in);
        syncmem_var_h2d_op()(this->d_precondition, this->precondition.data(), nbasis_in);
        resmem_complex_op()(this->d_scc, this->nbase_x * this->nbase_x);
        resmem_real_op()(this->d_eigenvalue, this->nbase_x);
    }
#endif
}

template <typename T, typename Device>
Diago_DavSubspace<T, Device>::~Diago_DavSubspace()
{
    delmem_complex_op()(this->psi_in_iter);

    delmem_complex_op()(this->hpsi);
    delmem_complex_op()(this->spsi);
    delmem_complex_op()(this->hcc);
    delmem_complex_op()(this->scc);
    delmem_complex_op()(this->vcc);

#if defined(__CUDA) || defined(__ROCM)
    if (this->device == base_device::GpuDevice)
    {
        delmem_real_op()(this->d_precondition);
        delmem_complex_op()(this->d_scc);
        delmem_real_op()(this->d_eigenvalue);
        delmem_complex_h_op()(this->hcc_h);
        delmem_complex_h_op()(this->scc_h);
    }
#endif
}

template <typename T, typename Device>
int Diago_DavSubspace<T, Device>::diag_once(const HPsiFunc& hpsi_func,
                                            const HPsiFunc& spsi_func,
                                            T* psi_in,
                                            const int psi_in_dmax,
                                            Real* eigenvalue_in_hsolver,
                                            const std::vector<double>& ethr_band)
{
    ModuleBase::timer::start("Diago_DavSubspace", "diag_once");
    this->active_hpsi = &hpsi_func;
    this->active_spsi = &spsi_func;

    // the eigenvalues in dav iter
    std::vector<Real> eigenvalue_iter(this->nbase_x, 0.0);

    // convflag[m] = true if the m th band is convergent
    std::vector<bool> convflag(this->n_band, false);

    // unconv[m] store the number of the m th unconvergent band
    std::vector<int> unconv(this->n_band);

    // the dimension of the reduced psi set
    int nbase = 0;

    // the number of the unconvergent bands
    this->notconv = this->n_band;

    ModuleBase::timer::start("Diago_DavSubspace", "first");

    syncmem_complex_2d_op()(this->psi_in_iter, this->dim, psi_in, psi_in_dmax, this->dim, this->n_band);
    for (int m = 0; m < this->n_band; m++)
    {
        unconv[m] = m;
    }

    // compute h*psi_in_iter
    // NOTE: bands after the first n_band should yield zero
    // hpsi[:, 0:nbase_x] = H * psi_in_iter[:, 0:nbase_x]
    hpsi_func(this->psi_in_iter, this->hpsi, this->dim, this->notconv);

    // compute s*psi_in_iter
    // spsi[:, 0:nbase_x] = S * psi_in_iter[:, 0:nbase_x]
    spsi_func(this->psi_in_iter, this->spsi, this->dim, this->notconv);

    this->cal_elem(this->dim, nbase, this->notconv, this->psi_in_iter, this->spsi, this->hpsi, this->hcc, this->scc);

    this->diag_zhegvx(nbase, this->notconv, this->hcc, this->scc, this->nbase_x, &eigenvalue_iter, this->vcc);

    for (size_t m = 0; m < this->n_band; m++)
    {
        eigenvalue_in_hsolver[m] = eigenvalue_iter[m];
    }

    ModuleBase::timer::end("Diago_DavSubspace", "first");

    int dav_iter = 0;

    do
    {
        dav_iter++;

        this->cal_grad(hpsi_func,
                       spsi_func,
                       this->dim,
                       nbase,
                       this->notconv,
                       this->psi_in_iter,
                       this->hpsi,
                       this->spsi,
                       this->vcc,
                       unconv.data(),
                       &eigenvalue_iter);

        this->cal_elem(this->dim,
                       nbase,
                       this->notconv,
                       this->psi_in_iter,
                       this->spsi,
                       this->hpsi,
                       this->hcc,
                       this->scc);

        this->diag_zhegvx(nbase, this->n_band, this->hcc, this->scc, this->nbase_x, &eigenvalue_iter, this->vcc);

        // check convergence and update eigenvalues
        ModuleBase::timer::start("Diago_DavSubspace", "check_update");

        this->notconv = 0;
        for (int m = 0; m < this->n_band; m++)
        {
            convflag[m] = (std::abs(eigenvalue_iter[m] - eigenvalue_in_hsolver[m]) < ethr_band[m]);

            if (!convflag[m])
            {
                unconv[this->notconv] = m;
                this->notconv++;
            }

            eigenvalue_in_hsolver[m] = eigenvalue_iter[m];
        }

        ModuleBase::timer::end("Diago_DavSubspace", "check_update");

        if ((this->notconv == 0) || (nbase + this->notconv + 1 > this->nbase_x) || (dav_iter == this->iter_nmax))
        {
            ModuleBase::timer::start("Diago_DavSubspace", "last");

            // updata eigenvectors of Hamiltonian
            setmem_complex_op()(psi_in, 0, n_band * psi_in_dmax);

#ifdef __DSP
            ModuleBase::gemm_op_mt<T, Device>() // In order to not coding another whole template, using this method to
                                                // minimize the code change.
#else
            ModuleBase::gemm_op<T, Device>()
#endif
                ('N',
                 'N',
                 this->dim,
                 this->n_band,
                 nbase,
                 this->one,
                 this->psi_in_iter,
                 this->dim,
                 this->vcc,
                 this->nbase_x,
                 this->zero,
                 psi_in,
                 psi_in_dmax);

            if (!this->notconv || (dav_iter == this->iter_nmax))
            {
                // overall convergence or last iteration: exit the iteration

                ModuleBase::timer::end("Diago_DavSubspace", "last");
                break;
            }
            else
            {
                // if the dimension of the reduced basis set is becoming too large,
                // then replace the first N (=nband) basis vectors with the current
                // estimate of the eigenvectors and set the basis dimension to N;

                // update this->psi_in_iter according to psi_in
                syncmem_complex_2d_op()(this->psi_in_iter, this->dim, psi_in, psi_in_dmax, this->dim, this->n_band);

                std::vector<bool> was_unconverged(this->n_band, false);
                for (int i = 0; i < this->notconv; ++i)
                    was_unconverged[unconv[i]] = true;
                std::vector<Real> before_restart(eigenvalue_in_hsolver,
                                                 eigenvalue_in_hsolver + this->n_band);
                this->refresh(this->dim,
                              this->n_band,
                              nbase,
                              eigenvalue_in_hsolver,
                              this->psi_in_iter,
                              this->hpsi,
                              this->spsi,
                              this->hcc,
                              this->scc,
                              this->vcc);

                // Retain unconverged states and re-open any previously
                // converged state whose Ritz value changed at restart.
                this->notconv = 0;
                for (int band = 0; band < this->n_band; ++band)
                {
                    const bool changed = std::abs(eigenvalue_in_hsolver[band] - before_restart[band])
                                         >= ethr_band[band];
                    eigenvalue_iter[band] = eigenvalue_in_hsolver[band];
                    if (was_unconverged[band] || changed)
                        unconv[this->notconv++] = band;
                }
                ModuleBase::timer::end("Diago_DavSubspace", "last");
            }
        }

    } while (true);

    ModuleBase::timer::end("Diago_DavSubspace", "diag_once");

    return dav_iter;
}

template <typename T, typename Device>
void Diago_DavSubspace<T, Device>::cal_grad(const HPsiFunc& hpsi_func,
                                             const HPsiFunc& spsi_func,
                                             const int& dim,
                                             const int& nbase,
                                             const int& notconv_ref,
                                             T* psi_iter,
                                             T* hpsi,
                                             T* spsi,
                                             T* vcc,
                                             const int* unconv,
                                             std::vector<Real>* eigenvalue_iter)
{
    // Local copy: notconv_ref is a reference to this->notconv which may be
    // modified to 0 inside this function (all_zero path). We need the original
    // value for the remainder of the function.
    const int notconv = notconv_ref;
    ModuleBase::timer::start("Diago_DavSubspace", "cal_grad");

    for (size_t i = 0; i < notconv; i++)
    {
        if (unconv[i] != i)
        {
            syncmem_complex_op()(vcc + i * this->nbase_x, vcc + unconv[i] * this->nbase_x, nbase);
            (*eigenvalue_iter)[i] = (*eigenvalue_iter)[unconv[i]];
        }
    }

    if (notconv > 1){

#ifdef __DSP
    ModuleBase::gemm_op_mt<T, Device>()
#else
    ModuleBase::gemm_op<T, Device>()
#endif
                        ('N',
                         'N',
                         this->dim,
                         notconv,
                         nbase,
                         this->one,
                         hpsi,
                         this->dim,
                         vcc,
                         this->nbase_x,
                         this->zero,
                         psi_iter + (nbase) * this->dim,
                         this->dim);
    } else
    {

#ifdef __DSP
    ModuleBase::gemv_op_mt<T, Device>()
#else
    ModuleBase::gemv_op<T, Device>()
#endif
                        ('N',
                         this->dim,     // m: row of A
                         nbase,         // n: col of A
                         this->one,     // alpha
                         hpsi,          // A dim * nbase
                         this->dim,     // LDA: if(N) max(1,m)
                         vcc,           // X nbase
                         1,             // incx
                         this->zero,    // beta
                         psi_iter + (nbase) * this->dim,  // Y dim
                         1              // incy
                        );
    }


    // Eigenvalues operation section
    Real* e_temp_hd = eigenvalue_iter->data();
    if (this->device == base_device::GpuDevice)
    {
        syncmem_var_h2d_op()(this->d_eigenvalue, eigenvalue_iter->data(), this->nbase_x);
        e_temp_hd = this->d_eigenvalue;
    }

    // vcc = - vcc * eigenvalue
    ModuleBase::matrix_mul_vector_op<T, Device>()(nbase, notconv, vcc, this->nbase_x, e_temp_hd, -1.0, vcc, this->nbase_x);

    if (notconv > 1){

#ifdef __DSP
    ModuleBase::gemm_op_mt<T, Device>()
#else
    ModuleBase::gemm_op<T, Device>()
#endif
        ('N',
         'N',
         this->dim,
         notconv,
         nbase,
         this->one,
         spsi,
         this->dim,
         vcc,
         this->nbase_x,
         this->one,
         psi_iter + nbase * this->dim,
         this->dim);
    } else
    {
#ifdef __DSP
    ModuleBase::gemv_op_mt<T, Device>()
#else
    ModuleBase::gemv_op<T, Device>()
#endif
        ('N',
         this->dim,     // m: row of A
         nbase,         // n: col of A
         this->one,     // alpha
         spsi,          // A dim * nbase
         this->dim,     // LDA: if(N) max(1,m)
         vcc,           // X nbase
         1,             // incx
         this->one,    // beta
         psi_iter + nbase * this->dim,  // Y dim
         1              // incy
        );
    }

    // Precondition section
#if defined(__CUDA) || defined(__ROCM)
    if (this->device == base_device::GpuDevice)
    {
        precondition_op<T, Device>()(this->dim,
                                    psi_iter,
                                    nbase,
                                    notconv,
                                    d_precondition,
                                    this->d_eigenvalue);
    }
    else
#endif
    {
        precondition_op<T, Device>()(this->dim,
                                    psi_iter,
                                    nbase,
                                    notconv,
                                    this->precondition.data(),
                                    (*eigenvalue_iter).data());
    }

    // Normalize section
#if defined(__CUDA) || defined(__ROCM)
    if (this->device == base_device::GpuDevice)
    {
        Real* psi_norm = nullptr;
        resmem_real_op()(psi_norm, notconv);
        setmem_real_op()(psi_norm, 0.0, notconv);

        normalize_op<T, Device>()(this->dim,
                                psi_iter,
                                nbase,
                                notconv,
                                psi_norm);

        // Check for zero norms (GPU path: copy norms from device to host)
        Real* psi_norm_host = nullptr;
        resmem_real_h_op()(psi_norm_host, notconv);
        syncmem_var_d2h_op()(psi_norm_host, psi_norm, notconv);
        for (int i = 0; i < notconv; i++)
        {
            if (psi_norm_host[i] <= 1.0e-12)
            {
                std::cout << "Diago_DavSubspace::cal_grad: norm of new direction for band " << i
                          << " is too small, treating as converged." << std::endl;
            }
        }
        {
            bool all_zero = true;
            for (int i = 0; i < notconv; i++)
            {
                if (psi_norm_host[i] > 1.0e-12)
                {
                    all_zero = false;
                    break;
                }
            }
            if (all_zero && notconv > 0)
            {
                this->notconv = 0;
            }
        }
        delmem_real_h_op()(psi_norm_host);
        delmem_real_op()(psi_norm);
    }
    else
#endif
    {
        Real* psi_norm = nullptr;
        resmem_real_h_op()(psi_norm, notconv);
        setmem_real_h_op()(psi_norm, 0.0, notconv);

        normalize_op<T, Device>()(this->dim,
                                psi_iter,
                                nbase,
                                notconv,
                                psi_norm);

        // Check for zero norms (CPU path)
        for (int i = 0; i < notconv; i++)
        {
            if (psi_norm[i] <= 1.0e-12)
            {
                std::cout << "Diago_DavSubspace::cal_grad: norm of new direction for band " << i
                          << " is too small, treating as converged." << std::endl;
            }
        }
        {
            bool all_zero = true;
            for (int i = 0; i < notconv; i++)
            {
                if (psi_norm[i] > 1.0e-12)
                {
                    all_zero = false;
                    break;
                }
            }
            if (all_zero && notconv > 0)
            {
                this->notconv = 0;
            }
        }
        delmem_real_h_op()(psi_norm);
    }

    // update hpsi[:, nbase:nbase+notconv]
    // hpsi[:, nbase:nbase+notconv] = H * psi_iter[:, nbase:nbase+notconv]
    hpsi_func(psi_iter + nbase * dim, hpsi + nbase * this->dim, this->dim, notconv);
    spsi_func(psi_iter + nbase * dim, spsi + nbase * this->dim, this->dim, notconv);

    ModuleBase::timer::end("Diago_DavSubspace", "cal_grad");
    return;
}

template <typename T, typename Device>
void Diago_DavSubspace<T, Device>::cal_elem(const int& dim,
                                            int& nbase,
                                            const int& notconv,
                                            const T* psi_iter,
                                            const T* spsi,
                                            const T* hpsi,
                                            T* hcc,
                                            T* scc)
{
    ModuleBase::timer::start("Diago_DavSubspace", "cal_elem");

    if (notconv > 1){
#ifdef __DSP
    ModuleBase::gemm_op_mt<T, Device>()
#else
    ModuleBase::gemm_op<T, Device>()
#endif
        ('C',
         'N',
         nbase + notconv,
         notconv,
         this->dim,
         this->one,
         psi_iter,
         this->dim,
         &hpsi[nbase * this->dim],
         this->dim,
         this->zero,
         &hcc[nbase * this->nbase_x],
         this->nbase_x);

#ifdef __DSP
    ModuleBase::gemm_op_mt<T, Device>()
#else
    ModuleBase::gemm_op<T, Device>()
#endif
        ('C',
         'N',
         nbase + notconv,
         notconv,
         this->dim,
         this->one,
         psi_iter,
         this->dim,
         spsi + nbase * this->dim,
         this->dim,
         this->zero,
         &scc[nbase * this->nbase_x],
         this->nbase_x);

        } else {

#ifdef __DSP
    ModuleBase::gemv_op_mt<T, Device>()
#else
    ModuleBase::gemv_op<T, Device>()
#endif
        ('C',
         this->dim,                 // m: row of A
         nbase + notconv,          // n: col of A
         this->one,                // alpha
         psi_iter,                 // A dim * nbase
         this->dim,                // LDA: if(N) max(1,m)
         &hpsi[nbase * this->dim], // X nbase
         1,                        // incx
         this->zero,               // beta
         &hcc[nbase * this->nbase_x], // Y dim
         1                         // incy
        );
#ifdef __DSP
    ModuleBase::gemv_op_mt<T, Device>()
#else
    ModuleBase::gemv_op<T, Device>()
#endif
        ('C',
         this->dim,                 // m: row of A
         nbase + notconv,          // n: col of A
         this->one,                // alpha
         psi_iter,                 // A dim * nbase
         this->dim,                // LDA: if(N) max(1,m)
         spsi + nbase * this->dim, // X nbase
         1,                        // incx
         this->zero,               // beta
         &scc[nbase * this->nbase_x], // Y dim
         1                         // incy
        );

        }


#ifdef __MPI
    if (this->diag_comm.nproc > 1)
    {
#ifdef __DSP
        // Only on dsp hardware need an extra space to reduce data
        mtfunc::dsp_dav_subspace_reduce(hcc, scc, nbase, this->nbase_x, this->notconv, this->diag_comm.comm);
#else
        assert(this->diag_comm.comm == POOL_WORLD);
        // For GPU, need to copy to CPU before MPI reduction
        if constexpr (std::is_same<Device, base_device::DEVICE_GPU>::value)
        {
            // Allocate CPU buffers if needed
            if (this->hcc_h == nullptr)
            {
                resmem_complex_h_op()(this->hcc_h, this->nbase_x * this->nbase_x, "DAV::hcc_h");
                resmem_complex_h_op()(this->scc_h, this->nbase_x * this->nbase_x, "DAV::scc_h");
            }
            // Copy from GPU to CPU
            syncmem_d2h_op()(this->hcc_h, hcc + nbase * this->nbase_x, notconv * this->nbase_x);
            syncmem_d2h_op()(this->scc_h, scc + nbase * this->nbase_x, notconv * this->nbase_x);
            // Reduce on CPU
            Parallel_Reduce::reduce_pool(this->hcc_h, notconv * this->nbase_x);
            Parallel_Reduce::reduce_pool(this->scc_h, notconv * this->nbase_x);
            // Copy back to GPU
            syncmem_h2d_op()(hcc + nbase * this->nbase_x, this->hcc_h, notconv * this->nbase_x);
            syncmem_h2d_op()(scc + nbase * this->nbase_x, this->scc_h, notconv * this->nbase_x);
        }
        else
        {
            Parallel_Reduce::reduce_pool(hcc + nbase * this->nbase_x, notconv * this->nbase_x);
            Parallel_Reduce::reduce_pool(scc + nbase * this->nbase_x, notconv * this->nbase_x);
        }
#endif
    }
#endif

    const size_t last_nbase = nbase; // init: last_nbase = 0
    nbase = nbase + notconv;

    ModuleBase::timer::end("Diago_DavSubspace", "cal_elem");
    return;
}

template <typename T, typename Device>
void Diago_DavSubspace<T, Device>::diag_zhegvx(const int& nbase,
                                               const int& nband,
                                               T* hcc,
                                               T* scc,
                                               const int& nbase_x,
                                               std::vector<Real>* eigenvalue_iter,
                                               T* vcc)
{
    ModuleBase::timer::start("Diago_DavSubspace", "diag_zhegvx");
    assert(nbase_x >= std::max(1, nbase));

    bool accurate_projection_handled = false;
#if defined(__CUDA) || defined(__ROCM)
    if constexpr (std::is_same<T, std::complex<float>>::value &&
                  std::is_same<Device, base_device::DEVICE_GPU>::value)
    {
        using D=std::complex<double>;
        const size_t projected=static_cast<size_t>(nbase_x)*nbase;
        const size_t columns=static_cast<size_t>(this->dim)*nbase;
        int need_accurate=0;
        if(this->diag_comm.rank==0)
        {
            try
            {
                std::vector<T> original(projected), factor;
                syncmem_d2h_op()(original.data(),scc,projected);
                factor=original;
                int info=0;
                container::lapackConnector::potrf('U',nbase,factor.data(),nbase_x,info);
                if(info<0) throw std::runtime_error("overlap Cholesky input invalid");
                if(info>0) need_accurate=1;
                else
                {
                    const Real tol=Real(8)*std::numeric_limits<Real>::epsilon();
                    if(davidson_rank::condition<T,Real>(nbase,nbase_x,original.data(),factor.data())<=tol)
                        need_accurate=1;
                    for(int j=0;j<nbase;++j)
                    {
                        const size_t k=j+size_t(j)*nbase_x;
                        const Real pivot=std::abs(factor[k]), scale=std::abs(original[k]);
                        if(!std::isfinite(pivot) || !std::isfinite(scale) || scale<=0 || pivot*pivot<=tol*scale)
                            need_accurate=1;
                    }
                }
            }
            catch(const std::exception& e)
            {
                std::cerr << "Davidson overlap probe failed: " << e.what() << std::endl;
                need_accurate=-1;
            }
        }
#ifdef __MPI
        if(this->diag_comm.nproc>1) MPI_Bcast(&need_accurate,1,MPI_INT,0,this->diag_comm.comm);
#endif
        if(need_accurate<0) throw std::runtime_error("Davidson overlap probe failed");
        if(need_accurate>0)
        {
            struct DeviceBuffers
            {
                D *basis=nullptr,*action=nullptr,*h=nullptr,*s=nullptr,*x=nullptr;
                ~DeviceBuffers() {
                    if(basis) base_device::memory::delete_memory_op<D,Device>()(basis);
                    if(action) base_device::memory::delete_memory_op<D,Device>()(action);
                    if(h) base_device::memory::delete_memory_op<D,Device>()(h);
                    if(s) base_device::memory::delete_memory_op<D,Device>()(s);
                    if(x) base_device::memory::delete_memory_op<D,Device>()(x);
                }
            } buf;
            base_device::memory::resize_memory_op<D,Device>()(buf.basis,columns);
            base_device::memory::resize_memory_op<D,Device>()(buf.action,columns);
            base_device::memory::resize_memory_op<D,Device>()(buf.h,projected);
            base_device::memory::resize_memory_op<D,Device>()(buf.s,projected);
            base_device::memory::set_memory_op<D,Device>()(buf.h,0,projected);
            base_device::memory::set_memory_op<D,Device>()(buf.s,0,projected);
            std::vector<D> h64(projected),s64(projected);
            const D one(1,0),zero(0,0);
            auto project=[&](bool want_h, bool want_s, bool recast_basis) {
                if(recast_basis)
                    base_device::memory::cast_memory_op<D,T,Device,Device>()(buf.basis,this->psi_in_iter,columns);
                if(want_h) {
                    base_device::memory::cast_memory_op<D,T,Device,Device>()(buf.action,this->hpsi,columns);
                    ModuleBase::gemm_op<D,Device>()('C','N',nbase,nbase,this->dim,&one,
                                                   buf.basis,this->dim,buf.action,this->dim,&zero,buf.h,nbase_x);
                    base_device::memory::synchronize_memory_op<D,base_device::DEVICE_CPU,Device>()(h64.data(),buf.h,projected);
#ifdef __MPI
                    if(this->diag_comm.nproc>1)
                    {
                        assert(this->diag_comm.comm==POOL_WORLD);
                        Parallel_Reduce::reduce_pool(h64.data(),static_cast<int>(projected));
                    }
#endif
                }
                if(want_s) {
                    base_device::memory::cast_memory_op<D,T,Device,Device>()(buf.action,this->spsi,columns);
                    ModuleBase::gemm_op<D,Device>()('C','N',nbase,nbase,this->dim,&one,
                                                   buf.basis,this->dim,buf.action,this->dim,&zero,buf.s,nbase_x);
                    base_device::memory::synchronize_memory_op<D,base_device::DEVICE_CPU,Device>()(s64.data(),buf.s,projected);
#ifdef __MPI
                    if(this->diag_comm.nproc>1)
                    {
                        assert(this->diag_comm.comm==POOL_WORLD);
                        Parallel_Reduce::reduce_pool(s64.data(),static_cast<int>(projected));
                    }
#endif
                }
            };
            auto hermitize_projected=[&](std::vector<D>& a) {
                for(int j=0;j<nbase;++j) {
                    a[j+size_t(j)*nbase_x]=D(a[j+size_t(j)*nbase_x].real(),0);
                    for(int i=0;i<j;++i) {
                        D z=(a[i+size_t(j)*nbase_x]+std::conj(a[j+size_t(i)*nbase_x]))*.5;
                        a[i+size_t(j)*nbase_x]=z; a[j+size_t(i)*nbase_x]=std::conj(z);
                    }
                }
            };
            // Preserve the pre-transform H/S block. If whitening changes only
            // appended vectors, their projected tails can be refreshed alone.
            project(true,true,true);
            std::vector<D> transform;
            int whiten=0;
            int incremental=0;
            const int stable_old=nbase-this->notconv;
            if(this->diag_comm.rank==0)
            {
                try {
                    hermitize_projected(s64);
                    // Repair only the new block when the existing physical
                    // basis remains resolvable; use full whitening as fallback.
                    if(stable_old>0 && stable_old<nbase && stable_old+this->notconv==nbase &&
                       davidson_rank::make_incremental_whitener(nbase,nbase_x,stable_old,s64.data(),transform)) {
                        whiten=1;
                        incremental=1;
                    } else {
                        transform.clear();
                        whiten=davidson_rank::make_accurate_whitener(nbase,nbase_x,s64.data(),transform) ? 1 : 0;
                    }
                } catch(const std::exception& e) {
                    std::cerr << "Davidson whitening failed: " << e.what() << std::endl; whiten=-1;
                }
            }
#ifdef __MPI
            if(this->diag_comm.nproc>1) {
                MPI_Bcast(&whiten,1,MPI_INT,0,this->diag_comm.comm);
                MPI_Bcast(&incremental,1,MPI_INT,0,this->diag_comm.comm);
            }
#endif
            if(whiten<0) throw std::runtime_error("Davidson overlap cannot be whitened safely");
            if(whiten>0)
            {
                const int first=incremental ? stable_old : 0;
                const int changed=nbase-first;
                const size_t transform_size=size_t(nbase)*changed;
                const size_t changed_columns=size_t(this->dim)*changed;
                if(this->diag_comm.rank!=0) transform.resize(transform_size);
#ifdef __MPI
                if(this->diag_comm.nproc>1)
                    MPI_Bcast(transform.data(),static_cast<int>(transform_size),Parallel_Reduce::MPI_Type<D>::value,0,this->diag_comm.comm);
#endif
                base_device::memory::resize_memory_op<D,Device>()(buf.x,transform_size);
                base_device::memory::synchronize_memory_op<D,Device,base_device::DEVICE_CPU>()(buf.x,transform.data(),transform_size);
                ModuleBase::gemm_op<D,Device>()('N','N',this->dim,changed,nbase,&one,
                                               buf.basis,this->dim,buf.x,nbase,&zero,buf.action,this->dim);
                base_device::memory::cast_memory_op<T,D,Device,Device>()(this->psi_in_iter+size_t(first)*this->dim,buf.action,changed_columns);
                if(!this->active_hpsi || !this->active_spsi) throw std::runtime_error("missing H/S operator callbacks");
                (*this->active_hpsi)(this->psi_in_iter+size_t(first)*this->dim,this->hpsi+size_t(first)*this->dim,this->dim,changed);
                (*this->active_spsi)(this->psi_in_iter+size_t(first)*this->dim,this->spsi+size_t(first)*this->dim,this->dim,changed);
                if(incremental) {
                    base_device::memory::cast_memory_op<D,T,Device,Device>()(
                        buf.basis+size_t(first)*this->dim,
                        this->psi_in_iter+size_t(first)*this->dim,changed_columns);
                    const size_t tail_size=size_t(nbase)*changed;
                    std::vector<D> tail_h(tail_size),tail_s(tail_size);
                    base_device::memory::resize_memory_op<D,Device>()(buf.x,tail_size);
                    base_device::memory::cast_memory_op<D,T,Device,Device>()(
                        buf.action+size_t(first)*this->dim,
                        this->hpsi+size_t(first)*this->dim,changed_columns);
                    ModuleBase::gemm_op<D,Device>()('C','N',nbase,changed,this->dim,&one,
                                                   buf.basis,this->dim,
                                                   buf.action+size_t(first)*this->dim,this->dim,
                                                   &zero,buf.x,nbase);
                    base_device::memory::synchronize_memory_op<D,base_device::DEVICE_CPU,Device>()(
                        tail_h.data(),buf.x,tail_size);
                    base_device::memory::cast_memory_op<D,T,Device,Device>()(
                        buf.action+size_t(first)*this->dim,
                        this->spsi+size_t(first)*this->dim,changed_columns);
                    ModuleBase::gemm_op<D,Device>()('C','N',nbase,changed,this->dim,&one,
                                                   buf.basis,this->dim,
                                                   buf.action+size_t(first)*this->dim,this->dim,
                                                   &zero,buf.x,nbase);
                    base_device::memory::synchronize_memory_op<D,base_device::DEVICE_CPU,Device>()(
                        tail_s.data(),buf.x,tail_size);
#ifdef __MPI
                    if(this->diag_comm.nproc>1) {
                        assert(this->diag_comm.comm==POOL_WORLD);
                        Parallel_Reduce::reduce_pool(tail_h.data(),static_cast<int>(tail_size));
                        Parallel_Reduce::reduce_pool(tail_s.data(),static_cast<int>(tail_size));
                    }
#endif
                    for(int j=0;j<changed;++j) {
                        const int col=first+j;
                        for(int i=0;i<nbase;++i) {
                            const D hv=tail_h[i+size_t(j)*nbase];
                            const D sv=tail_s[i+size_t(j)*nbase];
                            h64[i+size_t(col)*nbase_x]=hv;
                            h64[col+size_t(i)*nbase_x]=std::conj(hv);
                            s64[i+size_t(col)*nbase_x]=sv;
                            s64[col+size_t(i)*nbase_x]=std::conj(sv);
                        }
                    }
                    hermitize_projected(h64);
                    hermitize_projected(s64);
                } else {
                    project(true,true,true);
                }
                // Refresh the float caches from the globally reduced, accurate
                // matrices; avoid repeating both float GEMMs and MPI reductions.
                base_device::memory::synchronize_memory_op<D,Device,base_device::DEVICE_CPU>()(buf.h,h64.data(),projected);
                base_device::memory::synchronize_memory_op<D,Device,base_device::DEVICE_CPU>()(buf.s,s64.data(),projected);
                base_device::memory::cast_memory_op<T,D,Device,Device>()(this->hcc,buf.h,projected);
                base_device::memory::cast_memory_op<T,D,Device,Device>()(this->scc,buf.s,projected);
                if(this->diag_comm.rank==0) {
                    static unsigned long count=0; ++count;
                    if(count<=5 || count%100==0)
                        std::cerr << "Davidson full-rank basis whitening: n=" << nbase << " events=" << count << std::endl;
                }
            }
            // H/S were projected before the whitening decision.
            int solve_error=0;
            if(this->diag_comm.rank==0)
            {
                try {
                    hermitize_projected(h64); hermitize_projected(s64);
                    std::vector<D> verify;
                    if(whiten>0 && davidson_rank::make_accurate_whitener(nbase,nbase_x,s64.data(),verify))
                        throw std::runtime_error("whitened basis remains ill-conditioned");
                    std::vector<T> vectors(projected,T(0));
                    davidson_rank::certified_full_rank(nbase,nbase_x,nband,h64.data(),s64.data(),
                                                        (*eigenvalue_iter).data(),vectors.data());
                    syncmem_h2d_op()(this->vcc,vectors.data(),projected);
                } catch(const std::exception& e) {
                    std::cerr << "Accurate Davidson projection failed: " << e.what() << std::endl; solve_error=1;
                }
            }
#ifdef __MPI
            if(this->diag_comm.nproc>1) MPI_Bcast(&solve_error,1,MPI_INT,0,this->diag_comm.comm);
#endif
            if(solve_error) throw std::runtime_error("accurate Davidson projection failed on pool root");
            accurate_projection_handled=true;
        }
    }
#endif

    if (!accurate_projection_handled && this->device == base_device::GpuDevice)
    {
#if defined(__CUDA) || defined(__ROCM)
        if (this->diag_comm.rank == 0)
        {
            // Copy hcc and scc from GPU to CPU for robust eigensolving
            std::vector<T> hcc_h(nbase * this->nbase_x, *this->zero);
            std::vector<T> scc_h(nbase * this->nbase_x, *this->zero);
            syncmem_d2h_op()(hcc_h.data(), this->hcc, nbase * this->nbase_x);
            syncmem_d2h_op()(scc_h.data(), scc, nbase * this->nbase_x);

            // Solve on CPU using hegvx (more robust than hegvd for ill-conditioned overlap)
            std::vector<T> vcc_h(nbase * this->nbase_x, *this->zero);
            hegvx_op<T, base_device::DEVICE_CPU>()(this->cpu_ctx,
                                                    nbase,
                                                    this->nbase_x,
                                                    hcc_h.data(),
                                                    scc_h.data(),
                                                    nband,
                                                    (*eigenvalue_iter).data(),
                                                    vcc_h.data());
            // Copy eigenvectors back to GPU
            syncmem_h2d_op()(this->vcc, vcc_h.data(), nbase * this->nbase_x);
        }
#endif
    }
    else if (!accurate_projection_handled)
    {
        if (this->diag_subspace == 0)
        {
            if (this->diag_comm.rank == 0)
            {
                std::vector<std::vector<T>> h_diag(nbase, std::vector<T>(nbase, *this->zero));
                std::vector<std::vector<T>> s_diag(nbase, std::vector<T>(nbase, *this->zero));

                for (size_t i = 0; i < nbase; i++)
                {
                    for (size_t j = 0; j < nbase; j++)
                    {
                        h_diag[i][j] = hcc[i * this->nbase_x + j];
                        s_diag[i][j] = scc[i * this->nbase_x + j];
                    }
                }
                hegvx_op<T, Device>()(this->ctx,
                                      nbase,
                                      this->nbase_x,
                                      this->hcc,
                                      this->scc,
                                      nband,
                                      (*eigenvalue_iter).data(),
                                      this->vcc);
                // reset:
                for (size_t i = 0; i < nbase; i++)
                {
                    for (size_t j = 0; j < nbase; j++)
                    {
                        hcc[i * this->nbase_x + j] = h_diag[i][j];
                        scc[i * this->nbase_x + j] = s_diag[i][j];
                    }

                    for (size_t j = nbase; j < this->nbase_x; j++)
                    {
                        hcc[i * this->nbase_x + j] = *this->zero;
                        hcc[j * this->nbase_x + i] = *this->zero;
                        scc[i * this->nbase_x + j] = *this->zero;
                        scc[j * this->nbase_x + i] = *this->zero;
                    }
                }
            }
        }
        else
        {
#ifdef __MPI
            std::vector<T> h_diag;
            std::vector<T> s_diag;
            std::vector<T> vcc_tmp;
            if (this->diag_comm.rank == 0)
            {
                h_diag.resize(nbase * nbase, *this->zero);
                s_diag.resize(nbase * nbase, *this->zero);
                vcc_tmp.resize(nbase * nbase, *this->zero);
                for (size_t i = 0; i < nbase; i++)
                {
                    for (size_t j = 0; j < nbase; j++)
                    {
                        h_diag[i * nbase + j] = hcc[i * this->nbase_x + j];
                        s_diag[i * nbase + j] = scc[i * this->nbase_x + j];
                    }
                }
            }
            diago_hs_para(h_diag.data(),
                          s_diag.data(),
                          nbase,
                          nband,
                          (*eigenvalue_iter).data(),
                          vcc_tmp.data(),
                          this->diag_comm.comm,
                          this->diag_subspace,
                          this->diago_subspace_bs);
            if (this->diag_comm.rank == 0)
            {
                for (size_t i = 0; i < nband; i++)
                {
                    for (size_t j = 0; j < nbase; j++)
                    {
                        vcc[i * this->nbase_x + j] = vcc_tmp[i * nbase + j];
                    }
                }
            }
#else
            std::cout << "Error: parallel diagonalization is not supported in serial mode." << std::endl;
            exit(1);
#endif
        }
    }

#ifdef __MPI
    if (this->diag_comm.nproc > 1)
    {
        // vcc: nbase * nband
        if constexpr (std::is_same<Device, base_device::DEVICE_GPU>::value)
        {
            // Copy vcc from GPU to CPU for MPI broadcast
            T* vcc_h = nullptr;
            resmem_complex_h_op()(vcc_h, nband * this->nbase_x, "DAV::vcc_h");
            syncmem_d2h_op()(vcc_h, vcc, nband * this->nbase_x);
            for (int i = 0; i < nband; i++)
            {
                MPI_Bcast(&vcc_h[i * this->nbase_x], nbase, Parallel_Reduce::MPI_Type<T>::value, 0, this->diag_comm.comm);
            }
            syncmem_h2d_op()(vcc, vcc_h, nband * this->nbase_x);
            delmem_complex_h_op()(vcc_h);
        }
        else
        {
            for (int i = 0; i < nband; i++)
            {
                MPI_Bcast(&vcc[i * this->nbase_x], nbase, Parallel_Reduce::MPI_Type<T>::value, 0, this->diag_comm.comm);
            }
        }
        MPI_Bcast((*eigenvalue_iter).data(), nband, Parallel_Reduce::MPI_Type<Real>::value, 0, this->diag_comm.comm);
    }
#endif

    ModuleBase::timer::end("Diago_DavSubspace", "diag_zhegvx");
    return;
}

template <typename T, typename Device>
void Diago_DavSubspace<T, Device>::refresh(const int& dim,
                                           const int& nband,
                                           int& nbase,
                                           Real* eigenvalue_in_hsolver,
                                           //    const psi::Psi<T, Device>& psi,
                                           T* psi_iter,
                                           T* hpsi,
                                           T* spsi,
                                           T* hcc,
                                           T* scc,
                                           T* vcc)
{
    ModuleBase::timer::start("Diago_DavSubspace", "refresh");

#ifdef __DSP
    ModuleBase::gemm_op_mt<T, Device>()
#else
    ModuleBase::gemm_op<T, Device>()
#endif
                        ('N',
                         'N',
                         this->dim,
                         nband,
                         nbase,
                         this->one,
                         this->hpsi,
                         this->dim,
                         this->vcc,
                         this->nbase_x,
                         this->zero,
                         psi_iter + nband * this->dim,
                         this->dim);

    // update hpsi
    syncmem_complex_op()(hpsi, psi_iter + nband * this->dim, this->dim * nband);

#ifdef __DSP
    ModuleBase::gemm_op_mt<T, Device>()
#else
    ModuleBase::gemm_op<T, Device>()
#endif
        ('N',
         'N',
         this->dim,
         nband,
         nbase,
         this->one,
         this->spsi,
         this->dim,
         this->vcc,
         this->nbase_x,
         this->zero,
         psi_iter + nband * this->dim,
         this->dim);

    // update spsi
    syncmem_complex_op()(spsi, psi_iter + nband * this->dim, this->dim * nband);

    if constexpr (std::is_same<T, std::complex<float>>::value)
    {
        // In single precision, recompute both projected matrices from the actual
        // basis and cached H/S actions, then perform a rank-aware Rayleigh-Ritz solve.
        nbase = 0;
        this->cal_elem(dim, nbase, nband, psi_iter, spsi, hpsi, hcc, scc);
        std::vector<Real> restart_eigenvalue(this->nbase_x, 0.0);
        this->diag_zhegvx(nbase, nband, hcc, scc, this->nbase_x, &restart_eigenvalue, vcc);
        for (int band = 0; band < nband; ++band)
            eigenvalue_in_hsolver[band] = restart_eigenvalue[band];
    }
    else
    {
        nbase = nband;
        setmem_complex_2d_op()(hcc, this->nbase_x, 0, nbase, nbase);
        setmem_complex_2d_op()(scc, this->nbase_x, 0, nbase, nbase);
        setmem_complex_2d_op()(vcc, this->nbase_x, 0, nbase, nbase);
        if (this->device == base_device::GpuDevice)
        {
#if defined(__CUDA) || defined(__ROCM)
            syncmem_var_h2d_op()(this->d_eigenvalue, eigenvalue_in_hsolver, nband);
#endif
            refresh_hcc_scc_vcc_op<T, Device>()(nbase, hcc, scc, vcc, this->nbase_x, this->d_eigenvalue, this->one_);
        }
        else
        {
            for (int i = 0; i < nbase; i++)
            {
                hcc[i * this->nbase_x + i] = eigenvalue_in_hsolver[i];
                scc[i * this->nbase_x + i] = this->one[0];
                vcc[i * this->nbase_x + i] = this->one[0];
            }
        }
    }

    ModuleBase::timer::end("Diago_DavSubspace", "refresh");

    return;
}

template <typename T, typename Device>
int Diago_DavSubspace<T, Device>::diag(const HPsiFunc& hpsi_func,
                                       const HPsiFunc& spsi_func,
                                       T* psi_in,
                                       const int psi_in_dmax,
                                       Real* eigenvalue_in_hsolver,
                                       const std::vector<double>& ethr_band,
                                       const bool& scf_type)
{
    /// record the times of trying iterative diagonalization
    this->notconv = 0;

    int sum_iter = 0;
    int ntry = 0;

    do
    {

        sum_iter += this->diag_once(hpsi_func, spsi_func, psi_in, psi_in_dmax, eigenvalue_in_hsolver, ethr_band);

        ++ntry;

    } while (this->test_exit_cond(ntry, this->notconv, scf_type));

    if (notconv > std::max(5, this->n_band / 4))
    {
        std::cout << "\n notconv = " << this->notconv;
        std::cout << "\n Diago_DavSubspace::diag', too many bands are not converged! \n";
    }

    return sum_iter;
}

template <typename T, typename Device>
bool Diago_DavSubspace<T, Device>::test_exit_cond(const int& ntry, const int& notconv, const bool& scf)
{
    // scf = true; // scf
    // scf = false; // nscf

    // If ntry <=5, try to do it better, if ntry > 5, exit.
    const bool f1 = (ntry <= 5);

    // In non-self consistent calculation, do until totally converged.
    const bool f2 = ((!scf && (notconv > 0)));

    // if self consistent calculation, if not converged > 5
    const bool f3 = ((scf && (notconv > 5)));

    return (f1 && (f2 || f3));
}

namespace hsolver
{

template class Diago_DavSubspace<std::complex<float>, base_device::DEVICE_CPU>;
template class Diago_DavSubspace<std::complex<double>, base_device::DEVICE_CPU>;

#if ((defined __CUDA) || (defined __ROCM))
template class Diago_DavSubspace<std::complex<float>, base_device::DEVICE_GPU>;
template class Diago_DavSubspace<std::complex<double>, base_device::DEVICE_GPU>;
#endif

#ifdef __LCAO
template class Diago_DavSubspace<double, base_device::DEVICE_CPU>;

#if ((defined __CUDA) || (defined __ROCM))
template class Diago_DavSubspace<double, base_device::DEVICE_GPU>;
#endif

#endif
} // namespace hsolver
