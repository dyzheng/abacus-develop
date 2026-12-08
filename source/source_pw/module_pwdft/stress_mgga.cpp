#include "source_base/parallel_reduce.h"
#include "source_base/timer.h"
#include "source_hamilt/module_xc/xc_functional.h"
#include "source_io/module_parameter/parameter.h"
#include "stress_func.h"

#include <ATen/core/tensor.h>
#include <ATen/core/tensor_types.h>

#include <complex>
#include <vector>

// calculate the Pulay term of mGGA stress correction in PW
template <typename FPTYPE, typename Device>
void Stress_Func<FPTYPE, Device>::stress_mgga(const UnitCell& ucell,
                                              ModuleBase::matrix& sigma,
                                              const ModuleBase::matrix& wg,
                                              const ModuleBase::matrix& v_ofk,
                                              const Charge* const chr,
                                              K_Vectors* p_kv,
                                              ModulePW::PW_Basis_K* wfc_basis,
                                              const psi::Psi<std::complex<FPTYPE>, Device>* psi_in)
{
    ModuleBase::timer::start("Stress", "stress_mgga");

    int current_spin = 0;
    const int nrxx = wfc_basis->nrxx;
    double sigma_mgga[3][3];

    //--------------------------------------------------------------
    // Noncollinear mGGA: contract the four vofk channels (trace + Pauli)
    // with the four channels of the kinetic density and of the gradient
    // tensor built from the two spinor components.
    //--------------------------------------------------------------
    if (PARAM.inp.nspin == 4)
    {
        constexpr int nchannel = 4;
        const int npwx = wfc_basis->npwk_max;
        int ipol2xy_local[3][3] = {{0, 1, 3}, {1, 2, 4}, {3, 4, 5}};

        using ct_Device = typename ct::PsiToContainer<Device>::type;
        auto grad_up = ct::Tensor(ct::DataTypeToEnum<std::complex<FPTYPE>>::value,
                                  ct::DeviceTypeToEnum<ct_Device>::value,
                                  {nrxx * 3});
        auto grad_dn = ct::Tensor(ct::DataTypeToEnum<std::complex<FPTYPE>>::value,
                                  ct::DeviceTypeToEnum<ct_Device>::value,
                                  {nrxx * 3});
        auto crosstaus_dev = ct::Tensor(ct::DataTypeToEnum<FPTYPE>::value,
                                        ct::DeviceTypeToEnum<ct_Device>::value,
                                        {nchannel * 6 * nrxx});
        crosstaus_dev.zero();

        auto stress_mgga_nspin4_solver
            = hamilt::cal_stress_mgga_nspin4_op<std::complex<FPTYPE>, Device>();
        for (int ik = 0; ik < p_kv->get_nks(); ik++)
        {
            const_cast<psi::Psi<std::complex<FPTYPE>, Device>*>(psi_in)->ensure_k_on_gpu(ik);
            for (int ibnd = 0; ibnd < PARAM.inp.nbands; ibnd++)
            {
                const FPTYPE w1 = wg(ik, ibnd) / ucell.omega;
                const std::complex<FPTYPE>* psi_up = &psi_in[0](ik, ibnd, 0);
                const std::complex<FPTYPE>* psi_dn = psi_up + npwx;

                XC_Functional::grad_wfc<std::complex<FPTYPE>, Device>(
                    ik, static_cast<FPTYPE>(ucell.tpiba), wfc_basis, psi_up, grad_up.data<std::complex<FPTYPE>>());
                XC_Functional::grad_wfc<std::complex<FPTYPE>, Device>(
                    ik, static_cast<FPTYPE>(ucell.tpiba), wfc_basis, psi_dn, grad_dn.data<std::complex<FPTYPE>>());

                stress_mgga_nspin4_solver(nrxx,
                                          w1,
                                          grad_up.data<std::complex<FPTYPE>>(),
                                          grad_dn.data<std::complex<FPTYPE>>(),
                                          crosstaus_dev.data<FPTYPE>());
            }
        }

        auto crosstaus_host = crosstaus_dev.to_device<ct::DEVICE_CPU>();
        const FPTYPE* cdata = crosstaus_host.data<FPTYPE>();
        std::vector<FPTYPE> crosstaus(cdata, cdata + nchannel * 6 * nrxx);

#ifdef __MPI
        std::vector<double> reduce_buf(nrxx);
        for (int ch = 0; ch < nchannel; ++ch)
        {
            for (int ipol = 0; ipol < 6; ++ipol)
            {
                FPTYPE* ptr = crosstaus.data() + ch * 6 * nrxx + ipol * nrxx;
                for (int ir = 0; ir < nrxx; ++ir)
                {
                    reduce_buf[ir] = static_cast<double>(ptr[ir]);
                }
                chr->reduce_diff_pools(reduce_buf.data());
                for (int ir = 0; ir < nrxx; ++ir)
                {
                    ptr[ir] = static_cast<FPTYPE>(reduce_buf[ir]);
                }
            }
        }
#endif

        for (int ix = 0; ix < 3; ix++)
        {
            for (int iy = 0; iy < 3; iy++)
            {
                sigma_mgga[ix][iy] = 0.0;
            }
        }

        for (int ch = 0; ch < nchannel; ++ch)
        {
            for (int ix = 0; ix < 3; ++ix)
            {
                for (int iy = 0; iy < 3; ++iy)
                {
                    const FPTYPE delta = (ix == iy) ? FPTYPE(1.0) : FPTYPE(0.0);
                    const int ipol = ipol2xy_local[ix][iy];
                    for (int ir = 0; ir < nrxx; ir++)
                    {
                        sigma_mgga[ix][iy]
                            += v_ofk(ch, ir)
                               * (chr->kin_r[ch][ir] * delta
                                  + crosstaus[ch * 6 * nrxx + ipol * nrxx + ir]);
                    }
                }
            }
        }

#ifdef __MPI
        for (int l = 0; l < 3; l++)
        {
            for (int m = 0; m < 3; m++)
            {
                Parallel_Reduce::reduce_pool(sigma_mgga[l][m]);
            }
        }
#endif
        for (int i = 0; i < 3; i++)
        {
            for (int j = 0; j < 3; j++)
            {
                sigma(i, j) += sigma_mgga[i][j] / wfc_basis->nxyz;
            }
        }
        ModuleBase::timer::end("Stress", "stress_mgga");
        return;
    }


    std::complex<FPTYPE>* psi;
    int ipol2xy[3][3] = {{0, 1, 3}, {1, 2, 4}, {3, 4, 5}};

    using ct_Device = typename ct::PsiToContainer<Device>::type;

    auto gradwfc = ct::Tensor(ct::DataTypeToEnum<std::complex<FPTYPE>>::value,
                              ct::DeviceTypeToEnum<ct_Device>::value,
                              {nrxx * 3});

    auto crosstaus = ct::Tensor(ct::DataTypeToEnum<FPTYPE>::value,
                                ct::DeviceTypeToEnum<ct_Device>::value,
                                {PARAM.inp.nspin, nrxx * 6});
    crosstaus.zero(); // Must be zeroed out

    auto cal_stress_mgga_solver = hamilt::cal_stress_mgga_op<std::complex<FPTYPE>, Device>();
    for (int ik = 0; ik < p_kv->get_nks(); ik++)
    {
        // Ensure k-point is loaded to GPU for PAGED_GPU mode
        const_cast<psi::Psi<std::complex<FPTYPE>, Device>*>(psi_in)->ensure_k_on_gpu(ik);

        if (PARAM.inp.nspin == 2)
        {
            current_spin = p_kv->isk[ik];
        }
        const int npw = p_kv->ngk[ik];

        for (int ibnd = 0; ibnd < PARAM.inp.nbands; ibnd++)
        {
            const FPTYPE w1 = wg(ik, ibnd) / ucell.omega;
            const std::complex<FPTYPE>* psi = &psi_in[0](ik, ibnd, 0);
            XC_Functional::grad_wfc<std::complex<FPTYPE>, Device>(ik,
                                                                  static_cast<FPTYPE>(ucell.tpiba),
                                                                  wfc_basis,
                                                                  psi,
                                                                  gradwfc.data<std::complex<FPTYPE>>());

            cal_stress_mgga_solver(current_spin,
                                   nrxx,
                                   w1,
                                   gradwfc.data<std::complex<FPTYPE>>(),
                                   crosstaus.data<FPTYPE>());
        } // band loop
        // delete[] psi;
    } // k loop
    auto crosstaus_host = crosstaus.to_device<ct::DEVICE_CPU>();
    auto crosstaus_pack = crosstaus_host.accessor<FPTYPE, 2>();
#ifdef __MPI
    // reduce_diff_pools only operates on double; convert the single-precision
    // crosstaus to double for the MPI reduction, then convert back.
    std::vector<double> crosstaus_double(nrxx);
    for (int is = 0; is < PARAM.inp.nspin; ++is)
    {
        for (int ipol = 0; ipol < 6; ++ipol)
        {
            for (int ir = 0; ir < nrxx; ++ir)
            {
                crosstaus_double[ir] = static_cast<double>(crosstaus_pack[is][ipol * nrxx + ir]);
            }
            chr->reduce_diff_pools(crosstaus_double.data());
            for (int ir = 0; ir < nrxx; ++ir)
            {
                crosstaus_pack[is][ipol * nrxx + ir] = static_cast<FPTYPE>(crosstaus_double[ir]);
            }
        }
    }
#endif

    for (int ix = 0; ix < 3; ix++)
    {
        for (int iy = 0; iy < 3; iy++)
        {
            sigma_mgga[ix][iy] = 0.0;
        }
    }

    for (int is = 0; is < PARAM.inp.nspin; is++)
    {
        for (int ix = 0; ix < 3; ix++)
        {
            for (int iy = 0; iy < 3; iy++)
            {
                FPTYPE delta = 0.0;
                if (ix == iy)
                {
                    delta = 1.0;
                }
                for (int ir = 0; ir < nrxx; ir++)
                {
                    FPTYPE x = v_ofk(is, ir)
                               * (chr->kin_r[is][ir] * delta + crosstaus_pack[is][ipol2xy[ix][iy] * nrxx + ir]);
                    sigma_mgga[ix][iy] += x;
                }
            }
        }
    }

#ifdef __MPI
    for (int l = 0; l < 3; l++)
    {
        for (int m = 0; m < 3; m++)
        {
            Parallel_Reduce::reduce_pool(sigma_mgga[l][m]);
        }
    }
#endif
    for (int i = 0; i < 3; i++)
    {
        for (int j = 0; j < 3; j++)
        {
            sigma(i, j) += sigma_mgga[i][j] / wfc_basis->nxyz;
        }
    }
    ModuleBase::timer::end("Stress", "stress_mgga");
    return;
}

template class Stress_Func<float, base_device::DEVICE_CPU>;
template class Stress_Func<double, base_device::DEVICE_CPU>;
#if ((defined __CUDA) || (defined __ROCM))
template class Stress_Func<float, base_device::DEVICE_GPU>;
template class Stress_Func<double, base_device::DEVICE_GPU>;
#endif
