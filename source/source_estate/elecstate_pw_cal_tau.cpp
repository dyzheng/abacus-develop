#include "elecstate_pw.h"

#include <type_traits>
#include <vector>

namespace elecstate {

template<typename T, typename Device>
void ElecStatePW<T, Device>::cal_tau(const psi::Psi<T, Device>& psi)
{
    ModuleBase::TITLE("ElecStatePW", "cal_tau");
    for(int is=0; is<PARAM.inp.nspin; is++)
	{
        setmem_var_op()(this->kin_r[is], 0,  this->charge->nrxx);
	}

    // Keep the FFTs/band sum in single precision per k, but sum k-point kinetic
    // densities in double, matching psiToRho. Without this the tau fed to
    // r2SCAN-L/ELF loses float32 precision when many k points are summed.
    const bool sum_k_in_double = std::is_same<Real, float>::value
                                 && std::is_same<Device, base_device::DEVICE_GPU>::value;
    std::vector<double> buffer(sum_k_in_double ? this->charge->nrxx : 0);

    for (int ik = 0; ik < psi.get_nk(); ++ik)
    {
        psi.fix_k(ik);
        const int ngk = psi.get_current_ngk();
        // For spinors get_current_ngk() returns the full basis (both spin
        // components), while meta_op expects the per-component count.
        int npw = (PARAM.inp.nspin == 4) ? ngk / 2 : ngk;
        const int npwk = this->basis->npwk[ik];
        int current_spin = 0;
        if (PARAM.inp.nspin == 2)
        {
            current_spin = this->klist->isk[ik];
        }
        int nbands = psi.get_nbands();
        for (int ibnd = 0; ibnd < nbands; ibnd++)
        {
            const auto w1 = static_cast<Real>(this->wg(ik, ibnd) / ucell->omega);

            // Noncollinear case: build the four kinetic-density channels
            // (trace + Pauli) from both spinor gradients using the DOMAG kernel,
            // mirroring ElecStatePW::rhoBandK.
            if (PARAM.inp.nspin == 4)
            {
                for (int j = 0; j < 3; j++)
                {
                    setmem_complex_op()(this->wfcr, 0, this->charge->nrxx);
                    setmem_complex_op()(this->wfcr_another_spin, 0, this->charge->nrxx);

                    meta_op()(this->ctx,
                              ik,
                              j,
                              npwk,
                              this->basis->npwk_max,
                              static_cast<Real>(ucell->tpiba),
                              this->basis->template get_gcar_data<Real>(),
                              this->basis->template get_kvec_c_data<Real>(),
                              &psi(ibnd, 0),
                              this->wfcr);
                    this->basis->recip_to_real(this->ctx, this->wfcr, this->wfcr, ik);

                    meta_op()(this->ctx,
                              ik,
                              j,
                              npwk,
                              this->basis->npwk_max,
                              static_cast<Real>(ucell->tpiba),
                              this->basis->template get_gcar_data<Real>(),
                              this->basis->template get_kvec_c_data<Real>(),
                              &psi(ibnd, npw),
                              this->wfcr_another_spin);
                    this->basis->recip_to_real(
                        this->ctx, this->wfcr_another_spin, this->wfcr_another_spin, ik);

                    elecstate_pw_op()(this->ctx,
                                      PARAM.globalv.domag,
                                      PARAM.globalv.domag_z,
                                      this->charge->nrxx,
                                      w1,
                                      this->kin_r,
                                      this->wfcr,
                                      this->wfcr_another_spin);
                }
                continue;
            }

            this->basis->recip_to_real(this->ctx, &psi(ibnd, 0), this->wfcr, ik);

            // kinetic energy density
            for (int j = 0; j < 3; j++)
            {
                setmem_complex_op()(this->wfcr, 0, this->charge->nrxx);

                meta_op()(this->ctx,
                          ik,
                          j,
                          npw,
                          this->basis->npwk_max,
                          static_cast<Real>(ucell->tpiba),
                          this->basis->template get_gcar_data<Real>(),
                          this->basis->template get_kvec_c_data<Real>(),
                          &psi(ibnd, 0),
                          this->wfcr);

                this->basis->recip_to_real(this->ctx, this->wfcr, this->wfcr, ik);

                elecstate_pw_op()(this->ctx, current_spin, this->charge->nrxx, w1, this->kin_r, this->wfcr);
            }
        }

        if (sum_k_in_double)
        {
            for (int is = 0; is < PARAM.inp.nspin; ++is)
            {
                castmem_var_d2h_op()(buffer.data(), this->kin_r[is], this->charge->nrxx);
                for (int ir = 0; ir < this->charge->nrxx; ++ir)
                {
                    this->charge->kin_r[is][ir]
                        = (ik == 0) ? buffer[ir] : this->charge->kin_r[is][ir] + buffer[ir];
                }
                setmem_var_op()(this->kin_r[is], 0, this->charge->nrxx);
            }
        }
    }
    if (!sum_k_in_double && (PARAM.inp.device == "gpu" || PARAM.inp.precision == "single")) {
        for (int ii = 0; ii < PARAM.inp.nspin; ii++) {
            castmem_var_d2h_op()(this->charge->kin_r[ii], this->kin_r[ii], this->charge->nrxx);
        }
    }
#ifdef __MPI
    this->charge->kin_r_mpi();
#endif
    ModuleBase::TITLE("ElecStatePW", "cal_tau");
}

template class ElecStatePW<std::complex<float>, base_device::DEVICE_CPU>;
template class ElecStatePW<std::complex<double>, base_device::DEVICE_CPU>;
#if ((defined __CUDA) || (defined __ROCM))
template class ElecStatePW<std::complex<float>, base_device::DEVICE_GPU>;
template class ElecStatePW<std::complex<double>, base_device::DEVICE_GPU>;
#endif 
} // namespace elecstate
