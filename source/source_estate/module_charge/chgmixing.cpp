#include "source_estate/module_charge/chgmixing.h"
#include "source_estate/update_pot.h"
#include "source_lcao/module_dftu/dftu.h"
#include "source_lcao/module_deltaspin/spin_constrain.h"

void module_charge::chgmixing_ks(const int iter, // scf iteration number
		UnitCell& ucell,
		elecstate::ElecState* pelec, 
        Charge &chr, // charge density
        Charge_Mixing* p_chgmix, // charge mixing class
        const int nrxx, // charge density
        double &drho, // charge density deviation
        bool &oscillate_esolver, // whether the esolver has oscillation of charge density
        bool &conv_esolver,
        const double &hsolver_error,
        const double &scf_thr,
        const double &scf_ene_thr,
        const bool converged_u, // mohan add 2025-11-06
		const Input_para& inp) // input parameters
{

    if (PARAM.globalv.ks_run)
    {
        // mixing will restart at p_chgmix->mixing_restart steps
        if (drho <= inp.mixing_restart && inp.mixing_restart > 0.0
            && p_chgmix->mixing_restart_step > iter)
        {
            p_chgmix->mixing_restart_step = iter + 1;
        }

        if (inp.scf_os_stop) // if oscillation is detected, SCF will stop
        {
            oscillate_esolver = p_chgmix->if_scf_oscillate(iter, drho, 
               inp.scf_os_ndim, inp.scf_os_thr);
        }

        // drho will be 0 at p_chgmix->mixing_restart step, which is
        // not ground state
        bool not_restart_step = !(iter == p_chgmix->mixing_restart_step && inp.mixing_restart > 0.0);

        conv_esolver = (drho < scf_thr && not_restart_step && converged_u);

        // add energy threshold for SCF convergence
        if (scf_ene_thr > 0.0)
        {
            // calculate energy of output charge density
            elecstate::update_pot(ucell, pelec, chr, conv_esolver);
            pelec->cal_energies(2); // 2 means Kohn-Sham functional
            // now, etot_old is the energy of input density, while etot is the energy of output density
            pelec->f_en.etot_delta = pelec->f_en.etot - pelec->f_en.etot_old;
            // output etot_delta
            GlobalV::ofs_running << " DeltaE_womix = " << pelec->f_en.etot_delta * ModuleBase::Ry_to_eV << " eV"
                                 << std::endl;
            if (iter > 1 && conv_esolver == 1) // only check when density is converged
            {
                // update the convergence flag
                conv_esolver
                    = (std::abs(pelec->f_en.etot_delta * ModuleBase::Ry_to_eV) < scf_ene_thr);
            }
        }

        if (conv_esolver && inp.sc_mag_switch && inp.sc_lambda_strategy == "dassp"
            && (inp.basis_type == "pw" || (inp.basis_type == "lcao" && inp.nspin == 4))
            && (inp.nspin == 2 || inp.nspin == 4))
        {
            // Recompute moments from the just-solved full PW wavefunctions so
            // SCF convergence also requires the magnetic constraint target.
            auto& sc_gate = spinconstrain::SpinConstrain<std::complex<double>>::getScInstance();
            // Compute moments from the just-solved state for this basis.
            if (inp.basis_type == "lcao") sc_gate.cal_mi_lcao(iter); else sc_gate.cal_mi_pw();
            double qres = 0.0;
            const auto& mi = sc_gate.get_Mi();
            const auto& tm = sc_gate.get_target_mag();
            const auto& cr = sc_gate.get_constrain();
            for (size_t iat = 0; iat < mi.size(); ++iat)
            {
                for (int ic = 0; ic < 3; ++ic)
                {
                    // Only active constrained components enter the moment gate.
                    if (cr[iat][ic] != 0)
                    {
                        qres = std::max(qres, std::abs(mi[iat][ic] - tm[iat][ic]));
                    }
                }
            }
            if (qres >= inp.sc_thr)
            {
                conv_esolver = false;
                GlobalV::ofs_running << "[dassp-pw-gate] drho ok, qres=" << qres << " -> hold SCF\n";
            }
        }

        // If drho < hsolver_error in the first iter or drho < scf_thr, we
        // do not change rho.
        if (drho < hsolver_error || conv_esolver || inp.calculation == "nscf")
        {
            if (drho < hsolver_error)
            {
                GlobalV::ofs_warning << " drho < hsolver_error, keep "
                                        "charge density unchanged."
                                     << std::endl;
            }
        }
        else
        {
            //----------charge mixing---------------
            // mixing will restart after p_chgmix->mixing_restart
            // steps
            bool did_mix = false;
            if (inp.mixing_restart > 0 && iter == p_chgmix->mixing_restart_step - 1
                && drho <= inp.mixing_restart)
            {
                // do not mix charge density
            }
            else
            {
                p_chgmix->mix_rho(&chr); // update chr->rho by mixing
                did_mix = true;
            }

            // Trust-region style guard: if the mixed density is non-finite,
            // collapsed or exploded, handle_mixed_density rejects this step
            // (restores the previous density, resets mixing, halves betas)
            // instead of letting renormalize_rho abort with a broken density.
            bool rejected = false;
            if (did_mix)
            {
                rejected = !p_chgmix->handle_mixed_density(&chr);
            }
            if (!rejected && inp.scf_thr_type == 2)
            {
                chr.renormalize_rho(); // renormalize rho in R-space would
                                                  // induce a error in K-space
            }
            //----------charge mixing done-----------
        }
	}

#ifdef __MPI
    MPI_Bcast(&drho, 1, MPI_DOUBLE, 0, BP_WORLD);

    // change MPI_DOUBLE to MPI_C_BOOL, mohan 2025-04-13
    MPI_Bcast(&conv_esolver, 1, MPI_C_BOOL, 0, BP_WORLD);

    assert(nrxx>=0); // mohan add 2025-10-18
    // rho components are stored contiguously (rho[is] = _space_rho + is*nrxx,
    // _space_rho has nspin*nrxx entries). For nspin=2/4 this broadcasts the
    // charge and the magnetization components together; previously only rho[0]
    // (charge) was synced, which could leave mx/my/mz inconsistent across ranks.
    MPI_Bcast(chr.rho[0], PARAM.inp.nspin * nrxx, MPI_DOUBLE, 0, BP_WORLD);
#endif

    // mohan move the following code here, 2025-10-18
    // SCF restart information
    if (PARAM.inp.mixing_restart > 0
        && iter == p_chgmix->mixing_restart_step - 1
        && iter != PARAM.inp.scf_nmax)
    {
        p_chgmix->mixing_restart_last = iter;
        std::cout << " SCF restart after this step!" << std::endl;
    }

    return;
}


void module_charge::chgmixing_ks_pw(const int iter, // scf iteration number
        Charge_Mixing* p_chgmix, // charge mixing class
        Plus_U &dftu, // mohan add 2025-11-06
		const Input_para& inp) // input parameters
{
    ModuleBase::TITLE("module_charge", "chgmixing_ks_pw");

    if (iter == 1)
    {
        p_chgmix->init_mixing();
        p_chgmix->mixing_restart_step = inp.scf_nmax + 1;
        if (inp.dft_plus_u && inp.mixing_dftu)
        {
            // enable mixing_dftu for DFT+U occupation mixing
            dftu.enable_mixing();
            // allocate memory for uom_mdata
            p_chgmix->allocate_mixing_uom(dftu.get_size_eff_pot_pw());
        }
    }

    // For mixing restart
    if (iter == p_chgmix->mixing_restart_step && inp.mixing_restart > 0.0)
    {
        p_chgmix->init_mixing();
        p_chgmix->mixing_restart_count++;

        if (inp.dft_plus_u)
        {
            if (dftu.uramping > 0.01 && !dftu.u_converged())
            {
                p_chgmix->mixing_restart_step = inp.scf_nmax + 1;
            }
            if (dftu.uramping > 0.01)
            {
                bool do_uramping = true;
                if (inp.sc_mag_switch)
                {
                    bool mag_converged = true;
                    if (inp.precision == "single")
                    {
                        mag_converged = spinconstrain::SpinConstrain<std::complex<float>>::getScInstance().mag_converged();
                    }
                    else
                    {
                        mag_converged = spinconstrain::SpinConstrain<std::complex<double>>::getScInstance().mag_converged();
                    }
                    if (!mag_converged) // skip uramping if mag not converged
                    {
						do_uramping = false;
					}
				}
				if (do_uramping)
				{
					dftu.uramping_update(); // update U by uramping if uramping > 0.01
					std::cout << " U-Ramping! Current U = ";
					for (int i = 0; i < dftu.get_num_u_types(); i++)
					{
						std::cout << dftu.get_hubbard_u(i) * ModuleBase::Ry_to_eV << " ";
					}
					std::cout << " eV " << std::endl;
				}
			}
		}
	}

    return;
}

void module_charge::chgmixing_ks_lcao(const int iter, // scf iteration number
        Charge_Mixing* p_chgmix, // charge mixing class
        Plus_U &dftu, // mohan add 2025-11-06
        const int nnr, // dimension of density matrix
		const Input_para& inp) // input parameters
{
    ModuleBase::TITLE("module_charge", "chgmixing_ks_lcao");

    if (iter == 1)
    {
        p_chgmix->mix_reset(); // init mixing
        p_chgmix->mixing_restart_step = inp.scf_nmax + 1;
        p_chgmix->mixing_restart_count = 0;
        // enable mixing_dftu for DFT+U occupation mixing
        if (inp.dft_plus_u && inp.mixing_dftu)
        {
            dftu.enable_mixing();
        }
        // this output will be removed once the feeature is stable
        if (dftu.uramping > 0.01)
        {
            std::cout << " U-Ramping! Current U = ";
            for (int i = 0; i < dftu.get_num_u_types(); i++)
            {
                std::cout << dftu.get_hubbard_u(i) * ModuleBase::Ry_to_eV << " ";
            }
            std::cout << " eV " << std::endl;
        }
    }

    // for mixing restart
    if (iter == p_chgmix->mixing_restart_step && inp.mixing_restart > 0.0)
    {
        p_chgmix->init_mixing();
        p_chgmix->mixing_restart_count++;
        if (inp.dft_plus_u)
        {
            dftu.uramping_update(); // update U by uramping if uramping > 0.01
            if (dftu.uramping > 0.01)
            {
                std::cout << " U-Ramping! Current U = ";
                for (int i = 0; i < dftu.get_num_u_types(); i++)
                {
                    std::cout << dftu.get_hubbard_u(i) * ModuleBase::Ry_to_eV << " ";
                }
                std::cout << " eV " << std::endl;
            }
            if (dftu.uramping > 0.01 && !dftu.u_converged())
            {
                p_chgmix->mixing_restart_step = inp.scf_nmax + 1;
            }
        }
        if (inp.mixing_dmr) // for mixing_dmr
        {
            // allocate memory for dmr_mdata
            p_chgmix->allocate_mixing_dmr(nnr);
        }
    }
}
