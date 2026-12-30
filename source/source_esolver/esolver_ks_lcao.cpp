#include <cstdlib>
#include "source_base/parallel_reduce.h"
#include "esolver_ks_lcao.h"
#include "source_base/module_external/blacs_connector.h"
#include "source_cell/module_neighbor/sltk_atom_arrange.h"
#include "source_estate/elecstate_tools.h"
#include "source_lcao/module_deltaspin/spin_constrain.h"
#include "source_lcao/module_deltaspin/ensemble_gate.h"
#include "source_lcao/module_deltaspin/deltaspin_lcao.h"
#include "source_lcao/dftu_lcao.h"
#include "source_lcao/hs_matrix_k.hpp" // there may be multiple definitions if using hpp
#include "source_estate/module_charge/symmetry_rho.h"
#include "source_lcao/LCAO_domain.h" // need DeePKS_init
#include "source_lcao/FORCE_STRESS.h"
#include "source_estate/elecstate_lcao.h"
#include "source_lcao/hamilt_lcao.h"
#include "source_lcao/module_operator_lcao/deltap_lcao.h"
#include "source_lcao/module_deltap/deltap.h"
#include "deltap_common.h"
#include "source_io/module_unk/unk_overlap_lcao.h"
#include "source_io/module_hs/cal_r_overlap_R.h"
#include "source_hsolver/hsolver_lcao.h"
#include <iomanip>
#include <cmath>
#include <utility>
#ifdef __EXX
#include "../source_lcao/module_ri/exx_opt_orb.h"
#endif
#include "source_lcao/module_rdmft/rdmft.h"
#include "source_estate/module_charge/chgmixing.h" // use charge mixing, mohan add 20251006
#include "source_estate/module_dm/init_dm.h" // init dm from electronic wave functions
#include "source_io/module_ctrl/ctrl_runner_lcao.h" // use ctrl_runner_lcao() 
#include "source_io/module_ctrl/ctrl_iter_lcao.h" // use ctrl_iter_lcao() 
#include "source_io/module_ctrl/ctrl_scf_lcao.h" // use ctrl_scf_lcao()
#include "source_io/module_output/print_info.h"
#include "source_lcao/rho_tau_lcao.h" // mohan add 20251024
#include "source_lcao/LCAO_set.h" // mohan add 20251111
#include "source_psi/setup_psi.h" // use Setup_Psi for deallocate_psi
#include "source_estate/module_constraint/constraint_inject_lcao.h"
#include "source_estate/module_constraint/constraint_loop.h"
#include "source_estate/module_constraint/alloc_lcao_report.h"
#include "source_estate/module_constraint/alloc_constraint_lcao.h"
#include "source_estate/module_constraint/alloc_spin_lcao.h"

namespace ModuleESolver
{

template <typename TK, typename TR>
ESolver_KS_LCAO<TK, TR>::ESolver_KS_LCAO()
{
    this->classname = "ESolver_KS_LCAO";
    this->basisname = "LCAO";
    this->exx_nao.init(); // mohan add 20251008
    this->deltap_scf_solver_ = std::make_unique<deltap_scf::DeltapScfSolver>();
}

template <typename TK, typename TR>
ESolver_KS_LCAO<TK, TR>::~ESolver_KS_LCAO()
{
	//****************************************************
	// do not add any codes in this deconstructor funcion
	//****************************************************
    Setup_Psi<TK>::deallocate_psi(this->psi);
}

template <typename TK, typename TR>
void ESolver_KS_LCAO<TK, TR>::before_all_runners(UnitCell& ucell, const Input_para& inp)
{
    ModuleBase::TITLE("ESolver_KS_LCAO", "before_all_runners");
    ModuleBase::timer::start("ESolver_KS_LCAO", "before_all_runners");

    // 1) before_all_runners in ESolver_KS
    ESolver_KS::before_all_runners(ucell, inp);

    // 1b) DeltaP constraint needs multi-k (complex<double>) wavefunctions.
    // Warn once at init (instead of every SCF iteration) for real instances.
    if (PARAM.inp.deltap_switch && PARAM.inp.deltap_corr)
    {
        if constexpr (!std::is_same<TK, std::complex<double>>::value)
        {
            if (GlobalV::MY_RANK == 0)
                ModuleBase::WARNING("ESolver_KS_LCAO::before_all_runners",
                    "deltap_corr only supports multi-k (complex<double>) calculations");
        }
    }

    // 2) autoset nbands in ElecState before init_basis (for Psi 2d division)
    if (this->pelec == nullptr)
    {
        // TK stands for double and std::complex<double>?
        this->pelec = new elecstate::ElecStateLCAO<TK>(&(this->chr), &(this->kv),
          this->kv.get_nks(), this->pw_big);
    }

    // 3) read LCAO orbitals/projectors and construct the interpolation tables.
    LCAO_domain::init_basis_lcao(this->pv, inp.onsite_radius, inp.lcao_ecut,
      inp.lcao_dk, inp.lcao_dr, inp.lcao_rmax, ucell, two_center_bundle_, orb_);

    // 4) setup EXX calculations
    if (inp.calculation == "gen_opt_abfs")
    {
#ifdef __EXX
        Exx_Opt_Orb exx_opt_orb;
        exx_opt_orb.generate_matrix(GlobalC::exx_info.info_opt_abfs, this->kv, ucell, this->orb_);
#else
        ModuleBase::WARNING_QUIT("ESolver_KS_LCAO::before_all_runners", "calculation=gen_opt_abfs must compile __EXX");
#endif
        return;
    }

    LCAO_domain::set_psi_occ_dm_chg<TK>(this->kv, this->psi, this->pv, this->pelec,
      this->dmat, this->chr, inp);

    LCAO_domain::set_pot<TK>(ucell, this->kv, this->sf, *this->pw_rho, *this->pw_rhod,
      this->pelec, this->orb_, this->pv, this->locpp, this->dftu,
      this->solvent, this->exx_nao, this->deepks, inp);

    //! if kpar is not divisible by nks, print a warning
    ModuleIO::print_kpar(this->kv.get_nks(), PARAM.globalv.kpar_lcao);

    //! init rdmft, added by jghan
    if (inp.rdmft == true)
    {
        rdmft_solver.init(this->pv, ucell,
          this->gd, this->kv, *(this->pelec), this->orb_,
          two_center_bundle_, inp.dft_functional, inp.rdmft_power_alpha);
    }

    ModuleBase::timer::end("ESolver_KS_LCAO", "before_all_runners");
    return;
}


template <typename TK, typename TR>
void ESolver_KS_LCAO<TK, TR>::before_scf(UnitCell& ucell, const int istep)
{
    ModuleBase::TITLE("ESolver_KS_LCAO", "before_scf");
    ModuleBase::timer::start("ESolver_KS_LCAO", "before_scf");

    //! 1) call before_scf() of ESolver_KS.
    ESolver_KS::before_scf(ucell, istep);

    //! 2) find search radius
    double search_radius = atom_arrange::set_sr_NL(GlobalV::ofs_running,
      PARAM.inp.out_level, orb_.get_rcutmax_Phi(), ucell.infoNL.get_rcutmax_Beta(),
      PARAM.globalv.gamma_only_local);

    //! 3) use search_radius to search adj atoms
    atom_arrange::search(PARAM.globalv.search_pbc, GlobalV::ofs_running,
      this->gd, ucell, search_radius, PARAM.inp.test_atom_input);

    //! 4) initialize NAO basis set
    // here new is a unique pointer, which will be deleted automatically
    gint_info_.reset(
        new ModuleGint::GintInfo(
        this->pw_big->nbx, this->pw_big->nby, this->pw_big->nbz,
        this->pw_rho->nx, this->pw_rho->ny, this->pw_rho->nz,
        0, 0, this->pw_big->nbzp_start,
        this->pw_big->nbx, this->pw_big->nby, this->pw_big->nbzp,
        orb_.Phi, ucell, this->gd));
    ModuleGint::Gint::set_gint_info(gint_info_.get());

    // 7) For each atom, calculate the adjacent atoms in different cells
    // and allocate the space for H(R) and S(R).
    // If k point is used here, allocate HlocR after atom_arrange.
    this->RA.for_2d(ucell, this->gd, this->pv, PARAM.globalv.gamma_only_local, orb_.cutoffs());

    // 8) initialize the Hamiltonian operators
    // if atom moves, then delete old pointer and add a new one
    if (this->p_hamilt != nullptr)
    {
        delete this->p_hamilt;
        this->p_hamilt = nullptr;
    }
    if (this->p_hamilt == nullptr)
    {
        this->p_hamilt = new hamilt::HamiltLCAO<TK, TR>(
            ucell, this->gd, &this->pv, this->pelec->pot, this->kv,
            two_center_bundle_, orb_, this->dmat.dm, &this->dftu, this->deepks, istep, exx_nao);
    }

    // Branch A: DeltaP multi-ionic-step state (B-3/B-5).
    // The p_hamilt rebuild above creates a fresh DeltaPOperator whose
    // lambda_ was reset to deltap_lambda_init.  The SCF state machine owns
    // the converged λ across steps (apply_lambda persists it into
    // state_.lambda_eff); seed the new operator so contributeHR() re-adds
    // the full current λ to the rebuilt hR and get_lambda() returns the
    // previous step's value instead of zero.
    if (deltap_scf_initialized_ && PARAM.inp.deltap_switch && PARAM.inp.deltap_corr)
    {
        auto* new_hamilt = dynamic_cast<hamilt::HamiltLCAO<TK, TR>*>(this->p_hamilt);
        auto* new_dp_op = new_hamilt ? new_hamilt->get_dp_operator() : nullptr;
        const auto& lam = deltap_scf_solver_->state().lambda_eff;
        if (new_dp_op != nullptr && !lam.empty())
        {
            new_dp_op->set_lambda(lam);
        }
    }

    // 9) for each ionic step, the overlap <phi|alpha> must be rebuilt
    // since it depends on ionic positions
    this->deepks.build_overlap(ucell, orb_, pv, gd, *(two_center_bundle_.overlap_orb_alpha), PARAM.inp);

    // 10) prepare sc calculation
    init_deltaspin_lcao<TK>(ucell, PARAM.inp, &(this->pv), this->kv, this->p_hamilt, this->psi, this->dmat.dm, this->pelec);

    // 11) set xc type before the first cal of xc in pelec->init_scf, Peize Lin add 2016-12-03
    this->exx_nao.before_scf(ucell, this->kv, orb_, this->p_chgmix, istep, PARAM.inp);

    // 12) initalize DM(R), which has the same size with Hamiltonian(R)
    auto* hamilt_lcao = dynamic_cast<hamilt::HamiltLCAO<TK, TR>*>(this->p_hamilt);

    if(!hamilt_lcao)
    {
        ModuleBase::WARNING_QUIT("ESolver_KS_LCAO::before_scf","p_hamilt does not exist");
    }
    this->dmat.dm->init_DMR(*hamilt_lcao->getHR());

    // 13.1) decide the strategy for initializing DMR and HR
    if(istep == 0)//if the first scf step, readin DMR from file,
    {
        //calculate or readin the density matrix DMR
        if(PARAM.inp.init_chg == "dm")
        {
            //! 13.1.1) init charge density from density matrix file
            LCAO_domain::init_chg_dm<TK>(PARAM.globalv.global_readin_dir, PARAM.inp.nspin,
                this->dmat, ucell, &(this->pv), this->pelec->charge);
        }
        if(PARAM.inp.init_chg == "hr")
        {
            //! 13.1.2) init charge density from Hamiltonian matrix file
            LCAO_domain::init_chg_hr<TK, TR>(PARAM.globalv.global_readin_dir, PARAM.inp.nspin,
                static_cast<hamilt::Hamilt<TK>*>(this->p_hamilt), ucell, &(this->pv), this->psi[0], this->pelec, *this->dmat.dm,
                this->chr, PARAM.inp.ks_solver);
        }
    }
    else if(PARAM.inp.esolver_type!="tddft")//if not, use the DMR calculated from last step
    {
        // 13.1.2) two cases are considered:
        // 1. DMK in DensityMatrix is not empty (istep > 0), then DMR is initialized by DMK
        // 2. DMK in DensityMatrix is empty (istep == 0), then DMR is initialized by zeros
        this->dmat.dm->cal_DMR();
    }
    // 13.2) init_scf, should be before_scf? mohan add 2025-03-10
    this->pelec->init_scf(ucell, this->Pgrid, this->sf.strucFac, this->locpp.numeric, ucell.symm);

#ifdef __MLALGO
    // 14) initialize DM2(R) of DeePKS, the DM2(R) is different from DM(R)
    this->deepks.ld.init_DMR(ucell, orb_, this->pv, this->gd);
#endif

    // 16) the electron charge density should be symmetrized,
    Symmetry_rho::symmetrize_rho(PARAM.inp.nspin, this->chr, this->pw_rho, ucell.symm);

    // 17) update of RDMFT, added by jghan
    if (PARAM.inp.rdmft == true)
    {
        rdmft_solver.update_ion(ucell, *(this->pw_rho), this->locpp.vloc, this->sf.strucFac);
    }

    // Real-space weight constraint (phase 2, LCAO + Becke): configure from
    // INPUT via the shared module function (PW and LCAO channels must
    // observe identical guards, defaults and partition radii), then build
    // the shared weight field (M1) on the dense grid and arm the outer
    // loop.  The dense grid is the same pw_rhod the Veff operator
    // integrates into H(R) and the same grid chr.rho lives on, so the
    // observable and the injection operator share one WeightGrid instance.
    if (PARAM.inp.constraint)
    {
        constraint::ConstraintConfig cfg;
        std::vector<constraint::ConstraintSpec> specs;
        std::vector<double> radii;
        std::string error;
        const constraint::ConfigStatus st = constraint::configure_from_inputs(
            cfg, specs, ucell, radii, error);
        if (st == constraint::ConfigStatus::ERROR)
        {
            ModuleBase::WARNING_QUIT("ESolver_KS_LCAO::before_scf", error);
        }
        const bool allocate = PARAM.inp.constraint_alloc_switch;
        // Branch: S3 allocation requires the same Gamma-only collinear LCAO
        // contract as the S2 read-out.  Refuse unsupported combinations at
        // configuration time instead of silently falling back to grid μw.
        if (allocate)
        {
            bool has_spin = false;
            bool has_dipole = false;
            for (const constraint::ConstraintSpec& spec : specs)
            {
                has_spin = has_spin
                           || spec.kind == constraint::ConstraintKind::Spin;
                has_dipole = has_dipole
                             || spec.kind == constraint::ConstraintKind::Dipole;
            }
            // Branch A: collinear (nspin 1/2) uses the real Gamma-only
            // kernels assembled from the single Gamma S(R) block.
            if (PARAM.inp.nspin != 4)
            {
                // Guard: a multi-k collinear run has no equivalent dense
                // Gamma contraction.
                if (!PARAM.globalv.gamma_only_local)
                {
                    ModuleBase::WARNING_QUIT("ESolver_KS_LCAO::before_scf",
                        "constraint_alloc_switch requires gamma_only = 1 "
                        "for nspin = 1 or 2");
                }
                // Guard: other spin representations have no scalar channel
                // algebra.
                if (PARAM.inp.nspin != 1 && PARAM.inp.nspin != 2)
                {
                    ModuleBase::WARNING_QUIT("ESolver_KS_LCAO::before_scf",
                        "constraint_alloc_switch supports only nspin = 1, 2 "
                        "or 4");
                }
            }
            // Branch B: non-collinear nspin=4 uses the spinor path.  The
            // first closure is deliberately the single Gamma point with no
            // SOC; multi-k and SOC need the full k-dependent K_i(k) backend
            // and are refused rather than silently using the wrong block.
            else
            {
                if (PARAM.inp.lspinorb)
                {
                    ModuleBase::WARNING_QUIT("ESolver_KS_LCAO::before_scf",
                        "constraint_alloc_switch nspin = 4 currently "
                        "supports no-SOC runs only");
                }
                if (this->kv.get_nks() != 1
                    || this->kv.kvec_d[0].norm() > 1e-12)
                {
                    ModuleBase::WARNING_QUIT("ESolver_KS_LCAO::before_scf",
                        "constraint_alloc_switch nspin = 4 currently "
                        "supports a single Gamma k-point only");
                }
                // Branch: without noncolin ABACUS collapses nspin=4 to the
                // z-magnetization channel (domag=false, domag_z=true), so an
                // x/y constraint would inject a spinor kernel but receive no
                // x/y exchange-correlation response.  Reject that silent
                // asymmetry and keep z-only collinear runs available.
                if (!PARAM.inp.noncolin)
                {
                    for (const constraint::ConstraintSpec& spec : specs)
                    {
                        // Branch: only spin constraints carry a transverse
                        // multiplier or target.
                        if (spec.kind != constraint::ConstraintKind::Spin)
                        {
                            continue;
                        }
                        const double target_x
                            = spec.target_vector ? spec.target_vec.x : 0.0;
                        const double target_y
                            = spec.target_vector ? spec.target_vec.y : 0.0;
                        const double mu_x = spec.fixed_mu_vector
                                                ? spec.fixed_mu_vec.x
                                                : 0.0;
                        const double mu_y = spec.fixed_mu_vector
                                                ? spec.fixed_mu_vec.y
                                                : 0.0;
                        // Branch: any transverse component needs the full
                        // non-collinear density/potential channel.
                        if (std::abs(target_x) + std::abs(target_y)
                                + std::abs(mu_x) + std::abs(mu_y)
                            > 1e-12)
                        {
                            ModuleBase::WARNING_QUIT(
                                "ESolver_KS_LCAO::before_scf",
                                "transverse spin allocation constraints require "
                                "noncolin = 1 with nspin = 4");
                        }
                    }
                }
            }
            // Guard: a spin allocation constraint has no magnetization
            // channel to observe when nspin is one.
            if (has_spin && PARAM.inp.nspin != 2 && PARAM.inp.nspin != 4)
            {
                ModuleBase::WARNING_QUIT("ESolver_KS_LCAO::before_scf",
                    "spin allocation constraints require nspin = 2 or 4");
            }
            // Guard: dipole weights include an ionic-coordinate offset that
            // is not part of the target-space allocation operator.
            if (has_dipole)
            {
                ModuleBase::WARNING_QUIT("ESolver_KS_LCAO::before_scf",
                    "dipole constraints cannot use the allocation observable");
            }
            // Guard: without a constraint the allocation loop has no target
            // or multiplier to advance.
            if (specs.empty())
            {
                ModuleBase::WARNING_QUIT("ESolver_KS_LCAO::before_scf",
                    "constraint_alloc_switch requires at least one constraint");
            }
            // Guard: a negative shell index cannot select a target subspace.
            if (PARAM.inp.constraint_alloc_target_l < 0)
            {
                ModuleBase::WARNING_QUIT("ESolver_KS_LCAO::before_scf",
                    "constraint_alloc_target_l must be non-negative");
            }
        }
        cfg.allocation_mode = allocate;
        alloc::AllocConstraintLcao::instance().reset();
        constraint::ConstraintLoop::instance().init(
            ucell, this->pw_rhod, cfg, specs, radii, PARAM.inp.nelec, istep);
        if (PARAM.inp.constraint_start_constrained)
        {
            constraint::ConstraintLoop::instance().build_initial_mbis_weights(
                this->chr.rho, PARAM.inp.nspin);
        }
        constraint_audit_done_ = false;
    }
    else
    {
        // Branch: no constraint on this geometry; drop any allocation state
        // left by a previous frame.
        alloc::AllocConstraintLcao::instance().reset();
    }

    ModuleBase::timer::end("ESolver_KS_LCAO", "before_scf");
    return;
}


template <typename TK, typename TR>
double ESolver_KS_LCAO<TK, TR>::cal_energy()
{
    return this->pelec->f_en.etot;
}

template <typename TK, typename TR>
void ESolver_KS_LCAO<TK, TR>::cal_force(UnitCell& ucell, ModuleBase::matrix& force)
{
    ModuleBase::TITLE("ESolver_KS_LCAO", "cal_force");
    ModuleBase::timer::start("ESolver_KS_LCAO", "cal_force");

    Force_Stress_LCAO<TK> fsl(this->RA, ucell.nat);

    // Store DeltaP lambda for force/stress computation
    if (PARAM.inp.deltap_switch && PARAM.inp.deltap_corr)
    {
        auto* hamilt_lcao = dynamic_cast<hamilt::HamiltLCAO<TK, TR>*>(this->p_hamilt);
        if (hamilt_lcao != nullptr)
        {
            auto* dp_op = hamilt_lcao->get_dp_operator();
            if (dp_op != nullptr)
                hamilt::DeltaPOperator<TK, TR>::store_lambda_for_force(dp_op->get_lambda());
        }
    }

    // DeltaP H_HK (Berry-connection) analytic force/stress — T7-c B-7 and
    // F-8 (2026-08-17).  The H_HR projector force/stress is added inside
    // FORCE_STRESS; the k-space H_HK term has no real-space dR/dε expression
    // there, so it is computed here from the converged wavefunctions with C
    // frozen (the constrained SCF energy is variational in C, so the
    // Hellmann-Feynman theorem applies).  The contributions are stored
    // statically and added inside FORCE_STRESS so the printed TOTAL-FORCE /
    // total stress include them.  Serial-only for the stress (see
    // deltap::DeltaP::compute_hk_force); must run before getForceStress.
    if (PARAM.inp.deltap_switch && PARAM.inp.deltap_corr
        && (PARAM.inp.cal_force || PARAM.inp.cal_stress))
    {
        if constexpr (std::is_same<TK, std::complex<double>>::value)
        {
            // Clear any stale H_HK force/stress from a previous ionic step
            // before recomputing, so a failed/disabled computation cannot
            // leak it.
            hamilt::DeltaPOperator<TK, TR>::store_hk_force_for_force({}, 0.0);
            hamilt::DeltaPOperator<TK, TR>::store_hk_stress_for_stress({});
            auto* hamilt_lcao = dynamic_cast<hamilt::HamiltLCAO<TK, TR>*>(this->p_hamilt);
            if (hamilt_lcao != nullptr)
            {
                auto* dp_op = hamilt_lcao->get_dp_operator();
                if (dp_op != nullptr && !dp_op->get_lambda().empty() && this->dp_scf_)
                {
                    std::vector<double> f_hk;
                    std::vector<double> s_hk;
                    double e_hk = 0.0;
                    if (this->dp_scf_->compute_hk_force(ucell, this->psi, this->pelec,
                                                        dp_op->get_lambda(), f_hk, e_hk,
                                                        PARAM.inp.cal_stress ? &s_hk : nullptr))
                    {
                        hamilt::DeltaPOperator<TK, TR>::store_hk_force_for_force(f_hk, e_hk);
                        if (PARAM.inp.cal_stress)
                        {
                            hamilt::DeltaPOperator<TK, TR>::store_hk_stress_for_stress(s_hk);
                        }
                        double fmax = 0.0;
                        for (size_t i = 0; i < f_hk.size(); ++i)
                        {
                            fmax = std::max(fmax, std::abs(f_hk[i]));
                        }
                        std::cout << " [DeltaP HK-force] E_HK=" << std::setprecision(10)
                                  << e_hk << " Ry  F_HK_max=" << std::setprecision(6)
                                  << fmax << " Ry/Bohr";
                        for (size_t i = 0; i < f_hk.size(); ++i)
                        {
                            std::cout << " " << std::setprecision(5) << f_hk[i];
                        }
                        if (PARAM.inp.cal_stress && s_hk.size() == 6)
                        {
                            std::cout << "  sigma_HK=[";
                            for (size_t i = 0; i < 6; ++i)
                            {
                                std::cout << std::setprecision(10) << s_hk[i] << (i < 5 ? "," : "");
                            }
                            std::cout << "] Ry/Bohr^3";
                        }
                        std::cout << std::endl;
                    }
                }
            }
        }
    }

    // S3/S4.2 allocation force+stress: the frozen-target derivative uses
    // Q_c D Q_c, not the full KS density.  Build that density here while the
    // DMR and the Gint grid are both available, then let FORCE_STRESS consume
    // it through the shared weight position/strain derivative kernels.
    if (PARAM.inp.constraint && PARAM.inp.constraint_alloc_switch
        && (PARAM.inp.cal_force || PARAM.inp.cal_stress))
    {
        // Branch: only real LCAO density matrices can be expanded into the
        // complementary density expected by the Gint force kernel.
        if constexpr (std::is_same<TR, double>::value)
        {
            constraint::ConstraintLoop& cloop
                = constraint::ConstraintLoop::instance();
            alloc::AllocConstraintLcao& astate
                = alloc::AllocConstraintLcao::instance();
            // Guard: an inactive allocation state would leave the stale
            // full-density force/stress path armed for a constrained run.
            if (!cloop.allocation_mode() || !astate.active()
                || this->dmat.dm == nullptr || this->pw_rhod == nullptr)
            {
                ModuleBase::WARNING_QUIT("ESolver_KS_LCAO::cal_force",
                    "allocation force/stress requires an initialized allocation state and density grid");
            }
            std::vector<const hamilt::HContainer<double>*> dmr_channels;
            for (auto* dmr : this->dmat.dm->get_DMR_vector())
            {
                dmr_channels.push_back(dmr);
            }
            std::vector<std::vector<double>> rho_c;
            std::string alloc_error;
            // Branch: construction failure must stop before FORCE_STRESS can
            // fall back to the full-density force/stress.
            if (!astate.complement_density(
                    ucell, dmr_channels, PARAM.inp.nspin,
                    this->pw_rhod->nrxx, rho_c, alloc_error))
            {
                ModuleBase::WARNING_QUIT("ESolver_KS_LCAO::cal_force",
                    alloc_error);
            }
            cloop.set_allocation_force_density(std::move(rho_c));
        }
        else if constexpr (std::is_same<TR, std::complex<double>>::value)
        {
            // Branch: complex TR is the non-collinear spinor path.  Build
            // one lambda-folded complementary density per constraint for the
            // shared grid derivative kernel.
            if (PARAM.inp.nspin != 4)
            {
                ModuleBase::WARNING_QUIT("ESolver_KS_LCAO::cal_force",
                    "complex allocation force/stress is only defined for nspin = 4");
            }
            constraint::ConstraintLoop& cloop
                = constraint::ConstraintLoop::instance();
            alloc::AllocSpinConstraintLcao& astate
                = alloc::AllocSpinConstraintLcao::instance();
            // Guard: an inactive non-collinear state would leave the stale
            // full-density force path armed.
            if (!cloop.allocation_mode() || !astate.active()
                || this->dmat.dm == nullptr || this->pw_rhod == nullptr)
            {
                ModuleBase::WARNING_QUIT("ESolver_KS_LCAO::cal_force",
                    "non-collinear allocation force/stress requires an initialized state and density grid");
            }
            std::vector<const hamilt::HContainer<double>*> dmr_channels;
            for (auto* dmr : this->dmat.dm->get_DMR_vector())
            {
                dmr_channels.push_back(dmr);
            }
            std::vector<std::vector<double>> rho_alpha;
            ModuleBase::matrix weight_pulay_force;
            std::string alloc_error;
            // Branch: a failed projection or Gint contraction must abort
            // before FORCE_STRESS can consume a stale density.
            if (!astate.complement_densities(
                    ucell, dmr_channels, this->pw_rhod->nrxx, rho_alpha,
                    weight_pulay_force, alloc_error))
            {
                ModuleBase::WARNING_QUIT("ESolver_KS_LCAO::cal_force",
                    alloc_error);
            }
            cloop.set_allocation_spin_force_density(std::move(rho_alpha));
            cloop.set_allocation_spin_pulay_force(weight_pulay_force);
        }
    }

    deepks.dpks_out_type = "tot";  // for deepks method

    // Branch: matrix-ensemble SCF writes DMK/DMR but leaves lambda_, psi/wg/ekb
    // from the last regular HSolver. Force Pulay EDM and DeltaSpin force need
    // the same effective constrained H; do one post-convergence H_eff solve for
    // force evaluation only, then restore energy/lambda bookkeeping.
    bool polish_dassp_force = false;
    std::vector<ModuleBase::Vector3<double>> dassp_lam_force;
    auto& sc_force = spinconstrain::SpinConstrain<TK>::getScInstance();
    if constexpr (std::is_same<TK, std::complex<double>>::value)
    {
        polish_dassp_force = (PARAM.inp.sc_mag_switch
            && PARAM.inp.sc_lambda_strategy == "dassp"
            && std::getenv("ABA_ENSEMBLE") != nullptr
            && ensemble_certified() && sc_force.get_dassp_force_lambda(dassp_lam_force)
            && static_cast<int>(dassp_lam_force.size()) == ucell.nat);
    }
    auto lambda_saved_f = sc_force.get_sc_lambda();
    auto penalty_saved_f = sc_force.get_sc_penalty();
    auto f_en_saved_f = this->pelec->f_en;
    if (polish_dassp_force)
    {
        sc_force.set_lambda(dassp_lam_force);
        sc_force.set_penalty(std::vector<ModuleBase::Vector3<double>>(
            ucell.nat, ModuleBase::Vector3<double>(0.0, 0.0, 0.0)));
        sc_force.sync_dassp_lambda_operator();
        hsolver::HSolverLCAO<TK> hsolver_force(&(this->pv), PARAM.inp.ks_solver);
        hsolver_force.solve(static_cast<hamilt::Hamilt<TK>*>(this->p_hamilt), this->psi[0], this->pelec,
                            *this->dmat.dm, this->chr, PARAM.inp.nspin, false);
        this->dmat.dm->cal_DMR();
        LCAO_domain::dm2rho(this->dmat.dm->get_DMR_vector(),
                            PARAM.inp.nspin, &this->chr);
        this->pelec->f_en = f_en_saved_f;
    }

    fsl.getForceStress(ucell, PARAM.inp.cal_force, PARAM.inp.cal_stress, 
                       PARAM.inp.test_force, PARAM.inp.test_stress,
                       this->gd, this->pv, this->pelec, this->dmat, this->psi,
                       two_center_bundle_, orb_, force, this->scs,
                       this->locpp, this->sf, this->kv,
                       this->pw_rho, this->solvent, this->dftu, this->deepks,
                       this->exx_nao, &ucell.symm);
    if (polish_dassp_force)
    {
        sc_force.set_lambda(lambda_saved_f);
        sc_force.set_penalty(penalty_saved_f);
        sc_force.sync_dassp_lambda_operator();
        this->pelec->f_en = f_en_saved_f;
    }

    // delete RA after cal_force
    this->RA.delete_grid();

    this->have_force = true;

    ModuleBase::timer::end("ESolver_KS_LCAO", "cal_force");
}

template <typename TK, typename TR>
void ESolver_KS_LCAO<TK, TR>::cal_stress(UnitCell& ucell, ModuleBase::matrix& stress)
{
    ModuleBase::TITLE("ESolver_KS_LCAO", "cal_stress");
    ModuleBase::timer::start("ESolver_KS_LCAO", "cal_stress");

    if (!this->have_force)
    {
        ModuleBase::matrix fcs;
        this->cal_force(ucell, fcs);
    }

    // the stress has been calculated in 'cal_force'
    stress = this->scs;
    this->have_force = false;

    ModuleBase::timer::end("ESolver_KS_LCAO", "cal_stress");
}

template <typename TK, typename TR>
void ESolver_KS_LCAO<TK, TR>::after_all_runners(UnitCell& ucell)
{
    ModuleBase::TITLE("ESolver_KS_LCAO", "after_all_runners");
    ModuleBase::timer::start("ESolver_KS_LCAO", "after_all_runners");

    ESolver_KS::after_all_runners(ucell);

    auto* hamilt_lcao = dynamic_cast<hamilt::HamiltLCAO<TK, TR>*>(this->p_hamilt);
    if(!hamilt_lcao)
    {
	    ModuleBase::WARNING_QUIT("ESolver_KS_LCAO::after_all_runners","p_hamilt does not exist");
    }

    ModuleIO::ctrl_runner_lcao<TK, TR>(ucell,
		    PARAM.inp, this->kv, this->pelec, this->dmat, this->pv, this->Pgrid, 
		    this->gd, this->psi, this->chr, hamilt_lcao,
		    this->two_center_bundle_,
		    this->orb_, this->pw_rho, this->pw_rhod,
		    this->sf, this->locpp.vloc, this->exx_nao, this->solvent);


#ifdef __MPI
#ifdef __LCAO
    // Exit BLACS environment for LCAO calculations
    Cblacs_exit(1);
#endif
#endif

    ModuleBase::timer::end("ESolver_KS_LCAO", "after_all_runners");
}

template <typename TK, typename TR>
void ESolver_KS_LCAO<TK, TR>::iter_init(UnitCell& ucell, const int istep, const int iter)
{
    ModuleBase::TITLE("ESolver_KS_LCAO", "iter_init");

    // call iter_init() of ESolver_KS
    ESolver_KS::iter_init(ucell, istep, iter);

    // Branch: the DASSP/dense-lambda inner solver updates the density matrix
    // directly and performs its own KS solve at the end, so it bypasses the
    // Broyden/Pulay density mixing that would otherwise compete with the
    // DASSP update; legacy/unsupported paths keep mixing unchanged.
    if (!(PARAM.inp.sc_mag_switch && PARAM.inp.sc_lambda_strategy == "dassp"
          && PARAM.inp.nspin == 4))
    {
        module_charge::chgmixing_ks_lcao(iter, this->p_chgmix, this->dftu,
          this->dmat.dm->get_DMR_pointer(1)->get_nnr(), PARAM.inp);
    }

    if (iter == 1)
    {
        this->gint_precision_controller_.set_mode(PARAM.inp.gint_precision);
        this->gint_precision_controller_.reset_for_new_scf();
        this->gint_info_->set_exec_precision(this->gint_precision_controller_.current_precision());
        if (PARAM.inp.gint_precision == "mix")
        {
            GlobalV::ofs_running << "\n >> Gint mixed-precision mode: starting SCF with fp32"
                                 << " (will switch to fp64 when drho is small enough)" << std::endl;
            std::cout << " >> NOTICE: Gint grid-integration starts with fp32 (mixed-precision mode)" << std::endl;
        }
        else if (PARAM.inp.gint_precision == "single")
        {
            std::cout << " >> NOTICE: Gint grid-integration runs in fp32 (single-precision mode)" << std::endl;
        }

        if (PARAM.inp.sc_mag_switch)
        {
            spinconstrain::SpinConstrain<TK>& sc = spinconstrain::SpinConstrain<TK>::getScInstance();
            sc.set_subspace_exec_precision(this->gint_precision_controller_.current_precision());
        }
        else if (PARAM.inp.gint_precision == "single")
        {
            GlobalV::ofs_running << "\n >> Gint single-precision mode: using fp32 throughout SCF" << std::endl;
            std::cout << " >> NOTICE: Gint grid-integration uses fp32 throughout SCF (single-precision mode)" << std::endl;
        }
    }

    // mohan update 2012-06-05
    this->pelec->f_en.deband_harris = this->pelec->cal_delta_eband(ucell);

    if (istep == 0 && PARAM.inp.init_wfc == "file")
	{
		int exx_two_level_step = 0;
#ifdef __EXX
		if (GlobalC::exx_info.info_global.cal_exx)
		{
			// the following steps are only needed in the first outer exx loop
			exx_two_level_step
				= GlobalC::exx_info.info_ri.real_number ? 
                  this->exx_nao.exd->two_level_step : this->exx_nao.exc->two_level_step;
		}
#endif
		elecstate::init_dm<TK>(ucell, this->pelec, this->dmat, this->psi, this->chr, iter, exx_two_level_step);
	}

#ifdef __EXX
    // calculate exact-exchange
    if (PARAM.inp.calculation != "nscf")
    {
        if (GlobalC::exx_info.info_ri.real_number)
        {
            this->exx_nao.exd->exx_eachiterinit(istep, ucell, *this->dmat.dm, this->kv, iter);
        }
        else
        {
            this->exx_nao.exc->exx_eachiterinit(istep, ucell, *this->dmat.dm, this->kv, iter);
        }
    }
#endif

    init_dftu_lcao<TK>(istep, iter, PARAM.inp, &(this->dftu), this->dmat.dm, ucell, this->chr.rho, this->pw_rho->nrxx);

#ifdef __MLALGO
    // the density matrixes of DeePKS have been updated in each iter
    this->deepks.ld.set_hr_cal(true);

    // HR in HamiltLCAO should be recalculate
    if (PARAM.inp.deepks_scf)
    {
        this->p_hamilt->refresh();
    }
#endif

    if (PARAM.inp.vl_in_h)
    {
        // update real space Hamiltonian
        this->p_hamilt->refresh();
    }

    // save density matrix DMR for mixing
    if (PARAM.inp.mixing_restart > 0 && PARAM.inp.mixing_dmr && this->p_chgmix->mixing_restart_count > 0)
    {
        this->dmat.dm->save_DMR();
    }
}

template <typename TK, typename TR>
void ESolver_KS_LCAO<TK, TR>::hamilt2rho_single(UnitCell& ucell, int istep, int iter, double ethr)
{
    ModuleBase::TITLE("ESolver_KS_LCAO", "hamilt2rho_single");

    // 1) reset energy
    this->pelec->f_en.eband = 0.0;
    this->pelec->f_en.demet = 0.0;
    bool skip_charge = PARAM.inp.calculation == "nscf" ? true : false;

    // Branch: optional E1 diagnostic comparing the mixed input rho with the
    // density represented by the current DMK/DMR before the DASSP solve.
    if (PARAM.inp.sc_mag_switch && PARAM.inp.sc_lambda_strategy == "dassp"
        && PARAM.inp.nspin == 4 && std::getenv("ABA_DASSP_DIAG_RESID") != nullptr
        && iter > 1 && this->dmat.dm != nullptr)
    {
        const int nrxx = this->chr.rhopw->nrxx;
        std::vector<std::vector<double>> rho_backup(4, std::vector<double>(nrxx));
        for (int is = 0; is < 4; ++is)
        {
            for (int ir = 0; ir < nrxx; ++ir)
            {
                rho_backup[is][ir] = this->chr.rho[is][ir];
            }
        }
        LCAO_domain::dm2rho(this->dmat.dm->get_DMR_vector(), 4, &this->chr);
        double diff_l1 = 0.0;
        for (int is = 0; is < 4; ++is)
        {
            for (int ir = 0; ir < nrxx; ++ir)
            {
                diff_l1 += std::abs(this->chr.rho[is][ir] - rho_backup[is][ir]);
            }
        }
#ifdef __MPI
        Parallel_Reduce::reduce_pool(diff_l1);
#endif
        const double dmr_rho_norm = (PARAM.inp.nelec > 0.0 && this->chr.rhopw->nxyz > 0)
            ? diff_l1 * ucell.omega / static_cast<double>(this->chr.rhopw->nxyz)
                / PARAM.inp.nelec : diff_l1;
        for (int is = 0; is < 4; ++is)
        {
            for (int ir = 0; ir < nrxx; ++ir)
            {
                this->chr.rho[is][ir] = rho_backup[is][ir];
            }
        }
        GlobalV::ofs_running << "[dassp-resid] iter=" << iter
                             << " dmr_rho=" << dmr_rho_norm << "\n";
    }

    // =====================================================================
    // 2) DeltaSpin: inner lambda loop to constrain atomic magnetic moments
    // =====================================================================
    // The DeltaSpin method implements constrained LSDA via Lagrange multipliers:
    //   E'[rho] = E[rho] - sum_i lambda_i . (M_i - M_target_i)
    //
    // The constrained energy functional adds a penalty term that drives each
    // atom's magnetic moment M_i toward its target value M_target_i.
    // The Lagrange multiplier lambda_i acts as a "magnetic force" (eV/uB).
    //
    // Code paths by spin type:
    // ---------------------------------------------------------------
    // nspin=2 (collinear):
    //   - Only z-component of magnetization is constrained (M_z per atom)
    //   - H_delta = lambda_z * sigma_z (diagonal, opposite sign per spin channel)
    //   - DMR: uses switch_dmr(2) -> spin-difference density (rho_up - rho_dn)
    //   - cal_coeff_lambda: coefficients[spin] = +/- lambda_z
    //
    // nspin=4 (non-collinear):
    //   - Full 3D magnetization vector constrained (Mx, My, Mz per atom)
    //   - H_delta = lambda . sigma (full 2x2 Pauli matrix with spin-flip terms)
    //   - DMR: spinor density matrix (2x2 blocks interleaved)
    //   - cal_coeff_lambda: 4 coeffs for 2x2 spinor block
    //
    // direction_only mode:
    //   - Designed for non-collinear: removes parallel lambda component so
    //     only transverse (directional) constraint remains
    //   - CRITICAL: for nspin=2, direction_only projects lambda to ZERO because
    //     the only constrained direction (z) IS the parallel direction.
    //     Therefore direction_only MUST be disabled during Phase 1 BFGS.
    //
    // sc_scf_thr_mode parameter:
    //   - "immediate" (default): lambda loop activates from iter>=2 (for PW basis)
    //   - "threshold": lambda loop activates when drho < sc_scf_thr
    //   - "off": lambda loop never activates (lambda used as constant constraint)
    //   - For "threshold" mode, sc_scf_thr should be 10-100x larger than scf_thr
    //   - mixing_restart is auto-set based on sc_scf_thr_mode
    // =====================================================================
    bool skip_solve = false;
    if (PARAM.inp.sc_mag_switch)
    {
        spinconstrain::SpinConstrain<TK>& sc = spinconstrain::SpinConstrain<TK>::getScInstance();

        if (PARAM.inp.sc_lambda_strategy == "dassp")
        {
            // Branch: DASSP SCF-level single loop. By default (stable) we fall
            // back to the BFGS lambda loop with a printed notice. The
            // experimental density-space Y-step single loop (solve = X-step,
            // Y-step replaces Broyden mixing) is gated behind ABA_DASSP_REAL
            // because it does not yet converge (see the post-solve block and
            // docs/superpowers/specs/2026-12-08-dassp-scf-single-loop-refactor-design.md).
            if (std::getenv("ABA_DASSP_REAL") == nullptr)
            {
                if (iter > 1)
                {
                    sc.set_drho(this->drho);
                    sc.run_dassp_loop(iter - 1);
                    if (!sc.mag_converged())
                    {
                        sc.set_mag_converged(true);
                    }
                    skip_solve = true;
                }
            }
            // else: experimental real single loop -- the solve runs below and
            // the Y-step is applied after it (not skipped).
        }
        else if (PARAM.inp.sc_lambda_strategy == "alm")
        {
            // Branch: ALM single loop -- inject v_con = mu + k(Q-t) into the
            // DeltaSpin operator, advance the outer multiplier mu, and let the
            // normal SCF solve below run under the constraint potential (no
            // skip_solve). The SCF mixing supplies the density-response metric.
            sc.set_drho(this->drho);
            sc.run_alm_scf_step(iter);
        }
        else if (PARAM.inp.sc_lambda_strategy == "linear_scan")
        {
            sc.set_drho(this->drho);
            sc.run_lambda_linear_scan(iter - 1);

            skip_solve = true;
        }
        else if (PARAM.inp.sc_scf_thr_mode == "off")
        {
            // "off" mode: never activate the lambda loop.
            // Lambda values are loaded from STRU and used as constant constraints.
            // Replaces the old convention of setting sc_scf_thr=1e-10.
        }
        else if (PARAM.inp.sc_direction_only && PARAM.inp.nspin == 2)
        {
            // ================================================================
            // Collinear direction_only: two-phase strategy
            // ================================================================
            // For nspin=2, direction_only projection zeroes lambda entirely
            // (see lambda_loop.cpp). The two-phase strategy works around this:
            //
            // Phase 1 (iter 1..sc_dir_phase1_steps): BFGS with direction_only
            //   temporarily disabled, constraining moment MAGNITUDE to target.
            //   skip_solve=true: BFGS inner loop handles diagonalization.
            //
            // Phase 2 (iter > sc_dir_phase1_steps): Lambda decays gradually,
            //   normal SCF runs, system relaxes to magnetic ground state.
            // ================================================================
            if (iter <= PARAM.inp.sc_dir_phase1_steps)
            {
                sc.set_drho(this->drho);
                sc.set_direction_only(false);
                sc.run_lambda_loop(iter - 1);
                sc.set_direction_only(true);
                skip_solve = true;
            }
            else
            {
                if (iter == PARAM.inp.sc_dir_phase1_steps + 1)
                {
                    // Reset mixing at Phase 1->2 transition.
                    // Phase 1 BFGS updates DM directly without charge mixing,
                    // so Broyden history is incompatible with Phase 2 SCF.
                    // Also reset mixing_restart_count and mixing_restart_step
                    // to avoid polluting mixing_dmr logic.
                    this->p_chgmix->mix_reset();
                    this->p_chgmix->mixing_restart_count = 0;
                    this->p_chgmix->mixing_restart_step = PARAM.inp.scf_nmax + 1;
                }

                // Gradual lambda decay: factor = 0.5^(1/3) per step
                // (~halves every 3 steps). Gradual decay avoids discontinuous
                // Hamiltonian change that would cause charge density oscillations.
                int nat = sc.get_nat();
                auto lambda = sc.get_sc_lambda();
                const double DECAY = std::pow(0.5, 1.0 / 3.0);
                for (int ia = 0; ia < nat; ++ia)
                    for (int ic = 0; ic < 3; ++ic)
                        lambda[ia][ic] *= DECAY;
                sc.set_lambda(lambda);
            }
        }
        else if (PARAM.inp.sc_direction_only && PARAM.inp.nspin == 4)
        {
            // Non-collinear direction_only: direction_only projection works
            // correctly for nspin=4 (only removes parallel component, leaving
            // transverse constraint). Use standard sc_scf_thr_mode gate.
            if (PARAM.inp.sc_scf_thr_mode == "immediate")
            {
                if (iter > 1)
                {
                    sc.set_drho(this->drho);
                    sc.run_lambda_loop(iter - 1);
                    if (!sc.mag_converged()) { sc.set_mag_converged(true); }
                    skip_solve = true;
                }
            }
            else // "threshold"
            {
                if (!sc.mag_converged() && this->drho > 0 && this->drho < PARAM.inp.sc_scf_thr)
                {
                    sc.set_drho(this->drho);
                    sc.run_lambda_loop(iter - 1);
                    sc.set_mag_converged(true);
                    skip_solve = true;
                }
                else if (sc.mag_converged())
                {
                    sc.set_drho(this->drho);
                    sc.run_lambda_loop(iter - 1);
                    skip_solve = true;
                }
            }
        }
        else
        {
            // Standard DeltaSpin (no direction_only)
            if (PARAM.inp.sc_scf_thr_mode == "immediate")
            {
                // "immediate" mode: activate lambda loop from iter>=2.
                // iter=1 is skipped because initial wavefunctions are not
                // available to compute initial magnetic moments.
                if (iter > 1)
                {
                    sc.set_drho(this->drho);
                    sc.run_lambda_loop(iter - 1);
                    if (!sc.mag_converged()) { sc.set_mag_converged(true); }
                    skip_solve = true;
                }
            }
            else // "threshold"
            {
                // "threshold" mode: activate when drho < sc_scf_thr.
                // drho > 0 excludes iter=1 where drho has not been computed yet.
                if (!sc.mag_converged() && this->drho > 0 && this->drho < PARAM.inp.sc_scf_thr)
                {
                    sc.set_drho(this->drho);
                    sc.run_lambda_loop(iter - 1);
                    sc.set_mag_converged(true);
                    skip_solve = true;
                }
                else if (sc.mag_converged())
                {
                    sc.set_drho(this->drho);
                    sc.run_lambda_loop(iter - 1);
                    skip_solve = true;
                }
            }
        }

        // Run trace vs DMR diagnostic once near SCF convergence
        if (PARAM.inp.nspin == 2 && PARAM.inp.basis_type == "lcao"
            && this->drho > 0 && this->drho < 1e-3
            && PARAM.inp.sc_acceleration_mode != "off"
            && !sc.local_diag_run_)
        {
            double lambda_ref_ry = 0.0;
            for (int ia = 0; ia < sc.get_nat(); ia++) {
                if (sc.get_constrain()[ia].z != 0) {
                    lambda_ref_ry = sc.get_sc_lambda()[ia].z;
                    break;
                }
            }
            sc.run_trace_vs_dmr_diagnostic(iter - 1, lambda_ref_ry);
            sc.local_diag_run_ = true;
        }
    }

    // =====================================================================
    // 2b) DeltaP: inner lambda loop to constrain atomic polarization
    // =====================================================================
    // The constrained energy functional adds a penalty term with
    // Lagrange multiplier lambda for each atom:
    //   E'[rho] = E[rho] + sum_I lambda_I * (gamma_I - gamma_target_I)
    //
    // The inner loop runs BFGS-CG optimization on lambda within a single
    // SCF iteration, WITHOUT updating the charge density.  This follows
    // the same pattern as DeltaSpin (above).
    // =====================================================================
    if (PARAM.inp.deltap_switch && PARAM.inp.deltap_corr && deltap_scf_initialized_)
    {
        skip_solve = deltap_scf_solver_->inner_loop(this->drho);
    }

    // Real-space weight constraint (phase 2, LCAO): inject the current
    // mu-weighted constraint potential into the dense-grid effective
    // potential before the Hamiltonian is built.  The Veff operator
    // integrates v_eff into H(R) via cal_gint_vl inside the HSolver loop,
    // so H receives exactly the PW-identical operator Σ_α μ_α w_α(r) on
    // the same grid the observable is read from (observable == injection
    // operator by construction).  In the reference phase mu is all zero, so
    // the first SCF stays unconstrained.  Skipped on inner-loop iterations
    // (DeltaSpin/DeltaP) because HSolver does not run there and no
    // Hamiltonian is built.
    if (PARAM.inp.constraint && !skip_solve)
    {
        constraint::ConstraintLoop& cloop
            = constraint::ConstraintLoop::instance();
        cloop.inject_potential_lcao(iter,
                                    this->pelec->pot->get_eff_v());
        // Branch: allocation mode injects sparse K_i kernels in the
        // Hamiltonian operator; keep their multipliers in sync with the
        // loop's most recent observation.
        if (cloop.allocation_mode())
        {
            alloc::AllocConstraintLcao::instance().set_mu_eff(cloop.mu_eff());
        }
    }

    // 3) run Hsolver
    if (!skip_solve)
    {
        hsolver::HSolverLCAO<TK> hsolver_lcao_obj(&(this->pv), PARAM.inp.ks_solver);
        hsolver_lcao_obj.solve(static_cast<hamilt::Hamilt<TK>*>(this->p_hamilt), this->psi[0], this->pelec, *this->dmat.dm, 
          this->chr, PARAM.inp.nspin, skip_charge);
    }
    else
    {
        // Lambda loop updated the density matrix (DM) but not the real-space charge density.
        // HSolver was skipped, so we need to sync rho from DM manually.
        LCAO_domain::dm2rho(this->dmat.dm->get_DMR_vector(), PARAM.inp.nspin, &this->chr);
    }

    // 3b) DASSP single-loop Y-step (experimental, ABA_DASSP_REAL only): after
    // the KS solve (X-step), project the DMK onto the constrained moments so
    // the next Hamiltonian sees the constrained density. This replaces Broyden
    // charge/DMR mixing for the real single loop; by default (stable fallback)
    // it is not taken. NOTE: this naive projection currently does not converge
    // against the still-active Broyden mixing -- a negative-result experiment
    // kept behind the flag for convergence tuning.
    if (PARAM.inp.sc_mag_switch && PARAM.inp.sc_lambda_strategy == "dassp"
        && std::getenv("ABA_DASSP_REAL") != nullptr)
    {
        spinconstrain::SpinConstrain<TK>& sc_dassp
            = spinconstrain::SpinConstrain<TK>::getScInstance();
        sc_dassp.run_dassp_density_step();
        // Re-sync rho from the projected DMR so H(Y) is built from it next iter.
        LCAO_domain::dm2rho(this->dmat.dm->get_DMR_vector(), PARAM.inp.nspin, &this->chr);
    }

    // 4) EXX
#ifdef __EXX
    if (PARAM.inp.calculation != "nscf")
    {
        if (GlobalC::exx_info.info_ri.real_number)
        {
            this->exx_nao.exd->exx_hamilt2rho(*this->pelec, this->pv, iter);
        }
        else
        {
            this->exx_nao.exc->exx_hamilt2rho(*this->pelec, this->pv, iter);
        }
    }
#endif

    // 5) symmetrize the charge density
    Symmetry_rho::symmetrize_rho(PARAM.inp.nspin, this->chr, this->pw_rho, ucell.symm);

    // 6) calculate delta energy
    this->pelec->f_en.deband = this->pelec->cal_delta_eband(ucell);

    // Branch: E1 detailed residual diagnostic (per spin component + dual
    // constraint metrics). Optional to avoid altering normal logging/cost.
    if (PARAM.inp.sc_mag_switch && PARAM.inp.sc_lambda_strategy == "dassp"
        && PARAM.inp.nspin == 4 && std::getenv("ABA_DASSP_DIAG_RESID") != nullptr)
    {
        const int nrxx = this->chr.rhopw->nrxx;
        const double scale = (PARAM.inp.nelec > 0.0 && this->chr.rhopw->nxyz > 0)
            ? ucell.omega / static_cast<double>(this->chr.rhopw->nxyz)
                / PARAM.inp.nelec : 1.0;
        double comp_l1[4] = {0.0, 0.0, 0.0, 0.0};
        for (int is = 0; is < 4; ++is)
        {
            for (int ir = 0; ir < nrxx; ++ir)
            {
                comp_l1[is] += std::abs(this->chr.rho[is][ir]
                                        - this->chr.rho_save[is][ir]);
            }
#ifdef __MPI
            Parallel_Reduce::reduce_pool(comp_l1[is]);
#endif
            comp_l1[is] *= scale;
        }
        spinconstrain::SpinConstrain<TK>& sc_res
            = spinconstrain::SpinConstrain<TK>::getScInstance();
        const double qres_res = sc_res.get_last_dassp_qres();
        const auto& mi_res = sc_res.get_Mi();
        const auto& tgt_res = sc_res.get_target_mag();
        const auto& con_res = sc_res.get_constrain();
        double mi_err_max = 0.0;
        for (size_t ia = 0; ia < mi_res.size(); ++ia)
        {
            if (con_res[ia].x != 0) mi_err_max = std::max(mi_err_max,
                std::abs(mi_res[ia].x - tgt_res[ia].x));
            if (con_res[ia].y != 0) mi_err_max = std::max(mi_err_max,
                std::abs(mi_res[ia].y - tgt_res[ia].y));
            if (con_res[ia].z != 0) mi_err_max = std::max(mi_err_max,
                std::abs(mi_res[ia].z - tgt_res[ia].z));
        }
        GlobalV::ofs_running
            << "[dassp-resid] iter=" << iter
            << " drho=" << this->drho
            << " charge=" << comp_l1[0]
            << " mx=" << comp_l1[1]
            << " my=" << comp_l1[2]
            << " mz=" << comp_l1[3]
            << " qres=" << qres_res
            << " mi_err_max=" << mi_err_max
            << " density_ok=" << ((this->drho < this->scf_thr) ? 1 : 0)
            << " constraint_ok=" << ((qres_res < PARAM.inp.sc_thr) ? 1 : 0)
            << "\n";
    }

    // Branch: optional magnetic-density consistency diagnostic for DASSP.
    // Compare the mixed input spin density (rho_save) against the DASSP
    // constrained output density (rho) to diagnose outer-mixing drift.
    if (PARAM.inp.sc_mag_switch && PARAM.inp.sc_lambda_strategy == "dassp"
        && PARAM.inp.nspin == 4 && std::getenv("ABA_DASSP_DIAG_MAG") != nullptr)
    {
        const double in_mx = this->chr.cal_rho2ne(this->chr.rho_save[1]);
        const double in_my = this->chr.cal_rho2ne(this->chr.rho_save[2]);
        const double in_mz = this->chr.cal_rho2ne(this->chr.rho_save[3]);
        const double out_mx = this->chr.cal_rho2ne(this->chr.rho[1]);
        const double out_my = this->chr.cal_rho2ne(this->chr.rho[2]);
        const double out_mz = this->chr.cal_rho2ne(this->chr.rho[3]);
        GlobalV::ofs_running
            << "[dassp-mag] iter=" << iter
            << " in=(" << in_mx << "," << in_my << "," << in_mz << ")"
            << " out=(" << out_mx << "," << out_my << "," << out_mz << ")"
            << "\n";
    }
}


template <typename TK, typename TR>
void ESolver_KS_LCAO<TK, TR>::iter_finish(UnitCell& ucell, const int istep, int& iter, bool& conv_esolver)
{
    ModuleBase::TITLE("ESolver_KS_LCAO", "iter_finish");

    auto* hamilt_lcao = dynamic_cast<hamilt::HamiltLCAO<TK, TR>*>(this->p_hamilt);

    if(!hamilt_lcao)
    {
        ModuleBase::WARNING_QUIT("ESolver_KS_LCAO::iter_finish","p_hamilt does not exist");
    }

	const std::vector<std::vector<TK>>& dm_vec = this->dmat.dm->get_DMK_vector();

    // 1) calculate the local occupation number matrix and energy correction in DFT+U
    finish_dftu_lcao<TK>(iter, conv_esolver, PARAM.inp, &(this->dftu), ucell, dm_vec, this->kv, this->p_chgmix->get_mixing_beta(), hamilt_lcao);

    // 2) for deepks, calculate delta_e, output labels during electronic steps
    this->deepks.delta_e(ucell, this->kv, this->orb_, this->pv, this->gd, dm_vec, this->pelec->f_en, PARAM.inp);

    // 3) for delta spin
    cal_mi_lcao_wrapper<TK>(iter, PARAM.inp);

    // 3c) DeltaP SCF constraint: compute gamma^I, update lambda
    if (PARAM.inp.deltap_switch && PARAM.inp.deltap_corr)
    {
        if constexpr (std::is_same<TK, std::complex<double>>::value)
        {
            if (!deltap_scf_initialized_)
            {
                deltap_init(ucell);
            }
            if (iter == 1)
            {
                deltap_scf_solver_->reset_ionic_step();
            }
            // The SCF convergence flag is only set later by
            // ESolver_KS::iter_finish (after charge mixing), so evaluate the
            // same drho < scf_thr criterion here for the DeltaP single-point
            // outer-loop secant hook (secant_at_convergence).
            const bool deltap_scf_converged = (this->drho < PARAM.inp.scf_thr);
            deltap_scf_solver_->iter_finish(iter, this->drho, deltap_scf_converged);
            // Phase 0.3-lite: at SCF convergence, freeze the continuity anchor
            // to the converged gamma reading so the next outer-loop SCF run
            // anchors its branch selection to it (not to the per-iteration
            // drifting W_prev_, which locks early iterations onto a wrong
            // branch).  No-op for gamma mode / non-converged iterations.
            if (deltap_scf_converged
                && PARAM.inp.deltap_observable == "operator")
            {
                dp_scf_->freeze_branch_ref();
                // L1.2/L1.3 (2026-08-16): Route A+ applicability gauges —
                // SMO completeness ⟨η⟩ (band/k average and per-band max) and
                // per-atom θ-spread (H_HR proxy error control ∝ λ_I·spread_I,
                // RouteA++ §1.4 推论 1).  Printed once per converged SCF.
                if (GlobalV::MY_RANK == 0)
                {
                    const double eta_avg = dp_scf_->get_last_eta_avg();
                    if (!std::isnan(eta_avg))
                    {
                        const auto& spr = dp_scf_->get_last_spread_I();
                        std::cout << " [DeltaP L1] <eta>=" << std::fixed
                                  << std::setprecision(6) << eta_avg
                                  << " (max " << dp_scf_->get_last_eta_max()
                                  << ") spread_I/atom=(";
                        for (size_t i = 0; i < spr.size(); ++i)
                        {
                            if (i > 0) std::cout << ", ";
                            std::cout << spr[i];
                        }
                        std::cout << ")" << std::endl;
                    }
                }
            }
            // dp_escon is identical on every rank: γ is rank-0-synced by
            // module_deltap (compute_gamma_scf Bcast) and λ by sync_lambda
            // write-back (T1), so the rank-local assignment is consistent.
            this->pelec->f_en.dp_escon = deltap_scf_solver_->state().dp_escon;
        }
    }

    // 3b) direction_only: report magnetic moment status
    if (PARAM.inp.sc_direction_only && PARAM.inp.sc_mag_switch)
    {
        spinconstrain::SpinConstrain<TK>& sc = spinconstrain::SpinConstrain<TK>::getScInstance();
        const int nat = sc.get_nat();
        const auto& Mi = sc.get_Mi();
        const auto& target = sc.get_target_mag();
        const auto& constrain = sc.get_constrain();
        auto lambda = sc.get_sc_lambda();

        double lambda_abs = 0;
        for (int ia = 0; ia < nat; ++ia)
            for (int ic = 0; ic < 3; ++ic)
                if (constrain[ia][ic] != 0)
                    lambda_abs += std::abs(lambda[ia][ic] * ModuleBase::Ry_to_eV);

        GlobalV::ofs_running << " [DS-dir] iter " << iter << "  |lambda|=" << lambda_abs << " eV/uB" << std::endl;
        for (int ia = 0; ia < nat; ++ia)
            for (int ic = 0; ic < 3; ++ic)
                if (constrain[ia][ic] != 0)
                    GlobalV::ofs_running << "   Atom " << ia << " comp " << ic << ": Mi=" << Mi[ia][ic]
                                         << "  T=" << target[ia][ic] << std::endl;
    }

    // Branch: experimental DASSP nspin=4 DMK-space outer mixing. Mixing the
    // constrained density matrix (rather than real-space rho) preserves the
    // linear DASSP moment constraints; dm2rho then keeps rho/H consistent.
    if (PARAM.inp.sc_mag_switch && PARAM.inp.sc_lambda_strategy == "dassp"
        && PARAM.inp.nspin == 4)
    {
        const char* dmk_env = std::getenv("ABA_DASSP_OUTER_DMK");
        const std::string dmk_mode = (dmk_env == nullptr) ? std::string()
                                                          : std::string(dmk_env);
        const bool dmk_enabled = !(dmk_mode.empty() || dmk_mode == "0"
            || dmk_mode == "false" || dmk_mode == "off");
        if (dmk_enabled)
        {
            using dmk_blocks = std::vector<std::vector<TK>>;
            static dmk_blocks dmk_input_prev;
            static std::vector<dmk_blocks> dmk_x_hist;
            static std::vector<dmk_blocks> dmk_f_hist;
            auto& dmk_mutable = this->dmat.dm->get_DMK_vector();
            if (iter == 1)
            {
                dmk_x_hist.clear();
                dmk_f_hist.clear();
                dmk_input_prev = dmk_mutable;
            }
            else if (iter == 2)
            {
                // iter1 is the initial unconstrained KS solve; store its
                // output as the first constrained-step input for iter3.
                dmk_input_prev = dmk_mutable;
            }
            else if (this->drho >= this->scf_thr)
            {
                const char* a_env = std::getenv("ABA_DASSP_OUTER_DMK_ALPHA");
                double alpha_dmk = (a_env == nullptr) ? 0.2 : std::atof(a_env);
                alpha_dmk = std::max(0.0, std::min(1.0, alpha_dmk));
                const bool use_pulay = (dmk_mode == "pulay"
                    || dmk_mode == "pulay_proj");
                const char* nd_env = std::getenv("ABA_DASSP_OUTER_DMK_NDIM");
                int ndim = (nd_env == nullptr) ? 8 : std::atoi(nd_env);
                ndim = std::max(2, std::min(20, ndim));
                dmk_blocks dmk_f = dmk_mutable;
                bool shape_ok = (dmk_input_prev.size() == dmk_f.size());
                if (shape_ok)
                {
                    for (size_t ib = 0; ib < dmk_f.size(); ++ib)
                    {
                        shape_ok = shape_ok
                            && (dmk_input_prev[ib].size() == dmk_f[ib].size());
                    }
                }
                if (shape_ok)
                {
                    for (size_t ib = 0; ib < dmk_f.size(); ++ib)
                    {
                        for (size_t i = 0; i < dmk_f[ib].size(); ++i)
                        {
                            dmk_f[ib][i] = dmk_mutable[ib][i]
                                - dmk_input_prev[ib][i];
                        }
                    }
                    double max_change = 0.0;
                    if (!use_pulay)
                    {
                        for (size_t ib = 0; ib < dmk_mutable.size(); ++ib)
                        {
                            for (size_t i = 0; i < dmk_mutable[ib].size(); ++i)
                            {
                                max_change = std::max(max_change,
                                    std::abs(dmk_f[ib][i]));
                                dmk_input_prev[ib][i] += alpha_dmk * dmk_f[ib][i];
                                dmk_mutable[ib][i] = dmk_input_prev[ib][i];
                            }
                        }
                    }
                    else
                    {
                        dmk_x_hist.push_back(dmk_input_prev);
                        dmk_f_hist.push_back(dmk_f);
                        while (static_cast<int>(dmk_x_hist.size()) > ndim)
                        {
                            dmk_x_hist.erase(dmk_x_hist.begin());
                            dmk_f_hist.erase(dmk_f_hist.begin());
                        }
                        const int m = static_cast<int>(dmk_f_hist.size());
                        auto real_dot = [](const dmk_blocks& a,
                                           const dmk_blocks& b) -> double {
                            double s = 0.0;
                            for (size_t ib = 0; ib < a.size(); ++ib)
                            {
                                for (size_t i = 0; i < a[ib].size(); ++i)
                                {
                                    if constexpr (std::is_same<TK, std::complex<double>>::value)
                                    {
                                        s += std::real(std::conj(a[ib][i]) * b[ib][i]);
                                    }
                                    else
                                    {
                                        s += a[ib][i] * b[ib][i];
                                    }
                                }
                            }
                            return s;
                        };
                        double diag_max = 1e-30;
                        for (int i = 0; i < m; ++i)
                        {
                            diag_max = std::max(diag_max,
                                std::abs(real_dot(dmk_f_hist[i], dmk_f_hist[i])));
                        }
                        const double reg = 1e-10 * diag_max;
                        std::vector<std::vector<double>> a(m + 1,
                            std::vector<double>(m + 2, 0.0));
                        for (int i = 0; i < m; ++i)
                        {
                            for (int j = 0; j < m; ++j)
                            {
                                a[i][j] = real_dot(dmk_f_hist[i], dmk_f_hist[j]);
                            }
                            a[i][i] += reg;
                            a[i][m] = 1.0;
                            a[m][i] = 1.0;
                        }
                        a[m][m] = 0.0;
                        a[m][m + 1] = 1.0;
                        bool solved = true;
                        for (int col = 0; col <= m; ++col)
                        {
                            int pivot = col;
                            for (int row = col + 1; row <= m; ++row)
                            {
                                if (std::abs(a[row][col]) > std::abs(a[pivot][col]))
                                {
                                    pivot = row;
                                }
                            }
                            if (std::abs(a[pivot][col]) < 1e-14)
                            {
                                solved = false;
                                break;
                            }
                            if (pivot != col) { std::swap(a[pivot], a[col]); }
                            const double inv = 1.0 / a[col][col];
                            for (int j = col; j <= m + 1; ++j) { a[col][j] *= inv; }
                            for (int row = 0; row <= m; ++row)
                            {
                                if (row == col) { continue; }
                                const double factor = a[row][col];
                                if (std::abs(factor) < 1e-30) { continue; }
                                for (int j = col; j <= m + 1; ++j)
                                {
                                    a[row][j] -= factor * a[col][j];
                                }
                            }
                        }
                        if (!solved)
                        {
                            // Branch: fall back to damped step if Pulay system
                            // is singular.
                            for (size_t ib = 0; ib < dmk_mutable.size(); ++ib)
                            {
                                for (size_t i = 0; i < dmk_mutable[ib].size(); ++i)
                                {
                                    max_change = std::max(max_change,
                                        std::abs(dmk_f[ib][i]));
                                    dmk_input_prev[ib][i] += alpha_dmk * dmk_f[ib][i];
                                    dmk_mutable[ib][i] = dmk_input_prev[ib][i];
                                }
                            }
                        }
                        else
                        {
                            std::vector<double> coeff(m, 0.0);
                            for (int i = 0; i < m; ++i) { coeff[i] = a[i][m + 1]; }
                            for (size_t ib = 0; ib < dmk_mutable.size(); ++ib)
                            {
                                for (size_t i = 0; i < dmk_mutable[ib].size(); ++i)
                                {
                                    TK xmix(0.0);
                                    TK fmix(0.0);
                                    for (int j = 0; j < m; ++j)
                                    {
                                        xmix += coeff[j] * dmk_x_hist[j][ib][i];
                                        fmix += coeff[j] * dmk_f_hist[j][ib][i];
                                    }
                                    const TK xnew = xmix + alpha_dmk * fmix;
                                    max_change = std::max(max_change,
                                        std::abs(xnew - dmk_mutable[ib][i]));
                                    dmk_input_prev[ib][i] = xnew;
                                    dmk_mutable[ib][i] = xnew;
                                }
                            }
                        }
                    }
                    this->dmat.dm->cal_DMR();
                    LCAO_domain::dm2rho(this->dmat.dm->get_DMR_vector(),
                                        PARAM.inp.nspin, &this->chr);
                    for (int is = 0; is < PARAM.inp.nspin; ++is)
                    {
                        this->chr.rhopw->real2recip(this->chr.rho[is],
                                                    this->chr.rhog[is]);
                    }
                    GlobalV::ofs_running
                        << "[dassp-dmk] iter=" << iter
                        << " mode=" << dmk_mode
                        << " alpha=" << alpha_dmk
                        << " max_change=" << max_change << "\n";
                }
            }
        }
    }

    // call iter_finish() of ESolver_KS, where band gap is printed,
    // eig and occ are printed, magnetization is calculated,
    // charge mixing is performed, potential is updated, 
    // HF and kS energies are computed, meta-GGA, Jason and restart
    ESolver_KS::iter_finish(ucell, istep, iter, conv_esolver);

    // Branch: DASSP nspin=4 joint outer diagnostic. Keep density and
    // constraint residuals separate so a converged constraint subproblem is
    // never mistaken for SCF convergence in the running log.
    if (PARAM.inp.sc_mag_switch && PARAM.inp.sc_lambda_strategy == "dassp"
        && PARAM.inp.nspin == 4)
    {
        spinconstrain::SpinConstrain<TK>& sc_diag
            = spinconstrain::SpinConstrain<TK>::getScInstance();
        const double qres_diag = sc_diag.get_last_dassp_qres();
        const bool density_ok = (this->drho < this->scf_thr);
        const bool constraint_ok = (qres_diag < PARAM.inp.sc_thr);
        const auto& lam_diag = sc_diag.get_sc_lambda();
        double lam_max_diag = 0.0;
        for (const auto& lv : lam_diag)
        {
            lam_max_diag = std::max(lam_max_diag, std::abs(lv.x));
            lam_max_diag = std::max(lam_max_diag, std::abs(lv.y));
            lam_max_diag = std::max(lam_max_diag, std::abs(lv.z));
        }
        double j_fro_diag = 0.0;
        if (sc_diag.get_dassp_dense_J_valid())
        {
            for (const auto& row : sc_diag.get_dassp_dense_J_cache())
            {
                for (double v : row)
                {
                    j_fro_diag += v * v;
                }
            }
            j_fro_diag = std::sqrt(j_fro_diag);
        }
        GlobalV::ofs_running
            << "[dassp-outer] iter=" << iter
            << " drho=" << this->drho
            << " qres=" << qres_diag
            << " density_ok=" << (density_ok ? 1 : 0)
            << " constraint_ok=" << (constraint_ok ? 1 : 0)
            << " lam_max=" << lam_max_diag
            << " j_fro=" << j_fro_diag
            << "\n";
    }
    // Real-space weight constraint (phase 2, LCAO): read the constraint
    // charges from the mixed density and run the outer-loop bookkeeping
    // (reference recording / M4 secant step / audit line), mirroring the PW
    // channel.  The hook may override conv_esolver to keep the SCF running
    // until the constraint converges or fuses (two-stage gating, DeltaP
    // lineage).
    if (PARAM.inp.constraint)
    {
        constraint::ConstraintLoop& cloop
            = constraint::ConstraintLoop::instance();
        // Branch: S3 reads the target-space n_T/m_T from the DMR instead of
        // the Becke grid charges.  The adapter is built on the first finished
        // SCF iteration, after the overlap operator has populated S(R).
        if (cloop.allocation_mode())
        {
            // Branch A: collinear real Gamma-only allocation adapter.
            if constexpr (std::is_same<TR, double>::value)
            {
                alloc::AllocConstraintLcao& astate
                    = alloc::AllocConstraintLcao::instance();
                std::string alloc_error;
                // Branch: first observed iteration builds the geometry-fixed
                // target spaces and K_i kernels from the current S(R).
                if (!astate.active())
                {
                    const constraint::WeightGrid& wg = cloop.weight_grid();
                    const std::vector<std::vector<double>>& cw
                        = wg.constraint_weights();
                    const std::vector<std::vector<int>>& atoms
                        = wg.constraint_atoms();
                    // Branch: a failed target/kernel build must abort rather
                    // than observe an empty allocation state.
                    if (!astate.build(ucell, *hamilt_lcao->getSR(),
                                      *hamilt_lcao->getHR(), cw, atoms,
                                      this->gint_info_.get(), &this->pv,
                                      PARAM.inp.constraint_alloc_target_l,
                                      1e-10, alloc_error))
                    {
                        ModuleBase::WARNING_QUIT(
                            "ESolver_KS_LCAO::iter_finish", alloc_error);
                    }
                    std::vector<double> sign_up;
                    std::vector<double> sign_down;
                    sign_up.reserve(cloop.channels().size());
                    sign_down.reserve(cloop.channels().size());
                    for (const constraint::ChannelProfile& chan
                         : cloop.channels())
                    {
                        sign_up.push_back(chan.inj_up);
                        sign_down.push_back(chan.inj_dn);
                    }
                    astate.set_injection_signs(sign_up, sign_down);
                }
                std::vector<const hamilt::HContainer<double>*> dmr_channels;
                for (auto* dmr : this->dmat.dm->get_DMR_vector())
                {
                    dmr_channels.push_back(dmr);
                }
                std::vector<double> n_alloc;
                std::vector<double> m_alloc;
                // Branch: a trace/layout failure would silently mix kernels
                // and DMR channels, so it must abort the SCF.
                if (!astate.project_allocations(
                        dmr_channels, PARAM.inp.nspin, n_alloc, m_alloc,
                        alloc_error))
                {
                    ModuleBase::WARNING_QUIT(
                        "ESolver_KS_LCAO::iter_finish", alloc_error);
                }
                cloop.observe_allocation(iter, n_alloc, m_alloc);
                astate.set_mu_eff(cloop.mu_eff());
            }
            // Branch B: non-collinear nspin=4 (complex spinor H/S storage,
            // real Pauli DMR).  Only the single-Gamma fixed-vector closure
            // reaches this branch; before_scf/config reject everything else.
            else if constexpr (std::is_same<TR, std::complex<double>>::value)
            {
                // Guard: this compile-time complex branch is only valid for
                // the non-collinear representation.
                if (PARAM.inp.nspin != 4)
                {
                    ModuleBase::WARNING_QUIT(
                        "ESolver_KS_LCAO::iter_finish",
                        "complex allocation storage is only defined for "
                        "nspin = 4");
                }
                alloc::AllocSpinConstraintLcao& astate
                    = alloc::AllocSpinConstraintLcao::instance();
                std::string alloc_error;
                // Branch: first observed iteration builds the scalar target
                // space, W_i and the spinor kernels from the current S(R).
                if (!astate.active())
                {
                    const constraint::WeightGrid& wg = cloop.weight_grid();
                    const std::vector<std::vector<double>>& cw
                        = wg.constraint_weights();
                    const std::vector<std::vector<int>>& atoms
                        = wg.constraint_atoms();
                    if (!astate.build(ucell, *hamilt_lcao->getSR(),
                                      *hamilt_lcao->getHR(), cw, atoms,
                                      cloop.kinds(), cloop.mu_vec(),
                                      this->gint_info_.get(), &this->pv,
                                      PARAM.inp.constraint_alloc_target_l,
                                      1e-10, alloc_error))
                    {
                        ModuleBase::WARNING_QUIT(
                            "ESolver_KS_LCAO::iter_finish", alloc_error);
                    }
                }
                else if (!astate.set_lambda(cloop.mu_vec(), alloc_error))
                {
                    ModuleBase::WARNING_QUIT(
                        "ESolver_KS_LCAO::iter_finish", alloc_error);
                }
                std::vector<const hamilt::HContainer<double>*> dmr_channels;
                for (auto* dmr : this->dmat.dm->get_DMR_vector())
                {
                    dmr_channels.push_back(dmr);
                }
                std::vector<double> n_alloc;
                std::vector<ModuleBase::Vector3<double>> m_alloc;
                if (!astate.project(ucell, dmr_channels, n_alloc, m_alloc,
                                    alloc_error))
                {
                    ModuleBase::WARNING_QUIT(
                        "ESolver_KS_LCAO::iter_finish", alloc_error);
                }
                cloop.observe_allocation_spin(iter, n_alloc, m_alloc);
            }
        }
        else
        {
            // Branch: legacy grid-density constraints keep the Becke read-out.
            cloop.observe(iter, this->chr.rho, PARAM.inp.nspin, conv_esolver);
        }
        // Energy branch guard input: the plain KS total energy of this SCF
        // iteration (etot still carries the cc_escon of the PREVIOUS outer
        // step, so subtract it to hand over a constraint-correction-free
        // value).  No-op unless constraint_branch_tol > 0.
        cloop.set_scf_energy(this->pelec->f_en.etot
                             - this->pelec->f_en.cc_escon);
        // II-1b instrument: hand the on-site projected moment of every atom
        // (DFT+U occupation trace difference) to the audit line, so it can be
        // read next to the Becke-weighted q.  Only meaningful with DFT+U on;
        // otherwise the audit line stays exactly as before.
        if (PARAM.inp.dft_plus_u)
        {
            std::vector<double> onsite_moments(ucell.nat, 0.0);
            for (int iat = 0; iat < ucell.nat; ++iat)
            {
                onsite_moments[iat] = this->dftu.onsite_moment(ucell, iat);
            }
            cloop.set_onsite_moments(onsite_moments);
        }
        // Dual-iteration schedule (plan 2026-09-11-dual-iteration-strategy.md):
        // under constraint_mu_schedule=inner, update mu in-SCF once drho has
        // dropped below constraint_inner_thr.  A true return means mu changed,
        // so the charge-mixing history (Broyden/DIIS cache) now describes a
        // fixed-point map that no longer exists: reset it before the SCF
        // continues.  Under the default OUTER schedule the hook is inert and
        // no reset happens (legacy behaviour byte-for-byte).
        if (cloop.on_iteration(iter, this->drho))
        {
            this->p_chgmix->mix_reset();
        }
        cloop.on_scf_converged(iter, conv_esolver);
        // M3 C2: a rejected trust trial rolled mu back to a previous
        // fixed-point map; the mixing history built for the rejected mu is
        // stale, so reset it once before the next SCF iteration.
        if (cloop.consume_trust_rollback())
        {
            this->p_chgmix->mix_reset();
        }
        // Refresh the total energy with the constraint output correction.
        // Allocation mode subtracts only mu.target because eband already
        // contains mu.Q; the legacy path keeps the audited functional.
        this->pelec->f_en.cc_escon = cloop.output_energy_correction();
        if (cloop.enabled())
        {
            this->pelec->f_en.calculate_etot();
        }
        // M3b runtime audit (Task 2.6): once per geometry, when the outer
        // loop reaches its final state, cross-check the matrix-level
        // observable Tr[W^alpha . DM] (W built by the Gint vlocal kernel)
        // against the grid observable int w_alpha rho dr that the loop
        // reports.  The two paths share the same weight field and grid by
        // construction, so any non-negligible deviation is a wiring bug.
        if (!constraint_audit_done_ && cloop.enabled() && cloop.done())
        {
            constraint_audit_done_ = true;
            // Branch: allocation mode observes Tr[K_i DMR], not the legacy
            // Tr[W_i DMR], so the M3b grid-weight comparison would compare
            // two different observables.  State that explicitly instead of
            // printing a meaningless nonzero "wiring error".
            if (cloop.allocation_mode())
            {
                GlobalV::ofs_running
                    << "[constraint] M3b runtime audit: SKIPPED in allocation "
                       "mode (the observable is Tr[K_i.DMR], not Tr[W_i.DMR])\n";
            }
            else
            {
                // Branch: legacy grid constraints retain the exact matrix/grid
                // cross-check, which shares the same observable by design.
                std::vector<std::vector<double>> cw;
                const constraint::WeightGrid& wg = cloop.weight_grid();
                cw.reserve(wg.nconstraint());
                for (int a = 0; a < wg.nconstraint(); ++a)
                {
                    cw.push_back(wg.constraint_weight(a));
                }
                // Channel -> DM mode: charge reads the total density matrix,
                // spin reads the magnetization density matrix (m = up - dn),
                // mirroring the observable the loop observes.
                const bool spin = (cloop.type() == "spin");
                if (PARAM.inp.nspin == 2)
                {
                    this->dmat.dm->switch_dmr(spin ? 2 : 1);
                }
                const hamilt::HContainer<double>* dmr
                    = this->dmat.dm->get_DMR_pointer(1);
                // The matrix trace represents only the density-weight term.
                // A dipole coordinate also carries a rank-independent ionic
                // offset in Q; subtract it before the cross-check (zero for all
                // historical charge/spin constraints).
                std::vector<double> q_grid = cloop.charges();
                for (size_t a = 0; a < q_grid.size(); ++a)
                {
                    q_grid[a] -= wg.observable_offset(static_cast<int>(a));
                }
                const double dev = constraint::ConstraintInjectLCAO::
                    audit_weighted_trace(cw, this->gint_info_.get(), dmr,
                                         q_grid, &this->pv);
                if (PARAM.inp.nspin == 2)
                {
                    this->dmat.dm->switch_dmr(0);
                }
                // Branch: a negative return marks an unsupported layout or
                // count mismatch, not a numerical residual.
                if (dev < 0.0)
                {
                    GlobalV::ofs_running
                        << "[constraint] M3b runtime audit: SKIPPED "
                           "(W/DM layout or count mismatch)" << std::endl;
                }
                else
                {
                    GlobalV::ofs_running
                        << "[constraint] M3b runtime audit: max |Tr[W.DM] - "
                           "int w rho| = " << std::setprecision(12) << dev
                        << " e" << std::endl;
                }
            }
        }
    }
    // Route A+ fixed-geometry outer loop (scf + deltap_outer_nmax > 0): the
    // secant updated t_Γ at the previous convergence but |γ−t_γ| is still
    // above tolerance — continue the SCF loop with the new proxy target
    // instead of terminating the run.  The H_c change re-disturbs drho, so
    // the next DeltaP secant fires at the next convergence crossing.
    if (PARAM.inp.deltap_switch && PARAM.inp.deltap_corr
        && deltap_scf_solver_->consume_outer_redrive())
    {
        conv_esolver = false;
    }
    const bool precision_switched = this->gint_precision_controller_.update_after_iteration(this->drho, this->scf_thr);
    this->gint_info_->set_exec_precision(this->gint_precision_controller_.current_precision());
    if (precision_switched)
    {
        GlobalV::ofs_running << "\n >> Gint precision switched: fp32 -> fp64 (drho = "
                             << this->drho << ")" << std::endl;
        std::cout << " >> NOTICE: Gint grid-integration precision switched from fp32 to fp64" << std::endl;
    }

    if (PARAM.inp.sc_mag_switch)
    {
        spinconstrain::SpinConstrain<TK>& sc = spinconstrain::SpinConstrain<TK>::getScInstance();
        sc.set_subspace_exec_precision(this->gint_precision_controller_.current_precision());
    }

    // mix density matrix if mixing_restart + mixing_dmr + not first
    // mixing_restart at every iter except the last iter
    if(iter != PARAM.inp.scf_nmax && !conv_esolver)
    {
        if (PARAM.inp.mixing_restart > 0 && this->p_chgmix->mixing_restart_count > 0 && PARAM.inp.mixing_dmr)
        {
            this->p_chgmix->mix_dmr(this->dmat.dm);
        }
    }

    // control the output related to the finished iteration
    ModuleIO::ctrl_iter_lcao<TK, TR>(ucell, PARAM.inp, this->kv, this->pelec, *this->dmat.dm,
      this->pv, this->gd, this->psi, this->chr, this->p_chgmix, 
      hamilt_lcao, this->orb_, this->deepks, 
      this->exx_nao, iter, istep, conv_esolver, this->scf_ene_thr);
}

template <typename TK, typename TR>
void ESolver_KS_LCAO<TK, TR>::after_scf(UnitCell& ucell, const int istep, const bool conv_esolver)
{
    ModuleBase::TITLE("ESolver_KS_LCAO", "after_scf");
    ModuleBase::timer::start("ESolver_KS_LCAO", "after_scf");

    auto* hamilt_lcao = dynamic_cast<hamilt::HamiltLCAO<TK, TR>*>(this->p_hamilt);

    if(!hamilt_lcao)
    {
        ModuleBase::WARNING_QUIT("ESolver_KS_LCAO::after_scf","p_hamilt does not exist");
    }

    if (PARAM.inp.out_elf[0] > 0)
	{
		LCAO_domain::dm2tau(this->dmat.dm->get_DMR_vector(), PARAM.inp.nspin, this->pelec->charge);
	}

    //! 1) call after_scf() of ESolver_KS
    ESolver_KS::after_scf(ucell, istep, conv_esolver);

    // S2 unified-allocation read-out.  This is a pure diagnostic hook: it
    // reads the already converged DMR/S(R) and the current density, never
    // changes the constraint potential or the SCF state.  The default-off
    // branch must not emit anything, preserving historical logs byte-for-byte.
    if (PARAM.inp.constraint && PARAM.inp.constraint_alloc_switch
        && PARAM.inp.constraint_alloc_report)
    {
        constraint::ConstraintLoop& cloop
            = constraint::ConstraintLoop::instance();
        // Branch: report only after the constraint loop has built its shared
        // per-atom weight field; otherwise there is no n/m partition to read.
        if (!cloop.enabled())
        {
            if (GlobalV::MY_RANK == 0)
            {
                GlobalV::ofs_running
                    << "[constraint] ALLOC skipped frame=" << istep
                    << " reason=\"constraint loop is not initialized\"\n";
            }
        }
        else if constexpr (std::is_same<TR, double>::value)
        {
            std::vector<const hamilt::HContainer<double>*> dmr_channels;
            for (auto* dmr : this->dmat.dm->get_DMR_vector())
            {
                dmr_channels.push_back(dmr);
            }
            const alloc::LcaoAllocReport report = alloc::report_lcao_alloc(
                ucell, *hamilt_lcao->getSR(), dmr_channels,
                cloop.weight_grid(), this->chr.rho, PARAM.inp.nspin,
                PARAM.inp.nelec, istep,
                PARAM.inp.constraint_alloc_target_l);
            if (GlobalV::MY_RANK == 0)
            {
                alloc::print_lcao_alloc_report(report, GlobalV::ofs_running);
            }
        }
        else
        {
            // Branch: the S2 read-out is wired for the real (double) DMR
            // storage used by the production LCAO path.  Complex-TR EXX
            // storage is outside this observation stage.
            if (GlobalV::MY_RANK == 0)
            {
                GlobalV::ofs_running
                    << "[constraint] ALLOC skipped frame=" << istep
                    << " reason=\"S2 LCAO report requires real DMR storage\"\n";
            }
        }
    }

    //! 2) output of lcao every few ionic steps
    ModuleIO::ctrl_scf_lcao<TK, TR>(ucell,
            PARAM.inp, this->kv, this->pelec, this->dmat.dm, this->pv,
            this->gd, this->psi, hamilt_lcao, this->dftu, this->two_center_bundle_,
            this->orb_, this->pw_wfc, this->pw_rho, this->pw_big, this->sf,
            this->rdmft_solver, this->deepks, this->exx_nao,
            this->conv_esolver, this->scf_nmax_flag, istep);

    // Real-space weight constraint (phase 2, LCAO): final audit report.
    if (PARAM.inp.constraint)
    {
        constraint::ConstraintLoop::instance().final_report();
    }

    //! 3) Clean up RA, which is used to serach for adjacent atoms
    if (!PARAM.inp.cal_force && !PARAM.inp.cal_stress)
    {
        this->RA.delete_grid();
    }

    ModuleBase::timer::end("ESolver_KS_LCAO", "after_scf");
}

template <typename TK, typename TR>
void ESolver_KS_LCAO<TK, TR>::deltap_init(UnitCell& ucell)
{
    // Branch A: build Wilson-loop infrastructure (first call only).
    // Build orb_onsite if not already built.
    if (!two_center_bundle_.overlap_orb_onsite)
    {
        two_center_bundle_.build_orb_onsite(PARAM.inp.deltap_rm);
        two_center_bundle_.tabulate();
    }
    // Build position matrix and berry overlap calculators.
    r_overlap_scf_ = std::make_unique<cal_r_overlap_R>();
    r_overlap_scf_->init(ucell, pv, orb_);
    berry_ovl_scf_ = std::make_unique<unkOverlap_lcao>();
    berry_ovl_scf_->init(ucell, kv.get_nkstot(), orb_);
    berry_ovl_scf_->cal_R_number(ucell, gd);
    berry_ovl_scf_->cal_orb_overlap(ucell);
    // Create the DeltaP numerical object.
    dp_scf_ = std::make_unique<deltap::DeltaP>();
    auto* dp = dp_scf_.get();
    dp->init(ucell, gd, kv,
              two_center_bundle_.overlap_orb_onsite.get(),
              two_center_bundle_.overlap_orb.get(),
              two_center_bundle_.overlap_onsite_onsite.get(),
              orb_.cutoffs(),
              PARAM.inp.deltap_rm, PARAM.inp.deltap_gdir,
              &pv, r_overlap_scf_.get(), berry_ovl_scf_.get());
    dp->load_branch();
    dp->init_inner_loop();

    // Snapshot INPUT into the basis-independent SCF state machine.
    deltap_scf::DeltapParams p;
    p.nat = ucell.nat;
    p.gdir = PARAM.inp.deltap_gdir;
    p.inner_thr = PARAM.inp.deltap_inner_thr;
    p.lambda_step = PARAM.inp.deltap_lambda_step;
    p.lambda_mixing = PARAM.inp.deltap_lambda_mixing;
    p.lambda_init = PARAM.inp.deltap_lambda_init;
    p.conv_thr = PARAM.inp.deltap_conv_thr;
    p.nscf = PARAM.inp.deltap_inner_nmax;
    p.inner_scheme = PARAM.inp.deltap_inner_scheme;
    p.total_mode = (PARAM.inp.deltap_constraint_mode == "total");
    p.target_file = PARAM.inp.deltap_target_file;
    p.constraint_matrix_file = PARAM.inp.deltap_constraint_matrix;
    p.observable_mode = PARAM.inp.deltap_observable;
    // T-6' (EFC L3.1): the constraint operator in operator mode is either
    // the τ_α·P̂ geometric proxy (historical Route A+) or the exact Ô_w =
    // θ_n·P̂ weight-channel operator.  Legacy gamma mode is locked to proxy
    // (its Hamiltonian path predates Route A+; zero regression).
    p.operator_mode = (PARAM.inp.deltap_observable == "operator")
                          ? PARAM.inp.deltap_operator_mode
                          : "proxy";
    // Legacy gamma mode is LOCKED to gamma-drive (its λ residual is built on
    // the target-aware γ report — the load-bearing wall; the Route A+ drive
    // switch is operator-mode-only, zero regression).
    p.drive = (PARAM.inp.deltap_observable == "operator") ? PARAM.inp.deltap_drive
                                                          : "gamma";
    // Route A+ outer-loop secant: single-point runs update t_Γ once at SCF
    // convergence (iter_finish); relax runs update at each new ionic step
    // (reset_ionic_step).
    p.secant_at_convergence = (PARAM.inp.calculation == "scf");
    p.secant_enabled = (PARAM.inp.deltap_secant == "on");
    p.proxy_target_file = PARAM.inp.deltap_proxy_target_file;
    p.outer_nmax = PARAM.inp.deltap_outer_nmax;
    p.outer_thr = PARAM.inp.deltap_outer_thr;
    p.constrain = ucell.get_dp_constrain();

    // STRU-based per-atom targets (DeltaSpin-style keywords).  Used only when
    // no target file is given; the state machine loads the file in init().
    if (p.target_file.empty())
    {
        p.target = ucell.get_dp_target();
        bool has_any_target = false;
        for (int iat = 0; iat < ucell.nat; ++iat)
            if (p.constrain[iat] != 0 && p.target[iat] != 0.0)
                has_any_target = true;
        // Report the STRU-target load once on the root rank only.  (Historical
        // code printed a contradictory "No targets" line on non-root ranks —
        // dangling-else bug; R4 cleanup.)
        if (has_any_target && GlobalV::MY_RANK == 0)
            std::cout << " [DeltaP] Loaded targets from STRU (dp_target/dp_constrain)" << std::endl;
        // No target anywhere (no file, STRU dp_target all unset/zero):
        // leave p.target EMPTY so the run is genuinely free.  Without this,
        // get_dp_target() returns an all-zero {0,0,0} vector, and the λ
        // update residual gate (!tgt.empty()) treats it as a "constrain
        // Γ → 0" target — the free run silently drives λ ≠ 0 and
        // contaminates the relax forces (root cause of the old "F_H1z
        // 限制" misattribution in 4.1; fixed 2026-08-17, Stage 4.3).
        if (!has_any_target)
            p.target.clear();
    }
    // When no target is specified, p.target is now truly empty (see above).
    // This allows ground-state γ determination without target-aware branch
    // selection, while the constraint (deltap_corr=1) still applies the
    // Hamiltonian correction with the current (possibly zero) λ.

    deltap_scf_solver_->init(p, deltap_make_backend(ucell));

    // Sync targets / constraint matrix into the DeltaP numerical object for
    // target-aware branch selection.
    dp->set_target_gamma(deltap_scf_solver_->params().target);
    // Phase 0.3-lite branch anchor: Route A+ operator mode reads γ on a
    // branch-continuous anchor (previous measurement / branch.dat, INPUT
    // deltap_branch_anchor); legacy gamma mode is LOCKED to the target-aware
    // selection (its λ residual is built on γ_report — the load-bearing wall
    // must not change, zero regression).
    const std::string branch_anchor
        = (PARAM.inp.deltap_observable == "operator") ? PARAM.inp.deltap_branch_anchor
                                                      : "target";
    dp->set_branch_anchor(branch_anchor);
    // T-6' (EFC L3.1): the constraint operator in operator mode is either
    // the τ_α·P̂ geometric proxy (historical Route A+) or the exact Ô_w =
    // θ_n·P̂ weight-channel operator.  Legacy gamma mode is locked to proxy
    // (its Hamiltonian path predates Route A+; zero regression).
    dp->set_operator_mode((PARAM.inp.deltap_observable == "operator")
                              ? PARAM.inp.deltap_operator_mode
                              : "proxy");
    // T-9' branch-state write guard: multi-geometry / FD runs keep the
    // calibrated deltap_branch.dat reference (silent overwrite broke A/B
    // comparability twice: 07-30, T4a).
    dp->set_branch_write(PARAM.inp.deltap_branch_write);
    // Phase 0.3-lite frozen continuity anchor: seeded at init by the
    // dp->load_branch() call above (load_branch mirrors into ref_gamma_), so
    // the lambda=0 first measurement anchors to the natural gamma reference
    // of a previous converged run instead of following t_gamma (T4a branch
    // hopping, 2026-08-05).  Legacy gamma mode (target anchor) never reads
    // ref_gamma_ — zero regression.
    if (!deltap_scf_solver_->params().C.empty())
        dp->set_constraint_matrix(deltap_scf_solver_->params().C, deltap_scf_solver_->params().t);

    deltap_scf_initialized_ = true;
}

template <typename TK, typename TR>
typename deltap_scf::DeltapScfSolver::Backend ESolver_KS_LCAO<TK, TR>::deltap_make_backend(UnitCell& ucell)
{
    auto* hamilt_lcao = dynamic_cast<hamilt::HamiltLCAO<TK, TR>*>(this->p_hamilt);
    if (!hamilt_lcao)
    {
        ModuleBase::WARNING_QUIT("ESolver_KS_LCAO::deltap_init", "p_hamilt does not exist");
    }
    auto* dp_op = hamilt_lcao->get_dp_operator();
    if (!dp_op)
    {
        ModuleBase::WARNING_QUIT("ESolver_KS_LCAO::deltap_init",
            "dp_operator is null but deltap_corr=1");
    }
    auto* dp = dp_scf_.get();
    const int alpha = PARAM.inp.deltap_gdir - 1;

    // Resolve the DeltaP operator from the *current* p_hamilt on every call.
    // p_hamilt (and its operator) is rebuilt at each ionic step
    // (before_scf), so a pointer captured here would dangle after step 1
    // (B-5 use-after-free, observed as bad_alloc in relax step 2).
    auto get_dp_op = [this]() -> hamilt::DeltaPOperator<TK, TR>* {
        auto* hamilt_lcao = dynamic_cast<hamilt::HamiltLCAO<TK, TR>*>(this->p_hamilt);
        return hamilt_lcao ? hamilt_lcao->get_dp_operator() : nullptr;
    };

    deltap_scf::DeltapScfSolver::Backend b;
    b.set_lambda = [get_dp_op](const std::vector<double>& lam) {
        auto* op = get_dp_op();
        if (op != nullptr) op->set_lambda(lam);
    };
    b.get_lambda = [get_dp_op]() {
        auto* op = get_dp_op();
        return op != nullptr ? op->get_lambda() : std::vector<double>();
    };
    // DeltaP gamma / HK-correction calls are complex<double>-only (multi-k);
    // the branches are discarded for the real instantiation.
    if constexpr (std::is_same<TK, std::complex<double>>::value)
    {
        b.compute_gamma = [this, dp, alpha, &ucell]() {
            dp->compute_gamma_scf(ucell, this->psi, this->pelec);
            const auto& g = dp->get_results().gamma_I;
            std::vector<double> out(g.size());
            for (size_t i = 0; i < g.size(); ++i)
                out[i] = g[i][alpha];
            return out;
        };
        b.compute_gamma_raw = [dp, alpha]() {
            const auto& r = dp->get_results().gamma_I_raw;
            if (r.empty())
                return std::vector<double>();
            std::vector<double> out(r.size());
            for (size_t i = 0; i < r.size(); ++i)
                out[i] = r[i][alpha];
            return out;
        };
        // T-7'' (2026-08-13): freeze the Stage-B branch shift at inner-loop
        // entry so the reported γ follows the raw response instead of being
        // pinned to the anchor (which swallowed the raw and made the
        // γ-drive inner-loop residual a constant).  Gamma-drive only.
        b.freeze_branch_shift = [dp]() { dp->freeze_branch_shift(); };
        // Route A+ operator observable: Γ_I = Γ_I^HR + Γ_I^HK measured at the
        // current wavefunctions.  HR comes from compute_gamma_scf (INPUT gdir,
        // τ_α(I)·⟨P̂_I⟩); HK from compute_gamma_op_hk (λ-independent).
        b.compute_gamma_op = [this, dp, &ucell]() {
            dp->compute_gamma_scf(ucell, this->psi, this->pelec);
            dp->compute_gamma_op_hk(ucell, this->psi, this->pelec);
            return dp->compute_operator_observable();
        };
        b.apply_hk_correction = [this, dp, get_dp_op, &ucell](const std::vector<double>& lam) {
            std::unordered_map<int, std::vector<std::complex<double>>> hk_corr;
            dp->compute_hk_correction(ucell, this->psi, this->pelec, lam, hk_corr);
            auto* op = get_dp_op();
            if (op != nullptr) op->set_hk_correction(hk_corr);
        };
    }
    b.solve_frozen = [this]() {
        hsolver::HSolverLCAO<TK> hsolver_lcao_obj(&(this->pv), PARAM.inp.ks_solver);
        hsolver_lcao_obj.solve(static_cast<hamilt::Hamilt<TK>*>(this->p_hamilt),
            this->psi[0], this->pelec, *this->dmat.dm, this->chr,
            PARAM.inp.nspin, true); // skip_charge = true (frozen density)
    };
    b.sync_lambda = [this, get_dp_op](std::vector<double>& lam) {
        if (lam.empty())
            return;
#ifdef __MPI
        if (this->pv.comm() != MPI_COMM_NULL)
        {
            int nproc = 1;
            MPI_Comm_size(this->pv.comm(), &nproc);
            if (nproc > 1)
                MPI_Bcast(lam.data(), static_cast<int>(lam.size()), MPI_DOUBLE, 0, this->pv.comm());
        }
#endif
        // Write the (rank-0) λ back into the operator so the operator λ and the
        // resulting escon are identical on every rank (mirrors the PW
        // backend's s_lambda write-back after Bcast).
        auto* op = get_dp_op();
        if (op != nullptr) op->set_lambda(lam);
    };
    b.on_phase2 = [dp, this]() {
        dp->start_cooldown(1);
        this->p_chgmix->mix_reset();
        // T-17 (V-H8, S1): the P2 λ update is an "edge" for the frozen Ô_w
        // operator kernel — the next Γ measurement re-captures θ and rebuilds
        // H_ow from the settled density (the kernel λ-scales exactly, but the
        // θ/ψ snapshot must refresh after the density has changed; without
        // this the operator would stay frozen on the P1 state forever).
        dp->mark_ow_kernel_stale();
    };
    b.get_optimizer = [dp]() -> ModuleOptimizer::FletcherReevesCG& { return dp->bfgs(); };
    b.lattice_period = [&ucell]() {
        double a_alpha = ucell.lat0;
        if (PARAM.inp.deltap_gdir == 1)      a_alpha *= ucell.a1.norm();
        else if (PARAM.inp.deltap_gdir == 2) a_alpha *= ucell.a2.norm();
        else                                  a_alpha *= ucell.a3.norm();
        return a_alpha;
    };
    return b;
}

template class ESolver_KS_LCAO<double, double>;
template class ESolver_KS_LCAO<std::complex<double>, double>;
template class ESolver_KS_LCAO<std::complex<double>, std::complex<double>>;
} // namespace ModuleESolver
