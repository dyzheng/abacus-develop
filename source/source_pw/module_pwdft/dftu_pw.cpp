#include "source_pw/module_pwdft/dftu_pw.h"
#include "source_lcao/module_dftu/dftu.h"
#include "source_io/module_parameter/parameter.h"

#include <algorithm>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace pw
{

void iter_init_dftu_pw(const int iter,
                        const int istep,
                        Plus_U& dftu,
                        const void* psi,
                        const ModuleBase::matrix& wg,
                        const UnitCell& ucell,
                        Charge_Mixing* p_chgmix,
                        const int* isk)
{
    if (!p_chgmix || !PARAM.inp.dft_plus_u)
    {
        return;
    }

    if (iter == 1 && istep == 0)
    {
        return;
    }

    // Optional continuation for the opt-in moving-frame SCF profiles.
    // U0 is the input target. Never change it or compound the previous scale.
    if (PARAM.inp.sc_mag_switch && PARAM.inp.sc_lambda_strategy == "dassp"
        && (std::getenv("ABA_ENSEMBLE")
            || (std::getenv("PW_DASSP_MODE") && std::string(std::getenv("PW_DASSP_MODE")) == "ensemble"))
        && std::getenv("ENS_ROT") && std::stod(std::getenv("ENS_ROT")) > 0.0
        && std::getenv("ENS_URAMP"))
    {
        const int period = std::stoi(std::getenv("ENS_URAMP"));
        const int hold = std::getenv("ENS_HOLD") ? std::stoi(std::getenv("ENS_HOLD")) : 140;
        // Conflicting continuation schedules would invalidate the final-U check.
        if (period < 1 || hold < 0 || dftu.uramping > 0.01 || PARAM.inp.calculation != "scf")
        {
            throw std::invalid_argument("Invalid DASSP Hubbard U schedule");
        }
        const int age = iter - 2 - hold;
        const double fraction = age < 0 ? 0.0 : std::min(1.0, (1 + age / period) / 5.0);
        for (size_t i = 0; i < dftu.U.size(); ++i)
        {
            dftu.U[i] = fraction * dftu.U0.at(i);
        }
    }

    if (dftu.omc != 2)
    {
        dftu.cal_occ_pw(iter, psi, wg, ucell, p_chgmix, isk);
    }
    dftu.output(ucell);
}

}
