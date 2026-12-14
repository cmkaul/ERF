/*! @file ERF_ShocMicrophysicsContext.H
 *  \brief Per-step SHOC diagnostic fields handed to microphysics when coupled.
 */

#ifndef ERF_SHOC_MICROPHYSICS_CONTEXT_H_
#define ERF_SHOC_MICROPHYSICS_CONTEXT_H_

#include <AMReX_MultiFab.H>

struct ShocMicrophysicsContext
{
    const amrex::MultiFab* cldfrac   = nullptr;
    const amrex::MultiFab* cond_rate = nullptr;
    const amrex::MultiFab* evap_rate = nullptr;
    const amrex::MultiFab* w_sec     = nullptr;
    // Turbulent kinetic energy dissipation rate field (either SHOC diss_tke [m^2 s^-3]
    // or LES SFS_diss_lev [kg m^-1 s^-3], controlled by eps_diss_is_rho_weighted).
    const amrex::MultiFab* eps_diss  = nullptr;
    bool eps_diss_is_rho_weighted    = false;
};

#endif
