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
};

#endif
