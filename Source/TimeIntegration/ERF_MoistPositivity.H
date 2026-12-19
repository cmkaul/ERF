#ifndef ERF_MOIST_POSITIVITY_H_
#define ERF_MOIST_POSITIVITY_H_

#include <AMReX_Algorithm.H>
#include <AMReX_Array4.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_REAL.H>

#include "ERF_Constants.H"
#include "ERF_DataStruct.H"
#include "ERF_EOS.H"
#include "ERF_IndexDefines.H"
#include "ERF_MicrophysicsConstants.H"

/**
 * Device-copyable configuration for conservative vapor-borrowing moisture
 * positivity repair at the end of each slow RK stage (ERF_ScalarLimitPost.H).
 *
 * Only true water-mass species (qc, qr for liquid; qi, qs, qg for ice) borrow
 * deficit mass from water vapor (qv) and release phase-matched latent heat into
 * rho*theta. Number concentrations (nc, ni, nr, ns, ng, nn) and unused slots
 * carry no water mass and are floored directly at zero.
 */
struct MoistPositivityConfig {
    int qv_comp = -1;
    amrex::GpuArray<int, 2> liq_comps {-1, -1};
    int n_liq = 0;
    amrex::GpuArray<int, 3> ice_comps {-1, -1, -1};
    int n_ice = 0;
    bool use_anelastic_ref_pi = false;
    bool use_morrison_thermo  = false;
    amrex::Real rdOcp    = RdoCp;
    amrex::Real fac_cond = amrex::Real(0.0);
    amrex::Real fac_sub  = amrex::Real(0.0);
};

inline MoistPositivityConfig
make_moist_positivity_config (const SolverChoice& sc, int level, int ncomp)
{
    MoistPositivityConfig cfg;
    const MoistureComponentIndices& mi = sc.moisture_indices;
    const DiffChoice& dc = sc.diffChoice;

    if (mi.qv >= 0 && mi.qv < ncomp && dc.host_transports(mi.qv)) {
        cfg.qv_comp = mi.qv;
    }

    const int liq_candidates[2] = {mi.qc, mi.qr};
    for (int c : liq_candidates) {
        if (c >= 0 && c < ncomp && dc.host_transports(c)) {
            cfg.liq_comps[cfg.n_liq++] = c;
        }
    }

    const int ice_candidates[3] = {mi.qi, mi.qs, mi.qg};
    for (int c : ice_candidates) {
        if (c >= 0 && c < ncomp && dc.host_transports(c)) {
            cfg.ice_comps[cfg.n_ice++] = c;
        }
    }

    cfg.use_anelastic_ref_pi =
        (!sc.compressibility_type.empty() &&
         sc.compressibility_type[level] != CompressibilityType::FullyCompressible);
    cfg.rdOcp = sc.rdOcp;

    switch (sc.moisture_type) {
    case MoistureType::None:
    case MoistureType::MoistNoCondensation:
        cfg.fac_cond = amrex::Real(0.0);
        cfg.fac_sub  = amrex::Real(0.0);
        break;
    case MoistureType::SatAdj:
    case MoistureType::SAM:
    case MoistureType::SAM_NoIce:
    case MoistureType::SAM_NoPrecip_NoIce:
        cfg.fac_cond = lcond / sc.c_p;
        cfg.fac_sub  = lsub  / sc.c_p;
        break;
    case MoistureType::SuperDroplets:
        cfg.fac_cond = L_v / sc.c_p;
        cfg.fac_sub  = amrex::Real(2.8342e6) / sc.c_p;
        break;
    case MoistureType::Morrison:
    case MoistureType::Morrison_NoIce:
        cfg.use_morrison_thermo = true;
        cfg.fac_cond = lcond / sc.c_p;
        cfg.fac_sub  = lsub  / sc.c_p;
        break;
    case MoistureType::Kessler:
    case MoistureType::Kessler_NoRain:
    case MoistureType::WSM6:
    case MoistureType::WDM6:
    case MoistureType::SBM:
    default:
        cfg.fac_cond = L_v  / sc.c_p;
        cfg.fac_sub  = lsub / sc.c_p;
        break;
    }

    return cfg;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void
repair_cell_moist_positivity (int i, int j, int k,
                              const amrex::Array4<amrex::Real>& cons,
                              const amrex::Array4<const amrex::Real>& base_arr,
                              const MoistPositivityConfig& cfg,
                              const DiffChoice& diff_choice,
                              int nq) noexcept
{
    amrex::Real liq_deficit = amrex::Real(0.0);
    for (int m = 0; m < cfg.n_liq; ++m) {
        const int c = cfg.liq_comps[m];
        const amrex::Real val = cons(i,j,k,c);
        if (val < amrex::Real(0.0)) {
            liq_deficit -= val;
            cons(i,j,k,c) = amrex::Real(0.0);
        }
    }

    amrex::Real ice_deficit = amrex::Real(0.0);
    for (int m = 0; m < cfg.n_ice; ++m) {
        const int c = cfg.ice_comps[m];
        const amrex::Real val = cons(i,j,k,c);
        if (val < amrex::Real(0.0)) {
            ice_deficit -= val;
            cons(i,j,k,c) = amrex::Real(0.0);
        }
    }

    // Floor all remaining host-transported moisture slots (number concentrations
    // and any uncarried slots) directly at zero without borrowing vapor mass.
    for (int nn = 0; nn < nq; ++nn) {
        const int n = RhoQ1_comp + nn;
        if (n == cfg.qv_comp || !diff_choice.host_transports(n)) {
            continue;
        }
        cons(i,j,k,n) = amrex::max(cons(i,j,k,n), amrex::Real(0.0));
    }

    if (cfg.qv_comp < 0) {
        return;
    }

    const amrex::Real avail_rho_qv = amrex::max(cons(i,j,k,cfg.qv_comp), amrex::Real(0.0));
    const amrex::Real tot_deficit  = liq_deficit + ice_deficit;
    if (tot_deficit <= amrex::Real(0.0)) {
        cons(i,j,k,cfg.qv_comp) = avail_rho_qv;
        return;
    }

    const amrex::Real borrow_liq = amrex::min(liq_deficit, avail_rho_qv);
    const amrex::Real borrow_ice = amrex::min(ice_deficit, avail_rho_qv - borrow_liq);
    const amrex::Real tot_borrow = borrow_liq + borrow_ice;
    cons(i,j,k,cfg.qv_comp) = avail_rho_qv - tot_borrow;

    const amrex::Real rho = cons(i,j,k,Rho_comp);
    if (tot_borrow <= amrex::Real(0.0) || rho <= amrex::Real(0.0)) {
        return;
    }

    const amrex::Real rho_theta_old = cons(i,j,k,RhoTheta_comp);
    const amrex::Real qv_old_nonneg = avail_rho_qv / rho;

    amrex::Real pi_loc = amrex::Real(0.0);
    if (cfg.use_anelastic_ref_pi && static_cast<bool>(base_arr)) {
        pi_loc = base_arr(i,j,k,BaseState::pi0_comp);
    } else {
        pi_loc = getExnergivenRTh(rho_theta_old, cfg.rdOcp, qv_old_nonneg);
    }

    amrex::Real d_rhoT = amrex::Real(0.0);
    if (cfg.use_morrison_thermo) {
        const amrex::Real T_old =
            (cfg.use_anelastic_ref_pi && static_cast<bool>(base_arr))
                ? (pi_loc * rho_theta_old / rho)
                : getTgivenRandRTh(rho, rho_theta_old, qv_old_nonneg);
        const amrex::Real cpm =
            amrex::Real(1004.5) * (amrex::Real(1.0) + amrex::Real(0.887) * qv_old_nonneg);
        const amrex::Real xxlv = amrex::Real(3.1484e6) - amrex::Real(2370.0) * T_old;
        const amrex::Real xxls =
            amrex::Real(3.15e6) - amrex::Real(2370.0) * T_old + amrex::Real(0.3337e6);
        d_rhoT = (xxlv * borrow_liq + xxls * borrow_ice) / cpm;
    } else {
        d_rhoT = cfg.fac_cond * borrow_liq + cfg.fac_sub * borrow_ice;
    }

    if (pi_loc > amrex::Real(0.0) && d_rhoT > amrex::Real(0.0)) {
        cons(i,j,k,RhoTheta_comp) = rho_theta_old + d_rhoT / pi_loc;
    }
}

#endif
