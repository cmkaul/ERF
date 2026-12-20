/** \file ERF_RichardsonNumber.H
 *
 * Moist Brunt-Vaisala frequency (Durran & Klemp 1982) and stability / variable-Pr_t
 * functions (Brown, Derbyshire & Mason 1994; Lilly 1962) for 3-D Smagorinsky LES.
 *
 * KEY EQUATIONS:
 * --------------
 * 1) Brunt-Vaisala frequency squared N^2:
 *    - Unsaturated (q_c <= 1e-8 kg/kg):
 *        N^2 = (g/theta_v) * d(theta_v)/dz   (moist runs)
 *        N^2 = (g/theta)   * d(theta)/dz     (dry runs)
 *    - Saturated (q_c > 1e-8 kg/kg), Durran & Klemp (1982, JAS 39, 2152):
 *        N_m^2 = g * (A_m * (1/theta_l) * d(theta_l)/dz + B_m * d(q_w)/dz - d(q_p)/dz)
 *
 * 2) Gradient Richardson number using full 3-D strain invariant:
 *        Ri = N^2 / max(2 S_mn S_mn, 1e-10)
 *
 * 3) Stability & turbulent Prandtl formulations (erf.smag_buoyancy_form):
 *    - bdm94_sharp (default): Brown, Derbyshire & Mason (1994) variable Pr_t(Ri) with
 *      sharp cutoff at Ri_crit = 0.25 (default neutral Pr_t0 = 0.7).
 *    - bdm94_long_tail: BDM94 non-cutoff inverse-power stable branch.
 *    - lilly_1962: Lilly (1962) local equilibrium with Ri_c = Pr_t (default Pr_t = 1/3).
 *
 * REFERENCES:
 * -----------
 * - Durran, D. R., & Klemp, J. B. (1982): On the effects of moisture on the Brunt-Vaisala
 *   frequency. J. Atmos. Sci., 39, 2152-2158.
 * - Brown, A. R., Derbyshire, S. H., & Mason, P. J. (1994): Large-eddy simulation of stable
 *   atmospheric boundary layers with a revised stochastic subgrid model. QJRMS, 120, 1485-1512.
 * - Lilly, D. K. (1962): On the numerical simulation of buoyant convection. Tellus, 14, 148-172.
 */

#ifndef ERF_RICHARDSON_NUMBER_H_
#define ERF_RICHARDSON_NUMBER_H_

#include <AMReX_GpuQualifiers.H>
#include <AMReX_REAL.H>
#include <cmath>
#include "ERF_Constants.H"
#include "ERF_IndexDefines.H"
#include "ERF_DataStruct.H"
#include "ERF_MoistUtils.H"

/**
 * Check if grid cell is saturated based on cloud liquid water content (q_c > 1e-8 kg/kg).
 */
AMREX_GPU_DEVICE
AMREX_FORCE_INLINE
bool
IsSaturated (int i, int j, int k,
             const amrex::Array4<const amrex::Real>& cell_data,
             int qc_index)
{
    if (qc_index >= 0) {
        amrex::Real rho = cell_data(i, j, k, Rho_comp);
        amrex::Real qc = cell_data(i, j, k, qc_index) / rho;
        return (qc > amrex::Real(1.0e-8));
    }
    return false;
}

/**
 * Compute unsaturated Brunt-Vaisala frequency squared (N^2) using theta_v (moist) or theta (dry).
 */
AMREX_GPU_DEVICE
AMREX_FORCE_INLINE
amrex::Real
ComputeN2Unsaturated (int i, int j, int k,
                      amrex::Real dzInv,
                      amrex::Real const_grav,
                      const amrex::Array4<const amrex::Real>& cell_data,
                      const MoistureComponentIndices& moisture_indices)
{
    const int rho_comp      = Rho_comp;
    const int rhoTheta_comp = RhoTheta_comp;
    const int qv_index      = moisture_indices.qv;

    amrex::Real inv_theta;
    amrex::Real dtheta_dz;

    if (qv_index >= 0) {
        amrex::Real theta_v     = GetThetav(i, j, k  , cell_data, moisture_indices);
        amrex::Real theta_v_kp1 = GetThetav(i, j, k+1, cell_data, moisture_indices);
        amrex::Real theta_v_km1 = GetThetav(i, j, k-1, cell_data, moisture_indices);

        inv_theta = one / theta_v;
        dtheta_dz = myhalf * (theta_v_kp1 - theta_v_km1) * dzInv;
    } else {
        amrex::Real rho       = cell_data(i, j, k, rho_comp);
        amrex::Real theta     = cell_data(i, j, k, rhoTheta_comp) / rho;
        amrex::Real theta_kp1 = cell_data(i, j, k+1, rhoTheta_comp) / cell_data(i, j, k+1, rho_comp);
        amrex::Real theta_km1 = cell_data(i, j, k-1, rhoTheta_comp) / cell_data(i, j, k-1, rho_comp);

        inv_theta = one / theta;
        dtheta_dz = myhalf * (theta_kp1 - theta_km1) * dzInv;
    }

    return const_grav * inv_theta * dtheta_dz;
}

/**
 * Compute unsaturated Brunt-Vaisala frequency squared with embedded-boundary one-sided differences.
 */
AMREX_GPU_DEVICE
AMREX_FORCE_INLINE
amrex::Real
ComputeN2Unsaturated_EB (int i, int j, int k,
                         const amrex::Array4<const amrex::EBCellFlag>& c_cflag,
                         amrex::Real dzInv,
                         amrex::Real const_grav,
                         const amrex::Array4<const amrex::Real>& cell_data,
                         const MoistureComponentIndices& moisture_indices)
{
    const int rho_comp      = Rho_comp;
    const int rhoTheta_comp = RhoTheta_comp;
    const int qv_index      = moisture_indices.qv;

    const bool is_covered_kp1 = c_cflag(i,j,k+1).isCovered();
    const bool is_covered_km1 = c_cflag(i,j,k-1).isCovered();

    amrex::Real inv_theta;
    amrex::Real dtheta_dz;

    if (qv_index >= 0) {
        const amrex::Real theta_v = GetThetav(i, j, k, cell_data, moisture_indices);
        inv_theta = one / theta_v;

        if (is_covered_kp1) {
            if (is_covered_km1) {
                return zero;
            }
            const amrex::Real theta_v_km1 = GetThetav(i, j, k-1, cell_data, moisture_indices);
            if (c_cflag(i,j,k-2).isCovered()) {
                dtheta_dz = (theta_v - theta_v_km1) * dzInv;
            } else {
                const amrex::Real theta_v_km2 = GetThetav(i, j, k-2, cell_data, moisture_indices);
                dtheta_dz = (three*theta_v - four*theta_v_km1 + theta_v_km2) * myhalf * dzInv;
            }
        } else if (is_covered_km1) {
            const amrex::Real theta_v_kp1 = GetThetav(i, j, k+1, cell_data, moisture_indices);
            if (c_cflag(i,j,k+2).isCovered()) {
                dtheta_dz = (theta_v_kp1 - theta_v) * dzInv;
            } else {
                const amrex::Real theta_v_kp2 = GetThetav(i, j, k+2, cell_data, moisture_indices);
                dtheta_dz = (-theta_v_kp2 + four*theta_v_kp1 - three*theta_v) * myhalf * dzInv;
            }
        } else {
            const amrex::Real theta_v_kp1 = GetThetav(i, j, k+1, cell_data, moisture_indices);
            const amrex::Real theta_v_km1 = GetThetav(i, j, k-1, cell_data, moisture_indices);
            dtheta_dz = (theta_v_kp1 - theta_v_km1) * myhalf * dzInv;
        }
    } else {
        const amrex::Real rho   = cell_data(i, j, k, rho_comp);
        const amrex::Real theta = cell_data(i, j, k, rhoTheta_comp) / rho;
        inv_theta = one / theta;

        if (is_covered_kp1) {
            if (is_covered_km1) {
                return zero;
            }
            const amrex::Real theta_km1 = cell_data(i, j, k-1, rhoTheta_comp) / cell_data(i, j, k-1, rho_comp);
            if (c_cflag(i,j,k-2).isCovered()) {
                dtheta_dz = (theta - theta_km1) * dzInv;
            } else {
                const amrex::Real theta_km2 = cell_data(i, j, k-2, rhoTheta_comp) / cell_data(i, j, k-2, rho_comp);
                dtheta_dz = (three*theta - four*theta_km1 + theta_km2) * myhalf * dzInv;
            }
        } else if (is_covered_km1) {
            const amrex::Real theta_kp1 = cell_data(i, j, k+1, rhoTheta_comp) / cell_data(i, j, k+1, rho_comp);
            if (c_cflag(i,j,k+2).isCovered()) {
                dtheta_dz = (theta_kp1 - theta) * dzInv;
            } else {
                const amrex::Real theta_kp2 = cell_data(i, j, k+2, rhoTheta_comp) / cell_data(i, j, k+2, rho_comp);
                dtheta_dz = (-theta_kp2 + four*theta_kp1 - three*theta) * myhalf * dzInv;
            }
        } else {
            const amrex::Real theta_kp1 = cell_data(i, j, k+1, rhoTheta_comp) / cell_data(i, j, k+1, rho_comp);
            const amrex::Real theta_km1 = cell_data(i, j, k-1, rhoTheta_comp) / cell_data(i, j, k-1, rho_comp);
            dtheta_dz = (theta_kp1 - theta_km1) * myhalf * dzInv;
        }
    }

    return const_grav * inv_theta * dtheta_dz;
}

/**
 * Extract non-precipitating total cloud water q_w = q_v + q_c + q_i and
 * precipitating condensate q_p = q_r + q_s + q_g at cell (i, j, k).
 */
AMREX_GPU_DEVICE
AMREX_FORCE_INLINE
void
GetCloudAndPrecipMixingRatios (int i, int j, int k,
                               const amrex::Array4<const amrex::Real>& cell_data,
                               const MoistureComponentIndices& moisture_indices,
                               amrex::Real& qw,
                               amrex::Real& qp)
{
    amrex::Real qv_c, qcl_c, qci_c;
    GetCloudMoistureVars(i, j, k, cell_data, qv_c, qcl_c, qci_c, moisture_indices);
    qw = qv_c + qcl_c + qci_c;

    amrex::Real qv_t, qcl_t, qci_t;
    GetMoistureVars(i, j, k, cell_data, qv_t, qcl_t, qci_t, moisture_indices);
    qp = (qcl_t - qcl_c) + (qci_t - qci_c);
}

/**
 * Saturated moist Brunt-Vaisala frequency squared N_m^2 following
 * Durran & Klemp (1982, JAS 39, 2152), Mason (1989), and Stevens et al. (2005):
 *   N_m^2 = g * (A_m * (1 / theta_l) * dtheta_l/dz + B_m * dq_w/dz - dq_p/dz)
 * where A_m = (1 + L_v q_vs / (R_d T)) / (1 + L_v^2 q_vs / (c_pd R_v T^2))
 * and   B_m = A_m * L_v / (c_pd T) - 1.
 */
AMREX_GPU_HOST_DEVICE
AMREX_FORCE_INLINE
amrex::Real
ComputeN2DurranKlempFromState (amrex::Real T_K,
                               amrex::Real p_Pa,
                               amrex::Real theta_l,
                               amrex::Real dthetal_dz,
                               amrex::Real dqw_dz,
                               amrex::Real dqp_dz,
                               amrex::Real const_grav)
{
    const amrex::Real T_safe = amrex::max(amrex::Real(150.0), T_K);
    const amrex::Real p_hPa  = amrex::Real(0.01) * amrex::max(amrex::Real(1.0), p_Pa);
    amrex::Real qvs = zero;
    erf_qsatw(T_safe, p_hPa, qvs);

    const amrex::Real gamma_s = (L_v * qvs) / (R_d * T_safe);
    const amrex::Real beta_s  = (L_v * L_v * qvs) / (Cp_d * R_v * T_safe * T_safe);
    const amrex::Real a_m     = (one + gamma_s) / (one + beta_s);
    const amrex::Real b_m     = a_m * (L_v / (Cp_d * T_safe)) - one;
    const amrex::Real inv_thl = one / amrex::max(amrex::Real(50.0), theta_l);

    return const_grav * (a_m * inv_thl * dthetal_dz + b_m * dqw_dz - dqp_dz);
}

/**
 * Compute Durran-Klemp (1982) moist Brunt-Vaisala frequency squared on regular grids.
 * Falls back to ComputeN2Unsaturated (virtual potential temperature theta_v or dry theta) in unsaturated cells.
 */
AMREX_GPU_DEVICE
AMREX_FORCE_INLINE
amrex::Real
ComputeN2DurranKlemp (int i, int j, int k,
                      amrex::Real dzInv,
                      amrex::Real const_grav,
                      const amrex::Array4<const amrex::Real>& cell_data,
                      const MoistureComponentIndices& moisture_indices)
{
    const int qc_index = moisture_indices.qc;
    if (!IsSaturated(i, j, k, cell_data, qc_index) || qc_index < 0) {
        return ComputeN2Unsaturated(i, j, k, dzInv, const_grav, cell_data, moisture_indices);
    }

    const amrex::Real rho      = cell_data(i, j, k, Rho_comp);
    const amrex::Real rhotheta = cell_data(i, j, k, RhoTheta_comp);
    amrex::Real qv, qcl, qci;
    GetCloudMoistureVars(i, j, k, cell_data, qv, qcl, qci, moisture_indices);

    const amrex::Real T_K   = getTgivenRandRTh(rho, rhotheta, qv);
    const amrex::Real p_Pa  = getPgivenRTh(rhotheta, qv);
    const amrex::Real theta = rhotheta / rho;
    const amrex::Real theta_l     = ComputeLiquidWaterPotentialTemperature(theta, T_K, qcl, qci);
    const amrex::Real theta_l_kp1 = GetThetal(i, j, k+1, cell_data, moisture_indices);
    const amrex::Real theta_l_km1 = GetThetal(i, j, k-1, cell_data, moisture_indices);
    const amrex::Real dthetal_dz  = myhalf * (theta_l_kp1 - theta_l_km1) * dzInv;

    amrex::Real qw_kp1, qp_kp1, qw_km1, qp_km1;
    GetCloudAndPrecipMixingRatios(i, j, k+1, cell_data, moisture_indices, qw_kp1, qp_kp1);
    GetCloudAndPrecipMixingRatios(i, j, k-1, cell_data, moisture_indices, qw_km1, qp_km1);
    const amrex::Real dqw_dz = myhalf * (qw_kp1 - qw_km1) * dzInv;
    const amrex::Real dqp_dz = myhalf * (qp_kp1 - qp_km1) * dzInv;

    return ComputeN2DurranKlempFromState(T_K, p_Pa, theta_l, dthetal_dz, dqw_dz, dqp_dz, const_grav);
}

/**
 * Compute Durran-Klemp (1982) moist Brunt-Vaisala frequency squared with EB one-sided stencils.
 */
AMREX_GPU_DEVICE
AMREX_FORCE_INLINE
amrex::Real
ComputeN2DurranKlemp_EB (int i, int j, int k,
                         const amrex::Array4<const amrex::EBCellFlag>& c_cflag,
                         amrex::Real dzInv,
                         amrex::Real const_grav,
                         const amrex::Array4<const amrex::Real>& cell_data,
                         const MoistureComponentIndices& moisture_indices)
{
    const int qc_index = moisture_indices.qc;
    if (!IsSaturated(i, j, k, cell_data, qc_index) || qc_index < 0) {
        return ComputeN2Unsaturated_EB(i, j, k, c_cflag, dzInv, const_grav, cell_data, moisture_indices);
    }

    const bool is_covered_kp1 = c_cflag(i,j,k+1).isCovered();
    const bool is_covered_km1 = c_cflag(i,j,k-1).isCovered();
    if (is_covered_kp1 && is_covered_km1) {
        return zero;
    }

    const amrex::Real rho      = cell_data(i, j, k, Rho_comp);
    const amrex::Real rhotheta = cell_data(i, j, k, RhoTheta_comp);
    amrex::Real qv, qcl, qci;
    GetCloudMoistureVars(i, j, k, cell_data, qv, qcl, qci, moisture_indices);

    const amrex::Real T_K     = getTgivenRandRTh(rho, rhotheta, qv);
    const amrex::Real p_Pa    = getPgivenRTh(rhotheta, qv);
    const amrex::Real theta_l = ComputeLiquidWaterPotentialTemperature(rhotheta / rho, T_K, qcl, qci);

    amrex::Real dthetal_dz = zero;
    amrex::Real dqw_dz     = zero;
    amrex::Real dqp_dz     = zero;

    if (is_covered_kp1) {
        amrex::Real qw_0, qp_0, qw_km1, qp_km1;
        GetCloudAndPrecipMixingRatios(i, j, k,   cell_data, moisture_indices, qw_0,   qp_0);
        GetCloudAndPrecipMixingRatios(i, j, k-1, cell_data, moisture_indices, qw_km1, qp_km1);
        const amrex::Real theta_l_km1 = GetThetal(i, j, k-1, cell_data, moisture_indices);
        if (c_cflag(i,j,k-2).isCovered()) {
            dthetal_dz = (theta_l - theta_l_km1) * dzInv;
            dqw_dz     = (qw_0    - qw_km1)      * dzInv;
            dqp_dz     = (qp_0    - qp_km1)      * dzInv;
        } else {
            amrex::Real qw_km2, qp_km2;
            GetCloudAndPrecipMixingRatios(i, j, k-2, cell_data, moisture_indices, qw_km2, qp_km2);
            const amrex::Real theta_l_km2 = GetThetal(i, j, k-2, cell_data, moisture_indices);
            dthetal_dz = (three*theta_l - four*theta_l_km1 + theta_l_km2) * myhalf * dzInv;
            dqw_dz     = (three*qw_0    - four*qw_km1      + qw_km2)      * myhalf * dzInv;
            dqp_dz     = (three*qp_0    - four*qp_km1      + qp_km2)      * myhalf * dzInv;
        }
    } else if (is_covered_km1) {
        amrex::Real qw_0, qp_0, qw_kp1, qp_kp1;
        GetCloudAndPrecipMixingRatios(i, j, k,   cell_data, moisture_indices, qw_0,   qp_0);
        GetCloudAndPrecipMixingRatios(i, j, k+1, cell_data, moisture_indices, qw_kp1, qp_kp1);
        const amrex::Real theta_l_kp1 = GetThetal(i, j, k+1, cell_data, moisture_indices);
        if (c_cflag(i,j,k+2).isCovered()) {
            dthetal_dz = (theta_l_kp1 - theta_l) * dzInv;
            dqw_dz     = (qw_kp1      - qw_0)    * dzInv;
            dqp_dz     = (qp_kp1      - qp_0)    * dzInv;
        } else {
            amrex::Real qw_kp2, qp_kp2;
            GetCloudAndPrecipMixingRatios(i, j, k+2, cell_data, moisture_indices, qw_kp2, qp_kp2);
            const amrex::Real theta_l_kp2 = GetThetal(i, j, k+2, cell_data, moisture_indices);
            dthetal_dz = (-theta_l_kp2 + four*theta_l_kp1 - three*theta_l) * myhalf * dzInv;
            dqw_dz     = (-qw_kp2      + four*qw_kp1      - three*qw_0)    * myhalf * dzInv;
            dqp_dz     = (-qp_kp2      + four*qp_kp1      - three*qp_0)    * myhalf * dzInv;
        }
    } else {
        amrex::Real qw_kp1, qp_kp1, qw_km1, qp_km1;
        GetCloudAndPrecipMixingRatios(i, j, k+1, cell_data, moisture_indices, qw_kp1, qp_kp1);
        GetCloudAndPrecipMixingRatios(i, j, k-1, cell_data, moisture_indices, qw_km1, qp_km1);
        const amrex::Real theta_l_kp1 = GetThetal(i, j, k+1, cell_data, moisture_indices);
        const amrex::Real theta_l_km1 = GetThetal(i, j, k-1, cell_data, moisture_indices);
        dthetal_dz = (theta_l_kp1 - theta_l_km1) * myhalf * dzInv;
        dqw_dz     = (qw_kp1      - qw_km1)      * myhalf * dzInv;
        dqp_dz     = (qp_kp1      - qp_km1)      * dzInv;
    }

    return ComputeN2DurranKlempFromState(T_K, p_Pa, theta_l, dthetal_dz, dqw_dz, dqp_dz, const_grav);
}

struct SmagStabilityResult
{
    amrex::Real nu_m_v      = zero;
    amrex::Real nu_h_v      = zero;
    amrex::Real nu_m_h      = zero;
    amrex::Real nu_h_h      = zero;
    amrex::Real eps_cascade = zero;
    amrex::Real eps_budget  = zero;
    amrex::Real eps_mean    = zero;
    amrex::Real phi_m       = one;
    amrex::Real phi_h       = one;
    amrex::Real ri          = zero;
};

/**
 * Singularity-free evaluation of 3-D Smagorinsky momentum/scalar eddy diffusivities and
 * subgrid TKE dissipation rate using the full 3-D strain-rate invariant s2_3d = 2 S_mn S_mn.
 */
AMREX_GPU_HOST_DEVICE
AMREX_FORCE_INLINE
SmagStabilityResult
EvaluateSmagStability (amrex::Real s_mag,
                       amrex::Real s2_3d,
                       amrex::Real n2,
                       amrex::Real cs_dv2,
                       amrex::Real cs_dh2,
                       amrex::Real nu_base_h_aniso,
                       amrex::Real pr_t0,
                       amrex::Real ri_crit,
                       bool isotropic,
                       bool use_ri,
                       SmagBuoyancyForm form,
                       bool conv_enh,
                       SmagDissType diss_type)
{
    SmagStabilityResult out;
    const amrex::Real inv_pr_t0 = one / pr_t0;
    const amrex::Real s2_denom  = amrex::max(s2_3d, amrex::Real(1.0e-10));
    const amrex::Real ri        = n2 / s2_denom;
    out.ri = ri;

    amrex::Real phi_m  = one;
    amrex::Real phi_h  = inv_pr_t0;
    amrex::Real rate_m = s_mag;
    amrex::Real rate_h = s_mag * inv_pr_t0;

    if (use_ri) {
        if (form == SmagBuoyancyForm::lilly_1962) {
            const amrex::Real ri_c_eff = pr_t0;
            if (n2 <= zero) {
                if (conv_enh) {
                    rate_m = std::sqrt(amrex::max(amrex::Real(0.0), s2_3d - n2 / ri_c_eff));
                    phi_m  = (s_mag > amrex::Real(1.0e-18)) ? (rate_m / s_mag) : one;
                } else {
                    phi_m  = one;
                    rate_m = s_mag;
                }
            } else {
                if (ri >= ri_c_eff) {
                    phi_m  = zero;
                    rate_m = zero;
                } else if (s2_3d >= amrex::Real(1.0e-10)) {
                    rate_m = std::sqrt(amrex::max(amrex::Real(0.0), s2_3d - n2 / ri_c_eff));
                    phi_m  = (s_mag > amrex::Real(1.0e-18)) ? (rate_m / s_mag) : zero;
                } else {
                    phi_m  = std::sqrt(amrex::max(amrex::Real(0.0), amrex::Real(1.0) - ri / ri_c_eff));
                    rate_m = s_mag * phi_m;
                }
            }
            phi_h  = phi_m * inv_pr_t0;
            rate_h = rate_m * inv_pr_t0;
        } else {
            // Brown, Derbyshire & Mason (1994): bdm94_sharp or bdm94_long_tail
            if (n2 < zero) {
                if (conv_enh) {
                    rate_m = std::sqrt(amrex::max(amrex::Real(0.0), s2_3d - amrex::Real(16.0) * n2));
                    rate_h = inv_pr_t0 * std::sqrt(amrex::max(amrex::Real(0.0), s2_3d - amrex::Real(40.0) * n2));
                    phi_m  = (s_mag > amrex::Real(1.0e-18)) ? (rate_m / s_mag) : one;
                    phi_h  = (s_mag > amrex::Real(1.0e-18)) ? (rate_h / s_mag)
                                                            : (rate_h / amrex::max(rate_m, amrex::Real(1.0e-30)));
                } else {
                    phi_m  = one;
                    phi_h  = inv_pr_t0;
                    rate_m = s_mag;
                    rate_h = s_mag * inv_pr_t0;
                }
            } else if (form == SmagBuoyancyForm::bdm94_sharp) {
                if (ri >= ri_crit) {
                    phi_m = zero;
                    phi_h = zero;
                } else {
                    const amrex::Real c_h     = amrex::max(amrex::Real(0.0), (one - pr_t0) / ri_crit);
                    const amrex::Real omr     = one - ri / ri_crit;
                    const amrex::Real base_sq = omr * omr;
                    phi_m = base_sq;
                    phi_h = inv_pr_t0 * base_sq * amrex::max(amrex::Real(0.0), one - c_h * ri);
                }
                rate_m = s_mag * phi_m;
                rate_h = s_mag * phi_h;
            } else {
                const amrex::Real inv_1p4 = one / (one + four * ri);
                phi_m  = inv_1p4 * inv_1p4;
                phi_h  = inv_pr_t0 * phi_m * inv_1p4;
                rate_m = s_mag * phi_m;
                rate_h = s_mag * phi_h;
            }
        }
    }

    out.phi_m  = phi_m;
    out.phi_h  = phi_h;
    out.nu_m_v = cs_dv2 * rate_m;
    out.nu_h_v = cs_dv2 * rate_h;
    out.nu_m_h = isotropic ? (cs_dh2 * rate_m) : nu_base_h_aniso;
    out.nu_h_h = isotropic ? (cs_dh2 * rate_h) : (nu_base_h_aniso * inv_pr_t0);

    out.eps_cascade = cs_dv2 * (rate_m * rate_m * rate_m);
    out.eps_budget  = amrex::max(amrex::Real(0.0), out.nu_m_v * s2_3d - out.nu_h_v * n2);
    out.eps_mean    = (diss_type == SmagDissType::cascade) ? out.eps_cascade : out.eps_budget;
    return out;
}

#endif // ERF_RICHARDSON_NUMBER_H_
