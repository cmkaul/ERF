#ifndef ERF_P3_WARM_KERNELS_H_
#define ERF_P3_WARM_KERNELS_H_

#include "ERF_P3WarmRainTableData.H"

#include <AMReX_Algorithm.H>
#include <AMReX_Extension.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_Math.H>
#include <AMReX_REAL.H>

#include <cmath>

namespace erf_p3_warm {

// ============================================================================
// 1. P3 v5.5.2 Warm-Rain Reference Constants (SI units)
//    Matches p3lab/p3_warm_rain.py (P3 commit f90df9613fc90360f846d2f12114b967ef3e53ce)
// ============================================================================

inline constexpr amrex::Real pi             = amrex::Real(3.14159265);
inline constexpr amrex::Real cp             = amrex::Real(1005.0);                // [J kg^-1 K^-1]
inline constexpr amrex::Real rd             = amrex::Real(287.15);                // [J kg^-1 K^-1]
inline constexpr amrex::Real rv             = amrex::Real(461.51);                // [J kg^-1 K^-1]
inline constexpr amrex::Real grav           = amrex::Real(9.816);                 // [m s^-2]
inline constexpr amrex::Real rho_w          = amrex::Real(1000.0);                // [kg m^-3]
inline constexpr amrex::Real t0             = amrex::Real(273.15);                // [K]
inline constexpr amrex::Real p0             = amrex::Real(1.0e5);                 // [Pa]
inline constexpr amrex::Real epsilon        = amrex::Real(0.622);                 // [1]
inline constexpr amrex::Real lv             = amrex::Real(3.1484e6) - amrex::Real(2370.0) * t0; // [J kg^-1]
inline constexpr amrex::Real rho_ref        = amrex::Real(100000.0) / (rd * t0);  // [kg m^-3]

inline constexpr amrex::Real qsmall         = amrex::Real(1.0e-14);               // [kg kg^-1]
inline constexpr amrex::Real qsmall_dry     = amrex::Real(1.0e-8);                // [kg kg^-1]
inline constexpr amrex::Real nsmall         = amrex::Real(1.0e-16);               // [# kg^-1]

inline constexpr amrex::Real mu_r_constant  = amrex::Real(0.0);                   // [1]
inline constexpr amrex::Real inv_drmax      = amrex::Real(1.0) / amrex::Real(0.002); // [m^-1]
inline constexpr amrex::Real f1r            = amrex::Real(0.78);                  // [1]
inline constexpr amrex::Real f2r            = amrex::Real(0.32);                  // [1]
inline constexpr amrex::Real bcn            = amrex::Real(2.0);                   // [1]

inline constexpr amrex::Real cons1          = (pi / amrex::Real(6.0)) * rho_w;    // [kg m^-3]
inline constexpr amrex::Real cons2          = (amrex::Real(4.0) * pi / amrex::Real(3.0)) * rho_w;
inline constexpr amrex::Real r_aut_drop     = amrex::Real(25.0e-6);               // [m]
inline constexpr amrex::Real r_act_drop     = amrex::Real(1.0e-6);                // [m]
inline constexpr amrex::Real cons3          = amrex::Real(1.0) / (cons2 * r_aut_drop * r_aut_drop * r_aut_drop);
inline constexpr amrex::Real cons7          = cons2 * r_act_drop * r_act_drop * r_act_drop;

// Default aerosol activation parameters from P3 v5.5.2 P3_INIT (ammonium sulfate);
// all mode and chemistry values are runtime-configurable via erf.p3_warm.* in P3WarmOptions.
inline constexpr amrex::Real mw                  = amrex::Real(0.018);                       // [kg mol^-1]
inline constexpr amrex::Real rr_univ             = amrex::Real(8.3145);                      // [J mol^-1 K^-1]
inline constexpr amrex::Real osm_default         = amrex::Real(1.0);                         // [1]
inline constexpr amrex::Real vi_default          = amrex::Real(3.0);                         // [1]
inline constexpr amrex::Real epsm_default        = amrex::Real(0.9);                         // [1]
inline constexpr amrex::Real rho_aer_default     = amrex::Real(1777.0);                      // [kg m^-3]
inline constexpr amrex::Real map_aer_default     = amrex::Real(0.132);                       // [kg mol^-1]
inline constexpr amrex::Real rm1_default         = amrex::Real(1.0) / amrex::Real(2.0e7);    // 50 nm [m]
inline constexpr amrex::Real sig1_default        = amrex::Real(2.0);                         // [1]
inline constexpr amrex::Real nanew1_default      = amrex::Real(300.0e6);                     // [# kg^-1]
inline constexpr amrex::Real rm2_default         = amrex::Real(1.0) / amrex::Real(7.6923076e5); // 1.3 um [m]
inline constexpr amrex::Real sig2_default        = amrex::Real(2.5);                         // [1]
inline constexpr amrex::Real nanew2_default      = amrex::Real(0.0);                         // [# kg^-1]

// ============================================================================
// 2. Configuration Types and Data Structures
// ============================================================================

enum class P3RainShapeClosure : int {
    FixedMu0 = 0,
    Cao2008Diagnostic = 1
};

enum class P3RainEvapNumberClosure : int {
    P3V552 = 0,            // gamma_r = 1.0
    PublishedGamma0p5 = 1  // gamma_r = 0.5
};

enum class P3ShocCloudNumberMode : int {
    Prognostic = 0,        // Option B: prognostic Nc with SHOC vertical mixing & ARG activation
    Prescribed = 1         // Option A: specified in-cloud Nc concentration under SHOC
};

enum class P3WarmRainScheme : int {
    KK2000 = 0,            // Khairoutdinov & Kogan (2000) (P3 default)
    SB2001 = 1             // Seifert & Beheng (2001) Appendix A
};

enum class P3TurbEnhanceScheme : int {
    None           = 0,    // Purely gravitational collection
    SO16_Onishi    = 1,    // Seifert & Onishi (2016) Onishi kernel (p = -1/8)
    SO16_AyalaWang = 2     // Seifert & Onishi (2016) Ayala-Wang kernel (p = +1/4)
};

enum class P3SB2001NuMode : int {
    Fixed      = 0,        // Constant mass-gamma shape nu (SO16 uses nu = 1.0)
    P3MucTable = 1         // P3 diameter-gamma mu_c -> mass-gamma nu lookup table (dnu)
};

struct P3WarmOptions
{
    P3RainShapeClosure      rain_shape               = P3RainShapeClosure::FixedMu0;
    P3RainEvapNumberClosure rain_evap_number         = P3RainEvapNumberClosure::P3V552;
    P3ShocCloudNumberMode   shoc_nc_mode             = P3ShocCloudNumberMode::Prognostic;
    P3WarmRainScheme        warm_rain_scheme         = P3WarmRainScheme::KK2000;
    P3TurbEnhanceScheme     turb_enhance             = P3TurbEnhanceScheme::None;
    P3SB2001NuMode          sb2001_nu_mode           = P3SB2001NuMode::Fixed;
    amrex::Real             sb2001_nu                = amrex::Real(1.0);     // mass-gamma shape parameter nu
    amrex::Real             so16_eps_override        = amrex::Real(-1.0);    // [m^2 s^-3] override when >= 0
    amrex::Real             so16_eps_max             = amrex::Real(1.0);     // [m^2 s^-3] (= 1e4 cm^2 s^-3) safety cap
    amrex::Real             so16_re_lambda_override  = amrex::Real(-1.0);    // [1] override when > 0
    bool                    so16_enhance_accretion   = true;                 // apply eta_ac/eta_sc (false = "au only")
    amrex::Real             prescribed_nc_cm3        = amrex::Real(250.0);   // [# cm^-3]
    bool                    prescribe_nc             = false;                // also prescribe Nc without SHOC
    bool                    shoc_use_subgrid_cldfrac = true;
    amrex::Real             shoc_min_cldfrac         = amrex::Real(1.0e-4);
    amrex::Real             shoc_w_min               = amrex::Real(0.1);     // [m s^-1]

    // Runtime-configurable lognormal aerosol modes (mode 1 and mode 2)
    amrex::Real             aerosol_n1               = nanew1_default;       // [# kg^-1]
    amrex::Real             aerosol_rm1              = rm1_default;          // [m] geometric mean radius
    amrex::Real             aerosol_sig1             = sig1_default;         // [1] geometric std dev (> 1)
    amrex::Real             aerosol_n2               = nanew2_default;       // [# kg^-1]
    amrex::Real             aerosol_rm2              = rm2_default;          // [m] geometric mean radius
    amrex::Real             aerosol_sig2             = sig2_default;         // [1] geometric std dev (> 1)

    // Runtime-configurable aerosol chemistry / hygroscopicity (Kohler B_act / kappa)
    amrex::Real             aerosol_osm              = osm_default;          // [1] osmotic coefficient
    amrex::Real             aerosol_vi               = vi_default;           // [1] ions per dissolved molecule
    amrex::Real             aerosol_epsm             = epsm_default;         // [1] soluble mass fraction
    amrex::Real             aerosol_rho              = rho_aer_default;      // [kg m^-3] dry aerosol density
    amrex::Real             aerosol_molw             = map_aer_default;      // [kg mol^-1] soluble molar mass
    amrex::Real             aerosol_bact             = amrex::Real(-1.0);    // [1] direct B_act override when > 0

    bool                    do_sedimentation         = true;

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    amrex::Real rain_evap_gamma () const noexcept
    {
        return (rain_evap_number == P3RainEvapNumberClosure::PublishedGamma0p5)
            ? amrex::Real(0.5) : amrex::Real(1.0);
    }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    amrex::Real effective_aerosol_bact () const noexcept
    {
        if (aerosol_bact > amrex::Real(0.0)) {
            return aerosol_bact;
        }
        return aerosol_vi * aerosol_osm * aerosol_epsm * mw * aerosol_rho
             / (aerosol_molw * rho_w);
    }
};

struct P3WarmState
{
    amrex::Real qv    = amrex::Real(0.0); // [kg kg^-1]
    amrex::Real qc    = amrex::Real(0.0); // [kg kg^-1]
    amrex::Real nc    = amrex::Real(0.0); // [# kg^-1]
    amrex::Real qr    = amrex::Real(0.0); // [kg kg^-1]
    amrex::Real nr    = amrex::Real(0.0); // [# kg^-1]
    amrex::Real theta = amrex::Real(0.0); // [K]
    amrex::Real p     = amrex::Real(0.0); // [Pa]
};

struct P3HostForcing
{
    amrex::Real qv_old           = amrex::Real(0.0); // [kg kg^-1]
    amrex::Real theta_old        = amrex::Real(0.0); // [K]
    amrex::Real rho_current      = amrex::Real(0.0); // [kg m^-3]
    bool        has_rho_override = false;
};

struct P3ShocCellContext
{
    bool        shoc_active           = false;          // true when SHOC owns cloud condensation on this level
    bool        has_shoc_fields       = false;          // true when SHOC diagnostic fields were supplied
    bool        apply_shoc_nc_sources = true;           // false when pre-dycore closure already applied ncnuc/ncevp
    amrex::Real cldfrac               = amrex::Real(1.0); // [0, 1]
    amrex::Real shoc_cond             = amrex::Real(0.0); // [kg kg^-1 s^-1]
    amrex::Real shoc_evap             = amrex::Real(0.0); // [kg kg^-1 s^-1]
    amrex::Real w_sec                 = amrex::Real(0.0); // [m^2 s^-2]
    amrex::Real eps_diss              = amrex::Real(0.0); // [m^2 s^-3] local SGS TKE dissipation rate epsilon
};

struct P3ThermoState
{
    amrex::Real T        = amrex::Real(0.0); // [K]
    amrex::Real p        = amrex::Real(0.0); // [Pa]
    amrex::Real exner    = amrex::Real(1.0); // [1]
    amrex::Real rho      = amrex::Real(0.0); // [kg m^-3]
    amrex::Real es       = amrex::Real(0.0); // [Pa]
    amrex::Real qvs      = amrex::Real(0.0); // [kg kg^-1]
    amrex::Real supersat = amrex::Real(0.0); // [1]
};

struct P3GammaPSD
{
    amrex::Real mu          = amrex::Real(0.0);
    amrex::Real lam         = amrex::Real(0.0);
    amrex::Real n0          = amrex::Real(0.0);
    amrex::Real corrected_N = amrex::Real(0.0);
    bool        projected   = false;
    amrex::Real cdist       = amrex::Real(0.0);
    amrex::Real cdist1      = amrex::Real(0.0);
};

struct P3PSDProjection
{
    P3WarmState state{};
    P3GammaPSD  cloud{};
    P3GammaPSD  rain{};
    amrex::Real cloud_number_delta         = amrex::Real(0.0);
    amrex::Real rain_number_delta          = amrex::Real(0.0);
    amrex::Real cloud_aerosol_excess_nc    = amrex::Real(0.0);
    bool        cloud_aerosol_cap_exceeded = false;
    int         iterations                 = 0;
};

struct P3WarmRates
{
    amrex::Real qccon  = amrex::Real(0.0);
    amrex::Real qcevp  = amrex::Real(0.0);
    amrex::Real qrcon  = amrex::Real(0.0);
    amrex::Real qrevp  = amrex::Real(0.0);
    amrex::Real qcnuc  = amrex::Real(0.0);
    amrex::Real ncnuc  = amrex::Real(0.0);
    amrex::Real qcaut  = amrex::Real(0.0);
    amrex::Real ncautr = amrex::Real(0.0);
    amrex::Real ncautc = amrex::Real(0.0);
    amrex::Real qcacc  = amrex::Real(0.0);
    amrex::Real ncacc  = amrex::Real(0.0);
    amrex::Real ncslf  = amrex::Real(0.0);
    amrex::Real ncevp  = amrex::Real(0.0); // SHOC partial-evaporation cloud-number sink [# kg^-1 s^-1]
    amrex::Real nrslf  = amrex::Real(0.0);
    amrex::Real nrevp  = amrex::Real(0.0);
};

struct P3ConstraintDiagnostics
{
    amrex::Real qcon_satadj              = amrex::Real(0.0);
    amrex::Real qevp_satadj              = amrex::Real(0.0);
    amrex::Real condensation_scale       = amrex::Real(1.0);
    amrex::Real evaporation_scale        = amrex::Real(1.0);
    amrex::Real cloud_availability_scale = amrex::Real(1.0);
    amrex::Real rain_availability_scale  = amrex::Real(1.0);
    amrex::Real vapor_availability_scale = amrex::Real(1.0);
    amrex::Real rain_number_scale        = amrex::Real(1.0);
};

struct P3LocalProcessResult
{
    P3WarmState             state_after_local_cleanup{};
    P3WarmState             state_after_precleanup{};
    P3WarmState             projected_state{};
    P3WarmState             state_after_process_update{};
    P3ThermoState           thermo_before{};
    P3GammaPSD              cloud_psd{};
    P3GammaPSD              rain_psd{};
    P3PSDProjection         preprocess_projection{};
    P3WarmRates             raw_rates{};
    P3WarmRates             constrained_rates{};
    P3ConstraintDiagnostics constraints{};
};

struct P3CellStepResult
{
    P3WarmState             state{};
    P3WarmState             state_before_final_projection{};
    P3ThermoState           thermo_before{};
    P3ThermoState           thermo_after{};
    P3GammaPSD              cloud_psd{};
    P3GammaPSD              rain_psd{};
    P3GammaPSD              final_cloud_psd{};
    P3GammaPSD              final_rain_psd{};
    P3PSDProjection         preprocess_projection{};
    P3PSDProjection         postprocess_projection{};
    P3WarmRates             raw_rates{};
    P3WarmRates             constrained_rates{};
    P3ConstraintDiagnostics constraints{};
};

// ============================================================================
// 3. Thermodynamics Helpers
// ============================================================================

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real exner_from_p (amrex::Real p) noexcept
{
    return std::pow(p / p0, rd / cp);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real polysvp1 (amrex::Real T, bool ice = false) noexcept
{
    constexpr amrex::Real a_liq[9] = {
        amrex::Real(6.11239921),
        amrex::Real(0.443987641),
        amrex::Real(0.142986287e-1),
        amrex::Real(0.264847430e-3),
        amrex::Real(0.302950461e-5),
        amrex::Real(0.206739458e-7),
        amrex::Real(0.640689451e-10),
        amrex::Real(-0.952447341e-13),
        amrex::Real(-0.976195544e-15)
    };
    constexpr amrex::Real a_ice[9] = {
        amrex::Real(6.11147274),
        amrex::Real(0.503160820),
        amrex::Real(0.188439774e-1),
        amrex::Real(0.420895665e-3),
        amrex::Real(0.615021634e-5),
        amrex::Real(0.602588177e-7),
        amrex::Real(0.385852041e-9),
        amrex::Real(0.146898966e-11),
        amrex::Real(0.252751365e-14)
    };

    if (ice && T < t0) {
        if (T >= amrex::Real(195.8)) {
            const amrex::Real dt_t = T - t0;
            amrex::Real val = a_ice[8];
            for (int i = 7; i >= 0; --i) {
                val = a_ice[i] + dt_t * val;
            }
            return val * amrex::Real(100.0);
        }
        const amrex::Real ratio = amrex::Real(273.16) / T;
        const amrex::Real exponent =
            amrex::Real(-9.09718) * (ratio - amrex::Real(1.0))
            - amrex::Real(3.56654) * std::log10(ratio)
            + amrex::Real(0.876793) * (amrex::Real(1.0) - T / amrex::Real(273.16))
            + std::log10(amrex::Real(6.1071));
        return std::pow(amrex::Real(10.0), exponent) * amrex::Real(100.0);
    }

    if (T >= amrex::Real(202.0)) {
        const amrex::Real dt_t = T - t0;
        amrex::Real val = a_liq[8];
        for (int i = 7; i >= 0; --i) {
            val = a_liq[i] + dt_t * val;
        }
        return val * amrex::Real(100.0);
    }

    const amrex::Real ratio = amrex::Real(373.16) / T;
    const amrex::Real exponent =
        amrex::Real(-7.90298) * (ratio - amrex::Real(1.0))
        + amrex::Real(5.02808) * std::log10(ratio)
        - amrex::Real(1.3816e-7) * (std::pow(amrex::Real(10.0), amrex::Real(11.344) * (amrex::Real(1.0) - T / amrex::Real(373.16))) - amrex::Real(1.0))
        + amrex::Real(8.1328e-3) * (std::pow(amrex::Real(10.0), amrex::Real(-3.49149) * (ratio - amrex::Real(1.0))) - amrex::Real(1.0))
        + std::log10(amrex::Real(1013.246));
    return std::pow(amrex::Real(10.0), exponent) * amrex::Real(100.0);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real qv_sat (amrex::Real T, amrex::Real p, bool ice = false) noexcept
{
    const amrex::Real es = polysvp1(T, ice);
    return epsilon * es / amrex::max(amrex::Real(1.0e-3), p - es);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
P3ThermoState compute_thermodynamics (const P3WarmState& state,
                                      amrex::Real rho_override = amrex::Real(0.0),
                                      bool has_rho_override = false) noexcept
{
    P3ThermoState th;
    th.p     = state.p;
    th.exner = exner_from_p(state.p);
    th.T     = state.theta * th.exner;
    th.rho   = has_rho_override ? rho_override : (state.p / (rd * th.T));
    th.es    = polysvp1(th.T, false);
    th.qvs   = epsilon * th.es / amrex::max(amrex::Real(1.0e-3), state.p - th.es);
    th.supersat = state.qv / th.qvs - amrex::Real(1.0);
    return th;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real dynamic_viscosity (amrex::Real T) noexcept
{
    return amrex::Real(1.496e-6) * T * std::sqrt(T) / (T + amrex::Real(120.0));
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real vapor_diffusivity (amrex::Real T, amrex::Real p) noexcept
{
    return amrex::Real(8.794e-5) * std::pow(T, amrex::Real(1.81)) / p;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real effective_cloud_fraction (const P3ShocCellContext& shoc_ctx,
                                      const P3WarmOptions& opts) noexcept
{
    if (!shoc_ctx.shoc_active || !shoc_ctx.has_shoc_fields || !opts.shoc_use_subgrid_cldfrac) {
        return amrex::Real(1.0);
    }
    if (shoc_ctx.cldfrac <= amrex::Real(0.0)) {
        return amrex::Real(1.0);
    }
    return amrex::min(amrex::Real(1.0), amrex::max(opts.shoc_min_cldfrac, shoc_ctx.cldfrac));
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
bool use_prescribed_cloud_number (const P3ShocCellContext& shoc_ctx,
                                  const P3WarmOptions& opts) noexcept
{
    if (opts.prescribe_nc) {
        return true;
    }
    return shoc_ctx.shoc_active && (opts.shoc_nc_mode == P3ShocCloudNumberMode::Prescribed);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real prescribed_nc_mixing_ratio (amrex::Real prescribed_nc_cm3,
                                        amrex::Real rho,
                                        amrex::Real cldfrac) noexcept
{
    return cldfrac * (prescribed_nc_cm3 * amrex::Real(1.0e6) / amrex::max(rho, amrex::Real(1.0e-12)));
}

// Option B realizability cap: when SHOC shrinks shoc_cldfrac or diffuses Nc into a low-cldfrac
// cell, cap Nc at fc * (aerosol_n1 + aerosol_n2) before PSD projection. Note that when fixed qc
// is large enough that the P3 PSD 40 um diameter ceiling requires Nc/fc > aerosol_n1 + aerosol_n2,
// PSD realizability takes precedence and the resulting exceedance is diagnosed explicitly via
// cloud_aerosol_cap_exceeded / cloud_aerosol_excess_nc rather than silently ignored.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real enforce_shoc_nc_aerosol_bound (amrex::Real nc,
                                           amrex::Real cldfrac,
                                           const P3WarmOptions& opts) noexcept
{
    const amrex::Real na_tot = opts.aerosol_n1 + opts.aerosol_n2;
    if (na_tot <= amrex::Real(0.0)) {
        return amrex::max(amrex::Real(0.0), nc);
    }
    const amrex::Real fc = (cldfrac > amrex::Real(0.0)) ? cldfrac : amrex::Real(1.0);
    return amrex::max(amrex::Real(0.0), amrex::min(nc, fc * na_tot));
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void record_cloud_aerosol_excess (P3PSDProjection& proj,
                                  amrex::Real cldfrac,
                                  const P3WarmOptions& opts,
                                  bool check_aerosol_cap) noexcept
{
    proj.cloud_aerosol_cap_exceeded = false;
    proj.cloud_aerosol_excess_nc    = amrex::Real(0.0);
    if (!check_aerosol_cap || proj.state.qc < qsmall) {
        return;
    }
    const amrex::Real na_tot = opts.aerosol_n1 + opts.aerosol_n2;
    if (na_tot <= amrex::Real(0.0)) {
        return;
    }
    const amrex::Real fc = (cldfrac > amrex::Real(0.0)) ? cldfrac : amrex::Real(1.0);
    const amrex::Real cap = fc * na_tot;
    if (proj.state.nc > cap) {
        proj.cloud_aerosol_cap_exceeded = true;
        proj.cloud_aerosol_excess_nc    = proj.state.nc - cap;
    }
}

// Option B inhomogeneous-mixing droplet-number sink during partial SHOC cloud evaporation:
// SHOC has already removed dq_evap = shoc_evap * dt from qc, so the fraction of pre-evap
// cloud mass evaporated is dq_evap / (qc + dq_evap), giving ncevp = nc * shoc_evap / (qc + shoc_evap*dt).
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real compute_shoc_evap_number_sink (amrex::Real qc,
                                           amrex::Real nc,
                                           amrex::Real shoc_evap,
                                           amrex::Real dt) noexcept
{
    if (qc < qsmall || nc <= amrex::Real(0.0) || shoc_evap <= amrex::Real(0.0) || dt <= amrex::Real(0.0)) {
        return amrex::Real(0.0);
    }
    return nc * shoc_evap / (qc + shoc_evap * dt);
}

// ============================================================================
// 4. Rain Table Interpolation & PSD Diagnosis / Realizability Projection
// ============================================================================

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real interp_1d_column (amrex::Real x,
                              const amrex::Real* xp,
                              const amrex::Real* fp,
                              int n_rows,
                              int stride,
                              int col) noexcept
{
    if (x <= xp[0]) {
        return fp[col];
    }
    if (x >= xp[n_rows - 1]) {
        return fp[(n_rows - 1) * stride + col];
    }
    int lo = 0;
    int hi = n_rows - 1;
    while (hi - lo > 1) {
        const int mid = lo + (hi - lo) / 2;
        if (xp[mid] <= x) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    const amrex::Real dx = xp[hi] - xp[lo];
    const amrex::Real frac = (dx > amrex::Real(0.0)) ? ((x - xp[lo]) / dx) : amrex::Real(0.0);
    const amrex::Real f0 = fp[lo * stride + col];
    const amrex::Real f1 = fp[hi * stride + col];
    return f0 + frac * (f1 - f0);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void interpolate_rain_table (const P3RainTableView& table,
                             amrex::Real lam,
                             amrex::Real mu,
                             amrex::Real& vn_out,
                             amrex::Real& vm_out,
                             amrex::Real& revap_out) noexcept
{
    if (lam <= amrex::Real(0.0)) {
        vn_out = amrex::Real(0.0);
        vm_out = amrex::Real(0.0);
        revap_out = amrex::Real(0.0);
        return;
    }

    const amrex::Real mu_eval = amrex::min(table.mu_grid[table.n_mu - 1],
                                           amrex::max(table.mu_grid[0], mu));
    const amrex::Real dm = (mu_eval + amrex::Real(1.0)) / lam;

    if (table.n_mu == 1) {
        vn_out    = interp_1d_column(dm, table.dm, table.vn,    table.n_dm, 1, 0);
        vm_out    = interp_1d_column(dm, table.dm, table.vm,    table.n_dm, 1, 0);
        revap_out = interp_1d_column(dm, table.dm, table.revap, table.n_dm, 1, 0);
        return;
    }

    int hi = 1;
    while (hi < table.n_mu - 1 && table.mu_grid[hi] <= mu_eval) {
        ++hi;
    }
    const int lo = hi - 1;
    const amrex::Real mu0 = table.mu_grid[lo];
    const amrex::Real mu1 = table.mu_grid[hi];
    const amrex::Real frac = (mu1 == mu0) ? amrex::Real(0.0) : ((mu_eval - mu0) / (mu1 - mu0));

    const amrex::Real vn0 = interp_1d_column(dm, table.dm, table.vn, table.n_dm, table.n_mu, lo);
    const amrex::Real vn1 = interp_1d_column(dm, table.dm, table.vn, table.n_dm, table.n_mu, hi);
    vn_out = vn0 + frac * (vn1 - vn0);

    const amrex::Real vm0 = interp_1d_column(dm, table.dm, table.vm, table.n_dm, table.n_mu, lo);
    const amrex::Real vm1 = interp_1d_column(dm, table.dm, table.vm, table.n_dm, table.n_mu, hi);
    vm_out = vm0 + frac * (vm1 - vm0);

    const amrex::Real rv0 = interp_1d_column(dm, table.dm, table.revap, table.n_dm, table.n_mu, lo);
    const amrex::Real rv1 = interp_1d_column(dm, table.dm, table.revap, table.n_dm, table.n_mu, hi);
    revap_out = rv0 + frac * (rv1 - rv0);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
P3GammaPSD null_cloud_psd () noexcept
{
    return P3GammaPSD{};
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
P3GammaPSD null_rain_psd () noexcept
{
    P3GammaPSD psd;
    psd.mu = mu_r_constant;
    return psd;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
P3GammaPSD diagnose_cloud_psd (amrex::Real qc,
                               amrex::Real nc,
                               amrex::Real rho,
                               amrex::Real cldfrac = amrex::Real(1.0)) noexcept
{
    if (qc < qsmall) {
        return null_cloud_psd();
    }

    const amrex::Real fc = (cldfrac > amrex::Real(0.0)) ? cldfrac : amrex::Real(1.0);
    const amrex::Real qc_in = qc / fc;
    const amrex::Real nc_in_raw = nc / fc;

    amrex::Real nc_in = amrex::max(nc_in_raw, amrex::Real(nsmall));
    bool projected = (nc_in != nc_in_raw);

    const amrex::Real nc_cm3 = nc_in * amrex::Real(1.0e-6) * rho;
    const amrex::Real denom_mu = amrex::Real(0.0005714) * nc_cm3 + amrex::Real(0.2714);
    amrex::Real mu_c = amrex::Real(1.0) / (denom_mu * denom_mu) - amrex::Real(1.0);
    mu_c = amrex::max(amrex::Real(2.0), amrex::min(amrex::Real(15.0), mu_c));

    const amrex::Real m3_fac = (mu_c + amrex::Real(3.0))
                             * (mu_c + amrex::Real(2.0))
                             * (mu_c + amrex::Real(1.0));
    amrex::Real lam_c = std::cbrt(cons1 * nc_in * m3_fac / qc_in);
    const amrex::Real lam_min = (mu_c + amrex::Real(1.0)) * amrex::Real(2.5e4);
    const amrex::Real lam_max = (mu_c + amrex::Real(1.0)) * amrex::Real(1.0e6);

    if (lam_c < lam_min) {
        lam_c = lam_min;
        nc_in = amrex::Real(6.0) * lam_c * lam_c * lam_c * qc_in / (pi * rho_w * m3_fac);
        projected = true;
    } else if (lam_c > lam_max) {
        lam_c = lam_max;
        nc_in = amrex::Real(6.0) * lam_c * lam_c * lam_c * qc_in / (pi * rho_w * m3_fac);
        projected = true;
    }

    const amrex::Real nc_grid = fc * nc_in;
    const amrex::Real gam_mu1 = std::tgamma(mu_c + amrex::Real(1.0));

    P3GammaPSD psd;
    psd.mu          = mu_c;
    psd.lam         = lam_c;
    psd.n0          = nc_grid * std::pow(lam_c, mu_c + amrex::Real(1.0)) / gam_mu1;
    psd.corrected_N = nc_grid;
    psd.projected   = projected;
    psd.cdist       = nc_grid * (mu_c + amrex::Real(1.0)) / lam_c;
    psd.cdist1      = nc_grid / gam_mu1;
    return psd;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real diagnose_rain_mu_cao2008 (amrex::Real qr,
                                      amrex::Real nr,
                                      const P3RainTableView& table) noexcept
{
    if (qr < qsmall) {
        return amrex::Real(0.0);
    }
    const amrex::Real nr_work = amrex::max(nr, amrex::Real(nsmall));
    const amrex::Real inv_dum = std::cbrt(qr / (pi * rho_w * nr_work));
    if (inv_dum < amrex::Real(282.0e-6)) {
        return amrex::Real(8.282);
    }
    if (inv_dum >= amrex::Real(502.0e-6)) {
        return amrex::Real(0.0);
    }

    amrex::Real rdumii = (inv_dum - amrex::Real(250.0e-6)) * amrex::Real(1.0e6) * amrex::Real(0.5);
    rdumii = amrex::max(amrex::Real(1.0), amrex::min(amrex::Real(150.0), rdumii));
    int dumi = static_cast<int>(rdumii);
    dumi = amrex::max(1, amrex::min(149, dumi));
    const amrex::Real frac = rdumii - static_cast<amrex::Real>(dumi);
    return table.cao_mu[dumi - 1] + frac * (table.cao_mu[dumi] - table.cao_mu[dumi - 1]);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
P3GammaPSD diagnose_rain_psd (amrex::Real qr,
                              amrex::Real nr,
                              P3RainShapeClosure rain_shape,
                              const P3RainTableView& table) noexcept
{
    if (qr < qsmall) {
        return null_rain_psd();
    }

    const amrex::Real mu_r = (rain_shape == P3RainShapeClosure::Cao2008Diagnostic)
        ? diagnose_rain_mu_cao2008(qr, nr, table)
        : mu_r_constant;

    amrex::Real nr_work = amrex::max(nr, amrex::Real(nsmall));
    bool projected = (nr_work != nr);

    const amrex::Real m3_fac = (mu_r + amrex::Real(3.0))
                             * (mu_r + amrex::Real(2.0))
                             * (mu_r + amrex::Real(1.0));
    amrex::Real lam_r = std::cbrt(cons1 * nr_work * m3_fac / qr);
    const amrex::Real lam_min = (mu_r + amrex::Real(1.0)) * inv_drmax;
    const amrex::Real lam_max = (mu_r + amrex::Real(1.0)) * amrex::Real(1.0e5);

    if (lam_r < lam_min) {
        lam_r = lam_min;
        nr_work = amrex::Real(6.0) * lam_r * lam_r * lam_r * qr / (pi * rho_w * m3_fac);
        projected = true;
    } else if (lam_r > lam_max) {
        lam_r = lam_max;
        nr_work = amrex::Real(6.0) * lam_r * lam_r * lam_r * qr / (pi * rho_w * m3_fac);
        projected = true;
    }

    const amrex::Real gam_mu1 = std::tgamma(mu_r + amrex::Real(1.0));
    const amrex::Real cdist = nr_work / gam_mu1;

    P3GammaPSD psd;
    psd.mu          = mu_r;
    psd.lam         = lam_r;
    psd.n0          = nr_work * std::pow(lam_r, mu_r + amrex::Real(1.0)) / gam_mu1;
    psd.corrected_N = nr_work;
    psd.projected   = projected;
    psd.cdist       = cdist;
    psd.cdist1      = cdist;
    return psd;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
P3PSDProjection project_state_to_psd (const P3WarmState& state,
                                      amrex::Real rho,
                                      P3RainShapeClosure rain_shape,
                                      const P3RainTableView& table,
                                      amrex::Real cldfrac = amrex::Real(1.0)) noexcept
{
    P3PSDProjection proj;
    proj.cloud = diagnose_cloud_psd(state.qc, state.nc, rho, cldfrac);
    proj.rain  = diagnose_rain_psd(state.qr, state.nr, rain_shape, table);
    const amrex::Real nc_new = (state.qc >= qsmall) ? proj.cloud.corrected_N : amrex::Real(0.0);
    const amrex::Real nr_new = (state.qr >= qsmall) ? proj.rain.corrected_N  : amrex::Real(0.0);

    proj.state = state;
    proj.state.nc = nc_new;
    proj.state.nr = nr_new;
    proj.cloud_number_delta = nc_new - state.nc;
    proj.rain_number_delta  = nr_new - state.nr;
    proj.iterations = 1;
    return proj;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
P3PSDProjection project_state_to_psd_realizable (const P3WarmState& state,
                                                 amrex::Real rho,
                                                 P3RainShapeClosure rain_shape,
                                                 const P3RainTableView& table,
                                                 amrex::Real cldfrac = amrex::Real(1.0),
                                                 int max_iterations = 8,
                                                 amrex::Real rtol = amrex::Real(1.0e-12),
                                                 amrex::Real atol = amrex::Real(1.0e-12)) noexcept
{
    const P3WarmState initial = state;
    P3WarmState current = state;
    P3PSDProjection result;

    for (int iter = 1; iter <= max_iterations; ++iter) {
        const P3PSDProjection step = project_state_to_psd(current, rho, rain_shape, table, cldfrac);
        const P3WarmState next = step.state;
        const amrex::Real dc = amrex::Math::abs(next.nc - current.nc);
        const amrex::Real dr = amrex::Math::abs(next.nr - current.nr);
        const amrex::Real ctol = atol + rtol * amrex::max(amrex::max(amrex::Math::abs(next.nc),
                                                                     amrex::Math::abs(current.nc)),
                                                          amrex::Real(1.0));
        const amrex::Real rtol_abs = atol + rtol * amrex::max(amrex::max(amrex::Math::abs(next.nr),
                                                                         amrex::Math::abs(current.nr)),
                                                              amrex::Real(1.0));
        current = next;
        if (dc <= ctol && dr <= rtol_abs) {
            result.state = current;
            result.cloud = diagnose_cloud_psd(current.qc, current.nc, rho, cldfrac);
            result.rain  = diagnose_rain_psd(current.qr, current.nr, rain_shape, table);
            result.cloud_number_delta = current.nc - initial.nc;
            result.rain_number_delta  = current.nr - initial.nr;
            result.iterations = iter;
            return result;
        }
    }

    result.state = current;
    result.cloud = diagnose_cloud_psd(current.qc, current.nc, rho, cldfrac);
    result.rain  = diagnose_rain_psd(current.qr, current.nr, rain_shape, table);
    result.cloud_number_delta = current.nc - initial.nc;
    result.rain_number_delta  = current.nr - initial.nr;
    result.iterations = max_iterations;
    return result;
}

// ============================================================================
// 5. Process Closures
// ============================================================================

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real compute_prescribed_cloud_initiation (amrex::Real sup_old,
                                                 amrex::Real qc,
                                                 amrex::Real qv_ref,
                                                 amrex::Real T,
                                                 amrex::Real p,
                                                 amrex::Real rho,
                                                 amrex::Real dt,
                                                 amrex::Real prescribed_nc_cm3,
                                                 bool is_first_step) noexcept
{
    if (is_first_step || sup_old <= amrex::Real(1.0e-6) || dt <= amrex::Real(0.0)) {
        return amrex::Real(0.0);
    }
    const amrex::Real nc_target = prescribed_nc_mixing_ratio(prescribed_nc_cm3, rho, amrex::Real(1.0));
    const amrex::Real dum_init  = amrex::max(amrex::Real(0.0), nc_target * cons7 - qc);
    if (dum_init <= amrex::Real(0.0)) {
        return amrex::Real(0.0);
    }
    const amrex::Real qvs_now = qv_sat(T, p, false);
    const amrex::Real dqsdT   = lv * qvs_now / (rv * T * T);
    const amrex::Real ab      = amrex::Real(1.0) + dqsdT * lv / cp;
    const amrex::Real sat_cap = amrex::max(amrex::Real(0.0), (qv_ref - qvs_now) / ab);
    return amrex::min(dum_init, sat_cap) / dt;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void compute_activation (amrex::Real supersat,
                         amrex::Real nc,
                         amrex::Real T,
                         amrex::Real dt,
                         bool is_first_step,
                         const P3WarmOptions& opts,
                         amrex::Real& qcnuc,
                         amrex::Real& ncnuc) noexcept
{
    if (supersat <= amrex::Real(1.0e-6) || dt <= amrex::Real(0.0)) {
        qcnuc = amrex::Real(0.0);
        ncnuc = amrex::Real(0.0);
        return;
    }

    const amrex::Real nanew1 = opts.aerosol_n1;
    const amrex::Real nanew2 = opts.aerosol_n2;
    if (nanew1 <= amrex::Real(0.0) && nanew2 <= amrex::Real(0.0)) {
        qcnuc = amrex::Real(0.0);
        ncnuc = amrex::Real(0.0);
        return;
    }

    const amrex::Real bact_eff = opts.effective_aerosol_bact();
    if (bact_eff <= amrex::Real(0.0)) {
        qcnuc = amrex::Real(0.0);
        ncnuc = amrex::Real(0.0);
        return;
    }

    const amrex::Real inv_sqrt_b = amrex::Real(1.0) / std::sqrt(bact_eff);
    const amrex::Real sigvl = amrex::max(amrex::Real(1.0e-3),
                                         amrex::Real(0.0761) - amrex::Real(1.55e-4) * (T - t0));
    const amrex::Real aact = amrex::Real(2.0) * mw * sigvl / (rho_w * rr_univ * T);

    amrex::Real act1 = amrex::Real(0.0);
    if (nanew1 > amrex::Real(0.0)) {
        const amrex::Real inv_rm1 = amrex::Real(1.0) / opts.aerosol_rm1;
        const amrex::Real sm1 = amrex::Real(2.0) * inv_sqrt_b
                              * std::pow(aact * (amrex::Real(1.0) / amrex::Real(3.0)) * inv_rm1, amrex::Real(1.5));
        const amrex::Real uu1 = amrex::Real(2.0) * std::log(sm1 / supersat)
                              / (amrex::Real(4.242) * std::log(opts.aerosol_sig1));
        act1 = nanew1 * amrex::Real(0.5) * (amrex::Real(1.0) - std::erf(uu1));
    }

    amrex::Real act2 = amrex::Real(0.0);
    if (nanew2 > amrex::Real(0.0)) {
        const amrex::Real inv_rm2 = amrex::Real(1.0) / opts.aerosol_rm2;
        const amrex::Real sm2 = amrex::Real(2.0) * inv_sqrt_b
                              * std::pow(aact * (amrex::Real(1.0) / amrex::Real(3.0)) * inv_rm2, amrex::Real(1.5));
        const amrex::Real uu2 = amrex::Real(2.0) * std::log(sm2 / supersat)
                              / (amrex::Real(4.242) * std::log(opts.aerosol_sig2));
        act2 = nanew2 * amrex::Real(0.5) * (amrex::Real(1.0) - std::erf(uu2));
    }

    const amrex::Real target = amrex::min(nanew1 + nanew2, act1 + act2);
    ncnuc = amrex::max(amrex::Real(0.0), (target - nc) / dt);
    qcnuc = is_first_step ? amrex::Real(0.0) : (ncnuc * cons7);
}

// Option B: Abdul-Razzak & Ghan (2000) subgrid activation using the runtime-configured
// lognormal aerosol modes and SHOC's subgrid updraft variance w_sec.
// Activation only produces droplet number (qcnuc = 0) because SHOC owns cloud mass.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real compute_shoc_arg_smax (amrex::Real w_star,
                                   amrex::Real T,
                                   amrex::Real p,
                                   amrex::Real es,
                                   const P3WarmOptions& opts) noexcept
{
    const amrex::Real nanew1 = opts.aerosol_n1;
    const amrex::Real nanew2 = opts.aerosol_n2;
    if (w_star <= amrex::Real(0.0) || T <= amrex::Real(0.0) || p <= amrex::Real(0.0) || es <= amrex::Real(0.0)) {
        return amrex::Real(0.0);
    }
    if (nanew1 <= amrex::Real(0.0) && nanew2 <= amrex::Real(0.0)) {
        return amrex::Real(0.0);
    }

    const amrex::Real bact_eff = opts.effective_aerosol_bact();
    if (bact_eff <= amrex::Real(0.0)) {
        return amrex::Real(0.0);
    }

    const amrex::Real mu_air = dynamic_viscosity(T);
    const amrex::Real dv = vapor_diffusivity(T, p);
    const amrex::Real ka = amrex::Real(1.414e3) * mu_air;
    const amrex::Real G_coeff = amrex::Real(1.0) / (
        rho_w * rv * T / (es * dv)
        + (rho_w * lv / (ka * T)) * (lv / (rv * T) - amrex::Real(1.0)));

    const amrex::Real alpha = (grav / T) * (lv / (cp * rv * T) - amrex::Real(1.0) / rd);
    if (alpha <= amrex::Real(0.0) || G_coeff <= amrex::Real(0.0)) {
        return amrex::Real(0.0);
    }

    const amrex::Real gamma_arg = p / (epsilon * es) + (lv * lv) / (cp * rv * T * T);
    const amrex::Real sigvl = amrex::max(amrex::Real(1.0e-3),
                                         amrex::Real(0.0761) - amrex::Real(1.55e-4) * (T - t0));
    const amrex::Real aact = amrex::Real(2.0) * mw * sigvl / (rho_w * rr_univ * T);
    const amrex::Real inv_sqrt_b = amrex::Real(1.0) / std::sqrt(bact_eff);

    const amrex::Real aw_over_G = alpha * w_star / G_coeff;
    const amrex::Real sqrt_aw_over_G = std::sqrt(aw_over_G);
    const amrex::Real aw_over_G_32 = aw_over_G * sqrt_aw_over_G;
    const amrex::Real zeta = (amrex::Real(2.0) * aact / amrex::Real(3.0)) * sqrt_aw_over_G;

    amrex::Real inv_smax_sq = amrex::Real(0.0);
    if (nanew1 > amrex::Real(0.0)) {
        const amrex::Real inv_rm1 = amrex::Real(1.0) / opts.aerosol_rm1;
        const amrex::Real ln_s1 = std::log(opts.aerosol_sig1);
        const amrex::Real f1 = amrex::Real(0.5) * std::exp(amrex::Real(2.5) * ln_s1 * ln_s1);
        const amrex::Real g1 = amrex::Real(1.0) + amrex::Real(0.25) * ln_s1;
        const amrex::Real sm1 = amrex::Real(2.0) * inv_sqrt_b
                              * std::pow(aact * (amrex::Real(1.0) / amrex::Real(3.0)) * inv_rm1, amrex::Real(1.5));
        const amrex::Real eta1 = aw_over_G_32 / (amrex::Real(2.0) * pi * rho_w * gamma_arg * nanew1);
        const amrex::Real sm1_sq = sm1 * sm1;
        inv_smax_sq += (f1 * std::pow(zeta / eta1, amrex::Real(1.5))
                      + g1 * std::pow(sm1_sq / (eta1 + amrex::Real(3.0) * zeta), amrex::Real(0.75))) / sm1_sq;
    }
    if (nanew2 > amrex::Real(0.0)) {
        const amrex::Real inv_rm2 = amrex::Real(1.0) / opts.aerosol_rm2;
        const amrex::Real ln_s2 = std::log(opts.aerosol_sig2);
        const amrex::Real f2 = amrex::Real(0.5) * std::exp(amrex::Real(2.5) * ln_s2 * ln_s2);
        const amrex::Real g2 = amrex::Real(1.0) + amrex::Real(0.25) * ln_s2;
        const amrex::Real sm2 = amrex::Real(2.0) * inv_sqrt_b
                              * std::pow(aact * (amrex::Real(1.0) / amrex::Real(3.0)) * inv_rm2, amrex::Real(1.5));
        const amrex::Real eta2 = aw_over_G_32 / (amrex::Real(2.0) * pi * rho_w * gamma_arg * nanew2);
        const amrex::Real sm2_sq = sm2 * sm2;
        inv_smax_sq += (f2 * std::pow(zeta / eta2, amrex::Real(1.5))
                      + g2 * std::pow(sm2_sq / (eta2 + amrex::Real(3.0) * zeta), amrex::Real(0.75))) / sm2_sq;
    }

    if (inv_smax_sq <= amrex::Real(0.0)) {
        return amrex::Real(0.0);
    }
    return amrex::Real(1.0) / std::sqrt(inv_smax_sq);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real compute_shoc_subgrid_activation (amrex::Real qc,
                                             amrex::Real nc,
                                             amrex::Real nc_pre_proj,
                                             amrex::Real T,
                                             amrex::Real p,
                                             amrex::Real es,
                                             amrex::Real sup_old,
                                             amrex::Real cldfrac,
                                             amrex::Real shoc_cond,
                                             amrex::Real w_sec,
                                             amrex::Real dt,
                                             const P3WarmOptions& opts) noexcept
{
    if (qc < qsmall || dt <= amrex::Real(0.0)) {
        return amrex::Real(0.0);
    }

    // Activate where SHOC is actively condensing cloud water, where a newly formed
    // cloud had no droplets prior to PSD repair (nc_pre_proj <= nsmall), or where
    // grid-mean supersaturation is positive.
    const bool zero_pre_proj = (nc_pre_proj <= nsmall);
    const bool activate_now = (shoc_cond > amrex::Real(0.0))
                           || zero_pre_proj
                           || (sup_old > amrex::Real(1.0e-6));
    if (!activate_now) {
        return amrex::Real(0.0);
    }

    const amrex::Real w_star = amrex::max(opts.shoc_w_min, std::sqrt(amrex::max(amrex::Real(0.0), w_sec)));
    const amrex::Real smax = compute_shoc_arg_smax(w_star, T, p, es, opts);
    const amrex::Real s_eff = amrex::max(smax, amrex::max(amrex::Real(0.0), sup_old));
    if (s_eff <= amrex::Real(1.0e-6)) {
        return amrex::Real(0.0);
    }

    const amrex::Real fc = (cldfrac > amrex::Real(0.0)) ? cldfrac : amrex::Real(1.0);
    const amrex::Real nc_base = zero_pre_proj ? nc_pre_proj : nc;
    amrex::Real dummy_qcnuc = amrex::Real(0.0);
    amrex::Real ncnuc_in = amrex::Real(0.0);
    compute_activation(s_eff, nc_base / fc, T, dt, /*is_first_step=*/true, opts,
                       dummy_qcnuc, ncnuc_in);
    // If PSD repair already seeded a positive nc > nc_base on a zero-droplet cloud,
    // subtract the pre-seeded portion so total updated nc matches the physical target.
    const amrex::Real ncnuc_grid = fc * ncnuc_in;
    if (zero_pre_proj && nc > nc_base) {
        return amrex::max(amrex::Real(0.0), ncnuc_grid - (nc - nc_base) / dt);
    }
    return ncnuc_grid;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void compute_condensation_evaporation (const P3WarmState& state,
                                       const P3HostForcing& host,
                                       const P3ThermoState& thermo_eval,
                                       const P3GammaPSD& cloud_psd,
                                       const P3GammaPSD& rain_psd,
                                       amrex::Real dt,
                                       const P3RainTableView& table,
                                       const P3WarmOptions& opts,
                                       bool do_cloud_cond,
                                       amrex::Real& qccon,
                                       amrex::Real& qcevp,
                                       amrex::Real& qrcon,
                                       amrex::Real& qrevp,
                                       amrex::Real& nrevp) noexcept
{
    const amrex::Real T = thermo_eval.T;
    const amrex::Real p = state.p;
    const amrex::Real T_old = host.theta_old * thermo_eval.exner;
    const amrex::Real qvs_old = qv_sat(amrex::max(T_old, amrex::Real(1.0)), p, false);

    const amrex::Real mu_air = dynamic_viscosity(T);
    const amrex::Real dv = vapor_diffusivity(T, p);
    const amrex::Real sc = mu_air / (thermo_eval.rho * dv);
    const amrex::Real dqsdT = lv * qvs_old / (rv * T * T);
    const amrex::Real ab = amrex::Real(1.0) + dqsdT * lv / cp;

    amrex::Real epsc = amrex::Real(0.0);
    if (do_cloud_cond && state.qc >= qsmall && cloud_psd.corrected_N > amrex::Real(0.0)) {
        epsc = amrex::Real(2.0) * pi * thermo_eval.rho * dv * cloud_psd.cdist;
    }

    amrex::Real epsr = amrex::Real(0.0);
    if (state.qr >= qsmall && rain_psd.corrected_N > amrex::Real(0.0)) {
        amrex::Real vn_unused = amrex::Real(0.0);
        amrex::Real vm_unused = amrex::Real(0.0);
        amrex::Real vent = amrex::Real(0.0);
        interpolate_rain_table(table, rain_psd.lam, rain_psd.mu, vn_unused, vm_unused, vent);
        epsr = amrex::Real(2.0) * pi * rain_psd.cdist * thermo_eval.rho * dv
             * (f1r * std::tgamma(rain_psd.mu + amrex::Real(2.0)) / rain_psd.lam
                + f2r * std::sqrt(thermo_eval.rho / mu_air) * std::cbrt(sc) * vent);
    }

    const amrex::Real xx = amrex::max(amrex::Real(1.0e-20), epsc + epsr);
    const amrex::Real inv_xx = amrex::Real(1.0) / xx;

    const amrex::Real aaa = (state.qv - host.qv_old) / dt - dqsdT * (T - T_old) / dt;
    const amrex::Real ssat = host.qv_old - qvs_old;
    const amrex::Real sup = ssat / qvs_old;
    const amrex::Real relax = -std::expm1(-xx * dt);

    amrex::Real signed_c = amrex::Real(0.0);
    if (do_cloud_cond && state.qc >= qsmall && epsc > amrex::Real(0.0)) {
        signed_c = (aaa * epsc * inv_xx
                  + (ssat - aaa * inv_xx) * (amrex::Real(1.0) / dt) * epsc * inv_xx * relax) / ab;
    }

    amrex::Real signed_r = amrex::Real(0.0);
    if (state.qr >= qsmall && epsr > amrex::Real(0.0)) {
        signed_r = (aaa * epsr * inv_xx
                  + (ssat - aaa * inv_xx) * (amrex::Real(1.0) / dt) * epsr * inv_xx * relax) / ab;
    }

    if (do_cloud_cond && sup < amrex::Real(-0.001) && state.qc < amrex::Real(1.0e-12)) {
        signed_c = -state.qc / dt;
    }
    if (sup < amrex::Real(-0.001) && state.qr < amrex::Real(1.0e-12)) {
        signed_r = -state.qr / dt;
    }

    if (do_cloud_cond) {
        if (signed_c < amrex::Real(0.0)) {
            qcevp = -signed_c;
            qccon = amrex::Real(0.0);
        } else {
            qccon = amrex::min(signed_c, state.qv / dt);
            qcevp = amrex::Real(0.0);
        }
    } else {
        qccon = amrex::Real(0.0);
        qcevp = amrex::Real(0.0);
    }

    if (signed_r < amrex::Real(0.0)) {
        qrevp = -signed_r;
        qrcon = amrex::Real(0.0);
        nrevp = (state.qr > amrex::Real(0.0))
            ? (opts.rain_evap_gamma() * qrevp * (state.nr / state.qr))
            : amrex::Real(0.0);
    } else {
        // Explicit asymmetric split under SHOC: SHOC's total-water PDF owns non-precipitating
        // cloud condensation/evaporation and excludes rain. Rain still evaporates in subsaturated
        // air (qrevp > 0), while vapor deposition onto rain (qrcon) is intentionally suppressed
        // to avoid competing with SHOC's condensation budget.
        qrcon = do_cloud_cond ? amrex::min(signed_r, state.qv / dt) : amrex::Real(0.0);
        qrevp = amrex::Real(0.0);
        nrevp = amrex::Real(0.0);
    }
}

// P3 diameter-gamma mu_c in [2, 15] -> SB2001 mass-gamma shape nu lookup table (dnu)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real p3_mass_shape_nu_from_mu_c (amrex::Real mu_c) noexcept
{
    constexpr amrex::Real dnu[16] = {
        amrex::Real( 0.000), amrex::Real(-0.557), amrex::Real(-0.430), amrex::Real(-0.307),
        amrex::Real(-0.186), amrex::Real(-0.067), amrex::Real( 0.050), amrex::Real( 0.167),
        amrex::Real( 0.282), amrex::Real( 0.397), amrex::Real( 0.512), amrex::Real( 0.626),
        amrex::Real( 0.739), amrex::Real( 0.853), amrex::Real( 0.966), amrex::Real( 0.966)
    };
    const amrex::Real mu_clamped = amrex::max(amrex::Real(1.0), amrex::min(amrex::Real(15.0), mu_c));
    const int dumi = static_cast<int>(mu_clamped);
    const int idx0 = amrex::max(0, amrex::min(14, dumi - 1));
    const amrex::Real frac = mu_clamped - static_cast<amrex::Real>(dumi);
    return dnu[idx0] + (dnu[idx0 + 1] - dnu[idx0]) * frac;
}

// Seifert & Onishi (2016, ACP 16, 12127-12141) turbulent collision-coalescence
// enhancement factors: Eqs. (13)-(16), Table 1, Eqs. (19)-(20), and Sect. 5.1.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void compute_so16_enhancements (amrex::Real r_bar_um,
                                amrex::Real x_bar_r,
                                amrex::Real nu_in,
                                amrex::Real eps_si_in,
                                const P3WarmOptions& opts,
                                amrex::Real& eta_au,
                                amrex::Real& eta_ac,
                                amrex::Real& eta_sc) noexcept
{
    eta_au = amrex::Real(1.0);
    eta_ac = amrex::Real(1.0);
    eta_sc = amrex::Real(1.0);

    if (opts.turb_enhance == P3TurbEnhanceScheme::None) {
        return;
    }

    const amrex::Real eps_raw = (opts.so16_eps_override >= amrex::Real(0.0))
        ? opts.so16_eps_override
        : eps_si_in;
    const amrex::Real eps_si = amrex::min(opts.so16_eps_max, amrex::max(amrex::Real(0.0), eps_raw));
    if (eps_si <= amrex::Real(0.0)) {
        return;
    }

    // SO16 Table 1 and Eqs. (13), (19), (20) use epsilon in CGS [cm^2 s^-3] = 1e4 * [m^2 s^-3].
    const amrex::Real eps_cgs = eps_si * amrex::Real(1.0e4);
    const amrex::Real re_lam = (opts.so16_re_lambda_override > amrex::Real(0.0))
        ? opts.so16_re_lambda_override
        : amrex::Real(10000.0) * std::pow(eps_cgs / amrex::Real(100.0), amrex::Real(1.0) / amrex::Real(6.0));
    const amrex::Real re_safe = amrex::max(amrex::Real(1.0), re_lam);

    // Clamp nu to SO16 Table 1 calibration range [0, 4] (avoids rational-function poles).
    const amrex::Real nu = amrex::max(amrex::Real(0.0), amrex::min(amrex::Real(4.0), nu_in));

    constexpr amrex::Real x_star = amrex::Real(2.6e-10); // [kg]

    amrex::Real p_exp, a1, a2, a3, b1, b2, b3, c1, c2, c3, beta_cc;
    if (opts.turb_enhance == P3TurbEnhanceScheme::SO16_AyalaWang) {
        p_exp   = amrex::Real( 0.25);
        a1      = amrex::Real( 7.432e-4);
        a2      = amrex::Real(-6.993e-5);
        a3      = amrex::Real(-9.497e-2);
        b1      = amrex::Real(10.73);
        b2      = amrex::Real(13.56);
        b3      = amrex::Real( 1.005);
        c1      = amrex::Real( 6.607);
        c2      = amrex::Real( 2.547);
        c3      = amrex::Real( 0.2350);
        beta_cc = amrex::Real( 3.480e-4);
    } else {
        // SO16_Onishi
        p_exp   = amrex::Real(-0.125);
        a1      = amrex::Real( 3.985e-3);
        a2      = amrex::Real( 6.210e-3);
        a3      = amrex::Real( 1.331);
        b1      = amrex::Real(13.81);
        b2      = amrex::Real( 9.980);
        b3      = amrex::Real( 0.5018);
        c1      = amrex::Real( 6.325);
        c2      = amrex::Real(-0.9238);
        c3      = amrex::Real(-0.1528);
        beta_cc = amrex::Real( 2.026e-3);
    }

    const amrex::Real alpha_cc = (a1 + a2 * nu) / (amrex::Real(1.0) + a3 * nu);
    const amrex::Real r_cc     = (b1 + b2 * nu) / (amrex::Real(1.0) + b3 * nu);
    const amrex::Real sigma_cc = (c1 + c2 * nu) / (amrex::Real(1.0) + c3 * nu);
    const amrex::Real z_arg    = (r_bar_um - r_cc) / sigma_cc;
    const amrex::Real gauss    = std::exp(-z_arg * z_arg);

    eta_au = amrex::max(amrex::Real(1.0),
                        amrex::Real(1.0) + eps_cgs * std::pow(re_safe, p_exp)
                                           * (alpha_cc * gauss + beta_cc));

    if (opts.so16_enhance_accretion) {
        if (opts.turb_enhance == P3TurbEnhanceScheme::SO16_AyalaWang) {
            // SO16 Eq. (19): c_hat_r = 0.05 cm^(-1/2) s^(3/4)
            const amrex::Real eta_r = amrex::Real(1.0) + amrex::Real(0.05) * std::pow(eps_cgs, amrex::Real(0.25));
            eta_ac = eta_r;
            eta_sc = eta_r;
        } else {
            // SO16 Eq. (20): c_check_r = 0.8e-3 cm^(-2) s^3, capped at (x*/x_bar_r)^(2/3) <= 1
            // so small nascent raindrops (x_bar_r < x*) do not diverge.
            const amrex::Real size_fac = (x_bar_r > x_star)
                ? std::pow(x_star / x_bar_r, amrex::Real(2.0) / amrex::Real(3.0))
                : amrex::Real(1.0);
            const amrex::Real eta_r = amrex::Real(1.0) + amrex::Real(0.8e-3) * eps_cgs * size_fac;
            eta_ac = eta_r;
            eta_sc = eta_r;
        }
    }
}

// Seifert & Beheng (2001, Atmos. Res. 59-60, 265-281, Appendix A Eqs. A.1-A.9)
// warm-rain autoconversion, cloud self-collection, and accretion, with optional
// Seifert & Onishi (2016) turbulent enhancement factors.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void compute_autoconversion_accretion_sb2001 (amrex::Real qc,
                                              amrex::Real nc,
                                              amrex::Real qr,
                                              amrex::Real nr,
                                              amrex::Real rho,
                                              amrex::Real mu_c,
                                              amrex::Real eps_si,
                                              const P3WarmOptions& opts,
                                              amrex::Real& qcaut,
                                              amrex::Real& ncautr,
                                              amrex::Real& ncautc,
                                              amrex::Real& ncslf,
                                              amrex::Real& qcacc,
                                              amrex::Real& ncacc,
                                              amrex::Real& eta_sc_out,
                                              amrex::Real cldfrac = amrex::Real(1.0)) noexcept
{
    qcaut = ncautr = ncautc = ncslf = amrex::Real(0.0);
    qcacc = ncacc = amrex::Real(0.0);
    eta_sc_out = amrex::Real(1.0);

    constexpr amrex::Real x_star = amrex::Real(2.6e-10); // [kg] SB2001 Eq. (4) / SO16 Sect. 3
    constexpr amrex::Real k_cc0  = amrex::Real(9.44e9);  // [m^3 kg^-2 s^-1] SB2001 Eq. (4)
    constexpr amrex::Real k_cr   = amrex::Real(5.78);    // [m^3 kg^-1 s^-1] SB2001 Eq. (4)

    const amrex::Real fc = (cldfrac > amrex::Real(0.0)) ? cldfrac : amrex::Real(1.0);
    const amrex::Real qc_in = qc / fc;
    const amrex::Real nc_in = nc / fc;
    const amrex::Real nu = (opts.sb2001_nu_mode == P3SB2001NuMode::P3MucTable)
        ? p3_mass_shape_nu_from_mu_c(mu_c)
        : opts.sb2001_nu;

    const amrex::Real x_bar_c = (qc_in >= qsmall && nc_in > amrex::Real(0.0))
        ? (qc_in / nc_in) : amrex::Real(0.0);
    const amrex::Real r_bar_um = (x_bar_c > amrex::Real(0.0))
        ? (std::cbrt(amrex::Real(3.0) * x_bar_c / (amrex::Real(4.0) * pi * rho_w)) * amrex::Real(1.0e6))
        : amrex::Real(0.0);
    const amrex::Real x_bar_r = (qr >= qsmall && nr > amrex::Real(0.0))
        ? (qr / nr) : x_star;

    amrex::Real eta_au = amrex::Real(1.0);
    amrex::Real eta_ac = amrex::Real(1.0);
    amrex::Real eta_sc = amrex::Real(1.0);
    compute_so16_enhancements(r_bar_um, x_bar_r, nu, eps_si, opts, eta_au, eta_ac, eta_sc);
    eta_sc_out = eta_sc;

    const amrex::Real k_cc = k_cc0 * eta_au;
    const amrex::Real q_tot = qc_in + qr;
    const amrex::Real tau = (q_tot > amrex::Real(0.0))
        ? amrex::max(amrex::Real(0.0), amrex::min(amrex::Real(1.0) - amrex::Real(1.0e-6), qr / q_tot))
        : amrex::Real(0.0);

    // Autoconversion: SB2001 Eqs. (A.1), (A.5), (A.7), (28)
    if (qc_in >= amrex::Real(1.0e-8) && nc_in > amrex::Real(0.0)) {
        const amrex::Real tau_p = std::pow(tau, amrex::Real(0.68));
        const amrex::Real omt   = amrex::Real(1.0) - tau_p;
        const amrex::Real phi_au = amrex::Real(600.0) * tau_p * omt * omt * omt;
        const amrex::Real one_minus_tau = amrex::Real(1.0) - tau;
        const amrex::Real shape_fac = (nu + amrex::Real(2.0)) * (nu + amrex::Real(4.0))
                                    / ((nu + amrex::Real(1.0)) * (nu + amrex::Real(1.0)));

        qcaut  = fc * (k_cc / (amrex::Real(20.0) * x_star)) * shape_fac
               * rho * qc_in * qc_in * x_bar_c * x_bar_c
               * (amrex::Real(1.0) + phi_au / (one_minus_tau * one_minus_tau));
        ncautc = (amrex::Real(2.0) / x_star) * qcaut;
        ncautr = (amrex::Real(1.0) / x_star) * qcaut;
    }

    // Cloud droplet self-collection: SB2001 Eq. (A.9), clamped <= 0 so self-collection
    // never becomes a spurious droplet source when Phi_au/(1-tau)^2 is large.
    if (qc >= qsmall && nc > amrex::Real(0.0)) {
        const amrex::Real total_cc_loss = fc * k_cc * ((nu + amrex::Real(2.0)) / (nu + amrex::Real(1.0)))
                                        * rho * qc_in * qc_in;
        ncslf = amrex::min(amrex::Real(0.0), -total_cc_loss + ncautc);
    }

    // Accretion: SB2001 Eqs. (A.2), (A.6), (29) + SO16 Eq. (17)
    if (qc >= qsmall && qr >= qsmall && nc > amrex::Real(0.0)) {
        const amrex::Real ratio_ac = tau / (tau + amrex::Real(5.0e-4));
        const amrex::Real r2 = ratio_ac * ratio_ac;
        const amrex::Real phi_ac = r2 * r2;
        qcacc = k_cr * rho * qc * qr * phi_ac * eta_ac;
        ncacc = qcacc * nc / qc;
    }
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void compute_autoconversion_accretion (amrex::Real qc,
                                       amrex::Real nc,
                                       amrex::Real qr,
                                       amrex::Real rho,
                                       amrex::Real& qcaut,
                                       amrex::Real& ncautr,
                                       amrex::Real& ncautc,
                                       amrex::Real& qcacc,
                                       amrex::Real& ncacc,
                                       amrex::Real cldfrac = amrex::Real(1.0)) noexcept
{
    qcaut = ncautr = ncautc = amrex::Real(0.0);
    qcacc = ncacc = amrex::Real(0.0);

    const amrex::Real fc = (cldfrac > amrex::Real(0.0)) ? cldfrac : amrex::Real(1.0);
    const amrex::Real qc_in = qc / fc;
    const amrex::Real nc_in = nc / fc;

    if (qc_in >= amrex::Real(1.0e-8) && nc_in > amrex::Real(0.0)) {
        const amrex::Real nc_cm3 = nc_in * rho * amrex::Real(1.0e-6);
        if (nc_cm3 > amrex::Real(0.0)) {
            qcaut  = amrex::Real(1350.0) * std::pow(qc_in, amrex::Real(2.47))
                   * std::pow(nc_cm3, amrex::Real(-1.79)) * fc;
            ncautr = qcaut * cons3;
            ncautc = qcaut * nc / qc;
        }
    }

    if (qc >= qsmall && qr >= qsmall && nc > amrex::Real(0.0)) {
        qcacc = amrex::Real(67.0) * std::pow(qc_in * qr, amrex::Real(1.15)) * fc;
        ncacc = qcacc * nc / qc;
    }
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real compute_rain_self_collection_breakup (amrex::Real qr,
                                                  amrex::Real nr,
                                                  amrex::Real rho,
                                                  amrex::Real eta_sc = amrex::Real(1.0)) noexcept
{
    if (qr < qsmall) {
        return amrex::Real(0.0);
    }
    const amrex::Real nr_work = amrex::max(nr, amrex::Real(nsmall));
    const amrex::Real size = std::cbrt(qr / (pi * rho_w * nr_work));
    constexpr amrex::Real threshold = amrex::Real(280.0e-6);
    const amrex::Real modifier = (size < threshold)
        ? amrex::Real(1.0)
        : (amrex::Real(2.0) - std::exp(amrex::Real(2300.0) * (size - threshold)));
    return modifier * amrex::Real(5.78) * eta_sc * nr_work * qr * rho;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
P3WarmRates compute_warm_raw_rates (const P3WarmState& state,
                                    const P3HostForcing& host,
                                    const P3ThermoState& thermo_eval,
                                    const P3GammaPSD& cloud_psd,
                                    const P3GammaPSD& rain_psd,
                                    amrex::Real dt,
                                    const P3RainTableView& table,
                                    const P3WarmOptions& opts,
                                    const P3ShocCellContext& shoc_ctx,
                                    bool is_first_step = false,
                                    amrex::Real nc_pre_proj = amrex::Real(-1.0)) noexcept
{
    P3WarmRates r;
    const amrex::Real T_old = host.theta_old * thermo_eval.exner;
    const amrex::Real qvs_old = qv_sat(amrex::max(T_old, amrex::Real(1.0)), state.p, false);
    const amrex::Real sup_old = host.qv_old / qvs_old - amrex::Real(1.0);

    const bool do_cloud_cond = !shoc_ctx.shoc_active;
    const bool prescribed_nc = use_prescribed_cloud_number(shoc_ctx, opts);
    const amrex::Real fc = effective_cloud_fraction(shoc_ctx, opts);
    const amrex::Real nc_orig = (nc_pre_proj >= amrex::Real(0.0)) ? nc_pre_proj : state.nc;

    if (prescribed_nc) {
        // Under SHOC Option A (do_cloud_cond == false), SHOC owns cloud condensation so qcnuc = 0.
        // In non-SHOC prescribed-Nc mode (do_cloud_cond == true), seed initial cloud mass in
        // supersaturated air matching upstream P3's log_predictNc = .false. branch.
        r.ncnuc = amrex::Real(0.0);
        r.qcnuc = do_cloud_cond
            ? compute_prescribed_cloud_initiation(
                sup_old, state.qc, host.qv_old, thermo_eval.T, state.p, thermo_eval.rho,
                dt, opts.prescribed_nc_cm3, is_first_step)
            : amrex::Real(0.0);
    } else if (do_cloud_cond) {
        compute_activation(sup_old, state.nc, thermo_eval.T, dt, is_first_step,
                           opts, r.qcnuc, r.ncnuc);
    } else if (shoc_ctx.apply_shoc_nc_sources) {
        // Option B: SHOC-coupled prognostic Nc via ARG subgrid activation and
        // partial-evaporation inhomogeneous-mixing sink.
        r.qcnuc = amrex::Real(0.0);
        r.ncnuc = compute_shoc_subgrid_activation(
            state.qc, state.nc, nc_orig, thermo_eval.T, state.p, thermo_eval.es,
            sup_old, fc, shoc_ctx.shoc_cond, shoc_ctx.w_sec, dt, opts);
        r.ncevp = compute_shoc_evap_number_sink(state.qc, state.nc, shoc_ctx.shoc_evap, dt);
    } else {
        // Pre-dycore SHOC cloud-number closure already applied activation/evaporation
        // on the exact post-SHOC state before transport.
        r.qcnuc = amrex::Real(0.0);
        r.ncnuc = amrex::Real(0.0);
        r.ncevp = amrex::Real(0.0);
    }

    compute_condensation_evaporation(
        state, host, thermo_eval, cloud_psd, rain_psd, dt, table, opts, do_cloud_cond,
        r.qccon, r.qcevp, r.qrcon, r.qrevp, r.nrevp);

    if (do_cloud_cond && is_first_step) {
        const amrex::Real qvs_now = qv_sat(thermo_eval.T, state.p, false);
        const amrex::Real dums = host.qv_old - qvs_now;
        r.qccon = amrex::max(
            amrex::Real(0.0),
            dums / (amrex::Real(1.0) + lv * lv * qvs_now / (cp * rv * thermo_eval.T * thermo_eval.T)) / dt);
        if (r.qccon <= amrex::Real(1.0e-7)) {
            r.qccon = amrex::Real(0.0);
        }
    }

    amrex::Real eta_sc = amrex::Real(1.0);
    if (opts.warm_rain_scheme == P3WarmRainScheme::SB2001) {
        compute_autoconversion_accretion_sb2001(
            state.qc, state.nc, state.qr, state.nr, thermo_eval.rho,
            cloud_psd.mu, shoc_ctx.eps_diss, opts,
            r.qcaut, r.ncautr, r.ncautc, r.ncslf, r.qcacc, r.ncacc, eta_sc, fc);
    } else {
        compute_autoconversion_accretion(
            state.qc, state.nc, state.qr, thermo_eval.rho,
            r.qcaut, r.ncautr, r.ncautc, r.qcacc, r.ncacc, fc);
        r.ncslf = amrex::Real(0.0);
    }

    r.nrslf = compute_rain_self_collection_breakup(state.qr, state.nr, thermo_eval.rho, eta_sc);
    return r;
}

// ============================================================================
// 6. Cleanup, Constraints, and Conservative State Update
// ============================================================================

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
P3WarmState evaporate_cloud_to_vapor (const P3WarmState& state) noexcept
{
    P3WarmState out = state;
    const amrex::Real dq = state.qc;
    out.qv    = state.qv + dq;
    out.qc    = amrex::Real(0.0);
    out.nc    = amrex::Real(0.0);
    out.theta = state.theta - dq * (lv / cp) / exner_from_p(state.p);
    return out;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
P3WarmState evaporate_rain_to_vapor (const P3WarmState& state) noexcept
{
    P3WarmState out = state;
    const amrex::Real dq = state.qr;
    out.qv    = state.qv + dq;
    out.qr    = amrex::Real(0.0);
    out.nr    = amrex::Real(0.0);
    out.theta = state.theta - dq * (lv / cp) / exner_from_p(state.p);
    return out;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
P3WarmState preprocess_cleanup (const P3WarmState& state,
                                const P3HostForcing& host,
                                bool do_cloud_cond) noexcept
{
    const amrex::Real exner = exner_from_p(state.p);
    const amrex::Real T_old = host.theta_old * exner;
    const amrex::Real qvs_old = qv_sat(amrex::max(T_old, amrex::Real(1.0)), state.p, false);
    const amrex::Real sup_old = host.qv_old / qvs_old - amrex::Real(1.0);

    P3WarmState out = state;
    const bool dry_cloud_cleanup = do_cloud_cond && (out.qc < qsmall_dry && sup_old < amrex::Real(-0.1));
    if (out.qc < qsmall || dry_cloud_cleanup) {
        out = evaporate_cloud_to_vapor(out);
    }
    if (out.qr < qsmall || (out.qr < qsmall_dry && sup_old < amrex::Real(-0.1))) {
        out = evaporate_rain_to_vapor(out);
    }
    return out;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
P3WarmState postprocess_cleanup (const P3WarmState& state) noexcept
{
    P3WarmState out = state;
    if (out.qc < qsmall) {
        out = evaporate_cloud_to_vapor(out);
    }
    if (out.qr < qsmall) {
        out = evaporate_rain_to_vapor(out);
    }
    return out;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void apply_constraints (const P3WarmState& state,
                        const P3HostForcing& host,
                        const P3ThermoState& thermo_eval,
                        const P3WarmRates& raw,
                        amrex::Real dt,
                        const P3WarmOptions& opts,
                        P3WarmRates& constrained,
                        P3ConstraintDiagnostics& diag) noexcept
{
    constrained = raw;
    diag = P3ConstraintDiagnostics{};

    const amrex::Real qvs_now = qv_sat(thermo_eval.T, state.p, false);
    const amrex::Real denom = amrex::Real(1.0)
                            + lv * lv * qvs_now / (cp * rv * thermo_eval.T * thermo_eval.T);
    const amrex::Real qcon_satadj = (host.qv_old - qvs_now) / denom / dt;
    const amrex::Real qevp_satadj = qcon_satadj;

    amrex::Real cond_scale = amrex::Real(1.0);
    const amrex::Real tmp_cond = constrained.qccon + constrained.qrcon + constrained.qcnuc;
    if (tmp_cond > amrex::Real(0.0) && qcon_satadj < amrex::Real(0.0)) {
        cond_scale = amrex::Real(0.0);
    } else if (tmp_cond > amrex::Real(0.0) && tmp_cond > qcon_satadj) {
        cond_scale = amrex::min(amrex::Real(1.0), amrex::max(amrex::Real(0.0), qcon_satadj) / tmp_cond);
    }
    if (cond_scale != amrex::Real(1.0)) {
        constrained.qccon *= cond_scale;
        constrained.qrcon *= cond_scale;
        constrained.qcnuc *= cond_scale;
        constrained.ncnuc *= cond_scale;
    }

    amrex::Real evap_scale = amrex::Real(1.0);
    const amrex::Real tmp_evap = constrained.qcevp + constrained.qrevp;
    if (tmp_evap > amrex::Real(0.0) && qevp_satadj > amrex::Real(0.0)) {
        evap_scale = amrex::Real(0.0);
    } else if (tmp_evap > amrex::Real(0.0) && tmp_evap > -qevp_satadj) {
        evap_scale = amrex::min(amrex::Real(1.0), amrex::max(amrex::Real(0.0), -qevp_satadj) / tmp_evap);
    }
    if (evap_scale != amrex::Real(1.0)) {
        constrained.qcevp *= evap_scale;
        constrained.qrevp *= evap_scale;
        constrained.nrevp *= evap_scale;
    }

    // Jointly enforce vapor, cloud, and rain availability. Running vapor availability before
    // cloud/rain availability prevents cloud sinks from crediting condensation/activation mass
    // that vapor availability subsequently removes (which would drive qc < 0 before clipping
    // and break total-water conservation when qv_old != state.qv).
    amrex::Real vapor_scale = amrex::Real(1.0);
    amrex::Real cloud_scale = amrex::Real(1.0);
    amrex::Real rain_scale  = amrex::Real(1.0);
    for (int pass = 0; pass < 3; ++pass) {
        bool scaled = false;

        const amrex::Real vapor_sinks = constrained.qccon + constrained.qrcon + constrained.qcnuc;
        const amrex::Real vapor_sources = constrained.qcevp + constrained.qrevp;
        const amrex::Real vapor_available = state.qv + vapor_sources * dt;
        if (vapor_sinks * dt > vapor_available && vapor_sinks > amrex::Real(0.0)) {
            const amrex::Real vs = amrex::max(amrex::Real(0.0), vapor_available / (vapor_sinks * dt));
            vapor_scale *= vs;
            constrained.qccon *= vs;
            constrained.qrcon *= vs;
            constrained.qcnuc *= vs;
            constrained.ncnuc *= vs;
            scaled = true;
        }

        const amrex::Real cloud_sinks = constrained.qcaut + constrained.qcacc + constrained.qcevp;
        const amrex::Real cloud_sources = constrained.qccon + constrained.qcnuc;
        const amrex::Real cloud_available = state.qc + cloud_sources * dt;
        if (cloud_sinks * dt > cloud_available && cloud_sinks > amrex::Real(0.0)) {
            const amrex::Real cs = amrex::max(amrex::Real(0.0), cloud_available / (cloud_sinks * dt));
            cloud_scale *= cs;
            constrained.qcaut  *= cs;
            constrained.ncautr *= cs;
            constrained.ncautc *= cs;
            constrained.qcacc  *= cs;
            constrained.ncacc  *= cs;
            constrained.qcevp  *= cs;
            scaled = true;
        }

        const amrex::Real rain_sinks = constrained.qrevp;
        const amrex::Real rain_sources = constrained.qrcon + constrained.qcaut + constrained.qcacc;
        const amrex::Real rain_available = state.qr + rain_sources * dt;
        if (rain_sinks * dt > rain_available && rain_sinks > amrex::Real(0.0)) {
            const amrex::Real rs = amrex::max(amrex::Real(0.0), rain_available / (rain_sinks * dt));
            rain_scale *= rs;
            constrained.qrevp *= rs;
            constrained.nrevp *= rs;
            scaled = true;
        }

        if (!scaled) {
            break;
        }
    }

    if (state.qr > amrex::Real(0.0)) {
        constrained.nrevp = opts.rain_evap_gamma() * constrained.qrevp * state.nr / state.qr;
    } else {
        constrained.nrevp = amrex::Real(0.0);
    }

    amrex::Real rain_number_scale = amrex::Real(1.0);
    const amrex::Real nr_source_rate = state.nr / dt + constrained.ncautr
                                     + amrex::max(amrex::Real(0.0), -constrained.nrslf);
    const amrex::Real nr_sink_rate = constrained.nrevp
                                   + amrex::max(amrex::Real(0.0), constrained.nrslf);
    if (nr_sink_rate > nr_source_rate && nr_sink_rate > amrex::Real(0.0)) {
        rain_number_scale = amrex::max(amrex::Real(0.0), nr_source_rate / nr_sink_rate);
        constrained.nrevp *= rain_number_scale;
        if (constrained.nrslf > amrex::Real(0.0)) {
            constrained.nrslf *= rain_number_scale;
        }
    }

    if (constrained.ncevp > amrex::Real(0.0)) {
        const amrex::Real nc_avail = state.nc / dt + constrained.ncnuc;
        const amrex::Real nc_other_sinks = constrained.ncautc + constrained.ncacc
                                         + amrex::max(amrex::Real(0.0), -constrained.ncslf);
        const amrex::Real nc_evap_cap = amrex::max(amrex::Real(0.0), nc_avail - nc_other_sinks);
        constrained.ncevp = amrex::min(constrained.ncevp, nc_evap_cap);
    }

    // Cloud-number availability for SB2001 droplet self-collection (ncslf <= 0)
    if (constrained.ncslf < amrex::Real(0.0)) {
        const amrex::Real nc_avail = state.nc / dt + constrained.ncnuc;
        const amrex::Real nc_mass_sinks = constrained.ncautc + constrained.ncacc + constrained.ncevp;
        const amrex::Real ncslf_cap = amrex::max(amrex::Real(0.0), nc_avail - nc_mass_sinks);
        if (-constrained.ncslf > ncslf_cap) {
            constrained.ncslf = -ncslf_cap;
        }
    }

    diag.qcon_satadj              = qcon_satadj;
    diag.qevp_satadj              = qevp_satadj;
    diag.condensation_scale       = cond_scale;
    diag.evaporation_scale        = evap_scale;
    diag.cloud_availability_scale = cloud_scale;
    diag.rain_availability_scale  = rain_scale;
    diag.vapor_availability_scale = vapor_scale;
    diag.rain_number_scale        = rain_number_scale;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
P3WarmState update_state (const P3WarmState& state,
                          const P3ThermoState& thermo_eval,
                          const P3WarmRates& rates,
                          amrex::Real dt) noexcept
{
    const amrex::Real d_qc = (-rates.qcacc - rates.qcaut + rates.qcnuc + rates.qccon - rates.qcevp) * dt;
    const amrex::Real d_qr = (rates.qcacc + rates.qcaut + rates.qrcon - rates.qrevp) * dt;
    const amrex::Real d_qv = (-rates.qcnuc - rates.qccon - rates.qrcon + rates.qcevp + rates.qrevp) * dt;
    const amrex::Real d_nc = (-rates.ncacc - rates.ncautc - rates.ncevp + rates.ncslf + rates.ncnuc) * dt;
    const amrex::Real d_nr = (rates.ncautr - rates.nrslf - rates.nrevp) * dt;
    const amrex::Real d_theta = (rates.qcnuc + rates.qccon + rates.qrcon - rates.qcevp - rates.qrevp)
                              * (lv / cp) * dt / thermo_eval.exner;

    P3WarmState out;
    out.qv    = amrex::max(amrex::Real(0.0), state.qv + d_qv);
    out.qc    = amrex::max(amrex::Real(0.0), state.qc + d_qc);
    out.qr    = amrex::max(amrex::Real(0.0), state.qr + d_qr);
    out.nc    = amrex::max(amrex::Real(0.0), state.nc + d_nc);
    out.nr    = amrex::max(amrex::Real(0.0), state.nr + d_nr);
    out.theta = state.theta + d_theta;
    out.p     = state.p;
    return out;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
P3LocalProcessResult warm_rain_local_process_stage (const P3WarmState& state_in,
                                                    amrex::Real dt,
                                                    const P3HostForcing& host,
                                                    const P3RainTableView& table,
                                                    const P3WarmOptions& opts,
                                                    const P3ShocCellContext& shoc_ctx,
                                                    bool is_first_step = false) noexcept
{
    P3LocalProcessResult res;
    const bool do_cloud_cond = !shoc_ctx.shoc_active;
    const bool prescribed_nc = use_prescribed_cloud_number(shoc_ctx, opts);
    const amrex::Real fc = effective_cloud_fraction(shoc_ctx, opts);

    res.thermo_before = compute_thermodynamics(state_in, host.rho_current, host.has_rho_override);
    P3WarmState cleaned = preprocess_cleanup(state_in, host, do_cloud_cond);

    if (prescribed_nc) {
        cleaned.nc = (cleaned.qc >= qsmall)
            ? prescribed_nc_mixing_ratio(opts.prescribed_nc_cm3, res.thermo_before.rho, fc)
            : amrex::Real(0.0);
    } else if (shoc_ctx.shoc_active && cleaned.qc >= qsmall) {
        cleaned.nc = enforce_shoc_nc_aerosol_bound(cleaned.nc, fc, opts);
    }
    res.state_after_precleanup = cleaned;

    res.preprocess_projection = project_state_to_psd_realizable(
        cleaned, res.thermo_before.rho, opts.rain_shape, table, fc);
    record_cloud_aerosol_excess(
        res.preprocess_projection, fc, opts, shoc_ctx.shoc_active && !prescribed_nc);
    res.projected_state = res.preprocess_projection.state;
    res.cloud_psd = res.preprocess_projection.cloud;
    res.rain_psd  = res.preprocess_projection.rain;

    res.raw_rates = compute_warm_raw_rates(
        res.projected_state, host, res.thermo_before, res.cloud_psd, res.rain_psd,
        dt, table, opts, shoc_ctx, is_first_step, cleaned.nc);

    apply_constraints(
        res.projected_state, host, res.thermo_before, res.raw_rates,
        dt, opts, res.constrained_rates, res.constraints);

    res.state_after_process_update = update_state(
        res.projected_state, res.thermo_before, res.constrained_rates, dt);

    P3WarmState postcleaned = postprocess_cleanup(res.state_after_process_update);
    if (prescribed_nc) {
        postcleaned.nc = (postcleaned.qc >= qsmall)
            ? prescribed_nc_mixing_ratio(opts.prescribed_nc_cm3, res.thermo_before.rho, fc)
            : amrex::Real(0.0);
    } else if (shoc_ctx.shoc_active && postcleaned.qc >= qsmall) {
        postcleaned.nc = enforce_shoc_nc_aerosol_bound(postcleaned.nc, fc, opts);
    }
    res.state_after_local_cleanup = postcleaned;
    return res;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
P3CellStepResult warm_rain_cell_step (const P3WarmState& state_in,
                                      amrex::Real dt,
                                      const P3HostForcing& host,
                                      const P3RainTableView& table,
                                      const P3WarmOptions& opts,
                                      const P3ShocCellContext& shoc_ctx,
                                      bool is_first_step = false) noexcept
{
    const P3LocalProcessResult local = warm_rain_local_process_stage(
        state_in, dt, host, table, opts, shoc_ctx, is_first_step);
    const amrex::Real fc = effective_cloud_fraction(shoc_ctx, opts);

    P3CellStepResult out;
    out.state_before_final_projection = local.state_after_local_cleanup;
    out.postprocess_projection = project_state_to_psd_realizable(
        local.state_after_local_cleanup, local.thermo_before.rho, opts.rain_shape, table, fc);
    record_cloud_aerosol_excess(
        out.postprocess_projection, fc, opts,
        shoc_ctx.shoc_active && !use_prescribed_cloud_number(shoc_ctx, opts));
    out.state = out.postprocess_projection.state;
    out.thermo_before = local.thermo_before;
    out.thermo_after = compute_thermodynamics(out.state, host.rho_current, host.has_rho_override);
    out.cloud_psd = local.cloud_psd;
    out.rain_psd  = local.rain_psd;
    out.final_cloud_psd = out.postprocess_projection.cloud;
    out.final_rain_psd  = out.postprocess_projection.rain;
    out.preprocess_projection = local.preprocess_projection;
    out.raw_rates = local.raw_rates;
    out.constrained_rates = local.constrained_rates;
    out.constraints = local.constraints;
    return out;
}

// ============================================================================
// 7. Fall Speeds
// ============================================================================

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void compute_cloud_fall_speeds (const P3GammaPSD& cloud_psd,
                                amrex::Real T,
                                amrex::Real& v_q,
                                amrex::Real& v_n) noexcept
{
    if (cloud_psd.corrected_N <= amrex::Real(0.0) || cloud_psd.lam <= amrex::Real(0.0)) {
        v_q = amrex::Real(0.0);
        v_n = amrex::Real(0.0);
        return;
    }
    const amrex::Real mu_air = dynamic_viscosity(T);
    const amrex::Real acn = grav * rho_w / (amrex::Real(18.0) * mu_air);
    const amrex::Real mu_c = cloud_psd.mu;
    const amrex::Real lam_pow = std::pow(cloud_psd.lam, bcn);
    v_q = amrex::max(amrex::Real(0.0),
                     acn * std::tgamma(amrex::Real(4.0) + bcn + mu_c)
                     / (std::tgamma(mu_c + amrex::Real(4.0)) * lam_pow));
    v_n = amrex::max(amrex::Real(0.0),
                     acn * std::tgamma(amrex::Real(1.0) + bcn + mu_c)
                     / (std::tgamma(mu_c + amrex::Real(1.0)) * lam_pow));
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void compute_rain_fall_speeds (const P3GammaPSD& rain_psd,
                               amrex::Real rho,
                               const P3RainTableView& table,
                               amrex::Real& v_q,
                               amrex::Real& v_n) noexcept
{
    if (rain_psd.corrected_N <= amrex::Real(0.0) || rain_psd.lam <= amrex::Real(0.0)) {
        v_q = amrex::Real(0.0);
        v_n = amrex::Real(0.0);
        return;
    }
    amrex::Real vn_tbl = amrex::Real(0.0);
    amrex::Real vm_tbl = amrex::Real(0.0);
    amrex::Real revap_unused = amrex::Real(0.0);
    interpolate_rain_table(table, rain_psd.lam, rain_psd.mu, vn_tbl, vm_tbl, revap_unused);
    const amrex::Real dens_corr = std::pow(rho_ref / rho, amrex::Real(0.54));
    v_q = amrex::max(amrex::Real(0.0), vm_tbl * dens_corr);
    v_n = amrex::max(amrex::Real(0.0), vn_tbl * dens_corr);
}

} // namespace erf_p3_warm

#endif
