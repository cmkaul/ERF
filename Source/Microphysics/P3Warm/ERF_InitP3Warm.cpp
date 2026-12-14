#include "ERF_P3Warm.H"

#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>

#include <algorithm>
#include <cctype>
#include <string>

using namespace amrex;

namespace {

std::string to_lower_copy (std::string s)
{
    std::transform(s.begin(), s.end(), s.begin(),
                   [] (unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s;
}

} // namespace

void
read_p3_warm_options (erf_p3_warm::P3WarmOptions& opts)
{
    ParmParse pp("erf.p3_warm");

    std::string rain_shape_str;
    if (pp.query("rain_shape", rain_shape_str)) {
        const std::string key = to_lower_copy(rain_shape_str);
        if (key == "p3_fixed_mu0" || key == "fixed_mu0") {
            opts.rain_shape = erf_p3_warm::P3RainShapeClosure::FixedMu0;
        } else if (key == "cao2008_diagnostic" || key == "cao2008") {
            opts.rain_shape = erf_p3_warm::P3RainShapeClosure::Cao2008Diagnostic;
        } else {
            amrex::Abort("erf.p3_warm.rain_shape must be 'p3_fixed_mu0' or 'cao2008_diagnostic', got: "
                         + rain_shape_str);
        }
    }

    std::string rain_evap_str;
    if (pp.query("rain_evap_number", rain_evap_str)) {
        const std::string key = to_lower_copy(rain_evap_str);
        if (key == "p3_v552" || key == "gamma_1") {
            opts.rain_evap_number = erf_p3_warm::P3RainEvapNumberClosure::P3V552;
        } else if (key == "published_gamma_0p5" || key == "gamma_0p5") {
            opts.rain_evap_number = erf_p3_warm::P3RainEvapNumberClosure::PublishedGamma0p5;
        } else {
            amrex::Abort("erf.p3_warm.rain_evap_number must be 'p3_v552' or 'published_gamma_0p5', got: "
                         + rain_evap_str);
        }
    }

    std::string shoc_nc_str;
    if (pp.query("shoc_nc_mode", shoc_nc_str)) {
        const std::string key = to_lower_copy(shoc_nc_str);
        if (key == "prognostic") {
            opts.shoc_nc_mode = erf_p3_warm::P3ShocCloudNumberMode::Prognostic;
        } else if (key == "prescribed" || key == "specified") {
            opts.shoc_nc_mode = erf_p3_warm::P3ShocCloudNumberMode::Prescribed;
        } else {
            amrex::Abort("erf.p3_warm.shoc_nc_mode must be 'prognostic' or 'prescribed', got: "
                         + shoc_nc_str);
        }
    }

    std::string warm_rain_str;
    if (pp.query("warm_rain_scheme", warm_rain_str)) {
        const std::string key = to_lower_copy(warm_rain_str);
        if (key == "kk2000" || key == "kk") {
            opts.warm_rain_scheme = erf_p3_warm::P3WarmRainScheme::KK2000;
        } else if (key == "sb2001" || key == "sb") {
            opts.warm_rain_scheme = erf_p3_warm::P3WarmRainScheme::SB2001;
        } else {
            amrex::Abort("erf.p3_warm.warm_rain_scheme must be 'kk2000' or 'sb2001', got: "
                         + warm_rain_str);
        }
    }

    std::string turb_enh_str;
    if (pp.query("turb_enhance", turb_enh_str)) {
        const std::string key = to_lower_copy(turb_enh_str);
        if (key == "none" || key == "off") {
            opts.turb_enhance = erf_p3_warm::P3TurbEnhanceScheme::None;
        } else if (key == "onishi" || key == "so16_onishi") {
            opts.turb_enhance = erf_p3_warm::P3TurbEnhanceScheme::SO16_Onishi;
        } else if (key == "ayala_wang" || key == "ayala-wang" || key == "so16_ayala_wang" || key == "aw") {
            opts.turb_enhance = erf_p3_warm::P3TurbEnhanceScheme::SO16_AyalaWang;
        } else {
            amrex::Abort("erf.p3_warm.turb_enhance must be 'none', 'onishi' ('so16_onishi'), "
                         "or 'ayala_wang' ('so16_ayala_wang'), got: " + turb_enh_str);
        }
    }

    std::string nu_mode_str;
    if (pp.query("sb2001_nu_mode", nu_mode_str)) {
        const std::string key = to_lower_copy(nu_mode_str);
        if (key == "fixed") {
            opts.sb2001_nu_mode = erf_p3_warm::P3SB2001NuMode::Fixed;
        } else if (key == "p3_dnu" || key == "dnu" || key == "mu_c") {
            opts.sb2001_nu_mode = erf_p3_warm::P3SB2001NuMode::P3MucTable;
        } else {
            amrex::Abort("erf.p3_warm.sb2001_nu_mode must be 'fixed' or 'p3_dnu', got: "
                         + nu_mode_str);
        }
    }

    pp.query("sb2001_nu",                opts.sb2001_nu);
    pp.query("so16_eps_override",        opts.so16_eps_override);
    pp.query("so16_eps_max",             opts.so16_eps_max);
    pp.query("so16_re_lambda_override",  opts.so16_re_lambda_override);
    pp.query("so16_enhance_accretion",   opts.so16_enhance_accretion);
    pp.query("prescribed_nc_cm3",        opts.prescribed_nc_cm3);
    pp.query("prescribe_nc",             opts.prescribe_nc);
    pp.query("shoc_use_subgrid_cldfrac", opts.shoc_use_subgrid_cldfrac);
    pp.query("shoc_min_cldfrac",         opts.shoc_min_cldfrac);
    pp.query("shoc_w_min",               opts.shoc_w_min);
    pp.query("aerosol_n1",               opts.aerosol_n1);
    pp.query("aerosol_rm1",              opts.aerosol_rm1);
    pp.query("aerosol_sig1",             opts.aerosol_sig1);
    pp.query("aerosol_n2",               opts.aerosol_n2);
    pp.query("aerosol_rm2",              opts.aerosol_rm2);
    pp.query("aerosol_sig2",             opts.aerosol_sig2);
    pp.query("aerosol_osm",              opts.aerosol_osm);
    pp.query("aerosol_vi",               opts.aerosol_vi);
    pp.query("aerosol_epsm",             opts.aerosol_epsm);
    pp.query("aerosol_rho",              opts.aerosol_rho);
    pp.query("aerosol_molw",             opts.aerosol_molw);
    if (pp.query("aerosol_bact", opts.aerosol_bact)) {
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            opts.aerosol_bact > Real(0.0),
            "erf.p3_warm.aerosol_bact must be strictly positive when specified");
    }
    pp.query("do_sedimentation",         opts.do_sedimentation);
}

void
validate_p3_warm_options (const erf_p3_warm::P3WarmOptions& opts)
{
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        opts.turb_enhance == erf_p3_warm::P3TurbEnhanceScheme::None ||
        opts.warm_rain_scheme == erf_p3_warm::P3WarmRainScheme::SB2001,
        "erf.p3_warm.turb_enhance (SO16) requires erf.p3_warm.warm_rain_scheme = sb2001");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        opts.sb2001_nu > Real(-1.0),
        "erf.p3_warm.sb2001_nu must be > -1.0");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        opts.so16_eps_max > Real(0.0),
        "erf.p3_warm.so16_eps_max must be positive");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        opts.prescribed_nc_cm3 > Real(0.0),
        "erf.p3_warm.prescribed_nc_cm3 must be positive");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        opts.shoc_min_cldfrac > Real(0.0) && opts.shoc_min_cldfrac <= Real(1.0),
        "erf.p3_warm.shoc_min_cldfrac must be in (0, 1]");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        opts.shoc_w_min > Real(0.0),
        "erf.p3_warm.shoc_w_min must be positive");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        opts.aerosol_n1 >= Real(0.0) && opts.aerosol_n2 >= Real(0.0),
        "erf.p3_warm.aerosol_n1 and aerosol_n2 must be non-negative");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        opts.aerosol_rm1 > Real(0.0) && opts.aerosol_rm2 > Real(0.0),
        "erf.p3_warm.aerosol_rm1 and aerosol_rm2 must be positive");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        opts.aerosol_sig1 > Real(1.0) && opts.aerosol_sig2 > Real(1.0),
        "erf.p3_warm.aerosol_sig1 and aerosol_sig2 must be > 1.0");
    if (opts.aerosol_bact <= Real(0.0)) {
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            opts.aerosol_osm > Real(0.0) && opts.aerosol_vi > Real(0.0) &&
            opts.aerosol_epsm > Real(0.0) && opts.aerosol_epsm <= Real(1.0) &&
            opts.aerosol_rho > Real(0.0) && opts.aerosol_molw > Real(0.0),
            "erf.p3_warm aerosol chemistry parameters (osm, vi, epsm in (0,1], rho, molw) must be valid");
    }
}

void
P3Warm::Define (SolverChoice& sc)
{
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        !sc.moisture_tight_coupling,
        "P3_Warm does not support erf.moisture_tight_coupling = true (predictor RK stages would "
        "overcount RainAccum and sedimentation reflux); use default loose coupling.");

    m_moisture_type = sc.moisture_type;
    m_rdOcp = sc.rdOcp;
    m_do_cond = (!sc.pbl_suppresses_microphysics_condensation(m_level));
    set_anelastic_reference_pressure_mode(sc);

    m_opts = erf_p3_warm::P3WarmOptions{};
    read_p3_warm_options(m_opts);
    validate_p3_warm_options(m_opts);
}

void
P3Warm::init_rain_tables ()
{
    const bool use_cao = (m_opts.rain_shape == erf_p3_warm::P3RainShapeClosure::Cao2008Diagnostic);
    const erf_p3_warm::P3RainTableView host_view = erf_p3_warm::make_host_rain_table_view(use_cao);

    m_tbl_n_dm = host_view.n_dm;
    m_tbl_n_mu = host_view.n_mu;
    const int n_entries = m_tbl_n_dm * m_tbl_n_mu;

    m_tbl_dm.resize(m_tbl_n_dm);
    m_tbl_mu.resize(m_tbl_n_mu);
    m_tbl_vn.resize(n_entries);
    m_tbl_vm.resize(n_entries);
    m_tbl_revap.resize(n_entries);
    m_tbl_cao_mu.resize(150);

    Gpu::copy(Gpu::hostToDevice, host_view.dm,      host_view.dm + m_tbl_n_dm,      m_tbl_dm.begin());
    Gpu::copy(Gpu::hostToDevice, host_view.mu_grid, host_view.mu_grid + m_tbl_n_mu, m_tbl_mu.begin());
    Gpu::copy(Gpu::hostToDevice, host_view.vn,      host_view.vn + n_entries,       m_tbl_vn.begin());
    Gpu::copy(Gpu::hostToDevice, host_view.vm,      host_view.vm + n_entries,       m_tbl_vm.begin());
    Gpu::copy(Gpu::hostToDevice, host_view.revap,   host_view.revap + n_entries,    m_tbl_revap.begin());
    Gpu::copy(Gpu::hostToDevice, host_view.cao_mu,  host_view.cao_mu + 150,         m_tbl_cao_mu.begin());
}

erf_p3_warm::P3RainTableView
P3Warm::rain_table_view () const noexcept
{
    erf_p3_warm::P3RainTableView view;
    view.dm      = m_tbl_dm.data();
    view.mu_grid = m_tbl_mu.data();
    view.vn      = m_tbl_vn.data();
    view.vm      = m_tbl_vm.data();
    view.revap   = m_tbl_revap.data();
    view.cao_mu  = m_tbl_cao_mu.data();
    view.n_dm    = m_tbl_n_dm;
    view.n_mu    = m_tbl_n_mu;
    return view;
}

void
P3Warm::Init (const MultiFab& cons_in,
              const BoxArray& /*grids*/,
              const Geometry& geom,
              const Real& dt_advance,
              std::unique_ptr<MultiFab>& z_phys_nd,
              std::unique_ptr<MultiFab>& detJ_cc)
{
    m_dt = dt_advance;
    m_geom = geom;
    m_z_phys_nd = z_phys_nd.get();
    m_detJ_cc   = detJ_cc.get();

    m_columns.define(cons_in.boxArray(), geom.Domain());

    MicVarMap.resize(m_qmoist_size);
    MicVarMap = {MicVar_P3Warm::rain_accum};

    for (int ivar = 0; ivar < MicVar_P3Warm::NumVars; ++ivar) {
        mic_fab_vars[ivar] = std::make_shared<MultiFab>(
            cons_in.boxArray(), cons_in.DistributionMap(), 1, cons_in.nGrowVect());
        mic_fab_vars[ivar]->setVal(Real(0.0));
    }

    m_sed.define(cons_in.boxArray(), cons_in.DistributionMap(),
                 {RhoQ2_comp, RhoQ3_comp, RhoQ4_comp, RhoQ5_comp});

    init_rain_tables();
}

void
P3Warm::Copy_State_to_Micro (const MultiFab& cons_in)
{
    Copy_State_to_Micro(cons_in, nullptr);
}

void
P3Warm::Copy_State_to_Micro (const MultiFab& cons_in,
                             const MultiFab* base_state)
{
    assert_base_state_available(base_state);
    const bool use_anelastic_reference_pressure = m_use_anelastic_reference_pressure;
    const Real rdOcp = m_rdOcp;

#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(cons_in, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const Box& box3d = mfi.growntilebox();
        const auto states = cons_in.const_array(mfi);
        const auto base_arr = base_state ? base_state->const_array(mfi) : Array4<const Real>{};

        auto rho   = mic_fab_vars[MicVar_P3Warm::rho]->array(mfi);
        auto theta = mic_fab_vars[MicVar_P3Warm::theta]->array(mfi);
        auto tabs  = mic_fab_vars[MicVar_P3Warm::tabs]->array(mfi);
        auto pres  = mic_fab_vars[MicVar_P3Warm::pres]->array(mfi);
        auto qv    = mic_fab_vars[MicVar_P3Warm::qv]->array(mfi);
        auto qc    = mic_fab_vars[MicVar_P3Warm::qc]->array(mfi);
        auto qr    = mic_fab_vars[MicVar_P3Warm::qr]->array(mfi);
        auto nc    = mic_fab_vars[MicVar_P3Warm::nc]->array(mfi);
        auto nr    = mic_fab_vars[MicVar_P3Warm::nr]->array(mfi);

        ParallelFor(box3d, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            const Real rho_val = states(i,j,k,Rho_comp);
            const Real rho_th  = states(i,j,k,RhoTheta_comp);
            const Real qv_val  = amrex::max(Real(0.0), states(i,j,k,RhoQ1_comp) / rho_val);

            rho(i,j,k)   = rho_val;
            theta(i,j,k) = rho_th / rho_val;
            qv(i,j,k)    = qv_val;
            qc(i,j,k)    = amrex::max(Real(0.0), states(i,j,k,RhoQ2_comp) / rho_val);
            qr(i,j,k)    = amrex::max(Real(0.0), states(i,j,k,RhoQ3_comp) / rho_val);
            nc(i,j,k)    = amrex::max(Real(0.0), states(i,j,k,RhoQ4_comp) / rho_val);
            nr(i,j,k)    = amrex::max(Real(0.0), states(i,j,k,RhoQ5_comp) / rho_val);

            const Real p0_val = use_anelastic_reference_pressure
                ? base_arr(i,j,k,BaseState::p0_comp) : Real(0.0);
            const MicrophysicsThermoState thermo = diagnose_microphysics_thermo_state(
                rho_val, rho_th, qv_val, rdOcp, use_anelastic_reference_pressure, p0_val);
            tabs(i,j,k) = thermo.temperature;
            pres(i,j,k) = thermo.pressure_pa;
        });
    }
}

void
P3Warm::GetPlotVarNames (Vector<std::string>& a_vec) const
{
    a_vec = {
        "p3_qccon",
        "p3_qcevp",
        "p3_qrevp",
        "p3_qcaut",
        "p3_qcacc",
        "p3_ncnuc",
        "p3_ncevp",
        "p3_nrevp",
        "p3_nrslf",
        "p3_nc_psd_excess"
    };
}

void
P3Warm::GetPlotVar (const std::string& a_name,
                    MultiFab& a_mf) const
{
    int idx = -1;
    if      (a_name == "p3_qccon") { idx = MicVar_P3Warm::p3_qccon; }
    else if (a_name == "p3_qcevp") { idx = MicVar_P3Warm::p3_qcevp; }
    else if (a_name == "p3_qrevp") { idx = MicVar_P3Warm::p3_qrevp; }
    else if (a_name == "p3_qcaut") { idx = MicVar_P3Warm::p3_qcaut; }
    else if (a_name == "p3_qcacc") { idx = MicVar_P3Warm::p3_qcacc; }
    else if (a_name == "p3_ncnuc") { idx = MicVar_P3Warm::p3_ncnuc; }
    else if (a_name == "p3_ncevp") { idx = MicVar_P3Warm::p3_ncevp; }
    else if (a_name == "p3_nrevp") { idx = MicVar_P3Warm::p3_nrevp; }
    else if (a_name == "p3_nrslf") { idx = MicVar_P3Warm::p3_nrslf; }
    else if (a_name == "p3_nc_psd_excess") { idx = MicVar_P3Warm::p3_nc_psd_excess; }
    else {
        amrex::Abort("P3Warm::GetPlotVar(): unknown variable name " + a_name);
    }
    MultiFab::Copy(a_mf, *mic_fab_vars[idx], 0, 0, 1, 0);
}
