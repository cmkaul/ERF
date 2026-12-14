#include <cmath>

#include <gtest/gtest.h>

#include <ERF_P3WarmKernels.H>

namespace {

using amrex::Real;
using namespace erf_p3_warm;

#ifdef AMREX_USE_FLOAT
constexpr Real kRelTol = Real(1.0e-5);
constexpr Real kAbsTol = Real(1.0e-6);
#else
constexpr Real kRelTol = Real(1.0e-11);
constexpr Real kAbsTol = Real(1.0e-12);
#endif

TEST(P3WarmScalar, CloudAndRainPSDMomentReconstructionAndIdempotency)
{
    const P3RainTableView tbl = make_host_rain_table_view(false);
    const Real rho = Real(1.1);

    // Admissible cloud and rain state: reconstructed M0 and M3 must recover exact N and q/cons1.
    const P3GammaPSD cpsd = diagnose_cloud_psd(Real(8.0e-4), Real(1.2e8), rho);
    ASSERT_FALSE(cpsd.projected);
    const Real m0_c = cpsd.n0 * std::tgamma(cpsd.mu + Real(1.0)) / std::pow(cpsd.lam, cpsd.mu + Real(1.0));
    const Real m3_c = cpsd.n0 * std::tgamma(cpsd.mu + Real(4.0)) / std::pow(cpsd.lam, cpsd.mu + Real(4.0));
    EXPECT_NEAR(m0_c, Real(1.2e8), Real(1.2e8) * kRelTol);
    EXPECT_NEAR(cons1 * m3_c, Real(8.0e-4), Real(8.0e-4) * kRelTol);

    const P3GammaPSD rpsd = diagnose_rain_psd(Real(6.0e-4), Real(2.5e3), P3RainShapeClosure::FixedMu0, tbl);
    ASSERT_FALSE(rpsd.projected);
    EXPECT_DOUBLE_EQ(rpsd.mu, Real(0.0));
    const Real m0_r = rpsd.n0 * std::tgamma(rpsd.mu + Real(1.0)) / std::pow(rpsd.lam, rpsd.mu + Real(1.0));
    const Real m3_r = rpsd.n0 * std::tgamma(rpsd.mu + Real(4.0)) / std::pow(rpsd.lam, rpsd.mu + Real(4.0));
    EXPECT_NEAR(m0_r, Real(2.5e3), Real(2.5e3) * kRelTol);
    EXPECT_NEAR(cons1 * m3_r, Real(6.0e-4), Real(6.0e-4) * kRelTol);

    // Out-of-bounds number must be projected onto diameter bounds without changing mass,
    // and repeating projection must be idempotent.
    P3WarmState extreme;
    extreme.qv = Real(0.01);
    extreme.qc = Real(1.0e-3);
    extreme.nc = Real(1.0e3);  // far too few droplets -> oversized Dn
    extreme.qr = Real(1.0e-3);
    extreme.nr = Real(1.0e9);  // far too many raindrops -> undersized Dn
    extreme.theta = Real(295.0);
    extreme.p = Real(90000.0);

    const P3PSDProjection proj1 = project_state_to_psd_realizable(
        extreme, rho, P3RainShapeClosure::FixedMu0, tbl);
    EXPECT_DOUBLE_EQ(proj1.state.qc, extreme.qc);
    EXPECT_DOUBLE_EQ(proj1.state.qr, extreme.qr);
    EXPECT_TRUE(proj1.cloud.projected || proj1.cloud_number_delta != Real(0.0));
    EXPECT_TRUE(proj1.rain.projected || proj1.rain_number_delta != Real(0.0));

    const P3PSDProjection proj2 = project_state_to_psd_realizable(
        proj1.state, rho, P3RainShapeClosure::FixedMu0, tbl);
    EXPECT_NEAR(proj2.cloud_number_delta, Real(0.0), amrex::max(Real(1.0), proj1.state.nc) * kRelTol);
    EXPECT_NEAR(proj2.rain_number_delta,  Real(0.0), amrex::max(Real(1.0), proj1.state.nr) * kRelTol);
}

TEST(P3WarmScalar, ExactAnalyticalStokesFallSpeedRatioAndRSCBZeroCrossing)
{
    const P3GammaPSD cpsd = diagnose_cloud_psd(Real(5.0e-4), Real(1.0e8), Real(1.1));
    Real vq = Real(0.0);
    Real vn = Real(0.0);
    compute_cloud_fall_speeds(cpsd, Real(285.0), vq, vn);

    // Exact analytical Stokes moment ratio for V(D) = a D^2:
    // v_q / v_n = Gamma(mu+6)/Gamma(mu+4) / (Gamma(mu+3)/Gamma(mu+1))
    //           = (mu+5)(mu+4) / ((mu+2)(mu+1)).
    const Real expected_ratio = ((cpsd.mu + Real(5.0)) * (cpsd.mu + Real(4.0)))
                              / ((cpsd.mu + Real(2.0)) * (cpsd.mu + Real(1.0)));
    EXPECT_GT(vq, vn);
    EXPECT_NEAR(vq / vn, expected_ratio, expected_ratio * kRelTol);

    // Exact rain self-collection / breakup zero crossing at size = 280 um + ln(2)/2300.
    const Real d_zero = Real(280.0e-6) + std::log(Real(2.0)) / Real(2300.0);
    const Real qr = Real(1.0e-3);
    const Real nr_eq = qr / (pi * rho_w * d_zero * d_zero * d_zero);
    EXPECT_NEAR(compute_rain_self_collection_breakup(qr, nr_eq, Real(1.1)), Real(0.0), Real(1.0e-9));
    // Larger mean drops (smaller nr) -> breakup dominates -> negative nrslf (source of Nr).
    EXPECT_LT(compute_rain_self_collection_breakup(qr, nr_eq * Real(0.8), Real(1.1)), Real(0.0));
    // Smaller mean drops (larger nr) -> self-collection dominates -> positive nrslf (sink of Nr).
    EXPECT_GT(compute_rain_self_collection_breakup(qr, nr_eq * Real(1.2), Real(1.1)), Real(0.0));
}

TEST(P3WarmScalar, MatchesP3LabReferenceCase1SupersaturatedAndCase2Evaporation)
{
    const P3RainTableView tbl_fixed = make_host_rain_table_view(false);
    const P3RainTableView tbl_cao   = make_host_rain_table_view(true);
    const P3ShocCellContext no_shoc{};

    // Case 1: Supersaturated cloud+rain with explicit host forcing (exact p3lab parity).
    P3WarmState st1;
    st1.qv = Real(0.0125);
    st1.qc = Real(8.0e-4);
    st1.nc = Real(1.0e8);
    st1.qr = Real(5.0e-4);
    st1.nr = Real(2.0e3);
    st1.theta = Real(295.0);
    st1.p = Real(90000.0);

    P3HostForcing host1;
    host1.qv_old = Real(0.0128);
    host1.theta_old = Real(294.8);

    const P3WarmOptions opts_def{};
    const P3CellStepResult r1 = warm_rain_cell_step(st1, Real(5.0), host1, tbl_fixed, opts_def, no_shoc);

    EXPECT_NEAR(r1.state.qv,    Real(0.011837319614029724), kRelTol);
    EXPECT_NEAR(r1.state.qc,    Real(0.001446847415947579), kRelTol);
    EXPECT_NEAR(r1.state.nc,    Real(298157562.5151681),    Real(298157562.5) * kRelTol);
    EXPECT_NEAR(r1.state.qr,    Real(0.0005158329700226977), kRelTol);
    EXPECT_NEAR(r1.state.nr,    Real(2498.4500928031084),   Real(2498.5) * kRelTol);
    EXPECT_NEAR(r1.state.theta, Real(296.69954094221043),   Real(300.0) * kRelTol);

    // Exact local total-water and fixed-pressure cp*T + Lv*qv proxy conservation.
    const Real qt0 = st1.qv + st1.qc + st1.qr;
    const Real qt1 = r1.state.qv + r1.state.qc + r1.state.qr;
    EXPECT_NEAR(qt1, qt0, kAbsTol);
    const Real e0 = cp * r1.thermo_before.T + lv * st1.qv;
    const Real e1 = cp * r1.thermo_after.T  + lv * r1.state.qv;
    EXPECT_NEAR(e1, e0, Real(1.0e-6));

    // Case 2: Subsaturated evaporation (default P3 v5.5.2 vs Cao2008 + gamma_r=0.5).
    P3WarmState st2;
    st2.qv = Real(0.005);
    st2.qc = Real(2.0e-4);
    st2.nc = Real(8.0e7);
    st2.qr = Real(1.0e-3);
    st2.nr = Real(3.0e3);
    st2.theta = Real(296.0);
    st2.p = Real(88000.0);

    P3HostForcing host2;
    host2.qv_old = st2.qv;
    host2.theta_old = st2.theta;

    const P3CellStepResult r2_def = warm_rain_cell_step(st2, Real(2.0), host2, tbl_fixed, opts_def, no_shoc);
    EXPECT_NEAR(r2_def.state.qv,    Real(0.005203081389773417), kRelTol);
    EXPECT_NEAR(r2_def.state.qc,    Real(0.0),                  kAbsTol);
    EXPECT_NEAR(r2_def.state.nc,    Real(0.0),                  kAbsTol);
    EXPECT_NEAR(r2_def.state.qr,    Real(0.0009969186102265833), kRelTol);
    EXPECT_NEAR(r2_def.state.nr,    Real(2975.0621503456337),   Real(3000.0) * kRelTol);
    EXPECT_NEAR(r2_def.state.theta, Real(295.47581301236977),   Real(300.0) * kRelTol);

    P3WarmOptions opts_cao{};
    opts_cao.rain_evap_number = P3RainEvapNumberClosure::PublishedGamma0p5;
    opts_cao.rain_shape = P3RainShapeClosure::Cao2008Diagnostic;
    const P3CellStepResult r2_cao = warm_rain_cell_step(st2, Real(2.0), host2, tbl_cao, opts_cao, no_shoc);
    EXPECT_NEAR(r2_cao.state.qv,    Real(0.005204600292642171), kRelTol);
    EXPECT_NEAR(r2_cao.state.qr,    Real(0.0009953997073578287), kRelTol);
    EXPECT_NEAR(r2_cao.state.nr,    Real(2978.5152302497168),   Real(3000.0) * kRelTol);
    EXPECT_NEAR(r2_cao.state.theta, Real(295.4718924703636),    Real(300.0) * kRelTol);
    EXPECT_NEAR(r2_cao.rain_psd.mu, Real(1.7689579339194517),   Real(1.0e-10));
}

TEST(P3WarmScalar, ShocCoupledOptionAAndOptionBSubgridBehavior)
{
    const P3RainTableView tbl = make_host_rain_table_view(false);

    // Subgrid cloud formed by SHOC in a grid-mean subsaturated cell (RH < 1).
    P3WarmState st;
    st.qv = Real(0.008);    // subsaturated at T ~ 286 K, p = 900 hPa (qvs ~ 0.0105)
    st.qc = Real(3.0e-4);
    st.nc = Real(0.0);      // newly formed cloud before activation
    st.qr = Real(2.0e-4);
    st.nr = Real(1.0e3);
    st.theta = Real(295.0);
    st.p = Real(90000.0);

    P3HostForcing host;
    host.qv_old = st.qv;
    host.theta_old = st.theta;

    P3ShocCellContext shoc_ctx;
    shoc_ctx.shoc_active     = true;
    shoc_ctx.has_shoc_fields = true;
    shoc_ctx.cldfrac         = Real(0.4);
    shoc_ctx.shoc_cond       = Real(1.0e-5);
    shoc_ctx.w_sec           = Real(0.25); // w* = 0.5 m/s

    // Option A: prescribed Nc under SHOC.
    P3WarmOptions opts_a{};
    opts_a.shoc_nc_mode      = P3ShocCloudNumberMode::Prescribed;
    opts_a.prescribed_nc_cm3 = Real(150.0);

    const P3CellStepResult res_a = warm_rain_cell_step(st, Real(2.0), host, tbl, opts_a, shoc_ctx);
    EXPECT_DOUBLE_EQ(res_a.constrained_rates.qccon, Real(0.0));
    EXPECT_DOUBLE_EQ(res_a.constrained_rates.qcevp, Real(0.0));
    EXPECT_DOUBLE_EQ(res_a.constrained_rates.qcnuc, Real(0.0));
    EXPECT_DOUBLE_EQ(res_a.constrained_rates.ncnuc, Real(0.0));
    EXPECT_GT(res_a.constrained_rates.qrevp, Real(0.0)); // rain still evaporates in subsaturated air
    const Real expected_nc_a = shoc_ctx.cldfrac * (Real(150.0) * Real(1.0e6) / res_a.thermo_before.rho);
    EXPECT_NEAR(res_a.state.nc, expected_nc_a, expected_nc_a * kRelTol);
    EXPECT_NEAR(res_a.state.qv + res_a.state.qc + res_a.state.qr,
                st.qv + st.qc + st.qr, kAbsTol);

    // Option B: prognostic Nc with ARG subgrid activation.
    P3WarmOptions opts_b{};
    opts_b.shoc_nc_mode = P3ShocCloudNumberMode::Prognostic;

    const P3CellStepResult res_b_low_w = warm_rain_cell_step(st, Real(2.0), host, tbl, opts_b, shoc_ctx);
    EXPECT_DOUBLE_EQ(res_b_low_w.constrained_rates.qccon, Real(0.0));
    EXPECT_DOUBLE_EQ(res_b_low_w.constrained_rates.qcevp, Real(0.0));
    EXPECT_DOUBLE_EQ(res_b_low_w.constrained_rates.qcnuc, Real(0.0)); // no double-counted cloud mass
    EXPECT_GT(res_b_low_w.constrained_rates.ncnuc, Real(0.0));
    EXPECT_GT(res_b_low_w.state.nc, Real(0.0));
    EXPECT_LE(res_b_low_w.state.nc, shoc_ctx.cldfrac * opts_b.aerosol_n1 + Real(1.0));
    EXPECT_GT(res_b_low_w.constrained_rates.qrevp, Real(0.0));
    EXPECT_NEAR(res_b_low_w.state.qv + res_b_low_w.state.qc + res_b_low_w.state.qr,
                st.qv + st.qc + st.qr, kAbsTol);

    // Stronger turbulent updraft variance w_sec must activate strictly more droplets.
    P3ShocCellContext shoc_strong = shoc_ctx;
    shoc_strong.w_sec = Real(2.25); // w* = 1.5 m/s
    const P3CellStepResult res_b_high_w = warm_rain_cell_step(st, Real(2.0), host, tbl, opts_b, shoc_strong);
    EXPECT_GT(res_b_high_w.state.nc, res_b_low_w.state.nc);

    // Non-condensing cloud with existing droplets must NOT spuriously re-activate.
    P3WarmState st_existing = st;
    st_existing.nc = Real(5.0e7);
    P3ShocCellContext shoc_nocond = shoc_ctx;
    shoc_nocond.shoc_cond = Real(0.0);
    const P3CellStepResult res_nocond = warm_rain_cell_step(st_existing, Real(2.0), host, tbl, opts_b, shoc_nocond);
    EXPECT_DOUBLE_EQ(res_nocond.constrained_rates.ncnuc, Real(0.0));

    // Evaporated cloud (qc < qsmall) must zero orphaned droplet number.
    P3WarmState st_clear = st_existing;
    st_clear.qc = Real(0.0);
    const P3CellStepResult res_clear = warm_rain_cell_step(st_clear, Real(2.0), host, tbl, opts_b, shoc_ctx);
    EXPECT_DOUBLE_EQ(res_clear.state.nc, Real(0.0));

    // Partial SHOC cloud evaporation (shoc_evap > 0) must remove Nc proportionally:
    // with shoc_evap * dt == qc (50% of pre-evaporation cloud mass evaporated), ncevp * dt == 0.5 * nc.
    P3WarmState st_evap = st_existing;
    st_evap.qr = Real(0.0);
    st_evap.nr = Real(0.0);
    st_evap.qc = Real(1.0e-5); // small enough that KK2000 autoconversion is tiny
    st_evap.nc = Real(4.0e7);
    P3ShocCellContext shoc_evap_ctx = shoc_nocond;
    shoc_evap_ctx.shoc_evap = st_evap.qc / Real(2.0); // shoc_evap * dt == qc -> exact 50% sink
    const P3CellStepResult res_part_evap = warm_rain_cell_step(st_evap, Real(2.0), host, tbl, opts_b, shoc_evap_ctx);
    EXPECT_NEAR(res_part_evap.constrained_rates.ncevp * Real(2.0), Real(0.5) * st_evap.nc, Real(1.0e3));
    EXPECT_NEAR(res_part_evap.state.nc, Real(0.5) * st_evap.nc, Real(1.0e4));

    // Cloud-fraction shrinkage realizability: when shoc_cldfrac shrinks sharply so nc/fc > aerosol_n1,
    // Option B must cap in-cloud Nc/fc at aerosol_n1 + aerosol_n2 whenever compatible with PSD bounds.
    P3WarmState st_shrink = st_existing;
    st_shrink.qc = Real(1.0e-4);
    st_shrink.nc = Real(8.0e7);
    P3ShocCellContext shoc_shrink = shoc_nocond;
    shoc_shrink.cldfrac = Real(0.05); // 8e7 / 0.05 = 1.6e9 >> 300e6
    const P3CellStepResult res_shrink = warm_rain_cell_step(st_shrink, Real(2.0), host, tbl, opts_b, shoc_shrink);
    EXPECT_LE(res_shrink.state.nc / shoc_shrink.cldfrac, opts_b.aerosol_n1 + opts_b.aerosol_n2 + Real(1.0));
    EXPECT_FALSE(res_shrink.postprocess_projection.cloud_aerosol_cap_exceeded);

    // B1 regression: mathematically infeasible regime where fixed qc and D_n <= 40 um require
    // Nc/fc > aerosol_n1 + aerosol_n2. PSD realizability takes precedence and exceedance is explicitly reported.
    P3WarmState st_infeas = st_existing;
    st_infeas.qc = Real(1.0e-4);
    st_infeas.nc = Real(1.0e5);
    st_infeas.qr = Real(0.0);
    st_infeas.nr = Real(0.0);
    P3WarmOptions opts_clean = opts_b;
    opts_clean.aerosol_n1 = Real(1.0e6);
    opts_clean.aerosol_n2 = Real(0.0);
    P3ShocCellContext shoc_clean = shoc_nocond;
    shoc_clean.cldfrac = Real(0.10); // cap = 1e5/kg, but D_n <= 40 um needs ~2.42e6/kg
    const P3CellStepResult res_infeas = warm_rain_cell_step(st_infeas, Real(2.0), host, tbl, opts_clean, shoc_clean);
    EXPECT_TRUE(res_infeas.postprocess_projection.cloud_aerosol_cap_exceeded);
    EXPECT_GT(res_infeas.postprocess_projection.cloud_aerosol_excess_nc, Real(1.0e6));
    EXPECT_NEAR(res_infeas.state.nc - shoc_clean.cldfrac * opts_clean.aerosol_n1,
                res_infeas.postprocess_projection.cloud_aerosol_excess_nc, Real(1.0));

    // B3 (second half) regression: subsaturated cell with qc > 0, nc == 0, and shoc_cond == 0
    // must still trigger ARG activation on the pre-projection zero-droplet state (not masked by PSD repair).
    P3WarmState st_zero_nc = st;
    st_zero_nc.nc = Real(0.0);
    st_zero_nc.qr = Real(0.0);
    st_zero_nc.nr = Real(0.0);
    P3ShocCellContext shoc_zero_cond = shoc_nocond;
    shoc_zero_cond.w_sec = Real(0.25); // w* = 0.5 m/s
    const P3CellStepResult res_zero_nc = warm_rain_cell_step(st_zero_nc, Real(2.0), host, tbl, opts_b, shoc_zero_cond);
    EXPECT_GT(res_zero_nc.constrained_rates.ncnuc, Real(0.0));
    EXPECT_GT(res_zero_nc.state.nc, shoc_zero_cond.cldfrac * Real(1.0e8));
}

TEST(P3WarmScalar, DistinctOldAndCurrentVaporLimiterConservesTotalWaterBeforeClipping)
{
    // B2 regression: distinct current qv=0 and qv_old=0.02 at large dt previously allowed
    // cloud availability to credit activation mass that vapor availability later zeroed,
    // driving unclipped qc < 0 and creating total water.
    const P3RainTableView tbl = make_host_rain_table_view(false);
    P3WarmState st;
    st.qv = Real(0.0);
    st.qc = Real(1.0e-6);
    st.qr = Real(1.0e-3);
    st.nc = Real(1.0e6);
    st.nr = Real(1.0e4);
    st.theta = Real(280.0);
    st.p = Real(1.0e5);

    P3HostForcing host;
    host.qv_old = Real(0.02);
    host.theta_old = Real(280.0);

    const Real dt = Real(1000.0);
    const P3CellStepResult r = warm_rain_cell_step(st, dt, host, tbl, P3WarmOptions{}, P3ShocCellContext{});
    const P3WarmRates& q = r.constrained_rates;
    const Real qv_unclipped = st.qv + (-q.qcnuc - q.qccon - q.qrcon + q.qcevp + q.qrevp) * dt;
    const Real qc_unclipped = st.qc + (-q.qcacc - q.qcaut + q.qcnuc + q.qccon - q.qcevp) * dt;
    const Real qr_unclipped = st.qr + ( q.qcacc + q.qcaut + q.qrcon - q.qrevp) * dt;

    EXPECT_GE(qv_unclipped, -kAbsTol);
    EXPECT_GE(qc_unclipped, -kAbsTol);
    EXPECT_GE(qr_unclipped, -kAbsTol);
    EXPECT_NEAR(r.state.qv + r.state.qc + r.state.qr, st.qv + st.qc + st.qr, kAbsTol);
}

TEST(P3WarmScalar, NonShocPrescribedNcInitiatesCloudAndRuntimeAerosolControlsActivation)
{
    const P3RainTableView tbl = make_host_rain_table_view(false);

    // 1) Non-SHOC prescribed-Nc mode must initiate cloud mass from clear supersaturated air
    //    (matching upstream P3 log_predictNc = .false. cloud-initiation behavior).
    P3WarmState st_clear;
    st_clear.p = Real(90000.0);
    st_clear.theta = Real(295.0);
    const P3ThermoState th0 = compute_thermodynamics(st_clear);
    st_clear.qv = th0.qvs * Real(1.01); // 1% supersaturated, qc == 0
    st_clear.qc = Real(0.0);
    st_clear.nc = Real(0.0);
    st_clear.qr = Real(0.0);
    st_clear.nr = Real(0.0);

    P3HostForcing host;
    host.qv_old = st_clear.qv;
    host.theta_old = st_clear.theta;

    P3WarmOptions opts_presc;
    opts_presc.prescribe_nc = true;
    opts_presc.prescribed_nc_cm3 = Real(150.0);
    const P3ShocCellContext no_shoc{};
    const Real dt = Real(2.0);

    const P3CellStepResult res_presc = warm_rain_cell_step(st_clear, dt, host, tbl, opts_presc, no_shoc);
    EXPECT_GT(res_presc.constrained_rates.qcnuc, Real(0.0));
    EXPECT_GT(res_presc.state.qc, qsmall);
    EXPECT_NEAR(res_presc.state.nc,
                prescribed_nc_mixing_ratio(opts_presc.prescribed_nc_cm3, th0.rho, Real(1.0)),
                Real(1.0e-3) * res_presc.state.nc);
    EXPECT_NEAR(res_presc.state.qv + res_presc.state.qc, st_clear.qv, kAbsTol);

    // 2) Runtime-configurable aerosol size/width/chemistry parameters must directly control
    //    both standalone P3 activation and SHOC Option B ARG subgrid activation.
    P3WarmOptions opts_large_aer;
    opts_large_aer.aerosol_n1 = Real(200.0e6);
    opts_large_aer.aerosol_rm1 = Real(80.0e-9);
    opts_large_aer.aerosol_sig1 = Real(1.6);

    P3WarmOptions opts_small_aer = opts_large_aer;
    opts_small_aer.aerosol_rm1 = Real(15.0e-9); // much higher critical supersaturation
    opts_small_aer.aerosol_sig1 = Real(1.2);

    const Real supersat = Real(0.003); // 0.3% supersaturation
    Real q_lg = 0.0, n_lg = 0.0, q_sm = 0.0, n_sm = 0.0;
    compute_activation(supersat, Real(0.0), th0.T, dt, false, opts_large_aer, q_lg, n_lg);
    compute_activation(supersat, Real(0.0), th0.T, dt, false, opts_small_aer, q_sm, n_sm);
    EXPECT_GT(n_lg, Real(10.0) * n_sm);

    // Direct B_act / hygroscopicity override: more hygroscopic aerosol lowers S_crit -> higher activation
    P3WarmOptions opts_low_b = opts_large_aer;
    opts_low_b.aerosol_rm1 = Real(30.0e-9);
    opts_low_b.aerosol_bact = Real(0.1);
    P3WarmOptions opts_high_b = opts_low_b;
    opts_high_b.aerosol_bact = Real(1.0);
    Real q_lb = 0.0, n_lb = 0.0, q_hb = 0.0, n_hb = 0.0;
    compute_activation(supersat, Real(0.0), th0.T, dt, false, opts_low_b, q_lb, n_lb);
    compute_activation(supersat, Real(0.0), th0.T, dt, false, opts_high_b, q_hb, n_hb);
    EXPECT_GT(n_hb, n_lb);

    // Second mode activation (CM1-style bimodal distribution) must contribute when aerosol_n2 > 0
    P3WarmOptions opts_mode2 = opts_small_aer;
    opts_mode2.aerosol_n2 = Real(65.0e6);
    opts_mode2.aerosol_rm2 = Real(60.0e-9);
    opts_mode2.aerosol_sig2 = Real(1.7);
    opts_mode2.aerosol_vi = Real(2.0);
    opts_mode2.aerosol_epsm = Real(1.0);
    opts_mode2.aerosol_rho = Real(1780.0);
    opts_mode2.aerosol_molw = Real(0.115);
    Real q_bi = 0.0, n_bi = 0.0;
    compute_activation(supersat, Real(0.0), th0.T, dt, false, opts_mode2, q_bi, n_bi);
    EXPECT_GT(n_bi, n_sm + Real(1.0e7) / dt);

    // SHOC Option B ARG S_max must also respond to runtime aerosol_rm1 / aerosol_sig1 / aerosol_bact
    const Real smax_lg = compute_shoc_arg_smax(Real(0.5), th0.T, st_clear.p, th0.es, opts_large_aer);
    const Real smax_sm = compute_shoc_arg_smax(Real(0.5), th0.T, st_clear.p, th0.es, opts_small_aer);
    EXPECT_GT(smax_lg, Real(0.0));
    EXPECT_GT(smax_sm, smax_lg);
}

TEST(P3WarmScalar, SB2001ExactAppendixAAndSO16TurbulentEnhancement)
{
    const P3RainTableView tbl = make_host_rain_table_view(false);
    const Real rho = Real(1.1);
    const Real qc  = Real(1.0e-3);     // L_c = 1.1e-3 kg m^-3
    const Real nc  = Real(1.0e8);      // x_bar_c = 1.0e-11 kg (r_bar ~ 13.365 um)
    const Real qr  = Real(2.0e-4);     // tau = 0.2 / 1.2 = 1/6
    const Real nr  = qr / Real(2.6e-10); // x_bar_r == x* exactly
    const Real x_star = Real(2.6e-10);
    const Real k_cc0  = Real(9.44e9);
    const Real k_cr   = Real(5.78);

    // 1) Pure SB2001 (turb_enhance = None, fixed nu = 1.0) exact analytical check of Eqs. (A.1)-(A.9)
    P3WarmOptions opts_sb;
    opts_sb.warm_rain_scheme = P3WarmRainScheme::SB2001;
    opts_sb.turb_enhance     = P3TurbEnhanceScheme::None;
    opts_sb.sb2001_nu_mode   = P3SB2001NuMode::Fixed;
    opts_sb.sb2001_nu        = Real(1.0);

    Real qcaut = 0, ncautr = 0, ncautc = 0, ncslf = 0, qcacc = 0, ncacc = 0, eta_sc = 0;
    compute_autoconversion_accretion_sb2001(
        qc, nc, qr, nr, rho, Real(5.0), Real(0.1), opts_sb,
        qcaut, ncautr, ncautc, ncslf, qcacc, ncacc, eta_sc, Real(1.0));

    const Real tau = qr / (qc + qr);
    const Real phi_au = Real(600.0) * std::pow(tau, Real(0.68)) * std::pow(Real(1.0) - std::pow(tau, Real(0.68)), Real(3.0));
    const Real phi_ac = std::pow(tau / (tau + Real(5.0e-4)), Real(4.0));
    const Real x_bar_c = qc / nc;
    const Real nu = Real(1.0);
    const Real exp_qcaut = (k_cc0 / (Real(20.0) * x_star))
                         * ((nu + Real(2.0)) * (nu + Real(4.0)) / ((nu + Real(1.0)) * (nu + Real(1.0))))
                         * rho * qc * qc * x_bar_c * x_bar_c
                         * (Real(1.0) + phi_au / ((Real(1.0) - tau) * (Real(1.0) - tau)));
    const Real exp_ncautc = (Real(2.0) / x_star) * exp_qcaut;
    const Real exp_ncautr = Real(0.5) * exp_ncautc;
    const Real exp_ncslf  = amrex::min(Real(0.0), -k_cc0 * ((nu + Real(2.0)) / (nu + Real(1.0))) * rho * qc * qc + exp_ncautc);
    const Real exp_qcacc  = k_cr * rho * qc * qr * phi_ac;

    EXPECT_NEAR(qcaut,  exp_qcaut,  Real(1.0e-12) * exp_qcaut);
    EXPECT_NEAR(ncautc, exp_ncautc, Real(1.0e-12) * exp_ncautc);
    EXPECT_NEAR(ncautr, exp_ncautr, Real(1.0e-12) * exp_ncautr);
    EXPECT_NEAR(ncslf,  exp_ncslf,  Real(1.0e-12) * std::abs(exp_ncslf) + Real(1.0e-12));
    EXPECT_LE(ncslf, Real(0.0));
    EXPECT_NEAR(qcacc,  exp_qcacc,  Real(1.0e-12) * exp_qcacc);
    EXPECT_NEAR(ncacc,  exp_qcacc * nc / qc, Real(1.0e-12) * (exp_qcacc * nc / qc));
    EXPECT_DOUBLE_EQ(eta_sc, Real(1.0));

    // 2) SO16 Table 1 & Eqs. (19)-(20) exact checks at eps = 1000 cm^2 s^-3 (= 0.1 m^2 s^-3)
    const Real eps_si = Real(0.1); // 1000 cm^2 s^-3
    Real eta_au_on = 0, eta_ac_on = 0, eta_sc_on = 0;
    Real eta_au_aw = 0, eta_ac_aw = 0, eta_sc_aw = 0;

    P3WarmOptions opts_on = opts_sb;
    opts_on.turb_enhance = P3TurbEnhanceScheme::SO16_Onishi;
    opts_on.so16_re_lambda_override = Real(20000.0);
    compute_so16_enhancements(Real(14.0), x_star, Real(1.0), eps_si, opts_on, eta_au_on, eta_ac_on, eta_sc_on);
    EXPECT_GT(eta_au_on, Real(1.0));
    EXPECT_NEAR(eta_ac_on, Real(1.80), Real(1.0e-12)); // SO16 p. 12131: +80% at eps=1000 cm^2/s^3
    EXPECT_DOUBLE_EQ(eta_sc_on, eta_ac_on);

    // Onishi large-raindrop suppression: x_bar_r = 8 * x* -> (x*/x_bar_r)^(2/3) = 0.25 -> 1 + 0.2 = 1.20
    Real eta_au_lg = 0, eta_ac_lg = 0, eta_sc_lg = 0;
    compute_so16_enhancements(Real(14.0), Real(8.0) * x_star, Real(1.0), eps_si, opts_on, eta_au_lg, eta_ac_lg, eta_sc_lg);
    EXPECT_NEAR(eta_ac_lg, Real(1.20), Real(1.0e-12));

    // Onishi nascent small raindrop cap: x_bar_r = 0.1 * x* must clamp size_fac <= 1 -> 1.80
    Real eta_au_sm = 0, eta_ac_sm = 0, eta_sc_sm = 0;
    compute_so16_enhancements(Real(14.0), Real(0.1) * x_star, Real(1.0), eps_si, opts_on, eta_au_sm, eta_ac_sm, eta_sc_sm);
    EXPECT_NEAR(eta_ac_sm, Real(1.80), Real(1.0e-12));

    P3WarmOptions opts_aw = opts_sb;
    opts_aw.turb_enhance = P3TurbEnhanceScheme::SO16_AyalaWang;
    opts_aw.so16_re_lambda_override = Real(20000.0);
    compute_so16_enhancements(Real(14.0), x_star, Real(1.0), eps_si, opts_aw, eta_au_aw, eta_ac_aw, eta_sc_aw);
    EXPECT_GT(eta_au_aw, eta_au_on); // SO16 Fig. 2: Ayala-Wang > Onishi at Re_lambda = 20,000
    EXPECT_NEAR(eta_ac_aw, Real(1.0) + Real(0.05) * std::pow(Real(1000.0), Real(0.25)), Real(1.0e-12)); // ~1.281 (+28%)
    EXPECT_DOUBLE_EQ(eta_sc_aw, eta_ac_aw);

    // Opposite Re_lambda monotonicity: Ayala-Wang increases (p = +1/4), Onishi decreases (p = -1/8)
    Real eta_au_on_lo = 0, eta_au_aw_lo = 0, d1 = 0, d2 = 0;
    opts_on.so16_re_lambda_override = Real(1000.0);
    opts_aw.so16_re_lambda_override = Real(1000.0);
    compute_so16_enhancements(Real(14.0), x_star, Real(1.0), eps_si, opts_on, eta_au_on_lo, d1, d2);
    compute_so16_enhancements(Real(14.0), x_star, Real(1.0), eps_si, opts_aw, eta_au_aw_lo, d1, d2);
    EXPECT_GT(eta_au_on_lo, eta_au_on);
    EXPECT_LT(eta_au_aw_lo, eta_au_aw);

    // Zero dissipation collapses SO16 identically to SB2001 (eta == 1)
    Real eta_au_0 = 0, eta_ac_0 = 0, eta_sc_0 = 0;
    compute_so16_enhancements(Real(14.0), x_star, Real(1.0), Real(0.0), opts_on, eta_au_0, eta_ac_0, eta_sc_0);
    EXPECT_DOUBLE_EQ(eta_au_0, Real(1.0));
    EXPECT_DOUBLE_EQ(eta_ac_0, Real(1.0));
    EXPECT_DOUBLE_EQ(eta_sc_0, Real(1.0));

    // "au only" mode leaves accretion/self-collection unenhanced
    P3WarmOptions opts_au_only = opts_on;
    opts_au_only.so16_enhance_accretion = false;
    compute_so16_enhancements(Real(14.0), x_star, Real(1.0), eps_si, opts_au_only, eta_au_0, eta_ac_0, eta_sc_0);
    EXPECT_GT(eta_au_0, Real(1.0));
    EXPECT_DOUBLE_EQ(eta_ac_0, Real(1.0));
    EXPECT_DOUBLE_EQ(eta_sc_0, Real(1.0));

    // 3) Full cell-step water & number conservation for SB2001 + SO16 (both fixed nu and p3_dnu)
    P3WarmState st;
    st.p = Real(90000.0);
    st.theta = Real(295.0);
    const P3ThermoState th0 = compute_thermodynamics(st);
    st.qv = th0.qvs;
    st.qc = qc;
    st.nc = nc;
    st.qr = qr;
    st.nr = nr;

    P3HostForcing host;
    host.qv_old = st.qv;
    host.theta_old = st.theta;

    P3ShocCellContext ctx_turb;
    ctx_turb.eps_diss = Real(0.05); // 500 cm^2 s^-3

    opts_on.so16_re_lambda_override = Real(-1.0); // use SO16 Sect. 5.1 Re_lambda(eps) scaling
    const P3CellStepResult r_sb   = warm_rain_cell_step(st, Real(2.0), host, tbl, opts_sb, ctx_turb);
    const P3CellStepResult r_so16 = warm_rain_cell_step(st, Real(2.0), host, tbl, opts_on, ctx_turb);

    EXPECT_GT(r_so16.constrained_rates.qcaut, r_sb.constrained_rates.qcaut);
    EXPECT_GT(r_so16.constrained_rates.qcacc, r_sb.constrained_rates.qcacc);
    EXPECT_GT(r_so16.constrained_rates.nrslf, r_sb.constrained_rates.nrslf);
    EXPECT_NEAR(r_so16.state.qv + r_so16.state.qc + r_so16.state.qr,
                st.qv + st.qc + st.qr, kAbsTol);
    EXPECT_GE(r_so16.state.nc, Real(0.0));
    EXPECT_GE(r_so16.state.nr, Real(0.0));

    // P3 dnu mode must also run cleanly and match dnu(mu_c=6) = 0.050
    EXPECT_NEAR(p3_mass_shape_nu_from_mu_c(Real(7.0)), Real(0.050), Real(1.0e-12));
    P3WarmOptions opts_dnu = opts_on;
    opts_dnu.sb2001_nu_mode = P3SB2001NuMode::P3MucTable;
    const P3CellStepResult r_dnu = warm_rain_cell_step(st, Real(2.0), host, tbl, opts_dnu, ctx_turb);
    EXPECT_GT(r_dnu.constrained_rates.qcaut, Real(0.0));
    EXPECT_NEAR(r_dnu.state.qv + r_dnu.state.qc + r_dnu.state.qr,
                st.qv + st.qc + st.qr, kAbsTol);
}

} // namespace
