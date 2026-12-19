// Unit and turblab v0.4.0 conformance tests for the 4-axis Smagorinsky buoyancy and subgrid
// dissipation options (ERF_TurbStruct.H, ERF_RichardsonNumber.H, ERF_ComputeTurbulentViscosity.cpp):
//  * exact FP64 parity against all 8 timestamp-free fixtures in smag_buoyancy_erf_parity_v1.json
//    (bundle_sha256: c91b66e34f810c65e682e503dbebc88059375587fb5d4233b5335c9fafff3060);
//  * singularity-free zero-shear convective free-fall limit (|S| = 0, N^2 < 0);
//  * end-to-end ComputeTurbulentViscosityLES MultiFab checks in a saturated RICO cumulus column
//    (legacy_thetal false shutoff vs. Durran-Klemp 1982 active mixing + Diss > 0) and a GABLS1
//    stably stratified sheared column (verifying BDM94 stability-dependent Pr_t(Ri) is preserved
//    across the trailing scalar-diffusivity loop).

#include <AMReX_Geometry.H>
#include <AMReX_MultiFab.H>
#include <AMReX_Reduce.H>

#include <ERF_Constants.H>
#include <ERF_Diffusion.H>
#include <ERF_EOS.H>
#include <ERF_EddyViscosity.H>
#include <ERF_MoistUtils.H>
#include <ERF_RichardsonNumber.H>

#include <gtest/gtest.h>

#include <cmath>
#include <memory>
#include <vector>

using amrex::Real;

namespace {

Real parity_rtol ()
{
    return (sizeof(Real) == 8) ? Real(1e-12) : Real(5e-5);
}

Real parity_atol ()
{
    return (sizeof(Real) == 8) ? Real(1e-13) : Real(1e-6);
}

void expect_close (Real actual, Real expected, const char* label)
{
    const Real tol = parity_atol() + parity_rtol() * std::abs(expected);
    EXPECT_NEAR(actual, expected, tol) << label;
}

struct SmagParityFixture
{
    const char* id;
    Real Cs;
    Real Pr_t;
    Real Ri_crit;
    Real dx, dy, dz;
    bool mix_isotropic;
    SmagMoistN2Type n2_mode;
    SmagRiShearType ri_shear_mode;
    SmagBuoyancyForm stability_form;
    SmagDissType dissipation_form;
    bool convective_enhancement;
    Real temperature_k;
    Real pressure_pa;
    Real qv;
    Real qc;
    Real dudx, dvdy, dwdz, dudz, dvdz;
    Real dthetal_dz, dqt_dz;
    // Expected outputs from turblab v0.4.0 (smag_buoyancy_erf_parity_v1.json)
    Real exp_n2_legacy;
    Real exp_n2_dk;
    Real exp_n2_diag;
    Real exp_ri;
    Real exp_phi_m;
    Real exp_phi_h;
    Real exp_k_m_v;
    Real exp_k_h_v;
    Real exp_k_m_h;
    Real exp_k_h_h;
    Real exp_eps_cascade;
    Real exp_eps_budget;
    Real exp_eps_mean;
};

// Solve rho for given (T, p, qv) under ERF's ideal-gas EOS:
// p = p_0 * (R_d * rho * theta_m / p_0)^Gamma, theta_m = theta * (1 + R_v/R_d * qv)
// => R_d * rho * T * (1 + (R_v/R_d) * qv) = p_0 * (p / p_0)^(1/Gamma)? Wait:
// In ERF_EOS.H: getPgivenRTh(rhotheta, qv) = p_0 * (R_d * rhotheta * (1 + R_v/R_d * qv) / p_0)^Gamma,
// and getTgivenRandRTh(rho, rhotheta, qv) = p / (rho * R_d * (1 + R_v/R_d * qv))? Let's invert exact ERF EOS!
AMREX_GPU_HOST_DEVICE
void set_conserved_cell_for_T_p_qv_qc (const amrex::Array4<Real>& arr,
                                       int i, int j, int k,
                                       Real T_K, Real p_Pa,
                                       Real qv, Real qc,
                                       const MoistureComponentIndices& mi)
{
    const Real fac_m = one + (R_v / R_d) * qv;
    // From ERF_EOS.H: p = p_0 * (R_d * rhotheta * fac_m / p_0)^Gamma
    // => rhotheta = (p_0 / (R_d * fac_m)) * (p / p_0)^(1 / Gamma)
    const Real rhotheta = (p_0 / (R_d * fac_m)) * std::pow(p_Pa * ip_0, one / Gamma);
    // T = (p / p_0)^(R_d / Cp_d) * theta => theta = T / (p / p_0)^RdoCp => rho = rhotheta / theta
    const Real exner = std::pow(p_Pa * ip_0, RdoCp);
    const Real theta = T_K / exner;
    const Real rho   = rhotheta / theta;

    arr(i, j, k, Rho_comp)      = rho;
    arr(i, j, k, RhoTheta_comp) = rhotheta;
    if (mi.qv >= 0) { arr(i, j, k, mi.qv) = rho * qv; }
    if (mi.qc >= 0) { arr(i, j, k, mi.qc) = rho * qc; }
}

} // namespace

TEST(SmagorinskyBuoyancy, TurblabFixtureParityAll8Cases)
{
    const SmagParityFixture fixtures[] = {
        {
            "f1_rico_core_legacy_hybrid",
            Real(0.17), Real(1.0) / Real(3.0), Real(0.25),
            Real(40.0), Real(40.0), Real(40.0), true,
            SmagMoistN2Type::legacy_thetal, SmagRiShearType::vertical_only,
            SmagBuoyancyForm::erf_mason_hybrid, SmagDissType::cascade, false,
            Real(291.5), Real(89500.0), Real(0.0149), Real(0.0005),
            Real(0.006), Real(0.006), Real(-0.012), Real(0.002), Real(0.001),
            Real(0.0038), Real(-2.9e-6),
            Real(0.00012442485684890128), Real(-2.230627608281408e-05),
            Real(0.00012442485684890128), Real(24.88497136978026),
            Real(0.0), Real(0.0),
            Real(0.0), Real(0.0), Real(0.0), Real(0.0),
            Real(0.0), Real(0.0), Real(0.0)
        },
        {
            "f2_rico_core_durran_klemp_lilly",
            Real(0.17), Real(1.0) / Real(3.0), Real(0.25),
            Real(40.0), Real(40.0), Real(40.0), true,
            SmagMoistN2Type::durran_klemp_moist, SmagRiShearType::full_3d,
            SmagBuoyancyForm::lilly_1962, SmagDissType::tke_budget, true,
            Real(291.5), Real(89500.0), Real(0.0149), Real(0.0005),
            Real(0.006), Real(0.006), Real(-0.012), Real(0.002), Real(0.001),
            Real(0.0038), Real(-2.9e-6),
            Real(0.00012442485684890128), Real(-2.230627608281408e-05),
            Real(-2.230627608281408e-05), Real(-0.05104411002932284),
            Real(1.073839992777308), Real(3.2215199783319237),
            Real(1.038001827563871), Real(3.114005482691613),
            Real(1.038001827563871), Real(3.114005482691613),
            Real(0.0005230686646657275), Real(0.0005230686646657274), Real(0.0005230686646657274)
        },
        {
            "f3_rico_core_durran_klemp_bdm94_sharp",
            Real(0.17), Real(1.0) / Real(3.0), Real(0.25),
            Real(40.0), Real(40.0), Real(40.0), true,
            SmagMoistN2Type::durran_klemp_moist, SmagRiShearType::full_3d,
            SmagBuoyancyForm::bdm94_sharp, SmagDissType::tke_budget, true,
            Real(291.5), Real(89500.0), Real(0.0149), Real(0.0005),
            Real(0.006), Real(0.006), Real(-0.012), Real(0.002), Real(0.001),
            Real(0.0038), Real(-2.9e-6),
            Real(0.00012442485684890128), Real(-2.230627608281408e-05),
            Real(-2.230627608281408e-05), Real(-0.05104411002932284),
            Real(1.3478522769462407), Real(5.2321964422751),
            Real(1.3028692693199602), Real(5.057577949959088),
            Real(1.3028692693199602), Real(5.057577949959088),
            Real(0.0010343484566330673), Real(0.0006821696007549629), Real(0.0006821696007549629)
        },
        {
            "f4_gabls_stable_bdm94_sharp_pr07",
            Real(0.17), Real(0.7), Real(0.25),
            Real(6.25), Real(6.25), Real(6.25), true,
            SmagMoistN2Type::durran_klemp_moist, SmagRiShearType::full_3d,
            SmagBuoyancyForm::bdm94_sharp, SmagDissType::cascade, true,
            Real(265.0), Real(100000.0), Real(0.0), Real(0.0),
            Real(0.0), Real(0.0), Real(0.0), Real(0.04), Real(0.0),
            Real(0.00675), Real(0.0),
            Real(0.0002498773584905661), Real(0.0002498773584905661),
            Real(0.0002498773584905661), Real(0.1561733490566038),
            Real(0.1408550468360626), Real(0.16351097365852482),
            Real(0.006360485708690951), Real(0.007383542404267762),
            Real(0.006360485708690951), Real(0.007383542404267762),
            Real(2.0190872602323435e-07), Real(8.33179706162401e-06), Real(2.0190872602323435e-07)
        },
        {
            "f5_gabls_stable_bdm94_long_tail_pr07",
            Real(0.17), Real(0.7), Real(0.25),
            Real(6.25), Real(6.25), Real(6.25), true,
            SmagMoistN2Type::durran_klemp_moist, SmagRiShearType::full_3d,
            SmagBuoyancyForm::bdm94_long_tail, SmagDissType::tke_budget, true,
            Real(265.0), Real(100000.0), Real(0.0), Real(0.0),
            Real(0.0), Real(0.0), Real(0.0), Real(0.04), Real(0.0),
            Real(0.00675), Real(0.0),
            Real(0.0002498773584905661), Real(0.0002498773584905661),
            Real(0.0002498773584905661), Real(0.1561733490566038),
            Real(0.3788411702975669), Real(0.333110033628921),
            Real(0.017107046596249505), Real(0.015041999956055964),
            Real(0.017107046596249505), Real(0.015041999956055964),
            Real(3.928342631187095e-06), Real(2.3612619338564738e-05), Real(2.3612619338564738e-05)
        },
        {
            "f6_plume_zero_horiz_shear_vertical_only_shutoff",
            Real(0.17), Real(1.0) / Real(3.0), Real(0.25),
            Real(20.0), Real(20.0), Real(20.0), true,
            SmagMoistN2Type::durran_klemp_moist, SmagRiShearType::vertical_only,
            SmagBuoyancyForm::erf_mason_hybrid, SmagDissType::cascade, false,
            Real(265.0), Real(100000.0), Real(0.0), Real(0.0),
            Real(0.01), Real(0.01), Real(-0.02), Real(0.0), Real(0.0),
            Real(0.0003), Real(0.0),
            Real(1.110566037735849e-05), Real(1.110566037735849e-05),
            Real(1.110566037735849e-05), Real(111056.6037735849),
            Real(0.0), Real(0.0),
            Real(0.0), Real(0.0), Real(0.0), Real(0.0),
            Real(0.0), Real(0.0), Real(0.0)
        },
        {
            "f7_plume_zero_horiz_shear_full_3d_active",
            Real(0.17), Real(1.0) / Real(3.0), Real(0.25),
            Real(20.0), Real(20.0), Real(20.0), true,
            SmagMoistN2Type::durran_klemp_moist, SmagRiShearType::full_3d,
            SmagBuoyancyForm::erf_mason_hybrid, SmagDissType::cascade, false,
            Real(265.0), Real(100000.0), Real(0.0), Real(0.0),
            Real(0.01), Real(0.01), Real(-0.02), Real(0.0), Real(0.0),
            Real(0.0003), Real(0.0),
            Real(1.110566037735849e-05), Real(1.110566037735849e-05),
            Real(1.110566037735849e-05), Real(0.009254716981132075),
            Real(0.9813160204926198), Real(2.9439480614778595),
            Real(0.3929681443750687), Real(1.178904433125206),
            Real(0.3929681443750687), Real(1.178904433125206),
            Real(0.0004541050902478813), Real(0.00045846926099843167), Real(0.0004541050902478813)
        },
        {
            "f8_anisotropic_stable_bdm94_sharp",
            Real(0.17), Real(0.7), Real(0.25),
            Real(25.0), Real(25.0), Real(6.25), false,
            SmagMoistN2Type::durran_klemp_moist, SmagRiShearType::full_3d,
            SmagBuoyancyForm::bdm94_sharp, SmagDissType::tke_budget, true,
            Real(265.0), Real(100000.0), Real(0.0), Real(0.0),
            Real(0.0), Real(0.0), Real(0.0), Real(0.04), Real(0.0),
            Real(0.00675), Real(0.0),
            Real(0.0002498773584905661), Real(0.0002498773584905661),
            Real(0.0002498773584905661), Real(0.1561733490566038),
            Real(0.1408550468360626), Real(0.16351097365852482),
            Real(0.006360485708690951), Real(0.007383542404267762),
            Real(0.7225), Real(1.0321428571428573),
            Real(2.0190872602323435e-07), Real(8.33179706162401e-06), Real(8.33179706162401e-06)
        }
    };

    for (const auto& f : fixtures) {
        const Real exner   = std::pow(f.pressure_pa * ip_0, RdoCp);
        const Real theta   = f.temperature_k / exner;
        const Real theta_l = ComputeLiquidWaterPotentialTemperature(theta, f.temperature_k, f.qc, zero);
        const Real theta_v = ComputeVirtualPotentialTemperature(theta, f.qv, f.qc, zero);

        const bool is_sat = (f.qc > Real(1.0e-8));
        Real n2_legacy = zero;
        Real n2_dk     = zero;
        if (is_sat) {
            n2_legacy = CONST_GRAV * (f.dthetal_dz / theta_l);
            n2_dk     = ComputeN2DurranKlempFromState(f.temperature_k, f.pressure_pa, theta_l,
                                                      f.dthetal_dz, f.dqt_dz, zero, CONST_GRAV);
        } else {
            const Real dthv_dz = (one + epsv * f.qv - f.qc) * f.dthetal_dz + theta * epsv * f.dqt_dz;
            n2_legacy = CONST_GRAV * (dthv_dz / theta_v);
            n2_dk     = n2_legacy;
        }
        expect_close(n2_legacy, f.exp_n2_legacy, f.id);
        expect_close(n2_dk,     f.exp_n2_dk,     f.id);

        const Real n2_sel = (f.n2_mode == SmagMoistN2Type::durran_klemp_moist) ? n2_dk : n2_legacy;
        expect_close(n2_sel, f.exp_n2_diag, f.id);

        // Deviatoric 3-D strain rate 2 S_mn^d S_mn^d (note div = dudx + dvdy + dwdz == 0 in all fixtures)
        const Real div = f.dudx + f.dvdy + f.dwdz;
        const Real s11 = f.dudx - div / three;
        const Real s22 = f.dvdy - div / three;
        const Real s33 = f.dwdz - div / three;
        const Real s2_3d   = two * (s11*s11 + s22*s22 + s33*s33) + f.dudz*f.dudz + f.dvdz*f.dvdz;
        const Real s2_vert = f.dudz*f.dudz + f.dvdz*f.dvdz;
        const Real s_mag   = std::sqrt(s2_3d);

        const Real delta_v = f.mix_isotropic ? std::cbrt(f.dx * f.dy * f.dz) : f.dz;
        const Real delta_h = f.mix_isotropic ? delta_v : std::sqrt(f.dx * f.dy);
        const Real cs_dv2  = f.Cs * f.Cs * delta_v * delta_v;
        const Real cs_dh2  = f.Cs * f.Cs * delta_h * delta_h;
        const bool full_3d = (f.ri_shear_mode == SmagRiShearType::full_3d);
        const Real s2_den  = full_3d ? s2_3d : s2_vert;

        const SmagStabilityResult sr = EvaluateSmagStability(
            s_mag, s2_3d, s2_den, n2_sel,
            cs_dv2, cs_dh2, cs_dh2 * s_mag,
            f.Pr_t, f.Ri_crit, f.mix_isotropic, true,
            full_3d, f.stability_form, f.convective_enhancement, f.dissipation_form);

        expect_close(sr.ri,          f.exp_ri,          f.id);
        expect_close(sr.phi_m,       f.exp_phi_m,       f.id);
        expect_close(sr.phi_h,       f.exp_phi_h,       f.id);
        expect_close(sr.nu_m_v,      f.exp_k_m_v,       f.id);
        expect_close(sr.nu_h_v,      f.exp_k_h_v,       f.id);
        expect_close(sr.nu_m_h,      f.exp_k_m_h,       f.id);
        expect_close(sr.nu_h_h,      f.exp_k_h_h,       f.id);
        expect_close(sr.eps_cascade, f.exp_eps_cascade, f.id);
        expect_close(sr.eps_budget,  f.exp_eps_budget,  f.id);
        expect_close(sr.eps_mean,    f.exp_eps_mean,    f.id);
    }
}

TEST(SmagorinskyBuoyancy, ZeroShearConvectiveFreeFallFinitePositive)
{
    const Real cs_dv2 = Real(0.17 * 0.17 * 40.0 * 40.0);
    const Real n2     = Real(-1.0e-4);
    const Real pr_t   = Real(1.0) / Real(3.0);

    const SmagStabilityResult lilly = EvaluateSmagStability(
        zero, zero, zero, n2, cs_dv2, cs_dv2, zero,
        pr_t, Real(0.25), true, true, true,
        SmagBuoyancyForm::lilly_1962, true, SmagDissType::tke_budget);
    EXPECT_TRUE(std::isfinite(lilly.nu_m_v));
    EXPECT_TRUE(std::isfinite(lilly.eps_mean));
    EXPECT_GT(lilly.nu_m_v, zero);
    EXPECT_GT(lilly.nu_h_v, zero);
    expect_close(lilly.eps_budget, lilly.eps_cascade, "lilly_zero_shear_budget_equals_cascade");

    const SmagStabilityResult bdm = EvaluateSmagStability(
        zero, zero, zero, n2, cs_dv2, cs_dv2, zero,
        pr_t, Real(0.25), true, true, true,
        SmagBuoyancyForm::bdm94_sharp, true, SmagDissType::tke_budget);
    EXPECT_TRUE(std::isfinite(bdm.nu_m_v));
    EXPECT_TRUE(std::isfinite(bdm.nu_h_v));
    EXPECT_GT(bdm.nu_m_v, zero);
    // In free convection under BDM94, Pr_t(Ri -> -inf) = Pr_t0 * sqrt(16 / 40)
    expect_close(bdm.nu_m_v / bdm.nu_h_v, pr_t * std::sqrt(Real(0.4)), "bdm94_free_conv_prt");
}

void run_end_to_end_multifab_rico_and_bdm94_test ()
{
    const int nx = 4, ny = 4, nz = 6;
    const Real dx = Real(40.0), dz = Real(40.0);
    amrex::Box domain(amrex::IntVect(0), amrex::IntVect(nx - 1, ny - 1, nz - 1));
    amrex::RealBox rb({zero, zero, zero}, {nx * dx, ny * dx, nz * dz});
    amrex::Array<int, AMREX_SPACEDIM> periodic{1, 1, 0};
    amrex::Geometry geom(domain, rb, amrex::CoordSys::cartesian, periodic);
    amrex::BoxArray ba(domain);
    amrex::DistributionMapping dm(ba);

    // 3-D overturning plume strain with weak vertical shear of horizontal wind
    amrex::Vector<std::unique_ptr<amrex::MultiFab>> tau(9);
    for (int c = 0; c < 9; ++c) {
        tau[c] = std::make_unique<amrex::MultiFab>(ba, dm, 1, 2);
        tau[c]->setVal(zero);
    }
    tau[TauType::tau11]->setVal(Real(0.006));
    tau[TauType::tau22]->setVal(Real(0.006));
    tau[TauType::tau33]->setVal(Real(-0.012));

    // Staggered horizontal velocities: du/dz = 0.002 s^-1, dv/dz = 0.001 s^-1
    amrex::MultiFab xvel(amrex::convert(ba, amrex::IntVect(1, 0, 0)), dm, 1, 2);
    amrex::MultiFab yvel(amrex::convert(ba, amrex::IntVect(0, 1, 0)), dm, 1, 2);
    for (amrex::MFIter mfi(xvel); mfi.isValid(); ++mfi) {
        const auto u = xvel.array(mfi);
        amrex::ParallelFor(mfi.fabbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            u(i, j, k) = Real(0.002) * (Real(k) + Real(0.5)) * dz;
        });
    }
    for (amrex::MFIter mfi(yvel); mfi.isValid(); ++mfi) {
        const auto v = yvel.array(mfi);
        amrex::ParallelFor(mfi.fabbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            v(i, j, k) = Real(0.001) * (Real(k) + Real(0.5)) * dz;
        });
    }

    MoistureComponentIndices mi;
    mi.qv = RhoQ1_comp;
    mi.qc = RhoQ2_comp;
    const int ncomp_cons = RhoQ2_comp + 1;
    amrex::MultiFab cons(ba, dm, ncomp_cons, 2);
    cons.setVal(zero);

    // Populate a conditionally unstable saturated RICO cumulus layer:
    // dtheta_l/dz = +3.8e-3 K/m > 0, dq_t/dz = -2.9e-6 m^-1 < 0, qc = 5e-4 kg/kg
    const Real p_mid  = Real(89500.0);
    const Real T_mid  = Real(291.5);
    const Real qv_mid = Real(0.0149);
    const Real qc_mid = Real(0.0005);
    const Real exn_mid = std::pow(p_mid * ip_0, RdoCp);
    const Real th_mid  = T_mid / exn_mid;
    const Real thl_mid = ComputeLiquidWaterPotentialTemperature(th_mid, T_mid, qc_mid, zero);

    for (amrex::MFIter mfi(cons); mfi.isValid(); ++mfi) {
        const auto c_arr = cons.array(mfi);
        amrex::ParallelFor(mfi.fabbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            const Real z_off   = (Real(k) - Real(2.0)) * dz;
            const Real thl_k   = thl_mid + Real(0.0038) * z_off;
            const Real qt_k    = (qv_mid + qc_mid) + Real(-2.9e-6) * z_off;
            const Real qc_k    = qc_mid;
            const Real qv_k    = qt_k - qc_k;
            const Real p_k     = p_mid - Real(1.05) * CONST_GRAV * z_off;
            const Real exn_k   = std::pow(p_k * ip_0, RdoCp);
            // Invert linear theta_l = theta - (L_v / (Cp_d * exn)) * qc => theta = thl + (L_v / (Cp_d * exn)) * qc
            const Real th_k    = thl_k + (L_v * qc_k) / (Cp_d * exn_k);
            const Real T_k     = th_k * exn_k;
            set_conserved_cell_for_T_p_qv_qc(c_arr, i, j, k, T_k, p_k, qv_k, qc_k, mi);
        });
    }

    amrex::Vector<std::unique_ptr<amrex::MultiFab>> mapfac(MapFacType::num);
    for (auto& m : mapfac) {
        m = std::make_unique<amrex::MultiFab>(ba, dm, 1, 2);
        m->setVal(one);
    }
    auto z_nd = std::make_unique<amrex::MultiFab>(amrex::convert(ba, amrex::IntVect(1)), dm, 1, 1);
    z_nd->setVal(zero);
    std::unique_ptr<SurfaceLayer> no_sl;

    amrex::MultiFab K_leg(ba, dm, EddyDiff::NumDiffs, 1);
    amrex::MultiFab D_leg(ba, dm, 1, 0);
    K_leg.setVal(zero);
    D_leg.setVal(Real(-1.0));

    TurbChoice tc_leg;
    tc_leg.les_type = LESType::Smagorinsky;
    tc_leg.Cs       = Real(0.17);
    tc_leg.Pr_t     = one / three;
    tc_leg.Pr_t_inv = three;
    tc_leg.Sc_t     = one;
    tc_leg.Sc_t_inv = one;
    tc_leg.Ri_crit  = Real(0.25);

    ComputeTurbulentViscosityLES(tau, cons, K_leg, D_leg, geom, false, mapfac, z_nd,
                                 tc_leg, CONST_GRAV, no_sl, mi, &xvel, &yvel);

    amrex::MultiFab K_lilly(ba, dm, EddyDiff::NumDiffs, 1);
    amrex::MultiFab D_lilly(ba, dm, 1, 0);
    K_lilly.setVal(zero);
    D_lilly.setVal(zero);

    TurbChoice tc_lilly = tc_leg;
    tc_lilly.smag_moist_n2_type          = SmagMoistN2Type::durran_klemp_moist;
    tc_lilly.smag_ri_shear_type          = SmagRiShearType::full_3d;
    tc_lilly.smag_buoyancy_form          = SmagBuoyancyForm::lilly_1962;
    tc_lilly.smag_diss_type              = SmagDissType::tke_budget;
    tc_lilly.smag_convective_enhancement = true;

    ComputeTurbulentViscosityLES(tau, cons, K_lilly, D_lilly, geom, false, mapfac, z_nd,
                                 tc_lilly, CONST_GRAV, no_sl, mi, &xvel, &yvel);
    amrex::Gpu::streamSynchronize();

    // Inspect interior cell (1, 1, 2): legacy shuts off completely, Lilly+Durran-Klemp is active!
    for (amrex::MFIter mfi(K_leg); mfi.isValid(); ++mfi) {
        const auto kl = K_leg.const_array(mfi);
        const auto dl = D_leg.const_array(mfi);
        const auto km = K_lilly.const_array(mfi);
        const auto dm_arr = D_lilly.const_array(mfi);
        EXPECT_EQ(kl(1, 1, 2, EddyDiff::Mom_v),   zero);
        EXPECT_EQ(kl(1, 1, 2, EddyDiff::Theta_v), zero);
        EXPECT_EQ(dl(1, 1, 2),                    zero);

        EXPECT_GT(km(1, 1, 2, EddyDiff::Mom_v),   Real(1.0));
        EXPECT_GT(km(1, 1, 2, EddyDiff::Theta_v), Real(3.0));
        EXPECT_GT(dm_arr(1, 1, 2),                Real(4.0e-4));
        expect_close(km(1, 1, 2, EddyDiff::Theta_v), three * km(1, 1, 2, EddyDiff::Mom_v), "lilly_theta_v");
    }

    // Now test BDM94 sharp in a dry stably stratified sheared column (0 < Ri < 0.25, Pr_t0 = 0.7)
    // to verify the trailing EddyDiff loop does NOT overwrite stability-dependent Theta_v/Q_v!
    MoistureComponentIndices mi_dry;
    amrex::MultiFab cons_sbl(ba, dm, RhoTheta_comp + 1, 2);
    tau[TauType::tau11]->setVal(zero);
    tau[TauType::tau22]->setVal(zero);
    tau[TauType::tau33]->setVal(zero);
    tau[TauType::tau13]->setVal(Real(0.02)); // 2*S_13 = du/dz = 0.04 s^-1 => s2_3d = 0.0016 s^-2

    for (amrex::MFIter mfi(cons_sbl); mfi.isValid(); ++mfi) {
        const auto c_arr = cons_sbl.array(mfi);
        amrex::ParallelFor(mfi.fabbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            const Real z_off = (Real(k) - Real(2.0)) * dz;
            const Real th_k  = Real(265.0) + Real(0.00675) * z_off; // N^2 ~ 2.5e-4, Ri ~ 0.156 < 0.25
            const Real rho_k = Real(1.25);
            c_arr(i, j, k, Rho_comp)      = rho_k;
            c_arr(i, j, k, RhoTheta_comp) = rho_k * th_k;
        });
    }

    TurbChoice tc_bdm;
    tc_bdm.les_type             = LESType::Smagorinsky;
    tc_bdm.Cs                   = Real(0.17);
    tc_bdm.Pr_t                 = Real(0.7);
    tc_bdm.Pr_t_inv             = one / Real(0.7);
    tc_bdm.Sc_t                 = one;
    tc_bdm.Sc_t_inv             = one;
    tc_bdm.Ri_crit              = Real(0.25);
    tc_bdm.smag_ri_shear_type   = SmagRiShearType::full_3d;
    tc_bdm.smag_buoyancy_form   = SmagBuoyancyForm::bdm94_sharp;
    tc_bdm.smag_diss_type       = SmagDissType::cascade;
    tc_bdm.smag_convective_enhancement          = true;
    tc_bdm.smag_consistent_scalar_diffusivities = true;

    amrex::MultiFab K_bdm(ba, dm, EddyDiff::NumDiffs, 1);
    amrex::MultiFab D_bdm(ba, dm, 1, 0);
    K_bdm.setVal(zero);
    D_bdm.setVal(zero);

    ComputeTurbulentViscosityLES(tau, cons_sbl, K_bdm, D_bdm, geom, false, mapfac, z_nd,
                                 tc_bdm, CONST_GRAV, no_sl, mi_dry, &xvel, &yvel);

    // Also run with smag_consistent_scalar_diffusivities = false
    TurbChoice tc_bdm_incons = tc_bdm;
    tc_bdm_incons.smag_consistent_scalar_diffusivities = false;
    amrex::MultiFab K_bdm_inc(ba, dm, EddyDiff::NumDiffs, 1);
    K_bdm_inc.setVal(zero);
    ComputeTurbulentViscosityLES(tau, cons_sbl, K_bdm_inc, D_bdm, geom, false, mapfac, z_nd,
                                 tc_bdm_incons, CONST_GRAV, no_sl, mi_dry, &xvel, &yvel);
    amrex::Gpu::streamSynchronize();

    for (amrex::MFIter mfi(K_bdm); mfi.isValid(); ++mfi) {
        const auto kb = K_bdm.const_array(mfi);
        const auto ki = K_bdm_inc.const_array(mfi);
        const auto db = D_bdm.const_array(mfi);
        const Real mom_v = kb(1, 1, 2, EddyDiff::Mom_v);
        const Real th_v  = kb(1, 1, 2, EddyDiff::Theta_v);
        const Real q_v   = kb(1, 1, 2, EddyDiff::Q_v);
        const Real sc_v  = kb(1, 1, 2, EddyDiff::Scalar_v);

        EXPECT_GT(mom_v, zero);
        EXPECT_GT(th_v,  zero);
        EXPECT_GT(db(1, 1, 2), zero);
        // Effective Pr_t(Ri ~ 0.156) ~ 0.861 > Pr_t0 = 0.70, proving post-loop did NOT overwrite Theta_v!
        const Real pr_t_eff = mom_v / th_v;
        EXPECT_GT(pr_t_eff, Real(0.84));
        EXPECT_LT(pr_t_eff, Real(0.90));
        expect_close(q_v,  th_v, "bdm94_consistent_qv");
        expect_close(sc_v, th_v, "bdm94_consistent_scalar_v");

        // When consistent_scalar_diffusivities == false, Theta_v keeps BDM94 while Q_v = Mom_v / Sc_t
        expect_close(ki(1, 1, 2, EddyDiff::Theta_v), th_v,  "bdm94_incons_theta_v_preserved");
        expect_close(ki(1, 1, 2, EddyDiff::Q_v),     mom_v, "bdm94_incons_qv_uses_sct");
    }
}

TEST(SmagorinskyBuoyancy, EndToEndMultiFabRICOCoreAndBDM94PostLoopGuard)
{
    run_end_to_end_multifab_rico_and_bdm94_test();
}
