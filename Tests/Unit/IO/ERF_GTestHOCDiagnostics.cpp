#include <cmath>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

#include <AMReX_Box.H>
#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_Geometry.H>
#include <AMReX_Gpu.H>
#include <AMReX_MultiFab.H>
#include <AMReX_ParallelDescriptor.H>
#include <gtest/gtest.h>

#include "ERF_Constants.H"
#include "ERF_DataStruct.H"
#include "ERF_EOS.H"
#include "ERF_HOCDiagnostics.H"
#include "ERF_IndexDefines.H"
#include "ERF_ShocDriver.H"
#include "../MovingBodies/ERF_GTestThrowOnAbort.H"

#ifdef ERF_USE_NETCDF
#include <netcdf.h>
#endif

using namespace amrex;
using namespace hoc_diag;

namespace {

constexpr double kPi = 3.14159265358979323846;

Geometry make_periodic_geom (int nx, int ny, int nz, double dx, double dy, double dz)
{
    Box dom(IntVect(0, 0, 0), IntVect(nx - 1, ny - 1, nz - 1));
    RealBox rb({0.0, 0.0, 0.0}, {nx * dx, ny * dy, nz * dz});
    Array<int, 3> is_per{1, 1, 0};
    return Geometry(dom, rb, CoordSys::cartesian, is_per);
}

// Construct MultiFabs split into multiple boxes so MPI-parallel (and z-split!) reductions are exercised.
void allocate_test_mfs (
    const Geometry& geom,
    int max_grid_size,
    int ncons,
    BoxArray& ba,
    DistributionMapping& dm,
    MultiFab& cons,
    MultiFab& xvel,
    MultiFab& yvel,
    MultiFab& zvel)
{
    ba.define(geom.Domain());
    ba.maxSize(max_grid_size);
    dm.define(ba);
    cons.define(ba, dm, ncons, 0);
    xvel.define(convert(ba, IntVect(1, 0, 0)), dm, 1, 0);
    yvel.define(convert(ba, IntVect(0, 1, 0)), dm, 1, 0);
    zvel.define(convert(ba, IntVect(0, 0, 1)), dm, 1, 0);
    cons.setVal(0.0);
    xvel.setVal(0.0);
    yvel.setVal(0.0);
    zvel.setVal(0.0);
}

// Compute rho * theta from exact pressure p and vapor mixing ratio qv matching ERF's getPgivenRTh
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real rhotheta_from_p_qv (double p_pa, double qv) noexcept
{
    const double gamma_val = static_cast<double>(Gamma);
    const double p0_val = static_cast<double>(p_0);
    const double rd_val = static_cast<double>(R_d);
    const double rth_moist = std::pow(p_pa / p0_val, 1.0 / gamma_val) * (p0_val / rd_val);
    return static_cast<Real>(rth_moist / (1.0 + static_cast<double>(RvoRd) * qv));
}

static void run_MMS_ConstantFieldsAndExactThermo ()
{
    const int nx = 8, ny = 8, nz = 8;
    const double dz = 50.0;
    Geometry geom = make_periodic_geom(nx, ny, nz, 100.0, 100.0, dz);
    auto mi = MoistureComponentIndices::from_moisture_model(MoistureType::Morrison_NoIce);

    BoxArray ba;
    DistributionMapping dm;
    MultiFab cons, xvel, yvel, zvel;
    allocate_test_mfs(geom, 4, NVAR_max, ba, dm, cons, xvel, yvel, zvel);

    const double theta0 = 300.0;
    const double p0_val = 90000.0;
    const double qv0 = 0.012;
    const double qc0 = 0.0008;
    const double qr0 = 0.0002;
    const Real rth0 = rhotheta_from_p_qv(p0_val, qv0);
    const double rho0 = static_cast<double>(rth0) / theta0;

    xvel.setVal(-8.5);
    yvel.setVal(2.5);
    zvel.setVal(0.0);

    for (MFIter mfi(cons); mfi.isValid(); ++mfi) {
        const Box& bx = mfi.validbox();
        auto c = cons.array(mfi);
        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            c(i, j, k, Rho_comp)      = static_cast<Real>(rho0);
            c(i, j, k, RhoTheta_comp) = rth0;
            c(i, j, k, mi.qv)         = static_cast<Real>(rho0 * qv0);
            c(i, j, k, mi.qc)         = static_cast<Real>(rho0 * qc0);
            c(i, j, k, mi.qr)         = static_cast<Real>(rho0 * qr0);
        });
    }
    Gpu::streamSynchronize();

    Vector<Real> zlevs;
    auto res = compute_hoc_snapshot(600.0, geom, zlevs, cons, xvel, yvel, zvel,
                                    nullptr, mi, true, false, 0, 0);
    auto chk = verify_hoc_consistency(res, 1e-10, 1e-12, true);
    ASSERT_TRUE(chk.all_passed) << (chk.failures.empty() ? "" : chk.failures[0]);

    const double exner_exact = std::pow(p0_val / static_cast<double>(p_0), static_cast<double>(RdoCp));
    const double thl_exact   = theta0 - (static_cast<double>(L_v) * qc0) / (static_cast<double>(Cp_d) * exner_exact);
    const double thv_exact   = theta0 * (1.0 + static_cast<double>(epsv) * qv0 - qc0 - qr0);

    for (int k = 0; k < nz; ++k) {
        EXPECT_NEAR(res.vars_zt.at("thetal_mean")[k], thl_exact, 1e-10);
        EXPECT_NEAR(res.vars_zt.at("thetav_mean")[k], thv_exact, 1e-10);
        EXPECT_NEAR(res.vars_zt.at("qt_mean")[k], qv0 + qc0, 1e-14);
        EXPECT_NEAR(res.vars_zt.at("qt_all_mean")[k], qv0 + qc0 + qr0, 1e-14);
        EXPECT_NEAR(res.vars_zt.at("cloud_frac")[k], 1.0, 1e-14);
        EXPECT_NEAR(res.vars_zt.at("wp2_zt")[k], 0.0, 1e-14);
        EXPECT_NEAR(res.vars_zt.at("thlp2")[k], 0.0, 1e-14);
        EXPECT_NEAR(res.vars_zt.at("wp3_zt")[k], 0.0, 1e-14);
    }
    EXPECT_NEAR(res.scalars.at("lwp"), rho0 * qc0 * nz * dz, 1e-12);
    EXPECT_NEAR(res.scalars.at("rwp"), rho0 * qr0 * nz * dz, 1e-12);
    EXPECT_NEAR(res.scalars.at("cloud_cover_total"), 1.0, 1e-14);
}
TEST(HOCDiagnostics, MMS_ConstantFieldsAndExactThermo) { run_MMS_ConstantFieldsAndExactThermo(); }

static void run_MMS_SingleFourierModeExactMomentsAndLinearBudgets ()
{
    const int nx = 32, ny = 8, nz = 10;
    const double dz = 40.0;
    Geometry geom = make_periodic_geom(nx, ny, nz, 100.0, 100.0, dz);
    auto mi = MoistureComponentIndices::from_moisture_model(MoistureType::Morrison_NoIce);

    BoxArray ba;
    DistributionMapping dm;
    MultiFab cons, xvel, yvel, zvel;
    allocate_test_mfs(geom, 8, NVAR_max, ba, dm, cons, xvel, yvel, zvel);

    const double kx = 2.0 * kPi / static_cast<double>(nx);
    const double Aw = 1.2, Au = -0.5, Ath = 0.6;
    const double S_u = 0.004, Gamma_th = 0.005;
    const double p0_val = 100000.0; // Exner = 1 identically
    const double qv0 = 0.0;
    const Real rth_fixed = rhotheta_from_p_qv(p0_val, qv0);

    // Note: cell-centered u_c(i) = 0.5*(u(i)+u(i+1)) damps cos(kx*x) by cos(kx/2);
    // divide face amplitude by cos(kx/2) so cell-center amplitude is exact!
    const double c_half = std::cos(0.5 * kx);

    for (MFIter mfi(xvel); mfi.isValid(); ++mfi) {
        const Box& bx = mfi.validbox();
        auto u = xvel.array(mfi);
        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            const double z = (k + 0.5) * dz;
            const double x_face = static_cast<double>(i) - 0.5;
            u(i, j, k) = static_cast<Real>((-10.0 + S_u * z) + (Au / c_half) * std::sin(kx * x_face));
        });
    }
    for (MFIter mfi(zvel); mfi.isValid(); ++mfi) {
        const Box& bx = mfi.validbox();
        auto w = zvel.array(mfi);
        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            w(i, j, k) = static_cast<Real>(Aw * std::sin(kx * static_cast<double>(i)));
        });
    }
    for (MFIter mfi(cons); mfi.isValid(); ++mfi) {
        const Box& bx = mfi.validbox();
        auto c = cons.array(mfi);
        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            const double z = (k + 0.5) * dz;
            const double th = (298.0 + Gamma_th * z) + Ath * std::sin(kx * static_cast<double>(i) + kPi / 3.0);
            c(i, j, k, RhoTheta_comp) = rth_fixed;
            c(i, j, k, Rho_comp)      = static_cast<Real>(static_cast<double>(rth_fixed) / th);
        });
    }
    Gpu::streamSynchronize();

    Vector<Real> zlevs;
    auto res = compute_hoc_snapshot(300.0, geom, zlevs, cons, xvel, yvel, zvel,
                                    nullptr, mi, false, false, 0, 0);
    auto chk = verify_hoc_consistency(res, 1e-10, 1e-12, true);
    ASSERT_TRUE(chk.all_passed) << (chk.failures.empty() ? "" : chk.failures[0]);

    const double exp_wp2  = 0.5 * Aw * Aw;
    const double exp_wp4  = 0.375 * std::pow(Aw, 4);
    const double exp_upwp = 0.5 * Au * Aw;
    const double exp_wthl = 0.5 * Aw * Ath * std::cos(kPi / 3.0);

    for (int k = 0; k < nz; ++k) {
        EXPECT_NEAR(res.vars_zt.at("wp2_zt")[k], exp_wp2, 1e-11);
        EXPECT_NEAR(res.vars_zt.at("wp3_zt")[k], 0.0, 1e-12);
        EXPECT_NEAR(res.vars_zt.at("wp4_zt")[k], exp_wp4, 1e-11);
        EXPECT_NEAR(res.vars_zt.at("Kurtw_zt")[k], 1.5, 1e-11);
        EXPECT_NEAR(res.vars_zt.at("corr_w_thl")[k], std::cos(kPi / 3.0), 1e-11);
        EXPECT_NEAR(res.vars_zt.at("upwp")[k], exp_upwp, 1e-11);
        EXPECT_NEAR(res.vars_zt.at("wpthlp")[k], exp_wthl, 1e-11);
        EXPECT_NEAR(res.vars_zt.at("shear_prod_tke")[k], -exp_upwp * S_u, 1e-10);
        EXPECT_NEAR(res.vars_zt.at("mean_grad_prod_thlp2")[k], -2.0 * exp_wthl * Gamma_th, 1e-10);
        EXPECT_NEAR(res.vars_zt.at("Kh_diag")[k], -exp_wthl / Gamma_th, 1e-9);
        EXPECT_NEAR(res.vars_zt.at("Km_diag")[k], -exp_upwp / S_u, 1e-9);
    }
    for (int k = 0; k <= nz; ++k) {
        EXPECT_NEAR(res.vars_zm.at("wp2_zm")[k], exp_wp2, 1e-11) << "k=" << k;
    }
}
TEST(HOCDiagnostics, MMS_SingleFourierModeExactMomentsAndLinearBudgets) { run_MMS_SingleFourierModeExactMomentsAndLinearBudgets(); }

static void run_MMS_BimodalTwoPlumeSkewnessADG1AndCatastrophicCancellation ()
{
    const int nx = 16, ny = 8, nz = 4;
    Geometry geom = make_periodic_geom(nx, ny, nz, 100.0, 100.0, 40.0);
    auto mi = MoistureComponentIndices::from_moisture_model(MoistureType::Morrison_NoIce);

    BoxArray ba;
    DistributionMapping dm;
    MultiFab cons, xvel, yvel, zvel;
    allocate_test_mfs(geom, 4, NVAR_max, ba, dm, cons, xvel, yvel, zvel);

    // Plume fraction a = 0.25 (i < 4): exact Sk = (1 - 2a)/sqrt(a(1-a)) = 0.5/sqrt(3/16)
    const double a = 0.25;
    const double dw = 2.0;
    const double dthl = 1.0e-4; // tiny 1e-4 K perturbation on 300 K -> tests catastrophic cancellation!
    const double w1 = (1.0 - a) * dw, w2 = -a * dw;
    const double thl1 = 300.0 + (1.0 - a) * dthl, thl2 = 300.0 - a * dthl;
    const double qc1 = 5.0e-4, qc2 = 0.0;
    const double qv1 = 0.014 - qc1, qv2 = 0.012;
    const double p0_val = 100000.0;

    for (MFIter mfi(zvel); mfi.isValid(); ++mfi) {
        const Box& bx = mfi.validbox();
        auto w = zvel.array(mfi);
        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            w(i, j, k) = static_cast<Real>((i < 4) ? w1 : w2);
        });
    }
    for (MFIter mfi(cons); mfi.isValid(); ++mfi) {
        const Box& bx = mfi.validbox();
        auto c = cons.array(mfi);
        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            const bool p1 = (i < 4);
            const double qc = p1 ? qc1 : qc2;
            const double qv = p1 ? qv1 : qv2;
            const double thl = p1 ? thl1 : thl2;
            const double th  = thl + (static_cast<double>(L_v) / static_cast<double>(Cp_d)) * qc;
            const Real rth   = rhotheta_from_p_qv(p0_val, qv);
            const double rho = static_cast<double>(rth) / th;
            c(i, j, k, Rho_comp)      = static_cast<Real>(rho);
            c(i, j, k, RhoTheta_comp) = rth;
            c(i, j, k, mi.qv)         = static_cast<Real>(rho * qv);
            c(i, j, k, mi.qc)         = static_cast<Real>(rho * qc);
            c(i, j, k, mi.nc)         = static_cast<Real>(p1 ? rho * 70.0e6 : 0.0);
        });
    }
    Gpu::streamSynchronize();

    Vector<Real> zlevs;
    auto res = compute_hoc_snapshot(900.0, geom, zlevs, cons, xvel, yvel, zvel,
                                    nullptr, mi, true, false, 0, 0,
                                    Real(1.0e-5), Real(1.0e-20));
    auto chk = verify_hoc_consistency(res, 1e-9, 1e-12, true);
    ASSERT_TRUE(chk.all_passed) << (chk.failures.empty() ? "" : chk.failures[0]);

    const double ab = a * (1.0 - a);
    const double sk_exact = (1.0 - 2.0 * a) / std::sqrt(ab);
    const double exact_thlp2 = ab * dthl * dthl;
    const double exact_thlp3 = ab * (1.0 - 2.0 * a) * dthl * dthl * dthl;

    for (int k = 0; k < nz; ++k) {
        EXPECT_NEAR(res.vars_zt.at("wp2_zt")[k], ab * dw * dw, 1e-12);
        EXPECT_NEAR(res.vars_zt.at("wp3_zt")[k], ab * (1.0 - 2.0 * a) * dw * dw * dw, 1e-12);
        EXPECT_NEAR(res.vars_zt.at("Skw_zt")[k], sk_exact, 1e-12);
        EXPECT_NEAR(res.vars_zt.at("Kurtw_zt")[k], sk_exact * sk_exact + 1.0, 1e-12);
        EXPECT_NEAR(res.vars_zt.at("adg1_mixt_frac")[k], a, 1e-12);
        EXPECT_NEAR(res.vars_zt.at("cloud_frac")[k], a, 1e-14);
        EXPECT_NEAR(res.vars_zt.at("core_frac")[k], a, 1e-14);
        EXPECT_NEAR(res.vars_zt.at("qc_incloud")[k], qc1, 1e-14);
        // Two-pass precision on 1e-4 K perturbation atop 300 K background!
        EXPECT_NEAR(res.vars_zt.at("thlp2")[k], exact_thlp2, 1e-6 * exact_thlp2);
        EXPECT_NEAR(res.vars_zt.at("thlp3")[k], exact_thlp3, 1e-5 * exact_thlp3);
    }
}
TEST(HOCDiagnostics, MMS_BimodalTwoPlumeSkewnessADG1AndCatastrophicCancellation) { run_MMS_BimodalTwoPlumeSkewnessADG1AndCatastrophicCancellation(); }

static void run_MMS_CoarseGrainingLawsAndNetCDFRestartAppend ()
{
    const int nx = 16, ny = 16, nz = 6;
    Geometry geom = make_periodic_geom(nx, ny, nz, 100.0, 100.0, 40.0);
    auto mi = MoistureComponentIndices::from_moisture_model(MoistureType::Morrison_NoIce);

    BoxArray ba;
    DistributionMapping dm;
    MultiFab cons, xvel, yvel, zvel;
    allocate_test_mfs(geom, 8, NVAR_max, ba, dm, cons, xvel, yvel, zvel);

    const double p0_val = 95000.0;
    for (MFIter mfi(xvel); mfi.isValid(); ++mfi) {
        const Box& bx = mfi.validbox();
        auto u = xvel.array(mfi);
        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            u(i, j, k) = static_cast<Real>(-4.0 + 0.8 * std::sin(2.0 * kPi * i / nx) * std::cos(2.0 * kPi * j / ny));
        });
    }
    for (MFIter mfi(zvel); mfi.isValid(); ++mfi) {
        const Box& bx = mfi.validbox();
        auto w = zvel.array(mfi);
        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            const bool plume = ((i % 4) == 0 && (j % 4) == 0);
            w(i, j, k) = static_cast<Real>(0.3 * std::sin(2.0 * kPi * i / nx) + (plume ? 1.5 : -0.1));
        });
    }
    for (MFIter mfi(cons); mfi.isValid(); ++mfi) {
        const Box& bx = mfi.validbox();
        auto c = cons.array(mfi);
        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            const bool plume = ((i % 4) == 0 && (j % 4) == 0);
            const double qv = 0.012 + 4.0e-4 * std::cos(2.0 * kPi * j / ny);
            const double qc = plume ? 4.0e-4 : 0.0;
            const double th = 299.0 + 0.004 * (k + 0.5) * 40.0 + (plume ? 0.6 : -0.05);
            const Real rth  = rhotheta_from_p_qv(p0_val, qv);
            const double rho = static_cast<double>(rth) / th;
            c(i, j, k, Rho_comp)      = static_cast<Real>(rho);
            c(i, j, k, RhoTheta_comp) = rth;
            c(i, j, k, mi.qv)         = static_cast<Real>(rho * qv);
            c(i, j, k, mi.qc)         = static_cast<Real>(rho * qc);
            c(i, j, k, mi.nc)         = static_cast<Real>(plume ? rho * 65.0e6 : 0.0);
        });
    }
    Gpu::streamSynchronize();

    Vector<Real> zlevs;
    auto dom_res = compute_hoc_snapshot(60.0, geom, zlevs, cons, xvel, yvel, zvel,
                                        nullptr, mi, true, false, 0, 0);
    auto blk4    = compute_hoc_snapshot(60.0, geom, zlevs, cons, xvel, yvel, zvel,
                                        nullptr, mi, true, false, 4, 4);
    auto blk8    = compute_hoc_snapshot(60.0, geom, zlevs, cons, xvel, yvel, zvel,
                                        nullptr, mi, true, false, 8, 8);

    ASSERT_TRUE(verify_hoc_consistency(dom_res, 1e-10, 1e-12, true).all_passed);
    ASSERT_TRUE(verify_hoc_consistency(blk4, 1e-10, 1e-12, true).all_passed);
    ASSERT_TRUE(verify_hoc_consistency(blk8, 1e-10, 1e-12, true).all_passed);
    ASSERT_TRUE(verify_coarse_decomposition(dom_res, blk4).all_passed);
    ASSERT_TRUE(verify_coarse_decomposition(dom_res, blk8).all_passed);

#ifdef ERF_USE_NETCDF
    const std::string nc_path = (std::filesystem::temp_directory_path()
                                 / ("erf_gtest_hoc_" + std::to_string(ParallelDescriptor::NProcs()) + ".nc")).string();
    std::vector<std::pair<std::string, HocSnapshotData>> coarse_pair{
        {"coarse_4x4", blk4}, {"coarse_8x8", blk8}
    };
    std::map<std::string, std::string> gattrs{{"test_suite", "ERF_GTestHOCDiagnostics"}};

    // Write t=60 (create), t=120, t=180, t=240 (append), then simulate restart from t=60
    // writing t=120 (must truncate stale t=180, t=240!) and then append t=180!
    write_hoc_netcdf(nc_path, dom_res, coarse_pair, /*create_new=*/true, false, 0.0, gattrs);

    for (double t_extra : {120.0, 180.0, 240.0}) {
        auto dom_next = dom_res;
        dom_next.time_s = t_extra;
        write_hoc_netcdf(nc_path, dom_next, coarse_pair, /*create_new=*/false, false, 0.0, gattrs);
    }

    auto dom_restart = dom_res;
    dom_restart.time_s = 120.0;
    write_hoc_netcdf(nc_path, dom_restart, coarse_pair, /*create_new=*/false, /*is_restart=*/true, 120.0, gattrs);

    auto dom_post = dom_res;
    dom_post.time_s = 180.0;
    write_hoc_netcdf(nc_path, dom_post, coarse_pair, /*create_new=*/false, false, 0.0, gattrs);

    ParallelDescriptor::Barrier();
    if (ParallelDescriptor::IOProcessor()) {
        int ncid = -1, dim_t = -1, v_t = -1, v_wpthlp = -1, grp4 = -1;
        ASSERT_EQ(nc_open(nc_path.c_str(), NC_NOWRITE, &ncid), NC_NOERR);
        ASSERT_EQ(nc_inq_dimid(ncid, "time", &dim_t), NC_NOERR);
        size_t nt = 0;
        ASSERT_EQ(nc_inq_dimlen(ncid, dim_t, &nt), NC_NOERR);
        EXPECT_EQ(nt, 3u); // restart truncated stale t=180,240 cleanly before appending new t=180!

        std::vector<double> times(nt);
        ASSERT_EQ(nc_inq_varid(ncid, "time", &v_t), NC_NOERR);
        ASSERT_EQ(nc_get_var_double(ncid, v_t, times.data()), NC_NOERR);
        EXPECT_NEAR(times[0], 60.0, 1e-12);
        EXPECT_NEAR(times[1], 120.0, 1e-12);
        EXPECT_NEAR(times[2], 180.0, 1e-12);

        ASSERT_EQ(nc_inq_varid(ncid, "wpthlp", &v_wpthlp), NC_NOERR);
        std::vector<double> rd_wpthlp(nz, 0.0);
        size_t start[2] = {0, 0}, count[2] = {1, static_cast<size_t>(nz)};
        ASSERT_EQ(nc_get_vara_double(ncid, v_wpthlp, start, count, rd_wpthlp.data()), NC_NOERR);
        for (int k = 0; k < nz; ++k) {
            EXPECT_NEAR(rd_wpthlp[k], dom_res.vars_zt.at("wpthlp")[k], 1e-14);
        }
        // Verify subgroup /coarse_4x4 exists and has wp2_zt
        ASSERT_EQ(nc_inq_ncid(ncid, "coarse_4x4", &grp4), NC_NOERR);
        int v_c_wp2 = -1;
        ASSERT_EQ(nc_inq_varid(grp4, "wp2_zt", &v_c_wp2), NC_NOERR);
        nc_close(ncid);
        std::remove(nc_path.c_str());
    }
    ParallelDescriptor::Barrier();
#endif
}
TEST(HOCDiagnostics, MMS_CoarseGrainingLawsAndNetCDFRestartAppend) { run_MMS_CoarseGrainingLawsAndNetCDFRestartAppend(); }

static void run_MMS_StaggeredVerticalModeDistinguishesZmFromZt ()
{
    // Vertical Nyquist mode w(i, j, k_f) = (-1)^k_f * Aw * sin(kx * i):
    // cell-centered w_c = 0.5*(w_k + w_{k+1}) == 0 identically (so wp2_zt == 0),
    // while native face-level w_f preserves exact wp2_zm == 0.5 * Aw^2 at every face k=0..nz,
    // including across z-split boxes and MPI ranks.
    const int nx = 16, ny = 8, nz = 10;
    const double dz = 25.0;
    Geometry geom = make_periodic_geom(nx, ny, nz, 100.0, 100.0, dz);
    auto mi = MoistureComponentIndices::from_moisture_model(MoistureType::None);

    BoxArray ba;
    DistributionMapping dm;
    MultiFab cons, xvel, yvel, zvel;
    allocate_test_mfs(geom, 6, NVAR_max, ba, dm, cons, xvel, yvel, zvel);

    const double kx = 2.0 * kPi / static_cast<double>(nx);
    const double Aw = 1.4;
    const Real rth = rhotheta_from_p_qv(100000.0, 0.0);

    for (MFIter mfi(cons); mfi.isValid(); ++mfi) {
        const Box& bx = mfi.validbox();
        auto c = cons.array(mfi);
        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            c(i, j, k, RhoTheta_comp) = rth;
            c(i, j, k, Rho_comp)      = static_cast<Real>(static_cast<double>(rth) / 300.0);
        });
    }
    for (MFIter mfi(zvel); mfi.isValid(); ++mfi) {
        const Box& bx = mfi.validbox();
        auto w = zvel.array(mfi);
        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            const double sgn = (k % 2 == 0) ? 1.0 : -1.0;
            w(i, j, k) = static_cast<Real>(sgn * Aw * std::sin(kx * static_cast<double>(i)));
        });
    }
    Gpu::streamSynchronize();

    Vector<Real> zlevs;
    auto res = compute_hoc_snapshot(10.0, geom, zlevs, cons, xvel, yvel, zvel,
                                    nullptr, mi, false, false, 0, 0);
    ASSERT_TRUE(verify_hoc_consistency(res, 1e-10, 1e-12, true).all_passed);

    for (int k = 0; k < nz; ++k) {
        EXPECT_NEAR(res.vars_zt.at("wp2_zt")[k], 0.0, 1e-14) << "k=" << k;
    }
    const double exp_wp2_zm = 0.5 * Aw * Aw;
    for (int k = 0; k <= nz; ++k) {
        EXPECT_NEAR(res.vars_zm.at("wp2_zm")[k], exp_wp2_zm, 1e-12) << "k=" << k;
        EXPECT_NEAR(res.vars_zm.at("w_mean_zm")[k], 0.0, 1e-14) << "k=" << k;
    }
}
TEST(HOCDiagnostics, MMS_StaggeredVerticalModeDistinguishesZmFromZt) { run_MMS_StaggeredVerticalModeDistinguishesZmFromZt(); }

static void run_ConsistencyCheck_DetectsCorruptedMoments ()
{
    const int nx = 16, ny = 8, nz = 4;
    Geometry geom = make_periodic_geom(nx, ny, nz, 100.0, 100.0, 40.0);
    auto mi = MoistureComponentIndices::from_moisture_model(MoistureType::Morrison_NoIce);

    BoxArray ba;
    DistributionMapping dm;
    MultiFab cons, xvel, yvel, zvel;
    allocate_test_mfs(geom, 8, NVAR_max, ba, dm, cons, xvel, yvel, zvel);

    const Real rth = rhotheta_from_p_qv(100000.0, 0.01);
    const double kx = 2.0 * kPi / static_cast<double>(nx);
    for (MFIter mfi(cons); mfi.isValid(); ++mfi) {
        const Box& bx = mfi.validbox();
        auto c = cons.array(mfi);
        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            const double th = 300.0 + 0.5 * std::sin(kx * i);
            const double rho = static_cast<double>(rth) / th;
            c(i, j, k, RhoTheta_comp) = rth;
            c(i, j, k, Rho_comp)      = static_cast<Real>(rho);
            c(i, j, k, mi.qv)         = static_cast<Real>(rho * 0.01);
            c(i, j, k, mi.qc)         = static_cast<Real>(rho * 0.001);
        });
    }
    for (MFIter mfi(zvel); mfi.isValid(); ++mfi) {
        const Box& bx = mfi.validbox();
        auto w = zvel.array(mfi);
        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            w(i, j, k) = static_cast<Real>(std::sin(kx * i));
        });
    }
    Gpu::streamSynchronize();

    Vector<Real> zlevs;
    auto base = compute_hoc_snapshot(0.0, geom, zlevs, cons, xvel, yvel, zvel,
                                     nullptr, mi, true, false, 0, 0);
    ASSERT_TRUE(verify_hoc_consistency(base, 1e-10, 1e-12, true).all_passed);

    // 1. Negative variance
    {
        auto bad = base;
        bad.vars_zt["wp2_zt"][0] = -1e-4;
        EXPECT_FALSE(verify_hoc_consistency(bad, 1e-10, 1e-12, false).all_passed);
    }
    // 2. TKE additive identity broken
    {
        auto bad = base;
        bad.vars_zt["tke_res"][0] += 0.1;
        EXPECT_FALSE(verify_hoc_consistency(bad, 1e-10, 1e-12, false).all_passed);
    }
    // 3. Cauchy-Schwarz violated
    {
        auto bad = base;
        bad.vars_zt["wpthlp"][0] = 10.0;
        EXPECT_FALSE(verify_hoc_consistency(bad, 1e-10, 1e-12, false).all_passed);
    }
    // 4. Pearson Kurt >= Sk^2 + 1 violated
    {
        auto bad = base;
        bad.vars_zt["Skw_zt"][0]   = 2.0;
        bad.vars_zt["Kurtw_zt"][0] = 3.0; // must be >= 5.0
        EXPECT_FALSE(verify_hoc_consistency(bad, 1e-10, 1e-12, false).all_passed);
    }
    // 5. Moisture linear identity broken
    {
        auto bad = base;
        bad.vars_zt["qt_mean"][0] += 0.002;
        EXPECT_FALSE(verify_hoc_consistency(bad, 1e-10, 1e-12, false).all_passed);
    }
}
TEST(HOCDiagnostics, ConsistencyCheck_DetectsCorruptedMoments) { run_ConsistencyCheck_DetectsCorruptedMoments(); }

static void run_MMS_SubregionEvalBoxAndBlockSGS ()
{
    // 24x24x8 fine domain; crop 4-cell margin on all horizontal sides -> eval_box = [4..19, 4..19, 0..7]
    // Poison exterior cells with 1e6 to guarantee zero leakage outside eval_box.
    const int nx = 24, ny = 24, nz = 8;
    const double dx = 50.0, dy = 50.0, dz = 40.0;
    Geometry geom = make_periodic_geom(nx, ny, nz, dx, dy, dz);
    auto mi = MoistureComponentIndices::from_moisture_model(MoistureType::SAM_NoIce);

    BoxArray ba;
    DistributionMapping dm;
    MultiFab cons, xvel, yvel, zvel;
    allocate_test_mfs(geom, 8, NVAR_max, ba, dm, cons, xvel, yvel, zvel);

    MultiFab tau13(convert(ba, IntVect(1, 0, 1)), dm, 1, 0);
    MultiFab tau23(convert(ba, IntVect(0, 1, 1)), dm, 1, 0);
    MultiFab tau33(ba, dm, 1, 0);
    MultiFab hfx3 (convert(ba, IntVect(0, 0, 1)), dm, 1, 0);
    MultiFab q1fx3(convert(ba, IntVect(0, 0, 1)), dm, 1, 0);
    MultiFab q2fx3(convert(ba, IntVect(0, 0, 1)), dm, 1, 0);
    MultiFab diss (ba, dm, 1, 0);

    const Box eval_box(IntVect(4, 4, 0), IntVect(19, 19, nz - 1));
    const double rho0 = 1.2;
    const double qv0 = 0.01;
    const double qc0 = 0.0005;
    const double p0_val = 100000.0; // Exner == 1.0 identically
    const Real rth_val = rhotheta_from_p_qv(p0_val, qv0);
    const double th0 = static_cast<double>(rth_val) / rho0;
    const double Aw = 0.3;
    const double Ath = 0.2;

    for (MFIter mfi(cons); mfi.isValid(); ++mfi) {
        const Box& bx = mfi.validbox();
        auto c = cons.array(mfi);
        auto d = diss.array(mfi);
        auto t33 = tau33.array(mfi);
        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            const bool inside = eval_box.contains(IntVect(i, j, k));
            if (!inside) {
                c(i, j, k, Rho_comp)      = static_cast<Real>(1.0);
                c(i, j, k, RhoTheta_comp) = static_cast<Real>(1.0e6);
                c(i, j, k, mi.qv)         = static_cast<Real>(1.0e4);
                d(i, j, k)                = static_cast<Real>(1.0e6);
                t33(i, j, k)              = static_cast<Real>(1.0e6);
            } else {
                const int bi = (i - 4) / 4;
                const int bj = (j - 4) / 4;
                const double sgn = (((i - 4) % 4) < 2) ? 1.0 : -1.0;
                const double th = th0 + sgn * Ath;
                const double rho_cell = static_cast<double>(rth_val) / th;
                c(i, j, k, Rho_comp)      = static_cast<Real>(rho_cell);
                c(i, j, k, RhoTheta_comp) = rth_val;
                c(i, j, k, mi.qv)         = static_cast<Real>(rho_cell * qv0);
                c(i, j, k, mi.qc)         = static_cast<Real>(rho_cell * qc0);
                c(i, j, k, RhoKE_comp)    = static_cast<Real>(rho_cell * (0.2 + 0.05 * bi + 0.02 * bj));
                d(i, j, k)                = static_cast<Real>(rho_cell * (1.0e-3 * (1 + bi + 2 * bj)));
                t33(i, j, k)              = static_cast<Real>(rho_cell * (0.015 * (bi - 1) - 0.005 * bj));
            }
        });
    }
    for (MFIter mfi(zvel); mfi.isValid(); ++mfi) {
        const Box& bx = mfi.validbox();
        auto w = zvel.array(mfi);
        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            if (i >= 4 && i <= 19 && j >= 4 && j <= 19) {
                const double sgn = (((i - 4) % 4) < 2) ? 1.0 : -1.0;
                w(i, j, k) = static_cast<Real>(sgn * Aw);
            } else {
                w(i, j, k) = static_cast<Real>(1.0e5);
            }
        });
    }
    for (MFIter mfi(tau13); mfi.isValid(); ++mfi) {
        const Box& bx = mfi.validbox();
        auto t13 = tau13.array(mfi);
        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            const int jj = std::min(std::max(j, 4), 19);
            const int bj = (jj - 4) / 4;
            t13(i, j, k) = static_cast<Real>(rho0 * (-0.01 * (1 + bj)));
        });
    }
    for (MFIter mfi(tau23); mfi.isValid(); ++mfi) {
        const Box& bx = mfi.validbox();
        auto t23 = tau23.array(mfi);
        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            const int ii = std::min(std::max(i, 4), 19);
            const int bi = (ii - 4) / 4;
            t23(i, j, k) = static_cast<Real>(rho0 * (0.02 * (1 + bi)));
        });
    }
    for (MFIter mfi(hfx3); mfi.isValid(); ++mfi) {
        const Box& bx = mfi.validbox();
        auto h = hfx3.array(mfi);
        auto q1 = q1fx3.array(mfi);
        auto q2 = q2fx3.array(mfi);
        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            if (i < 4 || i > 19 || j < 4 || j > 19) {
                h(i, j, k) = q1(i, j, k) = q2(i, j, k) = static_cast<Real>(1.0e6);
            } else {
                const int bi = (i - 4) / 4;
                const int bj = (j - 4) / 4;
                const double sgn = (((i - 4) % 4) < 2) ? 1.0 : -1.0;
                const double rho_cell = static_cast<double>(rth_val) / (th0 + sgn * Ath);
                h(i, j, k)  = static_cast<Real>(rho_cell * (0.01 * (1 + bi)));
                q1(i, j, k) = static_cast<Real>(rho_cell * (1.0e-5 * (1 + bj)));
                q2(i, j, k) = static_cast<Real>(rho_cell * (2.0e-6 * (1 + bi)));
            }
        });
    }
    Gpu::streamSynchronize();

    HocSgs3D sgs3d;
    sgs3d.tau13 = &tau13;
    sgs3d.tau23 = &tau23;
    sgs3d.tau33 = &tau33;
    sgs3d.hfx3  = &hfx3;
    sgs3d.q1fx3 = &q1fx3;
    sgs3d.q2fx3 = &q2fx3;
    sgs3d.diss  = &diss;

    Vector<Real> zlevs;
    auto res = compute_hoc_snapshot(120.0, geom, zlevs, cons, xvel, yvel, zvel,
                                    nullptr, mi, true, true, 4, 4,
                                    Real(1e-5), Real(1e-12), nullptr, eval_box, &sgs3d);

    ASSERT_EQ(res.nbx, 4);
    ASSERT_EQ(res.nby, 4);
    ASSERT_EQ(res.nx, 16);
    ASSERT_EQ(res.ny, 16);
    ASSERT_TRUE(verify_hoc_consistency(res).all_passed);

    for (int bi = 0; bi < 4; ++bi) {
        EXPECT_NEAR(res.x_blk[bi], (4.0 + (bi + 0.5) * 4.0) * dx, 1e-12);
        EXPECT_NEAR(res.y_blk[bi], (4.0 + (bi + 0.5) * 4.0) * dy, 1e-12);
    }

    const double lv_over_cp = static_cast<double>(L_v) / static_cast<double>(Cp_d);
    const double thv_fac = 1.0 + static_cast<double>(epsv) * qv0 - qc0;
    const double exp_wp2_res = Aw * Aw;
    const double exp_wpthl_res = Aw * Ath;
    const double exp_wpthv_res = Aw * Ath * thv_fac;

    for (int bi = 0; bi < 4; ++bi) {
        for (int bj = 0; bj < 4; ++bj) {
            for (int k = 0; k < nz; ++k) {
                const size_t idx = static_cast<size_t>(bi * 4 + bj) * static_cast<size_t>(nz) + static_cast<size_t>(k);
                const double exp_ksgs = 0.2 + 0.05 * bi + 0.02 * bj;
                const double exp_t33  = 0.015 * (bi - 1) - 0.005 * bj;
                const double exp_wp2_sgs = std::max(0.0, (2.0 / 3.0) * exp_ksgs + exp_t33);
                const double exp_hfx = 0.01 * (1 + bi);
                const double exp_q1  = 1.0e-5 * (1 + bj);
                const double exp_q2  = 2.0e-6 * (1 + bi);
                const double exp_wpthl_sgs = exp_hfx - lv_over_cp * exp_q2;
                const double exp_wpthv_sgs = thv_fac * exp_hfx
                                           + static_cast<double>(epsv) * th0 * exp_q1
                                           - th0 * exp_q2;

                EXPECT_NEAR(res.vars_zt.at("tke_sgs")[idx], exp_ksgs, 1e-12);
                EXPECT_NEAR(res.vars_zt.at("tke_diss_sgs")[idx], 1.0e-3 * (1 + bi + 2 * bj), 1e-12);
                EXPECT_NEAR(res.vars_zt.at("wp2_zt")[idx], exp_wp2_res, 1e-12);
                EXPECT_NEAR(res.vars_zt.at("wp2_sgs")[idx], exp_wp2_sgs, 1e-12);
                EXPECT_NEAR(res.vars_zt.at("wp2_tot")[idx], exp_wp2_res + exp_wp2_sgs, 1e-12);
                EXPECT_NEAR(res.vars_zt.at("upwp_sgs")[idx], -0.01 * (1 + bj), 1e-12);
                EXPECT_NEAR(res.vars_zt.at("vpwp_sgs")[idx],  0.02 * (1 + bi), 1e-12);
                EXPECT_NEAR(res.vars_zt.at("wpthlp_sgs")[idx], exp_wpthl_sgs, 1e-10);
                EXPECT_NEAR(res.vars_zt.at("wpthlp_tot")[idx], exp_wpthl_res + exp_wpthl_sgs, 1e-10);
                EXPECT_NEAR(res.vars_zt.at("wpqtp_sgs")[idx],  exp_q1 + exp_q2, 1e-14);
                EXPECT_NEAR(res.vars_zt.at("wpthvp")[idx],     exp_wpthv_res, 1e-10);
                EXPECT_NEAR(res.vars_zt.at("wpthvp_sgs")[idx], exp_wpthv_sgs, 1e-10);
                EXPECT_NEAR(res.vars_zt.at("wpthvp_tot")[idx], exp_wpthv_res + exp_wpthv_sgs, 1e-10);
            }
        }
    }
}
TEST(HOCDiagnostics, MMS_SubregionEvalBoxAndBlockSGS) { run_MMS_SubregionEvalBoxAndBlockSGS(); }

static void run_MMS_CoarseGrainFineToCoarseAndStretchedZ ()
{
    const int nx = 16, ny = 16, nz = 8;
    const IntVect rr(4, 4, 1);
    Geometry fine_geom = make_periodic_geom(nx, ny, nz, 50.0, 50.0, 40.0);
    auto mi = MoistureComponentIndices::from_moisture_model(MoistureType::SAM_NoIce);

    BoxArray fba;
    DistributionMapping fdm;
    MultiFab fcons, fxvel, fyvel, fzvel;
    allocate_test_mfs(fine_geom, 8, NVAR_max, fba, fdm, fcons, fxvel, fyvel, fzvel);

    MultiFab fhfx3 (convert(fba, IntVect(0, 0, 1)), fdm, 1, 0);
    MultiFab fq1fx3(convert(fba, IntVect(0, 0, 1)), fdm, 1, 0);
    MultiFab ftau13(convert(fba, IntVect(1, 0, 1)), fdm, 1, 0);
    MultiFab ftau23(convert(fba, IntVect(0, 1, 1)), fdm, 1, 0);
    MultiFab fznd  (convert(fba, IntVect(1, 1, 1)), fdm, 1, 0);

    // Stretched z_nd(k) = 20*k + 4*k^2
    for (MFIter mfi(fznd); mfi.isValid(); ++mfi) {
        auto z = fznd.array(mfi);
        ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            z(i, j, k) = static_cast<Real>(20.0 * k + 4.0 * k * k);
        });
    }

    const double kx = 2.0 * kPi / static_cast<double>(nx);
    for (MFIter mfi(fcons); mfi.isValid(); ++mfi) {
        auto c = fcons.array(mfi);
        ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            const int bi = i / 4;
            const int bj = j / 4;
            // Block mean + zero-mean intra-block perturbation (sin(pi*(i%4)/2)) -> exact block mean!
            const double intra = ((i % 4) < 2) ? 0.05 : -0.05;
            const double rho = 1.15 + 0.02 * bi + intra;
            c(i, j, k, Rho_comp)      = static_cast<Real>(rho);
            c(i, j, k, RhoTheta_comp) = static_cast<Real>(350.0 + 2.0 * bj + 5.0 * intra);
            c(i, j, k, mi.qv)         = static_cast<Real>(0.012 + 0.001 * bi);
            c(i, j, k, mi.qc)         = static_cast<Real>(0.0005 * bj);
        });
    }
    for (MFIter mfi(fxvel); mfi.isValid(); ++mfi) {
        auto u = fxvel.array(mfi);
        ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            const double pert = ((j % 4) < 2) ? 0.4 : -0.4;
            u(i, j, k) = static_cast<Real>(5.0 + 0.1 * k + pert);
        });
    }
    for (MFIter mfi(fhfx3); mfi.isValid(); ++mfi) {
        auto h = fhfx3.array(mfi);
        auto q = fq1fx3.array(mfi);
        ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            const int bi = i / 4;
            const int bj = j / 4;
            h(i, j, k) = static_cast<Real>(0.02 * (1 + bi) + 0.005 * std::sin(kx * i));
            q(i, j, k) = static_cast<Real>(1.0e-4 * (1 + bj));
        });
    }
    ftau13.setVal(Real(-0.08));
    ftau23.setVal(Real(0.03));
    Gpu::streamSynchronize();

    const Box crse_box(IntVect(0, 0, 0), IntVect(3, 3, nz - 1));
    auto cg = coarsen_les_state_to_crse_box(
        crse_box, rr, fine_geom, fcons, fxvel, fyvel, fzvel,
        &fhfx3, &fq1fx3, &ftau13, &ftau23,
        nullptr, &fznd, nullptr, false);

    // Check exact conservative block means, face velocity average, stretched z, and ground fluxes on every rank
    auto copy_fab_to_host = [] (const FArrayBox& src) {
        FArrayBox hfab(src.box(), src.nComp(), The_Pinned_Arena());
        Gpu::dtoh_memcpy_async(hfab.dataPtr(), src.dataPtr(), src.nBytes());
        Gpu::streamSynchronize();
        return hfab;
    };
    double max_rho_err = 0.0, max_rth_err = 0.0, max_u_err = 0.0, max_z_err = 0.0, max_qfx_err = 0.0;
    for (MFIter mfi(cg.cons); mfi.isValid(); ++mfi) {
        const Box& bx = mfi.validbox();
        const FArrayBox hc   = copy_fab_to_host(cg.cons[mfi]);
        const FArrayBox hu   = copy_fab_to_host(cg.xvel[mfi]);
        const FArrayBox hz   = copy_fab_to_host(cg.z_phys_nd[mfi]);
        const FArrayBox hq   = copy_fab_to_host(cg.q1fx3[mfi]);
        const FArrayBox ht13 = copy_fab_to_host(cg.tau13[mfi]);
        const auto c = hc.const_array();
        const auto u = hu.const_array();
        const auto z = hz.const_array();
        const auto q = hq.const_array();
        const auto t13 = ht13.const_array();
        const auto lo = lbound(bx), hi = ubound(bx);
        for (int k = lo.z; k <= hi.z; ++k) {
            for (int j = lo.y; j <= hi.y; ++j) {
                for (int i = lo.x; i <= hi.x; ++i) {
                    max_rho_err = std::max(max_rho_err, std::abs(static_cast<double>(c(i, j, k, Rho_comp)) - (1.15 + 0.02 * i)));
                    max_rth_err = std::max(max_rth_err, std::abs(static_cast<double>(c(i, j, k, RhoTheta_comp)) - (350.0 + 2.0 * j)));
                    max_u_err   = std::max(max_u_err,   std::abs(static_cast<double>(u(i, j, k)) - (5.0 + 0.1 * k)));
                    max_z_err   = std::max(max_z_err,   std::abs(static_cast<double>(z(i, j, k)) - (20.0 * k + 4.0 * k * k)));
                    if (k == 0) {
                        max_qfx_err = std::max(max_qfx_err, std::abs(static_cast<double>(q(i, j, 0)) - 1.0e-4 * (1 + j)));
                        EXPECT_NEAR(static_cast<double>(t13(i, j, 0)), -0.08, 1e-12);
                    }
                }
            }
        }
    }
    ParallelAllReduce::Max<double>(max_rho_err, ParallelDescriptor::Communicator());
    ParallelAllReduce::Max<double>(max_rth_err, ParallelDescriptor::Communicator());
    ParallelAllReduce::Max<double>(max_u_err,   ParallelDescriptor::Communicator());
    ParallelAllReduce::Max<double>(max_z_err,   ParallelDescriptor::Communicator());
    ParallelAllReduce::Max<double>(max_qfx_err, ParallelDescriptor::Communicator());

    EXPECT_LT(max_rho_err, 1e-12);
    EXPECT_LT(max_rth_err, 1e-11);
    EXPECT_LT(max_u_err,   1e-12);
    EXPECT_LT(max_z_err,   1e-12);
    EXPECT_LT(max_qfx_err, 1e-14);
}
TEST(HOCDiagnostics, MMS_CoarseGrainFineToCoarseAndStretchedZ) { run_MMS_CoarseGrainFineToCoarseAndStretchedZ(); }

static void run_MMS_ShocAprioriDiagnosticAndNetCDFGroups ()
{
    const int nx = 16, ny = 16, nz = 12;
    const IntVect rr(4, 4, 1);
    const double dz = 100.0;
    Geometry fine_geom = make_periodic_geom(nx, ny, nz, 100.0, 100.0, dz);
    auto mi = MoistureComponentIndices::from_moisture_model(MoistureType::SAM_NoIce);

    BoxArray fba;
    DistributionMapping fdm;
    MultiFab fcons, fxvel, fyvel, fzvel;
    allocate_test_mfs(fine_geom, 8, NVAR_max, fba, fdm, fcons, fxvel, fyvel, fzvel);

    MultiFab fhfx3 (convert(fba, IntVect(0, 0, 1)), fdm, 1, 0);
    MultiFab fq1fx3(convert(fba, IntVect(0, 0, 1)), fdm, 1, 0);
    MultiFab ftau13(convert(fba, IntVect(1, 0, 1)), fdm, 1, 0);
    MultiFab ftau23(convert(fba, IntVect(0, 1, 1)), fdm, 1, 0);

    const double kx = 2.0 * kPi / static_cast<double>(nx);
    for (MFIter mfi(fcons); mfi.isValid(); ++mfi) {
        auto c = fcons.array(mfi);
        ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            const double z = (k + 0.5) * dz;
            const double p = 101325.0 * std::exp(-z / 8500.0);
            const double th = 299.0 + 0.004 * z + 0.15 * std::sin(kx * i);
            const double qv = 0.015 * std::exp(-z / 2500.0);
            const Real rth = rhotheta_from_p_qv(p, qv);
            const double rho = static_cast<double>(rth) / th;
            c(i, j, k, Rho_comp)      = static_cast<Real>(rho);
            c(i, j, k, RhoTheta_comp) = rth;
            c(i, j, k, mi.qv)         = static_cast<Real>(rho * qv);
            c(i, j, k, mi.qc)         = static_cast<Real>(0.0);
            c(i, j, k, RhoKE_comp)    = static_cast<Real>(rho * 0.4);
        });
    }
    for (MFIter mfi(fxvel); mfi.isValid(); ++mfi) {
        auto u = fxvel.array(mfi);
        ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            u(i, j, k) = static_cast<Real>(-6.0 + 0.003 * (k + 0.5) * dz);
        });
    }
    for (MFIter mfi(fzvel); mfi.isValid(); ++mfi) {
        auto w = fzvel.array(mfi);
        ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            const double amp = (k == 0 || k == nz) ? 0.0 : 0.4;
            w(i, j, k) = static_cast<Real>(amp * std::sin(kx * i));
        });
    }
    fhfx3.setVal(Real(0.012));  // upward surface sensible heat flux
    fq1fx3.setVal(Real(6.0e-5));
    ftau13.setVal(Real(-0.08));
    ftau23.setVal(Real(0.0));
    Gpu::streamSynchronize();

    Vector<Real> zlevs;
    auto les_dom = compute_hoc_snapshot(60.0, fine_geom, zlevs, fcons, fxvel, fyvel, fzvel,
                                        nullptr, mi, true, true, 0, 0);
    auto les_blk = compute_hoc_snapshot(60.0, fine_geom, zlevs, fcons, fxvel, fyvel, fzvel,
                                        nullptr, mi, true, true, 4, 4);

    const Box crse_box(IntVect(0, 0, 0), IntVect(3, 3, nz - 1));
    auto cg = coarsen_les_state_to_crse_box(
        crse_box, rr, fine_geom, fcons, fxvel, fyvel, fzvel,
        &fhfx3, &fq1fx3, &ftau13, &ftau23,
        nullptr, nullptr, &les_blk, true);

    // Snapshot checksum of cg.cons before SHOC diagnostic call to verify non-mutation!
    MultiFab cons_before(cg.ba, cg.dm, cg.cons.nComp(), 0);
    MultiFab::Copy(cons_before, cg.cons, 0, 0, cg.cons.nComp(), 0);

    ShocDriver shoc_diag(0, mi);
    shoc_diag.evaluate_diagnostic(
        cg.cons, cg.xvel, cg.yvel, cg.zvel,
        &cg.tau13, &cg.tau23, &cg.hfx3, &cg.q1fx3,
        &cg.wthv_seed, cg.z_phys_nd, cg.crse_geom, 4.0, true);

    // Verify bit-for-bit non-mutation of cg.cons!
    MultiFab::Subtract(cons_before, cg.cons, 0, 0, cg.cons.nComp(), 0);
    for (int c = 0; c < cons_before.nComp(); ++c) {
        EXPECT_EQ(cons_before.norm0(c), Real(0.0)) << "cons component " << c << " was mutated!";
    }

    auto shoc_apriori = extract_shoc_column_data(
        60.0, crse_box, cg.crse_geom, zlevs,
        cg.cons, cg.xvel, cg.yvel, cg.zvel,
        shoc_diag, mi, true, 4, 4, 0, /*include_tendencies=*/true);

    ASSERT_EQ(shoc_apriori.nbx, 4);
    ASSERT_EQ(shoc_apriori.nby, 4);
    ASSERT_EQ(shoc_apriori.nz, nz);
    ASSERT_TRUE(shoc_apriori.vars_zt.count("theta_tend") == 1u);

    double max_wsec = 0.0, max_diss = 0.0, max_pblh = 0.0;
    for (double v : shoc_apriori.vars_zt.at("w_sec")) {
        EXPECT_TRUE(std::isfinite(v));
        EXPECT_GE(v, 0.0);
        max_wsec = std::max(max_wsec, v);
    }
    for (double v : shoc_apriori.vars_zt.at("thl_sec")) { EXPECT_GE(v, 0.0); }
    for (double v : shoc_apriori.vars_zt.at("qw_sec"))  { EXPECT_GE(v, 0.0); }
    for (double v : shoc_apriori.vars_zt.at("diss_tke")) {
        EXPECT_GE(v, 0.0);
        max_diss = std::max(max_diss, v);
    }
    for (double v : shoc_apriori.vars_zt.at("shoc_cldfrac")) {
        EXPECT_GE(v, 0.0);
        EXPECT_LE(v, 1.0);
    }
    for (double v : shoc_apriori.vars_2d.at("pblh")) { max_pblh = std::max(max_pblh, v); }
    EXPECT_GT(max_wsec, 0.0);
    EXPECT_GT(max_diss, 0.0);
    EXPECT_GT(max_pblh, 0.0);

#ifdef ERF_USE_NETCDF
    const std::string nc_path = (std::filesystem::temp_directory_path()
                                 / ("erf_gtest_nested_shoc_" + std::to_string(ParallelDescriptor::NProcs()) + ".nc")).string();
    std::vector<std::pair<std::string, HocSnapshotData>> coarse_pair{{"les_coarse_4x4", les_blk}};
    auto shoc_lev0 = shoc_apriori;
    shoc_lev0.include_tendencies = false;
    shoc_lev0.vars_zt.erase("theta_tend");
    shoc_lev0.vars_zt.erase("qv_tend");
    shoc_lev0.vars_zt.erase("qc_tend");
    shoc_lev0.vars_zt.erase("tke_tend");
    shoc_lev0.vars_zt.erase("u_tend");
    shoc_lev0.vars_zt.erase("v_tend");
    std::vector<std::pair<std::string, HocShocColumnData>> shoc_groups{
        {"shoc_lev0", shoc_lev0},
        {"shoc_apriori", shoc_apriori}
    };
    std::map<std::string, std::string> gattrs{{"test_suite", "nested_shoc"}};

    // Create t=60, append t=120, 180, 240, restart at t=120 (truncates 180,240), append t=180
    write_hoc_netcdf(nc_path, les_dom, coarse_pair, true, false, 0.0, gattrs, shoc_groups, &les_dom);
    for (double t_next : {120.0, 180.0, 240.0}) {
        auto d = les_dom; d.time_s = t_next;
        write_hoc_netcdf(nc_path, d, coarse_pair, false, false, 0.0, gattrs, shoc_groups, &d);
    }
    {
        auto d = les_dom; d.time_s = 120.0;
        write_hoc_netcdf(nc_path, d, coarse_pair, false, true, 120.0, gattrs, shoc_groups, &d);
    }
    {
        auto d = les_dom; d.time_s = 180.0;
        write_hoc_netcdf(nc_path, d, coarse_pair, false, false, 0.0, gattrs, shoc_groups, &d);
    }

    ParallelDescriptor::Barrier();
    if (ParallelDescriptor::IOProcessor()) {
        int ncid = -1, dtid = -1;
        ASSERT_EQ(nc_open(nc_path.c_str(), NC_NOWRITE, &ncid), NC_NOERR);
        ASSERT_EQ(nc_inq_dimid(ncid, "time", &dtid), NC_NOERR);
        size_t nt = 0;
        ASSERT_EQ(nc_inq_dimlen(ncid, dtid, &nt), NC_NOERR);
        EXPECT_EQ(nt, 3u);

        for (const char* gname : {"les_coarse_4x4", "shoc_lev0", "shoc_apriori", "shoc_lev0_resolved"}) {
            int gid = -1;
            ASSERT_EQ(nc_inq_ncid(ncid, gname, &gid), NC_NOERR) << "Missing group " << gname;
        }
        int g_ap = -1, v_ws = -1, v_tht = -1, v_pblh = -1;
        ASSERT_EQ(nc_inq_ncid(ncid, "shoc_apriori", &g_ap), NC_NOERR);
        ASSERT_EQ(nc_inq_varid(g_ap, "w_sec", &v_ws), NC_NOERR);
        ASSERT_EQ(nc_inq_varid(g_ap, "theta_tend", &v_tht), NC_NOERR);
        ASSERT_EQ(nc_inq_varid(g_ap, "pblh", &v_pblh), NC_NOERR);

        std::vector<double> rd_ws(static_cast<size_t>(4 * 4 * nz), 0.0);
        size_t st[4] = {2, 0, 0, 0}, ct[4] = {1, 4, 4, static_cast<size_t>(nz)};
        ASSERT_EQ(nc_get_vara_double(g_ap, v_ws, st, ct, rd_ws.data()), NC_NOERR);
        for (size_t i = 0; i < rd_ws.size(); ++i) {
            EXPECT_NEAR(rd_ws[i], shoc_apriori.vars_zt.at("w_sec")[i], 1e-14);
        }
        nc_close(ncid);
        std::remove(nc_path.c_str());
    }
    ParallelDescriptor::Barrier();

    // B7, B8, B9 regressions:
    // 1) Off-cadence checkpoint reconciliation: existing times [0, 60, 120, 180], restart at t=90,
    //    first new sample at t=150 -> stale 120 and 180 MUST be purged, leaving [0, 60, 150].
    // 2) Schema/setting mismatch (changed qc_threshold) and shifted same-size footprint (crse_ilo/x_blk)
    //    MUST fail closed via Abort and leave the existing file untouched.
    // 3) HocShocCarried checkpoint write/read round-trip restores carried state cleanly.
    const std::string nc_b78 = (std::filesystem::temp_directory_path()
                                / ("erf_gtest_hoc_b78_" + std::to_string(ParallelDescriptor::NProcs()) + ".nc")).string();
    if (ParallelDescriptor::IOProcessor()) { std::remove(nc_b78.c_str()); }
    ParallelDescriptor::Barrier();

    std::map<std::string, std::string> gattrs_v1{
        {"nx", std::to_string(les_dom.nx)},
        {"qc_threshold_kg_kg", "1e-05"}
    };
    {
        auto d0 = les_dom; d0.time_s = 0.0;
        write_hoc_netcdf(nc_b78, d0, coarse_pair, true, false, 0.0, gattrs_v1, shoc_groups, &d0);
        for (double t_next : {60.0, 120.0, 180.0}) {
            auto d = les_dom; d.time_s = t_next;
            write_hoc_netcdf(nc_b78, d, coarse_pair, false, false, 0.0, gattrs_v1, shoc_groups, &d);
        }
    }
    reconcile_hoc_netcdf_on_restart(nc_b78, 90.0);
    ParallelDescriptor::Barrier();
    if (ParallelDescriptor::IOProcessor()) {
        int ncid = -1, dtid = -1, vt = -1;
        ASSERT_EQ(nc_open(nc_b78.c_str(), NC_NOWRITE, &ncid), NC_NOERR);
        ASSERT_EQ(nc_inq_dimid(ncid, "time", &dtid), NC_NOERR);
        size_t nt = 0;
        ASSERT_EQ(nc_inq_dimlen(ncid, dtid, &nt), NC_NOERR);
        EXPECT_EQ(nt, 2u);
        ASSERT_EQ(nc_inq_varid(ncid, "time", &vt), NC_NOERR);
        std::vector<double> ts(nt, -1.0);
        ASSERT_EQ(nc_get_var_double(ncid, vt, ts.data()), NC_NOERR);
        EXPECT_DOUBLE_EQ(ts[0], 0.0);
        EXPECT_DOUBLE_EQ(ts[1], 60.0);
        nc_close(ncid);
    }
    ParallelDescriptor::Barrier();

    {
        auto d150 = les_dom; d150.time_s = 150.0;
        write_hoc_netcdf(nc_b78, d150, coarse_pair, false, true, 90.0, gattrs_v1, shoc_groups, &d150);
    }
    ParallelDescriptor::Barrier();
    if (ParallelDescriptor::IOProcessor()) {
        auto gattrs_bad = gattrs_v1;
        gattrs_bad["qc_threshold_kg_kg"] = "5e-05";
        auto d210 = les_dom; d210.time_s = 210.0;
        {
            const std::string msg = erf_gtest::abort_message([&] {
                write_hoc_netcdf(nc_b78, d210, coarse_pair, false, false, 0.0, gattrs_bad, shoc_groups, &d210);
            });
            EXPECT_NE(msg.find("qc_threshold_kg_kg"), std::string::npos);
        }

        auto shoc_groups_shifted = shoc_groups;
        shoc_groups_shifted[0].second.crse_ilo += 1;
        for (double& x : shoc_groups_shifted[0].second.x_blk) { x += 100.0; }
        {
            const std::string msg = erf_gtest::abort_message([&] {
                write_hoc_netcdf(nc_b78, d210, coarse_pair, false, false, 0.0, gattrs_v1, shoc_groups_shifted, &d210);
            });
            EXPECT_NE(msg.find("crse_ilo"), std::string::npos);
        }

        // B7 regression: validate_hoc_netcdf_preflight must reject extra groups and
        // non-numeric global attribute mismatches (e.g., shoc_apriori_tke_source)
        {
            HocPreflightSpec bad_extra_grp;
            bad_extra_grp.zt = les_dom.zt;
            bad_extra_grp.zm = les_dom.zm;
            bad_extra_grp.global_attrs = gattrs_v1;
            // Omit shoc_apriori from expected groups so nc_b78 has an extra group
            bad_extra_grp.coarse_groups.push_back({"les_coarse_4x4", coarse_pair[0].second.x_blk, coarse_pair[0].second.y_blk});
            bad_extra_grp.shoc_groups.push_back({"shoc_lev0", shoc_lev0.crse_ilo, shoc_lev0.crse_jlo,
                                                 shoc_lev0.ref_ratio_x, shoc_lev0.ref_ratio_y,
                                                 shoc_lev0.margin_crse, -1, 0.0, 0.0, true,
                                                 shoc_lev0.x_blk, shoc_lev0.y_blk});
            bad_extra_grp.has_crse_resolved = true;
            const std::string msg = erf_gtest::abort_message([&]() {
                validate_hoc_netcdf_preflight(nc_b78, bad_extra_grp);
            });
            EXPECT_NE(msg.find("extra group"), std::string::npos);
        }

        int ncid = -1, dtid = -1, vt = -1;
        ASSERT_EQ(nc_open(nc_b78.c_str(), NC_NOWRITE, &ncid), NC_NOERR);
        ASSERT_EQ(nc_inq_dimid(ncid, "time", &dtid), NC_NOERR);
        size_t nt = 0;
        ASSERT_EQ(nc_inq_dimlen(ncid, dtid, &nt), NC_NOERR);
        EXPECT_EQ(nt, 3u);
        ASSERT_EQ(nc_inq_varid(ncid, "time", &vt), NC_NOERR);
        std::vector<double> ts(nt, -1.0);
        ASSERT_EQ(nc_get_var_double(ncid, vt, ts.data()), NC_NOERR);
        EXPECT_DOUBLE_EQ(ts[0], 0.0);
        EXPECT_DOUBLE_EQ(ts[1], 60.0);
        EXPECT_DOUBLE_EQ(ts[2], 150.0);
        nc_close(ncid);
        std::remove(nc_b78.c_str());
    }
    ParallelDescriptor::Barrier();

    {
        const std::string chk_prefix = (std::filesystem::temp_directory_path()
                                        / ("erf_gtest_hoc_shoc_carried_" + std::to_string(ParallelDescriptor::NProcs()))).string();
        shoc_diag.evaluate_diagnostic(
            cg.cons, cg.xvel, cg.yvel, cg.zvel,
            nullptr, nullptr, &cg.hfx3, &cg.q1fx3, nullptr,
            cg.z_phys_nd, cg.crse_geom, 10.0, /*use_external_wthv_seed=*/false);
        EXPECT_TRUE(shoc_diag.has_carried_state());
        shoc_diag.write_carried_state_checkpoint(chk_prefix);
        ParallelDescriptor::Barrier();

        ShocDriver shoc_restored(0, mi);
        EXPECT_FALSE(shoc_restored.has_carried_state());
        EXPECT_TRUE(shoc_restored.read_carried_state_checkpoint(chk_prefix));
        EXPECT_TRUE(shoc_restored.has_carried_state());

        // B3 regression: zero out input cg.cons(RhoKE_comp) on step 2 to prove shoc_carried
        // seeds col.tke from Carried_tke (not from input LES tke_sgs) and persists across restart.
        cg.cons.setVal(Real(0.0), RhoKE_comp, 1);

        shoc_diag.evaluate_diagnostic(
            cg.cons, cg.xvel, cg.yvel, cg.zvel,
            nullptr, nullptr, &cg.hfx3, &cg.q1fx3, nullptr,
            cg.z_phys_nd, cg.crse_geom, 10.0, /*use_external_wthv_seed=*/false);
        shoc_restored.evaluate_diagnostic(
            cg.cons, cg.xvel, cg.yvel, cg.zvel,
            nullptr, nullptr, &cg.hfx3, &cg.q1fx3, nullptr,
            cg.z_phys_nd, cg.crse_geom, 10.0, /*use_external_wthv_seed=*/false);
        MultiFab diff_wsec(cg.ba, cg.dm, 1, 0);
        MultiFab::Copy(diff_wsec, shoc_diag.w_sec_diagnostics(), 0, 0, 1, 0);
        MultiFab::Subtract(diff_wsec, shoc_restored.w_sec_diagnostics(), 0, 0, 1, 0);
        EXPECT_DOUBLE_EQ(diff_wsec.norm0(), Real(0.0));
        EXPECT_GT(shoc_restored.shoc_tke_diagnostics().max(0), Real(1.0e-2));

        ParallelDescriptor::Barrier();
        if (ParallelDescriptor::IOProcessor()) {
            std::remove((chk_prefix + "_H").c_str());
            for (int r = 0; r < ParallelDescriptor::NProcs(); ++r) {
                char buf[32];
                std::snprintf(buf, sizeof(buf), "_D_%05d", r);
                std::remove((chk_prefix + buf).c_str());
            }
        }
    }
    ParallelDescriptor::Barrier();
#endif
}
TEST(HOCDiagnostics, MMS_ShocAprioriDiagnosticAndNetCDFGroups) { run_MMS_ShocAprioriDiagnosticAndNetCDFGroups(); }

static void run_B2_B4_P2_IceFluxNaNAndUnitInvariantConsistency ()
{
    const int nx = 16, ny = 16, nz = 4;
    const Real dx = Real(100.0), dy = Real(100.0), dz = Real(50.0);
    Geometry geom = make_periodic_geom(nx, ny, nz, dx, dy, dz);

    MoistureComponentIndices mi;
    mi.qv = RhoQ1_comp;
    mi.qc = RhoQ2_comp;
    mi.qi = RhoQ3_comp;
    mi.qr = RhoQ4_comp;

    BoxArray ba;
    DistributionMapping dm;
    MultiFab cons, xvel, yvel, zvel;
    allocate_test_mfs(geom, 8, NVAR_max, ba, dm, cons, xvel, yvel, zvel);

    const double rho0 = 1.2;
    const double qv0 = 0.008;
    const double qc0 = 0.0004;
    const double qi0 = 0.0003;
    const double p0_val = 100000.0;
    const Real rth_val = rhotheta_from_p_qv(p0_val, qv0);
    const double Aw = 0.5;
    const double Aqi = 0.0001;
    const double Aqc = 0.00005;

    for (MFIter mfi(cons); mfi.isValid(); ++mfi) {
        const Box& bx = mfi.validbox();
        auto c = cons.array(mfi);
        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            const double sgn = (i % 2 == 0) ? 1.0 : -1.0;
            c(i, j, k, Rho_comp)      = static_cast<Real>(rho0);
            c(i, j, k, RhoTheta_comp) = rth_val;
            c(i, j, k, mi.qv)         = static_cast<Real>(rho0 * qv0);
            c(i, j, k, mi.qc)         = static_cast<Real>(rho0 * (qc0 + sgn * Aqc));
            c(i, j, k, mi.qi)         = static_cast<Real>(rho0 * (qi0 + sgn * Aqi));
            c(i, j, k, mi.qr)         = static_cast<Real>(0.0);
        });
    }
    for (MFIter mfi(zvel); mfi.isValid(); ++mfi) {
        const Box& bx = mfi.validbox();
        auto w = zvel.array(mfi);
        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            const double sgn = (i % 2 == 0) ? 1.0 : -1.0;
            w(i, j, k) = static_cast<Real>(sgn * Aw);
        });
    }
    Gpu::streamSynchronize();

    // B2: Ice-bearing snapshot must pass verify_hoc_consistency including uniform-p thetal flux
    Vector<Real> zlevs;
    auto dom = compute_hoc_snapshot(60.0, geom, zlevs, cons, xvel, yvel, zvel,
                                    nullptr, mi, true, false, 0, 0);
    auto blk = compute_hoc_snapshot(60.0, geom, zlevs, cons, xvel, yvel, zvel,
                                    nullptr, mi, true, false, 4, 4);
    for (int k = 0; k < nz; ++k) {
        EXPECT_NEAR(dom.vars_zt.at("qi_mean")[k], qi0, 1e-14);
        EXPECT_NEAR(dom.vars_zt.at("wpqip")[k], Aw * Aqi, 1e-14);
        EXPECT_NEAR(dom.vars_zt.at("wpqtp")[k], Aw * (Aqc + Aqi), 1e-14);
    }
    EXPECT_TRUE(verify_hoc_consistency(dom, 1e-10, 1e-12, true).all_passed);
    EXPECT_TRUE(verify_coarse_decomposition(dom, blk).all_passed);

    // B4: NaN in verify_hoc_consistency and verify_coarse_decomposition must fail
    {
        auto bad_nan = dom;
        bad_nan.vars_zt.at("wp2_zt")[0] = std::numeric_limits<double>::quiet_NaN();
        EXPECT_FALSE(verify_hoc_consistency(bad_nan).all_passed);

        auto bad_blk = blk;
        bad_blk.vars_zt.at("up2")[0] = std::numeric_limits<double>::quiet_NaN();
        EXPECT_FALSE(verify_coarse_decomposition(dom, bad_blk).all_passed);
    }

    // P2-5: Zero-variance Cauchy-Schwarz violation and mixed-unit indefinite 3x3 matrix must fail
    {
        auto bad_cs = dom;
        bad_cs.vars_zt.at("qcp2")[0] = 0.0;
        bad_cs.vars_zt.at("wpqcp")[0] = 10.0;
        EXPECT_FALSE(verify_hoc_consistency(bad_cs).all_passed);

        auto bad_psd = dom;
        bad_psd.vars_zt.at("wp2_zt")[0]  = 1.0;
        bad_psd.vars_zt.at("thlp2")[0]   = 1.0;
        bad_psd.vars_zt.at("qtp2")[0]    = 1.0e-10;
        bad_psd.vars_zt.at("wpthlp")[0]  = 0.0;
        bad_psd.vars_zt.at("wpqtp")[0]   = 0.9e-5;
        bad_psd.vars_zt.at("thlpqtp")[0] = 0.9e-5;
        bad_psd.vars_zt.at("tke_res")[0] = 0.5 * (bad_psd.vars_zt.at("up2")[0] + bad_psd.vars_zt.at("vp2")[0] + 1.0);
        bad_psd.vars_zt.at("tke_tot")[0] = bad_psd.vars_zt.at("tke_res")[0] + bad_psd.vars_zt.at("tke_sgs")[0];
        bad_psd.vars_zt.at("wp2_tot")[0] = 1.0 + bad_psd.vars_zt.at("wp2_sgs")[0];
        EXPECT_FALSE(verify_hoc_consistency(bad_psd).all_passed);
    }
}
TEST(HOCDiagnostics, B2_B4_P2_IceFluxNaNAndUnitInvariantConsistency) { run_B2_B4_P2_IceFluxNaNAndUnitInvariantConsistency(); }

static void run_MMS_MultiHopAndMultiLevelCoarseningPlanAndExactMeans ()
{
    // 3-level nested hierarchy: L0 (16x16x8, dx=200 m), L1 (ref 2x2x1, dx=100 m), L2 (ref 2x2x1, dx=50 m).
    // L1 covers L0 [2..13, 2..13]; L2 covers L0 [4..11, 4..11].
    const int nz = 8;
    Vector<Geometry> geoms(3);
    geoms[0] = make_periodic_geom(16, 16, nz, 200.0, 200.0, 50.0);
    geoms[1] = make_periodic_geom(32, 32, nz, 100.0, 100.0, 50.0);
    geoms[2] = make_periodic_geom(64, 64, nz,  50.0,  50.0, 50.0);

    Vector<IntVect> rr{IntVect(2, 2, 1), IntVect(2, 2, 1)};
    Vector<BoxArray> grids(3);
    grids[0] = BoxArray(geoms[0].Domain());
    grids[1] = BoxArray(Box(IntVect(4, 4, 0), IntVect(27, 27, nz - 1)));
    grids[2] = BoxArray(Box(IntVect(16, 16, 0), IntVect(47, 47, nz - 1)));

    // 1. Legacy 2-level backward compatibility (diag_level=1, auto crse_level=0)
    {
        HocConfig cfg;
        cfg.diag_int = 4;
        cfg.diag_level = 1;
        cfg.shoc_compare = true;
        cfg.shoc_apriori = true;
        const auto plan = build_hoc_evaluation_plan(cfg, 2, geoms, grids, rr);
        EXPECT_EQ(plan.primary_les_lev, 1);
        EXPECT_EQ(plan.crse_lev, 0);
        EXPECT_EQ(plan.shoc_compare_group, "shoc_lev0");
        EXPECT_EQ(plan.crse_resolved_group, "shoc_lev0_resolved");
        ASSERT_EQ(plan.apriori_targets.size(), 1u);
        EXPECT_EQ(plan.apriori_targets[0].shoc_group, "shoc_apriori");
        EXPECT_EQ(plan.apriori_targets[0].les_group, "les_coarse_2x2");
        EXPECT_EQ(plan.apriori_targets[0].chk_name, "HocShocCarried");
        EXPECT_EQ(plan.apriori_targets[0].ref_ratio, IntVect(2, 2, 1));
    }

    // 2. Multi-hop single-target (L2 -> L0 directly, cumulative ref_ratio = 4x4x1)
    {
        HocConfig cfg;
        cfg.diag_int = 4;
        cfg.diag_level = 2;
        cfg.crse_level = 0;
        cfg.diag_margin = 1;
        cfg.shoc_compare = true;
        cfg.shoc_apriori = true;
        const auto plan = build_hoc_evaluation_plan(cfg, 2, geoms, grids, rr);
        EXPECT_EQ(plan.primary_les_lev, 2);
        EXPECT_EQ(plan.crse_lev, 0);
        EXPECT_EQ(plan.common_crse_box, Box(IntVect(5, 5, 0), IntVect(10, 10, nz - 1)));
        ASSERT_EQ(plan.apriori_targets.size(), 1u);
        EXPECT_EQ(plan.apriori_targets[0].shoc_group, "shoc_apriori");
        EXPECT_EQ(plan.apriori_targets[0].les_group, "les_coarse_4x4");
        EXPECT_EQ(plan.apriori_targets[0].chk_name, "HocShocCarried");
        EXPECT_EQ(plan.apriori_targets[0].ref_ratio, IntVect(4, 4, 1));
        EXPECT_NEAR(plan.apriori_targets[0].dx_eff_m, 200.0, 1e-12);
    }

    // 3. Multi-level LES resolution study (diag_levels = {1, 2}, crse_level = 0, common L0 footprint)
    {
        HocConfig cfg;
        cfg.diag_int = 4;
        cfg.diag_levels = {1, 2};
        cfg.crse_level = 0;
        cfg.diag_margin = 1;
        cfg.shoc_compare = true;
        cfg.shoc_apriori = true;
        const auto plan = build_hoc_evaluation_plan(cfg, 2, geoms, grids, rr);
        EXPECT_EQ(plan.primary_les_lev, 2);
        EXPECT_EQ(plan.crse_lev, 0);
        const Box exp_crse(IntVect(5, 5, 0), IntVect(10, 10, nz - 1));
        EXPECT_EQ(plan.common_crse_box, exp_crse);
        ASSERT_EQ(plan.apriori_targets.size(), 2u);
        EXPECT_EQ(plan.apriori_targets[0].les_lev, 1);
        EXPECT_EQ(plan.apriori_targets[0].ref_ratio, IntVect(2, 2, 1));
        EXPECT_EQ(plan.apriori_targets[0].crse_box, exp_crse);
        EXPECT_EQ(plan.apriori_targets[0].shoc_group, "shoc_apriori_lev1");
        EXPECT_EQ(plan.apriori_targets[0].les_group, "les_lev1_coarse_2x2");
        EXPECT_EQ(plan.apriori_targets[0].chk_name, "HocShocCarried_lev1");
        EXPECT_EQ(plan.apriori_targets[1].les_lev, 2);
        EXPECT_EQ(plan.apriori_targets[1].ref_ratio, IntVect(4, 4, 1));
        EXPECT_EQ(plan.apriori_targets[1].crse_box, exp_crse);
        EXPECT_EQ(plan.apriori_targets[1].shoc_group, "shoc_apriori_lev2");
        EXPECT_EQ(plan.apriori_targets[1].les_group, "les_lev2_coarse_4x4");
        EXPECT_EQ(plan.apriori_targets[1].chk_name, "HocShocCarried_lev2");
    }

    // 4. Single-level multi-filter-scale plan (diag_level=0, coarse_blocks={4, 8})
    {
        HocConfig cfg;
        cfg.diag_int = 4;
        cfg.diag_level = 0;
        cfg.shoc_apriori = true;
        cfg.coarse_blocks = {4, 8};
        const auto plan = build_hoc_evaluation_plan(cfg, 0, geoms, grids, {});
        ASSERT_EQ(plan.apriori_targets.size(), 2u);
        EXPECT_EQ(plan.apriori_targets[0].shoc_group, "shoc_apriori_4x4");
        EXPECT_EQ(plan.apriori_targets[0].les_group, "les_coarse_4x4");
        EXPECT_EQ(plan.apriori_targets[0].chk_name, "HocShocCarried_4x4");
        EXPECT_NEAR(plan.apriori_targets[0].dx_eff_m, 800.0, 1e-12);
        EXPECT_EQ(plan.apriori_targets[1].shoc_group, "shoc_apriori_8x8");
        EXPECT_EQ(plan.apriori_targets[1].les_group, "les_coarse_8x8");
        EXPECT_EQ(plan.apriori_targets[1].chk_name, "HocShocCarried_8x8");
        EXPECT_NEAR(plan.apriori_targets[1].dx_eff_m, 1600.0, 1e-12);
    }

    // 5. Fail-closed checks: non-dividing coarse block & vertical refinement != 1
    {
        HocConfig bad_blk;
        bad_blk.diag_int = 4;
        bad_blk.diag_level = 0;
        bad_blk.shoc_apriori = true;
        bad_blk.coarse_blocks = {3};
        EXPECT_NE(erf_gtest::abort_message([&]() {
            (void)build_hoc_evaluation_plan(bad_blk, 0, geoms, grids, {});
        }).find("evenly divide"), std::string::npos);

        Vector<IntVect> bad_rr{IntVect(2, 2, 1), IntVect(2, 2, 2)};
        HocConfig bad_z;
        bad_z.diag_int = 4;
        bad_z.diag_level = 2;
        bad_z.crse_level = 0;
        EXPECT_NE(erf_gtest::abort_message([&]() {
            (void)build_hoc_evaluation_plan(bad_z, 2, geoms, grids, bad_rr);
        }).find("ref_ratio_z"), std::string::npos);
    }

    // 6. Exact analytical MMS coarsening from both L1 (rr=2x2x1) and L2 (rr=4x4x1) onto
    //    the identical L0 common_crse_box [5..10, 5..10, 0..7] on GPU.
    const Box common_crse(IntVect(5, 5, 0), IntVect(10, 10, nz - 1));
    auto copy_fab_to_host = [] (const FArrayBox& src) {
        FArrayBox hfab(src.box(), src.nComp(), The_Pinned_Arena());
        Gpu::dtoh_memcpy_async(hfab.dataPtr(), src.dataPtr(), src.nBytes());
        Gpu::streamSynchronize();
        return hfab;
    };

    auto check_level_coarsening = [&](int slev, const IntVect& rr_lv) {
        BoxArray fba(grids[slev]);
        fba.maxSize(IntVect(16, 16, nz));
        DistributionMapping fdm(fba);
        MultiFab fcons(fba, fdm, NVAR_max, 0);
        MultiFab fxvel(amrex::convert(fba, IntVect(1, 0, 0)), fdm, 1, 0);
        MultiFab fyvel(amrex::convert(fba, IntVect(0, 1, 0)), fdm, 1, 0);
        MultiFab fzvel(amrex::convert(fba, IntVect(0, 0, 1)), fdm, 1, 0);
        MultiFab fhfx3(amrex::convert(fba, IntVect(0, 0, 1)), fdm, 1, 0);
        fcons.setVal(0.0); fxvel.setVal(0.0); fyvel.setVal(0.0); fzvel.setVal(0.0); fhfx3.setVal(0.0);

        const int rx = rr_lv[0], ry = rr_lv[1];
        for (MFIter mfi(fcons); mfi.isValid(); ++mfi) {
            auto c = fcons.array(mfi);
            ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                const int ci = i / rx;
                const int cj = j / ry;
                const int li = i - ci * rx;
                const int lj = j - cj * ry;
                // Zero-mean sub-block linear perturbation + exact coarse-cell polynomial
                const double sub_x = static_cast<double>(2 * li - (rx - 1));
                const double sub_y = static_cast<double>(2 * lj - (ry - 1));
                c(i, j, k, Rho_comp)      = static_cast<Real>(1.1 + 0.01 * ci + 0.05 * sub_x);
                c(i, j, k, RhoTheta_comp) = static_cast<Real>(330.0 + 1.5 * cj + 0.25 * sub_y);
            });
        }
        for (MFIter mfi(fxvel); mfi.isValid(); ++mfi) {
            auto u = fxvel.array(mfi);
            ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                u(i, j, k) = static_cast<Real>(4.0 + 0.2 * k);
            });
        }
        for (MFIter mfi(fhfx3); mfi.isValid(); ++mfi) {
            auto h = fhfx3.array(mfi);
            ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                const int ci = i / rx;
                const int cj = j / ry;
                h(i, j, k) = (k == 0) ? static_cast<Real>(0.02 * ci + 0.03 * cj) : Real(0.0);
            });
        }
        Gpu::streamSynchronize();

        auto cg = coarsen_les_state_to_crse_box(
            common_crse, rr_lv, geoms[slev],
            fcons, fxvel, fyvel, fzvel,
            &fhfx3, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, false,
            /*has_crse_geom_override=*/true, &geoms[0]);

        double max_rho_err = 0.0, max_rth_err = 0.0, max_u_err = 0.0, max_hfx_err = 0.0;
        for (MFIter mfi(cg.cons); mfi.isValid(); ++mfi) {
            const Box& bx = mfi.validbox();
            const FArrayBox hc = copy_fab_to_host(cg.cons[mfi]);
            const FArrayBox hu = copy_fab_to_host(cg.xvel[mfi]);
            const FArrayBox hh = copy_fab_to_host(cg.hfx3[mfi]);
            const auto c = hc.const_array();
            const auto u = hu.const_array();
            const auto h = hh.const_array();
            const auto lo = lbound(bx), hi = ubound(bx);
            for (int k = lo.z; k <= hi.z; ++k) {
                for (int j = lo.y; j <= hi.y; ++j) {
                    for (int i = lo.x; i <= hi.x; ++i) {
                        max_rho_err = std::max(max_rho_err, std::abs(static_cast<double>(c(i, j, k, Rho_comp)) - (1.1 + 0.01 * i)));
                        max_rth_err = std::max(max_rth_err, std::abs(static_cast<double>(c(i, j, k, RhoTheta_comp)) - (330.0 + 1.5 * j)));
                        max_u_err   = std::max(max_u_err,   std::abs(static_cast<double>(u(i, j, k)) - (4.0 + 0.2 * k)));
                        if (k == 0) {
                            max_hfx_err = std::max(max_hfx_err, std::abs(static_cast<double>(h(i, j, 0)) - (0.02 * i + 0.03 * j)));
                        }
                    }
                }
            }
        }
        ParallelAllReduce::Max<double>(max_rho_err, ParallelDescriptor::Communicator());
        ParallelAllReduce::Max<double>(max_rth_err, ParallelDescriptor::Communicator());
        ParallelAllReduce::Max<double>(max_u_err,   ParallelDescriptor::Communicator());
        ParallelAllReduce::Max<double>(max_hfx_err, ParallelDescriptor::Communicator());
        EXPECT_LT(max_rho_err, 1e-12) << "lev=" << slev;
        EXPECT_LT(max_rth_err, 1e-11) << "lev=" << slev;
        EXPECT_LT(max_u_err,   1e-12) << "lev=" << slev;
        EXPECT_LT(max_hfx_err, 1e-13) << "lev=" << slev;
    };

    check_level_coarsening(1, IntVect(2, 2, 1));
    check_level_coarsening(2, IntVect(4, 4, 1));
}
TEST(HOCDiagnostics, MMS_MultiHopAndMultiLevelCoarseningPlanAndExactMeans) { run_MMS_MultiHopAndMultiLevelCoarseningPlanAndExactMeans(); }

static void run_MMS_MultiFilterScaleAprioriShocDriversAndIndependentCarry ()
{
    // Single-level 16x16x12 LES (dx=50 m) evaluated across two filter scales B=4 (dx_eff=200 m)
    // and B=8 (dx_eff=400 m) using two independent ShocDriver instances.
    const int nx = 16, ny = 16, nz = 12;
    const double dx = 50.0, dy = 50.0, dz = 100.0;
    Geometry geom = make_periodic_geom(nx, ny, nz, dx, dy, dz);
    auto mi = MoistureComponentIndices::from_moisture_model(MoistureType::SAM_NoIce);

    BoxArray ba;
    DistributionMapping dm;
    MultiFab cons, xvel, yvel, zvel;
    allocate_test_mfs(geom, 8, NVAR_max, ba, dm, cons, xvel, yvel, zvel);
    MultiFab hfx3(amrex::convert(ba, IntVect(0, 0, 1)), dm, 1, 0);
    MultiFab q1fx3(amrex::convert(ba, IntVect(0, 0, 1)), dm, 1, 0);
    hfx3.setVal(0.05);
    q1fx3.setVal(2.0e-5);

    const double kx = 2.0 * kPi / static_cast<double>(nx);
    for (MFIter mfi(cons); mfi.isValid(); ++mfi) {
        auto c = cons.array(mfi);
        ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            const double z = (k + 0.5) * dz;
            const double rho = 1.15 * std::exp(-z / 9500.0);
            const double th = 299.0 + 0.0025 * z + 0.3 * std::sin(kx * i);
            const double qv = std::max(0.003, 0.014 - 4.0e-6 * z);
            const double qc = (k >= 6 && k <= 8) ? 2.5e-4 : 0.0;
            c(i, j, k, Rho_comp)      = static_cast<Real>(rho);
            c(i, j, k, RhoTheta_comp) = static_cast<Real>(rho * th);
            c(i, j, k, RhoKE_comp)    = static_cast<Real>(rho * 0.45);
            c(i, j, k, mi.qv)         = static_cast<Real>(rho * qv);
            c(i, j, k, mi.qc)         = static_cast<Real>(rho * qc);
        });
    }
    for (MFIter mfi(xvel); mfi.isValid(); ++mfi) {
        auto u = xvel.array(mfi);
        ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            u(i, j, k) = static_cast<Real>(5.0 + 0.1 * k);
        });
    }
    for (MFIter mfi(zvel); mfi.isValid(); ++mfi) {
        auto w = zvel.array(mfi);
        ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            w(i, j, k) = (k == 0 || k == nz) ? Real(0.0) : static_cast<Real>(0.6 * std::sin(kx * i));
        });
    }
    Gpu::streamSynchronize();

    Vector<Real> zlevs(nz + 1);
    for (int k = 0; k <= nz; ++k) { zlevs[k] = static_cast<Real>(k * dz); }

    auto dom = compute_hoc_snapshot(60.0, geom, zlevs, cons, xvel, yvel, zvel,
                                    nullptr, mi, true, true, 0, 0);
    ASSERT_TRUE(verify_hoc_consistency(dom).all_passed);

    HocConfig cfg;
    cfg.diag_int = 4;
    cfg.diag_level = 0;
    cfg.shoc_apriori = true;
    cfg.coarse_blocks = {4, 8};
    Vector<Geometry> geoms{geom};
    Vector<BoxArray> grids{ba};
    const auto plan = build_hoc_evaluation_plan(cfg, 0, geoms, grids, {});
    ASSERT_EQ(plan.apriori_targets.size(), 2u);

    std::vector<std::pair<std::string, HocSnapshotData>> coarse_list;
    std::vector<std::pair<std::string, HocShocColumnData>> shoc_groups;
    std::map<std::string, std::unique_ptr<ShocDriver>> drivers;
    std::map<std::string, CoarsenedLesState> cg_states;

    for (const auto& tgt : plan.apriori_targets) {
        auto blk = compute_hoc_snapshot(60.0, geom, zlevs, cons, xvel, yvel, zvel,
                                        nullptr, mi, true, true,
                                        tgt.ref_ratio[0], tgt.ref_ratio[1]);
        ASSERT_TRUE(verify_hoc_consistency(blk).all_passed);
        ASSERT_TRUE(verify_coarse_decomposition(dom, blk).all_passed);

        auto cg = coarsen_les_state_to_crse_box(
            tgt.crse_box, tgt.ref_ratio, geom, cons, xvel, yvel, zvel,
            &hfx3, &q1fx3, nullptr, nullptr, nullptr, nullptr, &blk,
            /*seed_tke_from_les=*/true, false, nullptr);
        EXPECT_NEAR(static_cast<double>(cg.crse_geom.CellSize(0)), tgt.dx_eff_m, 1e-12);
        EXPECT_NEAR(static_cast<double>(cg.crse_geom.CellSize(1)), tgt.dy_eff_m, 1e-12);

        auto drv = std::make_unique<ShocDriver>(0, mi);
        drv->evaluate_diagnostic(
            cg.cons, cg.xvel, cg.yvel, cg.zvel,
            nullptr, nullptr, &cg.hfx3, &cg.q1fx3, &cg.wthv_seed,
            cg.z_phys_nd, cg.crse_geom, 10.0, /*use_external_wthv_seed=*/false);

        auto sh = extract_shoc_column_data(
            60.0, tgt.crse_box, cg.crse_geom, zlevs,
            cg.cons, cg.xvel, cg.yvel, cg.zvel, *drv, mi, true,
            tgt.ref_ratio[0], tgt.ref_ratio[1], 0, true);
        sh.les_level = tgt.les_lev;
        sh.dx_eff_m  = tgt.dx_eff_m;
        sh.dy_eff_m  = tgt.dy_eff_m;

        coarse_list.emplace_back(tgt.les_group, std::move(blk));
        shoc_groups.emplace_back(tgt.shoc_group, std::move(sh));
        drivers[tgt.chk_name] = std::move(drv);
        cg_states.emplace(tgt.chk_name, std::move(cg));
    }

    EXPECT_EQ(shoc_groups[0].second.nbx, 4);
    EXPECT_EQ(shoc_groups[1].second.nbx, 2);

    // Independent carried-state checkpoint round-trip for both filter scales
    for (const auto& tgt : plan.apriori_targets) {
        const std::string chk_path = (std::filesystem::temp_directory_path()
            / ("erf_gtest_" + tgt.chk_name + "_" + std::to_string(ParallelDescriptor::NProcs()))).string();
        drivers[tgt.chk_name]->write_carried_state_checkpoint(chk_path);
        ParallelDescriptor::Barrier();

        ShocDriver restored(0, mi);
        ASSERT_TRUE(restored.read_carried_state_checkpoint(chk_path));
        auto& cg = cg_states.at(tgt.chk_name);
        cg.cons.setVal(Real(0.0), RhoKE_comp, 1);

        drivers[tgt.chk_name]->evaluate_diagnostic(
            cg.cons, cg.xvel, cg.yvel, cg.zvel,
            nullptr, nullptr, &cg.hfx3, &cg.q1fx3, nullptr,
            cg.z_phys_nd, cg.crse_geom, 10.0, false);
        restored.evaluate_diagnostic(
            cg.cons, cg.xvel, cg.yvel, cg.zvel,
            nullptr, nullptr, &cg.hfx3, &cg.q1fx3, nullptr,
            cg.z_phys_nd, cg.crse_geom, 10.0, false);

        MultiFab diff(cg.ba, cg.dm, 1, 0);
        MultiFab::Copy(diff, drivers[tgt.chk_name]->w_sec_diagnostics(), 0, 0, 1, 0);
        MultiFab::Subtract(diff, restored.w_sec_diagnostics(), 0, 0, 1, 0);
        EXPECT_DOUBLE_EQ(diff.norm0(), Real(0.0)) << tgt.chk_name;

        ParallelDescriptor::Barrier();
        if (ParallelDescriptor::IOProcessor()) {
            std::error_code ec;
            std::filesystem::remove(chk_path + "_H", ec);
            for (const auto& entry : std::filesystem::directory_iterator(std::filesystem::temp_directory_path(), ec)) {
                if (entry.path().filename().string().rfind("erf_gtest_" + tgt.chk_name + "_", 0) == 0) {
                    std::filesystem::remove(entry.path(), ec);
                }
            }
        }
    }

#ifdef ERF_USE_NETCDF
    const std::string nc_path = (std::filesystem::temp_directory_path()
        / ("erf_gtest_hoc_multiscale_" + std::to_string(ParallelDescriptor::NProcs()) + ".nc")).string();
    std::map<std::string, std::string> gattrs{
        {"nx", "16"}, {"ny", "16"}, {"nz", "12"},
        {"les_level", "0"}, {"crse_level", "0"},
        {"shoc_apriori_tke_source", "shoc_carried"}
    };
    write_hoc_netcdf(nc_path, dom, coarse_list, true, false, 0.0, gattrs, shoc_groups, nullptr);
    ParallelDescriptor::Barrier();

    if (ParallelDescriptor::IOProcessor()) {
        int ncid = -1;
        ASSERT_EQ(nc_open(nc_path.c_str(), NC_NOWRITE, &ncid), NC_NOERR);
        for (const char* gname : {"les_coarse_4x4", "les_coarse_8x8", "shoc_apriori_4x4", "shoc_apriori_8x8"}) {
            int gid = -1;
            ASSERT_EQ(nc_inq_ncid(ncid, gname, &gid), NC_NOERR) << "missing " << gname;
        }
        int g4 = -1, g8 = -1;
        ASSERT_EQ(nc_inq_ncid(ncid, "shoc_apriori_4x4", &g4), NC_NOERR);
        ASSERT_EQ(nc_inq_ncid(ncid, "shoc_apriori_8x8", &g8), NC_NOERR);
        double dx4 = 0.0, dx8 = 0.0;
        ASSERT_EQ(nc_get_att_double(g4, NC_GLOBAL, "dx_eff_m", &dx4), NC_NOERR);
        ASSERT_EQ(nc_get_att_double(g8, NC_GLOBAL, "dx_eff_m", &dx8), NC_NOERR);
        EXPECT_NEAR(dx4, 200.0, 1e-12);
        EXPECT_NEAR(dx8, 400.0, 1e-12);
        nc_close(ncid);

        // Preflight must reject dx_eff_m mismatch before restart truncation
        HocPreflightSpec bad_dx;
        bad_dx.zt = dom.zt;
        bad_dx.zm = dom.zm;
        bad_dx.global_attrs = gattrs;
        for (const auto& cg : coarse_list) {
            bad_dx.coarse_groups.push_back({cg.first, cg.second.x_blk, cg.second.y_blk});
        }
        for (const auto& sh : shoc_groups) {
            bad_dx.shoc_groups.push_back({sh.first, sh.second.crse_ilo, sh.second.crse_jlo,
                                          sh.second.ref_ratio_x, sh.second.ref_ratio_y,
                                          sh.second.margin_crse, sh.second.les_level,
                                          sh.second.dx_eff_m, sh.second.dy_eff_m, true,
                                          sh.second.x_blk, sh.second.y_blk});
        }
        bad_dx.shoc_groups[0].dx_eff_m = 999.0;
        EXPECT_NE(erf_gtest::abort_message([&]() {
            validate_hoc_netcdf_preflight(nc_path, bad_dx);
        }).find("dx_eff_m"), std::string::npos);

        std::remove(nc_path.c_str());
    }
    ParallelDescriptor::Barrier();
#endif
}
TEST(HOCDiagnostics, MMS_MultiFilterScaleAprioriShocDriversAndIndependentCarry) { run_MMS_MultiFilterScaleAprioriShocDriversAndIndependentCarry(); }

} // anonymous namespace
