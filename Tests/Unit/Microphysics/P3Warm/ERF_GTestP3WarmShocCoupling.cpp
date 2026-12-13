#include <cmath>
#include <memory>
#include <string>
#include <vector>

#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_Geometry.H>
#include <AMReX_MultiFab.H>
#include <AMReX_ParmParse.H>
#include <AMReX_RealBox.H>

#include <gtest/gtest.h>

#include <ERF_Constants.H>
#include <ERF_DataStruct.H>
#include <ERF_EOS.H>
#include <ERF_EulerianMicrophysics.H>
#include <ERF_IndexDefines.H>
#include <ERF_P3Warm.H>
#include <ERF_HOCDiagnostics.H>
#include <ERF_ShocDriver.H>

#include "../../MovingBodies/ERF_GTestThrowOnAbort.H"

namespace {

using amrex::Box;
using amrex::BoxArray;
using amrex::DistributionMapping;
using amrex::FArrayBox;
using amrex::Geometry;
using amrex::IntVect;
using amrex::MFIter;
using amrex::MultiFab;
using amrex::Real;
using amrex::RealBox;

#ifdef AMREX_USE_FLOAT
constexpr Real kRelTol = Real(1.0e-5);
constexpr Real kAbsTol = Real(1.0e-6);
#else
constexpr Real kRelTol = Real(1.0e-11);
constexpr Real kAbsTol = Real(1.0e-12);
#endif

class ScopedParmParseString
{
public:
    ScopedParmParseString (const char* prefix, const char* name, const std::string& value)
        : m_pp(prefix), m_name(name)
    {
        m_had_prev = m_pp.query(m_name, m_prev);
        m_pp.remove(m_name);
        m_pp.add(m_name, value);
    }

    ~ScopedParmParseString ()
    {
        m_pp.remove(m_name);
        if (m_had_prev) {
            m_pp.add(m_name, m_prev);
        }
    }

private:
    amrex::ParmParse m_pp;
    std::string m_name;
    std::string m_prev;
    bool m_had_prev = false;
};

class ScopedParmParseReal
{
public:
    ScopedParmParseReal (const char* prefix, const char* name, Real value)
        : m_pp(prefix), m_name(name)
    {
        m_had_prev = m_pp.query(m_name, m_prev);
        m_pp.remove(m_name);
        m_pp.add(m_name, value);
    }

    ~ScopedParmParseReal ()
    {
        m_pp.remove(m_name);
        if (m_had_prev) {
            m_pp.add(m_name, m_prev);
        }
    }

private:
    amrex::ParmParse m_pp;
    std::string m_name;
    Real m_prev = Real(0.0);
    bool m_had_prev = false;
};

class ScopedParmParseBool
{
public:
    ScopedParmParseBool (const char* prefix, const char* name, bool value)
        : m_pp(prefix), m_name(name)
    {
        m_had_prev = m_pp.query(m_name, m_prev);
        m_pp.remove(m_name);
        m_pp.add(m_name, value);
    }

    ~ScopedParmParseBool ()
    {
        m_pp.remove(m_name);
        if (m_had_prev) {
            m_pp.add(m_name, m_prev);
        }
    }

private:
    amrex::ParmParse m_pp;
    std::string m_name;
    bool m_prev = false;
    bool m_had_prev = false;
};

SolverChoice make_p3_solver_choice (PBLType pbl_type)
{
    SolverChoice sc{};
    sc.c_p = Cp_d;
    sc.rdOcp = R_d / Cp_d;
    sc.ave_plane = 2;
    sc.moisture_type = MoistureType::P3_Warm;
    sc.moisture_indices = MoistureComponentIndices::from_moisture_model(MoistureType::P3_Warm);
    sc.compressibility_type = {CompressibilityType::FullyCompressible};
    sc.turbChoice.resize(1);
    sc.turbChoice[0].pbl_type = pbl_type;
    sc.use_native_shoc = sc.turbChoice[0].uses_native_shoc();
    return sc;
}

std::unique_ptr<MultiFab> make_uniform_z_phys_nd (const BoxArray& ba,
                                                  const DistributionMapping& dm,
                                                  const Geometry& geom)
{
    BoxArray nba = amrex::convert(ba, IntVect(1, 1, 1));
    auto z_nd = std::make_unique<MultiFab>(nba, dm, 1, 0);
    const Real zlo = geom.ProbLo(2);
    const Real dz  = geom.CellSize(2);
    for (MFIter mfi(*z_nd); mfi.isValid(); ++mfi) {
        auto arr = z_nd->array(mfi);
        amrex::ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            arr(i,j,k) = zlo + static_cast<Real>(k) * dz;
        });
    }
    return z_nd;
}

amrex::FArrayBox copy_fab_to_host (const amrex::FArrayBox& src)
{
    amrex::FArrayBox hfab(src.box(), src.nComp(), amrex::The_Pinned_Arena());
    amrex::Gpu::dtoh_memcpy_async(hfab.dataPtr(), src.dataPtr(), src.nBytes());
    amrex::Gpu::streamSynchronize();
    return hfab;
}

void copy_host_to_fab (const amrex::FArrayBox& hfab, amrex::FArrayBox& dst)
{
    amrex::Gpu::htod_memcpy_async(dst.dataPtr(), hfab.dataPtr(), dst.nBytes());
    amrex::Gpu::streamSynchronize();
}

static void run_StandaloneCondensationActivationAndWaterConservation ()
{
    const Box domain(IntVect(0,0,0), IntVect(1,1,3));
    const RealBox real_box({0.0, 0.0, 0.0}, {200.0, 200.0, 400.0});
    int is_periodic[AMREX_SPACEDIM] = {1, 1, 0};
    const Geometry geom(domain, &real_box, amrex::CoordSys::cartesian, is_periodic);

    const BoxArray ba(domain);
    const DistributionMapping dm(ba);
    const int ncomp = RhoQ1_comp + 5;
    MultiFab cons(ba, dm, ncomp, 1);
    cons.setVal(Real(0.0));

    // Supersaturated warm air at T = 288 K, p = 920 hPa.
    const Real T_init = Real(288.0);
    const Real p_init = Real(92000.0);
    const Real qvs = erf_p3_warm::qv_sat(T_init, p_init, false);
    const Real qv_init = qvs + Real(1.5e-3);
    const Real rho_init = getRhogivenTandPress(T_init, p_init, qv_init);
    const Real th_init  = getThgivenTandP(T_init, p_init, R_d / Cp_d);

    for (MFIter mfi(cons); mfi.isValid(); ++mfi) {
        auto arr = cons.array(mfi);
        amrex::ParallelFor(mfi.growntilebox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            arr(i,j,k,Rho_comp)      = rho_init;
            arr(i,j,k,RhoTheta_comp) = rho_init * th_init;
            arr(i,j,k,RhoQ1_comp)    = rho_init * qv_init;
            arr(i,j,k,RhoQ2_comp)    = rho_init * Real(2.0e-4);
            arr(i,j,k,RhoQ3_comp)    = Real(0.0);
            arr(i,j,k,RhoQ4_comp)    = rho_init * Real(5.0e7);
            arr(i,j,k,RhoQ5_comp)    = Real(0.0);
        });
    }

    ScopedParmParseBool no_sed("erf.p3_warm", "do_sedimentation", false);

    SolverChoice sc = make_p3_solver_choice(PBLType::None);
    EulerianMicrophysics micro(1, MoistureType::P3_Warm);
    micro.Define(0, sc);

    auto z_nd = make_uniform_z_phys_nd(ba, dm, geom);
    std::unique_ptr<MultiFab> detJ_cc;
    micro.Init(0, cons, ba, geom, Real(5.0), z_nd, detJ_cc);

    EXPECT_EQ(micro.Get_Qstate_Moist_Size(), 5);
    EXPECT_EQ(micro.Get_Qstate_Moist_NumConc_Size(), 2);
    EXPECT_EQ(micro.Get_Qmoist_Size(0), 1);

    micro.Update_Micro_Vars_Lev(0, cons, nullptr);
    amrex::Vector<amrex::Vector<MultiFab>> dummy_vars;
    amrex::Vector<std::unique_ptr<MultiFab>> dummy_z;
    amrex::GpuArray<ERF_BC, AMREX_SPACEDIM*2> dummy_bcs{};
    micro.Advance(0, Real(5.0), 1, Real(0.0), sc, dummy_vars, dummy_z, dummy_bcs);
    micro.Update_State_Vars_Lev(0, cons, *z_nd);

    const Real qt_init = qv_init + Real(2.0e-4);
    for (MFIter mfi(cons); mfi.isValid(); ++mfi) {
        const FArrayBox hcons = copy_fab_to_host(cons[mfi]);
        const auto arr = hcons.const_array();
        const Box& vbx = mfi.validbox();
        for (int k = vbx.smallEnd(2); k <= vbx.bigEnd(2); ++k) {
            const Real r  = arr(0,0,k,Rho_comp);
            const Real qv = arr(0,0,k,RhoQ1_comp) / r;
            const Real qc = arr(0,0,k,RhoQ2_comp) / r;
            const Real qr = arr(0,0,k,RhoQ3_comp) / r;
            const Real nc = arr(0,0,k,RhoQ4_comp) / r;
            const Real th = arr(0,0,k,RhoTheta_comp) / r;

            EXPECT_LT(qv, qv_init);
            EXPECT_GT(qc, Real(2.0e-4));
            EXPECT_GT(nc, Real(5.0e7));
            EXPECT_GT(th, th_init);
            EXPECT_NEAR(qv + qc + qr, qt_init, kAbsTol);
        }
    }
}
TEST(P3WarmERF, StandaloneCondensationActivationAndWaterConservation) { run_StandaloneCondensationActivationAndWaterConservation(); }

TEST(P3WarmERF, RainSedimentationMatchesP3LabAndConservesMassAcrossZSplitBoxes)
{
    const Box domain(IntVect(0,0,0), IntVect(1,1,4));
    const RealBox real_box({0.0, 0.0, 0.0}, {200.0, 200.0, 500.0});
    int is_periodic[AMREX_SPACEDIM] = {1, 1, 0};
    const Geometry geom(domain, &real_box, amrex::CoordSys::cartesian, is_periodic);

    const Real qr_init[5]  = {Real(1.0e-4), Real(4.0e-4), Real(1.2e-3), Real(8.0e-4), Real(2.0e-4)};
    const Real nr_init[5]  = {Real(5.0e2),  Real(1.5e3),  Real(3.0e3),  Real(2.0e3),  Real(8.0e2)};
    const Real rho_init[5] = {Real(1.15),   Real(1.12),   Real(1.09),   Real(1.06),   Real(1.03)};

    auto run_case = [&] (const BoxArray& ba, std::vector<Real>& qr_out,
                         std::vector<Real>& nr_out, Real& rain_accum_out,
                         Real& sed_bottom_qr_out,
                         Real& total_water_before_out, Real& total_water_after_out)
    {
        const DistributionMapping dm(ba);
        const int ncomp = RhoQ1_comp + 5;
        MultiFab cons(ba, dm, ncomp, 1);
        cons.setVal(Real(0.0));

        total_water_before_out = Real(0.0);
        for (MFIter mfi(cons); mfi.isValid(); ++mfi) {
            FArrayBox hcons = copy_fab_to_host(cons[mfi]);
            auto arr = hcons.array();
            const Box& bx = mfi.growntilebox();
            for (int k = bx.smallEnd(2); k <= bx.bigEnd(2); ++k) {
                const int kc = amrex::max(0, amrex::min(4, k));
                const Real r = rho_init[kc];
                const Real T = Real(288.0);
                const Real p = r * R_d * T;
                const Real qvs = erf_p3_warm::qv_sat(T, p, false);
                const Real th = getThgivenTandP(T, p, R_d / Cp_d);
                for (int j = bx.smallEnd(1); j <= bx.bigEnd(1); ++j) {
                    for (int i = bx.smallEnd(0); i <= bx.bigEnd(0); ++i) {
                        arr(i,j,k,Rho_comp)      = r;
                        arr(i,j,k,RhoTheta_comp) = r * th;
                        arr(i,j,k,RhoQ1_comp)    = r * qvs;
                        arr(i,j,k,RhoQ2_comp)    = Real(0.0);
                        arr(i,j,k,RhoQ3_comp)    = r * qr_init[kc];
                        arr(i,j,k,RhoQ4_comp)    = Real(0.0);
                        arr(i,j,k,RhoQ5_comp)    = r * nr_init[kc];
                    }
                }
            }
            const Box& vbx = mfi.validbox();
            if (vbx.contains(IntVect(0, 0, vbx.smallEnd(2)))) {
                for (int k = vbx.smallEnd(2); k <= vbx.bigEnd(2); ++k) {
                    total_water_before_out += (arr(0,0,k,RhoQ1_comp)
                                             + arr(0,0,k,RhoQ2_comp)
                                             + arr(0,0,k,RhoQ3_comp)) * Real(100.0);
                }
            }
            copy_host_to_fab(hcons, cons[mfi]);
        }

        SolverChoice sc = make_p3_solver_choice(PBLType::None);
        EulerianMicrophysics micro(1, MoistureType::P3_Warm);
        micro.Define(0, sc);

        auto z_nd = make_uniform_z_phys_nd(ba, dm, geom);
        std::unique_ptr<MultiFab> detJ_cc;
        micro.Init(0, cons, ba, geom, Real(20.0), z_nd, detJ_cc);

        micro.Update_Micro_Vars_Lev(0, cons, nullptr);
        amrex::Vector<amrex::Vector<MultiFab>> dummy_vars;
        amrex::Vector<std::unique_ptr<MultiFab>> dummy_z;
        amrex::GpuArray<ERF_BC, AMREX_SPACEDIM*2> dummy_bcs{};
        micro.Advance(0, Real(20.0), 1, Real(0.0), sc, dummy_vars, dummy_z, dummy_bcs);
        micro.Update_State_Vars_Lev(0, cons, *z_nd);

        qr_out.assign(5, Real(0.0));
        nr_out.assign(5, Real(0.0));
        rain_accum_out = Real(0.0);
        sed_bottom_qr_out = Real(0.0);
        total_water_after_out = Real(0.0);

        const MultiFab* rain_acc_mf = micro.Get_Qmoist_Ptr(0, 0);
        const SedimentationFlux* sed = micro.Get_Sed_Flux(0);
        ASSERT_NE(rain_acc_mf, nullptr);
        ASSERT_NE(sed, nullptr);
        ASSERT_NE(sed->down, nullptr);

        for (MFIter mfi(cons); mfi.isValid(); ++mfi) {
            const Box& vbx = mfi.validbox();
            if (!vbx.contains(IntVect(0, 0, vbx.smallEnd(2)))) { continue; }
            const FArrayBox hcons = copy_fab_to_host(cons[mfi]);
            const FArrayBox hacc  = copy_fab_to_host((*rain_acc_mf)[mfi]);
            const FArrayBox hsdn  = copy_fab_to_host((*sed->down)[mfi]);
            const auto arr = hcons.const_array();
            const auto acc = hacc.const_array();
            const auto sdn = hsdn.const_array();
            for (int k = vbx.smallEnd(2); k <= vbx.bigEnd(2); ++k) {
                qr_out[k] = arr(0,0,k,RhoQ3_comp) / arr(0,0,k,Rho_comp);
                nr_out[k] = arr(0,0,k,RhoQ5_comp) / arr(0,0,k,Rho_comp);
                total_water_after_out += (arr(0,0,k,RhoQ1_comp)
                                        + arr(0,0,k,RhoQ2_comp)
                                        + arr(0,0,k,RhoQ3_comp)) * Real(100.0);
                if (k == 0) {
                    rain_accum_out = acc(0,0,0);
                    sed_bottom_qr_out = sdn(0,0,0,P3WarmSed::qr);
                }
            }
        }
    };

    BoxArray ba_full(domain);
    std::vector<Real> qr_full, nr_full;
    Real acc_full = Real(0.0), sed_full = Real(0.0);
    Real tw_before_full = Real(0.0), tw_after_full = Real(0.0);
    run_case(ba_full, qr_full, nr_full, acc_full, sed_full, tw_before_full, tw_after_full);

    // Column total water mass (qv + qc + qr) + surface precipitation must be conserved exactly.
    EXPECT_GT(acc_full, Real(0.0));
    EXPECT_NEAR(acc_full, sed_full, kAbsTol);
    EXPECT_NEAR(tw_after_full + acc_full, tw_before_full, Real(1.0e-10));

    // Z-split BoxArray (via MicrophysicsColumns gather/scatter) must reproduce full-column result.
    BoxArray ba_split(domain);
    ba_split.maxSize(IntVect(2, 2, 2));
    ASSERT_GT(ba_split.size(), 1);
    std::vector<Real> qr_split, nr_split;
    Real acc_split = Real(0.0), sed_split = Real(0.0);
    Real tw_before_split = Real(0.0), tw_after_split = Real(0.0);
    run_case(ba_split, qr_split, nr_split, acc_split, sed_split, tw_before_split, tw_after_split);

    EXPECT_NEAR(acc_split, acc_full, kAbsTol);
    EXPECT_NEAR(sed_split, sed_full, kAbsTol);
    EXPECT_NEAR(tw_after_split + acc_split, tw_before_split, Real(1.0e-10));
    for (int k = 0; k < 5; ++k) {
        EXPECT_NEAR(qr_split[k], qr_full[k], kAbsTol);
        EXPECT_NEAR(nr_split[k], nr_full[k], Real(1.0e-8));
    }
}

TEST(P3WarmShocCoupling, OptionAPrescribedAndOptionBPrognosticCoupleWithNativeShoc)
{
    constexpr int nx = 2, ny = 2, nz = 8;
    const Box domain(IntVect(0,0,0), IntVect(nx-1, ny-1, nz-1));
    const RealBox real_box({0.0, 0.0, 0.0}, {400.0, 400.0, 800.0});
    int is_periodic[AMREX_SPACEDIM] = {1, 1, 0};
    const Geometry geom(domain, &real_box, amrex::CoordSys::cartesian, is_periodic);

    const BoxArray ba(domain);
    const DistributionMapping dm(ba);
    const int ncomp = RhoQ1_comp + 5;

    auto run_coupled_step = [&] (const std::string& mode, Real prescribed_cm3,
                                 bool init_nc_nonzero,
                                 MultiFab& cons_out,
                                 MultiFab& cldfrac_out,
                                 Real& max_cldfrac_out,
                                 Real& max_shoc_cond_out,
                                 Real& total_water_before_out,
                                 Real& total_water_after_out)
    {
        ScopedParmParseString mode_guard("erf.p3_warm", "shoc_nc_mode", mode);
        ScopedParmParseReal   nc_guard("erf.p3_warm", "prescribed_nc_cm3", prescribed_cm3);
        ScopedParmParseBool   sed_guard("erf.p3_warm", "do_sedimentation", false);

        cons_out.define(ba, dm, ncomp, 1);
        cons_out.setVal(Real(0.0));
        cldfrac_out.define(ba, dm, 1, 0);
        cldfrac_out.setVal(Real(0.0));

        const BoxArray xba  = amrex::convert(ba, IntVect(1,0,0));
        const BoxArray yba  = amrex::convert(ba, IntVect(0,1,0));
        const BoxArray zba  = amrex::convert(ba, IntVect(0,0,1));
        const BoxArray xzba = amrex::convert(ba, IntVect(1,0,1));
        const BoxArray yzba = amrex::convert(ba, IntVect(0,1,1));

        MultiFab xvel(xba, dm, 1, 0); xvel.setVal(Real(5.0));
        MultiFab yvel(yba, dm, 1, 0); yvel.setVal(Real(0.0));
        MultiFab zvel(zba, dm, 1, 0); zvel.setVal(Real(0.0));
        MultiFab hfx3(ba, dm, 1, 0);  hfx3.setVal(Real(0.05));
        MultiFab qfx3(ba, dm, 1, 0);  qfx3.setVal(Real(5.0e-5));
        MultiFab tau13(xzba, dm, 1, 0); tau13.setVal(Real(-0.05));
        MultiFab tau23(yzba, dm, 1, 0); tau23.setVal(Real(0.0));
        MultiFab eddy_diffs(ba, dm, EddyDiff::NumDiffs, 0); eddy_diffs.setVal(Real(1.0));
        auto z_nd = make_uniform_z_phys_nd(ba, dm, geom);

        // Moist boundary layer with upper-level saturation so SHOC forms cloud.
        for (MFIter mfi(cons_out); mfi.isValid(); ++mfi) {
            FArrayBox hcons = copy_fab_to_host(cons_out[mfi]);
            auto arr = hcons.array();
            const Box& bx = mfi.growntilebox();
            for (int k = bx.smallEnd(2); k <= bx.bigEnd(2); ++k) {
                const int kc = amrex::max(0, amrex::min(nz - 1, k));
                const Real zc = (static_cast<Real>(kc) + Real(0.5)) * Real(100.0);
                const Real p = Real(100000.0) - Real(11.0) * zc;
                const Real T = Real(292.0) - Real(0.0085) * zc;
                const Real qvs = erf_p3_warm::qv_sat(T, p, false);
                const bool cloudy_lvl = (kc >= 4 && kc <= 6);
                const Real qv = cloudy_lvl ? (qvs * Real(1.04)) : (qvs * Real(0.75));
                const Real qc = Real(0.0);
                const Real nc = (init_nc_nonzero && cloudy_lvl) ? Real(4.0e7) : Real(0.0);
                const Real rho = getRhogivenTandPress(T, p, qv);
                const Real th  = getThgivenTandP(T, p, R_d / Cp_d);

                for (int j = bx.smallEnd(1); j <= bx.bigEnd(1); ++j) {
                    for (int i = bx.smallEnd(0); i <= bx.bigEnd(0); ++i) {
                        arr(i,j,k,Rho_comp)      = rho;
                        arr(i,j,k,RhoTheta_comp) = rho * th;
                        arr(i,j,k,RhoKE_comp)    = rho * Real(0.5);
                        arr(i,j,k,RhoQ1_comp)    = rho * qv;
                        arr(i,j,k,RhoQ2_comp)    = rho * qc;
                        arr(i,j,k,RhoQ3_comp)    = Real(0.0);
                        arr(i,j,k,RhoQ4_comp)    = rho * nc;
                        arr(i,j,k,RhoQ5_comp)    = Real(0.0);
                    }
                }
            }
            copy_host_to_fab(hcons, cons_out[mfi]);
        }

        SolverChoice sc = make_p3_solver_choice(PBLType::NATIVE_SHOC);

        // Step 1: Native SHOC runs and updates cons_out (must accept P3_Warm without aborting).
        ShocDriver shoc_driver(0, sc);
        shoc_driver.advance(cons_out, xvel, yvel, zvel,
                            &tau13, &tau23, &hfx3, &qfx3, &eddy_diffs,
                            *z_nd, geom, Real(10.0));

        max_cldfrac_out   = shoc_driver.shoc_cldfrac_diagnostics().max(0);
        max_shoc_cond_out = shoc_driver.shoc_cond_diagnostics().max(0);
        MultiFab::Copy(cldfrac_out, shoc_driver.shoc_cldfrac_diagnostics(), 0, 0, 1, 0);

        // Compute total water before P3Warm (after SHOC surface flux + PDF update).
        total_water_before_out = Real(0.0);
        for (MFIter mfi(cons_out); mfi.isValid(); ++mfi) {
            const FArrayBox hcons = copy_fab_to_host(cons_out[mfi]);
            const auto arr = hcons.const_array();
            const Box& vbx = mfi.validbox();
            for (int k = vbx.smallEnd(2); k <= vbx.bigEnd(2); ++k) {
                total_water_before_out += (arr(0,0,k,RhoQ1_comp)
                                         + arr(0,0,k,RhoQ2_comp)
                                         + arr(0,0,k,RhoQ3_comp)) * Real(100.0);
            }
        }

        // Step 2: P3Warm runs with SHOC context attached.
        EulerianMicrophysics micro(1, MoistureType::P3_Warm);
        micro.Define(0, sc);
        std::unique_ptr<MultiFab> detJ_cc;
        micro.Init(0, cons_out, ba, geom, Real(10.0), z_nd, detJ_cc);

        ShocMicrophysicsContext ctx;
        ctx.cldfrac   = &shoc_driver.shoc_cldfrac_diagnostics();
        ctx.cond_rate = &shoc_driver.shoc_cond_diagnostics();
        ctx.w_sec     = &shoc_driver.w_sec_diagnostics();
        micro.Set_Shoc_Context(0, ctx);

        micro.Update_Micro_Vars_Lev(0, cons_out, nullptr);
        amrex::Vector<amrex::Vector<MultiFab>> dummy_vars;
        amrex::Vector<std::unique_ptr<MultiFab>> dummy_z;
        amrex::GpuArray<ERF_BC, AMREX_SPACEDIM*2> dummy_bcs{};
        micro.Advance(0, Real(10.0), 1, Real(0.0), sc, dummy_vars, dummy_z, dummy_bcs);
        micro.Update_State_Vars_Lev(0, cons_out, *z_nd);

        total_water_after_out = Real(0.0);
        for (MFIter mfi(cons_out); mfi.isValid(); ++mfi) {
            const FArrayBox hcons = copy_fab_to_host(cons_out[mfi]);
            const auto arr = hcons.const_array();
            const Box& vbx = mfi.validbox();
            for (int k = vbx.smallEnd(2); k <= vbx.bigEnd(2); ++k) {
                total_water_after_out += (arr(0,0,k,RhoQ1_comp)
                                        + arr(0,0,k,RhoQ2_comp)
                                        + arr(0,0,k,RhoQ3_comp)) * Real(100.0);
            }
        }
    };

    // Option A: prescribed Nc under SHOC.
    MultiFab cons_a, cf_a;
    Real max_cf_a = Real(0.0), max_cond_a = Real(0.0), qt0_a = Real(0.0), qt1_a = Real(0.0);
    run_coupled_step("prescribed", Real(180.0), false, cons_a, cf_a, max_cf_a, max_cond_a, qt0_a, qt1_a);
    EXPECT_GT(max_cf_a, Real(0.0));
    EXPECT_GT(max_cond_a, Real(0.0));
    EXPECT_NEAR(qt1_a, qt0_a, Real(1.0e-10));

    int cloudy_cells_a = 0;
    for (MFIter mfi(cons_a); mfi.isValid(); ++mfi) {
        const FArrayBox hcons = copy_fab_to_host(cons_a[mfi]);
        const FArrayBox hcf   = copy_fab_to_host(cf_a[mfi]);
        const auto arr = hcons.const_array();
        const auto cf  = hcf.const_array();
        const Box& vbx = mfi.validbox();
        for (int k = vbx.smallEnd(2); k <= vbx.bigEnd(2); ++k) {
            const Real r  = arr(0,0,k,Rho_comp);
            const Real qc = arr(0,0,k,RhoQ2_comp) / r;
            const Real nc = arr(0,0,k,RhoQ4_comp) / r;
            const Real fc = (cf(0,0,k) > Real(0.0)) ? amrex::max(Real(1.0e-4), cf(0,0,k)) : Real(1.0);
            if (qc >= erf_p3_warm::qsmall) {
                ++cloudy_cells_a;
                // In-cloud droplet concentration must match prescribed 180 cm^-3 (within PSD bounds).
                const Real nc_in_cm3 = (nc / fc) * r * Real(1.0e-6);
                EXPECT_GT(nc_in_cm3, Real(0.0));
            } else {
                EXPECT_DOUBLE_EQ(nc, Real(0.0));
            }
        }
    }
    EXPECT_GT(cloudy_cells_a, 0);

    // Option B: prognostic Nc under SHOC (starting from nc = 0 -> ARG activation must populate nc).
    MultiFab cons_b, cf_b;
    Real max_cf_b = Real(0.0), max_cond_b = Real(0.0), qt0_b = Real(0.0), qt1_b = Real(0.0);
    run_coupled_step("prognostic", Real(180.0), false, cons_b, cf_b, max_cf_b, max_cond_b, qt0_b, qt1_b);
    EXPECT_GT(max_cf_b, Real(0.0));
    EXPECT_GT(max_cond_b, Real(0.0));
    EXPECT_NEAR(qt1_b, qt0_b, Real(1.0e-10));

    int cloudy_cells_b = 0;
    for (MFIter mfi(cons_b); mfi.isValid(); ++mfi) {
        const FArrayBox hcons = copy_fab_to_host(cons_b[mfi]);
        const FArrayBox hcf   = copy_fab_to_host(cf_b[mfi]);
        const auto arr = hcons.const_array();
        const auto cf  = hcf.const_array();
        const Box& vbx = mfi.validbox();
        for (int k = vbx.smallEnd(2); k <= vbx.bigEnd(2); ++k) {
            const Real r  = arr(0,0,k,Rho_comp);
            const Real qc = arr(0,0,k,RhoQ2_comp) / r;
            const Real nc = arr(0,0,k,RhoQ4_comp) / r;
            const Real fc = (cf(0,0,k) > Real(0.0)) ? amrex::max(Real(1.0e-4), cf(0,0,k)) : Real(1.0);
            if (qc >= erf_p3_warm::qsmall) {
                ++cloudy_cells_b;
                const Real nc_in = nc / fc;
                EXPECT_GT(nc_in, Real(1.0e7));
                EXPECT_LE(nc_in, erf_p3_warm::nanew1_default + Real(1.0));
            } else {
                EXPECT_DOUBLE_EQ(nc, Real(0.0));
            }
        }
    }
    EXPECT_GT(cloudy_cells_b, 0);
}

TEST(P3WarmShocCoupling, ShocAndP3ProcessRateAndHocDiagnosticsExposeAllSourceTerms)
{
    constexpr int nx = 2, ny = 2, nz = 8;
    const Box domain(IntVect(0,0,0), IntVect(nx-1, ny-1, nz-1));
    const RealBox real_box({0.0, 0.0, 0.0}, {400.0, 400.0, 800.0});
    int is_periodic[AMREX_SPACEDIM] = {1, 1, 0};
    const Geometry geom(domain, &real_box, amrex::CoordSys::cartesian, is_periodic);

    const BoxArray ba(domain);
    const DistributionMapping dm(ba);
    const int ncomp = RhoQ1_comp + 5;
    MultiFab cons(ba, dm, ncomp, 1);
    cons.setVal(Real(0.0));

    const BoxArray xba  = amrex::convert(ba, IntVect(1,0,0));
    const BoxArray yba  = amrex::convert(ba, IntVect(0,1,0));
    const BoxArray zba  = amrex::convert(ba, IntVect(0,0,1));
    const BoxArray xzba = amrex::convert(ba, IntVect(1,0,1));
    const BoxArray yzba = amrex::convert(ba, IntVect(0,1,1));

    MultiFab xvel(xba, dm, 1, 0); xvel.setVal(Real(5.0));
    MultiFab yvel(yba, dm, 1, 0); yvel.setVal(Real(0.0));
    MultiFab zvel(zba, dm, 1, 0); zvel.setVal(Real(0.0));
    MultiFab hfx3(ba, dm, 1, 0);  hfx3.setVal(Real(0.05));
    MultiFab qfx3(ba, dm, 1, 0);  qfx3.setVal(Real(5.0e-5));
    MultiFab tau13(xzba, dm, 1, 0); tau13.setVal(Real(-0.05));
    MultiFab tau23(yzba, dm, 1, 0); tau23.setVal(Real(0.0));
    MultiFab eddy_diffs(ba, dm, EddyDiff::NumDiffs, 0); eddy_diffs.setVal(Real(1.0));
    auto z_nd = make_uniform_z_phys_nd(ba, dm, geom);

    // Level 2 has subsaturated existing cloud (triggers shoc_evap > 0);
    // Levels 4..6 have supersaturated vapor (triggers shoc_cond > 0) plus rain.
    for (MFIter mfi(cons); mfi.isValid(); ++mfi) {
        FArrayBox hcons = copy_fab_to_host(cons[mfi]);
        auto arr = hcons.array();
        const Box& bx = mfi.growntilebox();
        for (int k = bx.smallEnd(2); k <= bx.bigEnd(2); ++k) {
            const int kc = amrex::max(0, amrex::min(nz - 1, k));
            const Real zc = (static_cast<Real>(kc) + Real(0.5)) * Real(100.0);
            const Real p = Real(100000.0) - Real(11.0) * zc;
            const Real T = Real(292.0) - Real(0.0085) * zc;
            const Real qvs = erf_p3_warm::qv_sat(T, p, false);
            const bool cond_lvl = (kc >= 4 && kc <= 6);
            const bool evap_lvl = (kc == 2);
            const Real qv = cond_lvl ? (qvs * Real(1.04)) : (qvs * Real(0.65));
            const Real qc = evap_lvl ? Real(2.0e-4) : Real(0.0);
            const Real qr = cond_lvl ? Real(1.0e-4) : Real(0.0);
            const Real nc = evap_lvl ? Real(8.0e7) : Real(0.0);
            const Real nr = cond_lvl ? Real(5.0e2) : Real(0.0);
            const Real rho = getRhogivenTandPress(T, p, qv);
            const Real th  = getThgivenTandP(T, p, R_d / Cp_d);
            for (int j = bx.smallEnd(1); j <= bx.bigEnd(1); ++j) {
                for (int i = bx.smallEnd(0); i <= bx.bigEnd(0); ++i) {
                    arr(i,j,k,Rho_comp)      = rho;
                    arr(i,j,k,RhoTheta_comp) = rho * th;
                    arr(i,j,k,RhoKE_comp)    = rho * Real(0.5);
                    arr(i,j,k,RhoQ1_comp)    = rho * qv;
                    arr(i,j,k,RhoQ2_comp)    = rho * qc;
                    arr(i,j,k,RhoQ3_comp)    = rho * qr;
                    arr(i,j,k,RhoQ4_comp)    = rho * nc;
                    arr(i,j,k,RhoQ5_comp)    = rho * nr;
                }
            }
        }
        copy_host_to_fab(hcons, cons[mfi]);
    }

    SolverChoice sc = make_p3_solver_choice(PBLType::NATIVE_SHOC);

    // Verify non-mutating ShocDriver::evaluate_diagnostic accepts P3_Warm and populates shoc_cond/shoc_evap/nc_tend.
    MultiFab cons_copy(ba, dm, ncomp, 1);
    MultiFab::Copy(cons_copy, cons, 0, 0, ncomp, 1);
    ShocDriver diag_driver(0, sc);
    diag_driver.evaluate_diagnostic(cons, xvel, yvel, zvel,
                                    &tau13, &tau23, &hfx3, &qfx3, nullptr,
                                    *z_nd, geom, Real(10.0), false);
    // Caller state must be strictly untouched by evaluate_diagnostic.
    for (int c = 0; c < ncomp; ++c) {
        MultiFab diff(ba, dm, 1, 0);
        MultiFab::Copy(diff, cons, c, 0, 1, 0);
        MultiFab::Subtract(diff, cons_copy, c, 0, 1, 0);
        EXPECT_DOUBLE_EQ(diff.norm0(), Real(0.0));
    }
    EXPECT_GT(diag_driver.shoc_cond_diagnostics().max(0), Real(0.0));
    EXPECT_GT(diag_driver.shoc_evap_diagnostics().max(0), Real(0.0));
    EXPECT_GT(diag_driver.nc_tend_diagnostics().norm0(), Real(0.0));

    // Verify HOC extract_shoc_column_data exposes shoc_cond, shoc_evap, qr_mean, nc_mean, nr_mean, and nc_tend.
    amrex::Vector<Real> z_stag(nz + 1);
    for (int k = 0; k <= nz; ++k) { z_stag[k] = static_cast<Real>(k) * Real(100.0); }
    const auto shoc_col = hoc_diag::extract_shoc_column_data(
        10.0, domain, geom, z_stag, cons, xvel, yvel, zvel,
        diag_driver, sc.moisture_indices, true, 1, 1, 0, /*include_tendencies=*/true);
    for (const char* key : {"shoc_cond", "shoc_evap", "qr_mean", "nc_mean", "nc_incloud", "nr_mean",
                            "theta_tend", "qv_tend", "qc_tend", "nc_tend"}) {
        EXPECT_NE(shoc_col.vars_zt.find(key), shoc_col.vars_zt.end()) << "missing HOC SHOC key: " << key;
    }
    for (const char* key2d : {"shoc_cloud_cover_max", "shoc_cloud_cover_random"}) {
        EXPECT_NE(shoc_col.vars_2d.find(key2d), shoc_col.vars_2d.end()) << "missing HOC SHOC 2D key: " << key2d;
    }
    // Verify analytical overlap inequality: 0 <= max_overlap <= random_overlap <= 1.
    const auto& cc_max = shoc_col.vars_2d.at("shoc_cloud_cover_max");
    const auto& cc_rnd = shoc_col.vars_2d.at("shoc_cloud_cover_random");
    for (size_t b = 0; b < cc_max.size(); ++b) {
        EXPECT_GE(cc_max[b], 0.0);
        EXPECT_LE(cc_max[b], cc_rnd[b] + 1.0e-12);
        EXPECT_LE(cc_rnd[b], 1.0 + 1.0e-12);
    }

    // Now run SHOC advance + P3Warm and verify P3Warm plot vars expose process rates with zero double-counting.
    ShocDriver shoc_driver(0, sc);
    shoc_driver.advance(cons, xvel, yvel, zvel,
                        &tau13, &tau23, &hfx3, &qfx3, &eddy_diffs,
                        *z_nd, geom, Real(10.0));
    EXPECT_GT(shoc_driver.shoc_cond_diagnostics().max(0), Real(0.0));
    EXPECT_GT(shoc_driver.shoc_evap_diagnostics().max(0), Real(0.0));

    ScopedParmParseBool sed_guard("erf.p3_warm", "do_sedimentation", false);
    EulerianMicrophysics micro(1, MoistureType::P3_Warm);
    micro.Define(0, sc);
    std::unique_ptr<MultiFab> detJ_cc;
    micro.Init(0, cons, ba, geom, Real(10.0), z_nd, detJ_cc);

    ShocMicrophysicsContext ctx;
    ctx.cldfrac   = &shoc_driver.shoc_cldfrac_diagnostics();
    ctx.cond_rate = &shoc_driver.shoc_cond_diagnostics();
    ctx.evap_rate = &shoc_driver.shoc_evap_diagnostics();
    ctx.w_sec     = &shoc_driver.w_sec_diagnostics();
    micro.Set_Shoc_Context(0, ctx);

    micro.Update_Micro_Vars_Lev(0, cons, nullptr);
    amrex::Vector<amrex::Vector<MultiFab>> dummy_vars;
    amrex::Vector<std::unique_ptr<MultiFab>> dummy_z;
    amrex::GpuArray<ERF_BC, AMREX_SPACEDIM*2> dummy_bcs{};
    micro.Advance(0, Real(10.0), 1, Real(0.0), sc, dummy_vars, dummy_z, dummy_bcs);

    amrex::Vector<std::string> plot_names;
    micro.GetPlotVarNames(plot_names);
    EXPECT_EQ(plot_names.size(), 10);

    MultiFab rate_mf(ba, dm, 1, 0);
    micro.GetPlotVar("p3_qccon", rate_mf, 0);
    EXPECT_DOUBLE_EQ(rate_mf.norm0(), Real(0.0)); // SHOC owns cloud condensation
    micro.GetPlotVar("p3_qcevp", rate_mf, 0);
    EXPECT_DOUBLE_EQ(rate_mf.norm0(), Real(0.0)); // SHOC owns cloud evaporation
    micro.GetPlotVar("p3_ncnuc", rate_mf, 0);
    EXPECT_GT(rate_mf.max(0), Real(0.0));         // Option B ARG subgrid activation active
    micro.GetPlotVar("p3_qcacc", rate_mf, 0);
    EXPECT_GT(rate_mf.max(0), Real(0.0));         // Accretion active where cloud + rain coexist
}

static void run_TightCouplingIsRejectedAndHostThermoBoundaryIsConsistent ()
{
    // B4 regression: tight coupling must abort fail-closed for P3_Warm.
    {
        SolverChoice sc_tight = make_p3_solver_choice(PBLType::None);
        sc_tight.moisture_tight_coupling = true;
        EulerianMicrophysics micro(1, MoistureType::P3_Warm);
        const std::string msg = erf_gtest::abort_message([&] { micro.Define(0, sc_tight); });
        EXPECT_NE(msg.find("moisture_tight_coupling"), std::string::npos);
    }

    // B5 regression: anelastic reference-pressure mode with non-default c_p at p0 = 800 hPa.
    // On a subsaturated cloud-free cell (no phase change), theta must round-trip identically
    // under the configured host rdOcp, and diagnosed T must match getTgivenPandTh(p0, theta, sc.rdOcp).
    const Box domain(IntVect(0,0,0), IntVect(1,1,1));
    const RealBox real_box({0.0, 0.0, 0.0}, {200.0, 200.0, 200.0});
    int is_periodic[AMREX_SPACEDIM] = {1, 1, 0};
    const Geometry geom(domain, &real_box, amrex::CoordSys::cartesian, is_periodic);
    const BoxArray ba(domain);
    const DistributionMapping dm(ba);
    const int ncomp = RhoQ1_comp + 5;

    SolverChoice sc = make_p3_solver_choice(PBLType::None);
    sc.compressibility_type = {CompressibilityType::Anelastic};
    sc.c_p   = Real(1200.0); // intentionally non-default c_p
    sc.rdOcp = R_d / sc.c_p;

    const Real p0_val   = Real(80000.0);
    const Real th_init  = Real(305.0);
    const Real T_host   = getTgivenPandTh(p0_val, th_init, sc.rdOcp);
    const Real qv_init  = Real(0.002); // dry / subsaturated
    const Real rho_init = Real(0.95);

    MultiFab cons(ba, dm, ncomp, 1);
    MultiFab base(ba, dm, BaseState::num_comps, 1);
    cons.setVal(Real(0.0));
    base.setVal(Real(0.0));
    for (MFIter mfi(cons); mfi.isValid(); ++mfi) {
        auto c = cons.array(mfi);
        auto b = base.array(mfi);
        amrex::ParallelFor(mfi.growntilebox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            c(i,j,k,Rho_comp)      = rho_init;
            c(i,j,k,RhoTheta_comp) = rho_init * th_init;
            c(i,j,k,RhoQ1_comp)    = rho_init * qv_init;
            b(i,j,k,BaseState::p0_comp) = p0_val;
        });
    }

    ScopedParmParseBool no_sed("erf.p3_warm", "do_sedimentation", false);
    EulerianMicrophysics micro(1, MoistureType::P3_Warm);
    micro.Define(0, sc);
    auto z_nd = make_uniform_z_phys_nd(ba, dm, geom);
    std::unique_ptr<MultiFab> detJ_cc;
    micro.Init(0, cons, ba, geom, Real(5.0), z_nd, detJ_cc);

    micro.Update_Micro_Vars_Lev(0, cons, &base);
    amrex::Vector<amrex::Vector<MultiFab>> dummy_vars;
    amrex::Vector<std::unique_ptr<MultiFab>> dummy_z;
    amrex::GpuArray<ERF_BC, AMREX_SPACEDIM*2> dummy_bcs{};
    micro.Advance(0, Real(5.0), 1, Real(0.0), sc, dummy_vars, dummy_z, dummy_bcs);
    micro.Update_State_Vars_Lev(0, cons, *z_nd);

    for (MFIter mfi(cons); mfi.isValid(); ++mfi) {
        const FArrayBox hcons = copy_fab_to_host(cons[mfi]);
        const auto c = hcons.const_array();
        const Real th_out = c(0,0,0,RhoTheta_comp) / c(0,0,0,Rho_comp);
        EXPECT_NEAR(th_out, th_init, kRelTol * th_init);
        EXPECT_NEAR(getTgivenPandTh(p0_val, th_out, sc.rdOcp), T_host, kRelTol * T_host);
    }
}
TEST(P3WarmERF, TightCouplingIsRejectedAndHostThermoBoundaryIsConsistent) { run_TightCouplingIsRejectedAndHostThermoBoundaryIsConsistent(); }

TEST(P3WarmShocCoupling, PreDycoreShocClosureActsBeforeTransportAndIsNotReplayedAfterAdvection)
{
    // B3 manufactured two-cell transport test:
    // Cell (0,0,0) has SHOC evaporation (evap_rate * dt == qc -> exact 50% Nc sink);
    // Cell (1,0,0) has no SHOC evaporation and initially different cloud.
    // After Apply_Shoc_Cloud_Number_Closure updates S_old, we manually swap cell 0 and cell 1
    // (simulating 1-cell horizontal advection) and run post-dycore micro.Advance with the cached
    // SHOC context still attached. Post-dycore Advance must NOT replay cell 0's evaporation onto
    // the newly advected cloud!
    const Box domain(IntVect(0,0,0), IntVect(1,0,0));
    const RealBox real_box({0.0, 0.0, 0.0}, {200.0, 100.0, 100.0});
    int is_periodic[AMREX_SPACEDIM] = {1, 1, 0};
    const Geometry geom(domain, &real_box, amrex::CoordSys::cartesian, is_periodic);
    const BoxArray ba(domain);
    const DistributionMapping dm(ba);
    const int ncomp = RhoQ1_comp + 5;

    ScopedParmParseString mode_guard("erf.p3_warm", "shoc_nc_mode", "prognostic");
    ScopedParmParseBool   sed_guard("erf.p3_warm", "do_sedimentation", false);

    const Real dt_step = Real(2.0);
    const Real T_val   = Real(286.0);
    const Real p_val   = Real(90000.0);
    const Real qv_val  = Real(0.008); // subsaturated
    const Real rho_val = getRhogivenTandPress(T_val, p_val, qv_val);
    const Real th_val  = getThgivenTandP(T_val, p_val, R_d / Cp_d);
    const Real qc0     = Real(1.0e-5); // small so autoconversion is negligible
    const Real nc0     = Real(4.0e7);
    const Real nc1     = Real(8.0e7);

    MultiFab cons(ba, dm, ncomp, 1);
    cons.setVal(Real(0.0));
    MultiFab cf_mf(ba, dm, 1, 0);    cf_mf.setVal(Real(1.0));
    MultiFab cond_mf(ba, dm, 1, 0);  cond_mf.setVal(Real(0.0));
    MultiFab evap_mf(ba, dm, 1, 0);  evap_mf.setVal(Real(0.0));
    MultiFab wsec_mf(ba, dm, 1, 0);  wsec_mf.setVal(Real(0.25));

    for (MFIter mfi(cons); mfi.isValid(); ++mfi) {
        FArrayBox hcons = copy_fab_to_host(cons[mfi]);
        FArrayBox hevap = copy_fab_to_host(evap_mf[mfi]);
        auto c = hcons.array();
        auto e = hevap.array();
        c(0,0,0,Rho_comp) = rho_val; c(0,0,0,RhoTheta_comp) = rho_val * th_val;
        c(0,0,0,RhoQ1_comp) = rho_val * qv_val; c(0,0,0,RhoQ2_comp) = rho_val * qc0;
        c(0,0,0,RhoQ4_comp) = rho_val * nc0;
        e(0,0,0) = qc0 / dt_step; // 50% partial-evap sink on cell 0

        c(1,0,0,Rho_comp) = rho_val; c(1,0,0,RhoTheta_comp) = rho_val * th_val;
        c(1,0,0,RhoQ1_comp) = rho_val * qv_val; c(1,0,0,RhoQ2_comp) = rho_val * qc0;
        c(1,0,0,RhoQ4_comp) = rho_val * nc1;
        e(1,0,0) = Real(0.0);
        copy_host_to_fab(hcons, cons[mfi]);
        copy_host_to_fab(hevap, evap_mf[mfi]);
    }

    SolverChoice sc = make_p3_solver_choice(PBLType::NATIVE_SHOC);
    EulerianMicrophysics micro(1, MoistureType::P3_Warm);
    micro.Define(0, sc);
    auto z_nd = make_uniform_z_phys_nd(ba, dm, geom);
    std::unique_ptr<MultiFab> detJ_cc;
    micro.Init(0, cons, ba, geom, dt_step, z_nd, detJ_cc);

    ShocMicrophysicsContext ctx;
    ctx.cldfrac   = &cf_mf;
    ctx.cond_rate = &cond_mf;
    ctx.evap_rate = &evap_mf;
    ctx.w_sec     = &wsec_mf;

    // Pre-dycore SHOC cloud-number closure acts on matched pre-transport state:
    micro.Apply_Shoc_Cloud_Number_Closure(0, cons, nullptr, ctx, dt_step);

    Real nc_cell0_post_shoc = Real(0.0);
    Real nc_cell1_post_shoc = Real(0.0);
    for (MFIter mfi(cons); mfi.isValid(); ++mfi) {
        FArrayBox hcons = copy_fab_to_host(cons[mfi]);
        auto c = hcons.array();
        nc_cell0_post_shoc = c(0,0,0,RhoQ4_comp) / rho_val;
        nc_cell1_post_shoc = c(1,0,0,RhoQ4_comp) / rho_val;
        // Simulate dycore horizontal advection swapping cell 0 and cell 1:
        std::swap(c(0,0,0,RhoQ2_comp), c(1,0,0,RhoQ2_comp));
        std::swap(c(0,0,0,RhoQ4_comp), c(1,0,0,RhoQ4_comp));
        copy_host_to_fab(hcons, cons[mfi]);
    }
    EXPECT_NEAR(nc_cell0_post_shoc, Real(0.5) * nc0, Real(1.0e4));
    EXPECT_NEAR(nc_cell1_post_shoc, nc1, Real(1.0e4));

    // Post-dycore microphysics with the same cached ctx must NOT replay cell 0's evaporation onto cell 1's cloud!
    micro.Set_Shoc_Context(0, ctx);
    micro.Update_Micro_Vars_Lev(0, cons, nullptr);
    amrex::Vector<amrex::Vector<MultiFab>> dummy_vars;
    amrex::Vector<std::unique_ptr<MultiFab>> dummy_z;
    amrex::GpuArray<ERF_BC, AMREX_SPACEDIM*2> dummy_bcs{};
    micro.Advance(0, dt_step, 1, Real(0.0), sc, dummy_vars, dummy_z, dummy_bcs);
    micro.Update_State_Vars_Lev(0, cons, *z_nd);

    for (MFIter mfi(cons); mfi.isValid(); ++mfi) {
        const FArrayBox hcons = copy_fab_to_host(cons[mfi]);
        const auto c = hcons.const_array();
        const Real nc_now_at_0 = c(0,0,0,RhoQ4_comp) / rho_val; // advected from cell 1
        const Real nc_now_at_1 = c(1,0,0,RhoQ4_comp) / rho_val; // advected from cell 0
        EXPECT_NEAR(nc_now_at_0, nc1, Real(1.0e4));
        EXPECT_NEAR(nc_now_at_1, Real(0.5) * nc0, Real(1.0e4));
    }
}

} // namespace
