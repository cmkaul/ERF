// Unit tests for conservative vapor-borrowing moisture positivity repair
// (ERF_MoistPositivity.H / ERF_ScalarLimitPost.H):
// 1. Anelastic SatAdj repair conserves rho*qt and rho*theta_l to machine precision
//    and matches SatAdj::AdjustSatAdjCell's internal negative-qc repair identically.
// 2. Mixed-phase SAM repairs negative liquid (qc, qr) with lcond and negative ice
//    (qi, qs, qg) with lsub, conserving rho*qt and ice-liquid potential temperature.
// 3. Two-moment Morrison floors negative number concentrations (nc, ni, nr, ns, ng)
//    at zero without borrowing vapor mass, while repairing negative qc/qr with
//    Morrison's temperature- and vapor-dependent xxlv(T)/cpm(qv).
// 4. MoistNoCondensation borrows vapor mass to conserve rho*qt with zero latent heat.
// 5. Compressible Kessler repairs negative qc/qr using local compressible Exner pi.
// 6. Vapor exhaustion caps borrowed mass + latent heat at available rho*qv >= 0.

#include <cmath>
#include <limits>

#include <AMReX_Arena.H>
#include <AMReX_Box.H>
#include <AMReX_FArrayBox.H>
#include <AMReX_GpuDevice.H>
#include <gtest/gtest.h>

#include "Prob/ERF_HITAnelastic.H"
#include "ERF_MoistPositivity.H"
#include "ERF_SatAdj.H"

using amrex::Box;
using amrex::FArrayBox;
using amrex::IntVect;
using amrex::Real;

namespace {

SolverChoice
make_test_solver_choice (MoistureType mt, CompressibilityType ct)
{
    SolverChoice sc;
    sc.moisture_type = mt;
    sc.moisture_indices = MoistureComponentIndices::from_moisture_model(mt);
    sc.compressibility_type.assign(1, ct);
    sc.c_p = Cp_d;
    sc.rdOcp = RdoCp;
    sc.conservative_moisture_positivity = true;
    return sc;
}

Real
 test_tol (Real scale = Real(1.0))
{
    return Real(64.0) * std::numeric_limits<Real>::epsilon() * scale;
}

} // namespace

TEST(MoistPositivity, AnelasticSatAdjConservesTotalWaterThetaLAndMatchesAdjustSatAdjCell)
{
    const Box bx(IntVect(0, 0, 0), IntVect(0, 0, 0));
    FArrayBox cons_fab(bx, RhoQ2_comp + 1, amrex::The_Pinned_Arena());
    FArrayBox base_fab(bx, BaseState::num_comps, amrex::The_Pinned_Arena());
    cons_fab.setVal<amrex::RunOn::Host>(Real(0.0));
    base_fab.setVal<amrex::RunOn::Host>(Real(0.0));

    const Real p0_pa = Real(98000.0);
    const Real pi0   = getExnergivenP(p0_pa, RdoCp);
    const Real rho   = Real(1.18);
    const Real th_init = Real(289.8);
    const Real qv_init = Real(0.0112);
    const Real qc_init = Real(-0.00035); // dispersive negative cloud-edge overshoot

    auto cons = cons_fab.array();
    auto base = base_fab.array();
    cons(0, 0, 0, Rho_comp)      = rho;
    cons(0, 0, 0, RhoTheta_comp) = rho * th_init;
    cons(0, 0, 0, RhoQ1_comp)    = rho * qv_init;
    cons(0, 0, 0, RhoQ2_comp)    = rho * qc_init;
    base(0, 0, 0, BaseState::p0_comp)  = p0_pa;
    base(0, 0, 0, BaseState::pi0_comp) = pi0;

    const SolverChoice sc = make_test_solver_choice(
        MoistureType::SatAdj, CompressibilityType::Anelastic);
    const MoistPositivityConfig cfg = make_moist_positivity_config(sc, 0, cons_fab.nComp());

    const Real rho_qt_before = cons(0, 0, 0, RhoQ1_comp) + cons(0, 0, 0, RhoQ2_comp);
    const Real rho_thl_before =
        cons(0, 0, 0, RhoTheta_comp) - (lcond / (Cp_d * pi0)) * cons(0, 0, 0, RhoQ2_comp);

    repair_cell_moist_positivity(
        0, 0, 0, cons, base_fab.const_array(), cfg, sc.diffChoice, 2);

    const Real rho_qt_after = cons(0, 0, 0, RhoQ1_comp) + cons(0, 0, 0, RhoQ2_comp);
    const Real rho_thl_after =
        cons(0, 0, 0, RhoTheta_comp) - (lcond / (Cp_d * pi0)) * cons(0, 0, 0, RhoQ2_comp);

    EXPECT_EQ(cons(0, 0, 0, RhoQ2_comp), Real(0.0));
    EXPECT_GT(cons(0, 0, 0, RhoQ1_comp), Real(0.0));
    EXPECT_NEAR(rho_qt_after, rho_qt_before, test_tol(rho_qt_before));
    EXPECT_NEAR(rho_thl_after, rho_thl_before, test_tol(rho_thl_before));

    // Verify exact final state agreement when followed by SatAdj::AdjustSatAdjCell vs.
    // passing the unclipped negative qc directly into SatAdj::AdjustSatAdjCell.
    Real th_repaired   = cons(0, 0, 0, RhoTheta_comp) / rho;
    Real tabs_repaired = getTgivenPandTh(p0_pa, th_repaired, RdoCp);
    Real qv_repaired   = cons(0, 0, 0, RhoQ1_comp) / rho;
    Real qc_repaired   = cons(0, 0, 0, RhoQ2_comp) / rho;
    SatAdj::AdjustSatAdjCell(
        lcond / Cp_d, RdoCp, tabs_repaired, p0_pa * Real(0.01),
        th_repaired, qv_repaired, qc_repaired);

    Real th_direct   = th_init;
    Real tabs_direct = getTgivenPandTh(p0_pa, th_direct, RdoCp);
    Real qv_direct   = qv_init;
    Real qc_direct   = qc_init;
    SatAdj::AdjustSatAdjCell(
        lcond / Cp_d, RdoCp, tabs_direct, p0_pa * Real(0.01),
        th_direct, qv_direct, qc_direct);

    EXPECT_NEAR(th_repaired, th_direct, test_tol(th_direct));
    EXPECT_NEAR(qv_repaired, qv_direct, test_tol(qv_direct));
    EXPECT_NEAR(qc_repaired, qc_direct, test_tol(Real(1.0e-3)));
}

TEST(MoistPositivity, MixedPhaseSAMUsesLiquidAndIceLatentHeats)
{
    const Box bx(IntVect(0, 0, 0), IntVect(0, 0, 0));
    FArrayBox cons_fab(bx, RhoQ6_comp + 1, amrex::The_Pinned_Arena());
    FArrayBox base_fab(bx, BaseState::num_comps, amrex::The_Pinned_Arena());
    cons_fab.setVal<amrex::RunOn::Host>(Real(0.0));
    base_fab.setVal<amrex::RunOn::Host>(Real(0.0));

    const Real pi0 = Real(0.92);
    const Real rho = Real(0.95);
    auto cons = cons_fab.array();
    auto base = base_fab.array();
    cons(0, 0, 0, Rho_comp)      = rho;
    cons(0, 0, 0, RhoTheta_comp) = rho * Real(265.0);
    cons(0, 0, 0, RhoQ1_comp)    = rho * Real(0.0040);  // qv
    cons(0, 0, 0, RhoQ2_comp)    = rho * Real(-1.2e-4); // qc < 0
    cons(0, 0, 0, RhoQ3_comp)    = rho * Real(-0.8e-4); // qi < 0
    cons(0, 0, 0, RhoQ4_comp)    = rho * Real(2.0e-4);  // qr > 0 (unchanged)
    cons(0, 0, 0, RhoQ5_comp)    = rho * Real(-0.5e-4); // qs < 0
    cons(0, 0, 0, RhoQ6_comp)    = rho * Real(0.0);     // qg
    base(0, 0, 0, BaseState::pi0_comp) = pi0;

    const SolverChoice sc = make_test_solver_choice(
        MoistureType::SAM, CompressibilityType::Anelastic);
    const MoistPositivityConfig cfg = make_moist_positivity_config(sc, 0, cons_fab.nComp());

    const Real rho_qt_before =
        cons(0,0,0,RhoQ1_comp) + cons(0,0,0,RhoQ2_comp) + cons(0,0,0,RhoQ3_comp) +
        cons(0,0,0,RhoQ4_comp) + cons(0,0,0,RhoQ5_comp) + cons(0,0,0,RhoQ6_comp);
    const Real rho_thli_before =
        cons(0,0,0,RhoTheta_comp)
        - (lcond / (Cp_d * pi0)) * (cons(0,0,0,RhoQ2_comp) + cons(0,0,0,RhoQ4_comp))
        - (lsub  / (Cp_d * pi0)) * (cons(0,0,0,RhoQ3_comp) + cons(0,0,0,RhoQ5_comp) + cons(0,0,0,RhoQ6_comp));

    repair_cell_moist_positivity(
        0, 0, 0, cons, base_fab.const_array(), cfg, sc.diffChoice, 6);

    const Real rho_qt_after =
        cons(0,0,0,RhoQ1_comp) + cons(0,0,0,RhoQ2_comp) + cons(0,0,0,RhoQ3_comp) +
        cons(0,0,0,RhoQ4_comp) + cons(0,0,0,RhoQ5_comp) + cons(0,0,0,RhoQ6_comp);
    const Real rho_thli_after =
        cons(0,0,0,RhoTheta_comp)
        - (lcond / (Cp_d * pi0)) * (cons(0,0,0,RhoQ2_comp) + cons(0,0,0,RhoQ4_comp))
        - (lsub  / (Cp_d * pi0)) * (cons(0,0,0,RhoQ3_comp) + cons(0,0,0,RhoQ5_comp) + cons(0,0,0,RhoQ6_comp));

    EXPECT_EQ(cons(0,0,0,RhoQ2_comp), Real(0.0));
    EXPECT_EQ(cons(0,0,0,RhoQ3_comp), Real(0.0));
    EXPECT_NEAR(cons(0,0,0,RhoQ4_comp), rho * Real(2.0e-4), test_tol(Real(1.0)));
    EXPECT_EQ(cons(0,0,0,RhoQ5_comp), Real(0.0));
    EXPECT_NEAR(rho_qt_after, rho_qt_before, test_tol(rho_qt_before));
    EXPECT_NEAR(rho_thli_after, rho_thli_before, test_tol(rho_thli_before));
}

TEST(MoistPositivity, MorrisonFloorsNegativeNumberConcentrationsWithoutVaporBorrow)
{
    const Box bx(IntVect(0, 0, 0), IntVect(0, 0, 0));
    FArrayBox cons_fab(bx, RhoQ11_comp + 1, amrex::The_Pinned_Arena());
    FArrayBox base_fab(bx, BaseState::num_comps, amrex::The_Pinned_Arena());
    cons_fab.setVal<amrex::RunOn::Host>(Real(0.0));
    base_fab.setVal<amrex::RunOn::Host>(Real(0.0));

    const Real pi0 = Real(0.98);
    const Real rho = Real(1.15);
    auto cons = cons_fab.array();
    auto base = base_fab.array();
    cons(0, 0, 0, Rho_comp)      = rho;
    cons(0, 0, 0, RhoTheta_comp) = rho * Real(295.0);
    cons(0, 0, 0, RhoQ1_comp)    = rho * Real(0.012);   // qv
    cons(0, 0, 0, RhoQ2_comp)    = rho * Real(-2.0e-4); // qc < 0
    cons(0, 0, 0, RhoQ7_comp)    = Real(-1.5e7);        // nc < 0 (count, not mass!)
    cons(0, 0, 0, RhoQ9_comp)    = Real(-4.0e3);        // nr < 0 (count, not mass!)
    base(0, 0, 0, BaseState::pi0_comp) = pi0;

    const SolverChoice sc = make_test_solver_choice(
        MoistureType::Morrison_NoIce, CompressibilityType::Anelastic);
    const MoistPositivityConfig cfg = make_moist_positivity_config(sc, 0, cons_fab.nComp());

    const Real rho_qt_before = cons(0, 0, 0, RhoQ1_comp) + cons(0, 0, 0, RhoQ2_comp);

    repair_cell_moist_positivity(
        0, 0, 0, cons, base_fab.const_array(), cfg, sc.diffChoice, 11);

    const Real rho_qt_after = cons(0, 0, 0, RhoQ1_comp) + cons(0, 0, 0, RhoQ2_comp);

    EXPECT_EQ(cons(0, 0, 0, RhoQ2_comp), Real(0.0));
    EXPECT_EQ(cons(0, 0, 0, RhoQ7_comp), Real(0.0));
    EXPECT_EQ(cons(0, 0, 0, RhoQ9_comp), Real(0.0));
    // qv decreased ONLY by the 2.0e-4*rho qc mass deficit, NOT by the 1.5e7 number deficit!
    EXPECT_NEAR(rho_qt_after, rho_qt_before, test_tol(rho_qt_before));
}

TEST(MoistPositivity, MoistNoCondensationConservesTotalWaterWithZeroLatentHeating)
{
    const Box bx(IntVect(0, 0, 0), IntVect(0, 0, 0));
    FArrayBox cons_fab(bx, RhoQ2_comp + 1, amrex::The_Pinned_Arena());
    FArrayBox base_fab(bx, BaseState::num_comps, amrex::The_Pinned_Arena());
    cons_fab.setVal<amrex::RunOn::Host>(Real(0.0));
    base_fab.setVal<amrex::RunOn::Host>(Real(0.0));

    auto cons = cons_fab.array();
    cons(0, 0, 0, Rho_comp)      = Real(1.10);
    cons(0, 0, 0, RhoTheta_comp) = Real(330.0);
    cons(0, 0, 0, RhoQ1_comp)    = Real(0.008);
    cons(0, 0, 0, RhoQ2_comp)    = Real(-0.0005);
    base_fab.array()(0, 0, 0, BaseState::pi0_comp) = Real(0.99);

    const SolverChoice sc = make_test_solver_choice(
        MoistureType::MoistNoCondensation, CompressibilityType::Anelastic);
    const MoistPositivityConfig cfg = make_moist_positivity_config(sc, 0, cons_fab.nComp());

    repair_cell_moist_positivity(
        0, 0, 0, cons, base_fab.const_array(), cfg, sc.diffChoice, 2);

    EXPECT_EQ(cons(0, 0, 0, RhoQ2_comp), Real(0.0));
    EXPECT_NEAR(cons(0, 0, 0, RhoQ1_comp), Real(0.0075), test_tol(Real(1.0)));
    EXPECT_EQ(cons(0, 0, 0, RhoTheta_comp), Real(330.0));
}

TEST(MoistPositivity, CompressibleKesslerAndVaporExhaustionStayNonNegative)
{
    const Box bx(IntVect(0, 0, 0), IntVect(1, 0, 0));
    FArrayBox cons_fab(bx, RhoQ3_comp + 1, amrex::The_Pinned_Arena());
    FArrayBox base_fab(bx, BaseState::num_comps, amrex::The_Pinned_Arena());
    cons_fab.setVal<amrex::RunOn::Host>(Real(0.0));
    base_fab.setVal<amrex::RunOn::Host>(Real(0.0));

    auto cons = cons_fab.array();
    // Cell (0,0,0): ample vapor in FullyCompressible mode
    cons(0, 0, 0, Rho_comp)      = Real(1.16);
    cons(0, 0, 0, RhoTheta_comp) = Real(1.16 * 298.0);
    cons(0, 0, 0, RhoQ1_comp)    = Real(1.16 * 0.010);
    cons(0, 0, 0, RhoQ2_comp)    = Real(-1.16 * 0.0002);
    cons(0, 0, 0, RhoQ3_comp)    = Real(-1.16 * 0.0001);

    // Cell (1,0,0): vapor-exhausted edge case (|qc_deficit| > qv_avail)
    cons(1, 0, 0, Rho_comp)      = Real(1.16);
    cons(1, 0, 0, RhoTheta_comp) = Real(1.16 * 298.0);
    cons(1, 0, 0, RhoQ1_comp)    = Real(1.0e-5);
    cons(1, 0, 0, RhoQ2_comp)    = Real(-5.0e-5);
    cons(1, 0, 0, RhoQ3_comp)    = Real(0.0);

    const SolverChoice sc = make_test_solver_choice(
        MoistureType::Kessler, CompressibilityType::FullyCompressible);
    const MoistPositivityConfig cfg = make_moist_positivity_config(sc, 0, cons_fab.nComp());

    const Real qt0_before =
        cons(0,0,0,RhoQ1_comp) + cons(0,0,0,RhoQ2_comp) + cons(0,0,0,RhoQ3_comp);
    const Real rth1_before = cons(1, 0, 0, RhoTheta_comp);
    const Real pi1 = getExnergivenRTh(
        rth1_before, RdoCp, Real(1.0e-5) / Real(1.16));

    repair_cell_moist_positivity(
        0, 0, 0, cons, base_fab.const_array(), cfg, sc.diffChoice, 3);
    repair_cell_moist_positivity(
        1, 0, 0, cons, base_fab.const_array(), cfg, sc.diffChoice, 3);

    const Real qt0_after =
        cons(0,0,0,RhoQ1_comp) + cons(0,0,0,RhoQ2_comp) + cons(0,0,0,RhoQ3_comp);
    EXPECT_NEAR(qt0_after, qt0_before, test_tol(qt0_before));
    EXPECT_GT(cons(0, 0, 0, RhoTheta_comp), Real(1.16 * 298.0));

    // In the vapor-exhausted cell, qv and qc are both cleanly 0, and latent heating
    // corresponds ONLY to the 1.0e-5 borrowed vapor mass (not the 5.0e-5 raw deficit).
    EXPECT_EQ(cons(1, 0, 0, RhoQ1_comp), Real(0.0));
    EXPECT_EQ(cons(1, 0, 0, RhoQ2_comp), Real(0.0));
    const Real expected_rth1 = rth1_before + (L_v / Cp_d) * Real(1.0e-5) / pi1;
    EXPECT_NEAR(cons(1, 0, 0, RhoTheta_comp), expected_rth1, test_tol(expected_rth1));
}

TEST(MoistPositivity, HITAnelasticWarnsOnExcessiveScalarPerturbationOrForcing)
{
    erf_hit_anelastic::Config cfg;
    cfg.active        = true;
    cfg.is_forced_hit = true;
    cfg.has_moisture  = true;
    cfg.theta_0       = Real(289.8);
    cfg.eps_target    = Real(3.2e-4);
    cfg.qv_mean       = Real(0.0110);
    cfg.qt_pert_amp   = Real(7.0e-5);
    cfg.theta_pert_amp = Real(0.06);
    cfg.source_std_qt = Real(4.5e-5);
    cfg.source_std_theta = Real(0.04);

    // Nominal L = 0.24 m chamber R1_partial_cloud parameters: zero false-positive warnings.
    const auto safe = erf_hit_anelastic::diagnose_scalar_negativity_risks(cfg, Real(0.24), true);
    EXPECT_FALSE(safe.qt_init_risk);
    EXPECT_FALSE(safe.qt_forcing_risk);
    EXPECT_FALSE(safe.theta_init_risk);
    EXPECT_FALSE(safe.theta_forcing_risk);

    // Excessive moisture forcing or perturbation flags negativity risk immediately.
    erf_hit_anelastic::Config bad_qt = cfg;
    bad_qt.source_std_qt = Real(1.0e-3);
    EXPECT_TRUE(erf_hit_anelastic::diagnose_scalar_negativity_risks(bad_qt, Real(0.24), true).qt_forcing_risk);

    bad_qt = cfg;
    bad_qt.qt_pert_amp = Real(0.004);
    EXPECT_TRUE(erf_hit_anelastic::diagnose_scalar_negativity_risks(bad_qt, Real(0.24), true).qt_init_risk);

    // Excessive thermal forcing or perturbation flags non-positive theta risk.
    erf_hit_anelastic::Config bad_th = cfg;
    bad_th.source_std_theta = Real(15.0);
    EXPECT_TRUE(erf_hit_anelastic::diagnose_scalar_negativity_risks(bad_th, Real(0.24), true).theta_forcing_risk);
}
