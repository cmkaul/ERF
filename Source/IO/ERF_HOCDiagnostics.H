/**
 * \file ERF_HOCDiagnostics.H
 *
 * Online CLUBB & SHOC higher-order closure (HOC) diagnostics for doubly-periodic
 * idealized ERF simulations. Computes 1st, 2nd, 3rd, and 4th central moments using
 * a numerically stable two-pass GPU centered-moment reduction (eliminating
 * catastrophic cancellation for high-mean fields like theta_l ~ 300 K), native
 * face-centered vertical velocity moments on zm, Mellor saturation-excess / ADG1
 * PDF quantities, conditional cloud/core statistics, microphysics covariances,
 * SGS + total fluxes, resolved budgets, and optional horizontal box-filter
 * coarse-graining written to CF-1.8 NetCDF4.
 */

#ifndef ERF_HOC_DIAGNOSTICS_H_
#define ERF_HOC_DIAGNOSTICS_H_

#include <map>
#include <string>
#include <utility>
#include <vector>

#include <AMReX_Geometry.H>
#include <AMReX_MultiFab.H>
#include <AMReX_REAL.H>
#include <AMReX_Vector.H>

#include "ERF_DataStruct.H"

class ShocDriver;

namespace hoc_diag {

struct HocVariableMeta {
    std::string name;
    std::string units;
    std::string grid;        // "zt", "zm", or "scalar"
    std::string clubb_name;
    std::string shoc_name;
    std::string long_name;
    std::string formula;
};

struct HocShocVarMeta {
    std::string name;
    std::string units;
    std::string grid;        // "zt" or "col2d"
    std::string les_counterpart;
    std::string native_grid; // "zt", "zm_interp_to_zt", or "col2d"
    std::string long_name;
};

struct HocConfig {
    int diag_int = -1;
    amrex::Real diag_per = amrex::Real(-1.0);
    std::string diag_file = "erf_hoc_diagnostics.nc";
    std::vector<int> coarse_blocks;
    amrex::Real qc_threshold = amrex::Real(1.0e-5);
    amrex::Real var_floor = amrex::Real(1.0e-12);
    bool check_consistency = true;

    // Multi-level nested SHOC vs. coarse-grained LES evaluation options
    int diag_level = 0;
    int crse_level = -1; // -1 = auto ((diag_level > 0) ? diag_level - 1 : 0, or 0 for multi-level)
    std::vector<int> diag_levels; // optional multi-level LES source list (mutually exclusive with explicit diag_level)
    int diag_margin = 0; // coarse-level cells to crop on each horizontal side
    bool shoc_compare = false;
    bool shoc_apriori = false;
    bool shoc_apriori_all_blocks = false; // also evaluate a priori SHOC across extra hoc_coarse_blocks in nested runs
    std::string shoc_apriori_tke_source = "les_total"; // "les_total" or "shoc_carried"

    [[nodiscard]] bool enabled () const noexcept
    {
        return (diag_int > 0) || (diag_per > amrex::Real(0.0));
    }

    [[nodiscard]] std::vector<int> resolved_diag_levels () const
    {
        if (!diag_levels.empty()) { return diag_levels; }
        return {diag_level};
    }

    [[nodiscard]] bool is_multi_level () const noexcept
    {
        return diag_levels.size() > 1;
    }
};

struct HocSgs1D {
    std::vector<double> tau13;
    std::vector<double> tau23;
    std::vector<double> tau33;
    std::vector<double> sgshfx;
    std::vector<double> sgsq1fx;
    std::vector<double> sgsq2fx;
    std::vector<double> ksgs;
    std::vector<double> diss;
};

struct HocSgs3D {
    const amrex::MultiFab* tau13 = nullptr;
    const amrex::MultiFab* tau23 = nullptr;
    const amrex::MultiFab* tau33 = nullptr;
    const amrex::MultiFab* hfx3  = nullptr;
    const amrex::MultiFab* q1fx3 = nullptr;
    const amrex::MultiFab* q2fx3 = nullptr;
    const amrex::MultiFab* diss  = nullptr;
};

struct HocSnapshotData {
    double time_s = 0.0;
    int nx = 0;
    int ny = 0;
    int nz = 0;
    int block_nx = 0;
    int block_ny = 0;
    int nbx = 1;
    int nby = 1;
    int eval_ilo = 0;
    int eval_jlo = 0;
    double qc_threshold = 1.0e-5;
    double var_floor = 1.0e-12;
    std::vector<double> zt;
    std::vector<double> zm;
    std::vector<double> x_blk;
    std::vector<double> y_blk;
    // Row-major indexing: ((bi * nby + bj) * nk + k), where nk = nz (zt) or nz+1 (zm)
    std::map<std::string, std::vector<double>> vars_zt;
    std::map<std::string, std::vector<double>> vars_zm;
    std::map<std::string, double> scalars;
};

struct HocShocColumnData {
    double time_s = 0.0;
    int nbx = 0;
    int nby = 0;
    int nz = 0;
    int crse_ilo = 0;
    int crse_jlo = 0;
    int ref_ratio_x = 1;
    int ref_ratio_y = 1;
    int margin_crse = 0;
    int les_level = -1;
    double dx_eff_m = 0.0;
    double dy_eff_m = 0.0;
    bool include_tendencies = false;
    std::vector<double> zt;
    std::vector<double> zm;
    std::vector<double> x_blk;
    std::vector<double> y_blk;
    // Row-major indexing: ((bi * nby + bj) * nz + k) for vars_zt, (bi * nby + bj) for vars_2d
    std::map<std::string, std::vector<double>> vars_zt;
    std::map<std::string, std::vector<double>> vars_2d;
};

struct HocConsistencySummary {
    bool all_passed = true;
    std::vector<std::string> failures;
};

//! Complete variable metadata catalog matching CLUBB and SHOC names.
const std::vector<HocVariableMeta>& variable_catalog ();

//! Metadata catalog for aligned /shoc_lev0 and /shoc_apriori column variables.
const std::vector<HocShocVarMeta>& shoc_column_catalog ();

/**
 * Compute all CLUBB & SHOC moments on any level over an optional horizontal eval_box
 * using a two-pass GPU centered-moment reduction.
 *
 * Passing block_nx <= 0 (or block_nx == eval_nx) computes the 1D profile over eval_box (nbx = nby = 1).
 * Passing positive divisors block_nx | eval_nx and block_ny | eval_ny computes coarse-grained block moments.
 * When sgs3d is provided, per-block SGS momentum/heat/moisture fluxes and dissipation are computed directly.
 */
HocSnapshotData compute_hoc_snapshot (
    double time_s,
    const amrex::Geometry& geom,
    const amrex::Vector<amrex::Real>& zlevels_stag,
    const amrex::MultiFab& cons,
    const amrex::MultiFab& xvel,
    const amrex::MultiFab& yvel,
    const amrex::MultiFab& zvel,
    const amrex::MultiFab* p_hse,
    const MoistureComponentIndices& mi,
    bool use_moisture,
    bool use_tke,
    int block_nx,
    int block_ny,
    amrex::Real qc_threshold = amrex::Real(1.0e-5),
    amrex::Real var_floor = amrex::Real(1.0e-12),
    const HocSgs1D* sgs = nullptr,
    const amrex::Box& eval_box_in = amrex::Box(),
    const HocSgs3D* sgs3d = nullptr);

/**
 * Conservatively coarse-grain fine-level LES state, face velocities, surface fluxes,
 * and nodal vertical coordinates onto a coarse-grid BoxArray covering crse_box
 * (with ref_ratio_z == 1) for a priori diagnostic SHOC evaluation.
 */
struct CoarsenedLesState {
    amrex::Box crse_box;
    amrex::Geometry crse_geom;
    amrex::BoxArray ba;
    amrex::DistributionMapping dm;
    amrex::MultiFab cons;
    amrex::MultiFab xvel;
    amrex::MultiFab yvel;
    amrex::MultiFab zvel;
    amrex::MultiFab hfx3;
    amrex::MultiFab q1fx3;
    amrex::MultiFab tau13;
    amrex::MultiFab tau23;
    amrex::MultiFab z_phys_nd;
    amrex::MultiFab wthv_seed;
};

CoarsenedLesState coarsen_les_state_to_crse_box (
    const amrex::Box& crse_box,
    const amrex::IntVect& ref_ratio,
    const amrex::Geometry& fine_geom,
    const amrex::MultiFab& fine_cons,
    const amrex::MultiFab& fine_xvel,
    const amrex::MultiFab& fine_yvel,
    const amrex::MultiFab& fine_zvel,
    const amrex::MultiFab* fine_hfx3,
    const amrex::MultiFab* fine_q1fx3,
    const amrex::MultiFab* fine_tau13,
    const amrex::MultiFab* fine_tau23,
    const amrex::MultiFab* crse_z_phys_nd,
    const amrex::MultiFab* fine_z_phys_nd,
    const HocSnapshotData* les_block_stats,
    bool seed_tke_from_les,
    bool has_crse_geom_override = false,
    const amrex::Geometry* crse_geom_override = nullptr);

//! Extract colocated SHOC column diagnostics and coarse mean state over crse_box.
HocShocColumnData extract_shoc_column_data (
    double time_s,
    const amrex::Box& crse_box,
    const amrex::Geometry& crse_geom,
    const amrex::Vector<amrex::Real>& zlevels_stag,
    const amrex::MultiFab& cons,
    const amrex::MultiFab& xvel,
    const amrex::MultiFab& yvel,
    const amrex::MultiFab& zvel,
    const ShocDriver& shoc_driver,
    const MoistureComponentIndices& mi,
    bool use_moisture,
    int ref_ratio_x,
    int ref_ratio_y,
    int margin_crse,
    bool include_tendencies = false,
    amrex::Real var_floor = amrex::Real(1.0e-12),
    bool nc_closure_applied = true);

//! Run runtime moment-realizability and algebraic consistency checks on a single snapshot.
HocConsistencySummary verify_hoc_consistency (
    const HocSnapshotData& res,
    double rtol = 1.0e-10,
    double atol = 1.0e-12,
    bool check_uniform_pressure_thetal_flux = false);

//! Verify exact mean conservation, Law of Total Variance, Covariance, and 3rd Central Moment.
HocConsistencySummary verify_coarse_decomposition (
    const HocSnapshotData& domain_res,
    const HocSnapshotData& block_res,
    double rtol = 1.0e-10,
    double atol = 1.0e-12);

struct HocAprioriTarget {
    std::string key;
    std::string shoc_group;
    std::string les_group;
    std::string chk_name;
    int les_lev = 0;
    int crse_lev = 0;
    amrex::IntVect ref_ratio{1, 1, 1};
    amrex::Box crse_box;
    amrex::Box eval_box;
    bool use_crse_geom = false;
    double dx_eff_m = 0.0;
    double dy_eff_m = 0.0;
};

struct HocExtraCoarseBlock {
    std::string group_name;
    int les_lev = 0;
    int block_nx = 1;
    int block_ny = 1;
    amrex::Box eval_box;
};

struct HocEvaluationPlan {
    int primary_les_lev = 0;
    int crse_lev = 0;
    std::vector<int> les_levels;
    amrex::Box common_crse_box;
    amrex::Box primary_eval_box;
    amrex::IntVect primary_ref_ratio{1, 1, 1};
    bool has_shoc_compare = false;
    std::string shoc_compare_group = "shoc_lev0";
    std::string crse_resolved_group = "shoc_lev0_resolved";
    std::vector<HocAprioriTarget> apriori_targets;
    std::vector<HocExtraCoarseBlock> extra_coarse_blocks;
};

//! Build validated multi-hop / multi-level / multi-filter-scale HOC evaluation plan.
HocEvaluationPlan build_hoc_evaluation_plan (
    const HocConfig& cfg,
    int finest_level,
    const amrex::Vector<amrex::Geometry>& geom,
    const amrex::Vector<amrex::BoxArray>& grids,
    const amrex::Vector<amrex::IntVect>& ref_ratios);

#ifdef ERF_USE_NETCDF
struct HocPreflightCoarseGroup {
    std::string name;
    std::vector<double> x_blk;
    std::vector<double> y_blk;
};

struct HocPreflightShocGroup {
    std::string name;
    int crse_ilo = 0;
    int crse_jlo = 0;
    int ref_ratio_x = 1;
    int ref_ratio_y = 1;
    int margin_crse = 0;
    int les_level = -1;
    double dx_eff_m = 0.0;
    double dy_eff_m = 0.0;
    bool include_tendencies = false;
    std::vector<double> x_blk;
    std::vector<double> y_blk;
};

struct HocPreflightSpec {
    std::vector<double> zt;
    std::vector<double> zm;
    std::map<std::string, std::string> global_attrs;
    std::vector<HocPreflightCoarseGroup> coarse_groups;
    std::vector<HocPreflightShocGroup> shoc_groups;
    bool has_crse_resolved = false;
    std::string crse_resolved_group = "shoc_lev0_resolved";
};

//! Validate an existing HOC NetCDF4 file against expected schema, attributes, coordinates,
//! exact subgroup set, and variable names before any restart truncation or record append.
void validate_hoc_netcdf_preflight (
    const std::string& filename,
    const HocPreflightSpec& spec);

//! Reconcile an existing HOC NetCDF4 file immediately on checkpoint restart, atomically
//! removing any records newer than checkpoint_time even if no new sample is written yet.
void reconcile_hoc_netcdf_on_restart (
    const std::string& filename,
    double checkpoint_time);

//! Write (or append on subsequent steps / restart) one HOC diagnostic record to CF-1.8 NetCDF4.
void write_hoc_netcdf (
    const std::string& filename,
    const HocSnapshotData& domain_res,
    const std::vector<std::pair<std::string, HocSnapshotData>>& coarse_res,
    bool create_new,
    bool is_restart,
    double restart_time,
    const std::map<std::string, std::string>& global_attrs,
    const std::vector<std::pair<std::string, HocShocColumnData>>& shoc_groups = {},
    const HocSnapshotData* crse_resolved = nullptr,
    const std::string& crse_resolved_group = "shoc_lev0_resolved");
#endif

} // namespace hoc_diag

#endif // ERF_HOC_DIAGNOSTICS_H_
