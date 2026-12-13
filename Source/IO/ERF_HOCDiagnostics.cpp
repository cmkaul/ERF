/**
 * \file ERF_HOCDiagnostics.cpp
 */

#include "ERF_HOCDiagnostics.H"

#include <algorithm>
#include <array>
#include <cfenv>
#include <cmath>
#include <cstdio>
#include <limits>
#include <sstream>

#include <AMReX_FileSystem.H>
#include <AMReX_Gpu.H>
#include <AMReX_MFIter.H>
#include <AMReX_MultiFabUtil.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParallelReduce.H>
#include <AMReX_Print.H>

#include "ERF.H"
#include "ERF_Constants.H"
#include "ERF_EOS.H"
#include "ERF_IndexDefines.H"
#include "ERF_MoistUtils.H"
#include "ERF_ShocDriver.H"

#ifdef ERF_USE_NETCDF
#include <netcdf.h>
#endif

namespace hoc_diag {

namespace {

constexpr double kLatentFusion = 3.337e5;
constexpr double kLatentSubl   = static_cast<double>(L_v) + kLatentFusion;
constexpr double kMinTke       = 4.0e-4;

// Pass-1 accumulator indices per (bi, bj, k)
enum P1Idx : int {
    P1_U = 0,
    P1_V,
    P1_W,
    P1_THL,
    P1_TH,
    P1_THV,
    P1_QT,
    P1_QTALL,
    P1_QV,
    P1_QC,
    P1_QI,
    P1_QR,
    P1_NC,
    P1_NR,
    P1_T,
    P1_TL,
    P1_P,
    P1_RHO,
    P1_EXNER,
    P1_SL,
    P1_S,
    P1_PPERT,
    P1_CLOUD_CNT,
    P1_QC_IC_SUM,
    P1_QR_IC_SUM,
    P1_NC_IC_SUM,
    P1_W_IC_SUM,
    P1_RHO_QC,
    P1_RHO_QR,
    P1_KSGS,
    P1_TAU13,
    P1_TAU23,
    P1_TAU33,
    P1_HFX3,
    P1_Q1FX3,
    P1_Q2FX3,
    P1_DISS,
    N_P1
};

// Pass-2 centered moment accumulator indices per (bi, bj, k)
enum P2Idx : int {
    P2_UP2 = 0,
    P2_VP2,
    P2_WP2,
    P2_UPWP,
    P2_VPWP,
    P2_UPVP,
    P2_WPTHLP,
    P2_WPQTP,
    P2_WPQTALLP,
    P2_WPTHVP,
    P2_WPQVP,
    P2_WPQCP,
    P2_WPQIP,
    P2_WPQRP,
    P2_WPTHP,
    P2_THLP2,
    P2_QTP2,
    P2_THLPQTP,
    P2_UPTHLP,
    P2_VPTHLP,
    P2_UPQTP,
    P2_VPQTP,
    P2_WPPP,
    P2_WP3,
    P2_THLP3,
    P2_QTP3,
    P2_WP2THLP,
    P2_WP2QTP,
    P2_WPTHLP2,
    P2_WPQTP2,
    P2_WPTHLPQTP,
    P2_WPTKE,
    P2_WP4,
    P2_SVAR,
    P2_SM3,
    P2_WPS,
    P2_QCP2,
    P2_QRP2,
    P2_NCP2,
    P2_NRP2,
    P2_QCPNCP,
    P2_QRPNRP,
    P2_QCPQRP,
    P2_WPNCP,
    P2_WPNRP,
    P2_CORE_CNT,
    P2_W_CORE_SUM,
    P2_MF_CORE_SUM,
    P2_QC_IC_VAR_SUM,
    N_P2
};

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
double bolton_es_pa (double T_k) noexcept
{
    const double t_c = T_k - 273.15;
    return 611.2 * std::exp((17.67 * t_c) / (t_c + 243.5));
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
double mellor_s (double qt, double T_l, double p) noexcept
{
    const double t_safe = (T_l > 150.0) ? T_l : 150.0;
    const double es = bolton_es_pa(t_safe);
    const double denom = ((p - es) > 1.0) ? (p - es) : 1.0;
    const double eps = static_cast<double>(RdoRv);
    const double q_sl = eps * es / denom;
    const double p_ratio = p / denom;
    const double dqsl_dT = (static_cast<double>(L_v) * q_sl
                            / (static_cast<double>(R_v) * t_safe * t_safe)) * p_ratio;
    const double a_L = 1.0 / (1.0 + (static_cast<double>(L_v) / static_cast<double>(Cp_d)) * dqsl_dT);
    return a_L * (qt - q_sl);
}

inline double safe_skew (double m3, double m2, double var_floor) noexcept
{
    return (m2 > var_floor) ? (m3 / std::pow(m2, 1.5)) : 0.0;
}

inline double safe_kurt (double m4, double m2, double var_floor) noexcept
{
    return (m2 > var_floor) ? (m4 / (m2 * m2)) : 0.0;
}

inline double safe_corr (double cov, double vx, double vy, double var_floor) noexcept
{
    if (vx <= var_floor || vy <= var_floor) { return 0.0; }
    const double denom = std::sqrt(vx * vy);
    if (denom <= 0.0) { return 0.0; }
    const double r = cov / denom;
    return std::max(-1.0, std::min(1.0, r));
}

inline double adg1_weight (double skw) noexcept
{
    return 0.5 * (1.0 - skw / std::sqrt(4.0 + skw * skw));
}

// Compute 2nd-order non-uniform vertical derivative d(f)/dz matching numpy.gradient(..., edge_order=1)
std::vector<double> ddz_profile (const double* f, const std::vector<double>& z)
{
    const int nz = static_cast<int>(z.size());
    std::vector<double> df(nz, 0.0);
    if (nz < 2) { return df; }
    df[0] = (f[1] - f[0]) / (z[1] - z[0]);
    df[nz - 1] = (f[nz - 1] - f[nz - 2]) / (z[nz - 1] - z[nz - 2]);
    for (int k = 1; k < nz - 1; ++k) {
        const double hs = z[k] - z[k - 1];
        const double hd = z[k + 1] - z[k];
        // Second-order Lagrange derivative on non-uniform grid (matches numpy.gradient)
        df[k] = (-hd / (hs * (hs + hd))) * f[k - 1]
              + ((hd - hs) / (hs * hd)) * f[k]
              + (hs / (hd * (hs + hd))) * f[k + 1];
    }
    return df;
}

// Scale- and unit-invariant 3x3 PSD check on the dimensionless correlation matrix R_ij
// over active diagonal entries (> var_floor), checking off-diagonals when a diagonal is inactive.
double min_eigenvalue_corr3x3 (double a11, double a22, double a33,
                               double a12, double a13, double a23,
                               double var_floor, double atol) noexcept
{
    const double d[3] = {a11, a22, a33};
    const double c[3][3] = {
        {a11, a12, a13},
        {a12, a22, a23},
        {a13, a23, a33}
    };
    bool active[3] = {false, false, false};
    int n_act = 0;
    for (int i = 0; i < 3; ++i) {
        if (d[i] < -atol) { return -1.0; }
        if (d[i] > var_floor) {
            active[i] = true;
            ++n_act;
        }
    }
    for (int i = 0; i < 3; ++i) {
        for (int j = i + 1; j < 3; ++j) {
            if (!active[i] || !active[j]) {
                const double bound = std::sqrt(std::max(d[i], 0.0) * std::max(d[j], 0.0));
                if (std::abs(c[i][j]) > bound + atol + 1.0e-9 * bound) {
                    return -1.0;
                }
            }
        }
    }
    if (n_act <= 1) { return 0.0; }

    double A[3][3] = {{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}};
    for (int i = 0; i < 3; ++i) {
        if (!active[i]) { continue; }
        for (int j = i + 1; j < 3; ++j) {
            if (!active[j]) { continue; }
            const double rij = c[i][j] / std::sqrt(d[i] * d[j]);
            A[i][j] = A[j][i] = rij;
        }
    }
    for (int sweep = 0; sweep < 12; ++sweep) {
        const int pairs[3][2] = {{0, 1}, {0, 2}, {1, 2}};
        double max_off = 0.0;
        for (int m = 0; m < 3; ++m) {
            const int p = pairs[m][0];
            const int q = pairs[m][1];
            const double apq = A[p][q];
            max_off = std::max(max_off, std::abs(apq));
            if (std::abs(apq) <= 1.0e-15) { continue; }
            const double tau = (A[q][q] - A[p][p]) / (2.0 * apq);
            const double t = (tau >= 0.0)
                ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
            const double cs = 1.0 / std::sqrt(1.0 + t * t);
            const double sn = t * cs;
            const double app = A[p][p];
            const double aqq = A[q][q];
            A[p][p] = app - t * apq;
            A[q][q] = aqq + t * apq;
            A[p][q] = A[q][p] = 0.0;
            const int r = 3 - p - q;
            const double arp = A[r][p];
            const double arq = A[r][q];
            A[r][p] = A[p][r] = cs * arp - sn * arq;
            A[r][q] = A[q][r] = sn * arp + cs * arq;
        }
        if (max_off <= 1.0e-15) { break; }
    }
    return std::min({A[0][0], A[1][1], A[2][2]});
}

#ifdef ERF_USE_NETCDF
inline void nc_check (int err, const std::string& ctx)
{
    if (err != NC_NOERR) {
        amrex::Abort("ERF_HOCDiagnostics NetCDF error (" + ctx + "): " + std::string(nc_strerror(err)));
    }
}

void define_hoc_group_vars (
    int grp_id,
    int dim_time,
    int dim_zt,
    int dim_zm,
    bool is_coarse,
    int nbx,
    int nby,
    const HocSnapshotData& snap)
{
    int dim_bx = -1, dim_by = -1;
    if (is_coarse) {
        nc_check(nc_def_dim(grp_id, "bx", static_cast<size_t>(nbx), &dim_bx), "def_dim bx");
        nc_check(nc_def_dim(grp_id, "by", static_cast<size_t>(nby), &dim_by), "def_dim by");
        if (!snap.x_blk.empty() && !snap.y_blk.empty()) {
            int v_xb = -1, v_yb = -1;
            nc_check(nc_def_var(grp_id, "x_blk", NC_DOUBLE, 1, &dim_bx, &v_xb), "def_var x_blk");
            nc_check(nc_put_att_text(grp_id, v_xb, "units", 1, "m"), "x_blk units");
            nc_check(nc_def_var(grp_id, "y_blk", NC_DOUBLE, 1, &dim_by, &v_yb), "def_var y_blk");
            nc_check(nc_put_att_text(grp_id, v_yb, "units", 1, "m"), "y_blk units");
        }
    }

    const auto& catalog = variable_catalog();
    std::map<std::string, const HocVariableMeta*> meta_map;
    for (const auto& m : catalog) {
        meta_map[m.name] = &m;
    }

    auto put_meta = [&](int varid, const std::string& name) {
        auto it = meta_map.find(name);
        if (it == meta_map.end()) { return; }
        const HocVariableMeta& m = *it->second;
        nc_check(nc_put_att_text(grp_id, varid, "units", m.units.size(), m.units.c_str()), "att units");
        nc_check(nc_put_att_text(grp_id, varid, "long_name", m.long_name.size(), m.long_name.c_str()), "att long_name");
        if (!m.clubb_name.empty()) {
            nc_check(nc_put_att_text(grp_id, varid, "clubb_name", m.clubb_name.size(), m.clubb_name.c_str()), "att clubb_name");
        }
        if (!m.shoc_name.empty()) {
            nc_check(nc_put_att_text(grp_id, varid, "shoc_name", m.shoc_name.size(), m.shoc_name.c_str()), "att shoc_name");
        }
        if (!m.formula.empty()) {
            nc_check(nc_put_att_text(grp_id, varid, "formula", m.formula.size(), m.formula.c_str()), "att formula");
        }
    };

    for (const auto& kv : snap.vars_zt) {
        int vid = -1;
        if (is_coarse) {
            int dims[4] = {dim_time, dim_bx, dim_by, dim_zt};
            nc_check(nc_def_var(grp_id, kv.first.c_str(), NC_DOUBLE, 4, dims, &vid), "def_var zt coarse " + kv.first);
        } else {
            int dims[2] = {dim_time, dim_zt};
            nc_check(nc_def_var(grp_id, kv.first.c_str(), NC_DOUBLE, 2, dims, &vid), "def_var zt " + kv.first);
        }
        put_meta(vid, kv.first);
    }

    for (const auto& kv : snap.vars_zm) {
        int vid = -1;
        if (is_coarse) {
            int dims[4] = {dim_time, dim_bx, dim_by, dim_zm};
            nc_check(nc_def_var(grp_id, kv.first.c_str(), NC_DOUBLE, 4, dims, &vid), "def_var zm coarse " + kv.first);
        } else {
            int dims[2] = {dim_time, dim_zm};
            nc_check(nc_def_var(grp_id, kv.first.c_str(), NC_DOUBLE, 2, dims, &vid), "def_var zm " + kv.first);
        }
        put_meta(vid, kv.first);
    }

    if (!is_coarse) {
        for (const auto& kv : snap.scalars) {
            int vid = -1;
            int dims[1] = {dim_time};
            nc_check(nc_def_var(grp_id, kv.first.c_str(), NC_DOUBLE, 1, dims, &vid), "def_var scalar " + kv.first);
            put_meta(vid, kv.first);
        }
    }
}

void write_hoc_group_record (
    int grp_id,
    size_t rec_idx,
    bool is_coarse,
    const HocSnapshotData& snap)
{
    for (const auto& kv : snap.vars_zt) {
        int vid = -1;
        nc_check(nc_inq_varid(grp_id, kv.first.c_str(), &vid), "inq_varid " + kv.first);
        if (is_coarse) {
            size_t start[4] = {rec_idx, 0, 0, 0};
            size_t count[4] = {1, static_cast<size_t>(snap.nbx), static_cast<size_t>(snap.nby),
                               static_cast<size_t>(snap.nz)};
            nc_check(nc_put_vara_double(grp_id, vid, start, count, kv.second.data()), "put zt coarse " + kv.first);
        } else {
            size_t start[2] = {rec_idx, 0};
            size_t count[2] = {1, static_cast<size_t>(snap.nz)};
            nc_check(nc_put_vara_double(grp_id, vid, start, count, kv.second.data()), "put zt " + kv.first);
        }
    }
    for (const auto& kv : snap.vars_zm) {
        int vid = -1;
        nc_check(nc_inq_varid(grp_id, kv.first.c_str(), &vid), "inq_varid " + kv.first);
        if (is_coarse) {
            size_t start[4] = {rec_idx, 0, 0, 0};
            size_t count[4] = {1, static_cast<size_t>(snap.nbx), static_cast<size_t>(snap.nby),
                               static_cast<size_t>(snap.nz + 1)};
            nc_check(nc_put_vara_double(grp_id, vid, start, count, kv.second.data()), "put zm coarse " + kv.first);
        } else {
            size_t start[2] = {rec_idx, 0};
            size_t count[2] = {1, static_cast<size_t>(snap.nz + 1)};
            nc_check(nc_put_vara_double(grp_id, vid, start, count, kv.second.data()), "put zm " + kv.first);
        }
    }
    if (!is_coarse) {
        for (const auto& kv : snap.scalars) {
            int vid = -1;
            nc_check(nc_inq_varid(grp_id, kv.first.c_str(), &vid), "inq_varid " + kv.first);
            size_t start[1] = {rec_idx};
            size_t count[1] = {1};
            double val = kv.second;
            nc_check(nc_put_vara_double(grp_id, vid, start, count, &val), "put scalar " + kv.first);
        }
    }
}
#endif

} // anonymous namespace

const std::vector<HocVariableMeta>& variable_catalog ()
{
    static const std::vector<HocVariableMeta> kCatalog = {
        // 1st moments
        {"u_mean", "m s-1", "zt", "um", "u_wind", "Mean zonal wind", "<u_c>"},
        {"v_mean", "m s-1", "zt", "vm", "v_wind", "Mean meridional wind", "<v_c>"},
        {"w_mean_zt", "m s-1", "zt", "wm_zt", "w_zt", "Mean vertical velocity on thermo levels", "<w_c>"},
        {"w_mean_zm", "m s-1", "zm", "wm_zm", "w_zi", "Mean vertical velocity on momentum (face) levels", "<w_f>"},
        {"thetal_mean", "K", "zt", "thlm", "thetal", "Mean liquid-water potential temperature", "<theta_l>"},
        {"theta_mean", "K", "zt", "thvm_ref_theta", "theta", "Mean potential temperature", "<theta>"},
        {"thetav_mean", "K", "zt", "thvm", "thetav", "Mean virtual potential temperature", "<theta_v>"},
        {"qt_mean", "kg kg-1", "zt", "rtm", "qw", "Mean non-precipitating total water mixing ratio", "<q_v+q_c+q_i>"},
        {"qt_all_mean", "kg kg-1", "zt", "rtm_plus_rrm", "qw_all", "Mean total water mixing ratio including rain", "<q_t+q_r>"},
        {"qv_mean", "kg kg-1", "zt", "rvm", "qv", "Mean water vapor mixing ratio", "<q_v>"},
        {"qc_mean", "kg kg-1", "zt", "rcm", "shoc_ql", "Mean cloud liquid water mixing ratio", "<q_c>"},
        {"qi_mean", "kg kg-1", "zt", "rim", "qi", "Mean cloud ice mixing ratio", "<q_i>"},
        {"qr_mean", "kg kg-1", "zt", "rrm", "qr", "Mean rain water mixing ratio", "<q_r>"},
        {"nc_mean", "kg-1", "zt", "Ncm", "nc", "Mean cloud droplet number mixing ratio", "<N_c>"},
        {"nr_mean", "kg-1", "zt", "Nrm", "nr", "Mean raindrop number mixing ratio", "<N_r>"},
        {"T_mean", "K", "zt", "T_in_K", "tabs", "Mean absolute temperature", "<T>"},
        {"Tl_mean", "K", "zt", "Tlm", "Tl", "Mean liquid-water temperature", "<T_l>"},
        {"p_mean", "Pa", "zt", "p_in_Pa", "pres", "Mean pressure", "<p>"},
        {"rho_mean", "kg m-3", "zt", "rho", "rho", "Mean air density", "<rho>"},
        {"exner_mean", "1", "zt", "exner", "exner", "Mean Exner function", "<Pi>"},
        {"sl_mean", "J kg-1", "zt", "slm", "host_dse_l", "Mean liquid-water static energy", "<Cp*T+g*z-Lv*qc>"},
        // 2nd moments
        {"up2", "m2 s-2", "zt", "up2", "u_sec", "Resolved zonal velocity variance", "<u'^2>"},
        {"vp2", "m2 s-2", "zt", "vp2", "v_sec", "Resolved meridional velocity variance", "<v'^2>"},
        {"wp2_zt", "m2 s-2", "zt", "wp2_zt", "w_sec_zt", "Resolved vertical velocity variance on thermo levels", "<w_c'^2>"},
        {"wp2_zm", "m2 s-2", "zm", "wp2", "w_sec", "Resolved vertical velocity variance on face levels", "<w_f'^2>"},
        {"tke_res", "m2 s-2", "zt", "em", "tke", "Resolved turbulent kinetic energy", "0.5*(up2+vp2+wp2_zt)"},
        {"upwp", "m2 s-2", "zt", "upwp", "uw_sec", "Resolved zonal momentum vertical flux", "<u'w'>"},
        {"vpwp", "m2 s-2", "zt", "vpwp", "vw_sec", "Resolved meridional momentum vertical flux", "<v'w'>"},
        {"upvp", "m2 s-2", "zt", "upvp", "", "Resolved horizontal Reynolds stress", "<u'v'>"},
        {"wpthlp", "K m s-1", "zt", "wpthlp", "wthl_sec", "Resolved theta_l vertical flux", "<w'theta_l'>"},
        {"wpqtp", "kg kg-1 m s-1", "zt", "wprtp", "wqw_sec", "Resolved q_t vertical flux", "<w'q_t'>"},
        {"wpqtallp", "kg kg-1 m s-1", "zt", "wprtp_all", "wqw_all_sec", "Resolved total water (with rain) vertical flux", "<w'q_t,all'>"},
        {"wpthvp", "K m s-1", "zt", "wpthvp", "wthv_sec", "Resolved buoyancy (theta_v) flux", "<w'theta_v'>"},
        {"wpqvp", "kg kg-1 m s-1", "zt", "wprvp", "wqv_sec", "Resolved water vapor vertical flux", "<w'q_v'>"},
        {"wpqcp", "kg kg-1 m s-1", "zt", "wprcp", "wqls_sec", "Resolved cloud water vertical flux", "<w'q_c'>"},
        {"wpqip", "kg kg-1 m s-1", "zt", "wprip", "", "Resolved cloud ice vertical flux", "<w'q_i'>"},
        {"wpqrp", "kg kg-1 m s-1", "zt", "wprrp", "", "Resolved rain water vertical flux", "<w'q_r'>"},
        {"wpthp", "K m s-1", "zt", "wpthp", "wth_sec", "Resolved potential temperature vertical flux", "<w'theta'>"},
        {"thlp2", "K2", "zt", "thlp2", "thl_sec", "Resolved theta_l variance", "<theta_l'^2>"},
        {"qtp2", "kg2 kg-2", "zt", "rtp2", "qw_sec", "Resolved q_t variance", "<q_t'^2>"},
        {"thlpqtp", "K kg kg-1", "zt", "rtpthlp", "qwthl_sec", "Resolved theta_l-q_t covariance", "<theta_l'q_t'>"},
        {"upthlp", "K m s-1", "zt", "upthlp", "", "Resolved zonal theta_l flux", "<u'theta_l'>"},
        {"vpthlp", "K m s-1", "zt", "vpthlp", "", "Resolved meridional theta_l flux", "<v'theta_l'>"},
        {"upqtp", "kg kg-1 m s-1", "zt", "uprtp", "", "Resolved zonal q_t flux", "<u'q_t'>"},
        {"vpqtp", "kg kg-1 m s-1", "zt", "vprtp", "", "Resolved meridional q_t flux", "<v'q_t'>"},
        {"wppp", "Pa m s-1", "zt", "wppp", "", "Resolved pressure-velocity covariance", "<w'p'>"},
        // 3rd & 4th moments
        {"wp3_zt", "m3 s-3", "zt", "wp3", "w3_zt", "Resolved vertical velocity 3rd central moment on thermo levels", "<w_c'^3>"},
        {"wp3_zm", "m3 s-3", "zm", "wp3_zm", "w3", "Resolved vertical velocity 3rd central moment on face levels", "<w_f'^3>"},
        {"thlp3", "K3", "zt", "thlp3", "", "Resolved theta_l 3rd central moment", "<theta_l'^3>"},
        {"qtp3", "kg3 kg-3", "zt", "rtp3", "", "Resolved q_t 3rd central moment", "<q_t'^3>"},
        {"wp2thlp", "K m2 s-2", "zt", "wp2thlp", "", "Resolved w'^2 theta_l' triple moment", "<w'^2 theta_l'>"},
        {"wp2qtp", "kg kg-1 m2 s-2", "zt", "wp2rtp", "", "Resolved w'^2 q_t' triple moment", "<w'^2 q_t'>"},
        {"wpthlp2", "K2 m s-1", "zt", "wpthlp2", "", "Resolved w' theta_l'^2 triple moment", "<w' theta_l'^2>"},
        {"wpqtp2", "kg2 kg-2 m s-1", "zt", "wprtp2", "", "Resolved w' q_t'^2 triple moment", "<w' q_t'^2>"},
        {"wpthlpqtp", "K kg kg-1 m s-1", "zt", "wprtpthlp", "", "Resolved w' theta_l' q_t' triple moment", "<w' theta_l' q_t'>"},
        {"wptke", "m3 s-3", "zt", "wp_em", "wtke_sec", "Resolved TKE vertical transport", "0.5*<(u'^2+v'^2+w'^2)w'>"},
        {"wp4_zt", "m4 s-4", "zt", "wp4", "", "Resolved vertical velocity 4th central moment", "<w_c'^4>"},
        // Skewness, kurtosis, correlations
        {"Skw_zt", "1", "zt", "Skw_zt", "Skw_zt", "Vertical velocity skewness on thermo levels", "<w_c'^3>/<w_c'^2>^(3/2)"},
        {"Skw_zm", "1", "zm", "Skw_zm", "Skw", "Vertical velocity skewness on face levels", "<w_f'^3>/<w_f'^2>^(3/2)"},
        {"Skthl", "1", "zt", "Skthl_zt", "", "Skewness of theta_l", "<thl'^3>/<thl'^2>^(3/2)"},
        {"Skqt", "1", "zt", "Skrt_zt", "", "Skewness of q_t", "<qt'^3>/<qt'^2>^(3/2)"},
        {"Kurtw_zt", "1", "zt", "Kurtw", "", "Vertical velocity kurtosis", "<w_c'^4>/<w_c'^2>^2"},
        {"corr_thl_qt", "1", "zt", "corr_rt_thl", "corr_qw_thl", "Correlation between theta_l and q_t", "cov/sqrt(vx*vy)"},
        {"corr_w_thl", "1", "zt", "corr_w_thl", "corr_w_thl", "Correlation between w and theta_l", "cov/sqrt(vx*vy)"},
        {"corr_w_qt", "1", "zt", "corr_w_rt", "corr_w_qw", "Correlation between w and q_t", "cov/sqrt(vx*vy)"},
        // PDF & cloud
        {"cloud_frac", "1", "zt", "cloud_frac", "shoc_cldfrac", "Horizontal cloud fraction", "mean(qc > qc_thresh)"},
        {"core_frac", "1", "zt", "core_frac", "", "Buoyant cloudy core fraction", "mean(cloud & w>0 & thv'>0)"},
        {"qc_incloud", "kg kg-1", "zt", "rcm_in_cloud", "ql_incloud", "In-cloud mean cloud water", "<qc | cloud>"},
        {"qr_incloud", "kg kg-1", "zt", "rrm_in_cloud", "", "In-cloud mean rain water", "<qr | cloud>"},
        {"nc_incloud", "kg-1", "zt", "Ncm_in_cloud", "nc_incloud", "In-cloud mean cloud droplet number", "<Nc | cloud>"},
        {"w_incloud", "m s-1", "zt", "wm_in_cloud", "", "In-cloud mean vertical velocity", "<w | cloud>"},
        {"w_core", "m s-1", "zt", "wm_core", "", "Core mean vertical velocity", "<w | core>"},
        {"mass_flux_core", "kg m-2 s-1", "zt", "M_core", "", "Buoyant cloudy core mass flux", "<rho*w*1_core>"},
        {"s_mean", "kg kg-1", "zt", "s_mellor", "s_mean", "Mean Mellor saturation excess", "<a*(qt-qsl(Tl,p))>"},
        {"s_var", "kg2 kg-2", "zt", "stdev_s2", "s_var", "Variance of saturation excess", "<s'^2>"},
        {"s_skew", "1", "zt", "Sk_s", "s_skew", "Skewness of saturation excess", "<s'^3>/<s'^2>^(3/2)"},
        {"wps", "kg kg-1 m s-1", "zt", "wps", "", "Vertical flux of saturation excess", "<w's'>"},
        {"adg1_mixt_frac", "1", "zt", "mixt_frac", "a1_shoc", "ADG1 plume-1 mixture weight", "0.5*(1-Skw/sqrt(4+Skw^2))"},
        // Microphysics covariances
        {"qcp2", "kg2 kg-2", "zt", "rcp2", "shoc_ql2", "Cloud liquid water variance", "<qc'^2>"},
        {"qrp2", "kg2 kg-2", "zt", "rrp2", "", "Rain water variance", "<qr'^2>"},
        {"ncp2", "kg-2", "zt", "Ncp2", "", "Cloud droplet number variance", "<Nc'^2>"},
        {"nrp2", "kg-2", "zt", "Nrp2", "", "Raindrop number variance", "<Nr'^2>"},
        {"qcpncp", "kg-1", "zt", "rcpNcp", "", "Cloud water-number covariance", "<qc'Nc'>"},
        {"qrpnrp", "kg-1", "zt", "rrpNrp", "", "Rain water-number covariance", "<qr'Nr'>"},
        {"qcpqrp", "kg2 kg-2", "zt", "rcprrp", "", "Cloud-rain water covariance", "<qc'qr'>"},
        {"wpncp", "kg-1 m s-1", "zt", "wpNcp", "", "Vertical flux of cloud droplet number", "<w'Nc'>"},
        {"wpnrp", "kg-1 m s-1", "zt", "wpNrp", "", "Vertical flux of raindrop number", "<w'Nr'>"},
        {"qc_var_incloud", "kg2 kg-2", "zt", "rcp2_in_cloud", "", "In-cloud variance of qc", "Var(qc | cloud)"},
        {"qc_rel_var_incloud", "1", "zt", "nu_rc_inv", "", "In-cloud relative variance of qc", "Var(qc|cloud)/<qc|cloud>^2"},
        // SGS & total
        {"tke_sgs", "m2 s-2", "zt", "em_sgs", "tke_sgs", "Subgrid-scale TKE", "<k_sgs>"},
        {"tke_tot", "m2 s-2", "zt", "em_tot", "tke_tot", "Total TKE (resolved + SGS)", "tke_res + tke_sgs"},
        {"wp2_sgs", "m2 s-2", "zt", "wp2_sgs", "w_sec_sgs", "SGS vertical velocity variance", "max(0, (2/3)*tke_sgs + <tau_33/rho>)"},
        {"wp2_tot", "m2 s-2", "zt", "wp2_tot", "w_sec", "Total vertical velocity variance (resolved + SGS)", "wp2_zt + wp2_sgs"},
        {"tke_diss_sgs", "m2 s-3", "zt", "em_ds", "diss_tke", "Subgrid-scale TKE dissipation rate (positive)", "<diss/rho>"},
        {"upwp_sgs", "m2 s-2", "zt", "upwp_sgs", "uw_sgs", "SGS zonal momentum flux", "<tau_13>"},
        {"vpwp_sgs", "m2 s-2", "zt", "vpwp_sgs", "vw_sgs", "SGS meridional momentum flux", "<tau_23>"},
        {"wpthlp_sgs", "K m s-1", "zt", "wpthlp_sgs", "wthl_sgs", "SGS theta_l vertical flux", "<sgshfx>-(Lv/(Cp*Pi))*<sgsq2fx>"},
        {"wpqtp_sgs", "kg kg-1 m s-1", "zt", "wprtp_sgs", "wqw_sgs", "SGS q_t vertical flux", "<sgsq1fx>+<sgsq2fx>"},
        {"wpthvp_sgs", "K m s-1", "zt", "wpthvp_sgs", "wthv_sgs", "SGS buoyancy (theta_v) vertical flux", "(1+epsv*<qv>-<qc>)*<sgshfx>+epsv*<th>*<sgsq1fx>-<th>*<sgsq2fx>"},
        {"upwp_tot", "m2 s-2", "zt", "upwp_tot", "uw_tot", "Total zonal momentum flux", "upwp + upwp_sgs"},
        {"vpwp_tot", "m2 s-2", "zt", "vpwp_tot", "vw_tot", "Total meridional momentum flux", "vpwp + vpwp_sgs"},
        {"wpthlp_tot", "K m s-1", "zt", "wpthlp_tot", "wthl_tot", "Total theta_l vertical flux", "wpthlp + wpthlp_sgs"},
        {"wpqtp_tot", "kg kg-1 m s-1", "zt", "wprtp_tot", "wqw_tot", "Total q_t vertical flux", "wpqtp + wpqtp_sgs"},
        {"wpthvp_tot", "K m s-1", "zt", "wpthvp_tot", "wthv_sec", "Total buoyancy (theta_v) vertical flux", "wpthvp + wpthvp_sgs"},
        // Budgets & closure proxies
        {"brunt_N2", "s-2", "zt", "brunt_N2", "brunt", "Squared Brunt-Vaisala frequency", "(g/<thv>)*d<thv>/dz"},
        {"shear_prod_tke", "m2 s-3", "zt", "em_sp", "shear_prod", "Resolved TKE shear production", "-(upwp*du/dz+vpwp*dv/dz)"},
        {"buoy_prod_tke", "m2 s-3", "zt", "em_bp", "buoy_prod", "Resolved TKE buoyancy production", "(g/<thv>)*wpthvp"},
        {"turb_trans_tke", "m2 s-3", "zt", "em_ta", "", "Resolved TKE turbulent transport", "-d(wptke)/dz"},
        {"turb_trans_wp2", "m2 s-3", "zt", "wp2_ta", "", "Resolved wp2 turbulent transport", "-d(wp3_zt)/dz"},
        {"mean_grad_prod_thlp2", "K2 s-1", "zt", "thlp2_tp", "", "Mean-gradient production of thlp2", "-2*wpthlp*d<thl>/dz"},
        {"mean_grad_prod_qtp2", "kg2 kg-2 s-1", "zt", "rtp2_tp", "", "Mean-gradient production of qtp2", "-2*wpqtp*d<qt>/dz"},
        {"mean_grad_prod_thlpqtp", "K kg kg-1 s-1", "zt", "rtpthlp_tp1", "", "Mean-gradient production of thlpqtp", "-(wpthlp*d<qt>/dz+wpqtp*d<thl>/dz)"},
        {"turb_trans_thlp2", "K2 s-1", "zt", "thlp2_ta", "", "Turbulent transport of thlp2", "-d(wpthlp2)/dz"},
        {"turb_trans_qtp2", "kg2 kg-2 s-1", "zt", "rtp2_ta", "", "Turbulent transport of qtp2", "-d(wpqtp2)/dz"},
        {"turb_trans_wpthlp", "K m s-2", "zt", "wpthlp_ta", "", "Turbulent transport of wpthlp", "-d(wp2thlp)/dz"},
        {"turb_trans_wpqtp", "kg kg-1 m s-2", "zt", "wprtp_ta", "", "Turbulent transport of wpqtp", "-d(wp2qtp)/dz"},
        {"Kh_diag", "m2 s-1", "zt", "Kh_zm", "tkh", "Diagnosed eddy diffusivity for theta_l", "-wpthlp/(d<thl>/dz)"},
        {"Km_diag", "m2 s-1", "zt", "Km_zm", "tk", "Diagnosed eddy viscosity", "-(upwp*du/dz+vpwp*dv/dz)/shear2"},
        {"L_deardorff", "m", "zt", "Lscale_proxy", "shoc_mix_proxy", "Deardorff stable buoyancy length scale proxy", "0.76*sqrt(tke)/sqrt(N2)"},
        // Column scalars
        {"lwp", "kg m-2", "scalar", "LWP", "LWP", "Domain-mean liquid water path", "int <rho*qc> dz"},
        {"rwp", "kg m-2", "scalar", "RWP", "RWP", "Domain-mean rain water path", "int <rho*qr> dz"},
        {"zi_grad", "m", "scalar", "zi", "pblh", "Inversion height (max d<theta_l>/dz)", "argmax_z d<theta_l>/dz"},
        {"zcb", "m", "scalar", "zcb", "zcb", "Cloud base height", "min z(cloud_frac > 0)"},
        {"zct", "m", "scalar", "zct", "zct", "Cloud top height", "max z(cloud_frac > 0)"},
        {"cloud_cover_total", "1", "scalar", "cc", "cldtot", "Projected 2D total cloud cover", "mean(any_z(qc > qc_thresh))"},
    };
    return kCatalog;
}

const std::vector<HocShocVarMeta>& shoc_column_catalog ()
{
    static const std::vector<HocShocVarMeta> kShocCatalog = {
        // Coarse column mean state (for direct mean-state drift comparison vs /les_coarse)
        {"u_mean",      "m s-1",       "zt", "u_mean",      "zt", "Coarse column zonal wind"},
        {"v_mean",      "m s-1",       "zt", "v_mean",      "zt", "Coarse column meridional wind"},
        {"w_mean_zt",   "m s-1",       "zt", "w_mean_zt",   "zt", "Coarse column vertical velocity on thermo levels"},
        {"thetal_mean", "K",           "zt", "thetal_mean", "zt", "Coarse column liquid-water potential temperature"},
        {"theta_mean",  "K",           "zt", "theta_mean",  "zt", "Coarse column potential temperature"},
        {"thetav_mean", "K",           "zt", "thetav_mean", "zt", "Coarse column virtual potential temperature"},
        {"qt_mean",     "kg kg-1",     "zt", "qt_mean",     "zt", "Coarse column non-precipitating total water"},
        {"qv_mean",     "kg kg-1",     "zt", "qv_mean",     "zt", "Coarse column water vapor mixing ratio"},
        {"qc_mean",     "kg kg-1",     "zt", "qc_mean",     "zt", "Coarse column cloud liquid water mixing ratio"},
        {"qr_mean",     "kg kg-1",     "zt", "qr_mean",     "zt", "Coarse column rain water mixing ratio"},
        {"nc_mean",     "kg-1",        "zt", "nc_mean",     "zt", "Coarse column cloud droplet number mixing ratio"},
        {"nc_incloud",  "kg-1",        "zt", "",            "zt", "SHOC same-stage in-cloud droplet number ratio shoc_nc / shoc_cldfrac (where shoc_ql >= 1e-14 and shoc_cldfrac >= 1e-4)"},
        {"nr_mean",     "kg-1",        "zt", "nr_mean",     "zt", "Coarse column raindrop number mixing ratio"},
        {"T_mean",      "K",           "zt", "T_mean",      "zt", "Coarse column absolute temperature"},
        {"p_mean",      "Pa",          "zt", "p_mean",      "zt", "Coarse column pressure"},
        {"rho_mean",    "kg m-3",      "zt", "rho_mean",    "zt", "Coarse column air density"},
        {"exner_mean",  "1",           "zt", "exner_mean",  "zt", "Coarse column Exner function"},
        // Predicted SHOC moments, PDF, diffusivities & TKE budget
        {"tke",          "m2 s-2",       "zt", "tke_tot",        "zt",              "SHOC prognostic TKE"},
        {"w_sec",        "m2 s-2",       "zt", "wp2_tot",        "zt",              "SHOC vertical velocity variance"},
        {"thl_sec",      "K2",           "zt", "thlp2",          "zm_interp_to_zt", "SHOC theta_l variance (interpolated from zi to zt)"},
        {"qw_sec",       "kg2 kg-2",     "zt", "qtp2",           "zm_interp_to_zt", "SHOC q_t variance (interpolated from zi to zt)"},
        {"qwthl_sec",    "K kg kg-1",    "zt", "thlpqtp",        "zm_interp_to_zt", "SHOC q_t-theta_l covariance (interpolated from zi to zt)"},
        {"wthl_sec",     "K m s-1",      "zt", "wpthlp_tot",     "zm_interp_to_zt", "SHOC vertical theta_l flux (interpolated from zi to zt)"},
        {"wqw_sec",      "kg kg-1 m s-1","zt", "wpqtp_tot",      "zm_interp_to_zt", "SHOC vertical q_t flux (interpolated from zi to zt)"},
        {"wqls_sec",     "kg kg-1 m s-1","zt", "wpqcp",          "zt",              "SHOC vertical cloud-water flux"},
        {"wthv_sec",     "K m s-1",      "zt", "wpthvp_tot",     "zt",              "SHOC vertical buoyancy flux"},
        {"w3",           "m3 s-3",       "zt", "wp3_zt",         "zm_interp_to_zt", "SHOC third vertical velocity moment (interpolated from zi to zt)"},
        {"Skw_shoc",     "1",            "zt", "Skw_zt",         "zt",              "SHOC diagnosed vertical velocity skewness w3/w_sec^(3/2)"},
        {"shoc_cldfrac", "1",            "zt", "cloud_frac",     "zt",              "SHOC assumed-PDF cloud fraction"},
        {"shoc_ql",      "kg kg-1",      "zt", "qc_mean",        "zt",              "SHOC assumed-PDF cloud liquid water"},
        {"shoc_ql2",     "kg2 kg-2",     "zt", "qcp2",           "zt",              "SHOC assumed-PDF cloud liquid water variance"},
        {"shoc_cond",    "kg kg-1 s-1",  "zt", "",               "zt",              "SHOC positive cloud condensation rate"},
        {"shoc_evap",    "kg kg-1 s-1",  "zt", "",               "zt",              "SHOC positive cloud evaporation rate"},
        {"brunt",        "s-2",          "zt", "brunt_N2",       "zt",              "SHOC squared Brunt-Vaisala frequency"},
        {"isotropy",     "s",            "zt", "",               "zt",              "SHOC return-to-isotropy timescale"},
        {"shoc_mix",     "m",            "zt", "L_deardorff",    "zt",              "SHOC turbulence mixing length scale"},
        {"tk",           "m2 s-1",       "zt", "Km_diag",        "zt",              "SHOC eddy viscosity"},
        {"tkh",          "m2 s-1",       "zt", "Kh_diag",        "zt",              "SHOC eddy diffusivity"},
        {"shear_prod",   "m2 s-3",       "zt", "shear_prod_tke", "zt",              "SHOC TKE shear production"},
        {"buoy_prod",    "m2 s-3",       "zt", "buoy_prod_tke",  "zt",              "SHOC TKE buoyancy production"},
        {"diss_tke",     "m2 s-3",       "zt", "tke_diss_sgs",   "zt",              "SHOC TKE dissipation rate (positive)"},
        // 2D column scalars
        {"pblh",           "m",             "col2d", "zi_grad", "col2d", "SHOC diagnosed PBL height (AGL)"},
        {"lwp",            "kg m-2",        "col2d", "lwp",     "col2d", "SHOC column liquid water path"},
        {"shoc_cloud_cover_max",    "1", "col2d", "cloud_cover_total", "col2d", "SHOC column cloud cover under maximum overlap max_z(shoc_cldfrac)"},
        {"shoc_cloud_cover_random", "1", "col2d", "cloud_cover_total", "col2d", "SHOC column cloud cover under random overlap 1 - prod_z(1 - shoc_cldfrac)"},
        {"surf_sens_flux", "K m s-1",       "col2d", "",        "col2d", "Kinematic surface sensible heat flux consumed by SHOC"},
        {"surf_lat_flux",  "kg kg-1 m s-1", "col2d", "",        "col2d", "Kinematic surface moisture flux consumed by SHOC"},
        {"ustar",          "m s-1",         "col2d", "",        "col2d", "Friction velocity diagnosed by SHOC"},
        // Optional 1-step tendencies (populated in /shoc_apriori)
        {"theta_tend", "K s-1",       "zt", "", "zt", "SHOC 1-step potential temperature tendency"},
        {"qv_tend",    "kg kg-1 s-1", "zt", "", "zt", "SHOC 1-step water vapor tendency"},
        {"qc_tend",    "kg kg-1 s-1", "zt", "", "zt", "SHOC 1-step cloud water tendency"},
        {"nc_tend",    "kg-1 s-1",    "zt", "", "zt", "SHOC 1-step cloud droplet number tendency"},
        {"tke_tend",   "m2 s-3",      "zt", "", "zt", "SHOC 1-step TKE tendency"},
        {"u_tend",     "m s-2",       "zt", "", "zt", "SHOC 1-step zonal wind tendency"},
        {"v_tend",     "m s-2",       "zt", "", "zt", "SHOC 1-step meridional wind tendency"},
    };
    return kShocCatalog;
}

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
    int block_nx_in,
    int block_ny_in,
    amrex::Real qc_threshold_in,
    amrex::Real var_floor_in,
    const HocSgs1D* sgs,
    const amrex::Box& eval_box_in,
    const HocSgs3D* sgs3d)
{
    using namespace amrex;

    const Box eval_box = eval_box_in.ok() ? eval_box_in : geom.Domain();
    const int ilo = eval_box.smallEnd(0);
    const int jlo = eval_box.smallEnd(1);
    const int klo = eval_box.smallEnd(2);
    const int khi = eval_box.bigEnd(2);
    const int nx  = eval_box.length(0);
    const int ny  = eval_box.length(1);
    const int nz  = eval_box.length(2);

    const int bx_cells = (block_nx_in <= 0) ? nx : block_nx_in;
    const int by_cells = (block_ny_in <= 0) ? ny : block_ny_in;
    if (nx <= 0 || ny <= 0 || nz <= 0 || nx % bx_cells != 0 || ny % by_cells != 0) {
        amrex::Abort("ERF_HOCDiagnostics: coarse block shape (" + std::to_string(bx_cells)
                     + ", " + std::to_string(by_cells) + ") must evenly divide eval_box ("
                     + std::to_string(nx) + ", " + std::to_string(ny) + ")");
    }
    const int nbx = nx / bx_cells;
    const int nby = ny / by_cells;
    const int nblk = nbx * nby;
    const double blk_area = static_cast<double>(bx_cells) * static_cast<double>(by_cells);
    const double qc_thresh = static_cast<double>(qc_threshold_in);
    const double var_floor = static_cast<double>(var_floor_in);

    // Build zt, zm, x_blk, y_blk coordinates
    std::vector<double> zm(nz + 1, 0.0);
    std::vector<double> zt(nz, 0.0);
    if (static_cast<int>(zlevels_stag.size()) >= nz + 1) {
        for (int k = 0; k <= nz; ++k) { zm[k] = static_cast<double>(zlevels_stag[k]); }
    } else {
        const double z0 = static_cast<double>(geom.ProbLo(2));
        const double dz = static_cast<double>(geom.CellSize(2));
        for (int k = 0; k <= nz; ++k) { zm[k] = z0 + static_cast<double>(k) * dz; }
    }
    for (int k = 0; k < nz; ++k) { zt[k] = 0.5 * (zm[k] + zm[k + 1]); }

    std::vector<double> x_blk(nbx, 0.0);
    std::vector<double> y_blk(nby, 0.0);
    {
        const double x0 = static_cast<double>(geom.ProbLo(0));
        const double y0 = static_cast<double>(geom.ProbLo(1));
        const double dx_f = static_cast<double>(geom.CellSize(0));
        const double dy_f = static_cast<double>(geom.CellSize(1));
        for (int bi = 0; bi < nbx; ++bi) {
            x_blk[bi] = x0 + (static_cast<double>(ilo) + (static_cast<double>(bi) + 0.5) * static_cast<double>(bx_cells)) * dx_f;
        }
        for (int bj = 0; bj < nby; ++bj) {
            y_blk[bj] = y0 + (static_cast<double>(jlo) + (static_cast<double>(bj) + 0.5) * static_cast<double>(by_cells)) * dy_f;
        }
    }

    Gpu::DeviceVector<double> d_zt(nz);
    Gpu::copy(Gpu::hostToDevice, zt.begin(), zt.end(), d_zt.begin());
    const double* zt_ptr = d_zt.data();

    const int qv_c = use_moisture ? mi.qv : -1;
    const int qc_c = use_moisture ? mi.qc : -1;
    const int qr_c = use_moisture ? mi.qr : -1;
    const int qi_c = use_moisture ? mi.qi : -1;
    const int nc_c = use_moisture ? mi.nc : -1;
    const int nr_c = use_moisture ? mi.nr : -1;
    const bool has_phse = (p_hse != nullptr);
    const bool has_sgs3d = (sgs3d != nullptr);
    const bool has_tau13_3d = has_sgs3d && (sgs3d->tau13 != nullptr);
    const bool has_tau23_3d = has_sgs3d && (sgs3d->tau23 != nullptr);
    const bool has_tau33_3d = has_sgs3d && (sgs3d->tau33 != nullptr);
    const bool has_hfx3_3d  = has_sgs3d && (sgs3d->hfx3 != nullptr);
    const bool has_q1fx3_3d = has_sgs3d && (sgs3d->q1fx3 != nullptr) && use_moisture;
    const bool has_q2fx3_3d = has_sgs3d && (sgs3d->q2fx3 != nullptr) && use_moisture;
    const bool has_diss_3d  = has_sgs3d && (sgs3d->diss != nullptr);

    // =========================================================================
    // PASS 1: Exact block means on zt + column cloud-cover mask + zm face means
    // =========================================================================
    const size_t p1_len = static_cast<size_t>(nblk) * static_cast<size_t>(nz) * static_cast<size_t>(N_P1);
    Gpu::DeviceVector<double> d_p1(p1_len, 0.0);
    double* p1_ptr = d_p1.data();

    Gpu::DeviceVector<int> d_col_cloud(static_cast<size_t>(nx) * static_cast<size_t>(ny), 0);
    int* col_cloud_ptr = d_col_cloud.data();

    long long local_cells_visited = 0;

    for (MFIter mfi(cons, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const Box tbx = mfi.tilebox() & eval_box;
        if (tbx.isEmpty()) { continue; }
        local_cells_visited += tbx.numPts();
        const auto c_arr = cons.const_array(mfi);
        const auto u_arr = xvel.const_array(mfi);
        const auto v_arr = yvel.const_array(mfi);
        const auto w_arr = zvel.const_array(mfi);
        const auto p0_arr = has_phse ? p_hse->const_array(mfi) : Array4<const Real>{};
        const auto t13_arr = has_tau13_3d ? sgs3d->tau13->const_array(mfi) : Array4<const Real>{};
        const auto t23_arr = has_tau23_3d ? sgs3d->tau23->const_array(mfi) : Array4<const Real>{};
        const auto t33_arr = has_tau33_3d ? sgs3d->tau33->const_array(mfi) : Array4<const Real>{};
        const auto hfx_arr = has_hfx3_3d  ? sgs3d->hfx3->const_array(mfi)  : Array4<const Real>{};
        const auto q1f_arr = has_q1fx3_3d ? sgs3d->q1fx3->const_array(mfi) : Array4<const Real>{};
        const auto q2f_arr = has_q2fx3_3d ? sgs3d->q2fx3->const_array(mfi) : Array4<const Real>{};
        const auto dis_arr = has_diss_3d  ? sgs3d->diss->const_array(mfi)  : Array4<const Real>{};

        ParallelFor(tbx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            const int kk = k - klo;
            const int bi = (i - ilo) / bx_cells;
            const int bj = (j - jlo) / by_cells;
            const size_t base = (static_cast<size_t>(bi * nby + bj) * static_cast<size_t>(nz)
                                 + static_cast<size_t>(kk)) * static_cast<size_t>(N_P1);

            const double rho = static_cast<double>(c_arr(i, j, k, Rho_comp));
            const double inv_rho = 1.0 / rho;
            const double th = static_cast<double>(c_arr(i, j, k, RhoTheta_comp)) * inv_rho;
            const double uc = 0.5 * (static_cast<double>(u_arr(i, j, k)) + static_cast<double>(u_arr(i + 1, j, k)));
            const double vc = 0.5 * (static_cast<double>(v_arr(i, j, k)) + static_cast<double>(v_arr(i, j + 1, k)));
            const double wc = 0.5 * (static_cast<double>(w_arr(i, j, k)) + static_cast<double>(w_arr(i, j, k + 1)));

            const double qv = (qv_c >= 0) ? static_cast<double>(c_arr(i, j, k, qv_c)) * inv_rho : 0.0;
            const double qc = (qc_c >= 0) ? static_cast<double>(c_arr(i, j, k, qc_c)) * inv_rho : 0.0;
            const double qr = (qr_c >= 0) ? static_cast<double>(c_arr(i, j, k, qr_c)) * inv_rho : 0.0;
            const double qi = (qi_c >= 0) ? static_cast<double>(c_arr(i, j, k, qi_c)) * inv_rho : 0.0;
            const double nc = (nc_c >= 0) ? static_cast<double>(c_arr(i, j, k, nc_c)) * inv_rho : 0.0;
            const double nr = (nr_c >= 0) ? static_cast<double>(c_arr(i, j, k, nr_c)) * inv_rho : 0.0;

            const double p = use_moisture
                ? static_cast<double>(getPgivenRTh(c_arr(i, j, k, RhoTheta_comp), static_cast<Real>(qv)))
                : static_cast<double>(getPgivenRTh(c_arr(i, j, k, RhoTheta_comp)));
            const double p_safe = (p > 1.0) ? p : 1.0;
            const double exner = std::pow(p_safe / static_cast<double>(p_0), static_cast<double>(RdoCp));
            const double exner_safe = (exner > 1.0e-12) ? exner : 1.0e-12;
            const double T_abs = th * exner;
            const double qc_pos = (qc > 0.0) ? qc : 0.0;
            const double qr_pos = (qr > 0.0) ? qr : 0.0;
            const double qi_pos = (qi > 0.0) ? qi : 0.0;
            const double latent = static_cast<double>(L_v) * qc_pos + kLatentSubl * qi_pos;
            const double thl = th - latent / (static_cast<double>(Cp_d) * exner_safe);
            const double thv = th * (1.0 + static_cast<double>(epsv) * qv - qc_pos - qr_pos - qi_pos);
            const double qt = qv + qc + qi;
            const double qt_all = qt + qr;
            const double Tl = T_abs - latent / static_cast<double>(Cp_d);
            const double sl = static_cast<double>(Cp_d) * T_abs + static_cast<double>(CONST_GRAV) * zt_ptr[kk] - latent;
            const double s_val = mellor_s(qt, Tl, p_safe);
            const double p_pert = has_phse ? (p - static_cast<double>(p0_arr(i, j, k))) : p;
            const double ksgs = use_tke ? static_cast<double>(c_arr(i, j, k, RhoKE_comp)) * inv_rho : 0.0;

            const bool is_cloud = (qc > qc_thresh);
            if (is_cloud) {
                Gpu::Atomic::Max(&col_cloud_ptr[(i - ilo) * ny + (j - jlo)], 1);
            }

            Gpu::Atomic::Add(&p1_ptr[base + P1_U], uc);
            Gpu::Atomic::Add(&p1_ptr[base + P1_V], vc);
            Gpu::Atomic::Add(&p1_ptr[base + P1_W], wc);
            Gpu::Atomic::Add(&p1_ptr[base + P1_THL], thl);
            Gpu::Atomic::Add(&p1_ptr[base + P1_TH], th);
            Gpu::Atomic::Add(&p1_ptr[base + P1_THV], thv);
            Gpu::Atomic::Add(&p1_ptr[base + P1_QT], qt);
            Gpu::Atomic::Add(&p1_ptr[base + P1_QTALL], qt_all);
            Gpu::Atomic::Add(&p1_ptr[base + P1_QV], qv);
            Gpu::Atomic::Add(&p1_ptr[base + P1_QC], qc);
            Gpu::Atomic::Add(&p1_ptr[base + P1_QI], qi);
            Gpu::Atomic::Add(&p1_ptr[base + P1_QR], qr);
            Gpu::Atomic::Add(&p1_ptr[base + P1_NC], nc);
            Gpu::Atomic::Add(&p1_ptr[base + P1_NR], nr);
            Gpu::Atomic::Add(&p1_ptr[base + P1_T], T_abs);
            Gpu::Atomic::Add(&p1_ptr[base + P1_TL], Tl);
            Gpu::Atomic::Add(&p1_ptr[base + P1_P], p);
            Gpu::Atomic::Add(&p1_ptr[base + P1_RHO], rho);
            Gpu::Atomic::Add(&p1_ptr[base + P1_EXNER], exner);
            Gpu::Atomic::Add(&p1_ptr[base + P1_SL], sl);
            Gpu::Atomic::Add(&p1_ptr[base + P1_S], s_val);
            Gpu::Atomic::Add(&p1_ptr[base + P1_PPERT], p_pert);
            if (is_cloud) {
                Gpu::Atomic::Add(&p1_ptr[base + P1_CLOUD_CNT], 1.0);
                Gpu::Atomic::Add(&p1_ptr[base + P1_QC_IC_SUM], qc);
                Gpu::Atomic::Add(&p1_ptr[base + P1_QR_IC_SUM], qr);
                Gpu::Atomic::Add(&p1_ptr[base + P1_NC_IC_SUM], nc);
                Gpu::Atomic::Add(&p1_ptr[base + P1_W_IC_SUM], wc);
            }
            Gpu::Atomic::Add(&p1_ptr[base + P1_RHO_QC], rho * qc);
            Gpu::Atomic::Add(&p1_ptr[base + P1_RHO_QR], rho * qr);
            Gpu::Atomic::Add(&p1_ptr[base + P1_KSGS], ksgs);
            if (has_tau13_3d) {
                const double t13_sum = static_cast<double>(t13_arr(i, j, k))
                                     + static_cast<double>(t13_arr(i + 1, j, k))
                                     + static_cast<double>(t13_arr(i, j, k + 1))
                                     + static_cast<double>(t13_arr(i + 1, j, k + 1));
                Gpu::Atomic::Add(&p1_ptr[base + P1_TAU13], 0.25 * t13_sum * inv_rho);
            }
            if (has_tau23_3d) {
                const double t23_sum = static_cast<double>(t23_arr(i, j, k))
                                     + static_cast<double>(t23_arr(i, j + 1, k))
                                     + static_cast<double>(t23_arr(i, j, k + 1))
                                     + static_cast<double>(t23_arr(i, j + 1, k + 1));
                Gpu::Atomic::Add(&p1_ptr[base + P1_TAU23], 0.25 * t23_sum * inv_rho);
            }
            if (has_tau33_3d) {
                Gpu::Atomic::Add(&p1_ptr[base + P1_TAU33], static_cast<double>(t33_arr(i, j, k)) * inv_rho);
            }
            if (has_hfx3_3d) {
                const double hfx_c = 0.5 * (static_cast<double>(hfx_arr(i, j, k))
                                            + static_cast<double>(hfx_arr(i, j, k + 1))) * inv_rho;
                Gpu::Atomic::Add(&p1_ptr[base + P1_HFX3], hfx_c);
            }
            if (has_q1fx3_3d) {
                const double q1f_c = 0.5 * (static_cast<double>(q1f_arr(i, j, k))
                                            + static_cast<double>(q1f_arr(i, j, k + 1))) * inv_rho;
                Gpu::Atomic::Add(&p1_ptr[base + P1_Q1FX3], q1f_c);
            }
            if (has_q2fx3_3d) {
                const double q2f_c = 0.5 * (static_cast<double>(q2f_arr(i, j, k))
                                            + static_cast<double>(q2f_arr(i, j, k + 1))) * inv_rho;
                Gpu::Atomic::Add(&p1_ptr[base + P1_Q2FX3], q2f_c);
            }
            if (has_diss_3d) {
                Gpu::Atomic::Add(&p1_ptr[base + P1_DISS], static_cast<double>(dis_arr(i, j, k)) * inv_rho);
            }
        });
    }

    ParallelAllReduce::Sum<long long>(local_cells_visited, ParallelDescriptor::Communicator());
    if (local_cells_visited != eval_box.numPts()) {
        amrex::Abort("ERF_HOCDiagnostics: eval_box is not fully covered by MultiFab grids (visited "
                     + std::to_string(local_cells_visited) + " vs expected "
                     + std::to_string(eval_box.numPts()) + ")");
    }

    // Pass 1 on native z-face w (zm levels k = 0..nz): iterate over cell-centered tileboxes so
    // each face k = 0..nz-1 is owned uniquely by cell (i,j,k), and top face k = nz is owned
    // uniquely by the top cell k == eval_box.bigEnd(2) (safe under arbitrary z-split BoxArrays).
    const size_t zm_len = static_cast<size_t>(nblk) * static_cast<size_t>(nz + 1);
    Gpu::DeviceVector<double> d_wm_zm(zm_len, 0.0);
    double* wm_zm_ptr = d_wm_zm.data();

    for (MFIter mfi(cons, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const Box tbx = mfi.tilebox() & eval_box;
        if (tbx.isEmpty()) { continue; }
        const auto w_arr = zvel.const_array(mfi);
        ParallelFor(tbx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            const int kk = k - klo;
            const int bi = (i - ilo) / bx_cells;
            const int bj = (j - jlo) / by_cells;
            const size_t base_zm = static_cast<size_t>(bi * nby + bj) * static_cast<size_t>(nz + 1);
            Gpu::Atomic::Add(&wm_zm_ptr[base_zm + static_cast<size_t>(kk)],
                             static_cast<double>(w_arr(i, j, k)));
            if (k == khi) {
                Gpu::Atomic::Add(&wm_zm_ptr[base_zm + static_cast<size_t>(kk + 1)],
                                 static_cast<double>(w_arr(i, j, k + 1)));
            }
        });
    }

    Gpu::streamSynchronize();

    std::vector<double> h_p1(p1_len, 0.0);
    Gpu::copy(Gpu::deviceToHost, d_p1.begin(), d_p1.end(), h_p1.begin());
    ParallelAllReduce::Sum<double>(h_p1.data(), static_cast<int>(h_p1.size()),
                                   ParallelDescriptor::Communicator());

    std::vector<double> h_wm_zm(zm_len, 0.0);
    Gpu::copy(Gpu::deviceToHost, d_wm_zm.begin(), d_wm_zm.end(), h_wm_zm.begin());
    ParallelAllReduce::Sum<double>(h_wm_zm.data(), static_cast<int>(h_wm_zm.size()),
                                   ParallelDescriptor::Communicator());

    std::vector<int> h_col_cloud(static_cast<size_t>(nx) * static_cast<size_t>(ny), 0);
    Gpu::copy(Gpu::deviceToHost, d_col_cloud.begin(), d_col_cloud.end(), h_col_cloud.begin());
    ParallelAllReduce::Max<int>(h_col_cloud.data(), static_cast<int>(h_col_cloud.size()),
                                ParallelDescriptor::Communicator());

    // Normalize Pass-1 means (and conditional means!)
    for (int b = 0; b < nblk; ++b) {
        for (int k = 0; k < nz; ++k) {
            const size_t base = (static_cast<size_t>(b) * static_cast<size_t>(nz)
                                 + static_cast<size_t>(k)) * static_cast<size_t>(N_P1);
            const double c_cnt = h_p1[base + P1_CLOUD_CNT];
            for (int c = 0; c < N_P1; ++c) {
                if (c == P1_CLOUD_CNT || c == P1_QC_IC_SUM || c == P1_QR_IC_SUM || c == P1_NC_IC_SUM || c == P1_W_IC_SUM) {
                    continue;
                }
                h_p1[base + c] /= blk_area;
            }
            if (c_cnt > 0.0) {
                h_p1[base + P1_QC_IC_SUM] /= c_cnt;
                h_p1[base + P1_QR_IC_SUM] /= c_cnt;
                h_p1[base + P1_NC_IC_SUM] /= c_cnt;
                h_p1[base + P1_W_IC_SUM]  /= c_cnt;
            }
        }
        for (int k = 0; k <= nz; ++k) {
            h_wm_zm[static_cast<size_t>(b) * static_cast<size_t>(nz + 1) + static_cast<size_t>(k)] /= blk_area;
        }
    }

    // Copy Pass-1 means back to device for exact Pass-2 centered perturbations
    Gpu::copy(Gpu::hostToDevice, h_p1.begin(), h_p1.end(), d_p1.begin());
    Gpu::copy(Gpu::hostToDevice, h_wm_zm.begin(), h_wm_zm.end(), d_wm_zm.begin());
    const double* means_ptr = d_p1.data();
    const double* wm_zm_means_ptr = d_wm_zm.data();

    // =========================================================================
    // PASS 2: Exact centered 2nd, 3rd, and 4th moments on zt + zm
    // =========================================================================
    const size_t p2_len = static_cast<size_t>(nblk) * static_cast<size_t>(nz) * static_cast<size_t>(N_P2);
    Gpu::DeviceVector<double> d_p2(p2_len, 0.0);
    double* p2_ptr = d_p2.data();

    for (MFIter mfi(cons, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const Box tbx = mfi.tilebox() & eval_box;
        if (tbx.isEmpty()) { continue; }
        const auto c_arr = cons.const_array(mfi);
        const auto u_arr = xvel.const_array(mfi);
        const auto v_arr = yvel.const_array(mfi);
        const auto w_arr = zvel.const_array(mfi);
        const auto p0_arr = has_phse ? p_hse->const_array(mfi) : Array4<const Real>{};

        ParallelFor(tbx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            const int kk = k - klo;
            const int bi = (i - ilo) / bx_cells;
            const int bj = (j - jlo) / by_cells;
            const size_t blk_k = static_cast<size_t>(bi * nby + bj) * static_cast<size_t>(nz)
                               + static_cast<size_t>(kk);
            const size_t b1 = blk_k * static_cast<size_t>(N_P1);
            const size_t b2 = blk_k * static_cast<size_t>(N_P2);

            const double rho = static_cast<double>(c_arr(i, j, k, Rho_comp));
            const double inv_rho = 1.0 / rho;
            const double th = static_cast<double>(c_arr(i, j, k, RhoTheta_comp)) * inv_rho;
            const double uc = 0.5 * (static_cast<double>(u_arr(i, j, k)) + static_cast<double>(u_arr(i + 1, j, k)));
            const double vc = 0.5 * (static_cast<double>(v_arr(i, j, k)) + static_cast<double>(v_arr(i, j + 1, k)));
            const double wc = 0.5 * (static_cast<double>(w_arr(i, j, k)) + static_cast<double>(w_arr(i, j, k + 1)));

            const double qv = (qv_c >= 0) ? static_cast<double>(c_arr(i, j, k, qv_c)) * inv_rho : 0.0;
            const double qc = (qc_c >= 0) ? static_cast<double>(c_arr(i, j, k, qc_c)) * inv_rho : 0.0;
            const double qr = (qr_c >= 0) ? static_cast<double>(c_arr(i, j, k, qr_c)) * inv_rho : 0.0;
            const double qi = (qi_c >= 0) ? static_cast<double>(c_arr(i, j, k, qi_c)) * inv_rho : 0.0;
            const double nc = (nc_c >= 0) ? static_cast<double>(c_arr(i, j, k, nc_c)) * inv_rho : 0.0;
            const double nr = (nr_c >= 0) ? static_cast<double>(c_arr(i, j, k, nr_c)) * inv_rho : 0.0;

            const double p = use_moisture
                ? static_cast<double>(getPgivenRTh(c_arr(i, j, k, RhoTheta_comp), static_cast<Real>(qv)))
                : static_cast<double>(getPgivenRTh(c_arr(i, j, k, RhoTheta_comp)));
            const double p_safe = (p > 1.0) ? p : 1.0;
            const double exner = std::pow(p_safe / static_cast<double>(p_0), static_cast<double>(RdoCp));
            const double exner_safe = (exner > 1.0e-12) ? exner : 1.0e-12;
            const double T_abs = th * exner;
            const double qc_pos = (qc > 0.0) ? qc : 0.0;
            const double qr_pos = (qr > 0.0) ? qr : 0.0;
            const double qi_pos = (qi > 0.0) ? qi : 0.0;
            const double latent = static_cast<double>(L_v) * qc_pos + kLatentSubl * qi_pos;
            const double thl = th - latent / (static_cast<double>(Cp_d) * exner_safe);
            const double thv = th * (1.0 + static_cast<double>(epsv) * qv - qc_pos - qr_pos - qi_pos);
            const double qt = qv + qc + qi;
            const double qt_all = qt + qr;
            const double Tl = T_abs - latent / static_cast<double>(Cp_d);
            const double s_val = mellor_s(qt, Tl, p_safe);
            const double p_pert = has_phse ? (p - static_cast<double>(p0_arr(i, j, k))) : p;

            // Exact Pass-2 centered perturbations (no catastrophic cancellation!)
            const double up     = uc     - means_ptr[b1 + P1_U];
            const double vp     = vc     - means_ptr[b1 + P1_V];
            const double wp     = wc     - means_ptr[b1 + P1_W];
            const double thlp   = thl    - means_ptr[b1 + P1_THL];
            const double thp    = th     - means_ptr[b1 + P1_TH];
            const double thvp   = thv    - means_ptr[b1 + P1_THV];
            const double qtp    = qt     - means_ptr[b1 + P1_QT];
            const double qtallp = qt_all - means_ptr[b1 + P1_QTALL];
            const double qvp    = qv     - means_ptr[b1 + P1_QV];
            const double qcp    = qc     - means_ptr[b1 + P1_QC];
            const double qip    = qi     - means_ptr[b1 + P1_QI];
            const double qrp    = qr     - means_ptr[b1 + P1_QR];
            const double ncp    = nc     - means_ptr[b1 + P1_NC];
            const double nrp    = nr     - means_ptr[b1 + P1_NR];
            const double pp_c   = p_pert - means_ptr[b1 + P1_PPERT];
            const double sp     = s_val  - means_ptr[b1 + P1_S];

            const double wp2 = wp * wp;
            const double thlp2 = thlp * thlp;
            const double qtp2 = qtp * qtp;

            // 2nd moments
            Gpu::Atomic::Add(&p2_ptr[b2 + P2_UP2], up * up);
            Gpu::Atomic::Add(&p2_ptr[b2 + P2_VP2], vp * vp);
            Gpu::Atomic::Add(&p2_ptr[b2 + P2_WP2], wp2);
            Gpu::Atomic::Add(&p2_ptr[b2 + P2_UPWP], up * wp);
            Gpu::Atomic::Add(&p2_ptr[b2 + P2_VPWP], vp * wp);
            Gpu::Atomic::Add(&p2_ptr[b2 + P2_UPVP], up * vp);
            Gpu::Atomic::Add(&p2_ptr[b2 + P2_WPTHLP], wp * thlp);
            Gpu::Atomic::Add(&p2_ptr[b2 + P2_WPQTP], wp * qtp);
            Gpu::Atomic::Add(&p2_ptr[b2 + P2_WPQTALLP], wp * qtallp);
            Gpu::Atomic::Add(&p2_ptr[b2 + P2_WPTHVP], wp * thvp);
            Gpu::Atomic::Add(&p2_ptr[b2 + P2_WPQVP], wp * qvp);
            Gpu::Atomic::Add(&p2_ptr[b2 + P2_WPQCP], wp * qcp);
            Gpu::Atomic::Add(&p2_ptr[b2 + P2_WPQIP], wp * qip);
            Gpu::Atomic::Add(&p2_ptr[b2 + P2_WPQRP], wp * qrp);
            Gpu::Atomic::Add(&p2_ptr[b2 + P2_WPTHP], wp * thp);
            Gpu::Atomic::Add(&p2_ptr[b2 + P2_THLP2], thlp2);
            Gpu::Atomic::Add(&p2_ptr[b2 + P2_QTP2], qtp2);
            Gpu::Atomic::Add(&p2_ptr[b2 + P2_THLPQTP], thlp * qtp);
            Gpu::Atomic::Add(&p2_ptr[b2 + P2_UPTHLP], up * thlp);
            Gpu::Atomic::Add(&p2_ptr[b2 + P2_VPTHLP], vp * thlp);
            Gpu::Atomic::Add(&p2_ptr[b2 + P2_UPQTP], up * qtp);
            Gpu::Atomic::Add(&p2_ptr[b2 + P2_VPQTP], vp * qtp);
            Gpu::Atomic::Add(&p2_ptr[b2 + P2_WPPP], wp * pp_c);

            // 3rd & 4th moments
            Gpu::Atomic::Add(&p2_ptr[b2 + P2_WP3], wp2 * wp);
            Gpu::Atomic::Add(&p2_ptr[b2 + P2_THLP3], thlp2 * thlp);
            Gpu::Atomic::Add(&p2_ptr[b2 + P2_QTP3], qtp2 * qtp);
            Gpu::Atomic::Add(&p2_ptr[b2 + P2_WP2THLP], wp2 * thlp);
            Gpu::Atomic::Add(&p2_ptr[b2 + P2_WP2QTP], wp2 * qtp);
            Gpu::Atomic::Add(&p2_ptr[b2 + P2_WPTHLP2], wp * thlp2);
            Gpu::Atomic::Add(&p2_ptr[b2 + P2_WPQTP2], wp * qtp2);
            Gpu::Atomic::Add(&p2_ptr[b2 + P2_WPTHLPQTP], wp * thlp * qtp);
            Gpu::Atomic::Add(&p2_ptr[b2 + P2_WPTKE], 0.5 * (up * up + vp * vp + wp2) * wp);
            Gpu::Atomic::Add(&p2_ptr[b2 + P2_WP4], wp2 * wp2);

            // Saturation excess & microphysics covariances
            Gpu::Atomic::Add(&p2_ptr[b2 + P2_SVAR], sp * sp);
            Gpu::Atomic::Add(&p2_ptr[b2 + P2_SM3], sp * sp * sp);
            Gpu::Atomic::Add(&p2_ptr[b2 + P2_WPS], wp * sp);
            Gpu::Atomic::Add(&p2_ptr[b2 + P2_QCP2], qcp * qcp);
            Gpu::Atomic::Add(&p2_ptr[b2 + P2_QRP2], qrp * qrp);
            Gpu::Atomic::Add(&p2_ptr[b2 + P2_NCP2], ncp * ncp);
            Gpu::Atomic::Add(&p2_ptr[b2 + P2_NRP2], nrp * nrp);
            Gpu::Atomic::Add(&p2_ptr[b2 + P2_QCPNCP], qcp * ncp);
            Gpu::Atomic::Add(&p2_ptr[b2 + P2_QRPNRP], qrp * nrp);
            Gpu::Atomic::Add(&p2_ptr[b2 + P2_QCPQRP], qcp * qrp);
            Gpu::Atomic::Add(&p2_ptr[b2 + P2_WPNCP], wp * ncp);
            Gpu::Atomic::Add(&p2_ptr[b2 + P2_WPNRP], wp * nrp);

            // Conditional cloud & core stats
            const bool is_cloud = (qc > qc_thresh);
            if (is_cloud) {
                const double dqc = qc - means_ptr[b1 + P1_QC_IC_SUM];
                Gpu::Atomic::Add(&p2_ptr[b2 + P2_QC_IC_VAR_SUM], dqc * dqc);
                if (wc > 0.0 && thvp > 0.0) {
                    Gpu::Atomic::Add(&p2_ptr[b2 + P2_CORE_CNT], 1.0);
                    Gpu::Atomic::Add(&p2_ptr[b2 + P2_W_CORE_SUM], wc);
                    Gpu::Atomic::Add(&p2_ptr[b2 + P2_MF_CORE_SUM], rho * wc);
                }
            }
        });
    }

    // Pass 2 on native z-face w (wp2_zm, wp3_zm) using cell-owned unique z-face iteration
    Gpu::DeviceVector<double> d_zm_m2(zm_len, 0.0);
    Gpu::DeviceVector<double> d_zm_m3(zm_len, 0.0);
    double* zm_m2_ptr = d_zm_m2.data();
    double* zm_m3_ptr = d_zm_m3.data();

    for (MFIter mfi(cons, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const Box tbx = mfi.tilebox() & eval_box;
        if (tbx.isEmpty()) { continue; }
        const auto w_arr = zvel.const_array(mfi);
        ParallelFor(tbx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            const int kk = k - klo;
            const int bi = (i - ilo) / bx_cells;
            const int bj = (j - jlo) / by_cells;
            const size_t base_zm = static_cast<size_t>(bi * nby + bj) * static_cast<size_t>(nz + 1);
            const size_t idx0 = base_zm + static_cast<size_t>(kk);
            const double wpf0 = static_cast<double>(w_arr(i, j, k)) - wm_zm_means_ptr[idx0];
            Gpu::Atomic::Add(&zm_m2_ptr[idx0], wpf0 * wpf0);
            Gpu::Atomic::Add(&zm_m3_ptr[idx0], wpf0 * wpf0 * wpf0);
            if (k == khi) {
                const size_t idx1 = base_zm + static_cast<size_t>(kk + 1);
                const double wpf1 = static_cast<double>(w_arr(i, j, k + 1)) - wm_zm_means_ptr[idx1];
                Gpu::Atomic::Add(&zm_m2_ptr[idx1], wpf1 * wpf1);
                Gpu::Atomic::Add(&zm_m3_ptr[idx1], wpf1 * wpf1 * wpf1);
            }
        });
    }

    Gpu::streamSynchronize();

    std::vector<double> h_p2(p2_len, 0.0);
    Gpu::copy(Gpu::deviceToHost, d_p2.begin(), d_p2.end(), h_p2.begin());
    ParallelAllReduce::Sum<double>(h_p2.data(), static_cast<int>(h_p2.size()),
                                   ParallelDescriptor::Communicator());

    std::vector<double> h_zm_m2(zm_len, 0.0);
    std::vector<double> h_zm_m3(zm_len, 0.0);
    Gpu::copy(Gpu::deviceToHost, d_zm_m2.begin(), d_zm_m2.end(), h_zm_m2.begin());
    Gpu::copy(Gpu::deviceToHost, d_zm_m3.begin(), d_zm_m3.end(), h_zm_m3.begin());
    ParallelAllReduce::Sum<double>(h_zm_m2.data(), static_cast<int>(h_zm_m2.size()),
                                   ParallelDescriptor::Communicator());
    ParallelAllReduce::Sum<double>(h_zm_m3.data(), static_cast<int>(h_zm_m3.size()),
                                   ParallelDescriptor::Communicator());

    // =========================================================================
    // Assemble HocSnapshotData (normalized moments, budgets, proxies, scalars)
    // =========================================================================
    HocSnapshotData out;
    out.time_s = time_s;
    out.nx = nx;
    out.ny = ny;
    out.nz = nz;
    out.block_nx = bx_cells;
    out.block_ny = by_cells;
    out.nbx = nbx;
    out.nby = nby;
    out.eval_ilo = ilo;
    out.eval_jlo = jlo;
    out.qc_threshold = qc_thresh;
    out.var_floor = var_floor;
    out.zt = zt;
    out.zm = zm;
    out.x_blk = x_blk;
    out.y_blk = y_blk;

    const size_t tot_zt = static_cast<size_t>(nblk) * static_cast<size_t>(nz);
    const size_t tot_zm = zm_len;

    for (const auto& meta : variable_catalog()) {
        if (meta.grid == "zt") {
            out.vars_zt[meta.name].assign(tot_zt, 0.0);
        } else if (meta.grid == "zm") {
            out.vars_zm[meta.name].assign(tot_zm, 0.0);
        }
    }

    const bool apply_sgs = (sgs != nullptr && nblk == 1);

    for (int b = 0; b < nblk; ++b) {
        const size_t blk_off_zt = static_cast<size_t>(b) * static_cast<size_t>(nz);
        const size_t blk_off_zm = static_cast<size_t>(b) * static_cast<size_t>(nz + 1);

        for (int k = 0; k < nz; ++k) {
            const size_t idx = blk_off_zt + static_cast<size_t>(k);
            const size_t b1 = idx * static_cast<size_t>(N_P1);
            const size_t b2 = idx * static_cast<size_t>(N_P2);

            // 1st moments
            out.vars_zt["u_mean"][idx]      = h_p1[b1 + P1_U];
            out.vars_zt["v_mean"][idx]      = h_p1[b1 + P1_V];
            out.vars_zt["w_mean_zt"][idx]   = h_p1[b1 + P1_W];
            out.vars_zt["thetal_mean"][idx] = h_p1[b1 + P1_THL];
            out.vars_zt["theta_mean"][idx]  = h_p1[b1 + P1_TH];
            out.vars_zt["thetav_mean"][idx] = h_p1[b1 + P1_THV];
            out.vars_zt["qt_mean"][idx]     = h_p1[b1 + P1_QT];
            out.vars_zt["qt_all_mean"][idx] = h_p1[b1 + P1_QTALL];
            out.vars_zt["qv_mean"][idx]     = h_p1[b1 + P1_QV];
            out.vars_zt["qc_mean"][idx]     = h_p1[b1 + P1_QC];
            out.vars_zt["qi_mean"][idx]     = h_p1[b1 + P1_QI];
            out.vars_zt["qr_mean"][idx]     = h_p1[b1 + P1_QR];
            out.vars_zt["nc_mean"][idx]     = h_p1[b1 + P1_NC];
            out.vars_zt["nr_mean"][idx]     = h_p1[b1 + P1_NR];
            out.vars_zt["T_mean"][idx]      = h_p1[b1 + P1_T];
            out.vars_zt["Tl_mean"][idx]     = h_p1[b1 + P1_TL];
            out.vars_zt["p_mean"][idx]      = h_p1[b1 + P1_P];
            out.vars_zt["rho_mean"][idx]    = h_p1[b1 + P1_RHO];
            out.vars_zt["exner_mean"][idx]  = h_p1[b1 + P1_EXNER];
            out.vars_zt["sl_mean"][idx]     = h_p1[b1 + P1_SL];
            out.vars_zt["s_mean"][idx]      = h_p1[b1 + P1_S];

            // 2nd moments
            const double up2       = h_p2[b2 + P2_UP2] / blk_area;
            const double vp2       = h_p2[b2 + P2_VP2] / blk_area;
            const double wp2       = h_p2[b2 + P2_WP2] / blk_area;
            const double tke_res   = 0.5 * (up2 + vp2 + wp2);
            const double upwp      = h_p2[b2 + P2_UPWP] / blk_area;
            const double vpwp      = h_p2[b2 + P2_VPWP] / blk_area;
            const double upvp      = h_p2[b2 + P2_UPVP] / blk_area;
            const double wpthlp    = h_p2[b2 + P2_WPTHLP] / blk_area;
            const double wpqtp     = h_p2[b2 + P2_WPQTP] / blk_area;
            const double wpqtallp  = h_p2[b2 + P2_WPQTALLP] / blk_area;
            const double wpthvp    = h_p2[b2 + P2_WPTHVP] / blk_area;
            const double wpqvp     = h_p2[b2 + P2_WPQVP] / blk_area;
            const double wpqcp     = h_p2[b2 + P2_WPQCP] / blk_area;
            const double wpqip     = h_p2[b2 + P2_WPQIP] / blk_area;
            const double wpqrp     = h_p2[b2 + P2_WPQRP] / blk_area;
            const double wpthp     = h_p2[b2 + P2_WPTHP] / blk_area;
            const double thlp2     = h_p2[b2 + P2_THLP2] / blk_area;
            const double qtp2      = h_p2[b2 + P2_QTP2] / blk_area;
            const double thlpqtp   = h_p2[b2 + P2_THLPQTP] / blk_area;

            out.vars_zt["up2"][idx]      = up2;
            out.vars_zt["vp2"][idx]      = vp2;
            out.vars_zt["wp2_zt"][idx]   = wp2;
            out.vars_zt["tke_res"][idx]  = tke_res;
            out.vars_zt["upwp"][idx]     = upwp;
            out.vars_zt["vpwp"][idx]     = vpwp;
            out.vars_zt["upvp"][idx]     = upvp;
            out.vars_zt["wpthlp"][idx]   = wpthlp;
            out.vars_zt["wpqtp"][idx]    = wpqtp;
            out.vars_zt["wpqtallp"][idx] = wpqtallp;
            out.vars_zt["wpthvp"][idx]   = wpthvp;
            out.vars_zt["wpqvp"][idx]    = wpqvp;
            out.vars_zt["wpqcp"][idx]    = wpqcp;
            out.vars_zt["wpqip"][idx]    = wpqip;
            out.vars_zt["wpqrp"][idx]    = wpqrp;
            out.vars_zt["wpthp"][idx]    = wpthp;
            out.vars_zt["thlp2"][idx]    = thlp2;
            out.vars_zt["qtp2"][idx]     = qtp2;
            out.vars_zt["thlpqtp"][idx]  = thlpqtp;
            out.vars_zt["upthlp"][idx]   = h_p2[b2 + P2_UPTHLP] / blk_area;
            out.vars_zt["vpthlp"][idx]   = h_p2[b2 + P2_VPTHLP] / blk_area;
            out.vars_zt["upqtp"][idx]    = h_p2[b2 + P2_UPQTP] / blk_area;
            out.vars_zt["vpqtp"][idx]    = h_p2[b2 + P2_VPQTP] / blk_area;
            out.vars_zt["wppp"][idx]     = h_p2[b2 + P2_WPPP] / blk_area;

            // 3rd & 4th moments
            const double wp3       = h_p2[b2 + P2_WP3] / blk_area;
            const double thlp3     = h_p2[b2 + P2_THLP3] / blk_area;
            const double qtp3      = h_p2[b2 + P2_QTP3] / blk_area;
            const double wp4       = h_p2[b2 + P2_WP4] / blk_area;
            out.vars_zt["wp3_zt"][idx]    = wp3;
            out.vars_zt["thlp3"][idx]     = thlp3;
            out.vars_zt["qtp3"][idx]      = qtp3;
            out.vars_zt["wp2thlp"][idx]   = h_p2[b2 + P2_WP2THLP] / blk_area;
            out.vars_zt["wp2qtp"][idx]    = h_p2[b2 + P2_WP2QTP] / blk_area;
            out.vars_zt["wpthlp2"][idx]   = h_p2[b2 + P2_WPTHLP2] / blk_area;
            out.vars_zt["wpqtp2"][idx]    = h_p2[b2 + P2_WPQTP2] / blk_area;
            out.vars_zt["wpthlpqtp"][idx] = h_p2[b2 + P2_WPTHLPQTP] / blk_area;
            out.vars_zt["wptke"][idx]     = h_p2[b2 + P2_WPTKE] / blk_area;
            out.vars_zt["wp4_zt"][idx]    = wp4;

            // Skewness, kurtosis, correlations, ADG1 weight
            const double skw = safe_skew(wp3, wp2, var_floor);
            out.vars_zt["Skw_zt"][idx]         = skw;
            out.vars_zt["Skthl"][idx]          = safe_skew(thlp3, thlp2, var_floor);
            out.vars_zt["Skqt"][idx]           = safe_skew(qtp3, qtp2, var_floor);
            out.vars_zt["Kurtw_zt"][idx]       = safe_kurt(wp4, wp2, var_floor);
            out.vars_zt["corr_thl_qt"][idx]    = safe_corr(thlpqtp, thlp2, qtp2, var_floor);
            out.vars_zt["corr_w_thl"][idx]     = safe_corr(wpthlp, wp2, thlp2, var_floor);
            out.vars_zt["corr_w_qt"][idx]      = safe_corr(wpqtp, wp2, qtp2, var_floor);
            out.vars_zt["adg1_mixt_frac"][idx] = adg1_weight(skw);

            // Saturation excess & cloud/core conditional stats
            const double svar = h_p2[b2 + P2_SVAR] / blk_area;
            const double sm3  = h_p2[b2 + P2_SM3] / blk_area;
            out.vars_zt["s_var"][idx]  = svar;
            out.vars_zt["s_skew"][idx] = safe_skew(sm3, svar, var_floor);
            out.vars_zt["wps"][idx]    = h_p2[b2 + P2_WPS] / blk_area;

            const double c_cnt = h_p1[b1 + P1_CLOUD_CNT];
            const double core_cnt = h_p2[b2 + P2_CORE_CNT];
            const double qc_ic = h_p1[b1 + P1_QC_IC_SUM];
            out.vars_zt["cloud_frac"][idx]     = c_cnt / blk_area;
            out.vars_zt["core_frac"][idx]      = core_cnt / blk_area;
            out.vars_zt["qc_incloud"][idx]     = qc_ic;
            out.vars_zt["qr_incloud"][idx]     = h_p1[b1 + P1_QR_IC_SUM];
            out.vars_zt["nc_incloud"][idx]     = h_p1[b1 + P1_NC_IC_SUM];
            out.vars_zt["w_incloud"][idx]      = h_p1[b1 + P1_W_IC_SUM];
            out.vars_zt["w_core"][idx]         = (core_cnt > 0.0) ? (h_p2[b2 + P2_W_CORE_SUM] / core_cnt) : 0.0;
            out.vars_zt["mass_flux_core"][idx] = h_p2[b2 + P2_MF_CORE_SUM] / blk_area;
            const double qc_var_ic = (c_cnt > 0.0) ? (h_p2[b2 + P2_QC_IC_VAR_SUM] / c_cnt) : 0.0;
            out.vars_zt["qc_var_incloud"][idx]     = qc_var_ic;
            out.vars_zt["qc_rel_var_incloud"][idx] = (qc_ic > 1.0e-15) ? (qc_var_ic / (qc_ic * qc_ic)) : 0.0;

            // Microphysics covariances
            out.vars_zt["qcp2"][idx]   = h_p2[b2 + P2_QCP2] / blk_area;
            out.vars_zt["qrp2"][idx]   = h_p2[b2 + P2_QRP2] / blk_area;
            out.vars_zt["ncp2"][idx]   = h_p2[b2 + P2_NCP2] / blk_area;
            out.vars_zt["nrp2"][idx]   = h_p2[b2 + P2_NRP2] / blk_area;
            out.vars_zt["qcpncp"][idx] = h_p2[b2 + P2_QCPNCP] / blk_area;
            out.vars_zt["qrpnrp"][idx] = h_p2[b2 + P2_QRPNRP] / blk_area;
            out.vars_zt["qcpqrp"][idx] = h_p2[b2 + P2_QCPQRP] / blk_area;
            out.vars_zt["wpncp"][idx]  = h_p2[b2 + P2_WPNCP] / blk_area;
            out.vars_zt["wpnrp"][idx]  = h_p2[b2 + P2_WPNRP] / blk_area;

            // SGS & totals (per-block from sgs3d when provided, else 1D domain fallback)
            double tke_sgs = h_p1[b1 + P1_KSGS];
            double tke_diss_sgs = 0.0;
            double tau33_sgs = 0.0;
            double upwp_sgs = 0.0, vpwp_sgs = 0.0, wpthlp_sgs = 0.0, wpqtp_sgs = 0.0, wpthvp_sgs = 0.0;
            const double th_m = h_p1[b1 + P1_TH];
            const double qv_m = h_p1[b1 + P1_QV];
            const double qc_m = std::max(h_p1[b1 + P1_QC], 0.0);
            if (has_sgs3d) {
                upwp_sgs     = h_p1[b1 + P1_TAU13];
                vpwp_sgs     = h_p1[b1 + P1_TAU23];
                tau33_sgs    = h_p1[b1 + P1_TAU33];
                tke_diss_sgs = h_p1[b1 + P1_DISS];
                const double hfx  = h_p1[b1 + P1_HFX3];
                const double q1fx = h_p1[b1 + P1_Q1FX3];
                const double q2fx = h_p1[b1 + P1_Q2FX3];
                const double ex_m = std::max(h_p1[b1 + P1_EXNER], 1.0e-12);
                wpthlp_sgs = hfx - (static_cast<double>(L_v) / (static_cast<double>(Cp_d) * ex_m)) * q2fx;
                wpqtp_sgs  = q1fx + q2fx;
                wpthvp_sgs = (1.0 + static_cast<double>(epsv) * qv_m - qc_m) * hfx
                           + static_cast<double>(epsv) * th_m * q1fx
                           - th_m * q2fx;
            } else if (apply_sgs) {
                if (static_cast<int>(sgs->ksgs.size()) == nz && !use_tke) { tke_sgs = sgs->ksgs[k]; }
                if (static_cast<int>(sgs->tau13.size()) == nz) { upwp_sgs = sgs->tau13[k]; }
                if (static_cast<int>(sgs->tau23.size()) == nz) { vpwp_sgs = sgs->tau23[k]; }
                if (static_cast<int>(sgs->tau33.size()) == nz) { tau33_sgs = sgs->tau33[k]; }
                if (static_cast<int>(sgs->diss.size()) == nz) { tke_diss_sgs = sgs->diss[k]; }
                const double q2fx = (static_cast<int>(sgs->sgsq2fx.size()) == nz) ? sgs->sgsq2fx[k] : 0.0;
                const double q1fx = (static_cast<int>(sgs->sgsq1fx.size()) == nz) ? sgs->sgsq1fx[k] : 0.0;
                const double hfx  = (static_cast<int>(sgs->sgshfx.size()) == nz) ? sgs->sgshfx[k] : 0.0;
                const double ex_m = std::max(h_p1[b1 + P1_EXNER], 1.0e-12);
                wpthlp_sgs = hfx - (static_cast<double>(L_v) / (static_cast<double>(Cp_d) * ex_m)) * q2fx;
                wpqtp_sgs  = q1fx + q2fx;
                wpthvp_sgs = (1.0 + static_cast<double>(epsv) * qv_m - qc_m) * hfx
                           + static_cast<double>(epsv) * th_m * q1fx
                           - th_m * q2fx;
            }
            const double wp2_sgs = std::max(0.0, (2.0 / 3.0) * tke_sgs + tau33_sgs);
            const double wpthvp_res = out.vars_zt["wpthvp"][idx];
            out.vars_zt["tke_sgs"][idx]      = tke_sgs;
            out.vars_zt["tke_tot"][idx]      = tke_res + tke_sgs;
            out.vars_zt["wp2_sgs"][idx]      = wp2_sgs;
            out.vars_zt["wp2_tot"][idx]      = wp2 + wp2_sgs;
            out.vars_zt["tke_diss_sgs"][idx] = tke_diss_sgs;
            out.vars_zt["upwp_sgs"][idx]     = upwp_sgs;
            out.vars_zt["vpwp_sgs"][idx]     = vpwp_sgs;
            out.vars_zt["wpthlp_sgs"][idx]   = wpthlp_sgs;
            out.vars_zt["wpqtp_sgs"][idx]    = wpqtp_sgs;
            out.vars_zt["wpthvp_sgs"][idx]   = wpthvp_sgs;
            out.vars_zt["upwp_tot"][idx]     = upwp + upwp_sgs;
            out.vars_zt["vpwp_tot"][idx]     = vpwp + vpwp_sgs;
            out.vars_zt["wpthlp_tot"][idx]   = wpthlp + wpthlp_sgs;
            out.vars_zt["wpqtp_tot"][idx]    = wpqtp + wpqtp_sgs;
            out.vars_zt["wpthvp_tot"][idx]   = wpthvp_res + wpthvp_sgs;
        }

        // Budgets & closure proxies per block column
        auto du_dz      = ddz_profile(&out.vars_zt["u_mean"][blk_off_zt], zt);
        auto dv_dz      = ddz_profile(&out.vars_zt["v_mean"][blk_off_zt], zt);
        auto dthl_dz    = ddz_profile(&out.vars_zt["thetal_mean"][blk_off_zt], zt);
        auto dthv_dz    = ddz_profile(&out.vars_zt["thetav_mean"][blk_off_zt], zt);
        auto dqt_dz     = ddz_profile(&out.vars_zt["qt_mean"][blk_off_zt], zt);
        auto dwptke_dz  = ddz_profile(&out.vars_zt["wptke"][blk_off_zt], zt);
        auto dwp3_dz    = ddz_profile(&out.vars_zt["wp3_zt"][blk_off_zt], zt);
        auto dwpthl2_dz = ddz_profile(&out.vars_zt["wpthlp2"][blk_off_zt], zt);
        auto dwpqt2_dz  = ddz_profile(&out.vars_zt["wpqtp2"][blk_off_zt], zt);
        auto dwp2thl_dz = ddz_profile(&out.vars_zt["wp2thlp"][blk_off_zt], zt);
        auto dwp2qt_dz  = ddz_profile(&out.vars_zt["wp2qtp"][blk_off_zt], zt);

        const double qnan = std::numeric_limits<double>::quiet_NaN();
        for (int k = 0; k < nz; ++k) {
            const size_t idx = blk_off_zt + static_cast<size_t>(k);
            const double thv_safe = std::max(out.vars_zt["thetav_mean"][idx], 1.0);
            const double N2 = (static_cast<double>(CONST_GRAV) / thv_safe) * dthv_dz[k];
            const double uw = out.vars_zt["upwp"][idx];
            const double vw = out.vars_zt["vpwp"][idx];
            const double wthl = out.vars_zt["wpthlp"][idx];
            const double wqt  = out.vars_zt["wpqtp"][idx];

            out.vars_zt["brunt_N2"][idx]               = N2;
            out.vars_zt["shear_prod_tke"][idx]         = -(uw * du_dz[k] + vw * dv_dz[k]);
            out.vars_zt["buoy_prod_tke"][idx]          = (static_cast<double>(CONST_GRAV) / thv_safe) * out.vars_zt["wpthvp"][idx];
            out.vars_zt["turb_trans_tke"][idx]         = -dwptke_dz[k];
            out.vars_zt["turb_trans_wp2"][idx]         = -dwp3_dz[k];
            out.vars_zt["mean_grad_prod_thlp2"][idx]   = -2.0 * wthl * dthl_dz[k];
            out.vars_zt["mean_grad_prod_qtp2"][idx]    = -2.0 * wqt  * dqt_dz[k];
            out.vars_zt["mean_grad_prod_thlpqtp"][idx] = -(wthl * dqt_dz[k] + wqt * dthl_dz[k]);
            out.vars_zt["turb_trans_thlp2"][idx]       = -dwpthl2_dz[k];
            out.vars_zt["turb_trans_qtp2"][idx]        = -dwpqt2_dz[k];
            out.vars_zt["turb_trans_wpthlp"][idx]      = -dwp2thl_dz[k];
            out.vars_zt["turb_trans_wpqtp"][idx]       = -dwp2qt_dz[k];

            out.vars_zt["Kh_diag"][idx] = (std::abs(dthl_dz[k]) > 1.0e-7) ? (-wthl / dthl_dz[k]) : qnan;
            const double shear2 = du_dz[k] * du_dz[k] + dv_dz[k] * dv_dz[k];
            out.vars_zt["Km_diag"][idx] = (shear2 > 1.0e-10)
                ? (-(uw * du_dz[k] + vw * dv_dz[k]) / shear2) : qnan;
            out.vars_zt["L_deardorff"][idx] = (N2 > 1.0e-8)
                ? (0.76 * std::sqrt(std::max(out.vars_zt["tke_tot"][idx], kMinTke)) / std::sqrt(N2)) : qnan;
        }

        // Staggered zm face moments
        for (int k = 0; k <= nz; ++k) {
            const size_t idx = blk_off_zm + static_cast<size_t>(k);
            const double m2 = h_zm_m2[idx] / blk_area;
            const double m3 = h_zm_m3[idx] / blk_area;
            out.vars_zm["w_mean_zm"][idx] = h_wm_zm[idx];
            out.vars_zm["wp2_zm"][idx]    = m2;
            out.vars_zm["wp3_zm"][idx]    = m3;
            out.vars_zm["Skw_zm"][idx]    = safe_skew(m3, m2, var_floor);
        }
    }

    // Domain-level column scalars (aggregate across blocks)
    double lwp = 0.0, rwp = 0.0;
    std::vector<double> thl_dom(nz, 0.0), cf_dom(nz, 0.0);
    for (int k = 0; k < nz; ++k) {
        double rqc = 0.0, rqr = 0.0;
        for (int b = 0; b < nblk; ++b) {
            const size_t idx = static_cast<size_t>(b) * static_cast<size_t>(nz) + static_cast<size_t>(k);
            const size_t b1 = idx * static_cast<size_t>(N_P1);
            rqc += h_p1[b1 + P1_RHO_QC];
            rqr += h_p1[b1 + P1_RHO_QR];
            thl_dom[k] += h_p1[b1 + P1_THL];
            cf_dom[k]  += h_p1[b1 + P1_CLOUD_CNT] / blk_area;
        }
        const double inv_nblk = 1.0 / static_cast<double>(nblk);
        rqc *= inv_nblk;
        rqr *= inv_nblk;
        thl_dom[k] *= inv_nblk;
        cf_dom[k]  *= inv_nblk;
        const double dz = zm[k + 1] - zm[k];
        lwp += rqc * dz;
        rwp += rqr * dz;
    }

    auto dthl_dom = ddz_profile(thl_dom.data(), zt);
    int k_zi = 0;
    for (int k = 1; k < nz; ++k) {
        if (dthl_dom[k] > dthl_dom[k_zi]) { k_zi = k; }
    }
    const double qnan = std::numeric_limits<double>::quiet_NaN();
    double zcb = qnan, zct = qnan;
    for (int k = 0; k < nz; ++k) {
        if (cf_dom[k] > 0.0) {
            if (std::isnan(zcb)) { zcb = zt[k]; }
            zct = zt[k];
        }
    }
    long long cloudy_cols = 0;
    for (int v : h_col_cloud) { cloudy_cols += (v != 0 ? 1 : 0); }
    const double cc_total = static_cast<double>(cloudy_cols)
                          / (static_cast<double>(nx) * static_cast<double>(ny));

    out.scalars["lwp"] = lwp;
    out.scalars["rwp"] = rwp;
    out.scalars["zi_grad"] = zt[k_zi];
    out.scalars["zcb"] = zcb;
    out.scalars["zct"] = zct;
    out.scalars["cloud_cover_total"] = cc_total;

    return out;
}

HocConsistencySummary verify_hoc_consistency (
    const HocSnapshotData& res,
    double rtol,
    double atol,
    bool check_uniform_pressure_thetal_flux)
{
    HocConsistencySummary sum;
    const auto& zt = res.vars_zt;
    const auto& zm = res.vars_zm;
    const size_t n = static_cast<size_t>(res.nbx * res.nby * res.nz);

    auto fail = [&](const std::string& msg) {
        sum.all_passed = false;
        sum.failures.push_back(msg);
    };

    // 0. Explicit finiteness check so NaN/Inf can never be swallowed by std::min/std::max
    {
        auto is_masked_zt = [](const std::string& name) {
            return (name == "Kh_diag" || name == "Km_diag" || name == "L_deardorff");
        };
        for (const auto& kv : zt) {
            if (is_masked_zt(kv.first)) { continue; }
            for (double v : kv.second) {
                if (!std::isfinite(v)) {
                    fail("nonfinite_moment: vars_zt[" + kv.first + "]");
                    break;
                }
            }
        }
        for (const auto& kv : zm) {
            for (double v : kv.second) {
                if (!std::isfinite(v)) {
                    fail("nonfinite_moment: vars_zm[" + kv.first + "]");
                    break;
                }
            }
        }
        for (const auto& kv : res.scalars) {
            if (kv.first == "zcb" || kv.first == "zct") { continue; }
            if (!std::isfinite(kv.second)) {
                fail("nonfinite_scalar: " + kv.first);
            }
        }
    }

    // 1. Variance & even-moment non-negativity
    const std::array<const char*, 18> nonneg_keys = {
        "up2", "vp2", "wp2_zt", "wp2_sgs", "wp2_tot", "tke_res", "tke_sgs", "tke_tot",
        "thlp2", "qtp2", "wp4_zt", "s_var", "qcp2", "qrp2",
        "ncp2", "nrp2", "qc_var_incloud", "qc_rel_var_incloud"
    };
    double min_v = 0.0;
    for (const char* k : nonneg_keys) {
        for (double v : zt.at(k)) { min_v = std::min(min_v, v); }
    }
    for (double v : zm.at("wp2_zm")) { min_v = std::min(min_v, v); }
    if (min_v < -atol) {
        fail("variance_nonnegativity: min=" + std::to_string(min_v));
    }

    // 2. Exact TKE, wp2_tot, and wpthvp_tot additive identities
    double max_tke_err = 0.0, tke_scale = 1.0;
    for (size_t i = 0; i < n; ++i) {
        const double e1 = std::abs(zt.at("tke_res")[i] - 0.5 * (zt.at("up2")[i] + zt.at("vp2")[i] + zt.at("wp2_zt")[i]));
        const double e2 = std::abs(zt.at("tke_tot")[i] - (zt.at("tke_res")[i] + zt.at("tke_sgs")[i]));
        const double e3 = std::abs(zt.at("wp2_tot")[i] - (zt.at("wp2_zt")[i] + zt.at("wp2_sgs")[i]));
        const double e4 = std::abs(zt.at("wpthvp_tot")[i] - (zt.at("wpthvp")[i] + zt.at("wpthvp_sgs")[i]));
        max_tke_err = std::max({max_tke_err, e1, e2, e3, e4});
        tke_scale = std::max({tke_scale, std::abs(zt.at("tke_tot")[i]), std::abs(zt.at("wp2_tot")[i]), std::abs(zt.at("wpthvp_tot")[i])});
    }
    if (max_tke_err > atol + rtol * tke_scale) {
        fail("tke_additive_identity: max_err=" + std::to_string(max_tke_err));
    }

    // 3. Cauchy-Schwarz on covariance pairs + scale-invariant 3x3 correlation PSD on Reynolds & (w, thl, qt)
    const std::array<std::array<const char*, 3>, 12> pairs = {{
        {"upwp", "up2", "wp2_zt"}, {"vpwp", "vp2", "wp2_zt"}, {"upvp", "up2", "vp2"},
        {"wpthlp", "wp2_zt", "thlp2"}, {"wpqtp", "wp2_zt", "qtp2"}, {"thlpqtp", "thlp2", "qtp2"},
        {"wpqcp", "wp2_zt", "qcp2"}, {"wpqrp", "wp2_zt", "qrp2"}, {"qcpncp", "qcp2", "ncp2"},
        {"qrpnrp", "qrp2", "nrp2"}, {"qcpqrp", "qcp2", "qrp2"}, {"wps", "wp2_zt", "s_var"}
    }};
    double worst_cs = 0.0;
    double worst_cs_zero = 0.0;
    for (const auto& pr : pairs) {
        const auto& cov = zt.at(pr[0]);
        const auto& vx  = zt.at(pr[1]);
        const auto& vy  = zt.at(pr[2]);
        for (size_t i = 0; i < n; ++i) {
            const double rhs = std::max(vx[i], 0.0) * std::max(vy[i], 0.0);
            if (rhs > 0.0) {
                const double ex = (cov[i] * cov[i] - rhs) / std::max(rhs, 1.0e-30);
                worst_cs = std::max(worst_cs, ex);
            } else {
                worst_cs_zero = std::max(worst_cs_zero, std::abs(cov[i]));
            }
        }
    }
    if (worst_cs > 1.0e-9 || worst_cs_zero > atol) {
        fail("cauchy_schwarz_covariances: worst_rel=" + std::to_string(worst_cs)
             + ", worst_zero_var_cov=" + std::to_string(worst_cs_zero));
    }

    double min_eig = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double e_r = min_eigenvalue_corr3x3(
            zt.at("up2")[i], zt.at("vp2")[i], zt.at("wp2_zt")[i],
            zt.at("upvp")[i], zt.at("upwp")[i], zt.at("vpwp")[i],
            res.var_floor, atol);
        const double e_c = min_eigenvalue_corr3x3(
            zt.at("wp2_zt")[i], zt.at("thlp2")[i], zt.at("qtp2")[i],
            zt.at("wpthlp")[i], zt.at("wpqtp")[i], zt.at("thlpqtp")[i],
            res.var_floor, atol);
        min_eig = std::min({min_eig, e_r, e_c});
    }
    if (min_eig < -1.0e-9) {
        fail("covariance_matrix_psd: min_eig=" + std::to_string(min_eig));
    }

    // 4. Pearson skewness-kurtosis realizability: Kurt_w >= Sk_w^2 + 1
    double max_k_def = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (zt.at("wp2_zt")[i] > res.var_floor) {
            const double sk = zt.at("Skw_zt")[i];
            const double def = (sk * sk + 1.0) - zt.at("Kurtw_zt")[i];
            max_k_def = std::max(max_k_def, def);
        }
    }
    if (max_k_def > 1.0e-9) {
        fail("pearson_skewness_kurtosis_bound: max_deficit=" + std::to_string(max_k_def));
    }

    // 5. Linear moisture & flux identities + fraction/ADG1 bounds + SGS+resolved=total
    double max_m_err = 0.0, max_sgs_err = 0.0, max_fb = 0.0, max_thlf = 0.0;
    for (size_t i = 0; i < n; ++i) {
        max_m_err = std::max(max_m_err, std::abs(zt.at("qt_mean")[i] - (zt.at("qv_mean")[i] + zt.at("qc_mean")[i] + zt.at("qi_mean")[i])));
        max_m_err = std::max(max_m_err, std::abs(zt.at("qt_all_mean")[i] - (zt.at("qt_mean")[i] + zt.at("qr_mean")[i])));
        max_m_err = std::max(max_m_err, std::abs(zt.at("wpqtallp")[i] - (zt.at("wpqtp")[i] + zt.at("wpqrp")[i])));
        max_m_err = std::max(max_m_err, std::abs(zt.at("wpqtp")[i] - (zt.at("wpqvp")[i] + zt.at("wpqcp")[i] + zt.at("wpqip")[i])));
        max_sgs_err = std::max(max_sgs_err, std::abs(zt.at("upwp_tot")[i] - (zt.at("upwp")[i] + zt.at("upwp_sgs")[i])));
        max_sgs_err = std::max(max_sgs_err, std::abs(zt.at("vpwp_tot")[i] - (zt.at("vpwp")[i] + zt.at("vpwp_sgs")[i])));
        max_sgs_err = std::max(max_sgs_err, std::abs(zt.at("wpthlp_tot")[i] - (zt.at("wpthlp")[i] + zt.at("wpthlp_sgs")[i])));
        max_sgs_err = std::max(max_sgs_err, std::abs(zt.at("wpqtp_tot")[i] - (zt.at("wpqtp")[i] + zt.at("wpqtp_sgs")[i])));
        max_fb = std::max({max_fb,
                           -zt.at("core_frac")[i],
                           zt.at("core_frac")[i] - zt.at("cloud_frac")[i],
                           zt.at("cloud_frac")[i] - 1.0,
                           -zt.at("adg1_mixt_frac")[i],
                           zt.at("adg1_mixt_frac")[i] - 1.0});
        if (check_uniform_pressure_thetal_flux) {
            const double ex = std::max(zt.at("exner_mean")[i], 1.0e-12);
            const double rhs = zt.at("wpthp")[i]
                - (static_cast<double>(L_v) / (static_cast<double>(Cp_d) * ex)) * zt.at("wpqcp")[i]
                - (kLatentSubl / (static_cast<double>(Cp_d) * ex)) * zt.at("wpqip")[i];
            max_thlf = std::max(max_thlf, std::abs(zt.at("wpthlp")[i] - rhs));
        }
    }
    if (max_m_err > atol + rtol) { fail("moisture_linear_identities: max_err=" + std::to_string(max_m_err)); }
    if (max_sgs_err > atol + rtol) { fail("resolved_plus_sgs_equals_total: max_err=" + std::to_string(max_sgs_err)); }
    if (max_fb > 1.0e-12) { fail("cloud_fraction_and_adg1_bounds: max_viol=" + std::to_string(max_fb)); }
    if (check_uniform_pressure_thetal_flux && max_thlf > atol + rtol) {
        fail("uniform_pressure_thetal_flux_identity: max_err=" + std::to_string(max_thlf));
    }

    return sum;
}

HocConsistencySummary verify_coarse_decomposition (
    const HocSnapshotData& dom,
    const HocSnapshotData& blk,
    double rtol,
    double atol)
{
    HocConsistencySummary sum;
    const int nz = dom.nz;
    const int nblk = blk.nbx * blk.nby;
    const double inv_nb = 1.0 / static_cast<double>(nblk);
    auto fail = [&](const std::string& msg) {
        sum.all_passed = false;
        sum.failures.push_back(msg);
    };

    auto check_finite_vec = [&](const std::vector<double>& v, const std::string& label) -> bool {
        for (double x : v) {
            if (!std::isfinite(x)) {
                fail("nonfinite_coarse_decomposition: " + label);
                return false;
            }
        }
        return true;
    };

    // 1. Law of Total Variance
    const std::array<std::pair<const char*, const char*>, 7> ltv_pairs = {{
        {"u_mean", "up2"}, {"v_mean", "vp2"}, {"w_mean_zt", "wp2_zt"},
        {"thetal_mean", "thlp2"}, {"qt_mean", "qtp2"}, {"qc_mean", "qcp2"}, {"s_mean", "s_var"}
    }};
    for (const auto& pr : ltv_pairs) {
        const auto& dm  = dom.vars_zt.at(pr.first);
        const auto& dv  = dom.vars_zt.at(pr.second);
        const auto& bm  = blk.vars_zt.at(pr.first);
        const auto& bv  = blk.vars_zt.at(pr.second);
        if (!check_finite_vec(dm, std::string("dom.") + pr.first) ||
            !check_finite_vec(dv, std::string("dom.") + pr.second) ||
            !check_finite_vec(bm, std::string("blk.") + pr.first) ||
            !check_finite_vec(bv, std::string("blk.") + pr.second)) {
            continue;
        }
        double scale = 0.0;
        for (int k = 0; k < nz; ++k) { scale = std::max(scale, std::abs(dv[k])); }
        double max_err = 0.0;
        for (int k = 0; k < nz; ++k) {
            double mean_var = 0.0, var_mean = 0.0;
            for (int b = 0; b < nblk; ++b) {
                const size_t idx = static_cast<size_t>(b) * static_cast<size_t>(nz) + static_cast<size_t>(k);
                mean_var += bv[idx];
                const double d = bm[idx] - dm[k];
                var_mean += d * d;
            }
            const double recon = (mean_var + var_mean) * inv_nb;
            max_err = std::max(max_err, std::abs(dv[k] - recon));
        }
        if (max_err > atol + rtol * scale) {
            fail(std::string("law_of_total_variance(") + pr.second + "): max_err=" + std::to_string(max_err));
        }
    }

    // 2. Law of Total Covariance
    const std::array<std::array<const char*, 3>, 6> ltc_triples = {{
        {"u_mean", "w_mean_zt", "upwp"}, {"v_mean", "w_mean_zt", "vpwp"},
        {"w_mean_zt", "thetal_mean", "wpthlp"}, {"w_mean_zt", "qt_mean", "wpqtp"},
        {"thetal_mean", "qt_mean", "thlpqtp"}, {"qc_mean", "nc_mean", "qcpncp"}
    }};
    for (const auto& tr : ltc_triples) {
        const auto& dmx = dom.vars_zt.at(tr[0]);
        const auto& dmy = dom.vars_zt.at(tr[1]);
        const auto& dc  = dom.vars_zt.at(tr[2]);
        const auto& bmx = blk.vars_zt.at(tr[0]);
        const auto& bmy = blk.vars_zt.at(tr[1]);
        const auto& bc  = blk.vars_zt.at(tr[2]);
        if (!check_finite_vec(dmx, std::string("dom.") + tr[0]) ||
            !check_finite_vec(dmy, std::string("dom.") + tr[1]) ||
            !check_finite_vec(dc,  std::string("dom.") + tr[2]) ||
            !check_finite_vec(bmx, std::string("blk.") + tr[0]) ||
            !check_finite_vec(bmy, std::string("blk.") + tr[1]) ||
            !check_finite_vec(bc,  std::string("blk.") + tr[2])) {
            continue;
        }
        double scale = 0.0;
        for (int k = 0; k < nz; ++k) { scale = std::max(scale, std::abs(dc[k])); }
        double max_err = 0.0;
        for (int k = 0; k < nz; ++k) {
            double mean_cov = 0.0, cov_mean = 0.0;
            for (int b = 0; b < nblk; ++b) {
                const size_t idx = static_cast<size_t>(b) * static_cast<size_t>(nz) + static_cast<size_t>(k);
                mean_cov += bc[idx];
                cov_mean += (bmx[idx] - dmx[k]) * (bmy[idx] - dmy[k]);
            }
            const double recon = (mean_cov + cov_mean) * inv_nb;
            max_err = std::max(max_err, std::abs(dc[k] - recon));
        }
        if (max_err > atol + rtol * scale) {
            fail(std::string("law_of_total_covariance(") + tr[2] + "): max_err=" + std::to_string(max_err));
        }
    }

    // 3. Law of Total Third Central Moment
    const std::array<std::array<const char*, 3>, 3> ltm3_triples = {{
        {"w_mean_zt", "wp2_zt", "wp3_zt"},
        {"thetal_mean", "thlp2", "thlp3"},
        {"qt_mean", "qtp2", "qtp3"}
    }};
    for (const auto& tr : ltm3_triples) {
        const auto& dm  = dom.vars_zt.at(tr[0]);
        const auto& dm3 = dom.vars_zt.at(tr[2]);
        const auto& bm  = blk.vars_zt.at(tr[0]);
        const auto& bv  = blk.vars_zt.at(tr[1]);
        const auto& bm3 = blk.vars_zt.at(tr[2]);
        if (!check_finite_vec(dm,  std::string("dom.") + tr[0]) ||
            !check_finite_vec(dm3, std::string("dom.") + tr[2]) ||
            !check_finite_vec(bm,  std::string("blk.") + tr[0]) ||
            !check_finite_vec(bv,  std::string("blk.") + tr[1]) ||
            !check_finite_vec(bm3, std::string("blk.") + tr[2])) {
            continue;
        }
        double scale = 0.0;
        for (int k = 0; k < nz; ++k) { scale = std::max(scale, std::abs(dm3[k])); }
        double max_err = 0.0;
        for (int k = 0; k < nz; ++k) {
            double mean_v = 0.0;
            for (int b = 0; b < nblk; ++b) {
                mean_v += bv[static_cast<size_t>(b) * static_cast<size_t>(nz) + static_cast<size_t>(k)];
            }
            mean_v *= inv_nb;
            double sum_m3 = 0.0, sum_mu3 = 0.0, sum_cov_mv = 0.0;
            for (int b = 0; b < nblk; ++b) {
                const size_t idx = static_cast<size_t>(b) * static_cast<size_t>(nz) + static_cast<size_t>(k);
                const double mu_c = bm[idx] - dm[k];
                const double v_c  = bv[idx] - mean_v;
                sum_m3     += bm3[idx];
                sum_mu3    += mu_c * mu_c * mu_c;
                sum_cov_mv += mu_c * v_c;
            }
            const double recon = (sum_m3 + sum_mu3 + 3.0 * sum_cov_mv) * inv_nb;
            max_err = std::max(max_err, std::abs(dm3[k] - recon));
        }
        if (max_err > atol + rtol * scale) {
            fail(std::string("law_of_total_third_moment(") + tr[2] + "): max_err=" + std::to_string(max_err));
        }
    }

    return sum;
}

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
    bool has_crse_geom_override,
    const amrex::Geometry* crse_geom_override)
{
    using namespace amrex;

    if (ref_ratio[2] != 1) {
        amrex::Abort("ERF_HOCDiagnostics::coarsen_les_state_to_crse_box requires ref_ratio[2] == 1");
    }

    CoarsenedLesState out;
    out.crse_box = crse_box;

    if (has_crse_geom_override && crse_geom_override != nullptr) {
        out.crse_geom = *crse_geom_override;
    } else {
        Box crse_dom = amrex::coarsen(fine_geom.Domain(), ref_ratio);
        Array<int, AMREX_SPACEDIM> is_per{
            fine_geom.isPeriodic(0) ? 1 : 0,
            fine_geom.isPeriodic(1) ? 1 : 0,
            fine_geom.isPeriodic(2) ? 1 : 0
        };
        out.crse_geom.define(crse_dom, fine_geom.ProbDomain(),
                             fine_geom.CoordInt(), is_per);
    }

    // Build full-height BoxArray covering crse_box (required by ShocDriver).
    out.ba.define(crse_box);
    const int max_xy = std::max(4, std::max(crse_box.length(0), crse_box.length(1)) / 2);
    out.ba.maxSize(IntVect(max_xy, max_xy, crse_box.length(2)));
    out.dm.define(out.ba);

    const int ncomp = fine_cons.nComp();
    out.cons.define(out.ba, out.dm, ncomp, 0);
    out.xvel.define(amrex::convert(out.ba, IntVect(1, 0, 0)), out.dm, 1, 0);
    out.yvel.define(amrex::convert(out.ba, IntVect(0, 1, 0)), out.dm, 1, 0);
    out.zvel.define(amrex::convert(out.ba, IntVect(0, 0, 1)), out.dm, 1, 0);
    out.hfx3.define(amrex::convert(out.ba, IntVect(0, 0, 1)), out.dm, 1, 0);
    out.q1fx3.define(amrex::convert(out.ba, IntVect(0, 0, 1)), out.dm, 1, 0);
    out.tau13.define(amrex::convert(out.ba, IntVect(1, 0, 1)), out.dm, 1, 0);
    out.tau23.define(amrex::convert(out.ba, IntVect(0, 1, 1)), out.dm, 1, 0);
    out.z_phys_nd.define(amrex::convert(out.ba, IntVect(1, 1, 1)), out.dm, 1, 0);
    out.wthv_seed.define(out.ba, out.dm, 1, 0);

    out.cons.setVal(0.0);
    out.xvel.setVal(0.0);
    out.yvel.setVal(0.0);
    out.zvel.setVal(0.0);
    out.hfx3.setVal(0.0);
    out.q1fx3.setVal(0.0);
    out.tau13.setVal(0.0);
    out.tau23.setVal(0.0);
    out.z_phys_nd.setVal(0.0);
    out.wthv_seed.setVal(0.0);

    // 1. Exact conservative MPI-safe average_down for cell-centered state and face velocities
    amrex::average_down(fine_cons, out.cons, 0, ncomp, ref_ratio);
    amrex::average_down_faces(fine_xvel, out.xvel, ref_ratio, out.crse_geom);
    amrex::average_down_faces(fine_yvel, out.yvel, ref_ratio, out.crse_geom);
    amrex::average_down_faces(fine_zvel, out.zvel, ref_ratio, out.crse_geom);

    // 2. Nodal vertical coordinates z_phys_nd (uniform or stretched)
    if (crse_z_phys_nd != nullptr) {
        out.z_phys_nd.ParallelCopy(*crse_z_phys_nd, 0, 0, 1);
    } else if (fine_z_phys_nd != nullptr) {
        // Reduce 1D horizontally-flat z_nd(k) from fine_z_phys_nd (supports stretched z on single-level runs)
        const int nz = crse_box.length(2);
        const int klo = crse_box.smallEnd(2);
        std::vector<double> z_sum(nz + 1, 0.0);
        std::vector<long long> z_cnt(nz + 1, 0);
        const Box fine_eval = amrex::refine(crse_box, ref_ratio);
        for (MFIter mfi(fine_cons, false); mfi.isValid(); ++mfi) {
            const Box bx = mfi.validbox() & fine_eval;
            if (bx.isEmpty()) { continue; }
            const auto zf = fine_z_phys_nd->const_array(mfi);
            const auto lo = amrex::lbound(bx);
            const auto hi = amrex::ubound(bx);
            // Copy small 1D average on host (or sample first cell per box if flat)
            Gpu::HostVector<double> h_zsum(nz + 1, 0.0);
            Gpu::DeviceVector<double> d_zsum(nz + 1, 0.0);
            double* d_zptr = d_zsum.data();
            const Box zbx = bx;
            const int khi_f = fine_eval.bigEnd(2);
            ParallelFor(zbx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                const int kk = k - klo;
                const double z_lo = 0.25 * (static_cast<double>(zf(i, j, k))
                                            + static_cast<double>(zf(i + 1, j, k))
                                            + static_cast<double>(zf(i, j + 1, k))
                                            + static_cast<double>(zf(i + 1, j + 1, k)));
                Gpu::Atomic::Add(&d_zptr[kk], z_lo);
                if (k == khi_f) {
                    const double z_hi = 0.25 * (static_cast<double>(zf(i, j, k + 1))
                                                + static_cast<double>(zf(i + 1, j, k + 1))
                                                + static_cast<double>(zf(i, j + 1, k + 1))
                                                + static_cast<double>(zf(i + 1, j + 1, k + 1)));
                    Gpu::Atomic::Add(&d_zptr[kk + 1], z_hi);
                }
            });
            Gpu::streamSynchronize();
            Gpu::copy(Gpu::deviceToHost, d_zsum.begin(), d_zsum.end(), h_zsum.begin());
            const long long xy_cnt = static_cast<long long>(hi.x - lo.x + 1) * static_cast<long long>(hi.y - lo.y + 1);
            for (int k = lo.z; k <= hi.z; ++k) {
                z_sum[k - klo] += h_zsum[k - klo];
                z_cnt[k - klo] += xy_cnt;
                if (k == khi_f) {
                    z_sum[nz] += h_zsum[nz];
                    z_cnt[nz] += xy_cnt;
                }
            }
        }
        ParallelAllReduce::Sum<double>(z_sum.data(), nz + 1, ParallelDescriptor::Communicator());
        ParallelAllReduce::Sum<long long>(z_cnt.data(), nz + 1, ParallelDescriptor::Communicator());
        std::vector<Real> z_prof(nz + 1, Real(0.0));
        for (int kk = 0; kk <= nz; ++kk) {
            z_prof[kk] = (z_cnt[kk] > 0) ? static_cast<Real>(z_sum[kk] / static_cast<double>(z_cnt[kk]))
                                         : (out.crse_geom.ProbLo(2) + kk * out.crse_geom.CellSize(2));
        }
        Gpu::DeviceVector<Real> d_zprof(nz + 1);
        Gpu::copy(Gpu::hostToDevice, z_prof.begin(), z_prof.end(), d_zprof.begin());
        const Real* zp = d_zprof.data();
        for (MFIter mfi(out.z_phys_nd, false); mfi.isValid(); ++mfi) {
            const Box& nbx_loc = mfi.validbox();
            auto zc = out.z_phys_nd.array(mfi);
            ParallelFor(nbx_loc, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                zc(i, j, k) = zp[k - klo];
            });
        }
        Gpu::streamSynchronize();
    } else {
        const Real z0 = out.crse_geom.ProbLo(2);
        const Real dz = out.crse_geom.CellSize(2);
        const int klo = crse_box.smallEnd(2);
        for (MFIter mfi(out.z_phys_nd, false); mfi.isValid(); ++mfi) {
            const Box& nbx_loc = mfi.validbox();
            auto zc = out.z_phys_nd.array(mfi);
            ParallelFor(nbx_loc, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                zc(i, j, k) = z0 + static_cast<Real>(k - klo) * dz;
            });
        }
    }

    // 3. Conservative horizontal average of lower-boundary (k = klo) surface fluxes/stresses
    const int nbx = crse_box.length(0);
    const int nby = crse_box.length(1);
    const int c_ilo = crse_box.smallEnd(0);
    const int c_jlo = crse_box.smallEnd(1);
    const int klo   = crse_box.smallEnd(2);
    const int rx = ref_ratio[0];
    const int ry = ref_ratio[1];
    const Box fine_eval = amrex::refine(crse_box, ref_ratio);
    const int f_ilo = fine_eval.smallEnd(0);
    const int f_jlo = fine_eval.smallEnd(1);
    const double inv_area = 1.0 / (static_cast<double>(rx) * static_cast<double>(ry));

    const size_t n2d = static_cast<size_t>(nbx) * static_cast<size_t>(nby);
    const size_t n2d_t13 = static_cast<size_t>(nbx + 1) * static_cast<size_t>(nby);
    const size_t n2d_t23 = static_cast<size_t>(nbx) * static_cast<size_t>(nby + 1);
    const int f_ihi = fine_eval.bigEnd(0);
    const int f_jhi = fine_eval.bigEnd(1);

    const bool has_hfx = (fine_hfx3 != nullptr);
    const bool has_qfx = (fine_q1fx3 != nullptr);
    const bool has_t13 = (fine_tau13 != nullptr);
    const bool has_t23 = (fine_tau23 != nullptr);

    if (has_hfx || has_qfx || has_t13 || has_t23) {
        Gpu::DeviceVector<double> d_sfc(2 * n2d, 0.0);
        Gpu::DeviceVector<double> d_t13(n2d_t13, 0.0);
        Gpu::DeviceVector<double> d_t23(n2d_t23, 0.0);
        double* sfc_ptr = d_sfc.data();
        double* t13_ptr = d_t13.data();
        double* t23_ptr = d_t23.data();

        for (MFIter mfi(fine_cons, false); mfi.isValid(); ++mfi) {
            const Box bx = mfi.validbox() & fine_eval;
            if (bx.isEmpty() || bx.smallEnd(2) > klo) { continue; }
            const Box slab = amrex::makeSlab(bx, 2, klo);
            const auto hfx = has_hfx ? fine_hfx3->const_array(mfi) : Array4<const Real>{};
            const auto qfx = has_qfx ? fine_q1fx3->const_array(mfi) : Array4<const Real>{};
            const auto t13 = has_t13 ? fine_tau13->const_array(mfi) : Array4<const Real>{};
            const auto t23 = has_t23 ? fine_tau23->const_array(mfi) : Array4<const Real>{};
            ParallelFor(slab, [=] AMREX_GPU_DEVICE (int i, int j, int) noexcept {
                const int bi = (i - f_ilo) / rx;
                const int bj = (j - f_jlo) / ry;
                const size_t idx = static_cast<size_t>(bi * nby + bj);
                if (has_hfx) { Gpu::Atomic::Add(&sfc_ptr[0 * n2d + idx], static_cast<double>(hfx(i, j, klo))); }
                if (has_qfx) { Gpu::Atomic::Add(&sfc_ptr[1 * n2d + idx], static_cast<double>(qfx(i, j, klo))); }
                // Coarsen staggered surface momentum stresses directly onto coarse faces
                // so every coarse column is invariant under out.ba box partitioning.
                if (has_t13) {
                    if ((i - f_ilo) % rx == 0) {
                        Gpu::Atomic::Add(&t13_ptr[static_cast<size_t>(bi * nby + bj)],
                                         static_cast<double>(t13(i, j, klo)));
                    }
                    if (i == f_ihi) {
                        Gpu::Atomic::Add(&t13_ptr[static_cast<size_t>(nbx * nby + bj)],
                                         static_cast<double>(t13(i + 1, j, klo)));
                    }
                }
                if (has_t23) {
                    if ((j - f_jlo) % ry == 0) {
                        Gpu::Atomic::Add(&t23_ptr[static_cast<size_t>(bi * (nby + 1) + bj)],
                                         static_cast<double>(t23(i, j, klo)));
                    }
                    if (j == f_jhi) {
                        Gpu::Atomic::Add(&t23_ptr[static_cast<size_t>(bi * (nby + 1) + nby)],
                                         static_cast<double>(t23(i, j + 1, klo)));
                    }
                }
            });
        }
        Gpu::streamSynchronize();
        std::vector<double> h_sfc(2 * n2d, 0.0);
        std::vector<double> h_t13(n2d_t13, 0.0);
        std::vector<double> h_t23(n2d_t23, 0.0);
        Gpu::copy(Gpu::deviceToHost, d_sfc.begin(), d_sfc.end(), h_sfc.begin());
        Gpu::copy(Gpu::deviceToHost, d_t13.begin(), d_t13.end(), h_t13.begin());
        Gpu::copy(Gpu::deviceToHost, d_t23.begin(), d_t23.end(), h_t23.begin());
        ParallelAllReduce::Sum<double>(h_sfc.data(), static_cast<int>(h_sfc.size()),
                                       ParallelDescriptor::Communicator());
        ParallelAllReduce::Sum<double>(h_t13.data(), static_cast<int>(h_t13.size()),
                                       ParallelDescriptor::Communicator());
        ParallelAllReduce::Sum<double>(h_t23.data(), static_cast<int>(h_t23.size()),
                                       ParallelDescriptor::Communicator());
        for (double& v : h_sfc) { v *= inv_area; }
        const double inv_ry = 1.0 / static_cast<double>(ry);
        const double inv_rx = 1.0 / static_cast<double>(rx);
        for (double& v : h_t13) { v *= inv_ry; }
        for (double& v : h_t23) { v *= inv_rx; }
        Gpu::copy(Gpu::hostToDevice, h_sfc.begin(), h_sfc.end(), d_sfc.begin());
        Gpu::copy(Gpu::hostToDevice, h_t13.begin(), h_t13.end(), d_t13.begin());
        Gpu::copy(Gpu::hostToDevice, h_t23.begin(), h_t23.end(), d_t23.begin());

        const double* sfc_cptr = d_sfc.data();
        const double* t13_cptr = d_t13.data();
        const double* t23_cptr = d_t23.data();
        for (MFIter mfi(out.cons, false); mfi.isValid(); ++mfi) {
            const Box slab = amrex::makeSlab(mfi.validbox(), 2, klo);
            const Box slab_t13 = amrex::convert(slab, IntVect(1, 0, 0));
            const Box slab_t23 = amrex::convert(slab, IntVect(0, 1, 0));
            auto hfx_c = out.hfx3.array(mfi);
            auto qfx_c = out.q1fx3.array(mfi);
            auto t13_c = out.tau13.array(mfi);
            auto t23_c = out.tau23.array(mfi);
            ParallelFor(slab, [=] AMREX_GPU_DEVICE (int i, int j, int) noexcept {
                const int bi = i - c_ilo;
                const int bj = j - c_jlo;
                const size_t idx = static_cast<size_t>(bi * nby + bj);
                hfx_c(i, j, klo) = static_cast<Real>(sfc_cptr[0 * n2d + idx]);
                qfx_c(i, j, klo) = static_cast<Real>(sfc_cptr[1 * n2d + idx]);
            });
            ParallelFor(slab_t13, [=] AMREX_GPU_DEVICE (int i, int j, int) noexcept {
                const int bi = i - c_ilo;
                const int bj = j - c_jlo;
                t13_c(i, j, klo) = static_cast<Real>(t13_cptr[static_cast<size_t>(bi * nby + bj)]);
            });
            ParallelFor(slab_t23, [=] AMREX_GPU_DEVICE (int i, int j, int) noexcept {
                const int bi = i - c_ilo;
                const int bj = j - c_jlo;
                t23_c(i, j, klo) = static_cast<Real>(t23_cptr[static_cast<size_t>(bi * (nby + 1) + bj)]);
            });
        }
        Gpu::streamSynchronize();
    }

    // 4. Optional LES sub-block TKE and total buoyancy-flux seeding for a priori SHOC
    if (les_block_stats != nullptr && les_block_stats->nbx == nbx && les_block_stats->nby == nby) {
        const int nz = crse_box.length(2);
        const auto& tke_vec  = les_block_stats->vars_zt.at("tke_tot");
        const auto& wthv_vec = les_block_stats->vars_zt.count("wpthvp_tot")
                             ? les_block_stats->vars_zt.at("wpthvp_tot")
                             : les_block_stats->vars_zt.at("wpthvp");
        Gpu::DeviceVector<double> d_tke(tke_vec.size()), d_wthv(wthv_vec.size());
        Gpu::copy(Gpu::hostToDevice, tke_vec.begin(), tke_vec.end(), d_tke.begin());
        Gpu::copy(Gpu::hostToDevice, wthv_vec.begin(), wthv_vec.end(), d_wthv.begin());
        const double* tke_p  = d_tke.data();
        const double* wthv_p = d_wthv.data();
        const double min_tke = kMinTke;
        for (MFIter mfi(out.cons, false); mfi.isValid(); ++mfi) {
            const Box& bx = mfi.validbox();
            auto c_arr = out.cons.array(mfi);
            auto w_arr = out.wthv_seed.array(mfi);
            ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                const int bi = i - c_ilo;
                const int bj = j - c_jlo;
                const int kk = k - klo;
                const size_t idx = static_cast<size_t>(bi * nby + bj) * static_cast<size_t>(nz)
                                 + static_cast<size_t>(kk);
                if (seed_tke_from_les && RhoKE_comp < ncomp) {
                    const double rho = static_cast<double>(c_arr(i, j, k, Rho_comp));
                    c_arr(i, j, k, RhoKE_comp) = static_cast<Real>(rho * amrex::max(tke_p[idx], min_tke));
                }
                w_arr(i, j, k) = static_cast<Real>(wthv_p[idx]);
            });
        }
        Gpu::streamSynchronize();
    }

    return out;
}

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
    bool include_tendencies,
    amrex::Real var_floor_in,
    bool nc_closure_applied)
{
    using namespace amrex;

    const int ilo = crse_box.smallEnd(0);
    const int jlo = crse_box.smallEnd(1);
    const int klo = crse_box.smallEnd(2);
    const int nbx = crse_box.length(0);
    const int nby = crse_box.length(1);
    const int nz  = crse_box.length(2);
    const size_t nblk = static_cast<size_t>(nbx) * static_cast<size_t>(nby);
    const size_t n3d  = nblk * static_cast<size_t>(nz);
    const double var_floor = static_cast<double>(var_floor_in);

    HocShocColumnData out;
    out.time_s = time_s;
    out.nbx = nbx;
    out.nby = nby;
    out.nz  = nz;
    out.crse_ilo = ilo;
    out.crse_jlo = jlo;
    out.ref_ratio_x = ref_ratio_x;
    out.ref_ratio_y = ref_ratio_y;
    out.margin_crse = margin_crse;
    out.include_tendencies = include_tendencies;

    out.zm.assign(nz + 1, 0.0);
    out.zt.assign(nz, 0.0);
    if (static_cast<int>(zlevels_stag.size()) >= nz + 1) {
        for (int k = 0; k <= nz; ++k) { out.zm[k] = static_cast<double>(zlevels_stag[k]); }
    } else {
        const double z0 = static_cast<double>(crse_geom.ProbLo(2));
        const double dz = static_cast<double>(crse_geom.CellSize(2));
        for (int k = 0; k <= nz; ++k) { out.zm[k] = z0 + static_cast<double>(k) * dz; }
    }
    for (int k = 0; k < nz; ++k) { out.zt[k] = 0.5 * (out.zm[k] + out.zm[k + 1]); }

    out.x_blk.assign(nbx, 0.0);
    out.y_blk.assign(nby, 0.0);
    for (int bi = 0; bi < nbx; ++bi) {
        out.x_blk[bi] = static_cast<double>(crse_geom.ProbLo(0))
                      + (static_cast<double>(ilo + bi) + 0.5) * static_cast<double>(crse_geom.CellSize(0));
    }
    for (int bj = 0; bj < nby; ++bj) {
        out.y_blk[bj] = static_cast<double>(crse_geom.ProbLo(1))
                      + (static_cast<double>(jlo + bj) + 0.5) * static_cast<double>(crse_geom.CellSize(1));
    }

    enum S3D : int {
        S_U = 0, S_V, S_W, S_THL, S_TH, S_THV, S_QT, S_QV, S_QC, S_QR, S_NC, S_NR, S_T, S_P, S_RHO, S_EXNER,
        S_TKE, S_WSEC, S_THLSEC, S_QWSEC, S_QWTHLSEC, S_WTHLSEC, S_WQWSEC, S_WQLSSEC, S_WTHVSEC,
        S_W3, S_CLDFRAC, S_QL, S_QL2, S_COND, S_EVAP, S_SHOC_NC, S_BRUNT, S_ISO, S_MIX, S_TK, S_TKH,
        S_SHEAR, S_BUOY, S_DISS,
        S_TH_TEND, S_QV_TEND, S_QC_TEND, S_NC_TEND, S_TKE_TEND, S_U_TEND, S_V_TEND,
        N_S3D
    };
    enum S2D : int { S2_PBLH = 0, S2_SENS, S2_LAT, S2_USTAR, N_S2D };

    Gpu::DeviceVector<double> d_3d(n3d * static_cast<size_t>(N_S3D), 0.0);
    Gpu::DeviceVector<double> d_2d(nblk * static_cast<size_t>(N_S2D), 0.0);
    double* p3 = d_3d.data();
    double* p2 = d_2d.data();

    const int qv_c = use_moisture ? mi.qv : -1;
    const int qc_c = use_moisture ? mi.qc : -1;
    const int qi_c = use_moisture ? mi.qi : -1;
    const int qr_c = use_moisture ? mi.qr : -1;
    const int nc_c = use_moisture ? mi.nc : -1;
    const int nr_c = use_moisture ? mi.nr : -1;
    const int ncomp = cons.nComp();
    const bool has_diag = shoc_driver.has_native_diagnostics();
    const bool has_sfc  = shoc_driver.has_consumed_surface_flux_diagnostics();
    const bool do_tends = include_tendencies && has_diag;

    for (MFIter mfi(cons, false); mfi.isValid(); ++mfi) {
        const Box bx = mfi.validbox() & crse_box;
        if (bx.isEmpty()) { continue; }
        const auto c_arr = cons.const_array(mfi);
        const auto u_arr = xvel.const_array(mfi);
        const auto v_arr = yvel.const_array(mfi);
        const auto w_arr = zvel.const_array(mfi);

        // Pass A: coarse column mean state + TKE
        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            const int bi = i - ilo;
            const int bj = j - jlo;
            const int kk = k - klo;
            const size_t base = (static_cast<size_t>(bi * nby + bj) * static_cast<size_t>(nz)
                                 + static_cast<size_t>(kk)) * static_cast<size_t>(N_S3D);
            const double rho = static_cast<double>(c_arr(i, j, k, Rho_comp));
            const double inv_rho = 1.0 / std::max(rho, 1.0e-12);
            const double th = static_cast<double>(c_arr(i, j, k, RhoTheta_comp)) * inv_rho;
            const double uc = 0.5 * (static_cast<double>(u_arr(i, j, k)) + static_cast<double>(u_arr(i + 1, j, k)));
            const double vc = 0.5 * (static_cast<double>(v_arr(i, j, k)) + static_cast<double>(v_arr(i, j + 1, k)));
            const double wc = 0.5 * (static_cast<double>(w_arr(i, j, k)) + static_cast<double>(w_arr(i, j, k + 1)));
            const double qv = (qv_c >= 0 && qv_c < ncomp) ? static_cast<double>(c_arr(i, j, k, qv_c)) * inv_rho : 0.0;
            const double qc = (qc_c >= 0 && qc_c < ncomp) ? static_cast<double>(c_arr(i, j, k, qc_c)) * inv_rho : 0.0;
            const double qi = (qi_c >= 0 && qi_c < ncomp) ? static_cast<double>(c_arr(i, j, k, qi_c)) * inv_rho : 0.0;
            const double qr = (qr_c >= 0 && qr_c < ncomp) ? static_cast<double>(c_arr(i, j, k, qr_c)) * inv_rho : 0.0;
            const double nc = (nc_c >= 0 && nc_c < ncomp) ? static_cast<double>(c_arr(i, j, k, nc_c)) * inv_rho : 0.0;
            const double nr = (nr_c >= 0 && nr_c < ncomp) ? static_cast<double>(c_arr(i, j, k, nr_c)) * inv_rho : 0.0;
            const double p  = use_moisture
                ? static_cast<double>(getPgivenRTh(c_arr(i, j, k, RhoTheta_comp), static_cast<Real>(qv)))
                : static_cast<double>(getPgivenRTh(c_arr(i, j, k, RhoTheta_comp)));
            const double exner = std::pow(std::max(p, 1.0) / static_cast<double>(p_0), static_cast<double>(RdoCp));
            const double T_abs = th * exner;
            const double latent = static_cast<double>(L_v) * std::max(qc, 0.0) + kLatentSubl * std::max(qi, 0.0);
            const double thl = th - latent / (static_cast<double>(Cp_d) * std::max(exner, 1.0e-12));
            const double thv = th * (1.0 + static_cast<double>(epsv) * qv - std::max(qc, 0.0) - std::max(qr, 0.0) - std::max(qi, 0.0));
            const double tke = (RhoKE_comp < ncomp) ? static_cast<double>(c_arr(i, j, k, RhoKE_comp)) * inv_rho : 0.0;

            p3[base + S_U]     = uc;
            p3[base + S_V]     = vc;
            p3[base + S_W]     = wc;
            p3[base + S_THL]   = thl;
            p3[base + S_TH]    = th;
            p3[base + S_THV]   = thv;
            p3[base + S_QT]    = qv + qc + qi;
            p3[base + S_QV]    = qv;
            p3[base + S_QC]    = qc;
            p3[base + S_QR]    = qr;
            p3[base + S_NC]    = nc;
            p3[base + S_NR]    = nr;
            p3[base + S_T]     = T_abs;
            p3[base + S_P]     = p;
            p3[base + S_RHO]   = rho;
            p3[base + S_EXNER] = exner;
            p3[base + S_TKE]   = tke;
        });

        if (has_diag) {
            // Pass B: SHOC 2nd/3rd moments + PDF (split launches to stay well under CUDA arg limits)
            const auto w_sec     = shoc_driver.w_sec_diagnostics().const_array(mfi);
            const auto thl_sec   = shoc_driver.thl_sec_diagnostics().const_array(mfi);
            const auto qw_sec    = shoc_driver.qw_sec_diagnostics().const_array(mfi);
            const auto qwthl_sec = shoc_driver.qwthl_sec_diagnostics().const_array(mfi);
            const auto wthl_sec  = shoc_driver.wthl_sec_diagnostics().const_array(mfi);
            const auto wqw_sec   = shoc_driver.wqw_sec_diagnostics().const_array(mfi);
            const auto wqls_sec  = shoc_driver.wqls_sec_diagnostics().const_array(mfi);
            const auto wthv_sec  = shoc_driver.wthv_sec_diagnostics().const_array(mfi);
            const auto w3        = shoc_driver.w3_diagnostics().const_array(mfi);
            const auto cldfrac   = shoc_driver.shoc_cldfrac_diagnostics().const_array(mfi);
            const auto ql        = shoc_driver.shoc_ql_diagnostics().const_array(mfi);
            const auto ql2       = shoc_driver.shoc_ql2_diagnostics().const_array(mfi);
            const auto cond      = shoc_driver.shoc_cond_diagnostics().const_array(mfi);
            const auto evap      = shoc_driver.shoc_evap_diagnostics().const_array(mfi);
            const auto shoc_nc_a = shoc_driver.shoc_nc_diagnostics().const_array(mfi);
            const bool has_shoc_tke = shoc_driver.shoc_tke_diagnostics().isDefined();
            const auto shoc_tke_a = has_shoc_tke ? shoc_driver.shoc_tke_diagnostics().const_array(mfi)
                                                 : Array4<const Real>{};

            ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                const size_t base = (static_cast<size_t>((i - ilo) * nby + (j - jlo)) * static_cast<size_t>(nz)
                                     + static_cast<size_t>(k - klo)) * static_cast<size_t>(N_S3D);
                p3[base + S_WSEC]     = static_cast<double>(w_sec(i, j, k));
                p3[base + S_THLSEC]   = static_cast<double>(thl_sec(i, j, k));
                p3[base + S_QWSEC]    = static_cast<double>(qw_sec(i, j, k));
                p3[base + S_QWTHLSEC] = static_cast<double>(qwthl_sec(i, j, k));
                p3[base + S_WTHLSEC]  = static_cast<double>(wthl_sec(i, j, k));
                p3[base + S_WQWSEC]   = static_cast<double>(wqw_sec(i, j, k));
                p3[base + S_WQLSSEC]  = static_cast<double>(wqls_sec(i, j, k));
                p3[base + S_WTHVSEC]  = static_cast<double>(wthv_sec(i, j, k));
                p3[base + S_W3]       = static_cast<double>(w3(i, j, k));
                p3[base + S_CLDFRAC]  = static_cast<double>(cldfrac(i, j, k));
                p3[base + S_QL]       = static_cast<double>(ql(i, j, k));
                p3[base + S_QL2]      = static_cast<double>(ql2(i, j, k));
                p3[base + S_COND]     = static_cast<double>(cond(i, j, k));
                p3[base + S_EVAP]     = static_cast<double>(evap(i, j, k));
                p3[base + S_SHOC_NC]  = static_cast<double>(shoc_nc_a(i, j, k));
                if (has_shoc_tke) {
                    p3[base + S_TKE] = static_cast<double>(shoc_tke_a(i, j, k));
                }
            });

            // Pass C: SHOC structure, diffusivities, TKE budgets & optional tendencies
            const auto brunt  = shoc_driver.brunt_diagnostics().const_array(mfi);
            const auto iso    = shoc_driver.isotropy_diagnostics().const_array(mfi);
            const auto ed     = shoc_driver.native_diagnostics().const_array(mfi);
            const auto sp     = shoc_driver.shear_prod_diagnostics().const_array(mfi);
            const auto bp     = shoc_driver.buoy_prod_diagnostics().const_array(mfi);
            const auto ds     = shoc_driver.diss_tke_diagnostics().const_array(mfi);
            const auto th_t   = do_tends ? shoc_driver.theta_tend_diagnostics().const_array(mfi) : Array4<const Real>{};
            const auto qv_t   = do_tends ? shoc_driver.qv_tend_diagnostics().const_array(mfi)    : Array4<const Real>{};
            const auto qc_t   = do_tends ? shoc_driver.qc_tend_diagnostics().const_array(mfi)    : Array4<const Real>{};
            const auto nc_t   = do_tends ? shoc_driver.nc_tend_diagnostics().const_array(mfi)    : Array4<const Real>{};
            const auto tke_t  = do_tends ? shoc_driver.tke_tend_diagnostics().const_array(mfi)   : Array4<const Real>{};
            const auto u_t    = do_tends ? shoc_driver.u_tend_diagnostics().const_array(mfi)     : Array4<const Real>{};
            const auto v_t    = do_tends ? shoc_driver.v_tend_diagnostics().const_array(mfi)     : Array4<const Real>{};

            ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                const size_t base = (static_cast<size_t>((i - ilo) * nby + (j - jlo)) * static_cast<size_t>(nz)
                                     + static_cast<size_t>(k - klo)) * static_cast<size_t>(N_S3D);
                const double inv_rho = 1.0 / std::max(static_cast<double>(c_arr(i, j, k, Rho_comp)), 1.0e-12);
                p3[base + S_BRUNT] = static_cast<double>(brunt(i, j, k));
                p3[base + S_ISO]   = static_cast<double>(iso(i, j, k));
                p3[base + S_MIX]   = static_cast<double>(ed(i, j, k, EddyDiff::Turb_lengthscale));
                p3[base + S_TK]    = static_cast<double>(ed(i, j, k, EddyDiff::Mom_v)) * inv_rho;
                p3[base + S_TKH]   = static_cast<double>(ed(i, j, k, EddyDiff::Theta_v)) * inv_rho;
                p3[base + S_SHEAR] = static_cast<double>(sp(i, j, k));
                p3[base + S_BUOY]  = static_cast<double>(bp(i, j, k));
                p3[base + S_DISS]  = static_cast<double>(ds(i, j, k));
                if (do_tends) {
                    p3[base + S_TH_TEND]  = static_cast<double>(th_t(i, j, k));
                    p3[base + S_QV_TEND]  = static_cast<double>(qv_t(i, j, k));
                    p3[base + S_QC_TEND]  = static_cast<double>(qc_t(i, j, k));
                    p3[base + S_NC_TEND]  = static_cast<double>(nc_t(i, j, k));
                    p3[base + S_TKE_TEND] = static_cast<double>(tke_t(i, j, k));
                    p3[base + S_U_TEND]   = static_cast<double>(u_t(i, j, k));
                    p3[base + S_V_TEND]   = static_cast<double>(v_t(i, j, k));
                }
            });

            if (bx.smallEnd(2) <= klo) {
                const Box slab = amrex::makeSlab(bx, 2, klo);
                const auto pblh_a = shoc_driver.pblh_diagnostics().const_array(mfi);
                const auto sens_a = has_sfc ? shoc_driver.consumed_sens_flux_diagnostics().const_array(mfi) : Array4<const Real>{};
                const auto lat_a  = has_sfc ? shoc_driver.consumed_laten_flux_diagnostics().const_array(mfi) : Array4<const Real>{};
                const auto ust_a  = has_sfc ? shoc_driver.shoc_ustar_diagnostics().const_array(mfi) : Array4<const Real>{};
                ParallelFor(slab, [=] AMREX_GPU_DEVICE (int i, int j, int) noexcept {
                    const size_t b2 = static_cast<size_t>((i - ilo) * nby + (j - jlo)) * static_cast<size_t>(N_S2D);
                    const double inv_rho0 = 1.0 / std::max(static_cast<double>(c_arr(i, j, klo, Rho_comp)), 1.0e-12);
                    p2[b2 + S2_PBLH]  = static_cast<double>(pblh_a(i, j, klo));
                    p2[b2 + S2_SENS]  = has_sfc ? static_cast<double>(sens_a(i, j, klo)) * inv_rho0 : 0.0;
                    p2[b2 + S2_LAT]   = has_sfc ? static_cast<double>(lat_a(i, j, klo)) * inv_rho0  : 0.0;
                    p2[b2 + S2_USTAR] = has_sfc ? static_cast<double>(ust_a(i, j, klo)) : 0.0;
                });
            }
        }
    }

    Gpu::streamSynchronize();

    std::vector<double> h_3d(n3d * static_cast<size_t>(N_S3D), 0.0);
    std::vector<double> h_2d(nblk * static_cast<size_t>(N_S2D), 0.0);
    Gpu::copy(Gpu::deviceToHost, d_3d.begin(), d_3d.end(), h_3d.begin());
    Gpu::copy(Gpu::deviceToHost, d_2d.begin(), d_2d.end(), h_2d.begin());
    ParallelAllReduce::Sum<double>(h_3d.data(), static_cast<int>(h_3d.size()),
                                   ParallelDescriptor::Communicator());
    ParallelAllReduce::Sum<double>(h_2d.data(), static_cast<int>(h_2d.size()),
                                   ParallelDescriptor::Communicator());

    const auto alloc_zt = [&](const std::string& name) -> std::vector<double>& {
        auto& v = out.vars_zt[name];
        v.assign(n3d, 0.0);
        return v;
    };
    const auto alloc_2d = [&](const std::string& name) -> std::vector<double>& {
        auto& v = out.vars_2d[name];
        v.assign(nblk, 0.0);
        return v;
    };

    auto& v_u = alloc_zt("u_mean");         auto& v_v = alloc_zt("v_mean");
    auto& v_w = alloc_zt("w_mean_zt");      auto& v_thl = alloc_zt("thetal_mean");
    auto& v_th = alloc_zt("theta_mean");    auto& v_thv = alloc_zt("thetav_mean");
    auto& v_qt = alloc_zt("qt_mean");       auto& v_qv = alloc_zt("qv_mean");
    auto& v_qc = alloc_zt("qc_mean");       auto& v_qr = alloc_zt("qr_mean");
    auto& v_nc = alloc_zt("nc_mean");       auto& v_nc_ic = alloc_zt("nc_incloud");
    auto& v_nr = alloc_zt("nr_mean");
    auto& v_T = alloc_zt("T_mean");
    auto& v_p = alloc_zt("p_mean");         auto& v_rho = alloc_zt("rho_mean");
    auto& v_ex = alloc_zt("exner_mean");    auto& v_tke = alloc_zt("tke");
    auto& v_wsec = alloc_zt("w_sec");       auto& v_thlsec = alloc_zt("thl_sec");
    auto& v_qwsec = alloc_zt("qw_sec");     auto& v_qwthl = alloc_zt("qwthl_sec");
    auto& v_wthl = alloc_zt("wthl_sec");    auto& v_wqw = alloc_zt("wqw_sec");
    auto& v_wqls = alloc_zt("wqls_sec");    auto& v_wthv = alloc_zt("wthv_sec");
    auto& v_w3 = alloc_zt("w3");            auto& v_skw = alloc_zt("Skw_shoc");
    auto& v_cf = alloc_zt("shoc_cldfrac");  auto& v_ql = alloc_zt("shoc_ql");
    auto& v_ql2 = alloc_zt("shoc_ql2");     auto& v_cond = alloc_zt("shoc_cond");
    auto& v_evap = alloc_zt("shoc_evap");
    auto& v_br = alloc_zt("brunt");         auto& v_iso = alloc_zt("isotropy");
    auto& v_mix = alloc_zt("shoc_mix");     auto& v_tk = alloc_zt("tk");
    auto& v_tkh = alloc_zt("tkh");          auto& v_sp = alloc_zt("shear_prod");
    auto& v_bp = alloc_zt("buoy_prod");     auto& v_ds = alloc_zt("diss_tke");

    std::vector<double>* v_tht = nullptr, *v_qvt = nullptr, *v_qct = nullptr, *v_nct = nullptr;
    std::vector<double>* v_tket = nullptr, *v_ut = nullptr, *v_vt = nullptr;
    if (include_tendencies) {
        v_tht  = &alloc_zt("theta_tend");
        v_qvt  = &alloc_zt("qv_tend");
        v_qct  = &alloc_zt("qc_tend");
        v_nct  = &alloc_zt("nc_tend");
        v_tket = &alloc_zt("tke_tend");
        v_ut   = &alloc_zt("u_tend");
        v_vt   = &alloc_zt("v_tend");
    }

    auto& v_pblh  = alloc_2d("pblh");
    auto& v_lwp   = alloc_2d("lwp");
    auto& v_ccmax = alloc_2d("shoc_cloud_cover_max");
    auto& v_ccrnd = alloc_2d("shoc_cloud_cover_random");
    auto& v_sens  = alloc_2d("surf_sens_flux");
    auto& v_lat   = alloc_2d("surf_lat_flux");
    auto& v_ustar = alloc_2d("ustar");

    for (size_t b = 0; b < nblk; ++b) {
        double col_lwp = 0.0;
        double col_cf_max = 0.0;
        double col_clear_prod = 1.0;
        for (int k = 0; k < nz; ++k) {
            const size_t idx = b * static_cast<size_t>(nz) + static_cast<size_t>(k);
            const size_t base = idx * static_cast<size_t>(N_S3D);
            v_u[idx]      = h_3d[base + S_U];
            v_v[idx]      = h_3d[base + S_V];
            v_w[idx]      = h_3d[base + S_W];
            v_thl[idx]    = h_3d[base + S_THL];
            v_th[idx]     = h_3d[base + S_TH];
            v_thv[idx]    = h_3d[base + S_THV];
            v_qt[idx]     = h_3d[base + S_QT];
            v_qv[idx]     = h_3d[base + S_QV];
            v_qc[idx]     = h_3d[base + S_QC];
            v_qr[idx]     = h_3d[base + S_QR];
            v_nc[idx]     = h_3d[base + S_NC];
            v_nr[idx]     = h_3d[base + S_NR];
            v_T[idx]      = h_3d[base + S_T];
            v_p[idx]      = h_3d[base + S_P];
            v_rho[idx]    = h_3d[base + S_RHO];
            v_ex[idx]     = h_3d[base + S_EXNER];
            v_tke[idx]    = h_3d[base + S_TKE];
            v_wsec[idx]   = h_3d[base + S_WSEC];
            v_thlsec[idx] = h_3d[base + S_THLSEC];
            v_qwsec[idx]  = h_3d[base + S_QWSEC];
            v_qwthl[idx]  = h_3d[base + S_QWTHLSEC];
            v_wthl[idx]   = h_3d[base + S_WTHLSEC];
            v_wqw[idx]    = h_3d[base + S_WQWSEC];
            v_wqls[idx]   = h_3d[base + S_WQLSSEC];
            v_wthv[idx]   = h_3d[base + S_WTHVSEC];
            v_w3[idx]     = h_3d[base + S_W3];
            v_skw[idx]    = safe_skew(v_w3[idx], v_wsec[idx], var_floor);
            v_cf[idx]     = h_3d[base + S_CLDFRAC];
            v_ql[idx]     = h_3d[base + S_QL];
            v_ql2[idx]    = h_3d[base + S_QL2];
            v_cond[idx]   = h_3d[base + S_COND];
            v_evap[idx]   = h_3d[base + S_EVAP];
            v_br[idx]     = h_3d[base + S_BRUNT];
            v_iso[idx]    = h_3d[base + S_ISO];
            v_mix[idx]    = h_3d[base + S_MIX];
            v_tk[idx]     = h_3d[base + S_TK];
            v_tkh[idx]    = h_3d[base + S_TKH];
            v_sp[idx]     = h_3d[base + S_SHEAR];
            v_bp[idx]     = h_3d[base + S_BUOY];
            v_ds[idx]     = h_3d[base + S_DISS];
            if (include_tendencies) {
                (*v_tht)[idx]  = h_3d[base + S_TH_TEND];
                (*v_qvt)[idx]  = h_3d[base + S_QV_TEND];
                (*v_qct)[idx]  = h_3d[base + S_QC_TEND];
                (*v_nct)[idx]  = h_3d[base + S_NC_TEND];
                (*v_tket)[idx] = h_3d[base + S_TKE_TEND];
                (*v_ut)[idx]   = h_3d[base + S_U_TEND];
                (*v_vt)[idx]   = h_3d[base + S_V_TEND];
            }
            const double dz_k = out.zm[k + 1] - out.zm[k];
            col_lwp += v_rho[idx] * std::max(v_ql[idx], 0.0) * dz_k;
            const double cf_k = std::max(0.0, std::min(1.0, v_cf[idx]));
            col_cf_max = std::max(col_cf_max, cf_k);
            col_clear_prod *= (1.0 - cf_k);
            // Same-stage SHOC ratio: use SHOC's own post-step shoc_nc, shoc_ql, and shoc_cldfrac
            // so neither a priori evaluation (unmutated input cons) nor two-way nested L0
            // (averaged-down L1 LES cons) mixes states across stages. When no cloud-number
            // closure was applied at this stage (e.g., /shoc_apriori under P3_Warm), report NaN
            // rather than dividing pre-closure diffused LES nc by post-PDF shoc_cldfrac.
            if (nc_closure_applied) {
                const double nc_stage = has_diag ? h_3d[base + S_SHOC_NC] : v_nc[idx];
                v_nc_ic[idx] = (v_ql[idx] >= 1.0e-14 && cf_k >= 1.0e-4) ? (nc_stage / cf_k) : 0.0;
            } else {
                v_nc_ic[idx] = std::numeric_limits<double>::quiet_NaN();
            }
        }
        const size_t b2 = b * static_cast<size_t>(N_S2D);
        v_pblh[b]  = h_2d[b2 + S2_PBLH];
        v_lwp[b]   = col_lwp;
        v_ccmax[b] = col_cf_max;
        v_ccrnd[b] = 1.0 - col_clear_prod;
        v_sens[b]  = h_2d[b2 + S2_SENS];
        v_lat[b]   = h_2d[b2 + S2_LAT];
        v_ustar[b] = h_2d[b2 + S2_USTAR];
    }

    return out;
}

#ifdef ERF_USE_NETCDF
namespace {

// HDF5's H5T__init_native_float_types probes IEEE-754 special bit patterns on first
// NetCDF4 library initialization, which raises FE_INVALID under amrex.fpe_trap_invalid=1.
struct ScopedHoldFPE {
    std::fenv_t env{};
    bool active = false;
    ScopedHoldFPE () { active = (std::feholdexcept(&env) == 0); }
    ~ScopedHoldFPE () { if (active) { std::fesetenv(&env); } }
    ScopedHoldFPE (const ScopedHoldFPE&) = delete;
    ScopedHoldFPE& operator= (const ScopedHoldFPE&) = delete;
};

void define_shoc_group_vars (
    int grp_id,
    int dim_time,
    int dim_zt,
    const HocShocColumnData& shoc)
{
    int dim_bx = -1, dim_by = -1;
    nc_check(nc_def_dim(grp_id, "bx", static_cast<size_t>(shoc.nbx), &dim_bx), "shoc def_dim bx");
    nc_check(nc_def_dim(grp_id, "by", static_cast<size_t>(shoc.nby), &dim_by), "shoc def_dim by");

    int v_xb = -1, v_yb = -1;
    nc_check(nc_def_var(grp_id, "x_blk", NC_DOUBLE, 1, &dim_bx, &v_xb), "shoc def_var x_blk");
    nc_check(nc_put_att_text(grp_id, v_xb, "units", 1, "m"), "shoc x_blk units");
    nc_check(nc_def_var(grp_id, "y_blk", NC_DOUBLE, 1, &dim_by, &v_yb), "shoc def_var y_blk");
    nc_check(nc_put_att_text(grp_id, v_yb, "units", 1, "m"), "shoc y_blk units");

    const auto put_iatt = [&](const char* k, int v) {
        nc_check(nc_put_att_int(grp_id, NC_GLOBAL, k, NC_INT, 1, &v), std::string("shoc att ") + k);
    };
    put_iatt("crse_ilo", shoc.crse_ilo);
    put_iatt("crse_jlo", shoc.crse_jlo);
    put_iatt("ref_ratio_x", shoc.ref_ratio_x);
    put_iatt("ref_ratio_y", shoc.ref_ratio_y);
    put_iatt("margin_crse", shoc.margin_crse);
    if (shoc.les_level >= 0) {
        put_iatt("les_level", shoc.les_level);
    }
    if (shoc.dx_eff_m > 0.0) {
        const double v = shoc.dx_eff_m;
        nc_check(nc_put_att_double(grp_id, NC_GLOBAL, "dx_eff_m", NC_DOUBLE, 1, &v), "shoc att dx_eff_m");
    }
    if (shoc.dy_eff_m > 0.0) {
        const double v = shoc.dy_eff_m;
        nc_check(nc_put_att_double(grp_id, NC_GLOBAL, "dy_eff_m", NC_DOUBLE, 1, &v), "shoc att dy_eff_m");
    }

    std::map<std::string, const HocShocVarMeta*> meta_map;
    for (const auto& m : shoc_column_catalog()) { meta_map[m.name] = &m; }
    auto put_meta = [&](int vid, const std::string& name) {
        auto it = meta_map.find(name);
        if (it == meta_map.end()) { return; }
        const HocShocVarMeta& m = *it->second;
        nc_check(nc_put_att_text(grp_id, vid, "units", m.units.size(), m.units.c_str()), "shoc units");
        nc_check(nc_put_att_text(grp_id, vid, "long_name", m.long_name.size(), m.long_name.c_str()), "shoc long_name");
        nc_check(nc_put_att_text(grp_id, vid, "native_grid", m.native_grid.size(), m.native_grid.c_str()), "shoc native_grid");
        if (!m.les_counterpart.empty()) {
            nc_check(nc_put_att_text(grp_id, vid, "les_counterpart", m.les_counterpart.size(), m.les_counterpart.c_str()), "shoc counterpart");
        }
    };

    for (const auto& kv : shoc.vars_zt) {
        int vid = -1;
        int dims[4] = {dim_time, dim_bx, dim_by, dim_zt};
        nc_check(nc_def_var(grp_id, kv.first.c_str(), NC_DOUBLE, 4, dims, &vid), "shoc def_var zt " + kv.first);
        put_meta(vid, kv.first);
    }
    for (const auto& kv : shoc.vars_2d) {
        int vid = -1;
        int dims[3] = {dim_time, dim_bx, dim_by};
        nc_check(nc_def_var(grp_id, kv.first.c_str(), NC_DOUBLE, 3, dims, &vid), "shoc def_var 2d " + kv.first);
        put_meta(vid, kv.first);
    }
}

void write_shoc_group_record (
    int grp_id,
    size_t rec_idx,
    const HocShocColumnData& shoc)
{
    for (const auto& kv : shoc.vars_zt) {
        int vid = -1;
        nc_check(nc_inq_varid(grp_id, kv.first.c_str(), &vid), "shoc inq " + kv.first);
        size_t st[4] = {rec_idx, 0, 0, 0};
        size_t ct[4] = {1, static_cast<size_t>(shoc.nbx), static_cast<size_t>(shoc.nby),
                        static_cast<size_t>(shoc.nz)};
        nc_check(nc_put_vara_double(grp_id, vid, st, ct, kv.second.data()), "shoc put zt " + kv.first);
    }
    for (const auto& kv : shoc.vars_2d) {
        int vid = -1;
        nc_check(nc_inq_varid(grp_id, kv.first.c_str(), &vid), "shoc inq 2d " + kv.first);
        size_t st[3] = {rec_idx, 0, 0};
        size_t ct[3] = {1, static_cast<size_t>(shoc.nbx), static_cast<size_t>(shoc.nby)};
        nc_check(nc_put_vara_double(grp_id, vid, st, ct, kv.second.data()), "shoc put 2d " + kv.first);
    }
}

void copy_shoc_group_prefix (
    int src_gid,
    int dst_gid,
    size_t n_keep,
    const HocShocColumnData& tmpl)
{
    if (n_keep == 0) { return; }
    const size_t nbx = static_cast<size_t>(tmpl.nbx);
    const size_t nby = static_cast<size_t>(tmpl.nby);
    const size_t nz  = static_cast<size_t>(tmpl.nz);
    for (const auto& kv : tmpl.vars_zt) {
        int sv = -1, dv = -1;
        nc_check(nc_inq_varid(src_gid, kv.first.c_str(), &sv), "shoc copy src " + kv.first);
        nc_check(nc_inq_varid(dst_gid, kv.first.c_str(), &dv), "shoc copy dst " + kv.first);
        std::vector<double> buf(n_keep * nbx * nby * nz);
        size_t st[4] = {0, 0, 0, 0}, ct[4] = {n_keep, nbx, nby, nz};
        nc_check(nc_get_vara_double(src_gid, sv, st, ct, buf.data()), "shoc copy get " + kv.first);
        nc_check(nc_put_vara_double(dst_gid, dv, st, ct, buf.data()), "shoc copy put " + kv.first);
    }
    for (const auto& kv : tmpl.vars_2d) {
        int sv = -1, dv = -1;
        nc_check(nc_inq_varid(src_gid, kv.first.c_str(), &sv), "shoc copy src 2d " + kv.first);
        nc_check(nc_inq_varid(dst_gid, kv.first.c_str(), &dv), "shoc copy dst 2d " + kv.first);
        std::vector<double> buf(n_keep * nbx * nby);
        size_t st[3] = {0, 0, 0}, ct[3] = {n_keep, nbx, nby};
        nc_check(nc_get_vara_double(src_gid, sv, st, ct, buf.data()), "shoc copy get 2d " + kv.first);
        nc_check(nc_put_vara_double(dst_gid, dv, st, ct, buf.data()), "shoc copy put 2d " + kv.first);
    }
}

void copy_hoc_group_prefix (
    int src_gid,
    int dst_gid,
    size_t n_keep,
    bool is_coarse,
    const HocSnapshotData& tmpl)
{
    if (n_keep == 0) { return; }
    const size_t nbx = static_cast<size_t>(tmpl.nbx);
    const size_t nby = static_cast<size_t>(tmpl.nby);
    const size_t nz  = static_cast<size_t>(tmpl.nz);

    for (const auto& kv : tmpl.vars_zt) {
        int sv = -1, dv = -1;
        nc_check(nc_inq_varid(src_gid, kv.first.c_str(), &sv), "copy inq src " + kv.first);
        nc_check(nc_inq_varid(dst_gid, kv.first.c_str(), &dv), "copy inq dst " + kv.first);
        if (!is_coarse) {
            std::vector<double> buf(n_keep * nz);
            size_t st[2] = {0, 0}, ct[2] = {n_keep, nz};
            nc_check(nc_get_vara_double(src_gid, sv, st, ct, buf.data()), "copy get " + kv.first);
            nc_check(nc_put_vara_double(dst_gid, dv, st, ct, buf.data()), "copy put " + kv.first);
        } else {
            std::vector<double> buf(n_keep * nbx * nby * nz);
            size_t st[4] = {0, 0, 0, 0}, ct[4] = {n_keep, nbx, nby, nz};
            nc_check(nc_get_vara_double(src_gid, sv, st, ct, buf.data()), "copy get " + kv.first);
            nc_check(nc_put_vara_double(dst_gid, dv, st, ct, buf.data()), "copy put " + kv.first);
        }
    }
    for (const auto& kv : tmpl.vars_zm) {
        int sv = -1, dv = -1;
        nc_check(nc_inq_varid(src_gid, kv.first.c_str(), &sv), "copy inq src " + kv.first);
        nc_check(nc_inq_varid(dst_gid, kv.first.c_str(), &dv), "copy inq dst " + kv.first);
        if (!is_coarse) {
            std::vector<double> buf(n_keep * (nz + 1));
            size_t st[2] = {0, 0}, ct[2] = {n_keep, nz + 1};
            nc_check(nc_get_vara_double(src_gid, sv, st, ct, buf.data()), "copy get " + kv.first);
            nc_check(nc_put_vara_double(dst_gid, dv, st, ct, buf.data()), "copy put " + kv.first);
        } else {
            std::vector<double> buf(n_keep * nbx * nby * (nz + 1));
            size_t st[4] = {0, 0, 0, 0}, ct[4] = {n_keep, nbx, nby, nz + 1};
            nc_check(nc_get_vara_double(src_gid, sv, st, ct, buf.data()), "copy get " + kv.first);
            nc_check(nc_put_vara_double(dst_gid, dv, st, ct, buf.data()), "copy put " + kv.first);
        }
    }
    if (!is_coarse) {
        for (const auto& kv : tmpl.scalars) {
            int sv = -1, dv = -1;
            nc_check(nc_inq_varid(src_gid, kv.first.c_str(), &sv), "copy inq src " + kv.first);
            nc_check(nc_inq_varid(dst_gid, kv.first.c_str(), &dv), "copy inq dst " + kv.first);
            std::vector<double> buf(n_keep);
            size_t st[1] = {0}, ct[1] = {n_keep};
            nc_check(nc_get_vara_double(src_gid, sv, st, ct, buf.data()), "copy get " + kv.first);
            nc_check(nc_put_vara_double(dst_gid, dv, st, ct, buf.data()), "copy put " + kv.first);
        }
    }
}

void create_hoc_netcdf_schema (
    const std::string& filename,
    const HocSnapshotData& domain_res,
    const std::vector<std::pair<std::string, HocSnapshotData>>& coarse_res,
    const std::vector<std::pair<std::string, HocShocColumnData>>& shoc_groups,
    const HocSnapshotData* crse_resolved,
    const std::string& crse_resolved_group,
    const std::map<std::string, std::string>& global_attrs,
    int& ncid_out)
{
    nc_check(nc_create(filename.c_str(), NC_CLOBBER | NC_NETCDF4, &ncid_out), "nc_create " + filename);
    const std::string conv = "CF-1.8";
    const std::string title = "ERF Online CLUBB/SHOC Higher-Order Closure Diagnostics";
    nc_check(nc_put_att_text(ncid_out, NC_GLOBAL, "Conventions", conv.size(), conv.c_str()), "att Conventions");
    nc_check(nc_put_att_text(ncid_out, NC_GLOBAL, "title", title.size(), title.c_str()), "att title");
    for (const auto& kv : global_attrs) {
        nc_check(nc_put_att_text(ncid_out, NC_GLOBAL, kv.first.c_str(), kv.second.size(), kv.second.c_str()),
                 "global att " + kv.first);
    }

    int dim_time = -1, dim_zt = -1, dim_zm = -1;
    nc_check(nc_def_dim(ncid_out, "time", NC_UNLIMITED, &dim_time), "def_dim time");
    nc_check(nc_def_dim(ncid_out, "zt", static_cast<size_t>(domain_res.nz), &dim_zt), "def_dim zt");
    nc_check(nc_def_dim(ncid_out, "zm", static_cast<size_t>(domain_res.nz + 1), &dim_zm), "def_dim zm");

    int v_time = -1, v_zt = -1, v_zm = -1;
    nc_check(nc_def_var(ncid_out, "time", NC_DOUBLE, 1, &dim_time, &v_time), "def_var time");
    nc_check(nc_put_att_text(ncid_out, v_time, "units", 1, "s"), "time units");
    nc_check(nc_def_var(ncid_out, "zt", NC_DOUBLE, 1, &dim_zt, &v_zt), "def_var zt");
    nc_check(nc_put_att_text(ncid_out, v_zt, "units", 1, "m"), "zt units");
    nc_check(nc_def_var(ncid_out, "zm", NC_DOUBLE, 1, &dim_zm, &v_zm), "def_var zm");
    nc_check(nc_put_att_text(ncid_out, v_zm, "units", 1, "m"), "zm units");

    define_hoc_group_vars(ncid_out, dim_time, dim_zt, dim_zm, false, 1, 1, domain_res);

    std::vector<int> coarse_gids;
    coarse_gids.reserve(coarse_res.size());
    for (const auto& cg : coarse_res) {
        int grp_id = -1;
        nc_check(nc_def_grp(ncid_out, cg.first.c_str(), &grp_id), "def_grp " + cg.first);
        define_hoc_group_vars(grp_id, dim_time, dim_zt, dim_zm, true,
                              cg.second.nbx, cg.second.nby, cg.second);
        coarse_gids.push_back(grp_id);
    }

    std::vector<int> shoc_gids;
    shoc_gids.reserve(shoc_groups.size());
    for (const auto& sg : shoc_groups) {
        int grp_id = -1;
        nc_check(nc_def_grp(ncid_out, sg.first.c_str(), &grp_id), "def_grp " + sg.first);
        define_shoc_group_vars(grp_id, dim_time, dim_zt, sg.second);
        shoc_gids.push_back(grp_id);
    }

    if (crse_resolved != nullptr) {
        int grp_id = -1;
        nc_check(nc_def_grp(ncid_out, crse_resolved_group.c_str(), &grp_id), "def_grp " + crse_resolved_group);
        define_hoc_group_vars(grp_id, dim_time, dim_zt, dim_zm, false, 1, 1, *crse_resolved);
    }

    nc_check(nc_enddef(ncid_out), "nc_enddef");
    nc_check(nc_put_var_double(ncid_out, v_zt, domain_res.zt.data()), "put zt");
    nc_check(nc_put_var_double(ncid_out, v_zm, domain_res.zm.data()), "put zm");

    for (size_t i = 0; i < coarse_res.size(); ++i) {
        const auto& snap = coarse_res[i].second;
        if (!snap.x_blk.empty() && !snap.y_blk.empty()) {
            int vx = -1, vy = -1;
            nc_check(nc_inq_varid(coarse_gids[i], "x_blk", &vx), "inq x_blk");
            nc_check(nc_inq_varid(coarse_gids[i], "y_blk", &vy), "inq y_blk");
            nc_check(nc_put_var_double(coarse_gids[i], vx, snap.x_blk.data()), "put x_blk");
            nc_check(nc_put_var_double(coarse_gids[i], vy, snap.y_blk.data()), "put y_blk");
        }
    }
    for (size_t i = 0; i < shoc_groups.size(); ++i) {
        const auto& sh = shoc_groups[i].second;
        int vx = -1, vy = -1;
        nc_check(nc_inq_varid(shoc_gids[i], "x_blk", &vx), "shoc inq x_blk");
        nc_check(nc_inq_varid(shoc_gids[i], "y_blk", &vy), "shoc inq y_blk");
        nc_check(nc_put_var_double(shoc_gids[i], vx, sh.x_blk.data()), "shoc put x_blk");
        nc_check(nc_put_var_double(shoc_gids[i], vy, sh.y_blk.data()), "shoc put y_blk");
    }
}

void copy_nc_attrs (int src_gid, int src_vid, int dst_gid, int dst_vid)
{
    int natts = 0;
    nc_check(nc_inq_varnatts(src_gid, src_vid, &natts), "inq_varnatts");
    for (int a = 0; a < natts; ++a) {
        char aname[NC_MAX_NAME + 1];
        nc_check(nc_inq_attname(src_gid, src_vid, a, aname), "inq_attname");
        nc_check(nc_copy_att(src_gid, src_vid, aname, dst_gid, dst_vid),
                 std::string("copy_att ") + aname);
    }
}

void clone_netcdf_group_prefix (int src_gid, int dst_gid, size_t n_keep, int src_time_dim)
{
    copy_nc_attrs(src_gid, NC_GLOBAL, dst_gid, NC_GLOBAL);

    int ndims = 0;
    nc_check(nc_inq_dimids(src_gid, &ndims, nullptr, 0), "inq_dimids count");
    std::vector<int> src_dims(static_cast<size_t>(ndims));
    if (ndims > 0) {
        nc_check(nc_inq_dimids(src_gid, &ndims, src_dims.data(), 0), "inq_dimids");
    }
    for (int d : src_dims) {
        char dname[NC_MAX_NAME + 1];
        size_t dlen = 0;
        nc_check(nc_inq_dim(src_gid, d, dname, &dlen), "inq_dim");
        int dst_d = -1;
        const size_t def_len = (d == src_time_dim) ? NC_UNLIMITED : dlen;
        nc_check(nc_def_dim(dst_gid, dname, def_len, &dst_d), std::string("def_dim ") + dname);
    }

    int nvars = 0;
    nc_check(nc_inq_varids(src_gid, &nvars, nullptr), "inq_varids count");
    std::vector<int> src_vars(static_cast<size_t>(nvars));
    if (nvars > 0) {
        nc_check(nc_inq_varids(src_gid, &nvars, src_vars.data()), "inq_varids");
    }

    struct VarCopySpec {
        int src_vid = -1;
        int dst_vid = -1;
        nc_type vtype = NC_DOUBLE;
        std::vector<size_t> count;
    };
    std::vector<VarCopySpec> specs;
    specs.reserve(src_vars.size());

    for (int v : src_vars) {
        char vname[NC_MAX_NAME + 1];
        nc_type vtype = NC_DOUBLE;
        int vndims = 0;
        int vdimids[NC_MAX_VAR_DIMS];
        int vnatts = 0;
        nc_check(nc_inq_var(src_gid, v, vname, &vtype, &vndims, vdimids, &vnatts), "inq_var");

        int dst_dimids[NC_MAX_VAR_DIMS];
        std::vector<size_t> count(static_cast<size_t>(vndims), 1);
        for (int i = 0; i < vndims; ++i) {
            char dname[NC_MAX_NAME + 1];
            size_t dlen = 0;
            nc_check(nc_inq_dim(src_gid, vdimids[i], dname, &dlen), "inq_var dim");
            nc_check(nc_inq_dimid(dst_gid, dname, &dst_dimids[i]), std::string("inq dst dim ") + dname);
            count[static_cast<size_t>(i)] = (vdimids[i] == src_time_dim) ? n_keep : dlen;
        }
        int dst_v = -1;
        nc_check(nc_def_var(dst_gid, vname, vtype, vndims, dst_dimids, &dst_v),
                 std::string("def_var ") + vname);
        copy_nc_attrs(src_gid, v, dst_gid, dst_v);
        specs.push_back({v, dst_v, vtype, std::move(count)});
    }

    for (const auto& sp : specs) {
        size_t total = 1;
        for (size_t c : sp.count) { total *= c; }
        if (total == 0) { continue; }
        std::vector<size_t> start(sp.count.size(), 0);
        if (sp.vtype == NC_DOUBLE) {
            std::vector<double> buf(total);
            nc_check(nc_get_vara_double(src_gid, sp.src_vid, start.data(), sp.count.data(), buf.data()), "clone get double");
            nc_check(nc_put_vara_double(dst_gid, sp.dst_vid, start.data(), sp.count.data(), buf.data()), "clone put double");
        } else if (sp.vtype == NC_INT) {
            std::vector<int> buf(total);
            nc_check(nc_get_vara_int(src_gid, sp.src_vid, start.data(), sp.count.data(), buf.data()), "clone get int");
            nc_check(nc_put_vara_int(dst_gid, sp.dst_vid, start.data(), sp.count.data(), buf.data()), "clone put int");
        } else {
            amrex::Abort("HOCDiagnostics: unsupported NetCDF variable type during restart truncation");
        }
    }

    int ngrps = 0;
    nc_check(nc_inq_grps(src_gid, &ngrps, nullptr), "inq_grps count");
    std::vector<int> src_grps(static_cast<size_t>(ngrps));
    if (ngrps > 0) {
        nc_check(nc_inq_grps(src_gid, &ngrps, src_grps.data()), "inq_grps");
    }
    for (int g : src_grps) {
        size_t namelen = 0;
        nc_check(nc_inq_grpname_len(g, &namelen), "inq_grpname_len");
        std::vector<char> gbuf(namelen + 2, '\0');
        nc_check(nc_inq_grpname(g, gbuf.data()), "inq_grpname");
        const std::string gname(gbuf.data());
        int dst_sub = -1;
        nc_check(nc_def_grp(dst_gid, gname.c_str(), &dst_sub), "def_grp " + gname);
        clone_netcdf_group_prefix(g, dst_sub, n_keep, src_time_dim);
    }
}

void validate_coord_var (int root_ncid, int gid, const char* vname,
                         const std::vector<double>& expected,
                         const std::string& filename, const std::string& group_label)
{
    int vid = -1;
    if (nc_inq_varid(gid, vname, &vid) != NC_NOERR) {
        nc_close(root_ncid);
        amrex::Abort("HOCDiagnostics: existing file '" + filename + "' group '" + group_label
                     + "' is missing coordinate variable '" + std::string(vname)
                     + "'; specify a new erf.hoc_diag_file.");
    }
    int ndims = 0;
    int dimids[NC_MAX_VAR_DIMS];
    nc_check(nc_inq_varndims(gid, vid, &ndims), "validate ndims");
    nc_check(nc_inq_vardimid(gid, vid, dimids), "validate dimids");
    size_t dlen = 0;
    if (ndims == 1) {
        nc_check(nc_inq_dimlen(gid, dimids[0], &dlen), "validate dimlen");
    }
    if (ndims != 1 || dlen != expected.size()) {
        nc_close(root_ncid);
        amrex::Abort("HOCDiagnostics: coordinate '" + std::string(vname) + "' length mismatch in '"
                     + filename + "' group '" + group_label + "' (file has " + std::to_string(dlen)
                     + ", current run has " + std::to_string(expected.size())
                     + "); specify a new erf.hoc_diag_file.");
    }
    std::vector<double> actual(dlen, 0.0);
    nc_check(nc_get_var_double(gid, vid, actual.data()), "validate get coord");
    for (size_t i = 0; i < dlen; ++i) {
        const double scale = std::max(1.0, std::max(std::abs(actual[i]), std::abs(expected[i])));
        if (std::abs(actual[i] - expected[i]) > 1.0e-7 * scale) {
            nc_close(root_ncid);
            amrex::Abort("HOCDiagnostics: coordinate '" + std::string(vname) + "' value mismatch in '"
                         + filename + "' group '" + group_label + "' at index " + std::to_string(i)
                         + " (file=" + std::to_string(actual[i]) + ", current=" + std::to_string(expected[i])
                         + "); footprint shifted—specify a new erf.hoc_diag_file.");
        }
    }
}

void validate_hoc_preflight_ncid (
    int ncid,
    const std::string& filename,
    const HocPreflightSpec& spec)
{
    auto parse_strict_double = [](const std::string& s, double& out_val) -> bool {
        if (s.empty()) { return false; }
        try {
            size_t pos = 0;
            const double v = std::stod(s, &pos);
            if (pos != s.size() || !std::isfinite(v)) { return false; }
            out_val = v;
            return true;
        } catch (...) {
            return false;
        }
    };

    for (const auto& kv : spec.global_attrs) {
        size_t alen = 0;
        if (nc_inq_attlen(ncid, NC_GLOBAL, kv.first.c_str(), &alen) != NC_NOERR) {
            nc_close(ncid);
            amrex::Abort("HOCDiagnostics: existing file '" + filename + "' is missing global attribute '"
                         + kv.first + "'; specify a new erf.hoc_diag_file.");
        }
        std::string actual(alen, '\0');
        nc_check(nc_get_att_text(ncid, NC_GLOBAL, kv.first.c_str(), actual.data()), "validate get att");
        while (!actual.empty() && actual.back() == '\0') { actual.pop_back(); }
        if (actual != kv.second) {
            double a = 0.0, b = 0.0;
            bool numeric_match = false;
            if (parse_strict_double(actual, a) && parse_strict_double(kv.second, b)) {
                const double tol = 1.0e-9 * std::max(1.0, std::max(std::abs(a), std::abs(b)));
                numeric_match = (std::abs(a - b) <= tol);
            }
            if (!numeric_match) {
                nc_close(ncid);
                amrex::Abort("HOCDiagnostics: incompatible diagnostic setting '" + kv.first
                             + "' when appending to '" + filename + "' (file='" + actual
                             + "', current='" + kv.second + "'); specify a new erf.hoc_diag_file.");
            }
        }
    }

    validate_coord_var(ncid, ncid, "zt", spec.zt, filename, "/");
    validate_coord_var(ncid, ncid, "zm", spec.zm, filename, "/");

    auto verify_group_vars_hoc = [&](int gid, const std::string& glabel, bool is_coarse) {
        for (const auto& meta : variable_catalog()) {
            if (is_coarse && meta.grid == "scalar") { continue; }
            int vid = -1;
            if (nc_inq_varid(gid, meta.name.c_str(), &vid) != NC_NOERR) {
                nc_close(ncid);
                amrex::Abort("HOCDiagnostics: existing file '" + filename + "' group '" + glabel
                             + "' is missing variable '" + meta.name
                             + "' (incompatible schema); specify a new erf.hoc_diag_file.");
            }
        }
    };

    auto verify_group_vars_shoc = [&](int gid, const std::string& glabel, bool include_tendencies) {
        for (const auto& meta : shoc_column_catalog()) {
            const bool is_tend = (meta.name.size() >= 5 &&
                                  meta.name.compare(meta.name.size() - 5, 5, "_tend") == 0);
            if (is_tend && !include_tendencies) { continue; }
            int vid = -1;
            if (nc_inq_varid(gid, meta.name.c_str(), &vid) != NC_NOERR) {
                nc_close(ncid);
                amrex::Abort("HOCDiagnostics: existing file '" + filename + "' group '" + glabel
                             + "' is missing SHOC variable '" + meta.name
                             + "' (incompatible schema); specify a new erf.hoc_diag_file.");
            }
        }
    };

    // Verify root variables and exact subgroup set (reject both missing and extra groups)
    verify_group_vars_hoc(ncid, "/", /*is_coarse=*/false);

    std::map<std::string, bool> expected_grps;
    for (const auto& cg : spec.coarse_groups) { expected_grps[cg.name] = true; }
    for (const auto& sh : spec.shoc_groups)   { expected_grps[sh.name] = true; }
    if (spec.has_crse_resolved)               { expected_grps[spec.crse_resolved_group] = true; }

    int ngrps = 0;
    nc_check(nc_inq_grps(ncid, &ngrps, nullptr), "validate inq_grps count");
    std::vector<int> file_gids(static_cast<size_t>(ngrps));
    if (ngrps > 0) {
        nc_check(nc_inq_grps(ncid, &ngrps, file_gids.data()), "validate inq_grps");
    }
    for (int g : file_gids) {
        size_t namelen = 0;
        nc_check(nc_inq_grpname_len(g, &namelen), "validate inq_grpname_len");
        std::vector<char> gbuf(namelen + 2, '\0');
        nc_check(nc_inq_grpname(g, gbuf.data()), "validate inq_grpname");
        const std::string gname(gbuf.data());
        if (expected_grps.find(gname) == expected_grps.end()) {
            nc_close(ncid);
            amrex::Abort("HOCDiagnostics: existing file '" + filename + "' contains extra group '"
                         + gname + "' not enabled in the current run; specify a new erf.hoc_diag_file.");
        }
    }

    for (const auto& cg : spec.coarse_groups) {
        int gid = -1;
        if (nc_inq_ncid(ncid, cg.name.c_str(), &gid) != NC_NOERR) {
            nc_close(ncid);
            amrex::Abort("HOCDiagnostics: existing file '" + filename + "' is missing group '"
                         + cg.name + "'; specify a new erf.hoc_diag_file.");
        }
        if (!cg.x_blk.empty() && !cg.y_blk.empty()) {
            validate_coord_var(ncid, gid, "x_blk", cg.x_blk, filename, cg.name);
            validate_coord_var(ncid, gid, "y_blk", cg.y_blk, filename, cg.name);
        }
        verify_group_vars_hoc(gid, cg.name, /*is_coarse=*/true);
    }

    for (const auto& sh : spec.shoc_groups) {
        int gid = -1;
        if (nc_inq_ncid(ncid, sh.name.c_str(), &gid) != NC_NOERR) {
            nc_close(ncid);
            amrex::Abort("HOCDiagnostics: existing file '" + filename + "' is missing group '"
                         + sh.name + "'; specify a new erf.hoc_diag_file.");
        }
        auto check_iatt = [&](const char* k, int expected_val) {
            int val = 0;
            if (nc_get_att_int(gid, NC_GLOBAL, k, &val) != NC_NOERR || val != expected_val) {
                nc_close(ncid);
                amrex::Abort("HOCDiagnostics: group '" + sh.name + "' attribute '" + std::string(k)
                             + "' mismatch in '" + filename + "' (file=" + std::to_string(val)
                             + ", current=" + std::to_string(expected_val)
                             + "); specify a new erf.hoc_diag_file.");
            }
        };
        check_iatt("crse_ilo", sh.crse_ilo);
        check_iatt("crse_jlo", sh.crse_jlo);
        check_iatt("ref_ratio_x", sh.ref_ratio_x);
        check_iatt("ref_ratio_y", sh.ref_ratio_y);
        check_iatt("margin_crse", sh.margin_crse);
        if (sh.les_level >= 0) {
            check_iatt("les_level", sh.les_level);
        }
        auto check_datt = [&](const char* k, double expected_val) {
            double val = 0.0;
            const double scale = std::max(1.0, std::abs(expected_val));
            if (nc_get_att_double(gid, NC_GLOBAL, k, &val) != NC_NOERR ||
                std::abs(val - expected_val) > 1.0e-7 * scale) {
                nc_close(ncid);
                amrex::Abort("HOCDiagnostics: group '" + sh.name + "' attribute '" + std::string(k)
                             + "' mismatch in '" + filename + "' (file=" + std::to_string(val)
                             + ", current=" + std::to_string(expected_val)
                             + "); specify a new erf.hoc_diag_file.");
            }
        };
        if (sh.dx_eff_m > 0.0) { check_datt("dx_eff_m", sh.dx_eff_m); }
        if (sh.dy_eff_m > 0.0) { check_datt("dy_eff_m", sh.dy_eff_m); }
        validate_coord_var(ncid, gid, "x_blk", sh.x_blk, filename, sh.name);
        validate_coord_var(ncid, gid, "y_blk", sh.y_blk, filename, sh.name);
        verify_group_vars_shoc(gid, sh.name, sh.include_tendencies);
    }

    if (spec.has_crse_resolved) {
        int gid = -1;
        if (nc_inq_ncid(ncid, spec.crse_resolved_group.c_str(), &gid) != NC_NOERR) {
            nc_close(ncid);
            amrex::Abort("HOCDiagnostics: existing file '" + filename
                         + "' is missing group '" + spec.crse_resolved_group
                         + "'; specify a new erf.hoc_diag_file.");
        }
        verify_group_vars_hoc(gid, spec.crse_resolved_group, /*is_coarse=*/false);
    }
}

void validate_existing_hoc_netcdf (
    int ncid,
    const std::string& filename,
    const HocSnapshotData& domain_res,
    const std::vector<std::pair<std::string, HocSnapshotData>>& coarse_res,
    const std::vector<std::pair<std::string, HocShocColumnData>>& shoc_groups,
    const HocSnapshotData* crse_resolved,
    const std::string& crse_resolved_group,
    const std::map<std::string, std::string>& global_attrs)
{
    HocPreflightSpec spec;
    spec.zt = domain_res.zt;
    spec.zm = domain_res.zm;
    spec.global_attrs = global_attrs;
    for (const auto& cg : coarse_res) {
        spec.coarse_groups.push_back({cg.first, cg.second.x_blk, cg.second.y_blk});
    }
    for (const auto& sh : shoc_groups) {
        const bool inc_tends = (sh.second.vars_zt.count("theta_tend") > 0);
        spec.shoc_groups.push_back({sh.first, sh.second.crse_ilo, sh.second.crse_jlo,
                                    sh.second.ref_ratio_x, sh.second.ref_ratio_y,
                                    sh.second.margin_crse, sh.second.les_level,
                                    sh.second.dx_eff_m, sh.second.dy_eff_m, inc_tends,
                                    sh.second.x_blk, sh.second.y_blk});
    }
    spec.has_crse_resolved = (crse_resolved != nullptr);
    spec.crse_resolved_group = crse_resolved_group;
    validate_hoc_preflight_ncid(ncid, filename, spec);
}

} // anonymous namespace

void validate_hoc_netcdf_preflight (
    const std::string& filename,
    const HocPreflightSpec& spec)
{
    if (!amrex::ParallelDescriptor::IOProcessor()) { return; }
    if (!amrex::FileSystem::Exists(filename)) { return; }
    ScopedHoldFPE fpe_guard;
    int ncid = -1;
    nc_check(nc_open(filename.c_str(), NC_NOWRITE, &ncid), "preflight nc_open " + filename);
    validate_hoc_preflight_ncid(ncid, filename, spec);
    nc_check(nc_close(ncid), "preflight nc_close " + filename);
}

void reconcile_hoc_netcdf_on_restart (
    const std::string& filename,
    double checkpoint_time)
{
    if (!amrex::ParallelDescriptor::IOProcessor()) { return; }
    if (!amrex::FileSystem::Exists(filename)) { return; }

    ScopedHoldFPE fpe_guard;
    int ncid = -1;
    nc_check(nc_open(filename.c_str(), NC_NOWRITE, &ncid), "reconcile nc_open " + filename);
    int dim_time = -1;
    nc_check(nc_inq_dimid(ncid, "time", &dim_time), "reconcile inq_dimid time");
    size_t n_existing = 0;
    nc_check(nc_inq_dimlen(ncid, dim_time, &n_existing), "reconcile inq_dimlen time");
    if (n_existing == 0) {
        nc_check(nc_close(ncid), "reconcile nc_close empty");
        return;
    }

    int v_time = -1;
    nc_check(nc_inq_varid(ncid, "time", &v_time), "reconcile inq_varid time");
    std::vector<double> existing_times(n_existing, 0.0);
    nc_check(nc_get_var_double(ncid, v_time, existing_times.data()), "reconcile get times");

    size_t keep = 0;
    while (keep < n_existing && existing_times[keep] <= checkpoint_time + 1.0e-9) {
        ++keep;
    }
    if (keep == n_existing) {
        nc_check(nc_close(ncid), "reconcile nc_close clean");
        return;
    }

    const std::string tmp_path = filename + ".restart_tmp";
    int dst_ncid = -1;
    nc_check(nc_create(tmp_path.c_str(), NC_NETCDF4 | NC_CLOBBER, &dst_ncid),
             "reconcile nc_create " + tmp_path);
    clone_netcdf_group_prefix(ncid, dst_ncid, keep, dim_time);
    nc_check(nc_close(ncid), "reconcile nc_close src");
    nc_check(nc_sync(dst_ncid), "reconcile nc_sync tmp");
    nc_check(nc_close(dst_ncid), "reconcile nc_close tmp");
    if (std::rename(tmp_path.c_str(), filename.c_str()) != 0) {
        amrex::Abort("HOCDiagnostics: failed to replace '" + filename + "' during restart reconciliation");
    }
}

void write_hoc_netcdf (
    const std::string& filename,
    const HocSnapshotData& domain_res,
    const std::vector<std::pair<std::string, HocSnapshotData>>& coarse_res,
    bool create_new,
    bool is_restart,
    double restart_time,
    const std::map<std::string, std::string>& global_attrs,
    const std::vector<std::pair<std::string, HocShocColumnData>>& shoc_groups,
    const HocSnapshotData* crse_resolved,
    const std::string& crse_resolved_group)
{
    if (!amrex::ParallelDescriptor::IOProcessor()) { return; }

    ScopedHoldFPE fpe_guard;
    const bool file_exists = amrex::FileSystem::Exists(filename);
    const bool do_create = create_new || !file_exists;

    int ncid = -1;
    size_t rec_idx = 0;

    if (do_create) {
        create_hoc_netcdf_schema(filename, domain_res, coarse_res, shoc_groups,
                                 crse_resolved, crse_resolved_group, global_attrs, ncid);
        rec_idx = 0;
    } else {
        nc_check(nc_open(filename.c_str(), NC_WRITE, &ncid), "nc_open " + filename);
        validate_existing_hoc_netcdf(
            ncid, filename, domain_res, coarse_res, shoc_groups,
            crse_resolved, crse_resolved_group, global_attrs);
        int dim_time = -1;
        nc_check(nc_inq_dimid(ncid, "time", &dim_time), "inq_dimid time");
        size_t n_existing = 0;
        nc_check(nc_inq_dimlen(ncid, dim_time, &n_existing), "inq_dimlen time");
        rec_idx = n_existing;
        if (is_restart && n_existing > 0) {
            int v_time = -1;
            nc_check(nc_inq_varid(ncid, "time", &v_time), "inq_varid time");
            std::vector<double> existing_times(n_existing, 0.0);
            nc_check(nc_get_var_double(ncid, v_time, existing_times.data()), "get existing times");
            size_t keep = 0;
            while (keep < n_existing
                   && existing_times[keep] <= restart_time + 1.0e-9
                   && existing_times[keep] < domain_res.time_s - 1.0e-9) {
                ++keep;
            }
            if (keep < n_existing) {
                // NetCDF4 UNLIMITED dimensions cannot shrink in place; atomically rewrite
                // only records [0, keep) so no stale post-restart timestamps remain.
                const std::string tmp_path = filename + ".restart_tmp";
                int dst_ncid = -1;
                create_hoc_netcdf_schema(tmp_path, domain_res, coarse_res, shoc_groups,
                                         crse_resolved, crse_resolved_group, global_attrs, dst_ncid);
                if (keep > 0) {
                    int dst_vt = -1;
                    nc_check(nc_inq_varid(dst_ncid, "time", &dst_vt), "inq dst time");
                    size_t st[1] = {0}, ct[1] = {keep};
                    nc_check(nc_put_vara_double(dst_ncid, dst_vt, st, ct, existing_times.data()), "copy time");
                    copy_hoc_group_prefix(ncid, dst_ncid, keep, false, domain_res);
                    for (const auto& cg : coarse_res) {
                        int sg = -1, dg = -1;
                        nc_check(nc_inq_ncid(ncid, cg.first.c_str(), &sg), "copy inq src grp " + cg.first);
                        nc_check(nc_inq_ncid(dst_ncid, cg.first.c_str(), &dg), "copy inq dst grp " + cg.first);
                        copy_hoc_group_prefix(sg, dg, keep, true, cg.second);
                    }
                    for (const auto& sh : shoc_groups) {
                        int sg = -1, dg = -1;
                        nc_check(nc_inq_ncid(ncid, sh.first.c_str(), &sg), "copy inq src shoc " + sh.first);
                        nc_check(nc_inq_ncid(dst_ncid, sh.first.c_str(), &dg), "copy inq dst shoc " + sh.first);
                        copy_shoc_group_prefix(sg, dg, keep, sh.second);
                    }
                    if (crse_resolved != nullptr) {
                        int sg = -1, dg = -1;
                        nc_check(nc_inq_ncid(ncid, crse_resolved_group.c_str(), &sg), "copy inq src " + crse_resolved_group);
                        nc_check(nc_inq_ncid(dst_ncid, crse_resolved_group.c_str(), &dg), "copy inq dst " + crse_resolved_group);
                        copy_hoc_group_prefix(sg, dg, keep, false, *crse_resolved);
                    }
                }
                nc_check(nc_close(ncid), "nc_close old");
                nc_check(nc_sync(dst_ncid), "nc_sync tmp");
                nc_check(nc_close(dst_ncid), "nc_close tmp");
                if (std::rename(tmp_path.c_str(), filename.c_str()) != 0) {
                    amrex::Abort("HOCDiagnostics: failed to replace " + filename + " on restart");
                }
                nc_check(nc_open(filename.c_str(), NC_WRITE, &ncid), "nc_open truncated " + filename);
            }
            rec_idx = keep;
        }
    }

    int v_time = -1;
    nc_check(nc_inq_varid(ncid, "time", &v_time), "inq_varid time");
    size_t t_start[1] = {rec_idx};
    size_t t_count[1] = {1};
    double t_val = domain_res.time_s;
    nc_check(nc_put_vara_double(ncid, v_time, t_start, t_count, &t_val), "put time");

    write_hoc_group_record(ncid, rec_idx, false, domain_res);
    for (const auto& cg : coarse_res) {
        int grp_id = -1;
        nc_check(nc_inq_ncid(ncid, cg.first.c_str(), &grp_id), "inq_ncid " + cg.first);
        write_hoc_group_record(grp_id, rec_idx, true, cg.second);
    }
    for (const auto& sh : shoc_groups) {
        int grp_id = -1;
        nc_check(nc_inq_ncid(ncid, sh.first.c_str(), &grp_id), "inq_ncid shoc " + sh.first);
        write_shoc_group_record(grp_id, rec_idx, sh.second);
    }
    if (crse_resolved != nullptr) {
        int grp_id = -1;
        nc_check(nc_inq_ncid(ncid, crse_resolved_group.c_str(), &grp_id), "inq_ncid " + crse_resolved_group);
        write_hoc_group_record(grp_id, rec_idx, false, *crse_resolved);
    }

    nc_check(nc_sync(ncid), "nc_sync");
    nc_check(nc_close(ncid), "nc_close");
}
#endif

HocEvaluationPlan build_hoc_evaluation_plan (
    const HocConfig& cfg,
    int finest_level,
    const amrex::Vector<amrex::Geometry>& geom,
    const amrex::Vector<amrex::BoxArray>& grids,
    const amrex::Vector<amrex::IntVect>& ref_ratios)
{
    HocEvaluationPlan plan;
    plan.les_levels = cfg.resolved_diag_levels();
    if (plan.les_levels.empty()) {
        amrex::Abort("HOCDiagnostics: no diagnostic levels configured");
    }
    std::sort(plan.les_levels.begin(), plan.les_levels.end());
    for (size_t i = 0; i < plan.les_levels.size(); ++i) {
        const int lv = plan.les_levels[i];
        if (lv < 0 || lv > finest_level) {
            amrex::Abort("HOCDiagnostics: diagnostic level " + std::to_string(lv)
                         + " out of range [0, " + std::to_string(finest_level) + "]");
        }
        if (i > 0 && lv == plan.les_levels[i - 1]) {
            amrex::Abort("HOCDiagnostics: duplicate diagnostic level " + std::to_string(lv));
        }
    }

    const bool multi_level = (plan.les_levels.size() > 1);
    if (multi_level && plan.les_levels.front() == 0) {
        amrex::Abort("HOCDiagnostics: erf.hoc_diag_levels with multiple levels requires all levels > 0");
    }

    plan.primary_les_lev = plan.les_levels.back();
    const bool is_nested = (plan.les_levels.front() > 0);
    if (cfg.crse_level >= 0) {
        plan.crse_lev = cfg.crse_level;
    } else if (multi_level) {
        plan.crse_lev = 0;
    } else {
        plan.crse_lev = (plan.primary_les_lev > 0) ? (plan.primary_les_lev - 1) : 0;
    }

    if (is_nested && (plan.crse_lev < 0 || plan.crse_lev >= plan.les_levels.front())) {
        amrex::Abort("HOCDiagnostics: erf.hoc_crse_level=" + std::to_string(plan.crse_lev)
                     + " must be in [0, " + std::to_string(plan.les_levels.front() - 1) + "]");
    }
    if (!is_nested && plan.crse_lev != 0) {
        amrex::Abort("HOCDiagnostics: erf.hoc_crse_level must be 0 when evaluating level 0");
    }

    auto cumulative_ref_ratio = [&](int clev, int flev) -> amrex::IntVect {
        amrex::IntVect rr(1, 1, 1);
        for (int l = clev; l < flev; ++l) {
            if (l < 0 || l >= static_cast<int>(ref_ratios.size())) {
                amrex::Abort("HOCDiagnostics: missing refRatio for level " + std::to_string(l));
            }
            rr *= ref_ratios[l];
        }
        return rr;
    };

    plan.shoc_compare_group = "shoc_lev" + std::to_string(plan.crse_lev);
    plan.crse_resolved_group = "shoc_lev" + std::to_string(plan.crse_lev) + "_resolved";
    plan.has_shoc_compare = cfg.shoc_compare;

    if (is_nested) {
        plan.primary_ref_ratio = cumulative_ref_ratio(plan.crse_lev, plan.primary_les_lev);
        if (plan.primary_ref_ratio[2] != 1) {
            amrex::Abort("HOCDiagnostics: nested HOC evaluation requires cumulative ref_ratio_z == 1 (got "
                         + std::to_string(plan.primary_ref_ratio[2]) + ")");
        }
        amrex::Box fine_min = grids[plan.primary_les_lev].minimalBox();
        plan.common_crse_box = amrex::coarsen(fine_min, plan.primary_ref_ratio);
        if (cfg.diag_margin > 0) {
            plan.common_crse_box.grow(amrex::IntVect(-cfg.diag_margin, -cfg.diag_margin, 0));
        }
        if (plan.common_crse_box.isEmpty()) {
            amrex::Abort("HOCDiagnostics: erf.hoc_diag_margin=" + std::to_string(cfg.diag_margin)
                         + " leaves empty coarse evaluation box");
        }
        plan.primary_eval_box = amrex::refine(plan.common_crse_box, plan.primary_ref_ratio);

        // Verify every requested LES level covers common_crse_box refined to that level
        for (int lv : plan.les_levels) {
            const amrex::IntVect rr_lv = cumulative_ref_ratio(plan.crse_lev, lv);
            if (rr_lv[2] != 1) {
                amrex::Abort("HOCDiagnostics: level " + std::to_string(lv)
                             + " has cumulative ref_ratio_z != 1 relative to crse_level="
                             + std::to_string(plan.crse_lev));
            }
            const amrex::Box eb_lv = amrex::refine(plan.common_crse_box, rr_lv);
            if (!grids[lv].contains(eb_lv)) {
                amrex::Abort("HOCDiagnostics: level " + std::to_string(lv)
                             + " grids do not fully cover the common evaluation footprint");
            }
        }
    } else {
        plan.primary_eval_box = geom[0].Domain();
        if (cfg.diag_margin > 0) {
            plan.primary_eval_box.grow(amrex::IntVect(-cfg.diag_margin, -cfg.diag_margin, 0));
            if (plan.primary_eval_box.isEmpty()) {
                amrex::Abort("HOCDiagnostics: erf.hoc_diag_margin leaves empty evaluation box");
            }
        }
        plan.common_crse_box = plan.primary_eval_box;
    }

    auto make_filter_scale_target = [&](int les_lev, const amrex::Box& eval_box, int blk,
                                        bool legacy_single_name, bool prefix_with_level,
                                        bool use_les_coarse_name) -> HocAprioriTarget {
        const amrex::Box& dom = geom[les_lev].Domain();
        if (blk <= 0 ||
            dom.length(0) % blk != 0 || dom.length(1) % blk != 0 ||
            eval_box.smallEnd(0) % blk != 0 || eval_box.smallEnd(1) % blk != 0 ||
            eval_box.length(0) % blk != 0 || eval_box.length(1) % blk != 0) {
            amrex::Abort("HOCDiagnostics: hoc_coarse_blocks entry " + std::to_string(blk)
                         + " must evenly divide level " + std::to_string(les_lev)
                         + " domain and aligned eval_box extents/offsets");
        }
        HocAprioriTarget t;
        t.les_lev = les_lev;
        t.crse_lev = plan.crse_lev;
        t.ref_ratio = amrex::IntVect(blk, blk, 1);
        t.eval_box = eval_box;
        t.crse_box = amrex::coarsen(eval_box, t.ref_ratio);
        t.use_crse_geom = false;
        t.dx_eff_m = static_cast<double>(geom[les_lev].CellSize(0)) * static_cast<double>(blk);
        t.dy_eff_m = static_cast<double>(geom[les_lev].CellSize(1)) * static_cast<double>(blk);
        const std::string btag = std::to_string(blk) + "x" + std::to_string(blk);
        if (legacy_single_name) {
            t.key        = "default";
            t.shoc_group = "shoc_apriori";
            t.les_group  = "les_coarse_" + btag;
            t.chk_name   = "HocShocCarried";
        } else if (prefix_with_level) {
            t.key        = "lev" + std::to_string(les_lev) + "_" + btag;
            t.shoc_group = "shoc_apriori_lev" + std::to_string(les_lev) + "_" + btag;
            t.les_group  = "coarse_" + btag;
            t.chk_name   = "HocShocCarried_lev" + std::to_string(les_lev) + "_" + btag;
        } else {
            t.key        = btag;
            t.shoc_group = "shoc_apriori_" + btag;
            t.les_group  = (use_les_coarse_name ? "les_coarse_" : "coarse_") + btag;
            t.chk_name   = "HocShocCarried_" + btag;
        }
        return t;
    };

    const bool need_aligned = cfg.shoc_compare || cfg.shoc_apriori;
    if (is_nested) {
        if (need_aligned) {
            for (int lv : plan.les_levels) {
                const amrex::IntVect rr_lv = cumulative_ref_ratio(plan.crse_lev, lv);
                const std::string rtag = std::to_string(rr_lv[0]) + "x" + std::to_string(rr_lv[1]);
                HocAprioriTarget t;
                t.les_lev = lv;
                t.crse_lev = plan.crse_lev;
                t.ref_ratio = rr_lv;
                t.crse_box = plan.common_crse_box;
                t.eval_box = amrex::refine(plan.common_crse_box, rr_lv);
                t.use_crse_geom = true;
                t.dx_eff_m = static_cast<double>(geom[plan.crse_lev].CellSize(0));
                t.dy_eff_m = static_cast<double>(geom[plan.crse_lev].CellSize(1));
                if (!multi_level) {
                    t.key        = "default";
                    t.shoc_group = "shoc_apriori";
                    t.les_group  = "les_coarse_" + rtag;
                    t.chk_name   = "HocShocCarried";
                } else {
                    t.key        = "lev" + std::to_string(lv);
                    t.shoc_group = "shoc_apriori_lev" + std::to_string(lv);
                    t.les_group  = "les_lev" + std::to_string(lv) + "_coarse_" + rtag;
                    t.chk_name   = "HocShocCarried_lev" + std::to_string(lv);
                }
                plan.apriori_targets.push_back(std::move(t));
            }
        }
        for (int blk : cfg.coarse_blocks) {
            if (need_aligned && !multi_level &&
                blk == plan.primary_ref_ratio[0] && blk == plan.primary_ref_ratio[1]) {
                continue; // already covered as les_coarse_<rx>x<ry>
            }
            if (cfg.shoc_apriori && cfg.shoc_apriori_all_blocks) {
                plan.apriori_targets.push_back(make_filter_scale_target(
                    plan.primary_les_lev, plan.primary_eval_box, blk,
                    /*legacy_single_name=*/false,
                    /*prefix_with_level=*/true,
                    /*use_les_coarse_name=*/false));
            } else {
                plan.extra_coarse_blocks.push_back({
                    "coarse_" + std::to_string(blk) + "x" + std::to_string(blk),
                    plan.primary_les_lev, blk, blk, plan.primary_eval_box
                });
            }
        }
    } else {
        // Single-level (level 0): when shoc_apriori is enabled, run across all hoc_coarse_blocks
        // (preserving legacy names when coarse_blocks.size() == 1).
        if (cfg.shoc_apriori) {
            if (cfg.coarse_blocks.empty()) {
                amrex::Abort("HOCDiagnostics: erf.hoc_shoc_apriori on level 0 requires erf.hoc_coarse_blocks");
            }
            const bool single_blk = (cfg.coarse_blocks.size() == 1);
            for (int blk : cfg.coarse_blocks) {
                plan.apriori_targets.push_back(make_filter_scale_target(
                    0, plan.primary_eval_box, blk,
                    /*legacy_single_name=*/single_blk,
                    /*prefix_with_level=*/false,
                    /*use_les_coarse_name=*/true));
            }
            plan.primary_ref_ratio = plan.apriori_targets.front().ref_ratio;
            plan.common_crse_box   = plan.apriori_targets.front().crse_box;
        } else {
            for (int blk : cfg.coarse_blocks) {
                plan.extra_coarse_blocks.push_back({
                    "coarse_" + std::to_string(blk) + "x" + std::to_string(blk),
                    0, blk, blk, plan.primary_eval_box
                });
            }
        }
    }

    return plan;
}

} // namespace hoc_diag

// =============================================================================
// ERF class integration method
// =============================================================================
void
ERF::write_hoc_diagnostics (double time)
{
#ifndef ERF_USE_NETCDF
    amrex::ignore_unused(time);
    amrex::Abort("ERF::write_hoc_diagnostics requires ERF compiled with ERF_ENABLE_NETCDF=ON");
#else
    BL_PROFILE("ERF::write_hoc_diagnostics()");

    amrex::Vector<amrex::IntVect> rr_vec;
    rr_vec.reserve(std::max(0, finest_level));
    for (int l = 0; l < finest_level; ++l) { rr_vec.push_back(refRatio(l)); }

    const auto plan = hoc_diag::build_hoc_evaluation_plan(
        hoc_diag_cfg, finest_level, geom, grids, rr_vec);

    const int lev      = plan.primary_les_lev;
    const int lev_crse = plan.crse_lev;
    const bool use_moisture = (solverChoice.moisture_type != MoistureType::None);

    auto make_sgs3d_for_level = [&](int slev, hoc_diag::HocSgs3D& out_sgs) -> bool {
        const bool have = (time > zero) && (slev < static_cast<int>(Tau.size()))
                       && (Tau[slev][TauType::tau13] != nullptr)
                       && (SFS_hfx3_lev[slev] != nullptr);
        if (have) {
            out_sgs.tau13 = Tau[slev][TauType::tau13].get();
            out_sgs.tau23 = Tau[slev][TauType::tau23].get();
            out_sgs.tau33 = Tau[slev][TauType::tau33].get();
            out_sgs.hfx3  = SFS_hfx3_lev[slev].get();
            out_sgs.q1fx3 = use_moisture ? SFS_q1fx3_lev[slev].get() : nullptr;
            out_sgs.q2fx3 = use_moisture ? SFS_q2fx3_lev[slev].get() : nullptr;
            out_sgs.diss  = SFS_diss_lev[slev].get();
        }
        return have;
    };

    // Per-source-level domain-wide 1D profiles (primary level goes to NetCDF root `/`;
    // additional source levels are used for exact coarse-decomposition consistency checks).
    std::map<int, hoc_diag::HocSnapshotData> dom_by_lev;
    auto get_dom_res = [&](int slev, const amrex::Box& eval_box) -> const hoc_diag::HocSnapshotData& {
        auto it = dom_by_lev.find(slev);
        if (it != dom_by_lev.end()) { return it->second; }
        hoc_diag::HocSgs3D sgs3d;
        const bool have_sgs = make_sgs3d_for_level(slev, sgs3d);
        const amrex::MultiFab p_hse(base_state[slev], amrex::make_alias, BaseState::p0_comp, 1);
        auto res = hoc_diag::compute_hoc_snapshot(
            time, geom[slev], zlevels_stag[slev],
            vars_new[slev][Vars::cons],
            vars_new[slev][Vars::xvel],
            vars_new[slev][Vars::yvel],
            vars_new[slev][Vars::zvel],
            &p_hse,
            solverChoice.moisture_indices,
            use_moisture,
            solverChoice.turbChoice[slev].use_tke,
            0, 0,
            hoc_diag_cfg.qc_threshold,
            hoc_diag_cfg.var_floor,
            nullptr,
            eval_box,
            have_sgs ? &sgs3d : nullptr);
        if (hoc_diag_cfg.check_consistency && amrex::ParallelDescriptor::IOProcessor()) {
            auto summary = hoc_diag::verify_hoc_consistency(res);
            if (!summary.all_passed) {
                std::ostringstream oss;
                oss << "ERF::write_hoc_diagnostics(lev=" << slev << ") consistency failure at t=" << time << ":";
                for (const auto& f : summary.failures) { oss << " [" << f << "]"; }
                amrex::Abort(oss.str());
            }
        }
        auto ins = dom_by_lev.emplace(slev, std::move(res));
        return ins.first->second;
    };

    const auto& dom_res = get_dom_res(lev, plan.primary_eval_box);

    // Coarse-grained LES blocks for every a priori target + any extra LES-only coarse_blocks
    std::vector<std::pair<std::string, hoc_diag::HocSnapshotData>> coarse_list;
    std::map<std::string, size_t> target_les_idx;

    for (const auto& tgt : plan.apriori_targets) {
        const auto& lev_dom = get_dom_res(tgt.les_lev, tgt.eval_box);
        hoc_diag::HocSgs3D sgs3d;
        const bool have_sgs = make_sgs3d_for_level(tgt.les_lev, sgs3d);
        const amrex::MultiFab p_hse(base_state[tgt.les_lev], amrex::make_alias, BaseState::p0_comp, 1);
        auto blk_res = hoc_diag::compute_hoc_snapshot(
            time, geom[tgt.les_lev], zlevels_stag[tgt.les_lev],
            vars_new[tgt.les_lev][Vars::cons],
            vars_new[tgt.les_lev][Vars::xvel],
            vars_new[tgt.les_lev][Vars::yvel],
            vars_new[tgt.les_lev][Vars::zvel],
            &p_hse,
            solverChoice.moisture_indices,
            use_moisture,
            solverChoice.turbChoice[tgt.les_lev].use_tke,
            tgt.ref_ratio[0], tgt.ref_ratio[1],
            hoc_diag_cfg.qc_threshold,
            hoc_diag_cfg.var_floor,
            nullptr,
            tgt.eval_box,
            have_sgs ? &sgs3d : nullptr);
        if (hoc_diag_cfg.check_consistency && amrex::ParallelDescriptor::IOProcessor()) {
            auto csum = hoc_diag::verify_hoc_consistency(blk_res);
            auto dsum = hoc_diag::verify_coarse_decomposition(lev_dom, blk_res);
            if (!csum.all_passed || !dsum.all_passed) {
                std::ostringstream oss;
                oss << "ERF::write_hoc_diagnostics " << tgt.les_group
                    << " consistency failure at t=" << time << ":";
                for (const auto& f : csum.failures) { oss << " [" << f << "]"; }
                for (const auto& f : dsum.failures) { oss << " [" << f << "]"; }
                amrex::Abort(oss.str());
            }
        }
        target_les_idx[tgt.key] = coarse_list.size();
        coarse_list.emplace_back(tgt.les_group, std::move(blk_res));
    }

    for (const auto& eb : plan.extra_coarse_blocks) {
        const auto& lev_dom = get_dom_res(eb.les_lev, eb.eval_box);
        hoc_diag::HocSgs3D sgs3d;
        const bool have_sgs = make_sgs3d_for_level(eb.les_lev, sgs3d);
        const amrex::MultiFab p_hse(base_state[eb.les_lev], amrex::make_alias, BaseState::p0_comp, 1);
        auto blk_res = hoc_diag::compute_hoc_snapshot(
            time, geom[eb.les_lev], zlevels_stag[eb.les_lev],
            vars_new[eb.les_lev][Vars::cons],
            vars_new[eb.les_lev][Vars::xvel],
            vars_new[eb.les_lev][Vars::yvel],
            vars_new[eb.les_lev][Vars::zvel],
            &p_hse,
            solverChoice.moisture_indices,
            use_moisture,
            solverChoice.turbChoice[eb.les_lev].use_tke,
            eb.block_nx, eb.block_ny,
            hoc_diag_cfg.qc_threshold,
            hoc_diag_cfg.var_floor,
            nullptr,
            eb.eval_box,
            have_sgs ? &sgs3d : nullptr);
        if (hoc_diag_cfg.check_consistency && amrex::ParallelDescriptor::IOProcessor()) {
            auto csum = hoc_diag::verify_hoc_consistency(blk_res);
            auto dsum = hoc_diag::verify_coarse_decomposition(lev_dom, blk_res);
            if (!csum.all_passed || !dsum.all_passed) {
                std::ostringstream oss;
                oss << "ERF::write_hoc_diagnostics " << eb.group_name
                    << " consistency failure at t=" << time << ":";
                for (const auto& f : csum.failures) { oss << " [" << f << "]"; }
                for (const auto& f : dsum.failures) { oss << " [" << f << "]"; }
                amrex::Abort(oss.str());
            }
        }
        coarse_list.emplace_back(eb.group_name, std::move(blk_res));
    }

    // Colocated SHOC groups: /shoc_lev<C> (a posteriori) and /shoc_apriori* (a priori)
    std::vector<std::pair<std::string, hoc_diag::HocShocColumnData>> shoc_groups;
    std::unique_ptr<hoc_diag::HocSnapshotData> crse_resolved_snap;

    if (hoc_diag_cfg.shoc_compare) {
        if (lev == 0 || !native_shoc_driver[lev_crse]) {
            amrex::Abort("ERF::write_hoc_diagnostics: erf.hoc_shoc_compare requires erf.hoc_diag_level(s) > 0 "
                         "and erf.pbl_type = NATIVE_SHOC on crse_level=" + std::to_string(lev_crse));
        }
        auto shoc_aposteriori = hoc_diag::extract_shoc_column_data(
            time, plan.common_crse_box, geom[lev_crse], zlevels_stag[lev_crse],
            vars_new[lev_crse][Vars::cons],
            vars_new[lev_crse][Vars::xvel],
            vars_new[lev_crse][Vars::yvel],
            vars_new[lev_crse][Vars::zvel],
            *native_shoc_driver[lev_crse],
            solverChoice.moisture_indices,
            use_moisture,
            plan.primary_ref_ratio[0], plan.primary_ref_ratio[1], hoc_diag_cfg.diag_margin,
            /*include_tendencies=*/true,
            hoc_diag_cfg.var_floor);
        shoc_aposteriori.les_level = lev_crse;
        shoc_aposteriori.dx_eff_m  = static_cast<double>(geom[lev_crse].CellSize(0));
        shoc_aposteriori.dy_eff_m  = static_cast<double>(geom[lev_crse].CellSize(1));
        shoc_groups.emplace_back(plan.shoc_compare_group, std::move(shoc_aposteriori));

        // Coarse-level resolved moments over common_crse_box (for gray-zone total variance budget)
        const amrex::MultiFab p_hse_c(base_state[lev_crse], amrex::make_alias, BaseState::p0_comp, 1);
        crse_resolved_snap = std::make_unique<hoc_diag::HocSnapshotData>(
            hoc_diag::compute_hoc_snapshot(
                time, geom[lev_crse], zlevels_stag[lev_crse],
                vars_new[lev_crse][Vars::cons],
                vars_new[lev_crse][Vars::xvel],
                vars_new[lev_crse][Vars::yvel],
                vars_new[lev_crse][Vars::zvel],
                &p_hse_c,
                solverChoice.moisture_indices,
                use_moisture,
                solverChoice.turbChoice[lev_crse].use_tke,
                0, 0,
                hoc_diag_cfg.qc_threshold,
                hoc_diag_cfg.var_floor,
                nullptr,
                plan.common_crse_box,
                nullptr));
    } else if (lev == 0 && native_shoc_driver[0]) {
        auto shoc_single = hoc_diag::extract_shoc_column_data(
            time, geom[0].Domain(), geom[0], zlevels_stag[0],
            vars_new[0][Vars::cons],
            vars_new[0][Vars::xvel],
            vars_new[0][Vars::yvel],
            vars_new[0][Vars::zvel],
            *native_shoc_driver[0],
            solverChoice.moisture_indices,
            use_moisture,
            1, 1, 0,
            /*include_tendencies=*/true,
            hoc_diag_cfg.var_floor);
        shoc_single.les_level = 0;
        shoc_single.dx_eff_m  = static_cast<double>(geom[0].CellSize(0));
        shoc_single.dy_eff_m  = static_cast<double>(geom[0].CellSize(1));
        shoc_groups.emplace_back("shoc_lev0", std::move(shoc_single));
    }

    if (hoc_diag_cfg.shoc_apriori) {
        const bool is_shoc_carried = (hoc_diag_cfg.shoc_apriori_tke_source == "shoc_carried");
        int file_exists = 0;
        if (is_shoc_carried && !hoc_diag_initialized && !restart_chkfile.empty()) {
            if (amrex::ParallelDescriptor::IOProcessor()) {
                file_exists = amrex::FileSystem::Exists(hoc_diag_cfg.diag_file) ? 1 : 0;
            }
            amrex::ParallelDescriptor::Bcast(&file_exists, 1,
                                             amrex::ParallelDescriptor::IOProcessorNumber());
        }

        const bool apriori_nc_closed = (solverChoice.moisture_type != MoistureType::P3_Warm);
        for (const auto& tgt : plan.apriori_targets) {
            auto& drv_ptr = hoc_apriori_shoc_drivers[tgt.chk_name];
            if (!drv_ptr) {
                drv_ptr = std::make_unique<ShocDriver>(tgt.crse_lev, solverChoice);
            }
            const bool restored = hoc_apriori_carried_restored[tgt.chk_name];
            if (is_shoc_carried && !hoc_diag_initialized && !restart_chkfile.empty() &&
                !restored && file_exists) {
                amrex::Abort("ERF::write_hoc_diagnostics: restarting with "
                             "erf.hoc_shoc_apriori_tke_source=shoc_carried into existing '"
                             + hoc_diag_cfg.diag_file + "' requires " + tgt.chk_name
                             + " in the checkpoint; specify a new erf.hoc_diag_file for a cold a priori restart.");
            }

            const bool seed_les_tke = (hoc_diag_cfg.shoc_apriori_tke_source == "les_total")
                                   || (!hoc_diag_initialized && !restored);
            const bool use_ext_wthv = (hoc_diag_cfg.shoc_apriori_tke_source == "les_total");
            hoc_diag::HocSgs3D sgs3d;
            const bool have_sgs = make_sgs3d_for_level(tgt.les_lev, sgs3d);
            const auto& blk_snap = coarse_list[target_les_idx.at(tgt.key)].second;

            auto cg = hoc_diag::coarsen_les_state_to_crse_box(
                tgt.crse_box, tgt.ref_ratio, geom[tgt.les_lev],
                vars_new[tgt.les_lev][Vars::cons],
                vars_new[tgt.les_lev][Vars::xvel],
                vars_new[tgt.les_lev][Vars::yvel],
                vars_new[tgt.les_lev][Vars::zvel],
                have_sgs ? SFS_hfx3_lev[tgt.les_lev].get() : nullptr,
                (have_sgs && use_moisture) ? SFS_q1fx3_lev[tgt.les_lev].get() : nullptr,
                have_sgs ? Tau[tgt.les_lev][TauType::tau13].get() : nullptr,
                have_sgs ? Tau[tgt.les_lev][TauType::tau23].get() : nullptr,
                (tgt.use_crse_geom && z_phys_nd[tgt.crse_lev]) ? z_phys_nd[tgt.crse_lev].get() : nullptr,
                z_phys_nd[tgt.les_lev].get(),
                &blk_snap,
                seed_les_tke,
                /*has_crse_geom_override=*/tgt.use_crse_geom,
                tgt.use_crse_geom ? &geom[tgt.crse_lev] : nullptr);

            const double dt_eval = (dt[tgt.crse_lev] > 0.0) ? dt[tgt.crse_lev] : 1.0;
            drv_ptr->evaluate_diagnostic(
                cg.cons, cg.xvel, cg.yvel, cg.zvel,
                have_sgs ? &cg.tau13 : nullptr,
                have_sgs ? &cg.tau23 : nullptr,
                have_sgs ? &cg.hfx3  : nullptr,
                (have_sgs && use_moisture) ? &cg.q1fx3 : nullptr,
                &cg.wthv_seed,
                cg.z_phys_nd,
                cg.crse_geom,
                dt_eval,
                use_ext_wthv);

            auto shoc_apriori_data = hoc_diag::extract_shoc_column_data(
                time, tgt.crse_box, cg.crse_geom, zlevels_stag[tgt.les_lev],
                cg.cons, cg.xvel, cg.yvel, cg.zvel,
                *drv_ptr,
                solverChoice.moisture_indices,
                use_moisture,
                tgt.ref_ratio[0], tgt.ref_ratio[1], hoc_diag_cfg.diag_margin,
                /*include_tendencies=*/true,
                hoc_diag_cfg.var_floor,
                apriori_nc_closed);
            shoc_apriori_data.les_level = tgt.les_lev;
            shoc_apriori_data.dx_eff_m  = static_cast<double>(cg.crse_geom.CellSize(0));
            shoc_apriori_data.dy_eff_m  = static_cast<double>(cg.crse_geom.CellSize(1));
            shoc_groups.emplace_back(tgt.shoc_group, std::move(shoc_apriori_data));
        }
    }

    std::map<std::string, std::string> gattrs = {
        {"nx", std::to_string(dom_res.nx)},
        {"ny", std::to_string(dom_res.ny)},
        {"nz", std::to_string(dom_res.nz)},
        {"les_level", std::to_string(lev)},
        {"crse_level", std::to_string(lev_crse)},
        {"margin_crse", std::to_string(hoc_diag_cfg.diag_margin)},
        {"dx_m", std::to_string(static_cast<double>(geom[lev].CellSize(0)))},
        {"dy_m", std::to_string(static_cast<double>(geom[lev].CellSize(1)))},
        {"qc_threshold_kg_kg", std::to_string(static_cast<double>(hoc_diag_cfg.qc_threshold))},
        {"var_floor", std::to_string(static_cast<double>(hoc_diag_cfg.var_floor))},
    };
    if (plan.les_levels.size() > 1) {
        std::ostringstream lss;
        for (size_t i = 0; i < plan.les_levels.size(); ++i) {
            if (i > 0) { lss << ","; }
            lss << plan.les_levels[i];
        }
        gattrs["les_levels"] = lss.str();
    }
    if (hoc_diag_cfg.shoc_apriori) {
        gattrs["shoc_apriori_tke_source"] = hoc_diag_cfg.shoc_apriori_tke_source;
    }

    const bool is_first_write = !hoc_diag_initialized;
    const bool is_restart_write = is_first_write && !restart_chkfile.empty();
    const double cutoff_time = (hoc_restart_time >= 0.0) ? hoc_restart_time : time;
    hoc_diag::write_hoc_netcdf(
        hoc_diag_cfg.diag_file,
        dom_res,
        coarse_list,
        /*create_new=*/is_first_write && !is_restart_write,
        /*is_restart=*/is_restart_write,
        /*restart_time=*/cutoff_time,
        gattrs,
        shoc_groups,
        crse_resolved_snap.get(),
        plan.crse_resolved_group);
    hoc_diag_initialized = true;
#endif
}

void
ERF::reconcile_hoc_diagnostics_on_restart ()
{
#ifndef ERF_USE_NETCDF
    return;
#else
    if (!hoc_diag_cfg.enabled() || restart_chkfile.empty()) { return; }

    int file_exists = 0;
    if (amrex::ParallelDescriptor::IOProcessor()) {
        file_exists = amrex::FileSystem::Exists(hoc_diag_cfg.diag_file) ? 1 : 0;
    }
    amrex::ParallelDescriptor::Bcast(&file_exists, 1,
                                     amrex::ParallelDescriptor::IOProcessorNumber());
    if (!file_exists) { return; }

    amrex::Vector<amrex::IntVect> rr_vec;
    rr_vec.reserve(std::max(0, finest_level));
    for (int l = 0; l < finest_level; ++l) { rr_vec.push_back(refRatio(l)); }

    const auto plan = hoc_diag::build_hoc_evaluation_plan(
        hoc_diag_cfg, finest_level, geom, grids, rr_vec);

    // 1. Fail closed before touching disk if shoc_carried lacks ANY target's carried checkpoint.
    if (hoc_diag_cfg.shoc_apriori &&
        hoc_diag_cfg.shoc_apriori_tke_source == "shoc_carried") {
        for (const auto& tgt : plan.apriori_targets) {
            auto it = hoc_apriori_carried_restored.find(tgt.chk_name);
            if (it == hoc_apriori_carried_restored.end() || !it->second) {
                amrex::Abort("ERF::reconcile_hoc_diagnostics_on_restart: restarting with "
                             "erf.hoc_shoc_apriori_tke_source=shoc_carried into existing '"
                             + hoc_diag_cfg.diag_file + "' requires " + tgt.chk_name
                             + " in the checkpoint; specify a new erf.hoc_diag_file for a cold a priori restart.");
            }
        }
    }

    // 2. Build expected schema/footprint preflight matching ERF::write_hoc_diagnostics().
    const int lev      = plan.primary_les_lev;
    const int lev_crse = plan.crse_lev;
    const int nx = plan.primary_eval_box.length(0);
    const int ny = plan.primary_eval_box.length(1);
    const int nz = plan.primary_eval_box.length(2);

    hoc_diag::HocPreflightSpec spec;
    spec.zm.assign(static_cast<size_t>(nz + 1), 0.0);
    spec.zt.assign(static_cast<size_t>(nz), 0.0);
    if (static_cast<int>(zlevels_stag[lev].size()) >= nz + 1) {
        for (int k = 0; k <= nz; ++k) { spec.zm[k] = static_cast<double>(zlevels_stag[lev][k]); }
    } else {
        const double z0 = static_cast<double>(geom[lev].ProbLo(2));
        const double dz = static_cast<double>(geom[lev].CellSize(2));
        for (int k = 0; k <= nz; ++k) { spec.zm[k] = z0 + static_cast<double>(k) * dz; }
    }
    for (int k = 0; k < nz; ++k) { spec.zt[k] = 0.5 * (spec.zm[k] + spec.zm[k + 1]); }

    spec.global_attrs = {
        {"nx", std::to_string(nx)},
        {"ny", std::to_string(ny)},
        {"nz", std::to_string(nz)},
        {"les_level", std::to_string(lev)},
        {"crse_level", std::to_string(lev_crse)},
        {"margin_crse", std::to_string(hoc_diag_cfg.diag_margin)},
        {"dx_m", std::to_string(static_cast<double>(geom[lev].CellSize(0)))},
        {"dy_m", std::to_string(static_cast<double>(geom[lev].CellSize(1)))},
        {"qc_threshold_kg_kg", std::to_string(static_cast<double>(hoc_diag_cfg.qc_threshold))},
        {"var_floor", std::to_string(static_cast<double>(hoc_diag_cfg.var_floor))},
    };
    if (plan.les_levels.size() > 1) {
        std::ostringstream lss;
        for (size_t i = 0; i < plan.les_levels.size(); ++i) {
            if (i > 0) { lss << ","; }
            lss << plan.les_levels[i];
        }
        spec.global_attrs["les_levels"] = lss.str();
    }
    if (hoc_diag_cfg.shoc_apriori) {
        spec.global_attrs["shoc_apriori_tke_source"] = hoc_diag_cfg.shoc_apriori_tke_source;
    }

    auto make_blk_coords = [&](int slev, const amrex::Box& ebox, int bx_cells, int by_cells,
                               std::vector<double>& xb, std::vector<double>& yb) {
        const int enx = ebox.length(0);
        const int eny = ebox.length(1);
        if (bx_cells <= 0 || by_cells <= 0 || enx % bx_cells != 0 || eny % by_cells != 0) {
            amrex::Abort("ERF::reconcile_hoc_diagnostics_on_restart: coarse block shape does not divide eval_box");
        }
        const int nbx = enx / bx_cells;
        const int nby = eny / by_cells;
        const double x0 = static_cast<double>(geom[slev].ProbLo(0));
        const double y0 = static_cast<double>(geom[slev].ProbLo(1));
        const double dx_f = static_cast<double>(geom[slev].CellSize(0));
        const double dy_f = static_cast<double>(geom[slev].CellSize(1));
        xb.resize(static_cast<size_t>(nbx));
        yb.resize(static_cast<size_t>(nby));
        for (int bi = 0; bi < nbx; ++bi) {
            xb[bi] = x0 + (static_cast<double>(ebox.smallEnd(0)) + (static_cast<double>(bi) + 0.5) * static_cast<double>(bx_cells)) * dx_f;
        }
        for (int bj = 0; bj < nby; ++bj) {
            yb[bj] = y0 + (static_cast<double>(ebox.smallEnd(1)) + (static_cast<double>(bj) + 0.5) * static_cast<double>(by_cells)) * dy_f;
        }
    };

    for (const auto& tgt : plan.apriori_targets) {
        hoc_diag::HocPreflightCoarseGroup cg;
        cg.name = tgt.les_group;
        make_blk_coords(tgt.les_lev, tgt.eval_box, tgt.ref_ratio[0], tgt.ref_ratio[1], cg.x_blk, cg.y_blk);
        spec.coarse_groups.push_back(std::move(cg));
    }
    for (const auto& eb : plan.extra_coarse_blocks) {
        hoc_diag::HocPreflightCoarseGroup cg;
        cg.name = eb.group_name;
        make_blk_coords(eb.les_lev, eb.eval_box, eb.block_nx, eb.block_ny, cg.x_blk, cg.y_blk);
        spec.coarse_groups.push_back(std::move(cg));
    }

    auto make_shoc_coords = [&](const amrex::Box& sbox, const amrex::Geometry& sgeom,
                                std::vector<double>& xb, std::vector<double>& yb) {
        const int nbx = sbox.length(0);
        const int nby = sbox.length(1);
        const double x0 = static_cast<double>(sgeom.ProbLo(0));
        const double y0 = static_cast<double>(sgeom.ProbLo(1));
        const double dx_c = static_cast<double>(sgeom.CellSize(0));
        const double dy_c = static_cast<double>(sgeom.CellSize(1));
        xb.resize(static_cast<size_t>(nbx));
        yb.resize(static_cast<size_t>(nby));
        for (int bi = 0; bi < nbx; ++bi) {
            xb[bi] = x0 + (static_cast<double>(sbox.smallEnd(0) + bi) + 0.5) * dx_c;
        }
        for (int bj = 0; bj < nby; ++bj) {
            yb[bj] = y0 + (static_cast<double>(sbox.smallEnd(1) + bj) + 0.5) * dy_c;
        }
    };

    if (hoc_diag_cfg.shoc_compare) {
        hoc_diag::HocPreflightShocGroup sh;
        sh.name = plan.shoc_compare_group;
        sh.crse_ilo = plan.common_crse_box.smallEnd(0);
        sh.crse_jlo = plan.common_crse_box.smallEnd(1);
        sh.ref_ratio_x = plan.primary_ref_ratio[0];
        sh.ref_ratio_y = plan.primary_ref_ratio[1];
        sh.margin_crse = hoc_diag_cfg.diag_margin;
        sh.les_level = lev_crse;
        sh.dx_eff_m = static_cast<double>(geom[lev_crse].CellSize(0));
        sh.dy_eff_m = static_cast<double>(geom[lev_crse].CellSize(1));
        sh.include_tendencies = true;
        make_shoc_coords(plan.common_crse_box, geom[lev_crse], sh.x_blk, sh.y_blk);
        spec.shoc_groups.push_back(std::move(sh));
        spec.has_crse_resolved = true;
        spec.crse_resolved_group = plan.crse_resolved_group;
    } else if (lev == 0 && native_shoc_driver[0]) {
        const amrex::Box dom0 = geom[0].Domain();
        hoc_diag::HocPreflightShocGroup sh;
        sh.name = "shoc_lev0";
        sh.crse_ilo = dom0.smallEnd(0);
        sh.crse_jlo = dom0.smallEnd(1);
        sh.ref_ratio_x = 1;
        sh.ref_ratio_y = 1;
        sh.margin_crse = 0;
        sh.les_level = 0;
        sh.dx_eff_m = static_cast<double>(geom[0].CellSize(0));
        sh.dy_eff_m = static_cast<double>(geom[0].CellSize(1));
        sh.include_tendencies = true;
        make_shoc_coords(dom0, geom[0], sh.x_blk, sh.y_blk);
        spec.shoc_groups.push_back(std::move(sh));
    }

    if (hoc_diag_cfg.shoc_apriori) {
        for (const auto& tgt : plan.apriori_targets) {
            hoc_diag::HocPreflightShocGroup sh;
            sh.name = tgt.shoc_group;
            sh.crse_ilo = tgt.crse_box.smallEnd(0);
            sh.crse_jlo = tgt.crse_box.smallEnd(1);
            sh.ref_ratio_x = tgt.ref_ratio[0];
            sh.ref_ratio_y = tgt.ref_ratio[1];
            sh.margin_crse = hoc_diag_cfg.diag_margin;
            sh.les_level = tgt.les_lev;
            sh.dx_eff_m = tgt.dx_eff_m;
            sh.dy_eff_m = tgt.dy_eff_m;
            sh.include_tendencies = true;
            if (tgt.use_crse_geom) {
                make_shoc_coords(tgt.crse_box, geom[tgt.crse_lev], sh.x_blk, sh.y_blk);
            } else {
                make_blk_coords(tgt.les_lev, tgt.eval_box, tgt.ref_ratio[0], tgt.ref_ratio[1], sh.x_blk, sh.y_blk);
            }
            spec.shoc_groups.push_back(std::move(sh));
        }
    }

    // 3. Validate existing NetCDF file strictly BEFORE any on-disk truncation/rewrite.
    hoc_diag::validate_hoc_netcdf_preflight(hoc_diag_cfg.diag_file, spec);
    hoc_diag::reconcile_hoc_netcdf_on_restart(hoc_diag_cfg.diag_file, hoc_restart_time);
#endif
}
