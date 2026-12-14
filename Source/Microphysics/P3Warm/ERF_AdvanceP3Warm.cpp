#include "ERF_P3Warm.H"
#include "ERF_TileNoZ.H"

#include <AMReX_Arena.H>
#include <AMReX_Gpu.H>

using namespace amrex;

namespace {

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real four_node_z_avg_p3 (const Array4<const Real>& z, int i, int j, int k) noexcept
{
    return Real(0.25) * (z(i  ,j  ,k) +
                         z(i+1,j  ,k) +
                         z(i  ,j+1,k) +
                         z(i+1,j+1,k));
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void sediment_single_column_2m (int i, int j, int klo, int khi,
                                bool is_rain,
                                bool apply_shoc_aerosol_cap,
                                bool has_ground,
                                bool has_top_inflow,
                                Real top_inflow_q,
                                Real top_inflow_n,
                                Real dt,
                                const Array4<Real>& q_arr,
                                const Array4<Real>& n_arr,
                                const Array4<const Real>& rho_arr,
                                const Array4<const Real>& tabs_arr,
                                const Array4<const Real>& dz_arr,
                                const Array4<const Real>& fc_arr,
                                const Array4<Real>& vq_arr,
                                const Array4<Real>& vn_arr,
                                const Array4<Real>& fq_arr,
                                const Array4<Real>& fn_arr,
                                const Array4<Real>& sed_down,
                                int sed_q_comp,
                                int sed_n_comp,
                                const erf_p3_warm::P3RainTableView& table,
                                const erf_p3_warm::P3WarmOptions& opts,
                                Real& accum_surface_mass_out) noexcept
{
    accum_surface_mass_out = Real(0.0);
    Real dt_left = dt;
    int substeps = 0;

    while (dt_left > Real(1.0e-12) && substeps < 10000) {
        Real co_max = Real(0.0);
        for (int k = klo; k <= khi; ++k) {
            const Real qk = q_arr(i,j,k);
            if (qk < erf_p3_warm::qsmall) {
                vq_arr(i,j,k) = Real(0.0);
                vn_arr(i,j,k) = Real(0.0);
                continue;
            }
            Real vq = Real(0.0);
            Real vn = Real(0.0);
            if (is_rain) {
                const erf_p3_warm::P3GammaPSD psd = erf_p3_warm::diagnose_rain_psd(
                    qk, n_arr(i,j,k), opts.rain_shape, table);
                n_arr(i,j,k) = psd.corrected_N;
                erf_p3_warm::compute_rain_fall_speeds(psd, rho_arr(i,j,k), table, vq, vn);
            } else {
                const Real fc = fc_arr(i,j,k);
                const Real nc_in = apply_shoc_aerosol_cap
                    ? erf_p3_warm::enforce_shoc_nc_aerosol_bound(n_arr(i,j,k), fc, opts)
                    : n_arr(i,j,k);
                const erf_p3_warm::P3GammaPSD psd = erf_p3_warm::diagnose_cloud_psd(
                    qk, nc_in, rho_arr(i,j,k), fc);
                n_arr(i,j,k) = psd.corrected_N;
                erf_p3_warm::compute_cloud_fall_speeds(psd, tabs_arr(i,j,k), vq, vn);
            }
            vq_arr(i,j,k) = vq;
            vn_arr(i,j,k) = vn;
            const Real vmax = amrex::max(vq, vn);
            const Real co = vmax * dt_left / amrex::max(dz_arr(i,j,k), Real(1.0e-12));
            co_max = amrex::max(co_max, co);
        }

        const int n_remaining = amrex::max(1, static_cast<int>(co_max + Real(1.0)));
        const Real dt_sub = amrex::min(dt_left, dt_left / static_cast<Real>(n_remaining));
        const Real sub_frac = dt_sub / dt;

        for (int k = klo; k <= khi; ++k) {
            fq_arr(i,j,k) = rho_arr(i,j,k) * q_arr(i,j,k) * vq_arr(i,j,k);
            fn_arr(i,j,k) = rho_arr(i,j,k) * n_arr(i,j,k) * vn_arr(i,j,k);
        }

        const Real fq_top_in = has_top_inflow ? (top_inflow_q * sub_frac / dt_sub) : Real(0.0);
        const Real fn_top_in = has_top_inflow ? (top_inflow_n * sub_frac / dt_sub) : Real(0.0);

        for (int k = klo; k <= khi; ++k) {
            const Real fq_up = (k < khi) ? fq_arr(i,j,k+1) : fq_top_in;
            const Real fn_up = (k < khi) ? fn_arr(i,j,k+1) : fn_top_in;
            const Real fq_dn = fq_arr(i,j,k);
            const Real fn_dn = fn_arr(i,j,k);
            const Real inv_rhodz = dt_sub / amrex::max(rho_arr(i,j,k) * dz_arr(i,j,k), Real(1.0e-30));

            q_arr(i,j,k) = amrex::max(Real(0.0), q_arr(i,j,k) + inv_rhodz * (fq_up - fq_dn));
            n_arr(i,j,k) = amrex::max(Real(0.0), n_arr(i,j,k) + inv_rhodz * (fn_up - fn_dn));

            sed_down(i,j,k,sed_q_comp) += fq_dn * dt_sub;
            sed_down(i,j,k,sed_n_comp) += fn_dn * dt_sub;
        }

        if (has_top_inflow) {
            sed_down(i,j,khi+1,sed_q_comp) += top_inflow_q * sub_frac;
            sed_down(i,j,khi+1,sed_n_comp) += top_inflow_n * sub_frac;
        }
        if (has_ground) {
            accum_surface_mass_out += fq_arr(i,j,klo) * dt_sub;
        }

        dt_left -= dt_sub;
        ++substeps;
    }
}

} // namespace

void
P3Warm::Apply_Shoc_Cloud_Number_Closure (MultiFab& cons,
                                         const MultiFab* base_state,
                                         const ShocMicrophysicsContext& ctx,
                                         const Real& dt_shoc)
{
    if (m_do_cond || dt_shoc <= Real(0.0)) {
        return;
    }

    assert_base_state_available(base_state);
    const bool use_anelastic_ref_p = m_use_anelastic_reference_pressure;
    const Real rdOcp = m_rdOcp;
    const erf_p3_warm::P3WarmOptions opts = m_opts;
    const erf_p3_warm::P3RainTableView table = rain_table_view();
    const bool has_shoc_fields = (ctx.cldfrac != nullptr)
                              && (ctx.cond_rate != nullptr)
                              && (ctx.w_sec != nullptr);
    const bool has_shoc_evap   = (ctx.evap_rate != nullptr);

    for (MFIter mfi(cons, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const Box& bx = mfi.tilebox();
        auto states        = cons.array(mfi);
        const auto base    = base_state ? base_state->const_array(mfi) : Array4<const Real>{};
        const auto cf_arr  = has_shoc_fields ? ctx.cldfrac->const_array(mfi)   : Array4<const Real>{};
        const auto cnd_arr = has_shoc_fields ? ctx.cond_rate->const_array(mfi) : Array4<const Real>{};
        const auto evp_arr = has_shoc_evap   ? ctx.evap_rate->const_array(mfi) : Array4<const Real>{};
        const auto wsc_arr = has_shoc_fields ? ctx.w_sec->const_array(mfi)     : Array4<const Real>{};

        auto ncnuc_arr  = mic_fab_vars[MicVar_P3Warm::p3_ncnuc]->array(mfi);
        auto ncevp_arr  = mic_fab_vars[MicVar_P3Warm::p3_ncevp]->array(mfi);
        auto excess_arr = mic_fab_vars[MicVar_P3Warm::p3_nc_psd_excess]->array(mfi);

        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            const Real rho_val = states(i,j,k,Rho_comp);
            const Real rho_th  = states(i,j,k,RhoTheta_comp);
            const Real qv_val  = amrex::max(Real(0.0), states(i,j,k,RhoQ1_comp) / rho_val);
            const Real qc_val  = amrex::max(Real(0.0), states(i,j,k,RhoQ2_comp) / rho_val);
            const Real nc_raw  = amrex::max(Real(0.0), states(i,j,k,RhoQ4_comp) / rho_val);

            erf_p3_warm::P3ShocCellContext shoc_cell;
            shoc_cell.shoc_active     = true;
            shoc_cell.has_shoc_fields = has_shoc_fields;
            if (has_shoc_fields) {
                shoc_cell.cldfrac   = cf_arr(i,j,k);
                shoc_cell.shoc_cond = cnd_arr(i,j,k);
                shoc_cell.shoc_evap = has_shoc_evap ? evp_arr(i,j,k) : Real(0.0);
                shoc_cell.w_sec     = wsc_arr(i,j,k);
            }
            const Real fc = erf_p3_warm::effective_cloud_fraction(shoc_cell, opts);
            const bool prescribed_nc = erf_p3_warm::use_prescribed_cloud_number(shoc_cell, opts);

            if (qc_val < erf_p3_warm::qsmall) {
                states(i,j,k,RhoQ4_comp) = Real(0.0);
                ncnuc_arr(i,j,k)  = Real(0.0);
                ncevp_arr(i,j,k)  = Real(0.0);
                excess_arr(i,j,k) = Real(0.0);
                return;
            }

            Real nc_new = nc_raw;
            Real ncnuc  = Real(0.0);
            Real ncevp  = Real(0.0);

            if (prescribed_nc) {
                nc_new = erf_p3_warm::prescribed_nc_mixing_ratio(opts.prescribed_nc_cm3, rho_val, fc);
            } else {
                const Real p0_val = use_anelastic_ref_p
                    ? base(i,j,k,BaseState::p0_comp) : Real(0.0);
                const MicrophysicsThermoState thermo = diagnose_microphysics_thermo_state(
                    rho_val, rho_th, qv_val, rdOcp, use_anelastic_ref_p, p0_val);
                const Real T_val = thermo.temperature;
                const Real p_val = thermo.pressure_pa;
                const Real es    = erf_p3_warm::polysvp1(T_val, false);
                const Real qvs   = erf_p3_warm::epsilon * es / amrex::max(Real(1.0e-3), p_val - es);
                const Real sup   = qv_val / qvs - Real(1.0);

                // Cap pre-existing diffused nc to aerosol reservoir before evaluating sources.
                const Real nc_capped = erf_p3_warm::enforce_shoc_nc_aerosol_bound(nc_raw, fc, opts);

                // Evaluate zero-droplet activation trigger on pre-projection nc_capped.
                ncnuc = erf_p3_warm::compute_shoc_subgrid_activation(
                    qc_val, nc_capped, nc_capped, T_val, p_val, es, sup,
                    fc, shoc_cell.shoc_cond, shoc_cell.w_sec, dt_shoc, opts);
                ncevp = erf_p3_warm::compute_shoc_evap_number_sink(
                    qc_val, nc_capped, shoc_cell.shoc_evap, dt_shoc);

                const Real nc_avail = nc_capped / dt_shoc + ncnuc;
                ncevp = amrex::min(ncevp, amrex::max(Real(0.0), nc_avail));
                nc_new = amrex::max(Real(0.0), nc_capped + (ncnuc - ncevp) * dt_shoc);
                nc_new = erf_p3_warm::enforce_shoc_nc_aerosol_bound(nc_new, fc, opts);
            }

            // Enforce P3 cloud PSD realizability and explicitly diagnose any aerosol-cap excess.
            erf_p3_warm::P3WarmState tmp;
            tmp.qc = qc_val;
            tmp.nc = nc_new;
            const erf_p3_warm::P3PSDProjection proj = erf_p3_warm::project_state_to_psd_realizable(
                tmp, rho_val, opts.rain_shape, table, fc);
            erf_p3_warm::P3PSDProjection proj_diag = proj;
            erf_p3_warm::record_cloud_aerosol_excess(proj_diag, fc, opts, !prescribed_nc);

            states(i,j,k,RhoQ4_comp) = rho_val * proj_diag.state.nc;
            ncnuc_arr(i,j,k)  = ncnuc;
            ncevp_arr(i,j,k)  = ncevp;
            excess_arr(i,j,k) = proj_diag.cloud_aerosol_excess_nc;
        });
    }

    m_shoc_nc_closure_applied = true;
}

void
P3Warm::Advance (const Real& dt_advance,
                 const SolverChoice& solverChoice)
{
    m_sed.reset(dt_advance);

    if (!m_columns.needs_gather()) {
        AdvanceColumns(dt_advance, solverChoice);
        return;
    }

    amrex::Array<FabPtr, MicVar_P3Warm::NumVars> saved;
    m_columns.gather(mic_fab_vars, saved);
    auto z_phys_nd_saved = m_z_phys_nd;
    auto z_phys_nd_col   = m_columns.gather_nodal(m_z_phys_nd);
    m_z_phys_nd          = z_phys_nd_col.get();

    auto sed_saved = m_sed.down;
    m_sed.down     = m_columns.gather_one(*sed_saved);

    const MultiFab* inflow_saved = m_sed_inflow;
    FabPtr inflow_col = inflow_saved ? m_columns.gather_one(*inflow_saved) : FabPtr{};
    m_sed_inflow = inflow_col.get();

    const ShocMicrophysicsContext shoc_saved = m_shoc_ctx;
    FabPtr shoc_cldfrac_col = shoc_saved.cldfrac   ? m_columns.gather_one(*shoc_saved.cldfrac)   : FabPtr{};
    FabPtr shoc_cond_col    = shoc_saved.cond_rate ? m_columns.gather_one(*shoc_saved.cond_rate) : FabPtr{};
    FabPtr shoc_evap_col    = shoc_saved.evap_rate ? m_columns.gather_one(*shoc_saved.evap_rate) : FabPtr{};
    FabPtr shoc_wsec_col    = shoc_saved.w_sec     ? m_columns.gather_one(*shoc_saved.w_sec)     : FabPtr{};
    FabPtr shoc_eps_col     = shoc_saved.eps_diss  ? m_columns.gather_one(*shoc_saved.eps_diss)  : FabPtr{};
    m_shoc_ctx.cldfrac   = shoc_cldfrac_col.get();
    m_shoc_ctx.cond_rate = shoc_cond_col.get();
    m_shoc_ctx.evap_rate = shoc_evap_col.get();
    m_shoc_ctx.w_sec     = shoc_wsec_col.get();
    m_shoc_ctx.eps_diss  = shoc_eps_col.get();

    AdvanceColumns(dt_advance, solverChoice);

    sed_saved->ParallelCopy(*m_sed.down, 0, 0, m_sed.down->nComp());
    m_sed.down   = sed_saved;
    m_sed_inflow = inflow_saved;
    m_shoc_ctx   = shoc_saved;
    m_z_phys_nd  = z_phys_nd_saved;
    m_columns.scatter(mic_fab_vars, saved);
}

void
P3Warm::AdvanceColumns (const Real& dt_advance,
                        const SolverChoice& /*solverChoice*/)
{
    if (dt_advance <= Real(0.0)) {
        return;
    }

    m_dt = dt_advance;
    const Real dt = dt_advance;
    const bool shoc_active = !m_do_cond;
    const bool shoc_nc_already_applied = shoc_active && m_shoc_nc_closure_applied;
    const bool has_shoc_fields = (m_shoc_ctx.cldfrac != nullptr)
                              && (m_shoc_ctx.cond_rate != nullptr)
                              && (m_shoc_ctx.w_sec != nullptr);
    const bool has_shoc_evap = (m_shoc_ctx.evap_rate != nullptr);
    const bool has_eps_diss  = (m_shoc_ctx.eps_diss != nullptr);
    const bool eps_is_rho_w  = m_shoc_ctx.eps_diss_is_rho_weighted;
    const bool use_anelastic_ref_p = m_use_anelastic_reference_pressure;
    const Real rdOcp = m_rdOcp;
    const erf_p3_warm::P3WarmOptions opts = m_opts;
    const erf_p3_warm::P3RainTableView table = rain_table_view();
    const int dom_klo = m_geom.Domain().smallEnd(2);
    const Real dz_geom = m_geom.CellSize(2);
    const bool has_z_phys = (m_z_phys_nd != nullptr);
    const bool has_inflow = (m_sed_inflow != nullptr);
    const int inflow_flag_comp = m_sed.inflow_flag_comp();

    for (MFIter mfi(*mic_fab_vars[MicVar_P3Warm::qc], TileNoZ()); mfi.isValid(); ++mfi) {
        const Box& bx = mfi.tilebox();
        const int klo = bx.smallEnd(2);
        const int khi = bx.bigEnd(2);
        const bool has_ground = (klo == dom_klo);

        auto rho_arr   = mic_fab_vars[MicVar_P3Warm::rho]->array(mfi);
        auto theta_arr = mic_fab_vars[MicVar_P3Warm::theta]->array(mfi);
        auto tabs_arr  = mic_fab_vars[MicVar_P3Warm::tabs]->array(mfi);
        auto pres_arr  = mic_fab_vars[MicVar_P3Warm::pres]->array(mfi);
        auto qv_arr    = mic_fab_vars[MicVar_P3Warm::qv]->array(mfi);
        auto qc_arr    = mic_fab_vars[MicVar_P3Warm::qc]->array(mfi);
        auto qr_arr    = mic_fab_vars[MicVar_P3Warm::qr]->array(mfi);
        auto nc_arr    = mic_fab_vars[MicVar_P3Warm::nc]->array(mfi);
        auto nr_arr    = mic_fab_vars[MicVar_P3Warm::nr]->array(mfi);
        auto rain_acc  = mic_fab_vars[MicVar_P3Warm::rain_accum]->array(mfi);
        auto qccon_arr = mic_fab_vars[MicVar_P3Warm::p3_qccon]->array(mfi);
        auto qcevp_arr = mic_fab_vars[MicVar_P3Warm::p3_qcevp]->array(mfi);
        auto qrevp_arr = mic_fab_vars[MicVar_P3Warm::p3_qrevp]->array(mfi);
        auto qcaut_arr = mic_fab_vars[MicVar_P3Warm::p3_qcaut]->array(mfi);
        auto qcacc_arr = mic_fab_vars[MicVar_P3Warm::p3_qcacc]->array(mfi);
        auto ncnuc_arr = mic_fab_vars[MicVar_P3Warm::p3_ncnuc]->array(mfi);
        auto ncevp_arr = mic_fab_vars[MicVar_P3Warm::p3_ncevp]->array(mfi);
        auto nrevp_arr = mic_fab_vars[MicVar_P3Warm::p3_nrevp]->array(mfi);
        auto nrslf_arr = mic_fab_vars[MicVar_P3Warm::p3_nrslf]->array(mfi);
        auto excess_arr = mic_fab_vars[MicVar_P3Warm::p3_nc_psd_excess]->array(mfi);

        auto sed_down = m_sed.down->array(mfi);
        const auto inflow_arr = has_inflow ? m_sed_inflow->const_array(mfi) : Array4<const Real>{};
        const auto z_nd_arr   = has_z_phys ? m_z_phys_nd->const_array(mfi)  : Array4<const Real>{};

        const auto cldfrac_arr = has_shoc_fields ? m_shoc_ctx.cldfrac->const_array(mfi)   : Array4<const Real>{};
        const auto cond_arr    = has_shoc_fields ? m_shoc_ctx.cond_rate->const_array(mfi) : Array4<const Real>{};
        const auto evap_arr    = has_shoc_evap   ? m_shoc_ctx.evap_rate->const_array(mfi) : Array4<const Real>{};
        const auto wsec_arr    = has_shoc_fields ? m_shoc_ctx.w_sec->const_array(mfi)     : Array4<const Real>{};
        const auto eps_arr     = has_eps_diss    ? m_shoc_ctx.eps_diss->const_array(mfi)  : Array4<const Real>{};

        FArrayBox dz_fab(bx, 1, The_Async_Arena());
        FArrayBox fc_fab(bx, 1, The_Async_Arena());
        FArrayBox vq_fab(bx, 1, The_Async_Arena());
        FArrayBox vn_fab(bx, 1, The_Async_Arena());
        FArrayBox fq_fab(bx, 1, The_Async_Arena());
        FArrayBox fn_fab(bx, 1, The_Async_Arena());

        auto dz_arr = dz_fab.array();
        auto fc_arr = fc_fab.array();
        auto vq_arr = vq_fab.array();
        auto vn_arr = vn_fab.array();
        auto fq_arr = fq_fab.array();
        auto fn_arr = fn_fab.array();

        // Stage 1: local warm-rain process stage (stops before final PSD projection,
        // matching p3lab's column composition order).
        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            dz_arr(i,j,k) = has_z_phys
                ? (four_node_z_avg_p3(z_nd_arr, i, j, k + 1) - four_node_z_avg_p3(z_nd_arr, i, j, k))
                : dz_geom;

            erf_p3_warm::P3ShocCellContext shoc_cell;
            shoc_cell.shoc_active           = shoc_active;
            shoc_cell.has_shoc_fields       = has_shoc_fields;
            shoc_cell.apply_shoc_nc_sources = !shoc_nc_already_applied;
            if (has_shoc_fields) {
                shoc_cell.cldfrac   = cldfrac_arr(i,j,k);
                shoc_cell.shoc_cond = cond_arr(i,j,k);
                shoc_cell.shoc_evap = has_shoc_evap ? evap_arr(i,j,k) : Real(0.0);
                shoc_cell.w_sec     = wsec_arr(i,j,k);
            }
            if (has_eps_diss) {
                const Real eps_raw = eps_arr(i,j,k);
                shoc_cell.eps_diss = amrex::max(
                    Real(0.0),
                    eps_is_rho_w ? (eps_raw / amrex::max(rho_arr(i,j,k), Real(1.0e-12))) : eps_raw);
            }
            fc_arr(i,j,k) = erf_p3_warm::effective_cloud_fraction(shoc_cell, opts);

            const Real p_val    = pres_arr(i,j,k);
            const Real exner_p3 = erf_p3_warm::exner_from_p(p_val);

            // Convert host-diagnosed temperature tabs into P3's reference theta so P3's
            // internal thermodynamics sees the exact ERF temperature regardless of host
            // c_p / anelastic vs. compressible EOS.
            erf_p3_warm::P3WarmState st;
            st.qv    = amrex::max(Real(0.0), qv_arr(i,j,k));
            st.qc    = amrex::max(Real(0.0), qc_arr(i,j,k));
            st.nc    = amrex::max(Real(0.0), nc_arr(i,j,k));
            st.qr    = amrex::max(Real(0.0), qr_arr(i,j,k));
            st.nr    = amrex::max(Real(0.0), nr_arr(i,j,k));
            st.p     = p_val;
            st.theta = tabs_arr(i,j,k) / exner_p3;

            erf_p3_warm::P3HostForcing host;
            host.qv_old           = st.qv;
            host.theta_old        = st.theta;
            host.rho_current      = rho_arr(i,j,k);
            host.has_rho_override = true;

            const erf_p3_warm::P3LocalProcessResult local = erf_p3_warm::warm_rain_local_process_stage(
                st, dt, host, table, opts, shoc_cell, /*is_first_step=*/false);

            const erf_p3_warm::P3WarmState& s_out = local.state_after_local_cleanup;
            const Real tabs_new = s_out.theta * exner_p3;
            qv_arr(i,j,k)    = s_out.qv;
            qc_arr(i,j,k)    = s_out.qc;
            nc_arr(i,j,k)    = s_out.nc;
            qr_arr(i,j,k)    = s_out.qr;
            nr_arr(i,j,k)    = s_out.nr;
            tabs_arr(i,j,k)  = tabs_new;
            theta_arr(i,j,k) = p3_host_theta_from_T_p(tabs_new, p_val, rdOcp, use_anelastic_ref_p);

            qccon_arr(i,j,k) = local.constrained_rates.qccon;
            qcevp_arr(i,j,k) = local.constrained_rates.qcevp;
            qrevp_arr(i,j,k) = local.constrained_rates.qrevp;
            qcaut_arr(i,j,k) = local.constrained_rates.qcaut;
            qcacc_arr(i,j,k) = local.constrained_rates.qcacc;
            if (!shoc_nc_already_applied) {
                ncnuc_arr(i,j,k) = local.constrained_rates.ncnuc;
                ncevp_arr(i,j,k) = local.constrained_rates.ncevp;
            }
            nrevp_arr(i,j,k) = local.constrained_rates.nrevp;
            nrslf_arr(i,j,k) = local.constrained_rates.nrslf;
        });

        // Stage 2 & 3: cloud sedimentation, then rain sedimentation.
        if (opts.do_sedimentation) {
            const bool sed_aerosol_cap =
                shoc_active && (opts.shoc_nc_mode == erf_p3_warm::P3ShocCloudNumberMode::Prognostic)
                && !opts.prescribe_nc;
            const Box xy_box = makeSlab(bx, 2, klo);
            ParallelFor(xy_box, [=] AMREX_GPU_DEVICE (int i, int j, int) noexcept
            {
                const bool col_top_inflow = has_inflow && (inflow_arr(i,j,khi+1,inflow_flag_comp) > Real(0.5));
                const Real in_qc = col_top_inflow ? inflow_arr(i,j,khi+1,P3WarmSed::qc) : Real(0.0);
                const Real in_qr = col_top_inflow ? inflow_arr(i,j,khi+1,P3WarmSed::qr) : Real(0.0);
                const Real in_nc = col_top_inflow ? inflow_arr(i,j,khi+1,P3WarmSed::nc) : Real(0.0);
                const Real in_nr = col_top_inflow ? inflow_arr(i,j,khi+1,P3WarmSed::nr) : Real(0.0);

                Real cloud_sfc_mass = Real(0.0);
                sediment_single_column_2m(
                    i, j, klo, khi, /*is_rain=*/false, sed_aerosol_cap, has_ground, col_top_inflow, in_qc, in_nc, dt,
                    qc_arr, nc_arr, rho_arr, tabs_arr, dz_arr, fc_arr,
                    vq_arr, vn_arr, fq_arr, fn_arr, sed_down, P3WarmSed::qc, P3WarmSed::nc,
                    table, opts, cloud_sfc_mass);

                Real rain_sfc_mass = Real(0.0);
                sediment_single_column_2m(
                    i, j, klo, khi, /*is_rain=*/true, /*apply_shoc_aerosol_cap=*/false, has_ground, col_top_inflow, in_qr, in_nr, dt,
                    qr_arr, nr_arr, rho_arr, tabs_arr, dz_arr, fc_arr,
                    vq_arr, vn_arr, fq_arr, fn_arr, sed_down, P3WarmSed::qr, P3WarmSed::nr,
                    table, opts, rain_sfc_mass);

                if (has_ground) {
                    // Convert [kg m^-2] to liquid-water depth [mm] using rho_w = 1000 kg m^-3.
                    const Real precip_mm = (cloud_sfc_mass + rain_sfc_mass)
                                         * (Real(1000.0) / erf_p3_warm::rho_w);
                    rain_acc(i,j,klo) += precip_mm;
                }
            });
        }

        // Stage 4 & 5: final tiny-state cleanup and final PSD realizability projection.
        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            erf_p3_warm::P3ShocCellContext shoc_cell;
            shoc_cell.shoc_active     = shoc_active;
            shoc_cell.has_shoc_fields = has_shoc_fields;
            if (has_shoc_fields) {
                shoc_cell.cldfrac   = cldfrac_arr(i,j,k);
                shoc_cell.shoc_cond = cond_arr(i,j,k);
                shoc_cell.w_sec     = wsec_arr(i,j,k);
            }
            const Real fc = fc_arr(i,j,k);
            const bool prescribed_nc = erf_p3_warm::use_prescribed_cloud_number(shoc_cell, opts);
            const Real p_val    = pres_arr(i,j,k);
            const Real exner_p3 = erf_p3_warm::exner_from_p(p_val);

            erf_p3_warm::P3WarmState st;
            st.qv    = amrex::max(Real(0.0), qv_arr(i,j,k));
            st.qc    = amrex::max(Real(0.0), qc_arr(i,j,k));
            st.nc    = amrex::max(Real(0.0), nc_arr(i,j,k));
            st.qr    = amrex::max(Real(0.0), qr_arr(i,j,k));
            st.nr    = amrex::max(Real(0.0), nr_arr(i,j,k));
            st.p     = p_val;
            st.theta = tabs_arr(i,j,k) / exner_p3;

            st = erf_p3_warm::postprocess_cleanup(st);
            if (prescribed_nc) {
                st.nc = (st.qc >= erf_p3_warm::qsmall)
                    ? erf_p3_warm::prescribed_nc_mixing_ratio(opts.prescribed_nc_cm3, rho_arr(i,j,k), fc)
                    : Real(0.0);
            } else if (shoc_active && st.qc >= erf_p3_warm::qsmall) {
                st.nc = erf_p3_warm::enforce_shoc_nc_aerosol_bound(st.nc, fc, opts);
            }

            erf_p3_warm::P3PSDProjection proj = erf_p3_warm::project_state_to_psd_realizable(
                st, rho_arr(i,j,k), opts.rain_shape, table, fc);
            erf_p3_warm::record_cloud_aerosol_excess(
                proj, fc, opts, shoc_active && !prescribed_nc);

            const Real tabs_final = proj.state.theta * exner_p3;
            qv_arr(i,j,k)     = proj.state.qv;
            qc_arr(i,j,k)     = proj.state.qc;
            nc_arr(i,j,k)     = proj.state.nc;
            qr_arr(i,j,k)     = proj.state.qr;
            nr_arr(i,j,k)     = proj.state.nr;
            tabs_arr(i,j,k)   = tabs_final;
            theta_arr(i,j,k)  = p3_host_theta_from_T_p(tabs_final, p_val, rdOcp, use_anelastic_ref_p);
            excess_arr(i,j,k) = proj.cloud_aerosol_excess_nc;
        });

        Gpu::streamSynchronize();
    }

    m_shoc_nc_closure_applied = false;
}
