#ifndef ERF_P3_WARM_H_
#define ERF_P3_WARM_H_

#include <memory>
#include <string>
#include <vector>

#include <AMReX_Array.H>
#include <AMReX_FArrayBox.H>
#include <AMReX_Geometry.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_MultiFabUtil.H>

#include "ERF_Constants.H"
#include "ERF_DataStruct.H"
#include "ERF_IndexDefines.H"
#include "ERF_MicrophysicsColumns.H"
#include "ERF_MicrophysicsConstants.H"
#include "ERF_MicrophysicsUtils.H"
#include "ERF_NullMoist.H"
#include "ERF_P3WarmKernels.H"
#include "ERF_SedimentationFlux.H"
#include "ERF_SurfacePrecipitation.H"

namespace MicVar_P3Warm {
    enum {
        rho = 0,
        theta,
        tabs,
        pres,
        qv,
        qc,
        qr,
        nc,
        nr,
        rain_accum,
        // Constrained microphysics process-rate diagnostics
        p3_qccon,
        p3_qcevp,
        p3_qrevp,
        p3_qcaut,
        p3_qcacc,
        p3_ncnuc,
        p3_ncevp,
        p3_nrevp,
        p3_nrslf,
        p3_nc_psd_excess,
        NumVars
    };
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real p3_host_theta_from_T_p (const amrex::Real temperature,
                                    const amrex::Real pressure,
                                    const amrex::Real configured_rdOcp,
                                    const bool use_anelastic_reference_pressure) noexcept
{
    const amrex::Real theta_rdOcp = use_anelastic_reference_pressure
        ? configured_rdOcp : RdoCp;
    return getThgivenTandP(temperature, pressure, theta_rdOcp);
}

namespace P3WarmSed {
    enum {
        qc = 0,
        qr = 1,
        nc = 2,
        nr = 3,
        NumComps = 4
    };
}

void read_p3_warm_options (erf_p3_warm::P3WarmOptions& opts);
void validate_p3_warm_options (const erf_p3_warm::P3WarmOptions& opts);

class P3Warm : public NullMoist
{
    using FabPtr = std::shared_ptr<amrex::MultiFab>;

public:
    P3Warm () = default;
    ~P3Warm () override = default;

    void Define (SolverChoice& sc) override;

    void Init (const amrex::MultiFab& cons_in,
               const amrex::BoxArray& grids,
               const amrex::Geometry& geom,
               const amrex::Real& dt_advance,
               std::unique_ptr<amrex::MultiFab>& z_phys_nd,
               std::unique_ptr<amrex::MultiFab>& detJ_cc) override;

    void Copy_State_to_Micro (const amrex::MultiFab& cons_in) override;

    void Copy_State_to_Micro (const amrex::MultiFab& cons_in,
                              const amrex::MultiFab* base_state);

    void Update_Micro_Vars (amrex::MultiFab& cons_in) override
    {
        this->Copy_State_to_Micro(cons_in);
    }

    void Update_Micro_Vars (amrex::MultiFab& cons_in,
                            const amrex::MultiFab* base_state) override
    {
        this->Copy_State_to_Micro(cons_in, base_state);
    }

    void Copy_Micro_to_State (amrex::MultiFab& cons_in) override;

    void Update_State_Vars (amrex::MultiFab& cons_in,
                            const amrex::MultiFab& /*z_phys_nd*/) override
    {
        this->Copy_Micro_to_State(cons_in);
    }

    void Advance (const amrex::Real& dt_advance,
                  const SolverChoice& solverChoice) override;

    void Set_Shoc_Context (const ShocMicrophysicsContext& ctx) override
    {
        m_shoc_ctx = ctx;
    }

    void Apply_Shoc_Cloud_Number_Closure (amrex::MultiFab& cons,
                                          const amrex::MultiFab* base_state,
                                          const ShocMicrophysicsContext& ctx,
                                          const amrex::Real& dt) override;

    const SedimentationFlux* Sed_Flux () const override { return &m_sed; }

    amrex::MultiFab* Qmoist_Ptr (const int& varIdx) override
    {
        AMREX_ALWAYS_ASSERT(varIdx < m_qmoist_size);
        return mic_fab_vars[MicVarMap[varIdx]].get();
    }

    int Qmoist_Size () override { return m_qmoist_size; }
    int Qstate_Moist_Size () override { return n_qstate_moist_size; }
    int Qstate_Moist_NumConc_Size () override { return n_qstate_moist_numconc_size; }

    void Qmoist_Restart_Vars (const SolverChoice& /*a_sc*/,
                              std::vector<int>& a_idx,
                              std::vector<std::string>& a_names) const override
    {
        a_idx = {0};
        a_names = {"RainAccum"};
    }

    void GetPlotVarNames (amrex::Vector<std::string>& a_vec) const override;

    using NullMoist::GetPlotVar;
    void GetPlotVar (const std::string& a_name,
                     amrex::MultiFab& a_mf) const override;

    SurfacePrecipAccumulationSources
    Get_Surface_Precip_Accumulation_Ptrs (const int&) const override
    {
        SurfacePrecipAccumulationSources sources;
        sources.rain = {mic_fab_vars[MicVar_P3Warm::rain_accum].get(),
                        rhor / amrex::Real(1000.0)};
        return sources;
    }

    const erf_p3_warm::P3WarmOptions& Options () const noexcept { return m_opts; }
    bool DoCond () const noexcept { return m_do_cond; }

    // Public because NVCC requires enclosing member functions of extended __device__ lambdas to be public
    void AdvanceColumns (const amrex::Real& dt_advance,
                         const SolverChoice& solverChoice);

private:
    void init_rain_tables ();
    erf_p3_warm::P3RainTableView rain_table_view () const noexcept;

    int m_qmoist_size = 1;                // rain_accum
    int n_qstate_moist_size = 5;          // qv, qc, qr, nc, nr
    int n_qstate_moist_numconc_size = 2;  // nc, nr

    amrex::Vector<int> MicVarMap;
    amrex::Geometry m_geom;
    amrex::Real m_dt{amrex::Real(0.0)};
    amrex::Real m_rdOcp{RdoCp};
    bool m_do_cond{true};
    MoistureType m_moisture_type{MoistureType::P3_Warm};
    erf_p3_warm::P3WarmOptions m_opts{};

    amrex::MultiFab* m_z_phys_nd{nullptr};
    amrex::MultiFab* m_detJ_cc{nullptr};
    ShocMicrophysicsContext m_shoc_ctx{};
    bool m_shoc_nc_closure_applied{false};

    amrex::Array<FabPtr, MicVar_P3Warm::NumVars> mic_fab_vars;
    MicrophysicsColumns m_columns;
    SedimentationFlux m_sed;

    // Device-accessible copies of the active rain lookup tables.
    amrex::Gpu::DeviceVector<amrex::Real> m_tbl_dm;
    amrex::Gpu::DeviceVector<amrex::Real> m_tbl_mu;
    amrex::Gpu::DeviceVector<amrex::Real> m_tbl_vn;
    amrex::Gpu::DeviceVector<amrex::Real> m_tbl_vm;
    amrex::Gpu::DeviceVector<amrex::Real> m_tbl_revap;
    amrex::Gpu::DeviceVector<amrex::Real> m_tbl_cao_mu;
    int m_tbl_n_dm{300};
    int m_tbl_n_mu{1};
};

#endif
