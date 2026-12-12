#include "ERF_P3Warm.H"

using namespace amrex;

void
P3Warm::Copy_Micro_to_State (MultiFab& cons)
{
#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(cons, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const Box& box3d = mfi.tilebox();
        auto states = cons.array(mfi);

        const auto rho   = mic_fab_vars[MicVar_P3Warm::rho]->const_array(mfi);
        const auto theta = mic_fab_vars[MicVar_P3Warm::theta]->const_array(mfi);
        const auto qv    = mic_fab_vars[MicVar_P3Warm::qv]->const_array(mfi);
        const auto qc    = mic_fab_vars[MicVar_P3Warm::qc]->const_array(mfi);
        const auto qr    = mic_fab_vars[MicVar_P3Warm::qr]->const_array(mfi);
        const auto nc    = mic_fab_vars[MicVar_P3Warm::nc]->const_array(mfi);
        const auto nr    = mic_fab_vars[MicVar_P3Warm::nr]->const_array(mfi);

        ParallelFor(box3d, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            const Real r = rho(i,j,k);
            states(i,j,k,RhoTheta_comp) = r * theta(i,j,k);
            states(i,j,k,RhoQ1_comp)    = r * amrex::max(Real(0.0), qv(i,j,k));
            states(i,j,k,RhoQ2_comp)    = r * amrex::max(Real(0.0), qc(i,j,k));
            states(i,j,k,RhoQ3_comp)    = r * amrex::max(Real(0.0), qr(i,j,k));
            states(i,j,k,RhoQ4_comp)    = r * amrex::max(Real(0.0), nc(i,j,k));
            states(i,j,k,RhoQ5_comp)    = r * amrex::max(Real(0.0), nr(i,j,k));
        });
    }

    cons.FillBoundary(m_geom.periodicity());
}
