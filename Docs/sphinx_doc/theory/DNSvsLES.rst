
 .. role:: cpp(code)
    :language: c++

 .. role:: f(code)
    :language: fortran

.. _DNSvsLES:

Simulation Modes: DNS and LES
=============================

DNS
---

When running in Direct Numerical Simulation (DNS) mode, it is assumed that the mesh is fine enough to resolve the Kolmogorov scales of turbulence.
Therefore, in DNS mode the :ref:`previously described equations <GoverningEquations>` are solved directly with no additional models being required.
The transport coefficients correspond to the molecular transport coefficients,
with one of these assumptions:

* constant transport coefficients :math:`\mu`, :math:`\rho\alpha_C`, and :math:`\rho\alpha_T`, or

* constant :math:`\nu = \mu / \rho`, :math:`\alpha_T` and constant :math:`\alpha_C`,
      each of which is then multiplied by :math:`\rho` in the construction of the diffusive terms.

Note that scaling arguments from simple kinetic theory indicate that the quantities :math:`\mu`, :math:`\rho\alpha_C`, and :math:`\rho\alpha_T` are all independent of density and pressure but weakly dependent on temperature (:math:`T^{1/2}` scaling), justifying use of constant parameters over the range of conditions of interest.

LES
---
When running in Large Eddy Simulation (LES) mode, it is assumed that the Kolmogorov scales are not resolved. As a result, the numerical
discretization acts as a filter on the governing equations, resulting in the following set of filtered equations:

.. math::

  \frac{\partial \overline{\rho}}{\partial t} &= - \nabla \cdot (\overline{\rho} \mathbf{\tilde{u}}),

  \frac{\partial (\overline{\rho} \mathbf{\tilde{u}})}{\partial t} &= - \nabla \cdot (\overline{\rho} \mathbf{\tilde{u}} \mathbf{\tilde{u}}) - \nabla \overline{p} + \overline{\rho} \mathbf{g} - \nabla \cdot \overline{\tau} + \mathbf{\overline{F}} &- \nabla \cdot (\overline{\rho} \mathbf{\widetilde{u u}} - \overline{\rho}\mathbf{\tilde{u}\tilde{u}} ) ,

  \frac{\partial (\overline{\rho} \tilde{\theta})}{\partial t} &= - \nabla \cdot (\overline{\rho} \mathbf{\tilde{u}} \tilde{\theta}) + \nabla \cdot \left( \overline{\rho} \alpha_{T} \nabla \tilde{\theta} \right)  &- \nabla \cdot (\overline{\rho} {\widetilde{\mathbf{u} \theta}} - \overline{\rho}\mathbf{\tilde{u}}\tilde{\theta} ) ,

  \frac{\partial (\overline{\rho} \tilde{C})}{\partial t}      &= - \nabla \cdot (\overline{\rho} \mathbf{\tilde{u}} \tilde{C})      + \nabla \cdot \left( \overline{\rho} \alpha_{C} \nabla \tilde{C} \right)  &- \nabla \cdot (\overline{\rho} \widetilde{\mathbf{u} C} - \overline{\rho}\mathbf{\tilde{u}}\tilde{C} ) ,

where overbars indicate filtering and tildes indicate density-weighted (Favre) filtering
(e.g., :math:`\tilde{\theta} = \overline{\rho \theta} / \overline{\rho}`).
When the code is run in LES mode, all variables correspond to their appropriate filtered version.

In the above equations, the final term in each of the momentum, potential temperature, and scalar equations is unclosed
due to containing a filtered nonlinear function of the state quantities. These terms represent the effect of turbulent transport at unresolved scales.
LES models attempt to account for these terms by
invoking a gradient transport hypothesis, which assumes that turbulent transport acts similarly to molecular transport
in that quantities are transported down their resolved gradients:

.. math::

   \overline{\rho} {\widetilde{\mathbf{u} \theta}} - \overline{\rho}\mathbf{\tilde{u}}\tilde{\theta} &= -\frac{\mu_t}{Pr_t} \nabla \tilde{\theta}

   \overline{\rho} \widetilde{\mathbf{u} C} - \overline{\rho}\mathbf{\tilde{u}}\tilde{C} &= -\frac{\mu_t}{Sc_t} \nabla \tilde{C}

   \overline{\rho} \mathbf{\widetilde{u u}} - \overline{\rho}\mathbf{\tilde{u}\tilde{u}} &= \tau^{sfs}

.. math::

   \tau^{sfs}_{ij} - \frac{\delta_{ij}}{3} \tau^{sfs}_{kk} = -2 \mu_t \tilde{\sigma}_{ij}

   \tau^{sfs}_{kk} = 2 \mu_t \frac{C_I}{C_s^2} (2 \tilde{S}_{ij} \tilde{S}_{ij})^{1/2}.

The model coefficients :math:`C_s, C_I, Pr_t, Sc_t` have nominal values of 0.16, 0.09, 0.7, and 0.7,
respectively (Martin et al., Theoret. Comput. Fluid Dynamics (2000)).

.. note:: Presently, we assume :math:`C_I =0`. This term is similar to the bulk viscosity term for molecular transport and
      should be added if the bulk viscosity term is added. It is believed to be small for low-Mach number flows, but there
      is some discussion in the literature about this topic. See Moin et al., "A dynamic subgrid-scale model for
      compressible turbulence and scalar transport", PoF (1991); Martin et al., Subgrid-scale models for compressible
      large-eddy simulations", Theoret. Comput. Fluid Dynamics (2000).

When substituted back into the filtered equations, the gradient transport LES models take exactly the same form as the
molecular transport terms, but with the
constant molecular transport coefficients replaced by turbulent equivalents (e.g. :math:`\mu` becomes the turbulent viscosity,
:math:`\mu_{t}`). Therefore, when the code is run in LES mode, the :ref:`equation set<GoverningEquations>` remains the same,
but all variables are interpereted as the appropriate filtered version and the turbulent transport coefficients are used.
Molecular transport is omitted by default in the present LES implementation because the molecular
transport coefficients are insignificant compared to turbulent transport for most LES grids. However, for fine LES grids,
molecular transport and LES models may both be activated, with the effective transport coefficient being the sum of the molecular
and turbulent coefficients.

It should also be noted that filtering affects the computation of pressure from density and potential temperature, but the nonlinearity
in the equation of state is weak for :math:`\gamma = 1.4`, so the subfilter contribution is neglected:

.. math::
   \overline{p} = \overline{ \left( \frac{\rho R_d \theta}{p_0^{R_d / c_p}} \right)^\gamma} \approx \left( \frac{\overline{\rho} R_d \tilde{\theta}}{p_0^{R_d / c_p}} \right)^\gamma.

ERF offers two LES options: Smagorinsky and Deardorff models, which differ in how :math:`\mu_{t}` is computed.

.. _SmagorinskyModel:

Smagorinsky Model
~~~~~~~~~~~~~~~~~~

.. math::
   \mu_{t} = (C_s \Delta)^2 (\sqrt{2 \tilde{S} \tilde{S}}) \overline{\rho}

:math:`C_s` is the Smagorinsky constant and :math:`\Delta` is the cube root of cell volume, the representative grid spacing.

On a domain with only one cell in a lateral direction (an x-z or y-z slice), the cell size in that
direction is arbitrary, so it is replaced by the cell size in the other lateral direction:
:math:`\Delta = (\Delta x^2 \Delta z)^{1/3}` on an x-z slice.  The same substitution is made wherever
ERF uses a lateral cell size as a length scale rather than to take a difference: the Deardorff and
anisotropic filter widths, the SHOC mixing-length cap, the MRF scale-aware blending, the surface-layer
subgrid velocity, the immersed-forcing drag rates and building cutoff, the wind-farm and mass-source
normalizations, and the super-droplet ground accumulation.  A single column (one cell in both lateral
directions) keeps the :math:`\Delta x` and :math:`\Delta y` of the inputs as its nominal column size.

.. math::
   \tau_{ij} = -2\mu_{t} \tilde{\sigma}_{ij} = -K \tilde{\sigma}_{ij}

where :math:`K = 2\mu_{t}`

In the Smagorinsky model, modeling of :math:`\mu_{t}` does not account for the turbulent kinetic energy (TKE) corresponding to
unresolved scales and no extra equation for TKE is solved.

Richardson-Number Correction
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The standard Smagorinsky model mixes at the same rate whatever the stratification. In stably stratified regions, where buoyancy
suppresses turbulence, this mixes too much. For 3-D Smagorinsky (``erf.les_type = Smagorinsky``), ERF multiplies the eddy
viscosity and scalar diffusivity by stability functions :math:`\phi_m(Ri)` and :math:`\phi_h(Ri)` that depend on the local
gradient Richardson number:

.. math::
   \mu_{t} = (C_s \Delta)^2 |S| \, \overline{\rho} \, \phi_m(Ri),
   \qquad
   \alpha_{t} = (C_s \Delta)^2 |S| \, \overline{\rho} \, \phi_h(Ri),
   \qquad
   |S| = \sqrt{2 \tilde{S}_{mn} \tilde{S}_{mn}},

where the Richardson number uses the full 3-D contracted strain-rate invariant:

.. math::
   Ri = \frac{N^2}{\max\left(2 \tilde{S}_{mn}\tilde{S}_{mn},\, 10^{-10}\right)}.

With ``erf.mix_isotropic = true`` (the default) the stability factor multiplies both the horizontal and the vertical
diffusivities; with an anisotropic mixing length it multiplies only the vertical diffusivities.

In unsaturated cells (:math:`q_c \le 10^{-8}\ \text{kg/kg}`), the Brunt-Väisälä frequency uses virtual potential temperature
:math:`\theta_v` (or dry :math:`\theta` in dry runs):

.. math::
   N^2 = \frac{g}{\theta_*} \frac{\partial \theta_*}{\partial z},
   \qquad
   \theta_* = \begin{cases}
   \theta_v & \text{unsaturated cells when water vapor is present} \\
   \theta & \text{dry runs}
   \end{cases}

In saturated cells (:math:`q_c > 10^{-8}\ \text{kg/kg}`), ERF uses the Durran and Klemp (1982) / Mason (1989) moist
Brunt-Väisälä frequency:

.. math::
   N_m^2 = g \left( A_m \frac{1}{\theta_l}\frac{\partial \theta_l}{\partial z} + B_m \frac{\partial q_w}{\partial z} - \frac{\partial q_p}{\partial z} \right),
   \qquad
   A_m = \frac{1 + \frac{L_v q_{vs}}{R_d T}}{1 + \frac{L_v^2 q_{vs}}{c_{pd} R_v T^2}},
   \qquad
   B_m = A_m \frac{L_v}{c_{pd} T} - 1,

where :math:`\theta_l` is the liquid-ice water potential temperature (:ref:`MoistPotentialTemperatures`),
:math:`q_w = q_v + q_c + q_i` is non-precipitating total cloud water, and :math:`q_p = q_r + q_s + q_g` is precipitating condensate.

Three stability and turbulent Prandtl formulations are selectable via ``erf.smag_buoyancy_form``:

- ``bdm94_sharp`` (default): Brown, Derbyshire, and Mason (1994) stability-dependent :math:`Pr_t(Ri) = \phi_m/\phi_h` with sharp
  cutoff at :math:`Ri_{crit}` (:math:`\phi_m = (1 - Ri/Ri_{crit})^2`,
  :math:`\phi_h = Pr_{t,0}^{-1}(1 - Ri/Ri_{crit})^2(1 - c_h Ri)` with
  :math:`c_h = \max(0, (1 - Pr_{t,0})/Ri_{crit})`, defaulting to :math:`Pr_{t,0} = 0.7` when ``erf.Pr_t`` is unset).
- ``bdm94_long_tail``: non-cutoff inverse-power stable branch :math:`\phi_m = (1 + 4 Ri)^{-2}`,
  :math:`\phi_h = Pr_{t,0}^{-1}(1 + 4 Ri)^{-3}` (defaulting to :math:`Pr_{t,0} = 0.7` when ``erf.Pr_t`` is unset).
- ``lilly_1962``: Lilly (1962) local equilibrium (:math:`Ri_c = Pr_t`,
  :math:`|S|\phi_m = \sqrt{\max(0, |S|^2 - N^2/Pr_t)}`, constant :math:`Pr_t` defaulting to :math:`1/3` when ``erf.Pr_t`` is unset).

For unstable stratification (:math:`N^2 < 0`), ``erf.smag_convective_enhancement`` defaults to ``false`` (:math:`\phi_m = 1`,
:math:`\phi_h = Pr_{t,0}^{-1}`). Setting ``erf.smag_convective_enhancement = true`` enables convective buoyancy enhancement
(:math:`\sqrt{|S|^2 - 16 N^2}` and :math:`Pr_{t,0}^{-1}\sqrt{|S|^2 - 40 N^2}` for ``bdm94_*``; :math:`\sqrt{|S|^2 - N^2/Pr_t}`
for ``lilly_1962``).

Subgrid TKE dissipation ``"diss"`` (:math:`\overline{\rho}\varepsilon`) is populated for Smagorinsky using either
``erf.smag_diss_type = tke_budget`` (:math:`\varepsilon = \max(0, K_{m,v}|S|^2 - K_{h,v} N^2)`, default) or ``cascade``
(:math:`\varepsilon = K_{m,v}^3 / (C_s \Delta)^4`).

Next to an embedded boundary, vertical derivatives use one-sided differences where a neighbor cell is covered. If both vertical
neighbors are covered, the stability factor is left at 1.

**Implementation Control**

.. code-block:: none

    erf.use_Ri_correction                    = true         # Apply the Richardson-number correction (default)
    erf.Ri_crit                              = 0.25         # Critical Richardson number (default)
    erf.smag_buoyancy_form                   = bdm94_sharp  # bdm94_sharp | lilly_1962 | bdm94_long_tail
    erf.smag_diss_type                       = tke_budget   # tke_budget | cascade
    erf.smag_convective_enhancement          = false        # Allow phi_m > 1 when N^2 < 0 (default false)
    erf.smag_consistent_scalar_diffusivities = true         # Match Q_h/v and Scalar_h/v to Theta_h/v under bdm94_*
    # erf.Pr_t defaults to 0.7 for bdm94_sharp / bdm94_long_tail and 1/3 for lilly_1962 (overrideable)

All of these inputs can be set per level. When ``erf.use_Ri_correction = false``, :math:`\phi_m = 1` and the model reduces to the
neutral Smagorinsky formulation.

Deardorff Model
~~~~~~~~~~~~~~~

Unlike the Smagorinsky model, the Deardorff model accounts for the contribution of TKE in modeling :math:`\mu_{t}` and a prognostic equation
for TKE is solved.  The turbulent viscosity is computed as:

.. math::
   \mu_t = \overline{\rho} C_k \ell (e^{sfs})^{1/2},

where the mixing length :math:`\ell = \Delta` for unstable (or neutral) stratification, otherwise the mixing length is reduced as per Deardorff 1980:

.. math::
   \ell = \frac{0.76 (e^{sfs})^{1/2}}{\left(\frac{g}{\theta_0}\frac{\partial\theta}{\partial z}\right)^{1/2}}.

The potential temperature gradient in the denominator dictates the stratification, which is scaled by a reference virtual potential temperature :math:`\theta_0`.
The mixing length is set to a maximum of :math:`\Delta` to prevent unbounded behavior under weakly stable conditions.

Then the equation solved to determine :math:`e^{sfs}`, the subfilter contribution to TKE, is:

.. math::
   \frac{\partial \overline{\rho} e^{sfs}}{\partial t} = - \nabla \cdot (\overline{\rho} \mathbf{\tilde{u}} \tilde{e}^{sfs})
                                                         - \tau_{ij} \frac{\partial \tilde{u}_i}{\partial x_j}
                                                         + \frac{g}{\theta_0} \tau_{\theta w}
                                                         + \nabla \cdot \left( \frac{\mu_t}{\sigma_k} \nabla e^{sfs}  \right)
                                                         - \overline{\rho} C_\epsilon \frac{(e^{sfs})^{3/2}}{\overline{\Delta}}.

where :math:`\sigma_k` is a constant model coefficient representing the ratio of turbulent viscosity to turbulent diffusivity
of TKE that should be order unity (e.g., Moeng 1984 uses TKE diffusivity of :math:`2 \mu_t`), we have used the downgradient diffusion assumption

.. math::
   \frac{\partial\left\langle \left( u_{n}^{'}\rho e + u_{n}^{'}p^{'} \right) \right\rangle}{\partial x_{n}} =
           -\nabla \cdot \left( \frac{\mu_t}{\sigma_k} \nabla e^{sfs}  \right),

the eddy diffusivity of heat is

.. math::
   K_H = \left(1 + \frac{2\ell}{\Delta}\right) \mu_t,

and the SFS heat flux is

.. math::
   \tau_{\theta i} = -K_H \frac{\partial\theta}{\partial x_i}.

The RHS terms of the TKE transport equation correspond to advection, shear production, buoyant production, diffusion, and dissipation.
In the buoyant production the vertical flux :math:`\tau_{\theta w}` at the cell center is the average of the fluxes of the
:math:`\theta` diffusion at the two vertical faces of the cell, in every cell; at the bottom of the domain the face flux is the
surface-layer flux when a surface layer is used. These face fluxes carry the stretched-mesh spacing and are the full fluxes whether
the vertical diffusion of :math:`\theta` is explicit or implicit, so the source does not depend on that choice. On a terrain-fitted
mesh the stored face flux is the component along the :math:`\zeta` coordinate only, because the slope corrections and the Jacobian
are applied later, where the fluxes enter the right-hand side.
