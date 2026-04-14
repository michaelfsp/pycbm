pycbm.plotting
==============

.. py:module:: pycbm.plotting


Functions
---------

.. autoapisummary::

   pycbm.plotting.sigmoid
   pycbm.plotting.none
   pycbm.plotting._logit
   pycbm.plotting._get_transform_spec
   pycbm.plotting._transformed_density_grid
   pycbm.plotting._transformed_errorbar_summary
   pycbm.plotting._transformed_interval_summary
   pycbm.plotting._normalize_style
   pycbm.plotting._get_latent_scale
   pycbm.plotting._get_parameter_panel_metadata
   pycbm.plotting.cbm_hbi_plot


Module Contents
---------------

.. py:function:: sigmoid(x)

.. py:function:: none(x)

.. py:function:: _logit(y)

.. py:function:: _get_transform_spec(transform)

.. py:function:: _transformed_density_grid(dist, transform=None, num_points=300)

   Return y-grid and density on the displayed scale.

   The latent HBI posteriors are defined on the unconstrained parameter scale.
   When plotting transformed parameters, use a change-of-variables correction
   so the displayed curve is the density of the transformed variable itself.


.. py:function:: _transformed_errorbar_summary(center, hierarchical_error, transform=None)

   Return the transformed image of the latent center +/- hierarchical error.


.. py:function:: _transformed_interval_summary(dist, transform=None, level=0.95)

   Return the transformed median and central interval of a latent distribution.


.. py:function:: _normalize_style(style)

.. py:function:: _get_latent_scale(style, sigma, nu, beta)

.. py:function:: _get_parameter_panel_metadata(style, level)

.. py:function:: cbm_hbi_plot(cbm, model_names=None, param_names=None, transform=None, k=None, style='errorbar', level=0.95)

   Plot HBI model comparison and group-parameter summaries.

   :param cbm: Path to a saved HBI result or an in-memory cbm output dictionary.
   :type cbm: str or dict
   :param model_names: Labels for the models.
   :type model_names: list of str, optional
   :param param_names: Labels for the parameters of the selected model.
   :type param_names: list of str, optional
   :param transform: Optional parameter-wise transforms applied for visualization.
   :type transform: list of {"sigmoid", "exp", "none"} or None, optional
   :param k: Index of the model to plot. If omitted, the most frequent model is used.
   :type k: int or None, optional
   :param style:      "group_mean_credible_interval", "posterior_predictive_interval"}, optional
                 Visualization used for the group-parameter panel.

                 - ``"errorbar"`` plots the transformed image of the latent summary
                   ``a_k +/- he``. This preserves the original HBI hierarchical-error
                   interpretation and is not a 95% interval.
                 - ``"group_mean_posterior"`` plots the marginal posterior over the group
                   mean ``mu_k``.
                 - ``"posterior_predictive"`` plots the posterior predictive distribution
                   for a new subject parameter ``h*_k``. This is not the same quantity as
                   the posterior over the group-level latent variables ``q(mu_k, tau_k)``.
                 - ``"group_mean_credible_interval"`` plots a central credible interval
                   derived from the marginal posterior over ``mu_k``.
                 - ``"posterior_predictive_interval"`` plots a central interval derived
                   from the posterior predictive distribution for ``h*_k``.
   :type style: {"errorbar", "group_mean_posterior", "posterior_predictive",
   :param level: Central interval probability used by the interval styles. Default is 0.95.

                 Legacy aliases ``"density"`` and ``"predictive"`` are still accepted.
   :type level: float, optional


