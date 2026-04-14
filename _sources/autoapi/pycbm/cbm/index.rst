pycbm.cbm
=========

.. py:module:: pycbm.cbm


Attributes
----------

.. autoapisummary::

   pycbm.cbm.cbm_quad_lap_ray


Functions
---------

.. autoapisummary::

   pycbm.cbm._spd_failure_message
   pycbm.cbm._prepare_spd_matrix
   pycbm.cbm._logdet_from_upper_cholesky
   pycbm.cbm.cholesky
   pycbm.cbm.cbm_loggaussian
   pycbm.cbm.prior_logp_grad_hessian
   pycbm.cbm.cbm_quad_lap
   pycbm.cbm.quad_map
   pycbm.cbm.neglogloggaussian
   pycbm.cbm.cbm_lap
   pycbm.cbm.cbm_lap_loop
   pycbm.cbm.cbm_loop_quad_lap
   pycbm.cbm.cbm_lap_aggregate


Module Contents
---------------

.. py:function:: _spd_failure_message(name, matrix, symmetry_tol=1e-08, min_eig=None)

.. py:function:: _prepare_spd_matrix(matrix, name, repair=False, symmetry_tol=1e-08, near_spd_tol=1e-08, jitter_eps=1e-08)

   Validate a matrix as SPD and optionally repair finite near-SPD matrices.


.. py:function:: _logdet_from_upper_cholesky(upper_chol)

.. py:function:: cholesky(T, matrix_name='matrix', repair=False)

   Return the upper triangle matrix of a Cholesky decomposition.


.. py:function:: cbm_loggaussian(theta, model, prior, data, Gconf='off', Hconf='off', numba_optims=True)

   Computes log-Gaussian of a joint model and prior.

   Parameters:
   - theta: Parameters vector.
   - model: Function handle to the model, which should accept theta and data, and return log-likelihood, gradient, and Hessian as needed.
   - prior: Dictionary with 'mean' and 'precision' (inverse of variance) of the prior distribution.
   - data: Data to be passed to the model.
   - Gconf: Configuration flag for gradient ('on' or 'off').
   - Hconf: Configuration flag for Hessian ('on' or 'off').

   Returns:
   - F: Log-likelihood of the joint model and prior.
   - G: Gradient of the log-likelihood (optional).
   - H: Hessian of the log-likelihood (optional).


.. py:function:: prior_logp_grad_hessian(theta, prior_mean, prior_precision)

.. py:function:: cbm_quad_lap(data, model, prior, config, fid, mode)

   Quadratic approximation using Laplace approximation.


.. py:data:: cbm_quad_lap_ray

.. py:function:: quad_map(data, model, prior, config, fid)

.. py:function:: neglogloggaussian(theta, model, prior, data, Gconf, Hconf, numba_optims=True)

.. py:function:: cbm_lap(data, model, prior, fname='', pconfig=None)

   Compute the Laplace quadratic approximation of model evidence and parameter
   estimates.

   :param data: list with data inputs of length N where N is the number of samples /
                subjects
   :type data: list
   :param model: a function that takes an element of 'data' and outputs the model
                 log-likelihood given some parameters. The model function should be
                 written such that it takes as first argument a numpy array with
                 parameter values and subject data as second argument
   :type model: function
   :param prior: a dictionary with two keys: 'mean' and 'variance', as parameters to the
                 gaussian prior.
                 prior['mean'] should be one dimensional numpy array of length d, where
                 d is the number of parameters
                 prior['variance'] should be a scalar, a one dimensional numpy array of
                 length d or a (d,d) dimensional numpy array indicating variance of the
                 prior. If it is scalar, prior variance is diagonal with
                 prior['variance'] as diagonal elements. If it is a vector, prior
                 variance is diag(PRIOR.variance).
   :type prior: dictionary
   :param fname: pickle filename for saving the output (leave it empty for not saving)
   :type fname: string, optional
   :param pconfig: a dictionary for configuration (optional). See docstrings of
                   cbm_optim_config for more info.
   :type pconfig: dictionary, optional

   :returns: contains results with the following keys:
             ["output"] is output field.
                 ["output"]["parameters"] is N-by-d numpy arrary containing fitted
                     parameter values
                 ["output"]["log_evidence"] is N-by-1 vector containing (Laplace
                     approximation) of log-model evidence for each subject
             ["input"] contains inputs to cbm_lap
             ["profile"] contains info about optimization
             ["math"] contains all relevant variables
   :rtype: dictionary

   Implemented by Michael Pereira in 2024 based on the MATLAB version by
   Payam Piray.



.. py:function:: cbm_lap_loop(data, model, prior, pconfig)

.. py:function:: cbm_loop_quad_lap(data, models, priors, allconfigs, fid, mode='LAP')

.. py:function:: cbm_lap_aggregate(fname_subjs, fname_agg=None)

