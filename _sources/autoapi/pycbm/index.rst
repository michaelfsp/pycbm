pycbm
=====

.. py:module:: pycbm


Submodules
----------

.. toctree::
   :maxdepth: 1

   /autoapi/pycbm/cbm/index
   /autoapi/pycbm/config/index
   /autoapi/pycbm/examples/index
   /autoapi/pycbm/exceedance/index
   /autoapi/pycbm/hbi/index
   /autoapi/pycbm/jax/index
   /autoapi/pycbm/optim/index
   /autoapi/pycbm/plotting/index
   /autoapi/pycbm/utils/index


Classes
-------

.. autoapisummary::

   pycbm.OptimResults


Functions
---------

.. autoapisummary::

   pycbm.cbm_lap
   pycbm.cbm_loggaussian
   pycbm.cbm_quad_lap
   pycbm.neglogloggaussian
   pycbm.quad_map
   pycbm.cbm_lap_aggregate
   pycbm.cbm_optim
   pycbm.cbm_hbi_config
   pycbm.cbm_optim_config
   pycbm.save_cbm_to_file
   pycbm.validate_flog
   pycbm.validate_fname
   pycbm.cbm_check_input
   pycbm.logging
   pycbm.cbm_hbi
   pycbm.cbm_hbi_hbi
   pycbm.cbm_hbi_init
   pycbm.cbm_hbi_null
   pycbm.hbi_bound
   pycbm.hbi_prog
   pycbm.hbi_qhquad
   pycbm.hbi_qHZ
   pycbm.hbi_qm
   pycbm.hbi_qmutau
   pycbm.hbi_sumstats
   pycbm.cbm_hbi_ttest
   pycbm.cbm_hbi_plot


Package Contents
----------------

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



.. py:function:: cbm_loggaussian(theta, model, prior, data, Gconf='off', Hconf='off')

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


.. py:function:: cbm_quad_lap(data, model, prior, config, fid, mode)

   Quadratic approximation using Laplace approximation.


.. py:function:: neglogloggaussian(theta, model, prior, data, Gconf, Hconf)

.. py:function:: quad_map(data, model, prior, config, fid)

.. py:function:: cbm_lap_aggregate(fname_subjs, fname_agg=None)

.. py:function:: cbm_optim(h, optconfig, rng, grad=False, hess=None, numrep=1, init0=[], fid=1)

   parameters:
   -----------
       h:  function
       grad: (boolean) whether h returns the the gradient of h as a second output, i.e., (h, grad(h))
       hess: (None or function) function yielding the Hessian of h


.. py:class:: OptimResults

   .. py:attribute:: x
      :type:  numpy.ndarray


   .. py:attribute:: success
      :type:  bool
      :value: False



   .. py:attribute:: status
      :type:  int
      :value: -1



   .. py:attribute:: fun
      :type:  float


   .. py:attribute:: jac
      :type:  numpy.ndarray


   .. py:attribute:: hess_inv
      :type:  numpy.ndarray


   .. py:attribute:: nfev
      :type:  int
      :value: 0



   .. py:attribute:: njev
      :type:  int
      :value: 0



   .. py:attribute:: nit
      :type:  int
      :value: 0



   .. py:attribute:: H
      :type:  numpy.ndarray


.. py:function:: cbm_hbi_config(pconfig=None)

   Configure HBI algorithm with default values and validate specific fields.

   :param pconfig: A dictionary containing the configuration settings. It can include the
                   following keys:

                       save_prog : bool
                           Whether to save the results in a pickle file. See 'fname_prog'.
                           Default is `False`.
                       fname_prog : str
                           Path of pickle file to save the results. If not specified and
                           'save_prog' is `True` then a filename using the current date
                           and time will be generated and used:
                           `datetime.datetime.now().strftime('%Y%m%d_%H%M%S')`
                       flog : {str, False}
                           Path of the log file to use for saving logs. Default is
                           `False`.
                       verbose : bool
                           Print interim results. Default is `True`.
                       initialize : {'all_r_1', 'cluster_r'}
                           Initialization strategy for the model responsibility values. If
                           'all_r_1', then all responsibilities, for all models and all
                           samples/subjects, are initialized to 1.
                       tolx : float
                           Tolerance for dx on every iteration. Default is `0.01`.
                       tolL : float
                           Tolerance for dL on every iteration. Default is `-np.log(0.5)`.
                       maxiter : int
                           Maximum number of iterations. Default is 50.
                       parallel : bool
                           Whether to parallelize over ?
   :type pconfig: dict, optional

   :raises AssertionError: When incompatible parameter values are detected.

   :returns: Dictionary with merger of specified configuration parameters and default
             values.
   :rtype: dict


.. py:function:: cbm_optim_config(d, optconfig=None)

   Configures optimization algorithm parameters for cbm_lap and cbm_hbi.

   :param d: Number of model parameters to be estimated.
   :type d: int
   :param optconfig: A dictionary containing the configuration settings. It can include the
                     following keys:

                         numinit : int
                             Number of random initializations, default is `min(7*d, 100)`.
                         prior_for_bads : bool
                             Indicates what cbm_lap does with bad subjects that no good gradient
                             found for them. If it is `True`, the value of the prior mean will be
                             used as surrogate for individual parameters. If it is `False`, the
                             algorithm halts. Default is `True`.
                         numinit_med : int
                             The (increased) number of random initializations for bad subjects.
                             Default is `70`.
                         numinit_up : int
                             The (maximum) number of random initializations for bad subjects.
                             Default is `100`.
                         tolgrad : float
                             Tolerance of gradient at optimal value (theoretically should be
                             zero, in practice it is usually close to zero), default is
                             `0.001001`.
                         tolgrad_liberal : {numpy.ndarray, list}
                             A vector indicating the values of liberal tolerance of gradient for
                             bad subjects to be tried in order as fallback for `tolgrad`.
                             Default is [0.1].
                         range : numpy.ndarray
                             A (2,d) array representing the range of parameters. Random seeds
                             for initializations will be picked in this range. Default is
                             `np.array([np.full(d, -5.0), np.full(d, 5.0)])`.
                         verbose : bool
                             Whether to print on screen (or a log-file). Default is `True`.
                         interface : {'scipy', 'optimagic', 'pybads', 'jaxopt', 'jax'}
                             Which optimizer interface to use. Default is `scipy`.
                         algorithm : {'BFGS', 'L-BFGS-B', 'fides', 'Newton-CG', 'trust-ncg', 'trust-krylov', 'trust-exact', 'nlopt_lbfgsb', 'ScipyBFGS'}
                             Which algorithm to use for the optimization problem. Algorithm
                             'ScipyBFGS' is only possible with `interface` 'jaxopt'. Algorithms
                             'fides' and 'nlopt_lbfgsb' are only possible with `interface`
                             'optimagic'.
                         numerical_jac_method : {'3-point', '2-point'}
                             Option for algorithms in the 'scipy' `interface`. Adjusts the
                             method for gradient estimation during optimization. '2-point' is
                             faster but less precise and not recommended. Default is '3-point'.
                         objective_limit : float
                             Absolute value stopping criterion. This is only ensured for
                             `interface` 'scipy'. Default is `-1e-10`.
                         maxiter : int
                             Maximum number of iterations for each optimization round. Only used
                             for `interface` 'scipy', 'jaxopt' and 'optimagic' (in the later
                             only for algorithms 'BFGS' and 'L-BFGS-B'). Default is `400`.
                         explicit_hess: {'numdifftools', 'optimagic', False}
                             Which library to use to numerically compute the Hessian.
                             'numdifftools' is the recommended option unless the model is
                             written using JAX, in which case JAX automatic differentiation is
                             preferred. If `False`, the Hessian is not numerically (re-)computed
                             and the Hessian approximation returned by the optimizer is used
                             instead (typically a BFGS approximation). This is faster but
                             usually leads to less accurate results and/or failure to converge.
                             Default is `numdifftools`.
                         fallback_hess: {'numdifftools', 'optimagic'}
                             Which library to use to numerically compute the Hessian when either
                             the approximation, in case `explicit_hess` is `False`, or automatic
                             differentiation have failed. 'optimagic' is not recommended.
                             Default is 'numdifftools'.
                         jax_fun_mode : {None, 'nojit', 'jit', 'fund_and_jac','fun_jac_and_hess'}
                             Which mode to use for the log-likelihood for JAX compatible models.
                             Default is None. Should be one of

                                 - None
                                     use for non JAX compatible models.
                                 - 'nojit'
                                     Use JAX compatible components of pyCBM but do not
                                     jit compile the model.
                                 - 'jit'
                                     Use JAX compatible components of pyCBM and jit compile
                                     the model.
                                 - 'fund_and_jac'
                                     Use JAX compatible components of pyCBM and
                                     jit compile a function yielding together the model estimate of
                                     the log-likelihood as well as its gradient, harnessing
                                     potential efficiencies of computing both together.
                                 - 'fun_jac_and_hess'
                                     Use JAX compatible components of pyCBM
                                     and jit compile a function yielding together the model estimate
                                     of the log-likelihood as well as its gradient and Hessian,
                                     harnessing potential efficiencies of computing the three
                                     together.

                         jax_jac_mode : {None, 'nojit', 'jit'}
                             Which mode to use for the gradient of the log-likelihood for JAX
                             compatible models. Default is None. Should be one of

                                 - None
                                     Use for non JAX compatible models.
                                 - 'nojit'
                                     Use JAX automatic differentiation to compute the
                                     gradient but do not jit compile the gradient-yielding function.
                                 - 'jit'
                                     Use JAX automatic differentiation to compute the
                                     gradient and jit compile the gradient-yielding function.

                         jax_hess_mode : {None, 'nojit', 'jit'}
                             Which mode to use for the Hessian of the log-likelihood for JAX
                             compatible models. Default is None. Should be one of

                                 - None
                                     Use for non JAX compatible models.
                                 - 'nojit'
                                     Use JAX automatic differentiation to compute the
                                     Hessian but do not jit compile the Hessian-yielding function.
                                 - 'jit': use JAX automatic differentiation to compute the
                                     Hessian and jit compile the Hessian-yielding function.

                         eps : {None, float}
                             Value of `eps` to pass to scipy.optimize. The absolute step size
                             used for numerical approximation of the gradient via forward
                             differences.
                         disp : bool
                             Whether to display optimizer interim results. Default is `False`.
                         tol : {None, float}
                             Tolerance stopping condition to pass on to the optimizer. Please
                             note that the exact interpretation of this value by the optimizer
                             will depend on the selected algorithm but it typically is the
                             maximum allowed L-infinity norm of the gradient at the found
                             optimum. If set to None, the default configuration for the optimizer
                             interface and algorithm will be used. Default is `None`.
                         inits : list
                             Initialization points for the optimization algorithm in addition
                             to the prior mean and the random inits. Default is `[]`.
                         gradient : str
                             Not yet implemented. Default is "off".
                         hessian : str
                             Not yet implemented. Default is "off".
                         parallel : bool
                             Whether to parallelize over subjects. Default is `False`.
                         implicit : bool
                             Whether to use implicit differentiation with `interface` 'jaxopt'.
                             Default is `False`.
                         save_data : bool
                             Whether to save the input data in the output dictionary under
                             ["input"]["data"]. Default is `False`.
   :type optconfig: dict, optional

   :raises ValueError: When incompatible parameter values are detected.

   :returns: Dictionary with merger of specified configuration parameters and default
             values.
   :rtype: dict


.. py:function:: save_cbm_to_file(cbm, fname)

.. py:function:: validate_flog(arg)

   Validate log file configuration.

   :param arg: The log file configuration to validate.
   :return: The validated log file configuration.


.. py:function:: validate_fname(arg)

   Validate filename for saving outputs.

   :param arg: The filename to validate.
   :return: The validated filename or None if invalid.


.. py:function:: cbm_check_input(mu, hfunc, data, fname=None)

   Check if the model function can be evaluated at the mean for each data sample.

   Parameters:
   - mu: numpy array representing the mean.
   - hfunc: The model function handle, which should accept mu and a single data sample.
   - data: A list of data samples.
   - fname: Optional filename to attempt writing to as an additional check.

   Returns:
   - ok: Boolean indicating whether all checks passed.


.. py:function:: logging(verbose, fid, message)

.. py:function:: cbm_hbi(data, models, fcbm_maps, fname=None, config=None, optimconfigs=None)

   Implements Hierarchical Bayesian Inference (HBI) for model fitting and comparison.

   :param data: Data for all subjects.
   :type data: iterable
   :param models: A list containing models' functions.
   :type models: list
   :param fcbm_maps: A list containing file paths to files saved by cbm_lap.
   :type fcbm_maps: list
   :param fname: File path to pickle file for saving the output.
   :type fname: str, optional
   :param config: Configuration for HBI algorithm.
   :type config: dict, optional
   :param optimconfigs: Configuration for optimization algorithm.
   :type optimconfigs: dict, optional

   :returns: Dictionary containing the output of HBI.
   :rtype: dict


.. py:function:: cbm_hbi_hbi(data, user_input, inits, priors)

.. py:function:: cbm_hbi_init(flap, hyper, limInf=0.0, initialize_r='all_r_1', families=None)

   Initializes the HBI algorithm.

   :param flap: List of filepaths containing results saved by cbm_lap.
   :type flap: list
   :param hyper: Dictionary containing HBI hyper parameters. See page 31 of paper for
                 additional information. It is recommended to use the default values.
                 Dictionary keys should be:

                     b : float
                         Hyperparameter b. Can be interpreted as the effective number
                         of prior samples associated with models. Default is `1`.
                     v : float
                         Hyperparameter v. Can be interpreted as the half of the
                         effective number of prior samples associated with models.
                         Default is `0.5`.
                     s : float
                         Hyperparameter s. A small positive value allows sigma_k to be
                         driven dominantly by the data. Default is `0.01`
   :type hyper: dict
   :param limInf: Whether to set all alphas to infinit. Default is `False`.
   :type limInf: bool
   :param initialize_r: Initialization method. 'all_r_1' initializes all r values to 1 for all
                        models and all subjects / samples. 'cluster_r' attempts to pre-estimate
                        the contribution of each model to each subject's data by computing the
                        posterior belief g(i,k)=q(m_i=k|y_i) that model k generated the data
                        for the i-th subject. Default is `'all_r_1`.
   :type initialize_r: {'all_r_1', 'cluster_r'}
   :param families:
   :type families: {None, collection}


.. py:function:: cbm_hbi_null(data, fname_cbm)

   cbm_hbi_null implements hierarchical Bayesian inference (HBI) under the null hypothesis.

   Parameters:
   data: Data for all subjects.
   fname_cbm: The fitted cbm (or its file path) by cbm_hbi.

   Returns:
   cbm, cbm0: Updated cbm structure and cbm0 result.


.. py:function:: hbi_bound(bound, lastmodule)

   Updates the variational lower bound after each step.

   :param bound: Dictionary containing the bound information.
   :param lastmodule: The last module that was updated ('qHZ', 'qmutau', or 'qm').
   :return: Updated bound dictionary and the change in lower bound (dL).


.. py:function:: hbi_prog(prog, L, alpha, thetabar, Sdiag)

   Calculates parameters for testing convergence.

   :param prog: List of dictionaries containing previous convergence parameters.
   :param L: Current lower bound value.
   :param alpha: Current alpha values.
   :param thetabar: List of current thetabar values for each model.
   :param Sdiag: List of current Sdiag values for each model.
   :return: Tuple containing dprog (dictionary of convergence parameters) and updated prog list.


.. py:function:: hbi_qhquad(models, data, pconfig, qmutau, qh, fid, opt_parallel)

   Updates individual posterior q(H|Z)


.. py:function:: hbi_qHZ(qmutau, qm, qh, thetabar, Sdiag)

.. py:function:: hbi_qm(pm, Nbar)

   Updates q(m) for the Dirichlet distribution.

   :param pm: A dictionary containing 'limInf', 'logC', and 'alpha' keys for the prior Dirichlet distribution.
   :param Nbar: An array of shape (K,) containing the effective number of samples assigned to each of the K models.
   :return: A tuple of (qm, bound) where both are dictionaries representing the updated q(m) and the variational lower bound components, respectively.


.. py:function:: hbi_qmutau(pmutau, Nbar, thetabar, Sdiag)

.. py:function:: hbi_sumstats(r, qh)

   Calculates summary statistics for HBI.

   :param r: Matrix of responsibilities (K x N).
   :param qh: Dictionary containing 'theta' and 'Ainvdiag', both are lists of (Dk x N) arrays where Dk is the parameter dimension for model k.
   :return: Tuple of Nbar (array of shape K), thetabar (list of arrays), and Sdiag (list of arrays).


.. py:function:: cbm_hbi_ttest(cbm, k, m, d=None)

   Uses the hierarchical errorbars computed by cbm_hbi to make an inference
   about a parameter at the population level.

   Parameters:
   cbm: The fitted cbm object (can also be a filepath to a serialized cbm object).
   k: Index of the model of interest in the cbm file.
   m: The null hypothesis value (the test will compare against this value).
   d: Indices of the parameters of interest (optional).

   Returns:
   p: p-value of the test.
   stats: Dictionary containing t-statistics, p-value, and degrees of freedom.

   Adapted to Python by Michael Pereira based on original implementation in MATLAB
   by Payam Piray.


.. py:function:: cbm_hbi_plot(cbm, model_names=None, param_names=None, transform=None, k=None)

