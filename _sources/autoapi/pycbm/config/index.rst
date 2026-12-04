pycbm.config
============

.. py:module:: pycbm.config


Functions
---------

.. autoapisummary::

   pycbm.config.cbm_hbi_config
   pycbm.config.cbm_optim_config


Module Contents
---------------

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
                           Currently not implemented!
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
                         jax_fun_mode : {None, 'nojit', 'jit', 'fun_and_jac','fun_jac_and_hess'}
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
                             differences. Default is `None`.
                         disp : bool
                             Whether to display optimizer interim results. Default is `False`.
                         tol : {None, float}
                             Generic optimizer tolerance. Its interpretation depends on the
                             algorithm. For SciPy L-BFGS-B it sets both `ftol` and `gtol`
                             unless they are supplied explicitly. Default is `None`.
                         ftol : {None, float}
                             Relative objective reduction tolerance for SciPy L-BFGS-B.
                             If omitted or None, use the optimizer's setting from `tol`
                             or its default.
                         gtol : {None, float}
                             Gradient norm tolerance for SciPy BFGS, L-BFGS-B, trust-ncg,
                             trust-exact, and trust-krylov, as well as JAXopt BFGS.
                             If omitted or None, use the optimizer's setting from `tol`
                             or its default. This is separate from pyCBM's `tolgrad`,
                             which checks the gradient at the returned point.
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
                         numba_optims : bool
                             Whether to use numba performance optimizations in the optimizer loops. Default is `True`.
                         save_data : bool
                             Whether to save the input data in the output dictionary under
                             ["input"]["data"]. Default is `False`.
   :type optconfig: dict, optional

   :raises ValueError: When incompatible parameter values are detected.

   :returns: Dictionary with merger of specified configuration parameters and default
             values.
   :rtype: dict


