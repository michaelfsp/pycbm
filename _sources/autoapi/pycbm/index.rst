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
   pycbm.cbm_lap_aggregate
   pycbm.cbm_loggaussian
   pycbm.cbm_quad_lap
   pycbm.neglogloggaussian
   pycbm.quad_map
   pycbm.cbm_hbi_config
   pycbm.cbm_optim_config
   pycbm.cbm_hbi
   pycbm.cbm_hbi_hbi
   pycbm.cbm_hbi_init
   pycbm.cbm_hbi_null
   pycbm.cbm_hbi_ttest
   pycbm.hbi_bound
   pycbm.hbi_prog
   pycbm.hbi_qhquad
   pycbm.hbi_qHZ
   pycbm.hbi_qm
   pycbm.hbi_qmutau
   pycbm.hbi_sumstats
   pycbm.cbm_optim
   pycbm.cbm_hbi_plot
   pycbm.cbm_check_input
   pycbm.logging
   pycbm.save_cbm_to_file
   pycbm.validate_flog
   pycbm.validate_fname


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



.. py:function:: cbm_lap_aggregate(fname_subjs, fname_agg=None)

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


.. py:function:: cbm_quad_lap(data, model, prior, config, fid, mode)

   Quadratic approximation using Laplace approximation.


.. py:function:: neglogloggaussian(theta, model, prior, data, Gconf, Hconf, numba_optims=True)

.. py:function:: quad_map(data, model, prior, config, fid)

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


.. py:function:: cbm_hbi(data, models, fcbm_maps, fname=None, config=None, optimconfigs=None)

   Implements Hierarchical Bayesian Inference (HBI) for model fitting and
   comparison. This is a wrapper around `cbm_hbi_hbi`.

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

   :returns: Dictionary containing the output of HBI. The profile's
             `prior_fallbacks` records (iteration, model, subject) indices,
             all one-based, for updates that used the prior after a fit failure.
   :rtype: dict


.. py:function:: cbm_hbi_hbi(data, user_input, inits, priors)

   Implements Hierarchical Bayesian Inference (HBI) for model fitting and
   comparison.

   :param data: Data for all subjects.
   :type data: iterable
   :param user_input:
                      Dictionary containing keys:

                          models : list
                              List of model functions.
                          fcbm_maps : list
                              List containing filepath of pickle file containing outputs of
                              cbm_lap for each subject.
                          fname : str
                              Filepath to pickle file to be used to save the output of HBI.
                          config : dict
                              Dictionary containing configuration settings for HBI. See
                              `cbm_hbi_config.
                          optimconfigs : dict
                              Dictionary containing configuration settings for optimization.
                              See `cbm_optim_config`.
   :type user_input: dict
   :param inits:
   :type inits: dict
   :param priors:

   :returns: Dictionary containing the output of HBI.
   :rtype: dict


.. py:function:: cbm_hbi_init(flap, hyper, limInf=False, initialize_r='all_r_1', families=None)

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
   :param families: Not in practical use. Default is `None`.
   :type families: {None, collection}

   :returns:

             Dictionary containing keys:

                 qh : dict
                     Dictionary containing keys:

                         logf : numpy.ndarray
                             Array of shape (K,N), where K is the number of models
                             and N is the number of subjects, containing log
                             Gaussian of joint model and prior.
                         theta : list
                             List of parameter value estimates obtained by cbm_lap
                             of length K, where K is the number of models. Each
                             element of this list is in turn a numpy.ndarray of
                             shape (N,D_k) where N is the number of subjects and
                             D_k is the number of parameters in model K.
                         Ainvdiag : list
                             List of parameter value estimates obtained by cbm_lap
                             of length K, where K is the number of models. Each
                             element of this list is in turn a numpy.ndarray of
                             shape (N,D_k) where N is the number of subjects and
                             D_k is the number of parameters in model K.
                 r : numpy.ndarray
                     Array of shape (K,N), where K is the number of models and N is
                     the number of subjects, containing initialization values for
                     the model subject responsibilities.
                 bound : dict
   :rtype: dict


.. py:function:: cbm_hbi_null(data, fname_cbm, models=None)

   Implements hierarchical Bayesian inference (HBI) under the null hypothesis.
   Used to compute protected exceedance probabilities.

   :param data: Data for all subjects.
   :type data: list
   :param fname_cbm: Either filepath to saved CBM object or CBM dictionary from cbm_hbi.
   :type fname_cbm: str or dict
   :param models: The user can pass directly a list of models as used for cbm_hbi in the
                  run that generated fname_cbm. This is useful for models that don't pickle
                  well.
   :type models: list, optional

   :returns: Updated CBM structure with protected exceedance probabilities and the
             null model's `null_prior_fallbacks` in the fit profile.
   :rtype: dict


.. py:function:: cbm_hbi_ttest(cbm, k, m, d=None)

   Uses the hierarchical errorbars computed by cbm_hbi to make an inference
   about a parameter at the population level.

   :param cbm: The fitted cbm object or filepath to a serialized cbm object fitted by
               `cbm_hbi`
   :type cbm: object or str
   :param k: Index of the model of interest in the cbm file.
   :type k: int
   :param m: The null hypothesis value. The test will compare against this value,
             i.e. this value indicates the null hypothesis.
   :type m: float
   :param d: Indices of the parameters of interest.
   :type d: array-like, optional

   :returns: * **p** (*float*) -- p-value of the test.
             * **stats** (*dict*) -- Dictionary containing:
               - t : float
                   t-statistics
               - p : float
                   p-value
               - df : int
                   degrees of freedom

   .. rubric:: Notes

   Adapted to Python by Michael Pereira in 2024, based on the original
   implementation in MATLAB by Payam Piray.


.. py:function:: hbi_bound(bound, lastmodule)

   Updates the variational lower bound after each step of the HBI algorithm.

   :param bound: Dictionary containing current bound information including ElogpX, ElogpH, etc.
   :type bound: dict
   :param lastmodule: Name of the last module that was updated ('qHZ', 'qmutau', or 'qm').
   :type lastmodule: str

   :returns: * **bound** (*dict*) -- Updated bound dictionary
             * **dL** (*float*) -- Change in lower bound from previous iteration


.. py:function:: hbi_prog(prog, L, alpha, thetabar, Sdiag)

   Calculates parameters for testing convergence of the HBI algorithm.

   :param prog: List of dictionaries containing previous convergence parameters.
   :type prog: list
   :param L: Current lower bound value.
   :type L: float
   :param alpha: Current alpha values for model frequencies.
   :type alpha: numpy.ndarray
   :param thetabar: List of current mean parameter values for each model.
   :type thetabar: list
   :param Sdiag: List of current parameter variances for each model.
   :type Sdiag: list

   :returns: * *dict* --

               Dictionary containing convergence metrics (dL, dalpha, dx)

                   dL : float
             * *list* -- List with history of convergence metrics for every iteration


.. py:function:: hbi_qhquad(models, data, pconfig, qmutau, qh, fid, opt_parallel)

   Updates individual posterior q(H|Z) for each subject and model.

   :param models: List of model functions.
   :type models: list
   :param data: List of data for each subject.
   :type data: list
   :param pconfig: List of configuration dictionaries for each model.
   :type pconfig: list
   :param qmutau: List of dictionaries containing variational parameters for mu and tau.
   :type qmutau: list
   :param qh: Dictionary containing current individual posterior parameters.
   :type qh: dict
   :param fid: File handle for logging output.
   :type fid: file object or None
   :param opt_parallel: Whether to run optimization in parallel using Ray.
   :type opt_parallel: bool

   :returns: Updated individual posterior parameters containing:
             - logf: Log likelihood values
             - theta: Parameter estimates
             - Ainvdiag: Diagonal of inverse Hessian
             - logdetA: Log determinant of Hessian
             - prior_fallbacks: One-based (model, subject) indices of updates that used
               the prior mean and precision.
   :rtype: dict


.. py:function:: hbi_qHZ(qmutau, qm, qh, thetabar, Sdiag)

   Updates the variational parameters for q(H,Z), which represents the joint posterior
   distribution over individual parameters (H) and model assignments (Z) in the
   Hierarchical Bayesian Inference framework.

   :param qmutau: List of dictionaries containing variational parameters for the group-level
                  mean (mu) and precision (tau) parameters for each model. Each dictionary
                  contains:
                  - a : array-like
                      Group-level mean parameters
                  - Etau : array-like
                      Expected precision parameters
                  - Elogtau : array-like
                      Expected log precision parameters
   :type qmutau: list
   :param qm: Dictionary containing variational parameters for model frequencies, including:
              - limInf : bool
                  Whether using infinite alpha values
              - Elogm : array-like
                  Expected log model probabilities
   :type qm: dict
   :param qh: Dictionary containing current individual posterior parameters:
              - logf : array-like
                  Log likelihood values
              - logdetA : array-like
                  Log determinant of Hessian matrices
   :type qh: dict
   :param thetabar: List of mean parameter values for each model
   :type thetabar: list
   :param Sdiag: List of parameter variances for each model
   :type Sdiag: list

   :returns:

             - r : numpy.ndarray
                 Updated responsibilities matrix of shape (K,N) where K is number of models
                 and N is number of subjects
             - bound : dict
                 Dictionary containing bound components:
                 - module : str
                     Name of module ("qHZ")
                 - ElogpX : array-like
                     Expected log likelihood
                 - ElogpH : array-like
                     Expected log prior on parameters
                 - ElogpZ : array-like
                     Expected log prior on model assignments
                 - ElogqH : array-like
                     Expected log variational distribution on parameters
                 - ElogqZ : array-like
                     Expected log variational distribution on model assignments
   :rtype: tuple


.. py:function:: hbi_qm(pm, Nbar)

   Updates q(m) for the Dirichlet distribution.

   :param pm: A dictionary containing 'limInf', 'logC', and 'alpha' keys for the prior Dirichlet distribution.
   :param Nbar: An array of shape (K,) containing the effective number of samples assigned to each of the K models.
   :return: A tuple of (qm, bound) where both are dictionaries representing the updated q(m) and the variational lower bound components, respectively.


.. py:function:: hbi_qmutau(pmutau, Nbar, thetabar, Sdiag)

   Update variational parameters for the Gaussian-Gamma distribution over mu
   and tau, q(mu, tau)

   This function performs variational updates for the parameters of the Gaussian-Gamma
   distribution over the group-level mean (mu) and precision (tau) parameters in the
   hierarchical Bayesian inference model.

   :param pmutau: Prior parameters for mu and tau distributions, containing dictionaries with
                  keys 'a', 'beta', 'nu', 'sigma' for each group.
   :type pmutau: list
   :param Nbar: Number of observations for each group.
   :type Nbar: array-like
   :param thetabar: Mean of subject-level parameters for each group.
   :type thetabar: array-like
   :param Sdiag: Diagonal elements of the covariance matrix for each group.
   :type Sdiag: array-like

   :returns: * **qmutau** (*list*) -- Updated variational parameters for mu and tau distributions.
             * **bound** (*dict*) -- Components of the variational bound related to mu and tau.


.. py:function:: hbi_sumstats(r, qh)

   Calculates summary statistics of HBI.

   :param r: Matrix of responsibilities (K x N), where K is the number of models and
             N is the number of subjects.
   :type r: numpy.ndarray
   :param qh: Dictionary containing keys 'theta' and 'Ainvdiag', both of which are
              lists of length K of (N x D_k) arrays where D_k is the parameter
              dimension for model k.
   :type qh: dict

   :returns: * *numpy.ndarray* -- One-dimensional array of length K, where K is number of models, with
               the estimated number of subjects expressing each model. See eq. 11 in
               Piray et at 2019.
             * *list* -- List of one-dimensional arrays of length D_k, where D_k is the number
               of parameters in each model, containing population level parameter
               value estimates. See eq. 12 in Piray et at 2019.
             * *list* -- List of one-dimensional arrays of length D_k, where D_k is the number
               of parameters in each model, containing population level parameter
               value variances. See eq. 13 in Piray et at 2019.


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


.. py:function:: cbm_optim(h, optconfig, rng, grad=False, hess=None, numrep=1, init0=[], fid=None)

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

.. py:function:: save_cbm_to_file(cbm, fname)

.. py:function:: validate_flog(arg)

   Validate log file configuration.

   :param arg: The log file configuration to validate.
   :return: The validated log file configuration.


.. py:function:: validate_fname(arg)

   Validate filename for saving outputs.

   :param arg: The filename to validate.
   :return: The validated filename or None if invalid.


