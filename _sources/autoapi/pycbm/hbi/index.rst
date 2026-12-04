pycbm.hbi
=========

.. py:module:: pycbm.hbi


Functions
---------

.. autoapisummary::

   pycbm.hbi._compute_ElogpH
   pycbm.hbi._fallback_warning_context
   pycbm.hbi.cbm_hbi
   pycbm.hbi.cbm_hbi_init
   pycbm.hbi.init_cluster_r
   pycbm.hbi.cbm_hbi_hbi
   pycbm.hbi.hbi_sumstats
   pycbm.hbi.hbi_qmutau
   pycbm.hbi.hbi_qm
   pycbm.hbi.hbi_qHZ
   pycbm.hbi.hbi_qhquad
   pycbm.hbi.hbi_prog
   pycbm.hbi.hbi_bound
   pycbm.hbi.cbm_hbi_null
   pycbm.hbi.cbm_hbi_ttest
   pycbm.hbi.calculate_r_k_stable


Module Contents
---------------

.. py:function:: _compute_ElogpH(Nk, Dk, beta_k, ElogdetT_k, Etau_k, Sdiag_k, thetabar_k, a_k)

.. py:function:: _fallback_warning_context(isnull)

   Return (stacklevel, profile_key) for prior-fallback warnings.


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


.. py:function:: init_cluster_r(lme, alpha0)

   Init HBI by estimating the contribution of each model to each subject's
   data by computing the posterior belief g(i,k)=q(m_i=k|y_i) that model k
   generated the data for the i-th subject.

   :param lme: Numpy array of shape (N,K) with log model evidences estimated by
               cbm_lap, where N is the number of subjects and K is the number of
               models.
   :type lme: numpy.ndarray
   :param alpha0: A 1-dimensional collection of alpha values for the Dirichlet prior.
   :type alpha0: list of float, tuple of float, or numpy.ndarray

   :returns: Numpy array of shape (N,K) with posterior beliefs as values for
             initialization of model responsibilities, where N is the number of
             subjects and K is the number of models.
   :rtype: numpy.ndarray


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


.. py:function:: hbi_qm(pm, Nbar)

   Updates q(m) for the Dirichlet distribution.

   :param pm: A dictionary containing 'limInf', 'logC', and 'alpha' keys for the prior Dirichlet distribution.
   :param Nbar: An array of shape (K,) containing the effective number of samples assigned to each of the K models.
   :return: A tuple of (qm, bound) where both are dictionaries representing the updated q(m) and the variational lower bound components, respectively.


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


.. py:function:: hbi_bound(bound, lastmodule)

   Updates the variational lower bound after each step of the HBI algorithm.

   :param bound: Dictionary containing current bound information including ElogpX, ElogpH, etc.
   :type bound: dict
   :param lastmodule: Name of the last module that was updated ('qHZ', 'qmutau', or 'qm').
   :type lastmodule: str

   :returns: * **bound** (*dict*) -- Updated bound dictionary
             * **dL** (*float*) -- Change in lower bound from previous iteration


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


.. py:function:: calculate_r_k_stable(logrho, k)

   Calculates the k-th row of the softmax probabilities for logrho columns
   using a numerically stable method.

   Equivalent to calculating:
   r[k, :] = 1.0 / np.sum(np.exp(logrho - logrho[k, np.newaxis]), axis=0)
   but avoids overflow/underflow issues with standard float precision.

   :param logrho: 2D array (K x M) of log values.
   :type logrho: np.ndarray
   :param k: The index of the row to calculate (0 <= k < K).
   :type k: int

   :returns: 1D array (M,) corresponding to the stable calculation of r[k, :].
   :rtype: np.ndarray


