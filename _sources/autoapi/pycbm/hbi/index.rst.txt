pycbm.hbi
=========

.. py:module:: pycbm.hbi


Functions
---------

.. autoapisummary::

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


Module Contents
---------------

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


.. py:function:: init_cluster_r(lme, alpha0)

.. py:function:: cbm_hbi_hbi(data, user_input, inits, priors)

.. py:function:: hbi_sumstats(r, qh)

   Calculates summary statistics for HBI.

   :param r: Matrix of responsibilities (K x N).
   :param qh: Dictionary containing 'theta' and 'Ainvdiag', both are lists of (Dk x N) arrays where Dk is the parameter dimension for model k.
   :return: Tuple of Nbar (array of shape K), thetabar (list of arrays), and Sdiag (list of arrays).


.. py:function:: hbi_qmutau(pmutau, Nbar, thetabar, Sdiag)

.. py:function:: hbi_qm(pm, Nbar)

   Updates q(m) for the Dirichlet distribution.

   :param pm: A dictionary containing 'limInf', 'logC', and 'alpha' keys for the prior Dirichlet distribution.
   :param Nbar: An array of shape (K,) containing the effective number of samples assigned to each of the K models.
   :return: A tuple of (qm, bound) where both are dictionaries representing the updated q(m) and the variational lower bound components, respectively.


.. py:function:: hbi_qHZ(qmutau, qm, qh, thetabar, Sdiag)

.. py:function:: hbi_qhquad(models, data, pconfig, qmutau, qh, fid, opt_parallel)

   Updates individual posterior q(H|Z)


.. py:function:: hbi_prog(prog, L, alpha, thetabar, Sdiag)

   Calculates parameters for testing convergence.

   :param prog: List of dictionaries containing previous convergence parameters.
   :param L: Current lower bound value.
   :param alpha: Current alpha values.
   :param thetabar: List of current thetabar values for each model.
   :param Sdiag: List of current Sdiag values for each model.
   :return: Tuple containing dprog (dictionary of convergence parameters) and updated prog list.


.. py:function:: hbi_bound(bound, lastmodule)

   Updates the variational lower bound after each step.

   :param bound: Dictionary containing the bound information.
   :param lastmodule: The last module that was updated ('qHZ', 'qmutau', or 'qm').
   :return: Updated bound dictionary and the change in lower bound (dL).


.. py:function:: cbm_hbi_null(data, fname_cbm)

   cbm_hbi_null implements hierarchical Bayesian inference (HBI) under the null hypothesis.

   Parameters:
   data: Data for all subjects.
   fname_cbm: The fitted cbm (or its file path) by cbm_hbi.

   Returns:
   cbm, cbm0: Updated cbm structure and cbm0 result.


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


