pycbm.exceedance
================

.. py:module:: pycbm.exceedance


Functions
---------

.. autoapisummary::

   pycbm.exceedance.cbm_hbi_exceedance
   pycbm.exceedance.compute_exceedance
   pycbm.exceedance.dirichlet_exceedance


Module Contents
---------------

.. py:function:: cbm_hbi_exceedance(alpha, L=np.nan, L0=np.nan, calc_pxp_bor=False, Nsamp=1000000.0)

   Calculate exceedance probabilities, protected exceedance probabilities,
   and the Bayesian Omnibus Risk (BOR).

   Parameters:
   ----------
   alpha : array-like
       Parameters of q(m) computed by cbm_hbi representing the Dirichlet distribution.
   L : float, optional
       Log-evidence computed by cbm_hbi. Required if calc_pxp_bor is True.
   L0 : float, optional
       Log-evidence under the null hypothesis computed by cbm_hbi_null. Required if calc_pxp_bor is True.
   calc_pxp_bor : bool, default=False
       Whether to return protected exceedance probabilities and Bayesian Omnibus Risk as separate outputs.
   Nsamp : int, default=1e6
       Number of samples to use in computing exceedance probability. Only applicable
       when number of models is larger than 2 (K>2), as for K=2 a sampling approach
       is not required.

   Returns:
   -------
   if calc_pxp_bor is False:
       exceedance : dict
           A dictionary containing all exceedance information ('xp', 'pxp', 'bor', 'alpha', 'L', 'L0').
   if calc_pxp_bor is True:
       exceedance : dict
           A dictionary containing all exceedance information.
       xp : ndarray
           Exceedance probabilities for each model.
       pxp : ndarray
           Protected exceedance probabilities for each model.
       bor : float
           Bayesian Omnibus Risk.


.. py:function:: compute_exceedance(alpha, L=np.nan, L0=np.nan, Nsamp=1000000.0)

   Computes the exceedance probability (XP) for a given set of Dirichlet parameters (alpha). If the
   log-evidence (L), log-evidence under the null hypothesis (L0) are provided, it also returns
   the protected exceedance probability (PXP) and the Bayesian Omnibus Risk (BOR).

   Parameters:
   alpha : array-like
       Dirichlet parameters representing the prior probabilities of each model.
   L : float
       Log-evidence of the model.
   L0 : float
       Log-evidence under the null hypothesis.
   Nsamp : int
       Number of samples to use for estimating exceedance probabilities
       when comparing more than two models.

   Returns:
   xp : ndarray
       Exceedance probabilities for each model.
   pxp : ndarray
       Protected exceedance probabilities for each model.
   bor : float
       Bayesian Omnibus Risk.


.. py:function:: dirichlet_exceedance(alpha, Nsamp=1000000.0)

   Compute exceedance probabilities for a Dirichlet distribution.

   Parameters:
   alpha : array-like
       Dirichlet parameters.
   Nsamp : int, optional
       Number of samples used to compute exceedance probabilities. Default is 1e6.

   Returns:
   xp : ndarray
       Exceedance probabilities.


