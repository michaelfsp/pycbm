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

.. py:function:: cbm_hbi_exceedance(alpha, L=np.nan, L0=np.nan, calc_pxp_bor=False)

   Calculate exceedance probabilities, protected exceedance probabilities,
   and the Bayesian Omnibus Risk (BOR).

   Parameters:
   - alpha: Parameters of q(m) computed by cbm_hbi.
   - L: Log-evidence computed by cbm_hbi.
   - L0: Log-evidence under the null hypothesis computed by cbm_hbi_null.

   Returns:
   - exceedance: A dict containing all exceedance info.
   - xp: Exceedance probability.
   - pxp: Protected exceedance probability.
   - bor: Bayesian Omnibus Risk.


.. py:function:: compute_exceedance(alpha, L, L0, Nsamp)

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


