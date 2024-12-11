pycbm.jax.cbm_jax
=================

.. py:module:: pycbm.jax.cbm_jax


Attributes
----------

.. autoapisummary::

   pycbm.jax.cbm_jax.neglogloggaussian_jaxjit
   pycbm.jax.cbm_jax.neglogloggaussian_jax_jac
   pycbm.jax.cbm_jax.neglogloggaussian_jax_jacjit
   pycbm.jax.cbm_jax.neglogloggaussian_jax_hess
   pycbm.jax.cbm_jax.neglogloggaussian_jax_hessjit
   pycbm.jax.cbm_jax.neglogloggaussian_jax_jithess_from_jac


Functions
---------

.. autoapisummary::

   pycbm.jax.cbm_jax.cbm_loggaussian_jax
   pycbm.jax.cbm_jax.neglogloggaussian_jax
   pycbm.jax.cbm_jax.hjac
   pycbm.jax.cbm_jax.neglogloggaussian_jaxjitjac
   pycbm.jax.cbm_jax.neglogloggaussian_jaxjitjachess


Module Contents
---------------

.. py:function:: cbm_loggaussian_jax(theta, model, prior, data, Gconf='off', Hconf='off')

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


.. py:function:: neglogloggaussian_jax(theta, model, prior, data, Gconf, Hconf)

.. py:data:: neglogloggaussian_jaxjit

.. py:data:: neglogloggaussian_jax_jac

.. py:data:: neglogloggaussian_jax_jacjit

.. py:data:: neglogloggaussian_jax_hess

.. py:data:: neglogloggaussian_jax_hessjit

.. py:function:: hjac(theta, model, prior, data, Gconf, Hconf)

.. py:data:: neglogloggaussian_jax_jithess_from_jac

.. py:function:: neglogloggaussian_jaxjitjac(theta, model, prior, data, Gconf, Hconf)

.. py:function:: neglogloggaussian_jaxjitjachess(theta, model, prior, data, Gconf, Hconf)

