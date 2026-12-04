pycbm.optim
===========

.. py:module:: pycbm.optim


Classes
-------

.. autoapisummary::

   pycbm.optim.OptimResults


Functions
---------

.. autoapisummary::

   pycbm.optim._extract_derivative
   pycbm.optim.optim_scipy
   pycbm.optim.optim_jaxopt
   pycbm.optim.optim_jax
   pycbm.optim.optim_optimagic
   pycbm.optim.optim_pybads
   pycbm.optim.optim_pdfo
   pycbm.optim.cbm_optim
   pycbm.optim._failure_reason
   pycbm.optim._log_optimization_attempts
   pycbm.optim.cbm_optim_single_process
   pycbm.optim.cbm_optim_parallel_inits
   pycbm.optim.cbm_optim_shard


Module Contents
---------------

.. py:function:: _extract_derivative(result)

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


.. py:function:: optim_scipy(h, init, optconfig, grad=False, hess=None, callback=None)

.. py:function:: optim_jaxopt(h, init, optconfig, grad=False, hess=None, callback=None)

.. py:function:: optim_jax(h, init, optconfig)

.. py:function:: optim_optimagic(h, init, optconfig, grad=False)

.. py:function:: optim_pybads(h, init, rng, optconfig)

.. py:function:: optim_pdfo(h, init, optconfig=None, callback=None)

.. py:function:: cbm_optim(h, optconfig, rng, grad=False, hess=None, numrep=1, init0=[], fid=None)

.. py:function:: _failure_reason(result)

.. py:function:: _log_optimization_attempts(failures, attempted, flag, verbose, fid)

.. py:function:: cbm_optim_single_process(h, optconfig, rng, grad=False, hess=None, numrep=1, init0=[], fid=None)

   parameters:
   -----------
       h:  function
       grad: (boolean) whether h returns the the gradient of h as a second output, i.e., (h, grad(h))
       hess: (None or function) function yielding the Hessian of h


.. py:function:: cbm_optim_parallel_inits(h, optconfig, rng, grad=False, hess=None, numrep=1, init0=[], fid=None)

   parameters:
   -----------
       h:  function
       grad: (boolean) whether h returns the the gradient of h as a second output, i.e., (h, grad(h))
       hess: (None or function) function yielding the Hessian of h


.. py:function:: cbm_optim_shard(h, optconfig, rng, grad=False, hess=None, init=None)

