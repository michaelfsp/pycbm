pycbm.utils
===========

.. py:module:: pycbm.utils


Functions
---------

.. autoapisummary::

   pycbm.utils.cbm_check_input
   pycbm.utils.validate_fname
   pycbm.utils.validate_flog
   pycbm.utils.valid_range
   pycbm.utils.logging
   pycbm.utils.save_cbm_to_file


Module Contents
---------------

.. py:function:: cbm_check_input(mu, hfunc, data, fname=None)

   Check if the model function can be evaluated at the mean for each data sample.

   Parameters:
   - mu: numpy array representing the mean.
   - hfunc: The model function handle, which should accept mu and a single data sample.
   - data: A list of data samples.
   - fname: Optional filename to attempt writing to as an additional check.

   Returns:
   - ok: Boolean indicating whether all checks passed.


.. py:function:: validate_fname(arg)

   Validate filename for saving outputs.

   :param arg: The filename to validate.
   :return: The validated filename or None if invalid.


.. py:function:: validate_flog(arg)

   Validate log file configuration.

   :param arg: The log file configuration to validate.
   :return: The validated log file configuration.


.. py:function:: valid_range(d, arg)

   Validate the 'range' configuration parameter.


.. py:function:: logging(verbose, fid, message)

.. py:function:: save_cbm_to_file(cbm, fname)

