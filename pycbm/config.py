import copy
import datetime
from numbers import Real

import numpy as np

from .utils import validate_fname, validate_flog, valid_range


def cbm_hbi_config(pconfig=None):
    """
    Configure HBI algorithm with default values and validate specific fields.

    Parameters
    ----------
    pconfig : dict, optional
        A dictionary containing the configuration settings. It can include the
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

    Raises
    ------
    AssertionError
        When incompatible parameter values are detected.

    Returns
    -------
    dict
        Dictionary with merger of specified configuration parameters and default
        values.
    """
    if pconfig is None:
        pconfig = {}
    else:
        pconfig = copy.deepcopy(pconfig)

    # Set default values
    fname_prog_default = (
        f"cbm_hbi_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.pickle"
    )

    # Validate and set 'fname_prog' and 'save_prog'
    if "fname_prog" in pconfig and pconfig["fname_prog"]:
        save_prog = True
    else:
        pconfig["fname_prog"] = fname_prog_default

    # Set default configuration
    defaults = {
        "verbose": True,
        "save_prog": False,
        "flog": False,
        "initialize": "all_r_1",
        "maxiter": 50,
        "tolx": 0.01,  # Increase to have faster fitting
        "tolL": -np.log(0.5),
        "parallel": False,
    }

    # Update pconfig with defaults where not already set
    for key, value in defaults.items():
        pconfig.setdefault(key, value)

    # Validate 'fname_prog' and 'flog'
    pconfig["fname_prog"] = (
        validate_fname(pconfig["fname_prog"])
        if "fname_prog" in pconfig
        else fname_prog_default
    )
    pconfig["flog"] = validate_flog(pconfig["flog"])

    assert pconfig["initialize"] in ("all_r_1", "cluster_r")
    assert np.isscalar(pconfig["tolx"])
    assert np.isscalar(pconfig["tolL"])
    assert isinstance(pconfig["verbose"], bool)
    assert isinstance(pconfig["save_prog"], bool)
    assert isinstance(pconfig["parallel"], bool)

    # Handle parallel configuration
    # TODO: implement this
    # if pconfig.get("parallel", False):
    #     parallel_defaults = {
    #         "loop_runtime": 30,
    #         "loop_maxruntime": 90,
    #         "loop_pausesec": 30,
    #         "loop_maxnumrun": 3,
    #         "loop_discard_bad": True,
    #     }
    #     for key, value in parallel_defaults.items():
    #         pconfig.setdefault(key, value)
    #
    #     assert np.isscalar(pconfig["loop_runtime"])
    #     assert np.isscalar(pconfig["loop_maxruntime"])
    #     assert np.isscalar(pconfig["loop_pausesec"])
    #     assert np.isscalar(pconfig["loop_maxnumrun"])
    #     assert isinstance(pconfig["loop_discard_bad"], bool)

    if pconfig["save_prog"] is False:
        pconfig["fname_prog"] = None

    return pconfig


def cbm_optim_config(d, optconfig=None):
    """
    Configures optimization algorithm parameters for cbm_lap and cbm_hbi.

    Parameters
    ----------
    d : int
        Number of model parameters to be estimated.
    optconfig : dict, optional
        A dictionary containing the configuration settings. It can include the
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

    Raises
    ------
    ValueError
        When incompatible parameter values are detected.

    Returns
    -------
    dict
        Dictionary with merger of specified configuration parameters and default
        values.
    """
    # Default configuration
    if optconfig is None:
        optconfig = {}
    else:
        optconfig = copy.deepcopy(optconfig)

    default_config = {
        "verbose": True,
        "save_data": False,  # TODO: save_data=True is not yet implemented
        "interface": "scipy",  # scipy, optimagic, jaxopt, jax, pybads
        "algorithm": "BFGS",  # BFGS, L-BFGS-B, ScipyBFGS; for interface == "scipy" it should be "BFGS"; L-BFGS-B is not recommended
        "gradient": "off",
        "hessian": "off",
        "numerical_jac_method": "3-point",
        "objective_limit": -1e-10,
        "maxiter": 400,
        "tol": None,
        "ftol": None,
        "gtol": None,
        "eps": None,
        "disp": False,  # display optimizer interim results
        "range": np.array(
            [
                # np.full(d, -5.0),
                # np.full(d, 5.0),
                np.full(d, -2.50),
                np.full(d, 2.50),
            ]
        ),
        # tolgrad and tolgrad_liberal are not in use either in MATLAB or in this code
        "tolgrad": 0.001001,  # used as a stopping condition in cbm_optim
        # it is the value against which the sum of Gradients is compared
        "tolgrad_liberal": [0.1],  # used as a fallback for the previous
        # value when optimization isn't successful in the first round
        "inits": [],
        "numinit": min(7 * d, 100),
        "numinit_med": 70,
        "numinit_up": 100,
        "prior_for_bads": True,
        "explicit_hess": "numdifftools",  # False, 'numdifftools' or 'optimagic'
        # TODO: actually implement "fallback_hess" and separate it from explicit_hess
        "fallback_hess": "numdifftools",  # numdifftools or optimagic
        "parallel": False,
        "parallel_inits": False,
        "jax_fun_mode": None,  # {None, nojit, jit, fun_and_jac, fun_jac_and_hess}
        "jax_jac_mode": None,  # {None, nojit, jit}
        "jax_hess_mode": None,  # {None, nojit, jit}
        # separator
        # TODO: remove implicit?
        "implicit": False,
        "numba_optims": True,
        "jaxopt_jit": False,
    }

    # Update defaults with user-provided configurations
    for key, value in default_config.items():
        optconfig.setdefault(key, value)

    # Validate specific configurations
    if optconfig["algorithm"].lower() not in [
        "bfgs",  # scipy and jaxopt
        "l-bfgs-b",  # scipy
        "newton-cg",
        "trust-ncg",
        "trust-krylov",
        "trust-exact",
        "nlopt_lbfgsb",
        "fides",
        "scipybfgs",  # jaxopt
        "scipylbfgsb",  # jaxopt
        "lbfgs",  # jaxopt
    ]:
        raise ValueError(
            "Algorithm must be 'BFGS', 'L-BFGS-B', 'Newton-CG', 'trust-ncg', 'trust-krylov', 'trust-exact', 'nlopt_lbfgsb' or 'fides'"
        )
    if optconfig["gradient"].lower() not in ["on", "off"]:
        raise ValueError("Gradient must be 'on' or 'off'")
    if optconfig["hessian"].lower() not in ["on", "off"]:
        raise ValueError("Hessian must be 'on' or 'off'")
    interface = optconfig["interface"].lower()
    algorithm = optconfig["algorithm"].lower()
    ftol_supported = interface == "scipy" and algorithm == "l-bfgs-b"
    gtol_supported = (
        interface == "scipy"
        and algorithm in ("bfgs", "l-bfgs-b", "trust-ncg", "trust-exact", "trust-krylov")
    ) or (interface == "jaxopt" and algorithm == "bfgs")
    for key, supported in (("ftol", ftol_supported), ("gtol", gtol_supported)):
        value = optconfig.get(key)
        if value is not None:
            if not supported:
                raise ValueError(
                    f"{key} is not supported for interface '{optconfig['interface']}' "
                    f"with algorithm '{optconfig['algorithm']}'."
                )
            if (
                isinstance(value, bool)
                or not isinstance(value, Real)
                or not np.isfinite(value)
                or value < 0
            ):
                raise ValueError(f"{key} must be a finite nonnegative number or None.")
    if not valid_range(d, optconfig["range"]):
        raise ValueError("Invalid range configuration")

    if (
        optconfig["algorithm"].lower() == "trust-region"
        and optconfig["gradient"].lower() == "off"
    ):
        raise ValueError("For trust-region algorithm, gradient should be on.")

    if (
        optconfig["interface"].lower() == "optimagic"
        and not optconfig["explicit_hess"]
        and optconfig["algorithm"] != "fides"
    ):
        # TODO: check if this is still true
        raise ValueError(
            "For interface 'optimagic' with an algorithm other than 'fides', 'explicit_hess' must be either 'numdifftools' or 'optimagic' because currently optimagic doesn't yield Hessian approximations for other algorithms..."
        )

    return optconfig
