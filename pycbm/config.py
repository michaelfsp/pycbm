import datetime
import copy

import numpy as np

from .utils import validate_fname, validate_flog, valid_range


def cbm_hbi_config(pconfig=None):
    """
    Configure HBI algorithm with default values and validate specific fields.

    :param pconfig: Dictionary with initial configuration values.
    :return: Updated and validated configuration dictionary.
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
    if pconfig.get("parallel", False):
        parallel_defaults = {
            "loop_runtime": 30,
            "loop_maxruntime": 90,
            "loop_pausesec": 30,
            "loop_maxnumrun": 3,
            "loop_discard_bad": True,
        }
        for key, value in parallel_defaults.items():
            pconfig.setdefault(key, value)

        assert np.isscalar(pconfig["loop_runtime"])
        assert np.isscalar(pconfig["loop_maxruntime"])
        assert np.isscalar(pconfig["loop_pausesec"])
        assert np.isscalar(pconfig["loop_maxnumrun"])
        assert isinstance(pconfig["loop_discard_bad"], bool)

    if pconfig["save_prog"] is False:
        pconfig["fname_prog"] = None

    return pconfig


def cbm_optim_config(d, optconfig=None):
    """
    Configures optimization algorithm parameters for cbm_lap and cbm_hbi.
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
        # "tol": 1e-6,
        "tol": None,
        # "eps": np.sqrt(np.finfo(float).eps),
        "eps": None,
        "disp": False,  # display optimizer interim results
        "range": np.array(
            [
                np.full(d, -5.0),
                np.full(d, 5.0),
            ]
        ),  # Replaces MATLAB's -5*ones(1,d);5*ones(1,d)
        # tolgrad and tolgrad_liberal are not in use either in MATLAB or in this code
        "tolgrad": 0.001001,  # used as a stopping condition in cbm_optim
        # it is the value against which the sum of Gradients is compared
        "tolgrad_liberal": [0.1],  # used as a fallback for the previous
        # value when optimization isn't successful in the first round
        "inits": [],
        "numinit": min(7 * d, 100),
        "numinit_med": 70,
        "numinit_up": 100,
        "prior_for_bads": 1,
        "explicit_hess": "numdifftools",  # False, 'numdifftools' or 'optimagic'
        # TODO: actually implement "fallback_hess" and separate it from explicit_hess
        "fallback_hess": "numdifftools",  # numdifftools or optimagic
        "parallel": False,
        "jax_fun_mode": None,  # {None, nojit, jit, fun_and_jac, fun_jac_and_hess}
        "jax_jac_mode": None,  # {None, nojit, jit}
        "jax_hess_mode": None,  # {None, nojit, jit}
        # separator
        # TODO: remove implicit?
        "implicit": False,
    }

    # Update defaults with user-provided configurations
    for key, value in default_config.items():
        optconfig.setdefault(key, value)

    # Validate specific configurations
    if optconfig["algorithm"].lower() not in [
        "bfgs",
        "l-bfgs-b",
        "newton-cg",
        "trust-ncg",
        "trust-krylov",
        "trust-exact",
        "nlopt_lbfgsb",
        "fides",
    ]:
        raise ValueError(
            "Algorithm must be 'BFGS', 'L-BFGS-B', 'Newton-CG', 'trust-ncg', 'trust-krylov', 'trust-exact', 'nlopt_lbfgsb' or 'fides'"
        )
    if optconfig["gradient"].lower() not in ["on", "off"]:
        raise ValueError("Gradient must be 'on' or 'off'")
    if optconfig["hessian"].lower() not in ["on", "off"]:
        raise ValueError("Hessian must be 'on' or 'off'")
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
