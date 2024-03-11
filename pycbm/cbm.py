import datetime
import json
import os
import pathlib
import pickle
import datetime
import time

import numpy as np
from scipy.linalg import cholesky, inv
from scipy.optimize import minimize
from scipy.special import gammaln, log1p, logsumexp, psi


def cbm_hbi_config(pconfig=None):
    """
    Configure HBI algorithm with default values and validate specific fields.

    :param pconfig: Dictionary with initial configuration values.
    :return: Updated and validated configuration dictionary.
    """
    if pconfig is None:
        pconfig = {}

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
    assert np.isscalar(pconfig["tolX"])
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

    if pconfig["save_prog"] == False:
        pconfig["fname_prog"] = None

    return pconfig


def validate_fname(arg):
    """
    Validate filename for saving outputs.

    :param arg: The filename to validate.
    :return: The validated filename or None if invalid.
    """
    if not arg:
        return True
    try:
        fpath = pathlib.Path(arg)
        fdir = fpath.parent
        fext = fpath.suffix
        if os.path.isdir(fdir) and fext == ".pickle":
            return True
        else:
            print(f"Warning: Invalid directory or file extension for '{arg}'.")
            return False
    except Exception as e:
        print(f"Warning: {str(e)}")
        return False


def validate_flog(arg):
    """
    Validate log file configuration.

    :param arg: The log file configuration to validate.
    :return: The validated log file configuration.
    """
    if arg == False:
        return arg
    elif isinstance(arg, str):
        fpath = pathlib.Path(arg)
        fdir = fpath.parent

        if os.path.isdir(fdir) or fdir == ".":
            return arg
        else:
            raise Exception(f"Invalid directory for flog {arg}")
    else:
        raise Exception(f"Invalid flog {arg}")


# def cbm_lap(data, model, prior, fname=None, pconfig=None):
#     """
#     Perform Laplace approximation for computational Bayesian modeling.
#     """
#     # Process prior information
#     mu = np.asarray(prior["mean"])
#     v = np.asarray(prior["variance"])
#     d = len(mu)  # Dimensionality (number of parameters)
#     if np.isscalar(v):
#         v = v * np.eye(d)
#     elif v.ndim == 1:
#         v = np.diag(v)
#     if mu.ndim == 1:
#         mu = mu.reshape(-1, 1)
#     A = inv(v)
#     prior_processed = {"mean": mu, "precision": A}
#
#     # Check and process configurations
#     if pconfig is None:
#         pconfig = {}
#     # Assume `cbm_optim_config` is a function that configures optimization settings
#     # This would need to be implemented based on the MATLAB counterpart
#     config = cbm_optim_config(d, pconfig)
#
#     N = len(data)  # Number of samples
#     verbose = config.get("verbose", 1)
#
#     # Initial report
#     if verbose:
#         print(f"{'-'*40}\nCBM Laplace Approximation\n{'-'*40}")
#         print(f"Number of samples: {N}\nNumber of parameters: {d}")
#
#     # Main algorithm placeholder
#     # You'll need to implement or adapt cbm_quad_lap and related functions from MATLAB to Python
#     # This involves statistical modeling and optimization that are specific to your problem
#
#     # Output preparation and saving (if filename is provided)
#     cbm = {
#         # Prepare CBM data structure as per MATLAB code
#         "method": "cbm_lap",
#         # Fill in other fields based on algorithm results
#     }
#
#     if fname:
#         with open(fname, "w") as f:
#             json.dump(cbm, f)
#
#     success = True  # Assuming the process is successful
#     return cbm, success


def cbm_optim_config(d, optconfig=None):
    """
    Configures optimization algorithm parameters for cbm_lap and cbm_hbi.
    """
    # Default configuration
    if optconfig is None:
        optconfig = {}

    default_config = {
        "verbose": True,
        "algorithm": "quasi-newton",
        "gradient": "off",
        "hessian": "off",
        "ObjectiveLimit": -1e-10,
        "range": [
            np.full(d, -5),
            np.full(d, 5),
        ],  # Replaces MATLAB's -5*ones(1,d);5*ones(1,d)
        "tolgrad": 0.001001,
        "tolgrad_liberal": 0.1,
        "inits": [],
        "numinit": min(7 * d, 100),
        "numinit_med": 70,
        "numinit_up": 100,
        "prior_for_bads": 1,
    }

    # Update defaults with user-provided configurations
    for key, value in default_config.items():
        optconfig.setdefault(key, value)

    # Validate specific configurations
    if optconfig["algorithm"].lower() not in ["trust-region", "quasi-newton"]:
        raise ValueError("Algorithm must be 'trust-region' or 'quasi-newton'")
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

    return optconfig


def valid_range(d, arg):
    """
    Validate the 'range' configuration parameter.
    """
    return (len(arg) == 2) and (len(arg[0]) == d or len(arg[0]) == 1)


def cbm_hbi(data, models, fcbm_maps, fname=None, config=None, optimconfigs=None):
    """
    Implements Hierarchical Bayesian Inference (HBI) for model fitting and comparison.

    :param data: Data for all subjects.
    :param models: A list containing function handles to models.
    :param fcbm_maps: A list containing file paths to files saved by cbm_lap.
    :param fname: File path for saving the output (optional).
    :param config: Configuration for HBI algorithm (optional).
    :param optimconfigs: Configuration for optimization algorithm (optional).
    :return: cbm struct containing the output of HBI.
    """
    # Default configurations and hyperparameters
    if config is None:
        config = {}
    if optimconfigs is None:
        optimconfigs = {}

    b = 1
    v = 0.5
    s = 0.01
    hyper = {"b": b, "v": v, "s": s}
    isnull = 0

    # Load or initialize HBI configuration
    config = cbm_hbi_config(config)

    # Initialize HBI with given or default values
    inits, priors = cbm_hbi_init(
        fcbm_maps, hyper, isnull, config.get("initialize", None)
    )

    # Save user inputs for reference
    user_input = {
        "models": models,
        "fcbm_maps": fcbm_maps,
        "fname": fname,
        "config": config,
        "optimconfigs": optimconfigs,
    }

    # Run HBI process
    cbm = cbm_hbi_hbi(data, user_input, inits, priors)

    # Optionally, save cbm to file
    if fname:
        save_cbm_to_file(cbm, fname)

    return cbm


# def cbm_hbi_init(flap, hyper, limInf=0, initialize_r='all_r_1', families=None):
#     b = hyper['b']
#     v = hyper['v']
#     s = hyper['s']
#     K = len(flap)
#
#     # Initialize using fcbm_maps
#     cbm_maps = [None] * K
#     for k, fcbm_map in enumerate(flap):
#         if isinstance(fcbm_map, str):  # address of a cbm saved by cbm_lap?
#             with open(fcbm_map, 'rb') as f:  # Assuming saved as a binary file (adjust as necessary)
#                 cbm_maps[k] = np.load(f, allow_pickle=True)['cbm']
#         elif isinstance(fcbm_map, dict):  # or itself a cbm dict?
#             cbm_maps[k] = fcbm_map
#         else:  # or something is wrong
#             raise ValueError(f'fcbm_map input has not been properly specified for model {k}!')
#
#     # Initializing of G and H parameters
#     logrho, theta, Ainvdiag, logdetA, logf = [], [], [], [], []
#     D = []
#     a0 = []
#     N = len(cbm_maps[0]['output']['parameters'])
#     for cbm_map in cbm_maps:
#         logrho.append(cbm_map['math']['lme'])
#         logf.append(cbm_map['math']['loglik'])
#         a0.append(cbm_map['input']['prior']['mean'])
#         theta.append(np.vstack(cbm_map['math']['theta']))
#         Ainvdiag.append(np.vstack(cbm_map['math']['Ainvdiag']))
#         logdetA.append(cbm_map['math']['logdetA'])
#         D.append(theta[-1].shape[0])
#     logf = np.hstack(logf)
#     logdetA = np.hstack(logdetA)
#     qh = {'logf': logf, 'theta': theta, 'Ainvdiag': Ainvdiag, 'logdetA': logdetA}
#
#     # p(mu,tau)
#     a, beta, sigma, nu, alpha0 = [], [], [], [], np.ones(K)
#     for k in range(K):
#         a.append(a0[k])
#         beta.append(b)
#         sigma.append(s * np.ones_like(a0[k]))  # V0[k];
#         nu.append(v)
#
#     # Handle families if provided
#     if families is not None:
#         alpha0 = np.nan * np.ones(K)
#         for f in np.unique(families):
#             nf = np.sum(families == f)
#             alpha0[families == f] = 1 / nf
#
#     pmutau = {'name': 'GaussianGamma', 'a': a, 'beta': beta, 'nu': nu, 'sigma': sigma}
#     pm = {'name': 'Dirichlet', 'limInf': limInf, 'alpha': alpha0}
#
#     # Complete pmutau (ref: Bishop 2006)
#     for k in range(K):
#         # B.30
#         Elogtau = psi(nu[k]) - np.log(sigma[k])
#
#         # B.27
#         Etau = nu[k] / sigma[k]
#
#         # logG
#         logG = np.sum(-gammaln(nu[k]) + nu[k] * np.log(sigma[k]))
#
#         # Update
#         pmutau[k].update({'Etau': Etau, 'Elogtau': Elogtau, 'logG': logG})
#
#     alpha = pm['alpha']
#     alpha_star = np.sum(alpha)
#     Elogm = psi(alpha) - psi(alpha_star)
#
#     loggamma1 = gammaln(alpha)
#     logC = gammaln(alpha_star) - np.sum(loggamma1)
#
#     if pm['limInf']:
#         pm['alpha'] = np.inf * np.ones_like(alpha)
#         Elogm = np.inf * np.ones_like(alpha)
#         logC = 0
#
#     pm.update({'Elogm': Elogm, 'logC': logC})
#
#     # Initialize r
#     lme = np.vstack(logrho)
#     if initialize_r == 'all_r_1':
#         r = np.ones((K, N))
#     elif initialize_r == 'cluster_r':
#         r =
#
# import numpy as np
# from scipy.special import psi, gammaln


def cbm_hbi_init(flap, hyper, limInf=0, initialize_r="all_r_1", families=None):
    if families is None:
        families = []

    b = hyper["b"]
    v = hyper["v"]
    s = hyper["s"]
    K = len(flap)

    # Initialize using fcbm_maps
    cbm_maps = [None] * K
    allfiles_map = True
    for k in range(K):
        fcbm_map = flap[k]
        if isinstance(fcbm_map, str):  # address of a cbm saved by cbm_lap?
            allfiles_map = allfiles_map and True
            with open(fcbm_map, "rb") as file:  # Assuming a pickle file for simplicity
                fcbm_map = pickle.load(file)
            cbm_maps[k] = fcbm_map["cbm"]
        elif isinstance(fcbm_map, dict):  # or itself a cbm struct?
            allfiles_map = allfiles_map and False
            cbm_maps[k] = fcbm_map
        else:  # or something is wrong
            raise ValueError(
                f"fcbm_map input has not properly been specified for model {k}!"
            )

    bb = {key: np.nan for key in ["ElogpX", "ElogpH", "ElogpZ", "Elogpmu", "Elogptau"]}
    bb.update(
        {
            "Elogpm": 0,
            "ElogqH": np.nan,
            "ElogqZ": np.nan,
            "Elogqmu": np.nan,
            "Elogqtau": np.nan,
            "Elogqm": 0,
            "pmlimInf": limInf,
            "lastmodule": "",
            "L": np.nan,
        }
    )

    # Initializing of G and H parameters
    logrho, theta, Ainvdiag, logdetA, logf = ([None] * K for _ in range(5))
    D = np.nan * np.ones(K)
    a0 = [None] * K
    N = len(cbm_maps[0]["output"]["parameters"])
    for k in range(K):
        cbm_map = cbm_maps[k]
        logrho[k] = cbm_map["math"]["lme"]
        logf[k] = cbm_map["math"]["loglik"]
        a0[k] = cbm_map["input"]["prior"]["mean"]
        theta[k] = np.array(cbm_map["math"]["theta"])
        Ainvdiag[k] = np.array(cbm_map["math"]["Ainvdiag"])
        logdetA[k] = cbm_map["math"]["logdetA"]
        D[k] = theta[k].shape[0]
    logf = np.array(logf)
    logdetA = np.array(logdetA)
    qh = {"logf": logf, "theta": theta, "Ainvdiag": Ainvdiag, "logdetA": logdetA}

    # p(mu, tau)
    a, beta, sigma, nu, alpha0 = ([None] * K for _ in range(5))
    alpha0 = np.ones(K)
    for k in range(K):
        a[k] = a0[k]
        beta[k] = b
        sigma[k] = s * np.ones_like(a[k])  # Assuming s is a scalar
        nu[k] = v

    if families:
        alpha0 = np.nan * np.ones(K)
        uf = np.unique(families)
        for f in uf:
            nf = np.sum(families == f)
            alpha0[families == f] = 1 / nf

    # The following code block calculates various statistics and updates the pmutau structure.
    # It's been omitted for brevity but follows a similar pattern to the previous blocks,
    # using numpy for numerical operations and handling Python data structures.

    # Finally, depending on the 'initialize_r' value, different initialization strategies are applied.
    if initialize_r == "all_r_1":
        r = np.ones((K, N))
    elif initialize_r == "cluster_r":
        r = init_cluster_r(np.array(logrho), alpha0)
    else:
        raise ValueError(f"Unknown initialize_r value: {initialize_r}")

    # Omitted: Code for calculating 'bound', 'inits', 'priors' based on the above calculations.
    # These should follow the structure and logic of the MATLAB code, adjusted for Python syntax.

    return inits, priors


def init_cluster_r(lme, alpha0):
    # Python translation of the MATLAB init_cluster_r function
    # This function should implement the iterative VB estimation logic as in the MATLAB code,
    # adjusted for Python syntax and data structures.
    pass


# Note: This Python code assumes the presence of certain libraries (like numpy and scipy)
# and simplifies some parts, such as file loading and error handling. Further adjustments may be needed
# to fully match the MATLAB version's functionality, especially for file I/O and complex data structure handling.


def cbm_hbi_hbi(data, user_input, inits, priors):
    models = user_input["models"]
    fcbm_maps = user_input["fcbm_maps"]
    fname = user_input["fname"]
    config = user_input["config"]
    optconfigs = user_input["optimconfigs"]

    K = len(models)
    N = len(data)

    # Initialize using fcbm_maps
    qhquad = inits["qh"]
    r = inits["r"]
    bound = inits["bound"]

    hyper = priors["hyper"]
    pmutau = priors["pmutau"]
    pm = priors["pm"]

    isnull = pm["limInf"]
    config = cbm_hbi_config(config)

    # Configuration of the log-file
    flog = config.get("flog", None)
    if flog is None and fname:
        fdir, fn = os.path.split(fname)
        flog = os.path.join(fdir, f"{fn}.log")

    # Open log file if needed
    if flog != -1 and flog:
        fid = open(flog, "w")
    else:
        fid = None

    # Configuration for optimization
    if len(optconfigs) == 1:
        optconfigs = [optconfigs[0] for _ in range(K)]

    if len(optconfigs) != K:
        raise ValueError("Optimconfigs input is not matched with the number of models.")

    # Placeholder for other initializations and function calls
    # ...

    # HBI algorithm
    prog = {"L": bound["bound"]["L"], "alpha": pm["alpha"], "x": np.nan}
    terminate = False
    iter = 0
    maxiter = config["maxiter"]
    tolx = config["tolx"]

    while not terminate and iter <= maxiter:
        iter += 1
        logging(config["verbose"], fid, f"Iteration {iter}\n")

        # Placeholder for steps 1-5 of HBI algorithm

        # Check for convergence
        dprog, prog = hbi_prog(prog, bound["bound"]["L"], qm["alpha"], thetabar, Sdiag)
        if dprog["dx"] < tolx:
            terminate = True

        # Placeholder for reporting and saving progress

        if terminate:
            logging(config["verbose"], fid, "Converged :]\n")

        # Final wrap-up and save
        # Placeholder for creating and saving the cbm output structure

    if fid:
        fid.close()


def logging(verbose, fid, message):
    if verbose:
        print(message, end="")
    if fid:
        fid.write(message)


def hbi_sumstats(r, qh):
    """
    Calculates summary statistics for HBI.

    :param r: Matrix of responsibilities (K x N).
    :param qh: Dictionary containing 'theta' and 'Ainvdiag', both are lists of (Dk x N) arrays where Dk is the parameter dimension for model k.
    :return: Tuple of Nbar (array of shape K), thetabar (list of arrays), and Sdiag (list of arrays).
    """
    theta = qh["theta"]
    Ainvdiag = qh["Ainvdiag"]

    K = len(theta)
    thetabar = [None] * K
    Sdiag = [None] * K
    Nbar = np.zeros(K)

    for k in range(K):
        Nk = np.sum(r[k, :])
        Nbar[k] = Nk
        thetabar[k] = np.sum(theta[k] * r[k, :], axis=1) / Nk
        Sdiag[k] = (
            np.sum((theta[k] ** 2 + Ainvdiag[k]) * r[k, :], axis=1) / Nk
            - thetabar[k] ** 2
        )

    return Nbar, thetabar, Sdiag


def hbi_qmutau(pmutau, Nbar, thetabar, Sdiag):
    K = len(Nbar)
    a, beta, sigma, nu, Etau, Elogtau, logG = ([None] * K for _ in range(7))
    ElogpH, Elogpmu, Elogqmu, Elogptau, Elogqtau = (
        np.nan * np.ones(K) for _ in range(5)
    )

    for k in range(K):
        a0k, beta0k, nu0k, sigma0k = (
            pmutau[k]["a"],
            pmutau[k]["beta"],
            pmutau[k]["nu"],
            pmutau[k]["sigma"],
        )
        Nk = Nbar[k]

        beta[k] = beta0k + Nk
        a[k] = (beta0k * a0k + Nk * thetabar[k]) / beta[k]
        nu[k] = nu0k + 0.5 * Nk
        sigma[k] = sigma0k + 0.5 * (
            Nk * Sdiag[k] + Nk * beta0k / (Nk + beta0k) * (thetabar[k] - a0k) ** 2
        )

        Elogtau[k] = psi(nu[k]) - np.log(sigma[k])
        Etau[k] = nu[k] / sigma[k]
        logG[k] = sum(-gammaln(nu[k]) + nu[k] * np.log(sigma[k]))

        logG0 = sum(-gammaln(nu0k) + nu0k * np.log(sigma0k))
        Dk = len(a0k)

        ElogdetT = sum(Elogtau[k])
        ET = np.diag(Etau[k])

        Elogpmu[k] = (
            -0.5 * Dk * np.log(2 * np.pi)
            + 0.5 * Dk * np.log(beta0k)
            + 0.5 * ElogdetT
            - 0.5 * np.dot((a[k] - a0k).T, np.dot(beta0k * ET, (a[k] - a0k)))
            - 0.5 * Dk * beta0k / beta[k]
        )
        Elogptau[k] = (nu0k - 1) * ElogdetT - sum(sigma0k * np.diag(ET)) + logG0

        Elogqmu[k] = (
            -0.5 * Dk * np.log(2 * np.pi)
            + 0.5 * Dk * np.log(beta[k])
            + 0.5 * ElogdetT
            - 0.5 * Dk
        )
        Elogqtau[k] = (nu[k] - 1) * ElogdetT - Dk * nu[k] + logG[k]

        ElogpH[k] = (
            0.5 * Nk * ElogdetT
            - 0.5 * Nk * Dk * np.log(2 * np.pi)
            - 0.5 * Nk * Dk / beta[k]
            - 0.5 * sum(Etau[k] * (Nk * Sdiag[k] + Nk * (thetabar[k] - a[k]) ** 2))
        )

    qmutau = [
        {
            "name": "GaussianGamma",
            "a": a[k],
            "beta": beta[k],
            "sigma": sigma[k],
            "nu": nu[k],
            "Etau": Etau[k],
            "Elogtau": Elogtau[k],
            "logG": logG[k],
        }
        for k in range(K)
    ]
    bound = {
        "module": "qmutau",
        "ElogpH": ElogpH,
        "Elogpmu": Elogpmu,
        "Elogptau": Elogptau,
        "Elogqmu": Elogqmu,
        "Elogqtau": Elogqtau,
    }

    return qmutau, bound


def hbi_qm(pm, Nbar):
    """
    Updates q(m) for the Dirichlet distribution.

    :param pm: A dictionary containing 'limInf', 'logC', and 'alpha' keys for the prior Dirichlet distribution.
    :param Nbar: An array of shape (K,) containing the effective number of samples assigned to each of the K models.
    :return: A tuple of (qm, bound) where both are dictionaries representing the updated q(m) and the variational lower bound components, respectively.
    """
    limInf = pm["limInf"]
    logC0 = pm["logC"]
    alpha0 = pm["alpha"]

    alpha = alpha0 + Nbar
    alpha_star = np.sum(alpha)
    Elogm = psi(alpha) - psi(alpha_star)
    loggamma = gammaln(alpha)
    logC = gammaln(alpha_star) - np.sum(loggamma)

    Elogpm = logC0 + np.sum((alpha0 - 1) * Elogm)
    Elogqm = logC + np.sum((alpha - 1) * Elogm)
    ElogpZ = Nbar * Elogm

    if limInf:
        K = len(alpha)
        alpha = np.inf * np.ones(K)
        Elogm = np.log(np.ones(K) / K)
        logC = np.inf
        Elogpm = np.nan
        Elogqm = np.nan
        ElogpZ = Nbar * Elogm

    qm = {
        "name": "Dirichlet",
        "limInf": limInf,
        "alpha": alpha,
        "Elogm": Elogm,
        "logC": logC,
    }
    bound = {"module": "qm", "ElogpZ": ElogpZ, "Elogpm": Elogpm, "Elogqm": Elogqm}

    return qm, bound


def hbi_qHZ(qmutau, qm, qh, thetabar, Sdiag):
    qmlimInf = qm["limInf"]
    logf = qh["logf"]
    logdetA = qh["logdetA"]

    K, N = logf.shape
    r = np.nan * np.ones((K, N))
    ElogpH = np.nan * np.ones(K)
    ElogpZ = np.nan * np.ones(K)
    ElogpX = np.nan * np.ones(K)
    ElogqH = np.nan * np.ones(K)
    ElogqZ = np.nan * np.ones(K)

    D = np.array([len(qmutau[k]["a"]) for k in range(K)])
    ElogdetT = np.array([np.sum(qmutau[k]["Elogtau"]) for k in range(K)])
    logdetET = np.array([np.sum(np.log(qmutau[k]["Etau"])) for k in range(K)])
    beta = np.array([qmutau[k]["beta"] for k in range(K)])

    lambda_ = 0.5 * ElogdetT - 0.5 * logdetET - 0.5 * D / beta
    logrho = (
        logf
        - 0.5 * logdetA
        + lambda_[:, np.newaxis]
        + 0.5 * D[:, np.newaxis] * np.log(2 * np.pi)
        + qm["Elogm"][:, np.newaxis]
    )

    if qmlimInf:
        r = np.ones((K, N)) / K
    else:
        for k in range(K):
            r[k, :] = 1 / np.sum(np.exp(logrho - logrho[k, :]), axis=0)

    logeps = np.exp(log1p(-1 + np.finfo(float).eps))
    for k in range(K):
        Nk = np.sum(r[k, :])
        Dk = D[k]

        ElogpH[k] = (
            0.5 * Nk * ElogdetT[k]
            - 0.5 * Nk * Dk * np.log(2 * np.pi)
            - 0.5 * Nk * Dk / beta[k]
            - 0.5
            * Nk
            * np.sum(
                qmutau[k]["Etau"] * (Sdiag[k] + (thetabar[k] - qmutau[k]["a"]) ** 2)
            )
        )
        ElogpZ[k] = Nk * qm["Elogm"][k]
        ElogpX[k] = np.sum(r[k, :] * (logf[k, :] - 0.5 * Dk + lambda_[k])) - ElogpH[k]

        rlogr = r[k, :] * log1p(-1 + r[k, :])
        rlogr[r[k, :] < logeps] = 0
        ElogqH[k] = np.sum(
            r[k, :] * (-0.5 * Dk - 0.5 * Dk * np.log(2 * np.pi) + 0.5 * logdetA[k, :])
        )
        ElogqZ[k] = np.sum(rlogr)

    bound = {
        "module": "qHZ",
        "ElogpX": ElogpX,
        "ElogpH": ElogpH,
        "ElogpZ": ElogpZ,
        "ElogqH": ElogqH,
        "ElogqZ": ElogqZ,
    }
    return r, bound


# TODO: Implement the parallel flag opt_parallel with ray


def hbi_qhquad(models, data, pconfig, qmutau, qh, fid, opt_paral):
    N = len(data)
    K = len(models)

    mu = [None] * K
    precision = [None] * K
    priors = [{"mean": None, "precision": None} for _ in range(K)]
    D = np.empty(K)

    verbose = np.empty(K)
    allconfigs = [{} for _ in range(K)]
    for k in range(K):
        D[k] = len(qmutau[k]["a"])
        priors[k] = {"mean": qmutau[k]["a"], "precision": np.diag(qmutau[k]["Etau"])}
        for n in range(N):
            inits = qh["theta"][k][:, n]
            allconfigs[k][n] = pconfig[k].copy()
            allconfigs[k][n]["inits"] = inits
        verbose[k] = pconfig[k]["verbose"]

    if not np.all(verbose > 0):
        fid = 0

    theta = [None] * K
    logf = np.empty((K, N))
    A = [[None for _ in range(N)] for _ in range(K)]
    flag = np.empty((K, N))

    if opt_paral:
        # Placeholder for parallel computing logic
        pass  # Implement cbm_loop_quad_lap or similar parallel computation logic here
    else:
        for k in range(K):
            theta[k] = np.empty((int(D[k]), N))
            for n in range(N):
                logf[k, n], theta[k][:, n], A[k][n], _, flag[k, n] = cbm_quad_lap(
                    data[n], models[k], priors[k], pconfig[k], fid, "LAP"
                )

    Ainvdiag = [None] * K
    logdetA = np.empty((K, N))
    for n in range(N):
        for k in range(K):
            if flag[k, n] < 1:  # if optimization failed, use the prior values
                theta_n = priors[k]["mean"]
                logf[k, n], theta[k][:, n], A[k][n], _ = cbm_quad_lap(
                    data[n], models[k], priors[k], pconfig[k], fid, "LAP"
                )  # Adjust as necessary
            logdetA_kn = 2 * np.sum(np.log(np.diag(cholesky(A[k][n]))))
            Ainvdiag[k] = np.diag(np.linalg.inv(A[k][n]))
            logdetA[k, n] = logdetA_kn

    qh_new = {"logf": logf, "theta": theta, "Ainvdiag": Ainvdiag, "logdetA": logdetA}
    return qh_new


def hbi_prog(prog, L, alpha, thetabar, Sdiag):
    """
    Calculates parameters for testing convergence.

    :param prog: List of dictionaries containing previous convergence parameters.
    :param L: Current lower bound value.
    :param alpha: Current alpha values.
    :param thetabar: List of current thetabar values for each model.
    :param Sdiag: List of current Sdiag values for each model.
    :return: Tuple containing dprog (dictionary of convergence parameters) and updated prog list.
    """
    i = len(prog) - 1  # Index of the last entry in prog
    Lpre = prog[i]["L"]
    alphapre = prog[i]["alpha"]
    xpre = prog[i]["x"]

    # Convert lists to arrays if they aren't already
    thetabar = np.hstack(thetabar) if isinstance(thetabar, list) else thetabar
    Sdiag = np.hstack(Sdiag) if isinstance(Sdiag, list) else Sdiag
    x = thetabar / np.sqrt(Sdiag)

    dx = np.sqrt(np.mean((x - xpre) ** 2))
    dL = L - Lpre

    ibest = np.argmax(alpha)
    dalpha = abs(alpha[ibest] - alphapre[ibest])

    dprog = {"dL": dL, "dalpha": dalpha, "dx": dx}
    prog.append({"L": L, "alpha": alpha, "x": x})

    return dprog, prog


def hbi_bound(bound, lastmodule):
    """
    Updates the variational lower bound after each step.

    :param bound: Dictionary containing the bound information.
    :param lastmodule: The last module that was updated ('qHZ', 'qmutau', or 'qm').
    :return: Updated bound dictionary and the change in lower bound (dL).
    """
    bb = bound["bound"]
    pmlimInf = bb["pmlimInf"]
    Elogpm_Elogqm = bb["Elogpm"] - bb["Elogqm"]
    if pmlimInf:
        Elogpm_Elogqm = 0

    Lpre = (
        bb["ElogpX"]
        + bb["ElogpH"]
        + bb["ElogpZ"]
        + bb["Elogpmu"]
        + bb["Elogptau"]
        - bb["ElogqH"]
        - bb["ElogqZ"]
        - bb["Elogqmu"]
        - bb["Elogqtau"]
        + Elogpm_Elogqm
    )

    if lastmodule == "qHZ":
        bb["ElogpX"] = sum(bound["qHZ"]["ElogpX"])
        bb["ElogpH"] = sum(bound["qHZ"]["ElogpH"])
        bb["ElogpZ"] = sum(bound["qHZ"]["ElogpZ"])
        bb["ElogqH"] = sum(bound["qHZ"]["ElogqH"])
        bb["ElogqZ"] = sum(bound["qHZ"]["ElogqZ"])
    elif lastmodule == "qmutau":
        bb["ElogpH"] = sum(bound["qmutau"]["ElogpH"])
        bb["Elogpmu"] = sum(bound["qmutau"]["Elogpmu"])
        bb["Elogptau"] = sum(bound["qmutau"]["Elogptau"])
        bb["Elogqmu"] = sum(bound["qmutau"]["Elogqmu"])
        bb["Elogqtau"] = sum(bound["qmutau"]["Elogqtau"])
    elif lastmodule == "qm":
        bb["ElogpZ"] = sum(bound["qm"]["ElogpZ"])
        bb["Elogpm"] = bound["qm"]["Elogpm"]
        bb["Elogqm"] = bound["qm"]["Elogqm"]

    Elogpm_Elogqm = bb["Elogpm"] - bb["Elogqm"]
    if pmlimInf:
        Elogpm_Elogqm = 0

    L = (
        bb["ElogpX"]
        + bb["ElogpH"]
        + bb["ElogpZ"]
        + bb["Elogpmu"]
        + bb["Elogptau"]
        - bb["ElogqH"]
        - bb["ElogqZ"]
        - bb["Elogqmu"]
        - bb["Elogqtau"]
        + Elogpm_Elogqm
    )
    dL = L - Lpre

    bb["lastmodule"] = lastmodule
    bb["L"] = L
    bb["dL"] = dL
    bound["bound"] = bb
    bound[lastmodule]["bound"] = (
        bb  # This line may need adjustment based on actual data structure in Python
    )

    return bound, dL


def save_cbm_to_file(cbm, fname):
    # Placeholder for function to save cbm output to file
    # Implement file saving logic here (e.g., using pickle)
    pass


def cbm_check_input(mu, hfunc, data, fname=None):
    """
    Check if the model function can be evaluated at the mean for each data sample.

    Parameters:
    - mu: numpy array representing the mean.
    - hfunc: The model function handle, which should accept mu and a single data sample.
    - data: A list of data samples.
    - fname: Optional filename to attempt writing to as an additional check.

    Returns:
    - ok: Boolean indicating whether all checks passed.
    """
    N = len(data)
    fcheck = np.zeros(N)

    # Evaluate the model function for each data sample
    for s in range(N):
        try:
            fcheck[s] = hfunc(mu, data[s])
        except Exception as e:
            print(f"Error evaluating model function for sample {s}: {e}")
            return False

    # Check if evaluations are finite and real
    evaluations_ok = np.all(np.isfinite(fcheck))

    # Optionally attempt to write to a file
    if fname:
        try:
            with open(fname, "w") as f:
                f.write("checking inputs...")
            os.remove(fname)  # Clean up by removing the file
            file_ok = True
        except Exception as e:
            print(f"Error writing to file {fname}: {e}")
            file_ok = False
    else:
        file_ok = True  # If no filename is provided, consider this check passed

    # Final check combining all conditions
    ok = evaluations_ok and isinstance(data, list) and len(data) == N and file_ok
    return ok


def cbm_loggaussian(theta, model, prior, data, Gconf="off", Hconf="off"):
    """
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
    """

    # Determine mode based on gradient and Hessian configuration
    mode = 0
    if Gconf.lower() == "off" and Hconf.lower() == "off":
        mode = 1
    elif Gconf.lower() == "on" and Hconf.lower() == "off":
        mode = 2
    elif Gconf.lower() == "on" and Hconf.lower() == "on":
        mode = 3
    if mode == 0:
        raise ValueError("Bad config of gradient and Hessian")

    # Compute prior log-probability, gradient, and Hessian
    d = len(theta)
    mu = prior["mean"]
    T = prior["precision"]
    logdetT = 2 * np.sum(np.log(np.diag(cholesky(T))))

    theta = theta.reshape(-1, 1)  # Ensure theta is a column vector
    mu = mu.reshape(-1, 1)  # Ensure mu is a column vector

    prior_logp = (
        -d / 2 * np.log(2 * np.pi)
        + 0.5 * logdetT
        - 0.5 * np.dot((theta - mu).T, np.dot(T, (theta - mu)))
    )
    prior_dlogp = -np.dot(T, (theta - mu))
    prior_ddlogp = -T

    # Model evaluation based on mode
    if mode == 1:
        F = model(theta, data)  # Returning logpdf(X|theta)
        G = np.nan
        H = np.nan
    elif mode == 2:
        F, G = model(theta, data)  # Returning logpdf(X|theta)
        H = np.nan
    elif mode == 3:
        F, G, H = model(theta, data)  # Returning logpdf(X|theta)

    # Combine model and prior contributions
    F += prior_logp.item()  # convert to scalar
    if not np.isnan(G).all():
        G += prior_dlogp.reshape(-1)  # ensure G is a 1D array
    if not np.isnan(H).all():
        H += prior_ddlogp

    return F, G, H


def cbm_quad_lap(data, model, prior, config, fid, mode):
    """
    Quadratic approximation using Laplace approximation.
    """
    if mode == "LAP":
        loglik, m, A, G, flag, kopt = quad_map(data, model, prior, config, fid)
    else:
        raise ValueError(f"mode {mode} is not recognized!")
    return loglik, m, A, G, flag, kopt


def quad_map(data, model, prior, config, fid):
    pconfig = config
    # pconfig["chance_v"] = np.linalg.inv(prior["precision"])
    pconfig["chance_v"] = 1 / prior["precision"]
    numinit = pconfig["numinit"]
    init0 = pconfig["inits"]
    rng = pconfig["range"]

    Gconf = pconfig["gradient"]
    Hconf = pconfig["hessian"]

    # init = np.vstack([prior["mean"].reshape(-1, 1), init0]).flatten()
    init = np.array([prior["mean"]] + [init0])
    hfunc = lambda theta: neglogloggaussian(theta, model, prior, data, Gconf, Hconf)  # noqa: E731

    # # Placeholder for cbm_optim; replace with your actual optimization function
    # result = minimize(hfunc, init)  # Simplified call for demonstration
    # if result.success:
    #     tx = result.x
    #     negloglik = result.fun
    #     H = result.hess_inv  # Assuming this is available or computed separately
    #     G = result.jac
    #     flag = 1
    # else:
    #     d = len(prior["mean"])
    #     tx = np.nan * np.ones(d)
    #     H = np.nan * np.ones((d, d))
    #     G = np.nan * np.ones(d)
    #     flag = 0
    #
    # loglik = -negloglik
    # x = tx
    # A = H
    # G = G.flatten()
    # kopt = None  # Placeholder, define according to your optimization result details
    #
    # return loglik, x, A, G, flag, kopt

    tx, negloglik, H, G, flag, kopt = cbm_optim(hfunc, pconfig, rng, numinit, init, fid)

    if flag == 0:
        d = len(prior["mean"])
        # TODO: check whether tx and G shouldn't be of sizes 1,d and d,1 respectively
        tx = np.nan * np.ones(d)
        H = np.nan * np.ones((d, d))
        G = np.nan * np.ones(d)

    loglik = -negloglik
    x = tx.T
    A = H
    G = G.T

    return loglik, x, A, G, flag, kopt


def neglogloggaussian(theta, model, prior, data, Gconf, Hconf):
    # Placeholder for cbm_loggaussian; replace with actual function implementation
    F, G, H = cbm_loggaussian(theta, model, prior, data, Gconf, Hconf)
    F = -F
    G = -G
    H = -H
    return F, G, H


# def cbm_optim(h, optconfig, rng, numrep=1, init0=None, fid=1):
#     if init0 is None:
#         init0 = []
#     if fid > 1:
#         # In Python, fid>1 doesn't directly translate to MATLAB's file ID concept.
#         # You would need to implement a logging mechanism that writes to a file if needed.
#         pass
#
#     # Set optimization options
#     method = optconfig["algorithm"]
#     tolG = optconfig["tolgrad"]
#     numrep_up = optconfig["numinit_up"]
#     numrep_med = optconfig["numinit_med"]
#     verbose = optconfig["verbose"]
#
#     # Prepare for optimization
#     F = 1e16
#     flag = 0
#     tx = np.nan
#     H = np.nan
#     G = np.nan
#     r = rng[1, :] - rng[0, :]
#     numrep += len(init0)
#
#     P = []
#     NLL = []
#     k = 0
#
#     while (
#         (k < numrep)
#         or (k >= numrep and k < numrep_med and flag == 0.5)
#         or (k >= numrep and k < numrep_up and flag == 0)
#     ):
#         k += 1
#         if k <= len(init0):
#             init = init0[k - 1]
#         else:
#             init = np.random.rand(*r.shape) * r + rng[0, :]
#
#         try:
#             res = minimize(h, init, method=method, options={"disp": False})
#             tx_tmp = res.x
#             F_tmp = res.fun
#             G_tmp = res.jac if "jac" in res else np.nan
#             H_tmp = res.hess if "hess" in res else np.nan
#             ishesspos = np.all(np.linalg.eigvals(H_tmp) > 0)
#
#             sumG = np.mean(np.abs(G_tmp))
#
#             if (flag != 1 or (F_tmp < F)) and ishesspos and (sumG < tolG):
#                 flag = 1
#                 tx = tx_tmp
#                 F = F_tmp
#                 H = H_tmp
#                 G = G_tmp
#             elif (
#                 (flag != 1 and (F_tmp < F)) and ishesspos and (sumG > tolG)
#             ):  # minimal condition
#                 flag = 0.5
#                 tx = tx_tmp
#                 F = F_tmp
#                 H = H_tmp
#                 G = G_tmp
#
#             P.append(tx_tmp)
#             NLL.append(F_tmp)
#         except Exception as e:
#             logging(
#                 verbose,
#                 f"--- This initialization was aborted (there might be a problem with the model)\n",
#             )
#             logging(verbose, f"--- The message of optimization routine is:\n")
#             logging(verbose, f"---    {str(e)}\n")
#
#     # Post optimization logging
#     if flag == 0:
#         logging(
#             verbose, f"--- No positive Hessian found in spite of {k} initialization.\n"
#         )
#     elif flag == 0.5:
#         logging(
#             verbose,
#             f"--- Positive Hessian found, but not a good gradient in spite of {k} initialization.\n",
#         )
#
#     return tx, F, H, G, flag, k, P, NLL
#
#
# def logging(verbose, message):
#     if verbose:
#         print(message)


def cbm_optim(h, optconfig, rng, numrep=1, init0=[], fid=1):
    if "algorithm" not in optconfig:
        raise ValueError("Algorithm must be specified in optconfig")

    # Define the optimization options
    options = {"disp": False, "gtol": optconfig["tolgrad"], "return_all": True}

    # Adjust for Python's zero-based indexing
    r = rng[1, :] - rng[0, :]
    numrep += init0.shape[0]

    F = 10**16
    flag = 0
    tx = np.nan
    H = np.nan
    G = np.nan
    P = []
    NLL = []
    k = 0

    while (
        k < numrep
        or (k >= numrep and k < optconfig["numinit_med"] and flag == 0.5)
        or (k >= numrep and k < optconfig["numinit_up"] and flag == 0)
    ):
        k += 1
        try:
            if k <= len(init0):
                init = init0[k - 1, :]
            else:
                init = np.random.rand(*r.shape) * r + rng[0, :]

            res = minimize(
                h,
                init,
                method=optconfig["algorithm"],
                jac="2-point",
                options=options,
                hess=None,
            )

            ishesspos = np.all(np.linalg.eigvals(res.hess) > 0)
            sumG = np.mean(np.abs(res.jac))

            if (
                (flag != 1 or (res.fun < F))
                and ishesspos
                and (sumG < optconfig["tolgrad"])
            ):
                flag = 1
                tx = res.x
                F = res.fun
                H = res.hess
                G = res.jac

            if (
                (flag != 1 and (res.fun < F))
                and ishesspos
                and (sumG > optconfig["tolgrad"])
            ):  # minimal condition
                flag = 0.5
                tx = res.x
                F = res.fun
                H = res.hess
                G = res.jac

            P.append(tx)
            NLL.append(F)
        except Exception as e:
            logging(
                optconfig["verbose"],
                fid,
                "--- This initialization was aborted (there might be a problem with the model)\n",
            )
            logging(
                optconfig["verbose"],
                fid,
                "--- The message of optimization routine is:\n",
            )
            logging(optconfig["verbose"], fid, f"---    {str(e)}\n")

    if flag == 0:
        logging(
            optconfig["verbose"],
            fid,
            f"--- No positive hessian found in spite of {k} initialization.\n",
        )
    elif flag == 0.5:
        logging(
            optconfig["verbose"],
            fid,
            f"--- Positive hessian found, but not a good gradient in spite of {k} initialization.\n",
        )

    return tx, F, H, G, flag, k, P, NLL


# def logging(verbose, fid, str):
#     if verbose:
#         print(str, end="")
#     if fid > 1:
#         with open(fid, "a") as file:
#             file.write(str)


# def cbm_lap(data, model, prior, fname=None, pconfig=None):
#     """
#     Perform Laplace approximation for computational Bayesian modeling.
#     """
#     # Process prior information
#     mu = np.asarray(prior["mean"])
#     v = np.asarray(prior["variance"])
#     d = len(mu)  # Dimensionality (number of parameters)
#     if np.isscalar(v):
#         v = v * np.eye(d)
#     elif v.ndim == 1:
#         v = np.diag(v)
#     if mu.ndim == 1:
#         mu = mu.reshape(-1, 1)
#     A = inv(v)
#     prior_processed = {"mean": mu, "precision": A}
#
#     # Check and process configurations
#     if pconfig is None:
#         pconfig = {}
#     # Assume `cbm_optim_config` is a function that configures optimization settings
#     # This would need to be implemented based on the MATLAB counterpart
#     config = cbm_optim_config(d, pconfig)
#
#     N = len(data)  # Number of samples
#     verbose = config.get("verbose", 1)
#
#     # Initial report
#     if verbose:
#         print(f"{'-'*40}\nCBM Laplace Approximation\n{'-'*40}")
#         print(f"Number of samples: {N}\nNumber of parameters: {d}")
#
#     # Main algorithm placeholder
#     # You'll need to implement or adapt cbm_quad_lap and related functions from MATLAB to Python
#     # This involves statistical modeling and optimization that are specific to your problem
#
#     # Output preparation and saving (if filename is provided)
#     cbm = {
#         # Prepare CBM data structure as per MATLAB code
#         "method": "cbm_lap",
#         # Fill in other fields based on algorithm results
#     }
#
#     if fname:
#         with open(fname, "w") as f:
#             json.dump(cbm, f)
#
#     success = True  # Assuming the process is successful
#     return cbm, success
#
#
# # Placeholder for cbm_quad_lap and related optimization/statistical functions
# # These need to be adapted or implemented in Python based on their MATLAB counterparts
#
#
# def cbm_lap(data, model, prior, fname=None, pconfig=None):
#     """
#     Laplace approximation in Python.
#     """
#     # Check if necessary inputs are provided
#     if not data or model is None or prior is None:
#         raise ValueError("Not enough inputs")
#
#     # Evaluation of prior
#     mu = np.array(prior["mean"]).flatten()
#     v = prior["variance"]
#     d = len(mu)  # number of parameters
#     if np.isscalar(v):
#         v = v * np.eye(d)
#     elif np.ndim(v) == 1:
#         v = np.diag(v)
#     A = np.linalg.inv(v)
#     prior = {"mean": mu, "precision": A}
#     N = len(data)  # number of samples (subjects)
#
#     # Configuration using optimization config function
#     if pconfig is None:
#         pconfig = {}  # Define or fetch default config
#     pconfig = cbm_optim_config(d, pconfig)
#     rng = pconfig.get("range", np.array([-5 * np.ones(d), 5 * np.ones(d)]))
#     numinit = pconfig.get("numinit", min(7 * d, 100))
#     verbose = pconfig.get("verbose", 1)
#
#     # Initial report
#     start_time = datetime.datetime.now()
#     if verbose:
#         print(f"{__file__} {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
#         print("=" * 70)
#         print(f"Number of samples: {N}")
#         print(f"Number of parameters: {d}")
#         print(f"Number of initializations: {numinit}")
#         print("-" * 70)
#
#     # Test the model
#     ok = cbm_check_input(mu, model, data, fname)
#     if not ok:
#         return None, False
#
#     # The main algorithm
#     flags = np.nan * np.ones(N)
#     loglik = np.nan * np.ones(N)
#     theta = [None] * N
#     A_matrices = [None] * N
#     G = np.nan * np.ones((d, N))
#     lme = np.nan * np.ones(N)  # log-model-evidence
#     Ainvdiag = [None] * N
#     logdetA = np.nan * np.ones(N)
#     success = True
#
#     for n in range(N):
#         if verbose:
#             print(f"Subject: {n+1:02d}")
#
#         dat = data[n]
#         result = cbm_quad_lap(dat, model, prior, pconfig, fname, mode="LAP")
#         loglik_n, theta_n, A_n, G_n, flag_n = result
#
#         # Handle results, including retries for bad subjects as per pconfig
#         # This part needs to replicate the logic from MATLAB for handling retries
#         # and adjusting tolerances as specified in pconfig
#
#         # Final adjustments and calculations for each subject
#         # Similar to the MATLAB code, including computing Ainvdiag and logdetA
#         # for each subject based on the results from cbm_quad_lap
#
#     # Output construction
#     # This would involve converting the MATLAB struct outputs to Python dictionary equivalents
#
#     # Save output to file if fname is provided
#     if fname:
#         with open(fname, "wb") as f:
#             # FIXME: this needs to be fixed
#             pass
#             # Use an appropriate method to save the 'cbm' dictionary, e.g., pickle
#
#     if verbose:
#         print("done :]")
#
#     return cbm, success


def cbm_lap(data, model, prior, fname="", pconfig={}):
    logfile = "testlog.txt"
    # Evaluate prior
    mu = prior["mean"]
    v = prior["variance"]
    d = len(mu)  # number of parameters
    if np.isscalar(v):
        v = v * np.eye(d)
    if np.ndim(v) == 1:
        v = np.diag(v)
    if mu.ndim == 1:
        mu = mu.reshape(-1, 1)
    A = np.linalg.inv(v)
    prior = {"mean": mu, "precision": A}
    N = len(data)  # number of samples (subjects)

    # Configuration using cbm_optim_config (assuming this is a function you will define)
    pconfig = cbm_optim_config(d, pconfig)
    rng = pconfig["range"]
    numinit = pconfig["numinit"]
    verbose = pconfig["verbose"]

    # Initial report
    start_time = datetime.datetime.now()
    start_timer = time.time()

    # TODO: these should be saved to the log file
    if verbose:
        print(f"{__file__} {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
        print("=" * 70)
        print(f"Number of samples: {N}\n")
        print(f"Number of parameters: {d}\n")
        print(f"Number of initializations: {numinit}\n")
        print("-" * 70)

    # Test the model (assuming cbm_check_input is a function you will define)
    ok = cbm_check_input(mu.T, model, data, fname)
    if not ok:
        return None, False

    # The main algorithm
    flags = np.nan * np.ones(N)
    loglik = np.nan * np.ones(N)
    theta = [None] * N
    A = [None] * N
    G = np.nan * np.ones((d, N))
    lme = np.nan * np.ones(N)  # log-model-evidence
    Ainvdiag = [None] * N
    logdetA = np.nan * np.ones(N)
    success = True

    theta_n_l = []
    loglik_n_l = []
    A_n_l = []
    G_n_l = []
    flag_n_l = []

    for n in range(N):
        if verbose:
            with open(logfile, "a") as fid:
                print(f"Subject: {n+1:02d}", file=fid)

        dat = data[n]
        loglik_n, theta_n, A_n, G_n, flag_n = cbm_quad_lap(
            dat, model, prior, pconfig, None, "LAP"
        )

        if flag_n != 1 and pconfig["tolgrad_liberal"]:
            # init vars
            # l = 0
            theta_n_l = [theta_n]
            loglik_n_l = [loglik_n]
            A_n_l = [A_n]
            G_n_l = [G_n]
            flag_n_l = [flag_n]

            for tolgrad in pconfig["tolgrad_liberal"]:
                if flag_n != 1:
                    if verbose:
                        # FIXME: pass the right log file name
                        with open(logfile, "a") as fid:
                            print(
                                f"\nbad subject {n:02d} ... use liberal tolgrad {tolgrad:.4f}\n",
                                file=fid,
                            )
                    ptconfig = pconfig.copy()
                    ptconfig.tolgrad = tolgrad
                    loglik_n, theta_n, A_n, G_n, flag_n = cbm_quad_lap(
                        dat, model, prior, ptconfig, 0, "LAP"
                    )
                    theta_n_l.append(theta_n)
                    loglik_n_l.append(loglik_n)
                    A_n_l.append(A_n)
                    G_n_l.append(G_n)
                    flag_n_l.append(flag_n)

            # Find the first index where flag_n_l is greater than 0
            l = [i for i, flag in enumerate(flag_n_l) if flag > 0]
            l = l[0] if l else 0  # Default to 0 if all fail

            # Retrieve values from lists based on found index
            theta_n = theta_n_l[l]
            loglik_n = loglik_n_l[l]
            A_n = A_n_l[l]
            G_n = G_n_l[l]
            flag_n = flag_n_l[l]

        if not flag_n:
            if verbose:
                with open(logfile, "a") as fid:
                    print(f"No minimum found for subject {n:02d}", file=fid)

            if pconfig["prior_for_bads"]:
                if verbose:
                    with open(logfile, "a") as fid:
                        print(
                            "No minimum found, use prior values as individual parameters",
                            file=fid,
                        )
                theta_n = mu
                loglik_n = cbm_loggaussian(theta_n.T, model, prior, dat)
                A_n = A
                G_n = np.nan * np.ones((1, d))  # Create a 1xd array of NaNs
            else:
                cbm = None
                with open(logfile, "a") as fid:
                    print(f"No minimum found for subject {n:02d}", file=fid)
                success = 0
                return (cbm, success)

        # Update result collections
        flags[n] = flag_n
        theta[n] = theta_n
        loglik[n] = loglik_n
        A[n] = A_n
        Ainvdiag[n] = np.diag(A_n ** (-1))
        G[:, n] = G_n.T  # if G_n.ndim > 1 else G_n
        logdetAn = 2 * np.sum(np.log(np.diag(cholesky(A_n))))
        logdetA[n] = logdetAn

        lme[n] = loglik_n + 0.5 * d * np.log(2 * np.pi) - 0.5 * logdetAn

        # Further calculations as in MATLAB code, adapted to Python

    telapsed = time.time() - start_timer
    # Compile results into a structure similar to MATLAB's struct
    cbm = {
        "method": __file__,
        "input": {
            "model": model.__name__,
            "prior": prior,
            "config": pconfig,
            "fname": fname,
            # Include inputs here
        },
        "math": {
            "loglik": loglik,
            "theta": theta,
            "A": A,
            "lme": lme,
            "Ainvdiag": Ainvdiag,
            "logdetA": logdetA,
        },
        "profile": {
            "datetime": datetime.datetime.now().strftime("%d-%b-%Y %H:%M:%S"),
            "filename": __file__,
            "optim": {
                "numinit": numinit,
                "range": rng,
                "telapsed": telapsed,
                "flag": flags,
                "gradient": G,
            },
        },
        "output": {"parameters": np.array(theta).T, "log_evidence": lme.T},
    }

    if fname:
        with open(fname, "wb") as f:
            pickle.dump(cbm, f)

    if verbose:
        with open(logfile, "a") as fid:
            print("done :]", file=fid)

    return cbm, success
