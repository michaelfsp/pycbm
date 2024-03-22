import datetime
import os
import pathlib
import pickle
import datetime
import time

import numpy as np
from scipy.linalg import cholesky
from scipy.optimize import minimize
from scipy.special import gammaln, log1p, logsumexp, psi
from scipy.stats import beta, gamma
from .jax import cbm_loggaussian_jax
import jax.scipy.optimize
import jax.numpy as jnp
from dataclasses import dataclass
from jaxopt import BFGS, LBFGS, ScipyMinimize
from numdifftools.core import Hessian
from tqdm import tqdm
from functools import partial
import estimagic as em


@dataclass
class OptimResults:
    x: np.ndarray = np.nan
    success: bool = False
    status: int = -1
    fun: float = np.nan
    jac: np.ndarray = np.nan
    hess_inv: np.ndarray = np.nan
    nfev: int = 0
    njev: int = 0
    nit: int = 0
    H: np.ndarray = np.nan


# TODO: implement cbm_lap_aggregate()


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


def cbm_optim_config(d, optconfig=None):
    """
    Configures optimization algorithm parameters for cbm_lap and cbm_hbi.
    """
    # Default configuration
    if optconfig is None:
        optconfig = {}

    default_config = {
        "verbose": True,
        "algorithm": "BFGS",
        "gradient": "off",
        "hessian": "off",
        "ObjectiveLimit": -1e-10,
        "range": np.array(
            [
                np.full(d, -5),
                np.full(d, 5),
            ]
        ),  # Replaces MATLAB's -5*ones(1,d);5*ones(1,d)
        "tolgrad": 0.001001,
        "tolgrad_liberal": [0.1],
        "inits": [],
        "numinit": min(7 * d, 100),
        "numinit_med": 70,
        "numinit_up": 100,
        "prior_for_bads": 1,
        "jax": False,
        "hess_recalc": False,
        "implicit": False,
        "estimagic": True,
        "jax_jac": False,
        "jax_hess": False,
        "jaxopt": False,
        "jax_jit": False,
    }

    # Update defaults with user-provided configurations
    for key, value in default_config.items():
        optconfig.setdefault(key, value)

    # Validate specific configurations
    if optconfig["algorithm"].lower() not in ["trust-region", "bfgs", "l-bfgs-b"]:
        raise ValueError("Algorithm must be 'trust-region', 'BFGS' or 'L-BFGS-B'")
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
        "optimconfigs": [optimconfigs.copy()],
    }

    # Run HBI process
    cbm = cbm_hbi_hbi(data, user_input, inits, priors)

    # Optionally, save cbm to file
    if fname:
        save_cbm_to_file(cbm, fname)

    return cbm


def cbm_hbi_init(flap, hyper, limInf=0, initialize_r="all_r_1", families=None):
    """
    Initializes HBI algorithm
    """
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
            allfiles_map = allfiles_map
            with open(fcbm_map, "rb") as file:  # Assuming a pickle file for simplicity
                fcbm_map = pickle.load(file)
            cbm_maps[k] = fcbm_map
        elif isinstance(fcbm_map, dict):  # or itself a cbm struct?
            allfiles_map = False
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
    logrho = [None] * K
    theta = [None] * K
    Ainvdiag = [None] * K
    logdetA = [None] * K
    logf = [None] * K
    D = np.nan * np.ones(K)
    a0 = [None] * K
    # N = len(cbm_maps[0]["output"]["parameters"])
    N = cbm_maps[0]["output"]["parameters"].shape[1]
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
    a = [None] * K
    beta = [None] * K
    sigma = [None] * K
    nu = [None] * K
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

    pmutau_template = {
        "name": "GaussianGamma",
        "a": a,
        "beta": beta,
        "nu": nu,
        "sigma": sigma,
    }
    pm = {"name": "Dirichlet", "limInf": limInf, "alpha": alpha0}

    pmutau = {}
    # Complete pmutau (ref: Bishop 2006)
    for k in range(K):
        a = pmutau_template["a"][k]
        beta = pmutau_template["beta"][k]
        nu = pmutau_template["nu"][k]
        sigma = pmutau_template["sigma"][k]

        # B.30
        Elogtau = psi(nu) - np.log(sigma)

        # B.27
        Etau = nu / sigma

        # logG
        logG = np.sum(-gammaln(nu) + nu * np.log(sigma))

        # update
        pmutau[k] = {
            "name": pmutau_template["name"],
            "a": a,
            "beta": beta,
            "nu": nu,
            "sigma": sigma,
            "Etau": Etau,
            "Elogtau": Elogtau,
            "logG": logG,
        }

    alpha = pm["alpha"]
    alpha_star = np.sum(alpha)
    Elogm = psi(alpha) - psi(alpha_star)

    loggamma1 = gammaln(alpha)
    logC = gammaln(alpha_star) - np.sum(loggamma1)

    if pm["limInf"]:
        pm["alpha"] = np.inf * np.ones_like(alpha)
        Elogm = np.inf * np.ones_like(alpha)
        logC = 0

    pm["Elogm"] = Elogm
    pm["logC"] = logC

    # LME
    lme = np.vstack(logrho)
    # breakpoint()
    if initialize_r == "all_r_1":
        r = np.ones((K, N))
    elif initialize_r == "cluster_r":
        r = init_cluster_r(lme, pm["alpha"])

    bound = {"bound": bb, "qHZ": None, "qmutau": None, "qm": None}
    inits = {"qh": qh, "r": r, "bound": bound}
    priors = {"hyper": hyper, "pmutau": pmutau, "pm": pm}

    return inits, priors


def init_cluster_r(lme, alpha0):
    Ni, Nk = lme.shape  # Number of subjects, Number of models
    c = 1
    tolc = 1e-4
    alpha = np.copy(alpha0)

    while c > tolc:
        log_u = np.zeros((Ni, Nk))
        for i in range(Ni):
            for k in range(Nk):
                log_u[i, k] = lme[i, k] + psi(alpha[k]) - psi(np.sum(alpha))

        u = np.exp(log_u - np.max(log_u, axis=1, keepdims=True))
        u /= np.sum(u, axis=1, keepdims=True)  # normalization

        beta = np.sum(u, axis=0)

        # Update alpha
        prev_alpha = np.copy(alpha)
        alpha = alpha0 + beta

        # Check for convergence
        c = np.linalg.norm(alpha - prev_alpha)

    r = u.T  # Transposed to match MATLAB output
    return r


def cbm_hbi_hbi(data, user_input, inits, priors):
    models = user_input["models"]
    fcbm_maps = user_input["fcbm_maps"]
    fname = user_input["fname"]
    config = user_input["config"]
    optconfigs = user_input["optimconfigs"].copy()
    # breakpoint()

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
    # breakpoint()

    config = cbm_hbi_config(config)
    # Configuration of the log-file
    flog = config.get("flog", None)
    fname_prog = config["fname_prog"]
    save_prog = config["save_prog"]
    verbose = config["verbose"]
    maxiter = config["maxiter"]
    tolx = config["tolx"]
    opt_parallel = config["parallel"]

    if flog is None and fname:
        fdir, fn = os.path.split(fname)
        flog = os.path.join(fdir, f"{fn}.log")

    # Open log file if needed
    if flog != -1 and flog:
        fid = open(flog, "a")
    else:
        fid = None

    verbose_multiK = verbose and (K > 1) and not isnull

    # Configuration for optimization
    if len(optconfigs) == 1:
        optconfigs = [optconfigs[0].copy() for _ in range(K)]

    if optconfigs and len(optconfigs) != K:
        raise ValueError("Optimconfigs input is not matched with the number of models.")

    config["optconfigs"] = []

    for k in range(K):
        d = len(pmutau[k]["a"])
        optfigk = optconfigs[k] if optconfigs else {}
        optfigk.setdefault("numinit", 0)
        optfigk.setdefault("verbose", 0)
        optconfigk = cbm_optim_config(d, optfigk)
        config["optconfigs"].append(optconfigk)

    # Initial report
    logging(verbose, fid, "Running hierarchical bayesian inference (HBI)...\n")

    # HBI algorithm
    prog = [{"L": bound["bound"]["L"], "alpha": pm["alpha"], "x": np.nan}]
    terminate = False
    iter = 0

    math = []
    while not terminate and iter <= maxiter:
        iter += 1
        logging(config["verbose"], fid, f"Iteration {iter}\n")

        # 1: Calculate the summary statistic
        Nbar, thetabar, Sdiag = hbi_sumstats(r, qhquad)

        # 2: Update parameters of q(mu,tau,m)
        qmutau, bound["qmutau"] = hbi_qmutau(pmutau, Nbar, thetabar, Sdiag)
        bound, _ = hbi_bound(bound, "qmutau")
        # breakpoint()
        qm, bound["qm"] = hbi_qm(pm, Nbar)
        bound, _ = hbi_bound(bound, "qm")

        # 3: Update individual posteriors
        qhquad = hbi_qhquad(
            models, data, config["optconfigs"], qmutau, qhquad, fid, opt_parallel
        )

        # 4: Update responsibilities
        r, bound["qHZ"] = hbi_qHZ(qmutau, qm, qhquad, thetabar, Sdiag)
        bound, _ = hbi_bound(bound, "qHZ")

        # 5: Check for convergence
        dprog, prog = hbi_prog(prog, bound["bound"]["L"], qm["alpha"], thetabar, Sdiag)
        if dprog["dx"] < tolx:
            terminate = True

        # FIX: set fid_multiK right

        fid_multiK = None
        if iter > 1:
            # print model frequencies
            logging(verbose_multiK, fid_multiK, "\tmodel frequencies (percent)")
            ss = ""
            for k in range(1, K + 1):  # Adjusted range for Python's 0-indexing
                ss += "model {}: {:2.1f}| ".format(
                    k, Nbar[k - 1] / N * 100
                )  # Adjusted indexing for Python
            logging(verbose_multiK, fid_multiK, "\n\t{}\n".format(ss))

            # print change in the lower bound
            logging(
                verbose,
                fid,
                "{:<40}{:>30}\n".format(" ", "dL: {:7.2f}".format(dprog["dL"])),
            )

            # print change in the alpha (i.e., model frequency) in percent
            logging(
                verbose_multiK,
                fid_multiK,
                "{:<40}{:>30}\n".format(
                    " ", "dm: {:7.2f}".format(dprog["dalpha"] / N * 100)
                ),
            )

            # print change in the parameters
            logging(
                verbose,
                fid,
                "{:<40}{:>30}\n".format(" ", "dx: {:7.2f}".format(dprog["dx"])),
            )

        if terminate:
            logging(config["verbose"], fid, "Converged :]\n")

        # Creating a dictionary to hold the iterative math information
        math.append(
            {
                "qhquad": qhquad,
                "r": r,
                "Nbar": Nbar,
                "thetabar": thetabar,
                "Sdiag": Sdiag,
                "pm": pm,
                "pmutau": pmutau,
                "qm": qm,
                "qmutau": qmutau,
                "bound": bound,
                "prog": prog,
                "dprog": dprog,
                "input": user_input,
                "hyper": hyper,
            }
        )

    math = math[-1]

    # Final steps: Calculating hierarchical errorbars, exceedance probabilities, creating output structure
    # Calculate hierarchical errorbars
    qmutau = math["qmutau"]
    for k in range(K):  # Assuming K is defined somewhere as the length of qmutau
        nu = qmutau[k]["nu"]
        beta = qmutau[k]["beta"]
        sigma = qmutau[k]["sigma"]
        s2 = 2 * sigma / beta
        nk = 2 * nu
        qmutau[k]["nk"] = nk
        qmutau[k]["he"] = np.sqrt(s2 / nk)

    math["qmutau"] = qmutau

    # Calculate exceedance probabilities
    math["exceedance"] = cbm_hbi_exceedance(math["qm"]["alpha"])

    # Create an easy-to-understand output dict
    theta = math["qhquad"]["theta"]
    Nbar = np.array(math["Nbar"]).transpose()
    r = np.array(math["r"]).transpose()

    K = len(math["qmutau"])
    a = [None] * K
    he = [None] * K
    nk = np.nan * np.ones(K)
    for k in range(K):
        theta[k] = np.array(theta[k]).transpose()
        a[k] = np.array(math["qmutau"][k]["a"]).transpose()
        he[k] = np.array(math["qmutau"][k]["he"]).transpose()
        nk[k] = math["qmutau"][k]["nk"]

    xp = []
    pxp = []
    if "exceedance" in math:
        xp = math["exceedance"]["xp"]
        if "pxp" in math["exceedance"]:
            pxp = math["exceedance"]["pxp"]
        else:
            pxp = np.nan * np.ones_like(xp)

    output = {
        "parameters": theta,
        "responsibility": r,
        "group_mean": a,
        "group_hierarchical_errorbar": he,
        "model_frequency": Nbar / N,  # assuming N is defined elsewhere
        "exceedance_prob": xp,
        "protected_exceedance_prob": pxp,
    }

    # Wrap up and save
    hyper = math["hyper"]
    profile = {
        "datetime": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "filename": "name_of_this_file.py",  # Replace with the actual filename
        "config": config,  # Assuming config is defined somewhere
        "optimconfigs": config[
            "optconfigs"
        ],  # Assuming this structure matches your Python version
        "hyper": hyper,
    }

    cbm = {
        "method": "hbi",
        "input": user_input,  # Assuming user_input is defined somewhere
        "profile": profile,
        "math": math,
        "output": output,
    }

    if fname:
        with open(fname, "wb") as f:
            pickle.dump(
                cbm, f
            )  # Assuming output is saved as a pickle file for simplicity

    if fid:
        fid.close()

    return cbm


def logging(verbose, fid, message):
    if verbose:
        print(message, end="\n")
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
        # breakpoint()
        thetabar[k] = np.sum(theta[k] * r[k, np.newaxis].T, axis=0) / Nk
        # print(r[k, np.newaxis].T.shape)
        # breakpoint()
        # NOTE: Discrepancy observed here in Sdiag[k]
        Sdiag[k] = (
            np.sum((theta[k] ** 2 + Ainvdiag[k]) * r[k, :][:, np.newaxis], axis=0) / Nk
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
        if not qmlimInf:
            # TODO: check if the inverse matches what is expected
            rarg = logrho - logrho[k, np.newaxis]
            r[k, :] = 1.0 / np.sum(np.exp(rarg), axis=0)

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
    """
    Updates individual posterior q(H|Z)
    """
    N = len(data)
    K = len(models)

    mu = [None] * K
    precision = [None] * K
    priors = [{"mean": mu[k], "precision": precision[k]} for k in range(K)]
    D = np.nan * np.ones(K)

    verbose = np.nan * np.ones(K)
    allconfigs = [[None for n in range(N)] for k in range(K)]
    for k in range(K):
        D[k] = len(qmutau[k]["a"])
        priors[k] = {"mean": qmutau[k]["a"], "precision": np.diag(qmutau[k]["Etau"])}
        for n in range(N):
            inits = qh["theta"][k][n, :]
            allconfigs[k][n] = pconfig[k]
            allconfigs[k][n]["inits"] = inits
        verbose[k] = pconfig[k]["verbose"]

    if not np.all(verbose > 0):
        fid = 0

    if opt_paral:
        try:
            logf, theta, A, _, flag = cbm_loop_quad_lap(
                data, models, priors, allconfigs, fid, "LAP"
            )
        except Exception as msg:
            # Save log context and re-raise exception with message
            with open("log_cm.mat", "w") as f:
                f.write(str({"logf": logf, "theta": theta, "A": A, "flag": flag}))
            raise Exception(f"error: {msg}")

    if not opt_paral:
        theta = []
        logf = np.nan * np.ones((K, N))
        A = [[None for n in range(N)] for k in range(K)]
        flag = np.nan * np.ones((K, N))
        for k in range(K):
            theta.append([])
            for n in range(N):
                logf[k, n], theta_k_n, A_k_n, _, flag_k_n, _ = cbm_quad_lap(
                    data[n], models[k], priors[k], pconfig[k], fid, "LAP"
                )
                theta[-1].append(theta_k_n)
                # breakpoint()
                A[k][n] = A_k_n
                flag[k, n] = flag_k_n

    Ainvdiag = [None] * K
    logdetA = np.nan * np.ones((K, N))
    for k in range(K):
        for n in range(N):
            # for n in range(N):
            #     for k in range(K):
            if flag[k, n] < 1:
                theta_n = priors[k]["mean"]
                logf[k, n] = cbm_loggaussian(theta_n, models[k], priors[k], data[n])
                A[k][n] = priors[k]["precision"]
                # theta[k][:, n] = theta_n
                theta[k][n] = theta_k_n
                # breakpoint()
            logdetA_kn = 2 * np.sum(np.log(np.diag(np.linalg.cholesky(A[k][n]))))
            Ainvdiag[k] = np.diag(np.linalg.inv(A[k][n]))
            logdetA[k, n] = logdetA_kn

    for k in range(len(theta)):
        theta[k] = np.array(theta[k])
    qh_new = {"logf": logf, "theta": theta, "Ainvdiag": Ainvdiag, "logdetA": logdetA}
    return qh_new


# def hbi_qhquad(models, data, pconfig, qmutau, qh, fid, opt_paral):
#     """
#     Updates individual posterior q(H|Z)
#     """
#     N = len(data)
#     K = len(models)
#
#     mu = [None] * K
#     precision = [None] * K
#     priors = [{"mean": None, "precision": None} for _ in range(K)]
#     D = np.nan * np.ones(K)
#
#     verbose = np.nan * np.ones(K)
#     allconfigs = [{} for _ in range(K)]
#     for k in range(K):
#         D[k] = len(qmutau[k]["a"])
#         priors[k] = {"mean": qmutau[k]["a"], "precision": np.diag(qmutau[k]["Etau"])}
#         for n in range(N):
#             inits = qh["theta"][k][n, :]
#             allconfigs[k][n] = pconfig[k].copy()
#             allconfigs[k][n]["inits"] = inits
#         verbose[k] = pconfig[k]["verbose"]
#
#     if not np.all(verbose > 0):
#         fid = 0
#
#     theta = [None] * K
#     logf = np.empty((K, N))
#     A = [[None for _ in range(N)] for _ in range(K)]
#     flag = np.empty((K, N))
#
#     if opt_paral:
#         # Placeholder for parallel computing logic
#         pass  # Implement cbm_loop_quad_lap or similar parallel computation logic here
#     else:
#         for k in range(K):
#             theta[k] = np.empty((int(D[k]), N))
#             for n in range(N):
#                 logf[k, n], theta[k][:, n], A[k][n], _, flag[k, n], _ = cbm_quad_lap(
#                     data[n], models[k], priors[k], pconfig[k], fid, "LAP"
#                 )
#
#     Ainvdiag = [None] * K
#     logdetA = np.empty((K, N))
#     for n in range(N):
#         for k in range(K):
#             if flag[k, n] < 1:  # if optimization failed, use the prior values
#                 theta_n = priors[k]["mean"]
#                 logf[k, n], theta[k][:, n], A[k][n], _, _, _ = cbm_quad_lap(
#                     data[n], models[k], priors[k], pconfig[k], fid, "LAP"
#                 )  # Adjust as necessary
#             logdetA_kn = 2 * np.sum(np.log(np.diag(cholesky(A[k][n]))))
#             Ainvdiag[k] = np.diag(np.linalg.inv(A[k][n]))
#             logdetA[k, n] = logdetA_kn
#
#     qh_new = {"logf": logf, "theta": theta, "Ainvdiag": Ainvdiag, "logdetA": logdetA}
#     return qh_new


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
    dalpha = np.abs(alpha[ibest] - alphapre[ibest])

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
            # breakpoint()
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
    # breakpoint()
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
    pconfig = config.copy()
    pconfig["chance_v"] = np.linalg.inv(prior["precision"])
    numinit = pconfig["numinit"]
    init0 = pconfig["inits"]
    rng = pconfig["range"]
    use_jax = bool(pconfig["jax"])

    Gconf = pconfig["gradient"]
    Hconf = pconfig["hessian"]

    # init = np.vstack([prior["mean"].reshape(-1, 1), init0]).flatten()

    # if init0 is an empty list we don't need to vstack
    if len(init0) > 0:
        init = np.array([prior["mean"], init0])
    else:
        init = prior["mean"].reshape(1, -1)

    if use_jax or pconfig["jax_jit"]:
        hfunc = lambda theta: neglogloggaussian_jax(
            theta, model, prior, data, Gconf, Hconf
        )

    else:
        hfunc = lambda theta: neglogloggaussian(
            theta, model, prior, data, Gconf, Hconf
        )[0]  # noqa: E731

    tx, negloglik, H, G, flag, kopt, _, _ = cbm_optim(
        hfunc, pconfig, rng, numinit, init, fid
    )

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


# @partial(jax.jit, static_argnames=["model", "data", "Gconf", "Hconf"])
@partial(jax.jit, static_argnames=["model", "Gconf", "Hconf"])
def neglogloggaussian_jax(theta, model, prior, data, Gconf, Hconf):
    # Placeholder for cbm_loggaussian; replace with actual function implementation
    F, G, H = cbm_loggaussian_jax(theta, model, prior, data, Gconf, Hconf)
    F = -F
    G = -G
    H = -H
    return F


def cbm_optim(h, optconfig, rng, numrep=1, init0=[], fid=1):
    if "algorithm" not in optconfig:
        raise ValueError("Algorithm must be specified in optconfig")

    # Define the optimization options
    # TODO: reconfirm we don't want to set a specific gtol for the optimizer
    # options = {"disp": False, "gtol": optconfig["tolgrad"], "return_all": True}
    options = {
        "disp": False,
        "gtol": 1e-6,
        # "xrtol": 1e-6,
        "maxiter": 400,
        # "eps": 1.4901161193847656e-08,
        # "finite_diff_rel_step": np.sqrt(1.4901161193847656e-08),
    }

    use_jax = bool(optconfig["jax"])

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
        # try:
        if k <= len(init0):
            init = init0[k - 1, :]
        else:
            init = np.random.rand(*r.shape) * r + rng[0, :]

        # breakpoint()
        if use_jax:
            if optconfig["jax"] == "LBFGS":
                solver = LBFGS(
                    fun=h,
                    # tol=options["gtol"],
                    # maxiter=options["maxiter"],
                    # linesearch="backtracking",
                    # implicit_diff=True,
                    # jit=False,
                    verbose=False,
                    implicit_diff=optconfig["implicit"],
                )
            elif optconfig["jax"] == "BFGS":
                solver = BFGS(
                    fun=h,
                    # tol=options["gtol"],
                    # maxiter=options["maxiter"],
                    # linesearch="backtracking",
                    # implicit_diff=True,
                    # jit=False,
                    implicit_diff=optconfig["implicit"],
                    verbose=False,
                )

            elif optconfig["jax"] == "ScipyBFGS":
                solver = ScipyMinimize(
                    fun=h,
                    method="BFGS",
                    # tol=options["gtol"],
                    # maxiter=options["maxiter"],
                    # linesearch="backtracking",
                    # implicit_diff=True,
                    # implicit_diff=optconfig["implicit"],
                    # jit=False,
                    # verbose=False,
                )

            params, state = solver.run(jnp.array(init))
            # jacobian = np.array(state.grad)
            # res_jax = jax.scipy.optimize.minimize(
            #     fun=h,
            #     x0=jnp.array(init),
            #     method="BFGS",
            #     tol=options["gtol"],
            #     options={"maxiter": options["maxiter"]},
            # )
            # H_tmp = np.array(jnp.linalg.inv(res_jax.hess_inv).block_until_ready())
            # sumG = float(jnp.mean(jnp.abs(res_jax.jac)).block_until_ready())

            # this will be a dataclass that was custom designed for this purpose (see above)
            # res = OptimResults()
            # res.x = np.array(res_jax.x)
            # res.success = bool(res_jax.success)
            # res.status = int(res_jax.status)
            # res.fun = float(res_jax.fun)
            # res.jac = np.array(res_jax.jac)
            # res.hess_inv = np.array(res_jax.hess_inv)
            # res.nfev = int(res_jax.nfev)
            # res.njev = int(res_jax.njev)
            # res.nit = int(res_jax.nit)

            res = OptimResults()
            res.x = np.array(params)
            # res.success = bool(res_jax.success)
            # res.status = int(res_jax.status)
            if optconfig["jax"] == "ScipyBFGS":
                res.jac = np.array(jax.jacobian(h)(params))
                res.H = np.array(jax.hessian(h)(params))
                res.fun = float(state.fun_val)
                res.njev = int(state.num_jac_eval)
            else:
                res.fun = float(state.value)
                res.jac = np.array(state.grad)
                res.njev = int(state.num_grad_eval)
                try:
                    res.H = np.array(state.H)
                except AttributeError:
                    res.H = np.array(jax.hessian(h)(params))

            res.nfev = int(state.num_fun_eval)
            res.nit = int(state.iter_num)

            H_tmp = res.H
            sumG = float(np.mean(np.abs(res.jac)))

        elif optconfig["estimagic"]:
            if optconfig["jax_jit"]:
                h = jax.jit(h)
            if optconfig["jax_jac"]:
                jac = jax.jacobian(h)
            else:
                jac = None

            estimagic_res = em.minimize(
                criterion=h, params=init, algorithm="scipy_bfgs", derivative=jac
            )

            res = OptimResults()
            res.x = estimagic_res.params
            res.jac = estimagic_res.algorithm_output["solution_derivative"]
            res.H = em.second_derivative(func=h, params=res.x)["derivative"]
            res.fun = estimagic_res.criterion
            res.njev = estimagic_res.n_derivative_evaluations
            res.nfev = estimagic_res.n_criterion_evaluations
            res.nit = estimagic_res.n_iterations
            H_tmp = res.H
            sumG = np.mean(np.abs(res.jac))

        else:
            res = minimize(
                h,
                init,
                method=optconfig["algorithm"],
                # jac="2-point",
                jac="3-point",
                options=options,
                # hess=None,
            )

            if optconfig["hess_recalc"]:
                H_tmp = Hessian(h)(res.x)
            else:
                if isinstance(res.hess_inv, np.ndarray):
                    H_tmp = np.linalg.inv(res.hess_inv)
                else:
                    H_tmp = np.linalg.inv(res.hess_inv.todense())

            sumG = np.mean(np.abs(res.jac))

        if np.any(np.isnan(H_tmp)):
            print("Hessian JAX autograd failed. Falling back to numdifftools.")
            H_tmp = Hessian(h)(res.x)
            if np.any(np.isnan(H_tmp)):
                breakpoint()
            # ishesspos = False

        ishesspos = np.all(np.linalg.eigvals(H_tmp) > 0)
        if (flag != 1 or (res.fun < F)) and ishesspos and (sumG < optconfig["tolgrad"]):
            flag = 1
            tx = res.x
            F = res.fun
            H = H_tmp
            G = res.jac

        if (
            (flag != 1 and (res.fun < F))
            and ishesspos
            and (sumG > optconfig["tolgrad"])
        ):  # minimal condition
            flag = 0.5
            tx = res.x
            F = res.fun
            H = H_tmp
            G = res.jac

        P.append(tx)
        NLL.append(F)
        # except Exception as e:
        #     breakpoint()
        #     logging(
        #         optconfig["verbose"],
        #         fid,
        #         "--- This initialization was aborted (there might be a problem with the model)\n",
        #     )
        #     logging(
        #         optconfig["verbose"],
        #         fid,
        #         "--- The message of optimization routine is:\n",
        #     )
        #     logging(optconfig["verbose"], fid, f"---    {str(e)}\n")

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


def cbm_lap(data, model, prior, fname="", pconfig=None):
    logfile = "testlog.txt"
    # Evaluate prior
    mu = prior["mean"]
    v = prior["variance"]
    d = len(mu)  # number of parameters
    if np.isscalar(v):
        v = v * np.eye(d)
    if np.ndim(v) == 1:
        v = np.diag(v)
    # if mu.ndim == 1:
    #     mu = mu.reshape(-1, 1)
    A = np.linalg.inv(v)
    prior = {"mean": mu, "precision": A}
    N = len(data)  # number of samples (subjects)

    # if not pconfig:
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
    # breakpoint()
    if not ok:
        return None, False

    # The main algorithm
    # flags = np.nan * np.ones(N)
    flags = []
    # loglik = np.nan * np.ones(N)
    # loglik = [np.nan] * N
    loglik = []
    # theta = [None] * N
    theta = []
    # A = [None] * N
    A = []
    # G = np.nan * np.ones((d, N))
    G = []
    # lme = np.nan * np.ones(N)  # log-model-evidence
    lme = []
    # Ainvdiag = [None] * N
    Ainvdiag = []
    # logdetA = np.nan * np.ones(N)
    logdetA = []
    success = True

    theta_n_l = []
    loglik_n_l = []
    A_n_l = []
    G_n_l = []
    flag_n_l = []

    for n in tqdm(range(N)):
        if verbose:
            with open(logfile, "a") as fid:
                print(f"Subject: {n+1:02d}", file=fid)

        dat = data[n]
        loglik_n, theta_n, A_n, G_n, flag_n, _ = cbm_quad_lap(
            dat, model, prior, pconfig, None, "LAP"
        )
        # breakpoint()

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
                    ptconfig["tolgrad"] = tolgrad
                    loglik_n, theta_n, A_n, G_n, flag_n, _ = cbm_quad_lap(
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
                loglik_n, _, _ = cbm_loggaussian(theta_n.T, model, prior, dat)
                A_n = np.nan * np.ones((d, d))
                G_n = np.nan * np.ones((1, d))  # Create a 1xd array of NaNs
            else:
                cbm = None
                with open(logfile, "a") as fid:
                    print(f"No minimum found for subject {n:02d}", file=fid)
                success = 0
                return (cbm, success)

        # Update result collections
        # flags[n] = flag_n
        # theta[n] = theta_n
        # loglik[n] = loglik_n
        # A[n] = A_n
        # Ainvdiag[n] = np.diag(A_n ** (-1))
        flags.append(flag_n)
        theta.append(theta_n)
        loglik.append(loglik_n)
        A.append(A_n)
        Ainvdiag.append(np.diag(A_n ** (-1)))
        # G[:, n] = G_n.T  # if G_n.ndim > 1 else G_n
        G.append(G_n.T)
        logdetAn = 2 * np.sum(np.log(np.diag(cholesky(A_n))))
        # logdetA[n] = logdetAn
        logdetA.append(logdetAn)

        # lme[n] = loglik_n + 0.5 * d * np.log(2 * np.pi) - 0.5 * logdetan
        lme.append(loglik_n + 0.5 * d * np.log(2 * np.pi) - 0.5 * logdetAn)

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
        "output": {"parameters": np.array(theta).T, "log_evidence": np.array(lme).T},
    }

    if fname:
        with open(fname, "wb") as f:
            pickle.dump(cbm, f)

    if verbose:
        with open(logfile, "a") as fid:
            print("done :]", file=fid)

    return cbm, success


def cbm_hbi_exceedance(alpha, L=np.nan, L0=np.nan, calc_pxp_bor=False):
    """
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
    """
    if calc_pxp_bor:
        if np.isnan(L) or np.isnan(L0):
            raise ValueError(
                "For computing pxp and bor, L0 (log-evidence under the null) is required!"
            )

    Nsamp = 1e6
    xp, pxp, bor = compute_exceedance(alpha, L, L0, Nsamp)

    exceedance = {"xp": xp, "pxp": pxp, "bor": bor, "alpha": alpha, "L": L, "L0": L0}
    if calc_pxp_bor:
        return exceedance, xp, pxp, bor
    else:
        return exceedance


def compute_exceedance(alpha, L, L0, Nsamp):
    K = len(alpha)
    if K == 2:
        # Comparison of 2 models
        xp = np.array(
            [beta.cdf(0.5, alpha[1], alpha[0]), beta.cdf(0.5, alpha[0], alpha[1])]
        )
    else:
        # Comparison of >2 models: use sampling approach
        xp = dirichlet_exceedance(alpha, Nsamp)

    bor = 1 / (1 + np.exp(L - L0))
    # Compute protected exceedance probs - Eq 7 in Rigoux et al.
    pxp = (1 - bor) * xp + bor / K

    return xp, pxp, bor


def dirichlet_exceedance(alpha, Nsamp=1e6):
    Nk = len(alpha)
    # Perform sampling in blocks to manage memory usage
    blk = np.ceil(Nsamp * Nk * 8 / 2**28)
    blk = [Nsamp // blk] * blk
    blk[-1] = Nsamp - sum(blk[:-1])

    xp = np.zeros(Nk)
    for b in blk:
        # Sample from univariate gamma densities then normalise
        r = gamma.rvs(alpha, size=(b, Nk))
        r /= r.sum(axis=1, keepdims=True)

        # Exceedance probabilities
        j = np.argmax(r, axis=1)
        xp += np.bincount(j, minlength=Nk)

    xp /= Nsamp
    return xp
