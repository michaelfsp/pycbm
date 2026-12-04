import datetime
import functools
import inspect
import itertools
import os
import pickle
import warnings

import numpy as np
import ray
from scipy.special import gammaln, log1p, psi
from scipy.stats import t

from .cbm import (
    _logdet_from_upper_cholesky,
    _prepare_spd_matrix,
    cbm_loggaussian,
    cbm_quad_lap,
    cbm_quad_lap_ray,
)
from .config import cbm_hbi_config, cbm_optim_config
from .exceedance import cbm_hbi_exceedance
from .utils import logging, save_cbm_to_file


def _compute_ElogpH(Nk, Dk, beta_k, ElogdetT_k, Etau_k, Sdiag_k, thetabar_k, a_k):
    return (
        0.5 * Nk * ElogdetT_k
        - 0.5 * Nk * Dk * np.log(2 * np.pi)
        - 0.5 * Nk * Dk / beta_k
        - 0.5 * Nk * np.sum(Etau_k * (Sdiag_k + (thetabar_k - a_k) ** 2))
    )


def _fallback_warning_context(isnull):
    """Return (stacklevel, profile_key) for prior-fallback warnings."""
    hbi_file = os.path.realpath(__file__)
    called_via_null = False
    stacklevel = 1
    frame = inspect.currentframe()
    try:
        frame = frame.f_back if frame is not None else None
        while frame is not None:
            if os.path.realpath(frame.f_code.co_filename) != hbi_file:
                break
            if frame.f_code.co_name == "cbm_hbi_null":
                called_via_null = True
            stacklevel += 1
            frame = frame.f_back
    finally:
        del frame
    profile_key = (
        "null_prior_fallbacks" if (isnull and called_via_null) else "prior_fallbacks"
    )
    return stacklevel, profile_key


def cbm_hbi(data, models, fcbm_maps, fname=None, config=None, optimconfigs=None):
    """
    Implements Hierarchical Bayesian Inference (HBI) for model fitting and
    comparison. This is a wrapper around `cbm_hbi_hbi`.

    Parameters
    ----------
    data : iterable
        Data for all subjects.
    models : list
        A list containing models' functions.
    fcbm_maps : list
        A list containing file paths to files saved by cbm_lap.
    fname : str, optional
        File path to pickle file for saving the output.
    config : dict, optional
        Configuration for HBI algorithm.
    optimconfigs : dict, optional
        Configuration for optimization algorithm.

    Returns
    -------
    dict
        Dictionary containing the output of HBI. The profile's
        `prior_fallbacks` records (iteration, model, subject) indices,
        all one-based, for updates that used the prior after a fit failure.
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
    isnull = False

    # Load or initialize HBI configuration
    config = cbm_hbi_config(config)

    # Initialize HBI with given or default values
    inits, priors = cbm_hbi_init(
        flap=fcbm_maps,
        hyper=hyper,
        limInf=isnull,
        initialize_r=config.get("initialize", None),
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


def cbm_hbi_init(flap, hyper, limInf=False, initialize_r="all_r_1", families=None):
    """
    Initializes the HBI algorithm.

    Parameters
    ----------
    flap : list
        List of filepaths containing results saved by cbm_lap.
    hyper : dict
        Dictionary containing HBI hyper parameters. See page 31 of paper for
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

    limInf : bool
        Whether to set all alphas to infinit. Default is `False`.
    initialize_r : {'all_r_1', 'cluster_r'}
        Initialization method. 'all_r_1' initializes all r values to 1 for all
        models and all subjects / samples. 'cluster_r' attempts to pre-estimate
        the contribution of each model to each subject's data by computing the
        posterior belief g(i,k)=q(m_i=k|y_i) that model k generated the data
        for the i-th subject. Default is `'all_r_1`.
    families : {None, collection}
        Not in practical use. Default is `None`.

    Returns
    -------
    dict
        Dictionary containing keys:

            qh : dict
                Dictionary containing keys:

                    logf : numpy.ndarray
                        Array of shape (K,N), where K is the number of models
                        and N is the number of subjects, containing log
                        Gaussian of joint model and prior.
                    theta : list
                        List of parameter value estimates obtained by cbm_lap
                        of length K, where K is the number of models. Each
                        element of this list is in turn a numpy.ndarray of
                        shape (N,D_k) where N is the number of subjects and
                        D_k is the number of parameters in model K.
                    Ainvdiag : list
                        List of parameter value estimates obtained by cbm_lap
                        of length K, where K is the number of models. Each
                        element of this list is in turn a numpy.ndarray of
                        shape (N,D_k) where N is the number of subjects and
                        D_k is the number of parameters in model K.
            r : numpy.ndarray
                Array of shape (K,N), where K is the number of models and N is
                the number of subjects, containing initialization values for
                the model subject responsibilities.
            bound : dict
    """
    # TODO: document limInf and families better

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
            "Elogpm": 0.0,
            "ElogqH": np.nan,
            "ElogqZ": np.nan,
            "Elogqmu": np.nan,
            "Elogqtau": np.nan,
            "Elogqm": 0.0,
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
    N = cbm_maps[0]["output"]["parameters"].shape[1]

    def _validate_finite_array(name, value, model_index):
        arr = np.asarray(value, dtype=float)
        if not np.all(np.isfinite(arr)):
            raise ValueError(
                f"Non-finite {name} loaded from cbm_lap for model {model_index}."
            )

    for k in range(K):
        cbm_map = cbm_maps[k]
        logrho[k] = cbm_map["math"]["lme"]
        logf[k] = cbm_map["math"]["loglik"]
        a0[k] = cbm_map["input"]["prior"]["mean"]
        theta[k] = np.array(cbm_map["math"]["theta"])
        Ainvdiag[k] = np.array(cbm_map["math"]["Ainvdiag"])
        logdetA[k] = cbm_map["math"]["logdetA"]
        _validate_finite_array("log model evidence", logrho[k], k)
        _validate_finite_array("log likelihood", logf[k], k)
        _validate_finite_array("theta", theta[k], k)
        _validate_finite_array("Ainvdiag", Ainvdiag[k], k)
        _validate_finite_array("logdetA", logdetA[k], k)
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

    if initialize_r == "all_r_1":
        # initialize with r=1 (i.e. assuming zkn = 1)
        r = np.ones((K, N))
    elif initialize_r == "cluster_r":
        lme = np.vstack(logrho).T
        r = init_cluster_r(lme, pm["alpha"])

    bound = {"bound": bb, "qHZ": None, "qmutau": None, "qm": None}
    inits = {"qh": qh, "r": r, "bound": bound}
    priors = {"hyper": hyper, "pmutau": pmutau, "pm": pm}

    return inits, priors


def init_cluster_r(lme, alpha0):
    """
    Init HBI by estimating the contribution of each model to each subject's
    data by computing the posterior belief g(i,k)=q(m_i=k|y_i) that model k
    generated the data for the i-th subject.

    Parameters
    ----------
    lme : numpy.ndarray
        Numpy array of shape (N,K) with log model evidences estimated by
        cbm_lap, where N is the number of subjects and K is the number of
        models.
    alpha0 : list of float, tuple of float, or numpy.ndarray
        A 1-dimensional collection of alpha values for the Dirichlet prior.

    Returns
    -------
    numpy.ndarray
        Numpy array of shape (N,K) with posterior beliefs as values for
        initialization of model responsibilities, where N is the number of
        subjects and K is the number of models.
    """
    Ni, Nk = lme.shape  # Number of subjects, Number of models
    c = 1
    tolc = 1e-4

    # prior observations
    alpha = np.copy(alpha0)

    # iterative VB estimation
    while c > tolc:
        # compute posterior belief g(i,k)=q(m_i=k|y_i) that model k generated
        # the data for the i-th subject
        log_u = np.full((Ni, Nk), np.nan)
        u = np.full((Ni, Nk), np.nan)
        g = np.full((Ni, Nk), np.nan)

        for i in range(Ni):
            for k in range(Nk):
                if np.any(np.isinf(alpha)):
                    log_u[i, k] = lme[i, k]
                    # in case any of alpha0 is inf this is to be expected.
                    # otherwise we warn the user
                    if not np.any(np.isinf(alpha0)):
                        warnings.warn(
                            "Infinit alpha detected. If you are running \
                                cbm_hbi_null this should not be OK. \
                                Consider comparing results with initialization\
                                 method 'all_r_1.",
                            UserWarning,
                        )
                else:
                    # integrate out prior probabilities of models in log space
                    log_u[i, k] = lme[i, k] + psi(alpha[k]) - psi(np.sum(alpha))

            # exponentiate to return probabilities to non-log space
            u[i, :] = np.exp(log_u[i, :] - np.max(log_u[i, :]))

            # normalization: sum across all models for the i-th subject
            u_i = np.sum(u[i, :])
            g[i, :] = u[i, :] / u_i

        beta = np.full(Nk, np.nan)

        # Expected number of subjects whose data we believe to have been
        # generated by model k
        for k in range(Nk):
            beta[k] = np.sum(g[:, k])

        # Update alpha
        prev = np.copy(alpha)
        for k in range(Nk):
            alpha[k] = alpha0[k] + beta[k]

        # Check for convergence
        if np.any(np.isinf(alpha)) or np.any(np.isnan(prev)):
            # in case any of the values is inf c would be nan and that would
            # make the while loop break because `np.nan > tolc` yields False
            # therefore explicitly testing for this condition and breaking the
            # loop doesn't change the results, as the while loop would end
            # anyway but here is hoping that it would result and more easily
            # interpretable code
            break
        else:
            c = np.linalg.norm(alpha - prev)

    r = g.T

    return r


def cbm_hbi_hbi(data, user_input, inits, priors):
    """
    Implements Hierarchical Bayesian Inference (HBI) for model fitting and
    comparison.

    Parameters
    ----------
    data : iterable
        Data for all subjects.
    user_input : dict
        Dictionary containing keys:

            models : list
                List of model functions.
            fcbm_maps : list
                List containing filepath of pickle file containing outputs of
                cbm_lap for each subject.
            fname : str
                Filepath to pickle file to be used to save the output of HBI.
            config : dict
                Dictionary containing configuration settings for HBI. See
                `cbm_hbi_config.
            optimconfigs : dict
                Dictionary containing configuration settings for optimization.
                See `cbm_optim_config`.

    inits : dict
    priors :

    Returns
    -------
    dict
        Dictionary containing the output of HBI.
    """
    models = user_input["models"]
    fcbm_maps = user_input["fcbm_maps"]
    fname = user_input["fname"]
    config = user_input["config"]
    optconfigs = user_input["optimconfigs"].copy()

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

    # configuration, see cbm_hbi_config for more information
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
        # if no log-file address is passed, but fname is not empty, create a
        # log-file address using fname
        fdir, fn = os.path.split(fname)
        flog = os.path.join(fdir, f"{fn}.log")

    # Open log file if needed
    if flog:
        fid = open(flog, "a")
    else:
        fid = None

    verbose_multiK = verbose and (K > 1) and not isnull

    # Configuration for optimization. see cbm_optim_config for more info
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
    prior_fallbacks = []

    math = []
    while not terminate and iter <= maxiter:
        iter += 1
        logging(config["verbose"], fid, f"Iteration {iter}\n")

        # 1: Calculate the summary statistic
        Nbar, thetabar, Sdiag = hbi_sumstats(r, qhquad)

        # 2: Update parameters of q(mu,tau,m)
        qmutau, bound["qmutau"] = hbi_qmutau(pmutau, Nbar, thetabar, Sdiag)
        bound, _ = hbi_bound(bound, "qmutau")
        qm, bound["qm"] = hbi_qm(pm, Nbar)
        bound, _ = hbi_bound(bound, "qm")

        # 3: Update individual posteriors
        qhquad = hbi_qhquad(
            models, data, config["optconfigs"], qmutau, qhquad, fid, opt_parallel
        )
        prior_fallbacks.extend(
            (iter, model, subject) for model, subject in qhquad["prior_fallbacks"]
        )

        # 4: Update responsibilities
        r, bound["qHZ"] = hbi_qHZ(qmutau, qm, qhquad, thetabar, Sdiag)
        bound, _ = hbi_bound(bound, "qHZ")

        # 5: Check for convergence
        dprog, prog = hbi_prog(prog, bound["bound"]["L"], qm["alpha"], thetabar, Sdiag)

        # TODO: implement tolL; note that it was not implemented in the original MATLAB code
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
    if prior_fallbacks:
        first_iter, first_model, first_subject = prior_fallbacks[0]
        fit_name = "Null HBI" if isnull else "HBI"
        stacklevel, profile_key = _fallback_warning_context(isnull)
        warnings.warn(
            f"{fit_name} used prior means and precisions for {len(prior_fallbacks)} "
            "subject-model updates after optimization failed its checks "
            f"(first at iteration {first_iter}, model {first_model}, "
            f"subject {first_subject}). See profile['{profile_key}'] for all updates.",
            RuntimeWarning,
            stacklevel=stacklevel,
        )

    # Final steps: Calculating hierarchical errorbars,
    # exceedance probabilities, creating output structure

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
    math["exceedance"] = cbm_hbi_exceedance(alpha=math["qm"]["alpha"])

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
        "prior_fallbacks": prior_fallbacks,
    }

    # test whether user_input["models"] is pickleable. pickling tends to fail with JAX models
    try:
        pickle.dumps(user_input["models"])
    except pickle.PicklingError:
        # models are not pickleable
        models_list_forpickle = []
        for m in user_input["models"]:
            try:
                pickle.dumps(m)
            except:
                models_list_forpickle.append(repr(m))
        user_input["models"] = models_list_forpickle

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


def hbi_sumstats(r, qh):
    """
    Calculates summary statistics of HBI.

    Parameters
    ----------
    r : numpy.ndarray
        Matrix of responsibilities (K x N), where K is the number of models and
        N is the number of subjects.
    qh : dict
        Dictionary containing keys 'theta' and 'Ainvdiag', both of which are
        lists of length K of (N x D_k) arrays where D_k is the parameter
        dimension for model k.

    Returns
    -------
    numpy.ndarray
        One-dimensional array of length K, where K is number of models, with
        the estimated number of subjects expressing each model. See eq. 11 in
        Piray et at 2019.
    list
        List of one-dimensional arrays of length D_k, where D_k is the number
        of parameters in each model, containing population level parameter
        value estimates. See eq. 12 in Piray et at 2019.
    list
        List of one-dimensional arrays of length D_k, where D_k is the number
        of parameters in each model, containing population level parameter
        value variances. See eq. 13 in Piray et at 2019.
    """
    theta = qh["theta"]
    Ainvdiag = qh["Ainvdiag"]

    K = len(theta)
    thetabar = [None] * K
    Sdiag = [None] * K
    Nbar = np.full(K, np.nan)

    for k in range(K):
        Nk = np.sum(r[k, :])
        Nbar[k] = Nk
        eps = np.finfo(float).eps

        # Calculate weighted average
        # If no single subject has an r value greater than 0 for model k, then the weighted average of theta values will yield an invalid value in divide because Nk is the sum of all subjects r values for model k. We need to explicitly catch these cases
        # if Nk == 0:
        if Nk < eps:
            # If Nk is zero we can't take the weighted average and use a simple mean instead
            thetabar[k] = np.mean(theta[k], axis=0)
        else:
            thetabar[k] = np.sum(theta[k] * r[k, np.newaxis].T, axis=0) / Nk

        # Calculate weighted variance
        # The same logic applies to the variance (see above)
        # if Nk == 0:
        if Nk < np.finfo(float).eps:
            Sdiag[k] = np.mean((theta[k] ** 2 + Ainvdiag[k]), axis=0) - thetabar[k] ** 2

        else:
            Sdiag[k] = (
                np.sum((theta[k] ** 2 + Ainvdiag[k]) * r[k, np.newaxis].T, axis=0) / Nk
                - thetabar[k] ** 2
            )

        # temp placeholder
        # Sdiag[k] = np.sum((theta[k]**2 + Ainvdiag[k]) * r[k, :], axis=1) / Nk - thetabar[k]**2

        # square_plus_diag = (theta[k] ** 2 + Ainvdiag[k]) * r[k, :][:, np.newaxis]
        # Sdiag2[k] = np.sum(square_plus_diag, axis=0) / Nk - thetabar[k] ** 2

        # These terms enter the Gaussian-Gamma variance update and must remain
        # finite, strictly positive variance-like quantities.
        Sdiag_k = np.asarray(Sdiag[k], dtype=float)
        bad = ~np.isfinite(Sdiag_k) | (Sdiag_k <= eps)
        Sdiag_k[bad] = eps
        Sdiag[k] = Sdiag_k
    return Nbar, thetabar, Sdiag


def hbi_qmutau(pmutau, Nbar, thetabar, Sdiag):
    """
    Update variational parameters for the Gaussian-Gamma distribution over mu
    and tau, q(mu, tau)

    This function performs variational updates for the parameters of the Gaussian-Gamma
    distribution over the group-level mean (mu) and precision (tau) parameters in the
    hierarchical Bayesian inference model.

    Parameters
    ----------
    pmutau : list
        Prior parameters for mu and tau distributions, containing dictionaries with
        keys 'a', 'beta', 'nu', 'sigma' for each group.
    Nbar : array-like
        Number of observations for each group.
    thetabar : array-like
        Mean of subject-level parameters for each group.
    Sdiag : array-like
        Diagonal elements of the covariance matrix for each group.

    Returns
    -------
    qmutau : list
        Updated variational parameters for mu and tau distributions.
    bound : dict
        Components of the variational bound related to mu and tau.
    """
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

        beta[k] = beta0k + Nk  # eq. 15
        a[k] = (beta0k * a0k + Nk * thetabar[k]) / beta[k]  # eq. 14
        nu[k] = nu0k + 0.5 * Nk  # eq. 17
        sigma[k] = sigma0k + 0.5 * (
            Nk * Sdiag[k] + Nk * beta0k / (Nk + beta0k) * (thetabar[k] - a0k) ** 2
        )  # eq. 16

        Elogtau[k] = psi(nu[k]) - np.log(sigma[k])
        Etau[k] = nu[k] / sigma[k]
        logG[k] = sum(-gammaln(nu[k]) + nu[k] * np.log(sigma[k]))

        # the lower bound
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

        ElogpH[k] = _compute_ElogpH(
            Nk, Dk, beta[k], ElogdetT, Etau[k], Sdiag[k], thetabar[k], a[k]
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

    alpha = alpha0 + Nbar  # eq. 18
    alpha_star = np.sum(alpha)
    # TODO: have a second look at this
    # a warnings is raised if inf - inf subtraction is encountered
    # this is expected so we can demote it to a print
    if pm["limInf"]:
        with np.errstate(invalid="ignore"):
            Elogm = psi(alpha) - psi(alpha_star)
    else:
        Elogm = psi(alpha) - psi(alpha_star)

    loggamma = gammaln(alpha)
    if pm["limInf"]:
        with np.errstate(invalid="ignore"):
            logC = gammaln(alpha_star) - np.sum(loggamma)
    else:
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
    """
    Updates the variational parameters for q(H,Z), which represents the joint posterior
    distribution over individual parameters (H) and model assignments (Z) in the
    Hierarchical Bayesian Inference framework.

    Parameters
    ----------
    qmutau : list
        List of dictionaries containing variational parameters for the group-level
        mean (mu) and precision (tau) parameters for each model. Each dictionary
        contains:
        - a : array-like
            Group-level mean parameters
        - Etau : array-like
            Expected precision parameters
        - Elogtau : array-like
            Expected log precision parameters

    qm : dict
        Dictionary containing variational parameters for model frequencies, including:
        - limInf : bool
            Whether using infinite alpha values
        - Elogm : array-like
            Expected log model probabilities

    qh : dict
        Dictionary containing current individual posterior parameters:
        - logf : array-like
            Log likelihood values
        - logdetA : array-like
            Log determinant of Hessian matrices

    thetabar : list
        List of mean parameter values for each model

    Sdiag : list
        List of parameter variances for each model

    Returns
    -------
    tuple
        - r : numpy.ndarray
            Updated responsibilities matrix of shape (K,N) where K is number of models
            and N is number of subjects
        - bound : dict
            Dictionary containing bound components:
            - module : str
                Name of module ("qHZ")
            - ElogpX : array-like
                Expected log likelihood
            - ElogpH : array-like
                Expected log prior on parameters
            - ElogpZ : array-like
                Expected log prior on model assignments
            - ElogqH : array-like
                Expected log variational distribution on parameters
            - ElogqZ : array-like
                Expected log variational distribution on model assignments
    """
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

    # This should be equal according to the original MATLAB code
    # lambda_ = np.zeros(len(D))
    # for k in range(len(D)):
    #     lambda_[k] = D[k]/2 * (psi(qmutau[k].nu) - np.log(qmutau[k].nu) - qmutau[k].beta**(-1))
    logrho = (
        logf
        - 0.5 * logdetA
        + lambda_[:, np.newaxis]
        + 0.5 * D[:, np.newaxis] * np.log(2 * np.pi)
        + qm["Elogm"][:, np.newaxis]
    )

    if qmlimInf:
        r = np.ones((K, N)) / K
    # else:
    #     for k in range(K):
    #         r[k, :] = 1 / np.sum(np.exp(logrho - logrho[k, :]), axis=0)

    logeps = np.exp(log1p(-1 + np.finfo(float).eps))
    for k in range(K):
        if not qmlimInf:
            # The following two lines are a literal reimplementation of the original code, with increased
            # 128 bit precision, but is still not always numerically stable enough
            # rarg = logrho - logrho[k, np.newaxis]
            # r[k, :] = 1.0 / np.sum(np.exp(rarg, dtype="float128"), axis=0)

            # This is more numerically stable
            r[k, :] = calculate_r_k_stable(logrho, k)

        Nk = np.sum(r[k, :])
        Dk = D[k]

        ElogpH[k] = _compute_ElogpH(
            Nk, Dk, beta[k], ElogdetT[k], qmutau[k]["Etau"], Sdiag[k], thetabar[k], qmutau[k]["a"]
        )
        ElogpZ[k] = Nk * qm["Elogm"][k]
        ElogpX[k] = np.sum(r[k, :] * (logf[k, :] - 0.5 * Dk + lambda_[k])) - ElogpH[k]

        # when r is very close to zero logr yields -inf and 0 * -inf will yield a nan
        # rlogr = r[k, :] * log1p(-1 + r[k, :])
        # so we explicitly take care of that scenario using these 3 lines
        # instead of the previous commented out line
        logr = log1p(-1 + r[k, :])
        logr[logr == -np.inf] = 0.0
        rlogr = r[k, :] * logr

        rlogr[r[k, :] < logeps] = 0.0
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


def hbi_qhquad(models, data, pconfig, qmutau, qh, fid, opt_parallel):
    """
    Updates individual posterior q(H|Z) for each subject and model.

    Parameters
    ----------
    models : list
        List of model functions.
    data : list
        List of data for each subject.
    pconfig : list
        List of configuration dictionaries for each model.
    qmutau : list
        List of dictionaries containing variational parameters for mu and tau.
    qh : dict
        Dictionary containing current individual posterior parameters.
    fid : file object or None
        File handle for logging output.
    opt_parallel : bool
        Whether to run optimization in parallel using Ray.

    Returns
    -------
    dict
        Updated individual posterior parameters containing:
        - logf: Log likelihood values
        - theta: Parameter estimates
        - Ainvdiag: Diagonal of inverse Hessian
        - logdetA: Log determinant of Hessian
        - prior_fallbacks: One-based (model, subject) indices of updates that used
          the prior mean and precision.
    """
    N = len(data)
    K = len(models)

    mu = [None] * K
    precision = [None] * K
    priors = [{"mean": mu[k], "precision": precision[k]} for k in range(K)]
    D = np.nan * np.ones(K)

    verbose = np.nan * np.ones(K)
    allconfigs = [[None for _ in range(N)] for _ in range(K)]
    for k in range(K):
        D[k] = len(qmutau[k]["a"])
        priors[k] = {"mean": qmutau[k]["a"], "precision": np.diag(qmutau[k]["Etau"])}
        for n in range(N):
            inits = qh["theta"][k][n, :]
            allconfigs[k][n] = pconfig[k].copy()
            allconfigs[k][n]["inits"] = inits.copy()
        verbose[k] = pconfig[k]["verbose"]

    # if verbose is False for optimization, do not write optimization messages
    # on the log-file too
    if not np.all(verbose):
        fid = None

    if opt_parallel:
        # try:
        #     logf, theta, A, _, flag = cbm_loop_quad_lap(
        #         data, models, priors, allconfigs, fid, "LAP"
        #     )
        # except Exception as msg:
        #     # Save log context and re-raise exception with message
        #     with open("log_cm.mat", "w") as f:
        #         f.write(str({"logf": logf, "theta": theta, "A": A, "flag": flag}))
        #     raise Exception(f"error: {msg}")

        # parallel_test
        # breakpoint()
        parallel_objs = [
            cbm_quad_lap_ray.remote(
                data=data[n],
                model=models[k],
                prior=priors[k],
                config=allconfigs[k][n],
                fid=None,
                mode="LAP",
            )
            for k in range(K)
            for n in range(N)
        ]
        parallel_res = ray.get(parallel_objs)
        theta = [[[].append(None) for n in range(N)] for k in range(K)]
        logf = np.nan * np.ones((K, N))
        A = [[None for n in range(N)] for k in range(K)]
        flag = np.nan * np.ones((K, N))

        for i, (k, n) in enumerate(itertools.product(range(K), range(N))):
            logf[k, n], theta_k_n, A_k_n, _, flag_k_n, _ = parallel_res[i]
            theta[k][n] = theta_k_n
            A[k][n] = A_k_n
            flag[k, n] = flag_k_n

    else:
        theta = []
        logf = np.nan * np.ones((K, N))
        A = [[None for n in range(N)] for k in range(K)]
        flag = np.nan * np.ones((K, N))
        for k in range(K):
            theta.append([])
            for n in range(N):
                logf[k, n], theta_k_n, A_k_n, _, flag_k_n, _ = cbm_quad_lap(
                    data[n], models[k], priors[k], allconfigs[k][n], fid, "LAP"
                )
                theta[-1].append(theta_k_n)
                A[k][n] = A_k_n
                flag[k, n] = flag_k_n

    Ainvdiag = [None] * K
    logdetA = np.nan * np.ones((K, N))
    prior_fallbacks = []
    for k in range(K):
        Ainvdiag[k] = [None] * N
        for n in range(N):
            # for n in range(N):
            #     for k in range(K):
            if flag[k, n] < 1:
                # if no good gradient found(i.e. optimization wasn't successful), use the prior values for this subject-model
                prior_fallbacks.append((k + 1, n + 1))
                theta_n = priors[k]["mean"]
                logf[k, n], _, _ = cbm_loggaussian(
                    theta_n,
                    models[k],
                    priors[k],
                    data[n],
                    numba_optims=pconfig[k]["numba_optims"],
                )
                A[k][n] = priors[k]["precision"]
                theta[k][n] = theta_n
            matrix_name = f"HBI subject precision/Hessian for model {k}, subject {n}"
            A[k][n], chol_A_kn, _ = _prepare_spd_matrix(
                A[k][n], matrix_name, repair=True
            )
            logdetA_kn = _logdet_from_upper_cholesky(chol_A_kn)
            Ainvdiag[k][n] = np.diag(np.linalg.inv(A[k][n]))
            logdetA[k, n] = logdetA_kn

    for k in range(len(theta)):
        theta[k] = np.array(theta[k])
    return {
        "logf": logf,
        "theta": theta,
        "Ainvdiag": Ainvdiag,
        "logdetA": logdetA,
        "prior_fallbacks": prior_fallbacks,
    }


def hbi_prog(prog, L, alpha, thetabar, Sdiag):
    """
    Calculates parameters for testing convergence of the HBI algorithm.

    Parameters
    ----------
    prog : list
        List of dictionaries containing previous convergence parameters.
    L : float
        Current lower bound value.
    alpha : numpy.ndarray
        Current alpha values for model frequencies.
    thetabar : list
        List of current mean parameter values for each model.
    Sdiag : list
        List of current parameter variances for each model.

    Returns
    -------
    dict
        Dictionary containing convergence metrics (dL, dalpha, dx)

            dL : float

    list
        List with history of convergence metrics for every iteration
    """
    Lpre = prog[-1]["L"]
    alphapre = prog[-1]["alpha"]
    xpre = prog[-1]["x"]

    # Convert lists to arrays if they aren't already
    if isinstance(thetabar, list) and isinstance(Sdiag, list):
        thetabar = np.hstack(thetabar)
        Sdiag = np.hstack(Sdiag)
    else:
        raise Exception("thetabar and Sdiag should be lists")
    x = thetabar / np.sqrt(Sdiag)

    dx = np.sqrt(np.mean((x - xpre) ** 2))
    dL = L - Lpre

    ibest = np.argmax(alpha)
    if np.any(np.isposinf(alpha)) or np.any(np.isposinf(alphapre)):
        # if running cbm_hbi_hbi as part of the calculations for cbm_hbi_null, alpha
        # will be inf and throw a warning here which we can safely ignore
        with np.errstate(invalid="ignore"):
            dalpha = np.abs(alpha[ibest] - alphapre[ibest])
    else:
        dalpha = np.abs(alpha[ibest] - alphapre[ibest])

    dprog = {"dL": dL, "dalpha": dalpha, "dx": dx}

    return dprog, prog + [{"L": L, "alpha": alpha, "x": x}]


def hbi_bound(bound, lastmodule):
    """
    Updates the variational lower bound after each step of the HBI algorithm.

    Parameters
    ----------
    bound : dict
        Dictionary containing current bound information including ElogpX, ElogpH, etc.
    lastmodule : str
        Name of the last module that was updated ('qHZ', 'qmutau', or 'qm').

    Returns
    -------
    bound : dict
        Updated bound dictionary
    dL : float
        Change in lower bound from previous iteration
    """
    bb = bound["bound"]
    pmlimInf = bb["pmlimInf"]
    Elogpm_Elogqm = bb["Elogpm"] - bb["Elogqm"]
    if pmlimInf:
        Elogpm_Elogqm = 0.0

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
        Elogpm_Elogqm = 0.0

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


def cbm_hbi_null(data, fname_cbm, models=None):
    """
    Implements hierarchical Bayesian inference (HBI) under the null hypothesis.
    Used to compute protected exceedance probabilities.

    Parameters
    ----------
    data : list
        Data for all subjects.
    fname_cbm : str or dict
        Either filepath to saved CBM object or CBM dictionary from cbm_hbi.
    models : list, optional
        The user can pass directly a list of models as used for cbm_hbi in the
        run that generated fname_cbm. This is useful for models that don't pickle
        well.

    Returns
    -------
    dict
        Updated CBM structure with protected exceedance probabilities and the
        null model's `null_prior_fallbacks` in the fit profile.
    """
    inputisfile = False
    if isinstance(fname_cbm, dict):
        cbm = fname_cbm
        fname0 = ""
    elif isinstance(fname_cbm, str):
        try:
            with open(fname_cbm, "rb") as pickle_file:
                cbm = pickle.load(pickle_file)
            inputisfile = True
        except FileNotFoundError:
            raise FileNotFoundError(f"CBM file not found: '{fname_cbm}'")
        except (pickle.UnpicklingError, EOFError):
            raise Exception(f"Invalid or corrupted CBM file: '{fname_cbm}'")

        fname = fname_cbm
        fdir, fname0 = os.path.split(fname)
        fname0 = os.path.join(fdir, f"{os.path.splitext(fname0)[0]}_null.pickle")
    else:
        raise Exception("Invalid cbm file or object")

    if not models:
        models = cbm["input"]["models"]

    fcbm_maps = cbm["input"]["fcbm_maps"]
    config = cbm["input"]["config"]
    optimconfigs = cbm["input"]["optimconfigs"]

    if "flog" in config:
        if isinstance(config["flog"], str):
            fdir, flog = os.path.split(config["flog"])
            flog_ext = os.path.splitext(config["flog"])[1]
            flog = os.path.join(fdir, f"{os.path.splitext(flog)[0]}_null{flog_ext}")
            config["flog"] = flog

    if "fname_prog" in config:
        if isinstance(config["fname_prog"], str):
            fdir, fname_prog = os.path.split(config["fname_prog"])
            fname_prog = os.path.join(
                fdir, f"{os.path.splitext(fname_prog)[0]}_null.pickle"
            )
            config["fname_prog"] = fname_prog

    # Save the input structure
    user_input = {
        "models": models,
        "fcbm_maps": fcbm_maps,
        "fname": fname0,
        "config": config,
        "optimconfigs": optimconfigs,
    }

    # Hyper (prior) parameters
    b = 1.0
    v = 0.5
    s = 0.01

    hyper = {"b": b, "v": v, "s": s}
    isnull = True

    config = cbm_hbi_config(config)
    inits, priors = cbm_hbi_init(
        flap=fcbm_maps, hyper=hyper, limInf=isnull, initialize_r=config["initialize"]
    )

    # Run HBI under null
    cbm0 = cbm_hbi_hbi(data, user_input, inits, priors)

    # Use cbm0 to compute protected exceedance probability
    alpha = cbm["math"]["qm"]["alpha"]
    L = cbm["math"]["bound"]["bound"]["L"]
    L0 = cbm0["math"]["bound"]["bound"]["L"]
    cbm["exceedance"] = cbm_hbi_exceedance(alpha=alpha, L=L, L0=L0, calc_pxp_bor=True)

    # Update cbm
    cbm["output"]["protected_exceedance_prob"] = cbm["exceedance"]["pxp"]
    cbm["output"]["bor"] = cbm["exceedance"]["bor"]
    cbm.setdefault("profile", {})["null_prior_fallbacks"] = (
        cbm0.get("profile", {}).get("prior_fallbacks", [])
    )
    if inputisfile:
        with open(fname, "wb") as f:
            pickle.dump(cbm, f)

    # return cbm, cbm0
    return cbm


def cbm_hbi_ttest(cbm, k, m, d=None):
    """
    Uses the hierarchical errorbars computed by cbm_hbi to make an inference
    about a parameter at the population level.

    Parameters
    ----------
    cbm : object or str
        The fitted cbm object or filepath to a serialized cbm object fitted by
        `cbm_hbi`
    k : int
        Index of the model of interest in the cbm file.
    m : float
        The null hypothesis value. The test will compare against this value,
        i.e. this value indicates the null hypothesis.
    d : array-like, optional
        Indices of the parameters of interest.

    Returns
    -------
    p : float
        p-value of the test.
    stats : dict
        Dictionary containing:
        - t : float
            t-statistics
        - p : float
            p-value
        - df : int
            degrees of freedom

    Notes
    -----
    Adapted to Python by Michael Pereira in 2024, based on the original
    implementation in MATLAB by Payam Piray.
    """
    if isinstance(cbm, str):
        # Load the cbm object from a file if a string path is provided
        import pickle

        with open(cbm, "rb") as file:
            cbm = pickle.load(file)

    qmutau = cbm["math"]["qmutau"][k]
    a = np.array(qmutau["a"])
    e = np.array(qmutau["he"])
    nk = qmutau["nk"]
    Dk = len(a)

    if d is None:
        d = np.arange(Dk)
    else:
        d = np.asarray(d)

    a_sel = np.atleast_1d(a[d])
    e_sel = np.atleast_1d(e[d])
    m = np.asarray(m)

    if m.ndim == 0:
        m = np.full(a_sel.shape, m.item())
    else:
        m = np.ravel(m)

    if m.size != a_sel.size:
        raise ValueError(
            "The number of elements in m should match the dimension of the corresponding model"
        )

    t_stat = (a_sel - m) / e_sel
    p_val = 2 * t.cdf(-np.abs(t_stat), nk)

    if t_stat.size == 1:
        t_stat = t_stat.item()
        p_val = p_val.item()

    stats = {"tstat": t_stat, "pval": p_val, "df": nk}

    return p_val, stats


def calculate_r_k_stable(logrho, k):
    """
    Calculates the k-th row of the softmax probabilities for logrho columns
    using a numerically stable method.

    Equivalent to calculating:
    r[k, :] = 1.0 / np.sum(np.exp(logrho - logrho[k, np.newaxis]), axis=0)
    but avoids overflow/underflow issues with standard float precision.

    Parameters
    ----------
    logrho : np.ndarray
        2D array (K x M) of log values.
    k : int
        The index of the row to calculate (0 <= k < K).

    Returns
    -------
    np.ndarray
        1D array (M,) corresponding to the stable calculation of r[k, :].
    """

    # Ensure input is a NumPy array with standard float type (e.g., float64)
    logrho = np.asarray(logrho, dtype=np.float64)

    if logrho.ndim != 2:
        raise ValueError("logrho must be a 2D array.")

    K, N = logrho.shape

    if not 0 <= k < K:
        raise IndexError(f"k={k} is out of bounds for axis 0 with size {K}")

    # 1. Find the maximum log-value in each column
    # keepdims=True ensures the result has shape (1, N) for broadcasting
    max_logrho_per_col = np.max(logrho, axis=0, keepdims=True)

    # 2. Subtract the maximum from all log-values (ensures all values <= 0)
    # This uses broadcasting: (K, N) - (1, N) = (K, N)
    logrho_shifted = logrho - max_logrho_per_col

    # 3. Exponentiate the shifted values. This is now numerically stable.
    # Values will be between exp(-large_number) -> 0 and exp(0) -> 1.
    exp_shifted = np.exp(logrho_shifted)

    # 4. Sum the exponentiated values down each column to get the stable denominator sum
    # This sum corresponds to sum_i(exp(L_i - C_j)) for each column j
    sum_exp_shifted_per_col = np.sum(exp_shifted, axis=0)  # Shape (N,)

    # 5. Calculate the stable probability for row k
    # We need exp(L_k - C_j) / sum_i(exp(L_i - C_j))
    # The numerator exp(L_k - C_j) is simply the k-th row of exp_shifted
    r_k_stable = exp_shifted[k, :] / sum_exp_shifted_per_col

    # Optional: Handle cases where sum_exp_shifted_per_col might be zero
    # This typically only happens if all logrho values in a column are -inf.
    # You might replace NaN results if necessary, e.g., with 0 or 1/K.
    # For example:
    # den_safe = np.where(sum_exp_shifted_per_col == 0, 1.0, sum_exp_shifted_per_col)
    # r_k_stable = exp_shifted[k, :] / den_safe
    # Or handle NaNs after division:
    # r_k_stable = np.nan_to_num(r_k_stable, nan=0.0) # Replace NaN with 0

    return r_k_stable
