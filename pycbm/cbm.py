import datetime
import pickle
import time
from functools import partial

import numpy as np
from tqdm import tqdm
import ray

from .optim import cbm_optim

from .config import cbm_optim_config
from .utils import cbm_check_input


import numba


def _spd_failure_message(name, matrix, symmetry_tol=1e-8, min_eig=None):
    arr = np.asarray(matrix, dtype=float)
    finite = np.all(np.isfinite(arr))
    symmetric = (
        finite
        and arr.ndim == 2
        and arr.shape[0] == arr.shape[1]
        and np.allclose(arr, arr.T, atol=symmetry_tol, rtol=symmetry_tol)
    )
    diag = np.diag(arr) if arr.ndim == 2 and arr.shape[0] == arr.shape[1] else np.array([])
    diag_min = float(np.min(diag)) if diag.size else float("nan")
    diag_max = float(np.max(diag)) if diag.size else float("nan")
    eig_text = f", smallest_eig={min_eig:.3e}" if min_eig is not None else ""
    return (
        f"{name} must be a finite symmetric positive-definite matrix; "
        f"shape={arr.shape}, finite={finite}, symmetric={symmetric}, "
        f"diag_min={diag_min:.3e}, diag_max={diag_max:.3e}{eig_text}"
    )


def _prepare_spd_matrix(
    matrix, name, repair=False, symmetry_tol=1e-8, near_spd_tol=1e-8, jitter_eps=1e-8
):
    """Validate a matrix as SPD and optionally repair finite near-SPD matrices."""
    arr = np.asarray(matrix, dtype=float)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise ValueError(_spd_failure_message(name, arr, symmetry_tol=symmetry_tol))
    if not np.all(np.isfinite(arr)):
        raise ValueError(_spd_failure_message(name, arr, symmetry_tol=symmetry_tol))
    if not np.allclose(arr, arr.T, atol=symmetry_tol, rtol=symmetry_tol):
        raise ValueError(_spd_failure_message(name, arr, symmetry_tol=symmetry_tol))

    arr = 0.5 * (arr + arr.T)
    try:
        upper_chol = np.linalg.cholesky(arr).T
        return arr, upper_chol, 0.0
    except np.linalg.LinAlgError as exc:
        min_eig = float(np.min(np.linalg.eigvalsh(arr)))
        if repair and min_eig > -near_spd_tol:
            jitter = max(-min_eig, 0.0) + jitter_eps
            arr = arr + jitter * np.eye(arr.shape[0])
            upper_chol = np.linalg.cholesky(arr).T
            return arr, upper_chol, jitter
        raise np.linalg.LinAlgError(
            _spd_failure_message(name, arr, symmetry_tol=symmetry_tol, min_eig=min_eig)
        ) from exc


def _logdet_from_upper_cholesky(upper_chol):
    return 2 * np.sum(np.log(np.diag(upper_chol)))


def cholesky(T, matrix_name="matrix", repair=False):
    """Return the upper triangle matrix of a Cholesky decomposition."""
    _, upper_chol, _ = _prepare_spd_matrix(T, matrix_name, repair=repair)
    return upper_chol


# @numba.jit(nopython=True)
def cbm_loggaussian(
    theta, model, prior, data, Gconf="off", Hconf="off", numba_optims=True
):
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
    # TODO: make these flags more pythonic, i.e. True or False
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
    # TODO: decide on whether or not it is worth it to use numba here
    # and remove this dummy if clause
    prior_precision, prior_precision_chol, _ = _prepare_spd_matrix(
        prior["precision"], "prior precision", repair=False
    )
    if numba_optims:
        # breakpoint()
        prior_logp, prior_dlogp, prior_ddlogp = prior_logp_grad_hessian(
            theta, prior["mean"], prior_precision
        )
    else:
        d = len(theta)
        mu = prior["mean"]
        T = prior_precision
        logdetT = _logdet_from_upper_cholesky(prior_precision_chol)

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
    if mode == 2 or mode == 3:
        if np.isnan(G).any():
            raise ValueError(
                "Model returned NaN gradient but gradient configuration is 'on'."
            )
        G += prior_dlogp.reshape(-1)  # ensure G is a 1D array
    if mode == 3:
        if np.isnan(H).any():
            raise ValueError(
                "Model returned NaN Hessian but Hessian configuration is 'on'."
            )
        H += prior_ddlogp

    return F, G, H


@numba.njit
def prior_logp_grad_hessian(theta, prior_mean, prior_precision):
    d = len(theta)
    # mu = prior["mean"]
    # T = prior["precision"]
    mu = prior_mean
    T = prior_precision
    # we transpose the result of np.linalg.cholesky to obtain the upper triangular matrix
    logdetT = 2 * np.sum(np.log(np.diag(np.linalg.cholesky(T).T)))

    theta = theta.reshape(-1, 1)  # Ensure theta is a column vector
    mu = mu.reshape(-1, 1)  # Ensure mu is a column vector

    prior_logp = (
        -d / 2 * np.log(2 * np.pi)
        + 0.5 * logdetT
        - 0.5 * np.dot((theta - mu).T, np.dot(T, (theta - mu)))
    )
    prior_dlogp = -np.dot(T, (theta - mu))
    prior_ddlogp = -T

    return prior_logp, prior_dlogp, prior_ddlogp


def cbm_quad_lap(data, model, prior, config, fid, mode):
    """
    Quadratic approximation using Laplace approximation.
    """
    if mode == "LAP":
        loglik, m, A, G, flag, kopt = quad_map(data, model, prior, config, fid)
    else:
        raise ValueError(f"mode {mode} is not recognized!")
    return loglik, m, A, G, flag, kopt


cbm_quad_lap_ray = ray.remote(cbm_quad_lap)


def quad_map(data, model, prior, config, fid):
    pconfig = config.copy()
    prior_precision, _, _ = _prepare_spd_matrix(
        prior["precision"], "prior precision", repair=False
    )
    pconfig["chance_v"] = np.linalg.inv(prior_precision)
    numinit = pconfig["numinit"]
    init0 = pconfig["inits"]
    rng = pconfig["range"]

    Gconf = pconfig["gradient"]
    Hconf = pconfig["hessian"]

    # init = np.vstack([prior["mean"].reshape(-1, 1), init0]).flatten()

    # if init0 is an empty list we don't need to vstack
    if len(init0) > 0:
        init = np.array([prior["mean"], init0])
    else:
        init = prior["mean"].reshape(1, -1)

    grad = False  # For most configurations we don't use the gradient
    # if we do need it we override its value below
    hess = None  # For most configurations we don't use the Hessian
    # if we do need it we override its value below

    # First we get the right hfunc: jax/nojax/with gradient
    if pconfig["jax_fun_mode"] == "nojit":
        from pycbm.jax.cbm_jax import neglogloggaussian_jax

        def hfunc(theta):
            return neglogloggaussian_jax(theta, model, prior, data, Gconf, Hconf)

    elif pconfig["jax_fun_mode"] == "jit":
        from pycbm.jax.cbm_jax import neglogloggaussian_jaxjit

        hfunc = partial(
            neglogloggaussian_jaxjit,
            model=model,
            prior=prior,
            data=data,
            Gconf=Gconf,
            Hconf=Hconf,
        )

    elif (
        pconfig["jax_fun_mode"] == "fun_and_jac"
        or pconfig["jax_fun_mode"] == "fun_jac_and_hess"
    ):
        from pycbm.jax.cbm_jax import (
            neglogloggaussian_jaxjitjac,
        )

        hfunc = partial(
            neglogloggaussian_jaxjitjac,
            model=model,
            prior=prior,
            data=data,
            Gconf=Gconf,
            Hconf=Hconf,
        )

        if pconfig["interface"] == "jaxopt":
            func, grad = hfunc(np.zeros_like(prior["mean"]))
            func.block_until_ready()
            grad.block_until_ready()

        grad = True

    else:
        # Not using JAX
        def hfunc(theta):
            return neglogloggaussian(
                theta,
                model,
                prior,
                data,
                Gconf,
                Hconf,
                numba_optims=config["numba_optims"],
            )[0]  # noqa: E731

    # Then we check if we need to separately jax the gradient
    if pconfig["jax_jac_mode"] == "jit":
        from pycbm.jax.cbm_jax import neglogloggaussian_jax_jacjit

        grad = partial(
            neglogloggaussian_jax_jacjit,
            model=model,
            prior=prior,
            data=data,
            Gconf=Gconf,
            Hconf=Hconf,
        )

    elif pconfig["jax_jac_mode"] == "nojit":
        from pycbm.jax.cbm_jax import neglogloggaussian_jax_jac

        grad = partial(
            neglogloggaussian_jax_jac,
            model=model,
            prior=prior,
            data=data,
            Gconf=Gconf,
            Hconf=Hconf,
        )

    # Then we check if we need to separately jax the hessian
    if pconfig["jax_hess_mode"] == "jit":
        from pycbm.jax.cbm_jax import neglogloggaussian_jax_hessjit

        hess = partial(
            neglogloggaussian_jax_hessjit,
            model=model,
            prior=prior,
            data=data,
            Gconf=Gconf,
            Hconf=Hconf,
        )

    elif pconfig["jax_hess_mode"] == "nojit":
        from pycbm.jax.cbm_jax import neglogloggaussian_jax_hess

        hess = partial(
            neglogloggaussian_jax_hess,
            model=model,
            prior=prior,
            data=data,
            Gconf=Gconf,
            Hconf=Hconf,
        )

    elif pconfig["jax_fun_mode"] == "fun_jac_and_hess":
        from pycbm.jax.cbm_jax import neglogloggaussian_jax_jithess_from_jac

        hess = partial(
            neglogloggaussian_jax_jithess_from_jac,
            model=model,
            prior=prior,
            data=data,
            Gconf=Gconf,
            Hconf=Hconf,
        )

    tx, negloglik, H, G, flag, kopt, _, _ = cbm_optim(
        h=hfunc,
        optconfig=pconfig,
        rng=rng,
        grad=grad,
        hess=hess,
        numrep=numinit,
        init0=init,
        fid=fid,
    )

    if flag == 0:
        d = len(prior["mean"])
        # TODO: check whether tx and G shouldn't be of sizes 1,d and d,1 respectively
        tx = np.nan * np.ones(d)
        H = np.nan * np.ones((d, d))
        G = np.nan * np.ones(d)

    loglik = -negloglik
    x = tx
    A = H
    G = G

    return loglik, x, A, G, flag, kopt


def neglogloggaussian(theta, model, prior, data, Gconf, Hconf, numba_optims=True):
    F, G, H = cbm_loggaussian(theta, model, prior, data, Gconf, Hconf, numba_optims)
    F = -F
    G = -G
    H = -H
    return F, G, H


def cbm_lap(data, model, prior, fname="", pconfig=None):
    """
    Compute the Laplace quadratic approximation of model evidence and parameter
    estimates.

    Parameters
    ----------
    data : list
        list with data inputs of length N where N is the number of samples /
        subjects
    model : function
        a function that takes an element of 'data' and outputs the model
        log-likelihood given some parameters. The model function should be
        written such that it takes as first argument a numpy array with
        parameter values and subject data as second argument
    prior : dictionary
        a dictionary with two keys: 'mean' and 'variance', as parameters to the
        gaussian prior.
        prior['mean'] should be one dimensional numpy array of length d, where
        d is the number of parameters
        prior['variance'] should be a scalar, a one dimensional numpy array of
        length d or a (d,d) dimensional numpy array indicating variance of the
        prior. If it is scalar, prior variance is diagonal with
        prior['variance'] as diagonal elements. If it is a vector, prior
        variance is diag(PRIOR.variance).
    fname: string, optional
        pickle filename for saving the output (leave it empty for not saving)
    pconfig: dictionary, optional
        a dictionary for configuration (optional). See docstrings of
        cbm_optim_config for more info.

    Returns
    -------
    dictionary
        contains results with the following keys:
        ["output"] is output field.
            ["output"]["parameters"] is N-by-d numpy arrary containing fitted
                parameter values
            ["output"]["log_evidence"] is N-by-1 vector containing (Laplace
                approximation) of log-model evidence for each subject
        ["input"] contains inputs to cbm_lap
        ["profile"] contains info about optimization
        ["math"] contains all relevant variables


    Implemented by Michael Pereira in 2024 based on the MATLAB version by
    Payam Piray.

    """
    if isinstance(data, (list, tuple)):
        pass
    else:
        data = [data]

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
        print(
            f"Number of initializations: {numinit + 1}\n"
        )  # The prior mean is used as an additional init so we add 1 to numinit
        print("-" * 70)

    # Test the model (assuming cbm_check_input is a function you will define)
    ok = cbm_check_input(mu.T, model, data, fname)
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

    if pconfig["parallel"]:
        parallel_objs = [
            cbm_lap_loop.remote(data=data[n], model=model, prior=prior, pconfig=pconfig)
            for n in range(N)
        ]
        parallel_res = ray.get(parallel_objs)
        failed = []
        flags = []
        theta = []
        loglik = []
        A = []
        Ainvdiag = []
        G = []
        logdetA = []
        lme = []

        for res in parallel_res:
            (
                failed_n,
                flag_n,
                theta_n,
                loglik_n,
                A_n,
                Ainvdiag_n,
                G_n,
                logdetAn,
                lme_n,
            ) = res
            failed.append(failed_n)
            flags.append(flag_n)
            theta.append(theta_n)
            loglik.append(loglik_n)
            A.append(A_n)
            Ainvdiag.append(Ainvdiag_n)
            G.append(G_n)
            logdetA.append(logdetAn)
            lme.append(lme_n)

        if any(failed):
            return None, 0

    else:
        for n in tqdm(range(N)):
            if verbose:
                with open(logfile, "a") as fid:
                    print(f"Subject: {n + 1:02d}", file=fid)

            dat = data[n]
            loglik_n, theta_n, A_n, G_n, flag_n, _ = cbm_quad_lap(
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
                    loglik_n, _, _ = cbm_loggaussian(
                        theta_n.T,
                        model,
                        prior,
                        dat,
                        numba_optims=pconfig["numba_optims"],
                    )
                    A_n = prior["precision"].copy()
                    G_n = np.nan * np.ones(d)  # Create a 1xd array of NaNs
                else:
                    cbm = None
                    with open(logfile, "a") as fid:
                        print(f"No minimum found for subject {n:02d}", file=fid)
                    success = False
                    return (cbm, success)

            matrix_name = f"subject precision/Hessian for subject {n:02d}"
            A_n, chol_A_n, jitter = _prepare_spd_matrix(
                A_n, matrix_name, repair=True
            )
            if jitter > 0 and verbose:
                with open(logfile, "a") as fid:
                    print(
                        f"Applied diagonal jitter {jitter:.3e} to {matrix_name}",
                        file=fid,
                    )

            # Update result collections
            flags.append(flag_n)
            theta.append(theta_n)
            loglik.append(loglik_n)
            A.append(A_n)
            # Ainvdiag.append(np.diag(A_n ** (-1)))
            Ainvdiag.append(np.diag(np.linalg.inv(A_n)))
            G.append(G_n.T)
            logdetAn = _logdet_from_upper_cholesky(chol_A_n)
            logdetA.append(logdetAn)

            lme.append(loglik_n + 0.5 * d * np.log(2 * np.pi) - 0.5 * logdetAn)

            # Further calculations as in MATLAB code, adapted to Python

    telapsed = time.time() - start_timer
    if pconfig["save_data"]:
        sdata = data
    else:
        sdata = []

    cbm = {
        "method": "cbm_lap",
        "input": {
            "data": sdata,
            # "model": model.__name__,
            "model": getattr(model, "__name__", None),
            "prior": prior,
            "config": pconfig,
            "fname": fname,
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


@ray.remote
def cbm_lap_loop(data, model, prior, pconfig):
    verbose = pconfig["verbose"]

    mu = prior["mean"]
    d = len(mu)

    ## loop starts here
    # TODO: implement verbose for parallel loop
    # if verbose:
    #     with open(logfile, "a") as fid:
    #         print(f"Subject: {n+1:02d}", file=fid)

    loglik_n, theta_n, A_n, G_n, flag_n, _ = cbm_quad_lap(
        data, model, prior, pconfig, None, "LAP"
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
                # if verbose:
                # FIXME: pass the right log file name
                # with open(logfile, "a") as fid:
                #     print(
                #         f"\nbad subject {n:02d} ... use liberal tolgrad {tolgrad:.4f}\n",
                #         file=fid,
                #     )
                ptconfig = pconfig.copy()
                ptconfig["tolgrad"] = tolgrad
                loglik_n, theta_n, A_n, G_n, flag_n, _ = cbm_quad_lap(
                    data, model, prior, ptconfig, 0, "LAP"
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
        # # FIXME: pass the right log file name
        # if verbose:
        #     with open(logfile, "a") as fid:
        #         print(f"No minimum found for subject {n:02d}", file=fid)

        if pconfig["prior_for_bads"]:
            # # FIXME: pass the right log file name
            # if verbose:
            #     with open(logfile, "a") as fid:
            #         print(
            #             "No minimum found, use prior values as individual parameters",
            #             file=fid,
            #         )
            theta_n = mu
            loglik_n, _, _ = cbm_loggaussian(
                theta_n.T, model, prior, data, numba_optims=pconfig["numba_optims"]
            )
            A_n = prior["precision"].copy()
            G_n = np.nan * np.ones((1, d))  # Create a 1xd array of NaNs
        else:
            failed = True
            return failed, 8 * [None]

    matrix_name = "subject precision/Hessian"
    A_n, chol_A_n, _ = _prepare_spd_matrix(A_n, matrix_name, repair=True)

    # Update result collections
    # Ainvdiag = np.diag(A_n ** (-1))
    Ainvdiag = np.diag(np.linalg.inv(A_n))
    logdetAn = _logdet_from_upper_cholesky(chol_A_n)
    lme = loglik_n + 0.5 * d * np.log(2 * np.pi) - 0.5 * logdetAn
    failed = False
    return failed, flag_n, theta_n, loglik_n, A_n, Ainvdiag, G_n.T, logdetAn, lme


# TODO: complete or remove this function
@ray.remote
def cbm_loop_quad_lap(data, models, priors, allconfigs, fid, mode="LAP"):
    verbose = pconfig["verbose"]

    mu = prior["mean"]
    d = len(mu)

    ## loop starts here
    # TODO: implement verbose for parallel loop
    # if verbose:
    #     with open(logfile, "a") as fid:
    #         print(f"Subject: {n+1:02d}", file=fid)

    dat = data[n]
    loglik_n, theta_n, A_n, G_n, flag_n, _ = cbm_quad_lap(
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
                # if verbose:
                # FIXME: pass the right log file name
                # with open(logfile, "a") as fid:
                #     print(
                #         f"\nbad subject {n:02d} ... use liberal tolgrad {tolgrad:.4f}\n",
                #         file=fid,
                #     )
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
    pass


def cbm_lap_aggregate(fname_subjs, fname_agg=None):
    if fname_agg is None:
        save_agg = False
    else:
        save_agg = True

    N = len(fname_subjs)

    data = [None] * N
    flags = np.full(N, np.nan)
    telapsed = np.full(N, np.nan)
    loglik = np.full(N, np.nan)
    theta = [None] * N
    A = [None] * N
    lme = np.full(N, np.nan)
    Ainvdiag = [None] * N
    logdetA = np.full(N, np.nan)
    gradient = []

    for n in range(N):
        with open(fname_subjs[n], "rb") as f:
            cbm = pickle.load(f)

        # input field
        if len(cbm["input"]["data"]) > 0:
            data[n] = cbm["input"]["data"]
        if n == 0:
            model = cbm["input"]["model"]
            prior = cbm["input"]["prior"]
            config = cbm["input"]["config"]
            fname = None

        # profile field
        # we use [] around flags[n] to unpack the single item list in
        # cbm["profile"]["optim"]["flag"]
        [flags[n]] = cbm["profile"]["optim"]["flag"]
        gradient.append(cbm["profile"]["optim"]["gradient"])
        telapsed[n] = cbm["profile"]["optim"]["telapsed"]
        if n == 0:
            numinit = cbm["profile"]["optim"]["numinit"]
            range_ = cbm["profile"]["optim"]["range"]

        # math field
        # use [x] = a to unpack single list a to x
        [loglik[n]] = cbm["math"]["loglik"]
        [theta[n]] = cbm["math"]["theta"]
        [A[n]] = cbm["math"]["A"]
        [lme[n]] = cbm["math"]["lme"]
        [Ainvdiag[n]] = cbm["math"]["Ainvdiag"]
        [logdetA[n]] = cbm["math"]["logdetA"]

        # output field
        lme[n] = cbm["output"]["log_evidence"]

    # Create structured output
    input_struct = {
        "data": data,
        "model": model,
        "prior": prior,
        "config": config,
        "fname": fname,
    }

    math_struct = {
        "loglik": loglik,
        "theta": theta,
        "A": A,
        "lme": lme,
        "Ainvdiag": Ainvdiag,
        "logdetA": logdetA,
    }

    optim_struct = {
        "numinit": numinit,
        "range": range_,
        "telapsed": telapsed,
        "flag": flags,
        "gradient": np.array(gradient),
    }

    profile_struct = {
        "datetime": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "filename": "cbm_lap_aggregate",
        "optim": optim_struct,
    }

    output_struct = {
        "parameters": np.array([theta_i for theta_i in theta if theta_i is not None]).T,
        "loglik": loglik,
        "log_evidence": lme,
    }

    cbm = {
        "method": "cbm_lap_aggregate",
        "input": input_struct,
        "profile": profile_struct,
        "math": math_struct,
        "output": output_struct,
    }

    # Save aggregated cbm if filename is provided
    if save_agg:
        with open(fname_agg, "wb") as f:
            pickle.dump(cbm, f)

    print(f"Aggregation is done over {N} subjects :]")
    return cbm
