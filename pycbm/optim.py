from collections import Counter

import numpy as np
import scipy.optimize as sciopt
import ray
from dataclasses import dataclass

from numdifftools.core import Hessian, Jacobian, Gradient
import optimagic as om
from pdfo import pdfo

from .utils import logging


def _extract_derivative(result):
    if isinstance(result, dict):
        return result["derivative"]
    return result.derivative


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
    # om_res: None | om.optimization.optimize_result.OptimizeResult = None


def optim_scipy(h, init, optconfig, grad=False, hess=None, callback=None):
    algorithm = optconfig["algorithm"].lower()
    options = {
        "maxiter": optconfig["maxiter"],
        # "eps": 1.4901161193847656e-08,
        # "finite_diff_rel_step": np.sqrt(1.4901161193847656e-08),
    }
    if (
        algorithm not in ("trust-ncg", "trust-exact", "trust-krylov")
        and optconfig.get("eps") is not None
    ):
        options["eps"] = optconfig["eps"]
    if optconfig["disp"]:
        options["disp"] = True
    if algorithm == "l-bfgs-b":
        # L-BFGS-B doesn't support Hessian
        hess = None
        if optconfig.get("ftol") is not None:
            options["ftol"] = optconfig["ftol"]
    if (
        algorithm in ("bfgs", "l-bfgs-b", "trust-ncg", "trust-exact", "trust-krylov")
        and optconfig.get("gtol") is not None
    ):
        options["gtol"] = optconfig["gtol"]

    res = sciopt.minimize(
        fun=h,
        x0=init,
        jac=grad,
        tol=optconfig["tol"],
        hess=hess,
        options=options,
        method=optconfig["algorithm"],
        callback=callback,
    )

    return res


def optim_jaxopt(h, init, optconfig, grad=False, hess=None, callback=None):
    # TODO: cover all uses of jax in an initial import at the top of the function
    # importing pycbm.jax will setup x64 to enabled
    import pycbm.jax
    import jaxopt

    jax, jnp = pycbm.jax._lazy_import_jax()

    # options = {
    #     "disp": False,
    #     "gtol": 1e-6,
    #     # "xrtol": 1e-6,
    #     "maxiter": 400,
    #     # "eps": 1.4901161193847656e-08,
    #     # "finite_diff_rel_step": np.sqrt(1.4901161193847656e-08),
    # }
    options = {
        "disp": optconfig["disp"],
        # "gtol": 1e-6,
        # "xrtol": 1e-6,
        # "maxiter": optconfig["maxiter"],
        "eps": optconfig["eps"],
        # "eps": 1.4901161193847656e-08,
        # "finite_diff_rel_step": np.sqrt(1.4901161193847656e-08),
    }
    if grad is True:
        value_and_grad = True
    else:
        value_and_grad = False

    effective_tol = optconfig["tol"]
    if optconfig["algorithm"] == "LBFGS":
        solver = jaxopt.LBFGS(
            fun=h,
            tol=effective_tol,
            maxiter=optconfig["maxiter"],
            # linesearch="backtracking",
            # jit=False,
            # verbose=False,
            # implicit_diff=optconfig["implicit"],
            value_and_grad=True,
            jit=optconfig["jaxopt_jit"],
        )

    elif optconfig["algorithm"].lower() == "bfgs":
        gtol = optconfig.get("gtol")
        if gtol is not None:
            effective_tol = gtol
        elif optconfig.get("tol") is not None:
            effective_tol = optconfig["tol"]
        else:
            effective_tol = 1e-6
        solver = jaxopt.BFGS(
            fun=h,
            tol=effective_tol,
            maxiter=optconfig.get("maxiter", 200),
            # linesearch="backtracking",
            # jit=False,
            implicit_diff=optconfig.get("implicit", False),
            verbose=False,
            jit=optconfig.get("jaxopt_jit", True),
        )

    elif optconfig["algorithm"] == "ScipyBFGS":
        solver = jaxopt.ScipyMinimize(
            fun=h,
            method="BFGS",
            tol=options["tol"],
            # maxiter=options["maxiter"],
            options=options,
            jit=optconfig["jaxopt_jit"],
            # linesearch="backtracking",
            # implicit_diff=True,
            # implicit_diff=optconfig["implicit"],
            # jit=False,
        )

    elif optconfig["algorithm"] == "ScipyLBFGSB":
        solver = jaxopt.ScipyMinimize(
            fun=h,
            method="L-BFGS-B",
            tol=optconfig["tol"],
            maxiter=optconfig["maxiter"],
            value_and_grad=value_and_grad,
            jit=optconfig["jaxopt_jit"],
            options=options,
            # linesearch="backtracking",
            # implicit_diff=True,
            # implicit_diff=optconfig["implicit"],
            # jit=False,
        )

    # TODO: check whether it is better to use jnp.array(init) or simply init / np.array(init)
    params, state = solver.run(jnp.array(init))

    # breakpoint()
    res = OptimResults()
    res.x = np.array(params)

    if optconfig["algorithm"] in ["ScipyBFGS", "ScipyLBFGSB"]:
        res.success = state.success
        res.status = state.status

        if optconfig["algorithm"] == "ScipyBFGS":
            res.jac = np.array(jax.grad(h)(params))
            res.H = np.array(jax.hessian(h)(params))
            res.fun = float(state.fun_val)
            res.njev = int(state.num_jac_eval)

        elif optconfig["algorithm"] == "ScipyLBFGSB":
            if grad is True:
                res.jac = np.array(h(res.x)[1])
            else:
                res.jac = np.array(jax.grad(h)(res.x))
            # NOTE: We are not computing the Hessian here because it will be computed outside of this function
            # in cbm_optim
            # res.H = np.array(jax.hessian(h)(params))
            res.fun = float(state.fun_val)
            res.njev = int(state.num_jac_eval)

            if callable(hess):
                res.H = hess(params)
            elif grad is True:

                def jac(x):
                    return h(x)[1]

                res.H = np.array(jax.jacobian(jac)(params))
            else:
                res.H = np.nan
    else:
        if effective_tol is not None:
            if jnp.isfinite(effective_tol):
                res.success = bool(
                    jnp.isfinite(state.error) and state.error <= effective_tol
                )
        else:
            # WARNING: we label success = True in cases where tol is None or -jnp.inf
            res.success = True
        res.fun = float(state.value)
        res.jac = np.array(state.grad)
        res.njev = int(state.num_grad_eval)
        if callable(hess):
            res.H = hess(params)
        elif grad is True:

            def jac(x):
                return h(x)[1]

            res.H = np.array(jax.jacobian(jac)(params))
        else:
            res.H = np.nan
        # try:
        # res.H = np.array(state.H)
        # except AttributeError:
        # res.H = np.array(jax.hessian(h)(params))

    res.nfev = int(state.num_fun_eval)
    res.nit = int(state.iter_num)

    # breakpoint()
    return res


def optim_jax(h, init, optconfig):
    import pycbm.jax

    jax, jnp = pycbm.jax._lazy_import_jax()
    from jax.scipy import optimize

    options = {
        "maxiter": optconfig["maxiter"],
        # "eps": optconfig["eps"],
        # "finite_diff_rel_step": np.sqrt(1.4901161193847656e-08),
    }

    res = optimize.minimize(
        fun=h,
        x0=init,
        method="BFGS",
        tol=optconfig["tol"],
        options=options,
    )

    return res


def optim_optimagic(h, init, optconfig, grad=False):
    if callable(grad) or grad is True:
        numdiff_options_dict = {}

    else:
        grad = None
        numdiff_options_dict = {"method": "central"}

    if (
        optconfig["algorithm"].upper() == "BFGS"
        or optconfig["algorithm"].upper() == "LBFGSB"
        or optconfig["algorithm"].upper() == "L-BFGS-B"
    ):
        if optconfig["algorithm"].upper() == "BFGS":
            optimagic_algorithm = "scipy_bfgs"
        elif (
            optconfig["algorithm"].upper() == "LBFGSB"
            or optconfig["algorithm"].upper() == "L-BFGS-B"
        ):
            optimagic_algorithm = "scipy_lbfgsb"

        algo_options_dict = {
            "stopping.maxiter": optconfig["maxiter"],
        }

        if optconfig["tol"]:
            algo_options_dict["convergence.gtol_abs"] = optconfig["tol"]

    else:
        if optconfig["algorithm"].upper() == "NLOPT_LBFGSB":
            optimagic_algorithm = "nlopt_lbfgsb"

        elif optconfig["algorithm"].upper() == "FIDES":
            optimagic_algorithm = "fides"

        algo_options_dict = {}

    # TODO: fix this for when we have fun_and_jac
    optimagic_res = om.minimize(
        fun=h,
        params=init,
        algorithm=optimagic_algorithm,
        jac=grad,
        numdiff_options=numdiff_options_dict,
        algo_options=algo_options_dict,
    )

    res = OptimResults()
    if isinstance(
        optimagic_res.jac, np.ndarray
    ):  # fides returns the jacobian but BFGS algos don't pass along the hess estimate in optimagic
        res.jac = optimagic_res.jac
    else:
        res.jac = Gradient(h)(optimagic_res.x)

    if optconfig["explicit_hess"] == "optimagic":
        try:
            sd_result = om.second_derivative(
                func=h, params=optimagic_res.x, f0=optimagic_res.fun
            )
            res.H = _extract_derivative(sd_result)
        except Exception:
            res.H = np.nan
    elif optconfig["explicit_hess"] == "numdifftools":
        res.H = Hessian(h)(optimagic_res.x)
    else:
        if isinstance(optimagic_res.hess, np.ndarray):  # fides returns the Hessian
            res.H = optimagic_res.hess

    res.x = optimagic_res.params
    res.fun = optimagic_res.fun
    res.njev = optimagic_res.n_jac_evals
    res.nfev = optimagic_res.nfev
    res.nit = optimagic_res.nit
    res.success = optimagic_res.success

    # TODO: introduce this feature properly
    if False:
        fig = om.criterion_plot(optimagic_res)
        fig.show(renderer="browser")
    return res


def optim_pybads(h, init, rng, optconfig):
    import pybads

    lb = np.full_like(init, -np.inf)
    ub = np.full_like(init, np.inf)
    # plb = np.full_like(init, -5.0)
    # pub = np.full_like(init, 5.0)
    plb = rng[0, :]
    pub = rng[1, :]

    disp_mapping_scipy_pybads = {
        True: "on",
        False: "off",
    }

    options_dict = {
        "display": disp_mapping_scipy_pybads[optconfig["disp"]],
        "uncertainty_handling": False,
        # "search_optimize": True,
        "tol_fun": 0.001 * optconfig["tolgrad"],
        "tol_mesh": 1e-8,
    }

    bads = pybads.BADS(
        fun=h,
        x0=init,
        lower_bounds=lb,
        upper_bounds=ub,
        plausible_lower_bounds=plb,
        plausible_upper_bounds=pub,
        options=options_dict,
    )

    bads_res = bads.optimize()

    if optconfig["explicit_hess"] == "numdifftools":
        hess = (Hessian(h)(bads_res["x"]),)
    elif optconfig["explicit_hess"] == "optimagic":
        hess = om.second_derivative(
            func=h,
            params=bads_res["x"],
            f0=bads_res["fval"],
        ).derivative

    res = OptimResults(
        x=bads_res["x"],
        jac=Gradient(h)(bads_res["x"]),
        H=hess,
        fun=bads_res["fval"],
        nit=bads_res["iterations"],
        success=bads_res["success"],
    )
    return res


def optim_pdfo(h, init, optconfig=None, callback=None):
    # options = {
    #     "disp": optconfig["disp"],
    #     "maxiter": optconfig["maxiter"],
    #     "eps": optconfig["eps"],
    #     # "eps": 1.4901161193847656e-08,
    #     # "finite_diff_rel_step": np.sqrt(1.4901161193847656e-08),
    # }

    res = pdfo(
        fun=h,
        x0=init,
        # jac=grad,
        # tol=optconfig["tol"],
        # hess=hess,
        # options=options,
        # method=optconfig["algorithm"],
        # callback=callback,
    )

    res.jac = Gradient(h)(res.x)
    return res


def cbm_optim(h, optconfig, rng, grad=False, hess=None, numrep=1, init0=[], fid=None):
    # Warm up the optimization function with a dummy input to ensure compilation is
    # ready before optimization starts and avoid errors inside optim_jaxopt
    # if optconfig["inferface"] == "jaxopt":
    #     _ = h(np.zeros_like(init0)).block_until_ready()

    if optconfig["parallel_inits"]:
        optim_func = cbm_optim_parallel_inits
    else:
        optim_func = cbm_optim_single_process
    return optim_func(
        h=h,
        optconfig=optconfig,
        rng=rng,
        grad=grad,
        hess=hess,
        numrep=numrep,
        init0=init0,
        fid=fid,
    )


def _failure_reason(result):
    message = str(getattr(result, "message", "") or "").strip()
    return message or f"optimizer status {getattr(result, 'status', 'unknown')}"


def _log_optimization_attempts(failures, attempted, flag, verbose, fid):
    if failures:
        reasons = "; ".join(f"{count} × {reason}" for reason, count in failures.items())
        message = (
            f"The optimizer reported failure for {sum(failures.values())} of "
            f"{attempted} starts ({reasons})."
        )
        if flag == 1:
            message += " A different start passed the fit checks."
        logging(True, fid, message + "\n")

    if flag == 0:
        logging(verbose, fid, f"No eligible mode was found after {attempted} starts.\n")
    elif flag == 0.5:
        logging(
            verbose, fid, f"No mode met the gradient tolerance after {attempted} starts.\n"
        )


def cbm_optim_single_process(
    h, optconfig, rng, grad=False, hess=None, numrep=1, init0=[], fid=None
):
    """
    parameters:
    -----------
        h:  function
        grad: (boolean) whether h returns the the gradient of h as a second output, i.e., (h, grad(h))
        hess: (None or function) function yielding the Hessian of h
    """
    if "algorithm" not in optconfig:
        raise ValueError("Algorithm must be specified in optconfig")

    # Define the optimization options
    # TODO: reconfirm we don't want to set a specific gtol for the optimizer
    # options = {"disp": False, "gtol": optconfig["tolgrad"], "return_all": True}
    # options = {
    #     "disp": False,
    #     "gtol": 1e-6,
    #     # "xrtol": 1e-6,
    #     "maxiter": 400,
    #     # "eps": 1.4901161193847656e-08,
    #     # "finite_diff_rel_step": np.sqrt(1.4901161193847656e-08),
    # }

    if optconfig["objective_limit"]:

        def callback_fun(intermediate_result: sciopt.OptimizeResult):
            if intermediate_result.get("fun") <= optconfig["objective_limit"]:
                print("Objective limit reached!")
            return True

        callback = callback_fun
    else:
        callback = None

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
    failures = Counter()

    while (
        k < numrep
        or (k >= numrep and k < optconfig["numinit_med"] and flag == 0.5)
        or (k >= numrep and k < optconfig["numinit_up"] and flag == 0)
    ):
        k += 1
        if k <= len(init0):
            init = init0[k - 1, :]
        else:
            init = np.random.rand(*r.shape) * r + rng[0, :]

        if optconfig["interface"] == "scipy":
            if not grad:
                grad = optconfig[
                    "numerical_jac_method"
                ]  # TODO: make this a default for optconfig

            try:
                res = optim_scipy(
                    h=h,
                    init=init,
                    optconfig=optconfig,
                    grad=grad,  # TODO: change all jac variable names to grad
                    hess=hess,
                    callback=callback,
                )
            except ValueError as exc:
                # Some solvers raise when a trial point has invalid derivatives.
                failures[f"ValueError: {exc}"] += 1
                continue

        elif optconfig["interface"] == "jaxopt":
            if not grad:
                grad = optconfig["numerical_jac_method"]

            res = optim_jaxopt(
                h=h,
                init=init,
                optconfig=optconfig,
                grad=grad,
                hess=hess,
                callback=callback,
            )

        elif optconfig["interface"] == "jax":
            res = optim_jax(
                h=h,
                init=init,
                optconfig=optconfig,
            )

        elif optconfig["interface"] == "optimagic":
            if not grad:
                grad = optconfig["numerical_jac_method"]

            res = optim_optimagic(
                h=h,
                init=init,
                optconfig=optconfig,
                grad=grad,  # TODO: change all jac variable names to grad
            )
        elif optconfig["interface"] == "pybads":
            res = optim_pybads(
                h=h,
                init=init,
                rng=rng,
                optconfig=optconfig,
            )
        elif optconfig["interface"] == "pdfo":
            res = optim_pdfo(
                h=h,
                init=init,
                optconfig=optconfig,
            )

        if not res.success:
            # in case the optimizer didn't deem the optimization successful we skip it
            failures[_failure_reason(res)] += 1
            continue

        sumG = np.mean(np.abs(res.jac))
        if optconfig["interface"] == "jaxopt":
            sumG = float(sumG)

        if optconfig["explicit_hess"]:
            # in case it is requested to be explicitly computed
            # in case we haven't already gotten H_tmp by the optimizer wrapper function

            if optconfig["jax_fun_mode"] == "fun_and_jac" or callable(grad):
                # in case we have a function for the jacobian we just take the first derivative of the jacobian
                # instead of the second derivative of the function to save some computational effot

                if optconfig["jax_fun_mode"] == "fun_and_jac":
                    # if jax_fun_mode is "fun_and_jac" then function and jacobian are wrapped into one function and the jacboian needs
                    # to be unwrapped

                    def grad(x):
                        return h(x)[1]

                if optconfig["explicit_hess"] == "numdifftools":
                    H_tmp = Jacobian(grad)(res.x)
                elif optconfig["explicit_hess"] == "optimagic":
                    try:
                        H_tmp = om.first_derivative(
                            func=grad,
                            params=res.x,
                            f0=res.fun,
                        ).derivative
                    except Exception:
                        H_tmp = np.nan

            else:
                # if we don't have the jacobian then we have to compute the second derivative of the function
                if optconfig["explicit_hess"] == "numdifftools":
                    H_tmp = Hessian(h)(res.x)
                elif optconfig["explicit_hess"] == "optimagic":
                    try:
                        sd_result = om.second_derivative(
                            func=h,
                            params=res.x,
                            f0=res.fun,
                        )
                        H_tmp = _extract_derivative(sd_result)
                    except Exception:
                        H_tmp = np.nan

        # TODO: deduplicate the code between here and cbm_optim_shard
        elif callable(hess):
            H_tmp = hess(res.x)

        elif hasattr(res, "H"):
            # this is the case if explicit_hess is False, interface is 'optimagic' and algorithm 'fides'
            H_tmp = res.H

        elif hasattr(res, "hess_inv"):
            # Otherwise we have it from the optimizer. BFGS/L-BFGS-B returns the inverse of the Hessian so we need to invert it
            if optconfig["algorithm"].lower() == "l-bfgs-b":
                # L-BFGS-B returns the inverse of the hessian in a sparse array so we need to cast it to a dense array first
                res.hess_inv = res.hess_inv.todense()
            try:
                L = np.linalg.cholesky(res.hess_inv)
                H_tmp = np.linalg.solve(L.T, np.linalg.solve(L, np.eye(len(L))))
            except np.linalg.LinAlgError:
                H_tmp = np.linalg.inv(res.hess_inv)

        else:
            # if all of the options above are unsuccessfully exhausted we set H_tmp to trigger fallback calculation
            H_tmp = np.nan

        if np.any(np.isnan(H_tmp)):
            print(
                "Hessian calculation failed. Falling back to {}.".format(
                    optconfig["fallback_hess"]
                )
            )
            if optconfig["fallback_hess"] == "numdifftools":
                H_tmp = Hessian(h)(res.x)
            elif optconfig["fallback_hess"] == "optimagic":
                try:
                    sd_result = om.second_derivative(func=h, params=res.x)
                    H_tmp = _extract_derivative(sd_result)
                except Exception:
                    H_tmp = np.nan

        try:
            ishesspos = np.all(np.linalg.eigvals(H_tmp) > 0)
        except np.linalg.LinAlgError:
            # There are Nans or inf values in H_tmp
            print("Invalid Hessian.\n")
            ishesspos = False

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

    _log_optimization_attempts(failures, k, flag, optconfig["verbose"], fid)

    return tx, F, H, G, flag, k, P, NLL


def cbm_optim_parallel_inits(
    h, optconfig, rng, grad=False, hess=None, numrep=1, init0=[], fid=None
):
    """
    parameters:
    -----------
        h:  function
        grad: (boolean) whether h returns the the gradient of h as a second output, i.e., (h, grad(h))
        hess: (None or function) function yielding the Hessian of h
    """
    if "algorithm" not in optconfig:
        raise ValueError("Algorithm must be specified in optconfig")

    # Define the optimization options
    # TODO: reconfirm we don't want to set a specific gtol for the optimizer
    # options = {"disp": False, "gtol": optconfig["tolgrad"], "return_all": True}
    # options = {
    #     "disp": False,
    #     "gtol": 1e-6,
    #     # "xrtol": 1e-6,
    #     "maxiter": 400,
    #     # "eps": 1.4901161193847656e-08,
    #     # "finite_diff_rel_step": np.sqrt(1.4901161193847656e-08),
    # }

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
    failures = Counter()

    cbm_optim_res = []
    while (
        k < numrep
        or (k >= numrep and k < optconfig["numinit_med"] and flag == 0.5)
        or (k >= numrep and k < optconfig["numinit_up"] and flag == 0)
    ):
        if k == 0:
            cbm_optim_remotes_first_batch = [
                cbm_optim_shard.remote(
                    h=h,
                    optconfig=optconfig,
                    rng=rng,
                    grad=grad,
                    hess=hess,
                    init=init0[i],
                )
                if len(init0) > i
                else cbm_optim_shard.remote(
                    h=h, optconfig=optconfig, rng=rng, grad=grad, hess=hess, init=None
                )
                for i in range(0, numrep)
            ]
            cbm_optim_res.extend(ray.get(cbm_optim_remotes_first_batch))

        if k == numrep:
            # we just went through the first batch of results and didn't fulfill the criteria
            # and need to try some more
            cbm_optim_remotes_second_batch = [
                cbm_optim_shard.remote(
                    h=h,
                    optconfig=optconfig,
                    rng=rng,
                    grad=grad,
                    hess=hess,
                    init=init0[i],
                )
                if len(init0) > i
                else cbm_optim_shard.remote(
                    h=h, optconfig=optconfig, rng=rng, grad=grad, hess=hess, init=None
                )
                for i in range(numrep, optconfig["numinit_med"])
            ]
            cbm_optim_res.extend(ray.get(cbm_optim_remotes_second_batch))

        if k == optconfig["numinit_med"]:
            # we just went through the second batch of results and didn't fulfill the criteria
            # and need to try some more
            cbm_optim_remotes_third_batch = [
                cbm_optim_shard.remote(
                    h=h,
                    optconfig=optconfig,
                    rng=rng,
                    grad=grad,
                    hess=hess,
                    init=init0[i],
                )
                if len(init0) > i
                else cbm_optim_shard.remote(
                    h=h, optconfig=optconfig, rng=rng, grad=grad, hess=hess, init=None
                )
                for i in range(optconfig["numinit_med"], optconfig["numinit_up"])
            ]

            cbm_optim_res.extend(ray.get(cbm_optim_remotes_third_batch))

        res, H_tmp, ishesspos = cbm_optim_res[k]

        if not res.success:
            # in case the optimizer didn't deem the optimization successful we skip it too
            k += 1
            failures[_failure_reason(res)] += 1
            continue

        else:
            # optimzer reported successful optimization run
            k += 1

            sumG = np.mean(np.abs(res.jac))
            if optconfig["interface"] == "jaxopt":
                sumG = float(sumG)

            if (
                (flag != 1 or (res.fun < F))
                and ishesspos
                and (sumG < optconfig["tolgrad"])
            ):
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

    _log_optimization_attempts(failures, k, flag, optconfig["verbose"], fid)

    return tx, F, H, G, flag, k, P, NLL


@ray.remote
def cbm_optim_shard(
    h,
    optconfig,
    rng,
    grad=False,
    hess=None,
    init=None,
):
    if optconfig["objective_limit"]:

        def callback_fun(intermediate_result: sciopt.OptimizeResult):
            if intermediate_result.get("fun") <= optconfig["objective_limit"]:
                print("Objective limit reached!")
            return True

        callback = callback_fun
    else:
        callback = None

    r = rng[1, :] - rng[0, :]

    if init is None:
        init = np.random.rand(*r.shape) * r + rng[0, :]

    if optconfig["interface"] == "scipy":
        if not grad:
            grad = optconfig[
                "numerical_jac_method"
            ]  # TODO: make this a default for optconfig

        try:
            res = optim_scipy(
                h=h,
                init=init,
                optconfig=optconfig,
                grad=grad,  # TODO: change all jac variable names to grad
                hess=hess,
                callback=callback,
            )
        except ValueError as exc:
            res = sciopt.OptimizeResult(success=False, message=f"ValueError: {exc}")
            return res, None, False

    elif optconfig["interface"] == "jaxopt":
        if not grad:
            grad = optconfig["numerical_jac_method"]

        # Warm up the optimization function with a dummy input to ensure compilation is
        # ready before optimization starts and avoid errors inside optim_jaxopt
        # _ = h(np.zeros_like(init)).block_until_ready()

        res = optim_jaxopt(
            h=h,
            init=init,
            optconfig=optconfig,
            grad=grad,
            hess=hess,
            callback=callback,
        )

    elif optconfig["interface"] == "jax":
        res = optim_jax(
            h=h,
            init=init,
            optconfig=optconfig,
        )

    elif optconfig["interface"] == "optimagic":
        if not grad:
            grad = optconfig["numerical_jac_method"]

        res = optim_optimagic(
            h=h,
            init=init,
            optconfig=optconfig,
            grad=grad,  # TODO: change all jac variable names to grad
        )
    elif optconfig["interface"] == "pybads":
        res = optim_pybads(
            h=h,
            init=init,
            rng=rng,
            optconfig=optconfig,
        )

    elif optconfig["interface"] == "pdfo":
        res = optim_pdfo(
            h=h,
            init=init,
            optconfig=optconfig,
        )

    if not res.success:
        H_tmp = None
        ishesspos = False

    else:
        if optconfig["explicit_hess"]:
            # in case it is requested to be explicitly computed
            # in case we haven't already gotten H_tmp by the optimizer wrapper function

            if optconfig["jax_fun_mode"] == "fun_and_jac" or callable(grad):
                # in case we have a function for the jacobian we just take the first derivative of the jacobian
                # instead of the second derivative of the function to save some computational effot

                if optconfig["jax_fun_mode"] == "fun_and_jac":
                    # if jax_fun_mode is "fun_and_jac" then function and jacobian are wrapped into one function and the jacboian needs
                    # to be unwrapped

                    def grad(x):
                        return h(x)[1]

                if optconfig["explicit_hess"] == "numdifftools":
                    H_tmp = Jacobian(grad)(res.x)
                elif optconfig["explicit_hess"] == "optimagic":
                    H_tmp = om.first_derivative(
                        func=grad,
                        params=res.x,
                        f0=res.fun,
                    ).derivative

            else:
                # if we don't have the jacobian then we have to compute the second derivative of the function
                if optconfig["explicit_hess"] == "numdifftools":
                    H_tmp = Hessian(h)(res.x)
                elif optconfig["explicit_hess"] == "optimagic":
                    try:
                        sd_result = om.second_derivative(
                            func=h,
                            params=res.x,
                            f0=res.fun,
                        )
                        H_tmp = _extract_derivative(sd_result)
                    except Exception:
                        H_tmp = np.nan

        elif callable(hess):
            H_tmp = hess(res.x)

        elif hasattr(res, "H"):
            # this is the case if explicit_hess is False, interface is 'optimagic' and algorithm 'fides'
            H_tmp = res.H

        elif hasattr(res, "hess_inv"):
            # Otherwise we have it from the optimizer. BFGS/L-BFGS-B returns the inverse of the Hessian so we need to invert it
            if optconfig["algorithm"].lower() == "l-bfgs-b":
                # L-BFGS-B returns the inverse of the hessian in a sparse array so we need to cast it to a dense array first
                res.hess_inv = res.hess_inv.todense()
            try:
                L = np.linalg.cholesky(res.hess_inv)
                H_tmp = np.linalg.solve(L.T, np.linalg.solve(L, np.eye(len(L))))
            except np.linalg.LinAlgError:
                H_tmp = np.linalg.inv(res.hess_inv)

        else:
            # if all of the options above are unsuccessfully exhausted we set H_tmp to trigger fallback calculation
            H_tmp = np.nan

        if np.any(np.isnan(H_tmp)):
            print(
                "Hessian calculation failed. Falling back to {}.".format(
                    optconfig["fallback_hess"]
                )
            )
            if optconfig["fallback_hess"] == "numdifftools":
                H_tmp = Hessian(h)(res.x)
            elif optconfig["fallback_hess"] == "optimagic":
                try:
                    sd_result = om.second_derivative(func=h, params=res.x)
                    H_tmp = _extract_derivative(sd_result)
                except Exception:
                    H_tmp = np.nan

            if np.any(np.isnan(H_tmp)):
                ishesspos = False

        ishesspos = np.all(np.linalg.eigvals(H_tmp) > 0)

    return res, H_tmp, ishesspos
