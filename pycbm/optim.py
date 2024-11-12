import numpy as np
import scipy.optimize as sciopt
from dataclasses import dataclass

from numdifftools.core import Hessian, Jacobian
import estimagic as em

from .utils import logging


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
    # em_res: None | em.optimization.optimize_result.OptimizeResult = None


def cbm_optim_scipy(h, init, optconfig, grad=False, hess=None, callback=None):
    if optconfig["algorithm"] in (
        "BFGS",
        "L-BFGS-B",
        "trust-ncg",
        "trust-exact",
        "trust-krylov",
    ):
        options = {
            "disp": False,
            "gtol": 1e-6,
            # "xrtol": 1e-6,
            "maxiter": 400,
            # "eps": 1.4901161193847656e-08,
            # "finite_diff_rel_step": np.sqrt(1.4901161193847656e-08),
        }
    elif optconfig["algorithm"] in ("Newton-CG"):
        options = {
            "disp": False,
            # "gtol": 1e-6,
            "xtol": 1e-6,
            "maxiter": 400,
            # "eps": 1.4901161193847656e-08,
            # "finite_diff_rel_step": np.sqrt(1.4901161193847656e-08),
        }

    res = sciopt.minimize(
        fun=h,
        x0=init,
        jac=grad,
        # method="Newton-CG",
        # options=options_Newton_CG,
        # method="trust-ncg",
        # method="trust-krylov",
        hess=hess,
        options=options,
        # method="trust-exact",  # not stable
        # hess=hess,
        # BFGS doesn't take a Hessian
        method=optconfig["algorithm"],
        # hess=None,
        callback=callback,
    )

    if not res.success:
        return res, None

    else:
        if callable(hess):
            H_tmp = hess(res.x)

        elif not optconfig["explicit_hess"]:
            if isinstance(res.hess_inv, np.ndarray):
                H_tmp = np.linalg.inv(res.hess_inv)
            else:
                H_tmp = np.linalg.inv(res.hess_inv.todense())
        else:
            # FIXME: implement this
            raise Exception("explicit_hess not implemented yet in cbm_optim_scipy")
            # H_tmp = None

        return res, H_tmp


def cbm_optim_jaxopt(h, init, optconfig, grad=False, hess=None, callback=None):
    # TODO: cover all uses of jax in an initial import at the top of the function
    # importing pycbm.jax will setup x64 to enabled
    import pycbm.jax
    import jaxopt

    jax, jnp = pycbm.jax._lazy_import_jax()

    options = {
        "disp": False,
        "gtol": 1e-6,
        # "xrtol": 1e-6,
        "maxiter": 400,
        # "eps": 1.4901161193847656e-08,
        # "finite_diff_rel_step": np.sqrt(1.4901161193847656e-08),
    }

    if optconfig["algorithm"] == "LBFGS":
        solver = jaxopt.LBFGS(
            fun=h,
            tol=options["gtol"],
            maxiter=options["maxiter"],
            # linesearch="backtracking",
            # jit=False,
            verbose=False,
            implicit_diff=optconfig["implicit"],
        )

    elif optconfig["algorithm"] == "BFGS":
        solver = jaxopt.BFGS(
            fun=h,
            tol=options["gtol"],
            maxiter=options["maxiter"],
            # linesearch="backtracking",
            # jit=False,
            implicit_diff=optconfig["implicit"],
            verbose=False,
        )

    elif optconfig["algorithm"] == "ScipyBFGS":
        solver = jaxopt.ScipyMinimize(
            fun=h,
            method="BFGS",
            tol=options["gtol"],
            maxiter=options["maxiter"],
            # linesearch="backtracking",
            # implicit_diff=True,
            # implicit_diff=optconfig["implicit"],
            # jit=False,
        )

    # TODO: check whether it is better to use jnp.array(init) or simply init / np.array(init)
    params, state = solver.run(jnp.array(init))

    res = OptimResults()
    res.x = np.array(params)
    # res.success = bool(res_jax.success)
    # res.status = int(res_jax.status)
    if optconfig["algorithm"] == "ScipyBFGS":
        res.jac = np.array(jax.grad(h)(params))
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

    return res, H_tmp


def cbm_optim_optimagic(h, init, optconfig, grad=False, hess=None, callback=None):
    if callable(grad) or grad is True or optconfig["jax_jac"]:
        numdiff_options_dict = {}

    else:
        grad = None
        numdiff_options_dict = {"method": "central"}

    if optconfig["algorithm"].upper() == "BFGS":
        estimagic_algorithm = "scipy_bfgs"
    elif optconfig["algorithm"].upper() == "LBFGSB":
        estimagic_algorithm = "scipy_lbfgsb"

    # FIXME: this needs to be updated
    estimagic_res = em.minimize(
        criterion=h,
        params=init,
        algorithm=estimagic_algorithm,
        derivative=grad,
        numdiff_options=numdiff_options_dict,
        algo_options={
            "convergence.absolute_gradient_tolerance": options["gtol"],
            "stopping.max_iterations": options["maxiter"],
        },
    )

    res = OptimResults()
    res.x = estimagic_res.params
    res.jac = estimagic_res.algorithm_output["solution_derivative"]
    if optconfig["explicit_hess"] == "estimagic":
        res.H = em.second_derivative(func=h, params=res.x, f0=estimagic_res.criterion)[
            "derivative"
        ]
    elif optconfig["explicit_hess"] == "numdifftools":
        res.H = Hessian(h)(res.x)
    res.fun = estimagic_res.criterion
    res.njev = estimagic_res.n_derivative_evaluations
    res.nfev = estimagic_res.n_criterion_evaluations
    res.nit = estimagic_res.n_iterations
    # res.em_res = estimagic_res
    H_tmp = res.H

    # TODO: introduce this feature properly
    if False:
        fig = em.criterion_plot(estimagic_res)
        fig.show(renderer="browser")
    return res, H_tmp


def cbm_optim_unified(
    h, optconfig, rng, grad=False, hess=None, numrep=1, init0=[], fid=1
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
    options = {
        "disp": False,
        "gtol": 1e-6,
        # "xrtol": 1e-6,
        "maxiter": 400,
        # "eps": 1.4901161193847656e-08,
        # "finite_diff_rel_step": np.sqrt(1.4901161193847656e-08),
    }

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
                grad = "3-point"  # TODO: make this a default for optconfig

            try:
                res, H_tmp = cbm_optim_scipy(
                    h=h,
                    init=init,
                    optconfig=optconfig,
                    grad=grad,  # TODO: change all jac variable names to grad
                    hess=hess,
                    callback=callback,
                )
            except ValueError:
                # some algorithms, such as 'trust-exact' can crash in searching for candidate minima if the hessian can't be evaluated at that point
                # TODO: handle that more explicitly or at least report how many failed attempts there have been
                # one way would be to set maximal trust radius params, etc.
                continue

        elif optconfig["interface"] == "jaxopt":
            if not grad:
                grad = "3-point"  # TODO: make this a default for optconfig

            res, H_tmp = cbm_optim_jaxopt(
                h=h,
                init=init,
                optconfig=optconfig,
                grad=grad,  # TODO: change all jac variable names to grad
                hess=hess,
                callback=callback,
            )

        elif optconfig["interface"] == "estimagic":
            if not grad:
                grad = "3-point"  # TODO: make this a default for optconfig

            res, H_tmp = cbm_optim_optimagic(
                h=h,
                init=init,
                optconfig=optconfig,
                grad=grad,  # TODO: change all jac variable names to grad
                hess=hess,
                callback=callback,
            )

        if not res.success:
            # If the optimization didn't conclude successfully skip this
            # realization of the minimization process
            print("Failed round of initialization.")
            continue

        sumG = np.mean(np.abs(res.jac))
        if optconfig["interface"] == "jaxopt":
            sumG = float(sumG)

        if optconfig["explicit_hess"]:
            if optconfig["jax_FG"]:

                def h(x):
                    return hjac(x)[0]

                def hjacfunc(x):
                    return hjac(x)[1]

                if optconfig["explicit_hess"] == "numdifftools":
                    # H_tmp = Hessian(h)(res.x)
                    H_tmp = Jacobian(hjacfunc)(res.x)
                elif optconfig["explicit_hess"] == "estimagic":
                    # H_tmp = em.second_derivative(func=h, params=res.x)["derivative"]
                    H_tmp = em.first_derivative(func=hjacfunc, params=res.x)[
                        "derivative"
                    ]
        elif H_tmp is None:
            # in case we haven't already gotten H_tmp by the optimizer wrapper function
            if isinstance(res.hess_inv, np.ndarray):
                H_tmp = np.linalg.inv(res.hess_inv)
            else:
                H_tmp = np.linalg.inv(res.hess_inv.todense())

        # Numerically compute the Hessian if requested in optconfig
        if optconfig["explicit_hess"] == "numdifftools":
            H_tmp = Hessian(h)(res.x)
        elif optconfig["explicit_hess"] == "estimagic":
            H_tmp = em.second_derivative(func=h, params=res.x)["derivative"]

        if np.any(np.isnan(H_tmp)):
            print(
                "Hessian JAX autograd failed. Falling back to {}.".format(
                    optconfig["fallback_hess"]
                )
            )
            if optconfig["fallback_hess"] == "numdifftools":
                res.H = Hessian(h)(res.x)
            elif optconfig["fallback_hess"] == "estimagic":
                res.H = em.second_derivative(func=h, params=res.x)["derivative"]

            H_tmp = res.H
            if np.any(np.isnan(H_tmp)):
                breakpoint()
            # ishesspos = False
            print(
                "Invalid Hessian using interface {}. Retrying with numdifftools.".format(
                    optconfig["interface"]
                )
            )
            H_tmp = Hessian(h)(res.x)
            if np.any(np.isnan(H_tmp)):
                ishesspos = False
                breakpoint()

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


def cbm_optim(h, optconfig, rng, numrep=1, init0=[], fid=1, jac=None):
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

        if optconfig["interface"] == "jaxopt":
            # TODO: cover all uses of jax in an initial import at the top of the function
            # importing pycbm.jax will setup x64 to enabled
            import pycbm.jax
            import jaxopt

            # jax, _ = pycbm.jax._lazy_import_jax()

            if optconfig["algorithm"] == "LBFGS":
                solver = jaxopt.LBFGS(
                    fun=h,
                    tol=options["gtol"],
                    maxiter=options["maxiter"],
                    # linesearch="backtracking",
                    # jit=False,
                    verbose=False,
                    implicit_diff=optconfig["implicit"],
                )

            elif optconfig["algorithm"] == "BFGS":
                solver = jaxopt.BFGS(
                    fun=h,
                    tol=options["gtol"],
                    maxiter=options["maxiter"],
                    # linesearch="backtracking",
                    # jit=False,
                    implicit_diff=optconfig["implicit"],
                    verbose=False,
                )

            elif optconfig["algorithm"] == "ScipyBFGS":
                solver = jaxopt.ScipyMinimize(
                    fun=h,
                    method="BFGS",
                    tol=options["gtol"],
                    maxiter=options["maxiter"],
                    # linesearch="backtracking",
                    # implicit_diff=True,
                    # implicit_diff=optconfig["implicit"],
                    # jit=False,
                )

            # TODO: check whether it is better to use jnp.array(init) or simply init / np.array(init)
            params, state = solver.run(jnp.array(init))

            res = OptimResults()
            res.x = np.array(params)
            # res.success = bool(res_jax.success)
            # res.status = int(res_jax.status)
            if optconfig["algorithm"] == "ScipyBFGS":
                res.jac = np.array(jax.grad(h)(params))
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

        elif optconfig["interface"] == "estimagic":
            if callable(jac):
                numdiff_options_dict = {}
            elif optconfig["jax_jac"]:
                # TODO: merge this with the earlier import
                import pycbm.jax

                jax, _ = pycbm.jax._lazy_import_jax()

                jac = jax.grad(h)
                numdiff_options_dict = {}
            else:
                jac = None
                numdiff_options_dict = {"method": "central"}

            if optconfig["algorithm"].upper() == "BFGS":
                estimagic_algorithm = "scipy_bfgs"
            elif optconfig["algorithm"].upper() == "LBFGSB":
                estimagic_algorithm = "scipy_lbfgsb"

            estimagic_res = em.minimize(
                criterion=h,
                params=init,
                algorithm=estimagic_algorithm,
                derivative=jac,
                numdiff_options=numdiff_options_dict,
                algo_options={
                    "convergence.absolute_gradient_tolerance": options["gtol"],
                    "stopping.max_iterations": options["maxiter"],
                },
            )

            res = OptimResults()
            res.x = estimagic_res.params
            res.jac = estimagic_res.algorithm_output["solution_derivative"]
            if optconfig["explicit_hess"] == "estimagic":
                res.H = em.second_derivative(
                    func=h, params=res.x, f0=estimagic_res.criterion
                )["derivative"]
            elif optconfig["explicit_hess"] == "numdifftools":
                res.H = Hessian(h)(res.x)
            res.fun = estimagic_res.criterion
            res.njev = estimagic_res.n_derivative_evaluations
            res.nfev = estimagic_res.n_criterion_evaluations
            res.nit = estimagic_res.n_iterations
            # res.em_res = estimagic_res
            H_tmp = res.H
            sumG = np.mean(np.abs(res.jac))

            # TODO: introduce this feature properly
            if False:
                fig = em.criterion_plot(estimagic_res)
                fig.show(renderer="browser")

        elif optconfig["interface"] == "scipy":
            if not jac:
                jac = "3-point"
            res = sciopt.minimize(
                fun=h,
                x0=init,
                method=optconfig["algorithm"],
                # method="BFGS",
                jac=jac,
                options=options,
                callback=callback,
                # hess=None,
            )
            # res = sciopt.minimize(
            #     fun=h,
            #     x0=init,
            #     method="L-BFGS-B",
            #     jac=jac,
            #     options=options.update({"maxcor": len(init)}),
            #     # hess=None,
            # )

            if optconfig["explicit_hess"] == "numdifftools":
                H_tmp = Hessian(h)(res.x)
            elif optconfig["explicit_hess"] == "estimagic":
                H_tmp = em.second_derivative(func=h, params=res.x)["derivative"]
            else:
                if isinstance(res.hess_inv, np.ndarray):
                    H_tmp = np.linalg.inv(res.hess_inv)
                else:
                    H_tmp = np.linalg.inv(res.hess_inv.todense())

            sumG = np.mean(np.abs(res.jac))

        if np.any(np.isnan(H_tmp)):
            print(
                "Invalid Hessian using interface {}. Retrying with numdifftools.".format(
                    optconfig["interface"]
                )
            )
            # breakpoint()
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


def cbm_optim_hjac(hjac, optconfig, rng, numrep=1, init0=[], fid=1):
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
            try:
                res = sciopt.minimize(
                    fun=hjac,
                    x0=init,
                    method=optconfig["algorithm"],
                    jac=True,
                    options=options,
                    callback=callback,
                    hess=None,
                )

            except ValueError:
                # some algorithms, such as 'trust-exact' can crash in searching for candidate minima if the hessian can't be evaluated at that point
                # TODO: handle that more explicitly or at least report how many failed attempts there have been
                # one way would be to set maximal trust radius params, etc.
                continue

            if not res.success:
                # If the optimization didn't conclude successfully skip this
                # realization of the minimization process
                print("Failed round of initialization.")
                continue

            if optconfig["explicit_hess"]:

                def h(x):
                    return hjac(x)[0]

                def hjacfunc(x):
                    return hjac(x)[1]

                if optconfig["explicit_hess"] == "numdifftools":
                    # H_tmp = Hessian(h)(res.x)
                    H_tmp = Jacobian(hjacfunc)(res.x)
                elif optconfig["explicit_hess"] == "estimagic":
                    # H_tmp = em.second_derivative(func=h, params=res.x)["derivative"]
                    H_tmp = em.first_derivative(func=hjacfunc, params=res.x)[
                        "derivative"
                    ]
            else:
                if isinstance(res.hess_inv, np.ndarray):
                    H_tmp = np.linalg.inv(res.hess_inv)
                else:
                    H_tmp = np.linalg.inv(res.hess_inv.todense())

            sumG = np.mean(np.abs(res.jac))

        if np.any(np.isnan(H_tmp)):
            print(
                "Hessian JAX autograd failed. Falling back to {}.".format(
                    optconfig["fallback_hess"]
                )
            )
            breakpoint()
            if optconfig["fallback_hess"] == "numdifftools":
                res.H = Hessian(h)(res.x)
            elif optconfig["fallback_hess"] == "estimagic":
                res.H = em.second_derivative(func=h, params=res.x)["derivative"]

            H_tmp = res.H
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


def cbm_optim_hjachess(hjac, hess, optconfig, rng, numrep=1, init0=[], fid=1):
    if "algorithm" not in optconfig:
        raise ValueError("Algorithm must be specified in optconfig")

    # Define the optimization options
    # TODO: reconfirm we don't want to set a specific gtol for the optimizer
    # options = {"disp": False, "gtol": optconfig["tolgrad"], "return_all": True}

    options_BFGS_trust = {
        "disp": False,
        "gtol": 1e-6,
        # "xrtol": 1e-6,
        "maxiter": 400,
        # "eps": 1.4901161193847656e-08,
        # "finite_diff_rel_step": np.sqrt(1.4901161193847656e-08),
    }

    options_Newton_CG = {
        "disp": False,
        # "gtol": 1e-6,
        "xtol": 1e-6,
        "maxiter": 400,
        # "eps": 1.4901161193847656e-08,
        # "finite_diff_rel_step": np.sqrt(1.4901161193847656e-08),
    }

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
            try:
                res = sciopt.minimize(
                    fun=hjac,
                    x0=init,
                    jac=True,
                    # method="Newton-CG",
                    # options=options_Newton_CG,
                    # method="trust-ncg",
                    # method="trust-krylov",
                    # hess=hess,
                    options=options_BFGS_trust,
                    # method="trust-exact",  # not stable
                    # hess=hess,
                    # BFGS doesn't take a Hessian
                    method=optconfig["algorithm"],
                    hess=None,
                    callback=callback,
                )
            except ValueError:
                # some algorithms, such as 'trust-exact' can crash in searching for candidate minima if the hessian can't be evaluated at that point
                # TODO: handle that more explicitly or at least report how many failed attempts there have been
                # one way would be to set maximal trust radius params, etc.
                continue

            if not res.success:
                # If the optimization didn't conclude successfully skip this
                # realization of the minimization process
                print("Failed round of initialization.")
                continue

            H_tmp = hess(res.x)

            sumG = np.mean(np.abs(res.jac))

        if np.any(np.isnan(H_tmp)):
            print(
                "Hessian JAX autograd failed. Falling back to {}.".format(
                    optconfig["fallback_hess"]
                )
            )
            breakpoint()
            if optconfig["fallback_hess"] == "numdifftools":
                res.H = Hessian(h)(res.x)
            elif optconfig["fallback_hess"] == "estimagic":
                res.H = em.second_derivative(func=h, params=res.x)["derivative"]

            H_tmp = res.H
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
