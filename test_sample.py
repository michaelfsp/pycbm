from jax import config

config.update("jax_enable_x64", True)

import os

import scipy.io as scio
import numpy as np

from pycbm import model_RL, model_dualRL, model_RL_jax, model_dualRL_jax

import pycbm

# del pycbm

import importlib

importlib.reload(pycbm)

example_RL_task_dir = "/home/michael/git/pycbm/pycbm/examples/example_RL_task/"

import jax

# from jax.scipy.optimize import minimize
import jax.numpy as jnp
from jaxopt import BFGS, LBFGS, ScipyMinimize
from scipy.optimize import minimize

import estimagic as em

# # Usage example
# d = 3  # Number of dimensions or parameters
# optconfig = pycbm.cbm_optim_config(d, {"gradient": "on"})
# print(optconfig)

cbm_out_param_RL = np.array(
    [
        [-0.9099, -0.1596],
        [-2.2959, 0.2281],
        [-1.8879, 0.0641],
        [-2.9416, 0.6446],
        [0.1626, -1.7082],
        [-2.3983, -0.2423],
        [-2.2385, -0.3139],
        [-1.1035, -0.1045],
        [-0.1508, -1.0967],
        [-3.1319, 0.3766],
        [-1.6312, 2.8806],
        [-1.9657, 1.4585],
        [1.3684, 1.3809],
        [0.2462, 1.2869],
        [0.5822, 1.6409],
        [0.1195, 0.7961],
        [0.2869, 1.3080],
        [-0.9798, 2.4429],
        [-0.2855, 1.3087],
        [0.6944, 2.0278],
        [1.3887, 1.4371],
        [0.0819, 1.0805],
        [-0.5053, 1.9617],
        [0.4317, 1.4263],
        [0.1695, 0.8347],
        [0.6204, -0.8997],
        [0.0504, 2.2729],
        [-0.2048, -0.2258],
        [0.4743, 1.2425],
        [0.5359, 0.7142],
        [1.0363, 0.0334],
        [0.7106, 0.2387],
        [-1.4016, 1.7652],
        [0.0332, 2.4478],
        [-0.8369, 1.4053],
        [-0.0262, 0.6052],
        [0.1145, 1.2742],
        [0.3787, 1.6922],
        [0.0006, 2.0756],
        [1.6417, 0.6821],
    ]
)
import time


class Timer:
    def __enter__(self):
        self.start = time.perf_counter()
        return self

    def __exit__(self, *args):
        self.end = time.perf_counter()
        self.duration = self.end - self.start
        print(f"The code block execution took {self.duration} seconds.")


# %%
def test_jax():
    # os.environ["JAX_PLATFORM_NAME"] = "cpu"

    fdata = scio.loadmat(
        os.path.join(example_RL_task_dir, "all_data.mat"), simplify_cells=True
    )
    data = fdata["data"]
    subj1 = data[0]
    subj2 = data[1]

    # model_RL_jax = jax.jit(model_RL_jax)
    # model_dualRL_jax = jax.jit(model_dualRL_jax)
    parameters = jnp.array([0.5377, 1.8339])
    F1 = model_RL_jax(parameters, subj1)
    assert np.isclose(F1, -200.9629)
    parameters = np.array([-2.2588, 0.8622, 0.3188])
    F2 = model_dualRL_jax(parameters, subj1)
    assert np.isclose(F2, -57.2433)

    parameters = np.array([-10.0, 10.0])
    F1 = model_RL_jax(parameters, subj1)
    assert np.isclose(F1, -654.4651)
    parameters = np.array([-10.0, 10.0, 10.0])
    F2 = model_dualRL_jax(parameters, subj1)
    assert np.isclose(F2, -169.2246)

    theta = np.array([0.5, 0.5])
    # model_RL_jax(theta, subj1)
    prior = {
        "mean": np.array([0.0, 0.0]),
        "precision": np.array([[0.16, 0.0], [0.0, 0.16]]),
    }

    prior_dual = {
        "mean": np.array([0.0, 0.0, 0.0]),
        "precision": np.array([[0.16, 0.0, 0.0], [0.0, 0.16, 0.0], [0.0, 0.0, 0.16]]),
    }
    Gconf = "off"
    Hconf = "off"

    prior_jax = {
        "mean": jnp.array([0.0, 0.0]),
        "precision": jnp.array([[0.16, 0.0], [0.0, 0.16]]),
    }

    # prior_jax = {
    #     "mean": jnp.array([0.0, 0.0]),
    #     "precision": jnp.array([[0.26, 0.0], [0.0, 0.26]]),
    # }

    prior_dual_jax = {
        "mean": jnp.array([0.0, 0.0, 0.0]),
        "precision": jnp.array([[0.16, 0.0, 0.0], [0.0, 0.16, 0.0], [0.0, 0.0, 0.16]]),
    }

    # F = lambda theta: pycbm.cbm_loggaussian_jax(
    #     theta, model_RL_jax, prior_jax, subj1, Gconf, Hconf
    # )

    F = lambda theta: pycbm.neglogloggaussian_jax(
        theta, model_RL_jax, prior_jax, subj1, Gconf, Hconf
    )

    nllgg = jax.grad(pycbm.neglogloggaussian_jax)
    nllggj = jax.jit(nllgg, static_argnames=("model", "Gconf", "Hconf"))
    nllggjg = jax.grad(nllggj)

    nllggjg(parameters, model_RL_jax, prior_jax, subj1, "off", "off")
    nllgg(parameters, model_RL_jax, prior_jax, subj1)
    nllggj(parameters, prior_jax, subj1)

    nllggj(parameters, model_RL_jax)  # , prior_jax, subj1, "off", "off")

    cpu_device = jax.devices('cpu')[0]
    parameters = np.array([-10.0, 10.0])
    from functools import partial
    with Timer():
        nllgg = jax.jacfwd(pycbm.neglogloggaussian_jax)
        nllggj = jax.jit(nllgg, static_argnames=("model", "Gconf", "Hconf"),
                         # device=cpu_device)
                         )

        # nllgg(parameters, model_RL_jax, prior_jax, subj1, "off", "off")
        nllggj(parameters, model_RL_jax, prior_jax, subj1, "off", "off")


    with Timer():
        nllgg = jax.jacfwd(partial(pycbm.neglogloggaussian_jax, model=model_RL_jax, Gconf='off', Hconf='off'))
        nllggj = jax.jit(nllgg, 
                         # device=cpu_device)
                         # static_argnames=("model", "Gconf", "Hconf")
                         )

        # nllgg(parameters, model_RL_jax, prior_jax, subj1, "off", "off")
        nllggj(parameters, prior_jax, subj1)

    with Timer():
        nllggg = jax.jacrev(nllggj)
        nllgggj = jax.jit(nllggg, static_argnames=("model", "Gconf", "Hconf"),
                          device=cpu_device
                          )
        nllgggj(parameters, model_RL_jax, prior_jax, subj1, "off", "off")

    with Timer():
        nllggg = jax.hessian(pycbm.neglogloggaussian_jax)
        nllgggj = jax.jit(nllggg, static_argnames=("model", "Gconf", "Hconf"),
                          # device=cpu_device)
                          )
        nllgggj(parameters, model_RL_jax, prior_jax, subj1, "off", "off")

    with Timer():
        nllgj = jax.jit(
            pycbm.neglogloggaussian_jax, static_argnames=("model", "Gconf", "Hconf"),
            device=cpu_device
        )
        nllgj(parameters, model_RL_jax, prior_jax, subj1, "off", "off")
        nllgjp = partial(nllgj, model=model_RL_jax, prior=prior_jax, data=subj1, Gconf="off", Hconf="off")
        nllgjp(parameters)



    # f = lambda x: F(x, model_RL_jax, prior, subj1, Gconf, Hconf)
    # dFdx = jax.value_and_grad(F)

    # dFdx(np.array([1.0, 1.0]))

    # solver = LBFGS(fun=F)
    solver = BFGS(fun=F)
    # solver = BFGS(fun=jax.jit(F))
    solver = ScipyMinimize(fun=jax.jit(F), method="BFGS")
    optout = solver.run(jnp.array([0.1, 0.1]))

    optout = minimize(fun=f, x0=np.array([0.1, 0.1]), method="BFGS")

    F = lambda theta: pycbm.neglogloggaussian_jax(
        theta, model_dualRL_jax, prior_dual_jax, subj1, Gconf, Hconf
    )
    # f = lambda x: F(x, model_RL_jax, prior, subj1, Gconf, Hconf)
    # dFdx = jax.value_and_grad(F)

    # dFdx(np.array([1.0, 1.0]))

    # solver = LBFGS(fun=F)
    solver = BFGS(fun=F)
    optout = solver.run(jnp.array([0.1, 0.1, 0.1]))

    scipysolver = ScipyMinimize(fun=F, method="L-BFGS-B", jit=True)
    optout = scipysolver.run(jnp.array([0.1, 0.1]))
    # optout = minimize(F, jnp.array([1.1, 1.1]), method="BFGS")

    f = lambda theta: pycbm.neglogloggaussian(
        theta, model_RL, prior, subj1, Gconf, Hconf
    )[0]

    optout = minimize(fun=f, x0=np.array([0.1, 0.1]), method="BFGS")

    optout = minimize(fun=jitted_F, x0=np.array([0.1, 0.1]), method="L-BFGS-B")

    f = lambda theta: pycbm.neglogloggaussian(
        theta, model_dualRL, prior_dual, subj1, Gconf, Hconf
    )[0]

    optout = minimize(fun=f, x0=np.array([0.1, 0.1, 0.1]), method="BFGS")

    def func(x):
        x, z = x

        return jnp.sin(x * jnp.cos(z)) + jnp.sqrt(x**2 + z**2)

    # minimize(func, jnp.array([1.1, 1.1]), method="BFGS")

    solver = BFGS(fun=func)
    res = solver.run(jnp.array([1.0, 1.0]))


test_jax()


# %%
def test_answer():
    fdata = scio.loadmat(
        os.path.join(example_RL_task_dir, "all_data.mat"), simplify_cells=True
    )
    data = fdata["data"]
    subj1 = data[0]
    subj2 = data[1]

    parameters = np.array([0.5377, 1.8339])
    F1 = model_RL(parameters, subj1)
    assert np.isclose(F1, -200.9629)
    parameters = np.array([-2.2588, 0.8622, 0.3188])
    F2 = model_dualRL(parameters, subj1)
    assert np.isclose(F2, -57.2433)

    parameters = np.array([-10, 10])
    F1 = model_RL(parameters, subj1)
    assert np.isclose(F1, -654.4651)
    parameters = np.array([-10, 10, 10])
    F2 = model_dualRL(parameters, subj1)
    assert np.isclose(F2, -169.2246)

    v = 6.25
    prior_RL = {"mean": np.zeros(2), "variance": v}
    prior_dualRL = {"mean": np.zeros(3), "variance": v}

    fname_RL = os.path.join(example_RL_task_dir, "lap_RL.pickle")
    fname_dualRL = os.path.join(example_RL_task_dir, "lap_dualRL.pickle")

    with Timer():
        cbm, success = pycbm.cbm_lap(
            data,
            model_RL_jax,
            prior_RL,
            fname_RL,
            # 60 secs
            # pconfig={
            #     "jax": False,
            #     "jax_jit":True,
            #     "jax_jac": True,
            #     "jax_hess": False,
            #     "parallel": True},
            # 12min
            # pconfig={
            #     "jax": False,
            #     "jax_jit":True,
            #     "jax_jac": True,
            #     "jax_hess": False,
            #     "parallel": False},
            # 18s
            # pconfig={
            #     "jax": False,
            #     "jax_jit":True,
            #     "jax_jac": False,
            #     "jax_hess": False,
            #     "parallel": True},
            # 30s
            # pconfig={
            #     "jax": False,
            #     "jax_jit":True,
            #     "jax_jac": False,
            #     "jax_hess": False,
            #     "parallel": False},
        )

    with Timer():
        cbm, success = pycbm.cbm_lap(
            data,
            model_RL,
            prior_RL,
            fname_RL,
            # 106s
            # pconfig={
            #         "jax": False,
            #         "parallel": False
            #     }
            # 8s
            pconfig={
                    "jax": False,
                    "parallel": True
                }
        )
    #     cbm, success = pycbm.cbm_lap(
    #         data, model_dualRL, prior_dualRL, fname_dualRL, pconfig={"jax": False}
    #     )
    #
    # fname_RL = os.path.join(example_RL_task_dir, "lap_RL_jax.pickle")
    # fname_dualRL = os.path.join(example_RL_task_dir, "lap_dualRL_jax.pickle")
    #
    # with Timer():
    #     cbm, success = pycbm.cbm_lap(
    #         data,
    #         jax.jit(model_RL_jax),
    #         prior_RL,
    #         fname_RL,  # , pconfig={"jax": True}
    #         pconfig={"estimagic": False},
    #     )

    assert success
    assert np.allclose(
        cbm_out_param_RL, cbm["output"]["parameters"].T, atol=1e-4, rtol=1e-3
    )

    # cbm, success = pycbm.cbm_lap(
    #     data, model_dualRL, prior_dualRL, fname_dualRL, pconfig={"jax": False}
    # )

    # TODO: Test loading from the pickle file instead

    models = [model_RL, model_dualRL]
    fcbm_maps = ["lap_RL.pickle", "lap_dualRL.pickle"]
    # fcbm_maps = ["lap_RL_jax.pickle", "lap_dualRL_jax.pickle"]
    # fcbm_maps = [fname_RL, fname_dualRL]
    fname_hbi = os.path.join(example_RL_task_dir, "hbi_RL_dualRL.pickle")

    # out = pycbm.cbm_hbi(data, models, fcbm_maps, fname_hbi)
    models_jax = [model_RL_jax, model_dualRL_jax]

    @jax.jit
    def model_RL_FGH(parameters, subj):
        F = model_RL_jax(parameters, subj)
        G = jax.jacobian(model_RL_jax)(parameters, subj)
        H = jax.hessian(model_RL_jax)(parameters, subj)
        return F, G, H

    @jax.jit
    def model_dualRL_FGH(parameters, subj):
        F = model_dualRL_jax(parameters, subj)
        G = jax.jacobian(model_dualRL_jax)(parameters, subj)
        H = jax.hessian(model_dualRL_jax)(parameters, subj)
        return F, G, H

    # out = pycbm.cbm_hbi(
    #     data, models_jax, fcbm_maps, fname_hbi, optimconfigs={"jax": True}
    # )
    with Timer():
        out = pycbm.cbm_hbi(
            data,
            # models_jax,
            # models_jax,
            models,
            fcbm_maps,
            fname_hbi,
            # optimconfigs={"jax": "ScipyBFGS", "implicit": False},
            #611s
            optimconfigs={
                "estimagic": True,
                "jax": False,
                "jax_jit": False,
                "jax_jac": False,
                "parallel": True,
            },
        )

    with Timer():
        out = pycbm.cbm_hbi(
            data,
            # models_jax,
            models_jax,
            # models,
            fcbm_maps,
            fname_hbi,
            # optimconfigs={"jax": "ScipyBFGS", "implicit": False},
            #63s
            #52 s with scipy_lbfgsb
            optimconfigs={
                "estimagic": True,
                "jax": False,
                "jax_jit": True,
                "jax_jac": False,
                "parallel": True,
            },
            # 143s
            # optimconfigs={
            #     "estimagic": True,
            #     "jax": False,
            #     "jax_jit": False,
            #     "jax_jac": False,
            #     "jax_prejac": False,
            #     "parallel": True,
            #     "jax_FGH": True,
            # },
            # },
            # 178s
            # optimconfigs={
            #     "estimagic": True,
            #     "jax": False,
            #     "jax_jit": False,
            #     "jax_jac": False,
            #     "jax_prejac": False,
            #     "parallel": False,
            #     "jax_FGH": True,
            # },
            # 184s
            # optimconfigs={
            #     "estimagic": True,
            #     "jax": False,
            #     "jax_jit": True,
            #     "jax_jac": True,
            #     "parallel": False,
            # },
            # 155s - 179s
            # optimconfigs={
            #     "estimagic": True,
            #     "jax": False,
            #     "jax_jit": True,
            #     "jax_jac": True,
            #     "parallel": True,
            # },
            # 167s
            # optimconfigs={
            #     "estimagic": True,
            #     "jax": False,
            #     "jax_jit": True,
            #     "jax_jac": False,
            #     "jax_prejac": True,
            #     "parallel": False,
            # },
            # 136s
            # optimconfigs={
            #     "estimagic": True,
            #     "jax": False,
            #     "jax_jit": True,
            #     "jax_jac": False,
            #     "jax_prejac": True,
            #     "parallel": True,
            # },
        )

    # models_FGH = [model_RL_FGH, model_dualRL_FGH]
    # out = pycbm.cbm_hbi(
    #     data,
    #     models_FGH,
    #     fcbm_maps,
    #     fname_hbi,
    #     # optimconfigs={"jax": "ScipyBFGS", "implicit": False},
    #     optimconfigs={"jax": False, "Gconf": "on", "Hconf": "on"},
    # )
    return out


out = test_answer()


# %%
def test_jit():
    fdata = scio.loadmat(
        os.path.join(example_RL_task_dir, "all_data.mat"), simplify_cells=True
    )
    data = fdata["data"]
    subj1 = data[0]
    subj2 = data[1]

    parameters = np.array([0.5377, 1.8339])
    F1 = model_RL(parameters, subj1)
    assert np.isclose(F1, -200.9629)
    parameters = np.array([-2.2588, 0.8622, 0.3188])
    F2 = model_dualRL(parameters, subj1)
    assert np.isclose(F2, -57.2433)

    parameters = np.array([-10, 10])
    F1 = model_RL(parameters, subj1)
    assert np.isclose(F1, -654.4651)
    parameters = np.array([-10, 10, 10])
    F2 = model_dualRL(parameters, subj1)
    assert np.isclose(F2, -169.2246)

    v = 6.25
    prior_RL = {"mean": np.zeros(2), "variance": v}
    prior_dualRL = {"mean": np.zeros(3), "variance": v}

    fname_RL = os.path.join(example_RL_task_dir, "lap_RL.pickle")
    fname_dualRL = os.path.join(example_RL_task_dir, "lap_dualRL.pickle")

    with Timer():
        cbm, success = pycbm.cbm_lap(
            data,
            model_RL,
            prior_RL,
            fname_RL,
            pconfig={"jax": False},
        )
    #     cbm, success = pycbm.cbm_lap(
    #         data, model_dualRL, prior_dualRL, fname_dualRL, pconfig={"jax": False}
    #     )
    #
    # fname_RL = os.path.join(example_RL_task_dir, "lap_RL_jax.pickle")
    # fname_dualRL = os.path.join(example_RL_task_dir, "lap_dualRL_jax.pickle")
    #
    # with Timer():
    #     cbm, success = pycbm.cbm_lap(
    #         data,
    #         jax.jit(model_RL_jax),
    #         prior_RL,
    #         fname_RL,  # , pconfig={"jax": True}
    #         pconfig={"estimagic": False},
    #     )

    assert success
    assert np.allclose(
        cbm_out_param_RL, cbm["output"]["parameters"].T, atol=1e-4, rtol=1e-3
    )

    with Timer():

