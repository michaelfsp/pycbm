import time

from jax import config

config.update("jax_enable_x64", True)
import os
import pickle

import estimagic as em
import jax

# from jax.scipy.optimize import minimize
import jax.numpy as jnp
import numpy as np
import scipy.io as scio
from jaxopt import BFGS, LBFGS, ScipyMinimize
from scipy.optimize import minimize

import pycbm
from pycbm import model_dualRL, model_dualRL_jax, model_RL, model_RL_jax

# # Usage example
# d = 3  # Number of dimensions or parameters
# optconfig = pycbm.cbm_optim_config(d, {"gradient": "on"})
# print(optconfig)

example_RL_task_dir = "/home/michael/git/pycbm/pycbm/examples/example_RL_task/"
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


class Timer:
    def __enter__(self):
        self.start = time.perf_counter()
        return self

    def __exit__(self, *args):
        self.end = time.perf_counter()
        self.duration = self.end - self.start
        print(f"The code block execution took {self.duration} seconds.")


fdata = scio.loadmat(
    os.path.join(example_RL_task_dir, "all_data.mat"), simplify_cells=True
)
data = fdata["data"]
subj1 = data[0]
subj2 = data[1]

v = 6.25
prior_RL = {"mean": np.zeros(2), "variance": v}
prior_dualRL = {"mean": np.zeros(3), "variance": v}

fname_RL = os.path.join(example_RL_task_dir, "lap_RL.pickle")
fname_dualRL = os.path.join(example_RL_task_dir, "lap_dualRL.pickle")

models = [model_RL, model_dualRL]
# fcbm_maps = ["lap_RL.pickle", "lap_dualRL.pickle"]
fcbm_maps = [fname_RL, fname_dualRL]
# fcbm_maps = ["lap_RL_jax.pickle", "lap_dualRL_jax.pickle"]
# fcbm_maps = [fname_RL, fname_dualRL]
fname_hbi = os.path.join(example_RL_task_dir, "hbi_RL_dualRL.pickle")

# out = pycbm.cbm_hbi(data, models, fcbm_maps, fname_hbi)
models_jax = [model_RL_jax, model_dualRL_jax]


# %%
def test_hbi():
    with Timer():
        out = pycbm.cbm_hbi(
            data,
            # models_jax,
            models_jax,
            # models,
            fcbm_maps,
            fname_hbi,
            # 25s
            optimconfigs={
                "explicit_hess": "estimagic",
                "estimagic": True,
                "jax": False,
                "jax_jit": True,
                "jax_jac": False,
                "parallel": False,
                "jax_FGH": False,
            },
        )


test_hbi()

# %%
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
# %%
matfiles = [
    "/home/michael/git/cbm/example_RL_task/lap_RL.mat",
    "/home/michael/git/cbm/example_RL_task/lap_dualRL.mat",
]
for fm, fpy in zip(matfiles, fcbm_maps):
    lap_m = scio.loadmat(fm, simplify_cells=True)["cbm"]
    # with open("lap_RL.pickle", "rb") as f:

    with open(fpy, "rb") as f:
        lap_py = pickle.load(f)

    for var in lap_py["math"].keys():
        var_m = np.array(lap_m["math"][var].tolist())
        var_py = np.array(lap_py["math"][var])
        RMSE = np.mean(((var_m - var_py) / var_m) ** 2)
        print(f"{var}: {RMSE}", end="\n")

    # A_m = np.array(lap_m["math"]["Ainvdiag"].tolist())
    # A_py = np.array(lap_py["math"]["Ainvdiag"])
    #
    # RMSE = np.mean(((A_m - A_py) / A_m) ** 2)
    # print(RMSE)

# %% test hbi_prog()
prog = [
    {"L": np.nan, "alpha": np.array([1.0, 1.0]), "x": np.nan},
    {
        "L": -1604.5292459277093,
        "alpha": np.array([41.0, 41.0]),
        "x": np.array([-0.24346179, 0.82196298, 0.04995021, -0.34705615, 0.9027148]),
    },
    {
        "L": -1597.3477791434166,
        "alpha": np.array([21.20589927, 20.79410073]),
        "x": np.array([-0.34091381, 0.9899146, 0.14404484, -0.59913265, 1.46020325]),
    },
    {
        "L": -1594.8564585187669,
        "alpha": np.array([20.41367287, 21.58632713]),
        "x": np.array([-0.41029073, 0.93268549, 0.30023189, -0.72322033, 1.78254938]),
    },
    {
        "L": -1590.6038693601495,
        "alpha": np.array([19.52636627, 22.47363373]),
        "x": np.array([-0.51648571, 0.79043205, 0.54194903, -0.73594197, 2.14024292]),
    },
    {
        "L": -1584.81758791206,
        "alpha": np.array([18.13373411, 23.86626589]),
        "x": np.array([-0.66945094, 0.61524684, 0.8494301, -0.6880722, 2.55886214]),
    },
    {
        "L": -1579.480438992114,
        "alpha": np.array([16.24930262, 25.75069738]),
        "x": np.array([-0.87422766, 0.42921535, 1.17388866, -0.63145477, 2.89921653]),
    },
    {
        "L": -1574.6881731984922,
        "alpha": np.array([14.71756575, 27.28243425]),
        "x": np.array([-1.17841657, 0.32581472, 1.46282705, -0.58747577, 3.13914983]),
    },
    {
        "L": -1572.2942030779595,
        "alpha": np.array([13.95196452, 28.04803548]),
        "x": np.array([-1.52052769, 0.2560156, 1.69314637, -0.55509378, 3.2758451]),
    },
    {
        "L": -1571.1739125813583,
        "alpha": np.array([13.5387407, 28.4612593]),
        "x": np.array([-1.81620955, 0.21418591, 1.87397896, -0.5407644, 3.28665368]),
    },
    {
        "L": -1570.7287073500352,
        "alpha": np.array([13.31948947, 28.68051053]),
        "x": np.array([-2.02154653, 0.17348115, 2.01353351, -0.53662084, 3.24620616]),
    },
    {
        "L": -1570.5359899390726,
        "alpha": np.array([13.16819192, 28.83180808]),
        "x": np.array([-2.17222772, 0.1324813, 2.11942313, -0.53718101, 3.19702296]),
    },
    {
        "L": -1570.4508229880084,
        "alpha": np.array([13.05665528, 28.94334472]),
        "x": np.array([-2.28850433, 0.09270654, 2.19858285, -0.53952038, 3.15343201]),
    },
    {
        "L": -1570.416405379499,
        "alpha": np.array([12.97443364, 29.02556636]),
        "x": np.array([-2.37927043, 0.05536467, 2.25701745, -0.54232087, 3.11846112]),
    },
    {
        "L": -1570.4066961347555,
        "alpha": np.array([12.91436276, 29.08563724]),
        "x": np.array([-2.449525, 0.02114074, 2.29971227, -0.54502649, 3.09160857]),
    },
    {
        "L": -1570.4087577085418,
        "alpha": np.array([12.87088721, 29.12911279]),
        "x": np.array([-2.50309637, -0.00968546, 2.33065001, -0.54742597, 3.07146836]),
    },
    {
        "L": -1570.4160088472825,
        "alpha": np.array([12.8396891, 29.1603109]),
        "x": np.array([-2.54334527, -0.03710873, 2.352915, -0.54946134, 3.05657547]),
    },
    {
        "L": -1570.4251436288982,
        "alpha": np.array([12.81746143, 29.18253857]),
        "x": np.array([-2.57322353, -0.0612947, 2.36884063, -0.55114079, 3.0456595]),
    },
    {
        "L": -1570.4345708378232,
        "alpha": np.array([12.80171571, 29.19828429]),
        "x": np.array([-2.59521926, -0.08250235, 2.38016317, -0.55249916, 3.03769975]),
    },
    {
        "L": -1570.4435861753552,
        "alpha": np.array([12.79061042, 29.20938958]),
        "x": np.array([-2.61133748, -0.1010312, 2.38815902, -0.5535795, 3.03190797]),
    },
    {
        "L": -1570.4519312585705,
        "alpha": np.array([12.78280293, 29.21719707]),
        "x": np.array([-2.62313716, -0.11718735, 2.39375915, -0.55442521, 3.02769152]),
    },
    {
        "L": -1.569517588342699e3,  # -1569.5,
        "alpha": np.array([12.6535, 29.3465]),
        "x": np.array([-2.2001, -0.0731, 1.7869, -0.5361, 2.6421]),
    },
]
L_tmp = -1.569517588342699e3
qm_alpha = np.array([12.6535, 29.3465])
thetabar_tmp = [np.array([-2.0472, -0.0107]), np.array([1.1055, -0.3048, 1.1916])]
Sdiag_tmp = [np.array([0.8659, 0.0213]), np.array([0.3827, 0.3232, 0.2034])]

dprog_tmp, prog = pycbm.hbi_prog(prog, L_tmp, qm_alpha, thetabar_tmp, Sdiag_tmp)


# %%
def test_jax():
    # os.environ["JAX_PLATFORM_NAME"] = "cpu"

    fdata = scio.loadmat(
        os.path.join(example_RL_task_dir, "all_data.mat"), simplify_cells=True
    )
    data = fdata["data"]
    subj1 = data[0]
    subj2 = data[1]

    # Standard implementation (non JAX)
    parameters = np.array([0.5377, 1.8339])
    F1 = model_RL(parameters, subj1)
    assert np.isclose(F1, -200.9629)
    parameters = np.array([-2.2588, 0.8622, 0.3188])
    F2 = model_dualRL(parameters, subj1)
    assert np.isclose(F2, -57.2433)

    parameters = np.array([-10.0, 10.0])
    F1 = model_RL(parameters, subj1)
    assert np.isclose(F1, -654.4651)
    parameters = np.array([-10.0, 10.0, 10.0])
    F2 = model_dualRL(parameters, subj1)
    assert np.isclose(F2, -169.2246)

    # JAX implementation
    parameters = np.array([0.5377, 1.8339])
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

    # F = lambda theta: pycbm.neglogloggaussian_jax(
    # theta, model_RL_jax, prior_jax, subj1, Gconf, Hconf
    # )
    theta = np.array([0.5, 0.5, 0.5])
    F = lambda theta: pycbm.cbm_jax.neglogloggaussian_jaxjit(
        theta, model_dualRL_jax, prior_dual_jax, subj1, Gconf, Hconf
    )

    f = lambda theta: pycbm.neglogloggaussian(
        theta, model_dualRL, prior_dual, subj1, Gconf, Hconf
    )

    nllgg = jax.grad(pycbm.neglogloggaussian_jax)
    nllggj = jax.jit(nllgg, static_argnames=("model", "Gconf", "Hconf"))
    nllggjg = jax.grad(nllggj)

    nllggjg(parameters, model_RL_jax, prior_jax, subj1, "off", "off")
    nllgg(parameters, model_RL_jax, prior_jax, subj1)
    nllggj(parameters, prior_jax, subj1)

    nllggj(parameters, model_RL_jax)  # , prior_jax, subj1, "off", "off")

    cpu_device = jax.devices("cpu")[0]
    parameters = np.array([-10.0, 10.0])
    from functools import partial

    with Timer():
        nllgg = jax.jacfwd(pycbm.neglogloggaussian_jax)
        nllggj = jax.jit(
            nllgg,
            static_argnames=("model", "Gconf", "Hconf"),
            # device=cpu_device)
        )

        # nllgg(parameters, model_RL_jax, prior_jax, subj1, "off", "off")
        nllggj(parameters, model_RL_jax, prior_jax, subj1, "off", "off")

    with Timer():
        nllgg = jax.jacfwd(
            partial(
                pycbm.neglogloggaussian_jax,
                model=model_RL_jax,
                Gconf="off",
                Hconf="off",
            )
        )
        nllggj = jax.jit(
            nllgg,
            # device=cpu_device)
            # static_argnames=("model", "Gconf", "Hconf")
        )

        # nllgg(parameters, model_RL_jax, prior_jax, subj1, "off", "off")
        nllggj(parameters, prior_jax, subj1)

    with Timer():
        nllggg = jax.jacrev(nllggj)
        nllgggj = jax.jit(
            nllggg, static_argnames=("model", "Gconf", "Hconf"), device=cpu_device
        )
        nllgggj(parameters, model_RL_jax, prior_jax, subj1, "off", "off")

    with Timer():
        nllggg = jax.hessian(pycbm.neglogloggaussian_jax)
        nllgggj = jax.jit(
            nllggg,
            static_argnames=("model", "Gconf", "Hconf"),
            # device=cpu_device)
        )
        nllgggj(parameters, model_RL_jax, prior_jax, subj1, "off", "off")

    with Timer():
        nllgj = jax.jit(
            pycbm.neglogloggaussian_jax,
            static_argnames=("model", "Gconf", "Hconf"),
            device=cpu_device,
        )
        nllgj(parameters, model_RL_jax, prior_jax, subj1, "off", "off")
        nllgjp = partial(
            nllgj,
            model=model_RL_jax,
            prior=prior_jax,
            data=subj1,
            Gconf="off",
            Hconf="off",
        )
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
def test_method():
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

    models = [model_RL, model_dualRL]
    # fcbm_maps = ["lap_RL.pickle", "lap_dualRL.pickle"]
    fcbm_maps = [fname_RL, fname_dualRL]
    # fcbm_maps = ["lap_RL_jax.pickle", "lap_dualRL_jax.pickle"]
    # fcbm_maps = [fname_RL, fname_dualRL]
    fname_hbi = os.path.join(example_RL_task_dir, "hbi_RL_dualRL.pickle")

    # out = pycbm.cbm_hbi(data, models, fcbm_maps, fname_hbi)
    models_jax = [model_RL_jax, model_dualRL_jax]

    with Timer():
        cbm, success = pycbm.cbm_lap(
            data,
            model_RL_jax,
            prior_RL,
            fname_RL,
            # 60 secs - possibly less stable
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
            #     "jax_jit": True,
            #     "jax_jac": False,
            #     "jax_hess": False,
            #     "parallel": True,
            # },
            # 30s
            # pconfig={
            #     "jax": False,
            #     "jax_jit": True,
            #     "jax_jac": False,
            #     "jax_hess": False,
            #     "parallel": False,
            # },
            pconfig={
                "estimagic": True,
                "jax": False,
                "jax_jit": False,
                "jax_jac": False,
                "jax_prejac": False,
                "parallel": False,
                "jax_FGH": True,
            },
        )

    with Timer():
        cbm, success = pycbm.cbm_lap(
            data,
            model_dualRL_jax,
            prior_dualRL,
            fname_dualRL,
            # 45 - possibly less stable
            # pconfig={
            #     "jax": False,
            #     "jax_jit": True,
            #     "jax_jac": True,
            #     "jax_hess": False,
            #     "parallel": True,
            # },
            # ?
            # pconfig={
            #     "jax": False,
            #     "jax_jit":True,
            #     "jax_jac": True,
            #     "jax_hess": False,
            #     "parallel": False},
            # 31s
            # pconfig={
            #     "jax": False,
            #     "jax_jit": True,
            #     "jax_jac": False,
            #     "jax_hess": False,
            #     "parallel": True,
            # },
            # 39s
            pconfig={
                "jax": False,
                "jax_jit": False,
                "jax_jac": False,
                "jax_hess": False,
                "parallel": False,
                "jax_FGH": True,
            },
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
            pconfig={"jax": False, "parallel": True},
        )

    with Timer():
        cbm, success = pycbm.cbm_lap(
            data,
            model_dualRL,
            prior_dualRL,
            fname_dualRL,
            # 106s
            # pconfig={
            #         "jax": False,
            #         "parallel": False
            #     }
            # 8s
            pconfig={"jax": False, "parallel": True},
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
            # 611s
            optimconfigs={
                "estimagic": True,
                "jax": False,
                "jax_jit": False,
                "jax_jac": False,
                "parallel": True,
            },
        )

    # %%
    with Timer():
        out = pycbm.cbm_hbi(
            data,
            # models_jax,
            models_jax,
            # models,
            fcbm_maps,
            fname_hbi,
            # optimconfigs={"jax": "ScipyBFGS", "implicit": False},
            # 63s
            # 52 s with scipy_lbfgsb
            # 86s with fides
            # 46s with fides post-bugfix
            # 28s with scipy_lbfgsb post-bugfix
            optimconfigs={
                "estimagic": True,
                "jax": False,
                "jax_jit": True,
                "jax_jac": False,
                "parallel": False,
            },
            # 143s
            # 100s post-bugfix
            # optimconfigs={
            #     "estimagic": True,
            #     "jax": False,
            #     "jax_jit": False,
            #     "jax_jac": False,
            #     "jax_prejac": False,
            #     "parallel": True,
            #     "jax_FGH": True,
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
            # 89s post-bugfix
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


# %% Test hbi_prog

prog = [{"L": np.nan, "alpha": np.array([1.0, 1.0]), "x": np.nan}]
bound_bound_L = -1604.52966
qm_alpha = np.array([41.0, 41.0])
thetabar = [
    np.array([-0.34415422, 0.9070988]),
    np.array([0.09384087, -0.5549154, 0.9933647]),
]
Sdiag = [
    np.array([1.9982, 1.2179]),
    np.array([3.5292, 2.5565, 1.2108]),
]

dprog, prog = pycbm.hbi_prog(prog, bound_bound_L, qm_alpha, thetabar, Sdiag)

prog = [
    {"L": np.nan, "alpha": np.array([1.0, 1.0]), "x": np.nan},
    {
        "L": -1604.52966,
        "alpha": np.array([41.0, 41.0]),
        "x": np.array([-0.24346337, 0.82195639, 0.04995212, -0.34705945, 0.90276043]),
    },
]
bound_bound_L = -1597.90619
qm_alpha = np.array([21.2062, 20.7938])
thetabar = [
    np.array([-0.4278, 0.8816]),
    np.array([0.2306, -0.7119, 1.0436]),
]
Sdiag = [
    np.array([1.6788, 0.8887]),
    np.array([2.7406, 1.5544, 0.6502]),
]

dprog, prog = pycbm.hbi_prog(prog, bound_bound_L, qm_alpha, thetabar, Sdiag)

atol = 1e-3
assert np.isclose(dprog["dL"], 6.6235, atol=atol)
assert np.isclose(dprog["dalpha"], 19.7938, atol=atol)
assert np.isclose(dprog["dx"], 0.2153, atol=atol)
