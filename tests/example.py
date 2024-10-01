import time
# import copy

import matplotlib.pyplot as plt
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

# %% 1
# Init
example_RL_task_dir = "/home/michael/git/pycbm/pycbm/examples/example_RL_task/"

# %% 2
fdata = scio.loadmat(
    os.path.join(example_RL_task_dir, "all_data.mat"), simplify_cells=True
)
data = fdata["data"]
subj1 = data[0]
subj2 = data[1]

# %% 3
# unnecessary cell

# %% 4
# data of subject 1

parameters = np.random.rand(2)
F1 = model_RL(parameters, subj1)

parameters = np.random.rand(3)
F2 = model_dualRL(parameters, subj1)

# %% 5
parameters = np.array([-10, 10])
F1 = model_RL(parameters, subj1)

parameters = np.array([-10, 10, 10])
F2 = model_dualRL(parameters, subj1)

# %% 6
v = 6.25
prior_RL = {"mean": np.zeros(2), "variance": v}
prior_dualRL = {"mean": np.zeros(3), "variance": v}

# %% 7
fname_RL = os.path.join(example_RL_task_dir, "lap_RL.pickle")
fname_dualRL = os.path.join(example_RL_task_dir, "lap_dualRL.pickle")

# %% 8

# pconfig_def = {
#     "jax": False,
#     "jax_jit": False,
#     "jax_jac": False,
#     "jax_hess": False,
#     "parallel": False,
#     "jax_FGH": True,
# }
#
# cbm, success = pycbm.cbm_lap(
#     data,
#     model_RL_jax,
#     prior_RL,
#     fname_RL,
#     # pconfig={
#     #     "jax_jit": True,
#     #     "parallel": False,
#     # },
#     # pconfig=copy.deepcopy(pconfig_def),
#     pconfig=pconfig_def,
# )


pconfig_def = {
    "jax": False,
    "jax_jit": False,
    "jax_jac": False,
    "jax_hess": False,
    "parallel": True,
    "jax_FGH": False,
}

cbm, success = pycbm.cbm_lap(
    data,
    model_RL,
    prior_RL,
    fname_RL,
    # pconfig={
    #     "jax_jit": True,
    #     "parallel": False,
    # },
    # pconfig=copy.deepcopy(pconfig_def),
    pconfig=pconfig_def,
)

# %% 9
# cbm, success = pycbm.cbm_lap(
#     data,
#     model_dualRL_jax,
#     prior_dualRL,
#     fname_dualRL,
#     # pconfig={
#     #     "jax_jit": True,
#     #     "parallel": False,
#     # },
#     # pconfig=copy.deepcopy(pconfig_def),
#     pconfig=pconfig_def,
# )

cbm, success = pycbm.cbm_lap(
    data,
    model_dualRL,
    prior_dualRL,
    fname_dualRL,
    # pconfig={
    #     "jax_jit": True,
    #     "parallel": False,
    # },
    # pconfig=copy.deepcopy(pconfig_def),
    pconfig=pconfig_def,
)

# %% 10
cbm["output"]["parameters"]

# %% 11
models_jax = [model_RL_jax, model_dualRL_jax]
models = [model_RL, model_dualRL]

# 3rd input: another cell input containing file-address to files saved by cbm_lap
fcbm_maps = [fname_RL, fname_dualRL]
# note that they corresponds to models (so pay attention to the order)

# 4th input: a file address for saving the output
fname_hbi = os.path.join(example_RL_task_dir, "hbi_RL_dualRL.pickle")


# %% 12
# %%time
optimconfig = {
    # "verbose": True,
    # "algorithm": "BFGS",
    # "algorithm": "L-BFGS-B",
    "gradient": "off",
    "hessian": "off",
    "ObjectiveLimit": -1e-10,
    "tolgrad": 0.001001,
    "tolgrad_liberal": [0.1],
    "inits": [],
    # "numinit": min(7 * d, 100),
    "numinit_med": 70,
    "numinit_up": 100,
    "prior_for_bads": 1,
    "explicit_hess": "estimagic",  # False, 'numdifftools' or 'estimagic'
    "estimagic": True,
    "parallel": True,
    "jax_compat": False,  # Can be true if models are all jax compatible; enables the following:
    # I don't think jax_compat is implemented
    "jax_jit": False,
    "jax_jac": False,  # if True, we will JIT a jacobian function for each model
    "jax_prejac": False,
    "jax_hess": False,  # if True, we will JIT a Hessian function for each model
    # separator
    "jax": False,
    "jaxopt": False,
    "implicit": False,
    "jax_FGH": False,
}


# "estimagic": True,
# "jax": False,
# "jax_jit": True,
# "jax_jac": False,
# "jax_prejac": True,
# "parallel": True,

out = pycbm.cbm_hbi(
    data,
    # models_jax,
    models,
    fcbm_maps,
    fname_hbi,
    # optimconfigs={
    #     "jax_jit": False,
    #     "parallel": False,
    optimconfigs=optimconfig,
)
# Running this command, prints a report on your matlab output
# (e.g. on the command window)
cbm = out


# %% 13
print(cbm["output"])

# %% 14
model_frequency = cbm["output"]["model_frequency"]

# %% 15
group_mean_RL = cbm["output"]["model_frequency"][0]
# group mean for parameters of model_RL

group_mean_dualRL = cbm["output"]["model_frequency"][1]
# group mean for parameters of model_dualRL

# TEST:
#
# group_mean_RL =
#
#    -1.8854   -0.0098
#
#
# group_mean_dualRL =
#
#     1.0678   -0.2944    1.1510


# %% 16
# extra CBM stuff
# x = -5:.1:5;
# y = 1./(1+exp(-x));
# plot(x,y);
# title('y = sigmoid(x)'); xlabel('x'); ylabel('y');

# %% 17
group_errorbar_RL = cbm["output"]["group_hierarchical_errorbar"][0]
group_errorbar_dualRL = cbm["output"]["group_hierarchical_errorbar"][1]

# %% 18
# 1st input is the file-address of the file saved by cbm_hbi
fname_hbi = os.path.join(example_RL_task_dir, "hbi_RL_dualRL.pickle")

# 2nd input: a cell input containing model names
model_names = ["RL", "Dual RL"]
# note that they corresponds to models (so pay attention to the order)

# 3rd input: another cell input containing parameter names of the winning model
param_names = ["$\\alpha^{+}$", "$\\alpha^{-}$", "$\\beta$"]
# note that '\alpha^+' is in the latex format, which generates a latin alpha

# 4th input: another cell input containing transformation function associated with each parameter of the winning model
transform = ["sigmoid", "sigmoid", "exp"]
# note that if you use a less usual transformation function, you should pass the handle here (instead of a string)

pycbm.cbm_hbi_plot(fname_hbi, model_names, param_names, transform)
# this function creates a model comparison plot (exceednace probability and model frequency) as well as
# a plot of transformed parameters of the most frequent model.
# %% 19
parameters_RL = cbm["output"]["parameters"][0]
parameters_dualRL = cbm["output"]["parameters"][1]

# %% 20
responsibility = cbm["output"]["responsibility"]

# %% 21
plt.figure()
plt.plot(responsibility[:, 1])
plt.ylim([-0.1, 1.1])

# %% 22
xp = cbm["output"]["exceedance_prob"]
# TEST: xp = [0.0041    0.9959]

# %% 23
pxp = cbm["output"]["protected_exceedance_prob"]
# TEST: pxp = [NaN  NaN]

# %% 24
fname_hbi = os.path.join(example_RL_task_dir, "hbi_RL_dualRL.pickle")
#
## 1st input is data,
## 2nd input is the file-address of the file saved by cbm_hbi
# cbm_null = pycbm.cbm_hbi_null(data, fname_hbi)
## Running this command, prints a report on your matlab output
## (e.g. on the command window)
#
## %% 25
# with open(fname_hbi, "rb") as f:
#    cbm = pickle.load(f)
#
# pxp = cbm["output"]["protected_exceedance_prob"]
#
## TEST: pxp = [0.0041    0.9959]
