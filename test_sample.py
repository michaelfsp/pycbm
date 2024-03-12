import os

import scipy.io as scio
import numpy as np

from pycbm import model_RL, model_dualRL
import pycbm

# del pycbm

import importlib

importlib.reload(pycbm)

example_RL_task_dir = "./pycbm/examples/example_RL_task/"

# # Usage example
# d = 3  # Number of dimensions or parameters
# optconfig = pycbm.cbm_optim_config(d, {"gradient": "on"})
# print(optconfig)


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

    fname_RL = "lap_RL.pickle"
    fname_dualRL = "lap_dualRL.pickle"

    cbm, success = pycbm.cbm_lap(data, model_RL, prior_RL, fname_RL)


test_answer()
