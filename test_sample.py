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

    assert success
    assert np.allclose(
        cbm_out_param_RL, cbm["output"]["parameters"].T, atol=1e-4, rtol=1e-3
    )

    cbm, success = pycbm.cbm_lap(data, model_dualRL, prior_dualRL, fname_dualRL)

    # TODO: Test loading from the pickle file instead

    models = [model_RL, model_dualRL]
    fcbm_maps = ["lap_RL.pickle", "lap_dualRL.pickle"]
    fname_hbi = "hbi_RL_dualRL.pickle"

    out = pycbm.cbm_hbi(data, models, fcbm_maps, fname_hbi)


test_answer()
