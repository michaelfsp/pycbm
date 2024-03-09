import os

import scipy.io as scio

import pycbm

example_RL_task_dir = "./examples/example_RL_task/"

# Usage example
d = 3  # Number of dimensions or parameters
optconfig = pycbm.cbm_optim_config(d, {"gradient": "on"})
print(optconfig)


def test_answer():
    fdata = scio.loadmat(
        os.path.join(example_RL_task_dir, "all_data.mat"), simplify_cells=True
    )
    data = fdata["data"]
    subj1 = data[0]
    subj2 = data[1]

    parameters = np.random.randn(1, 2)
    F1 = model_RL(parameters, subj1)
