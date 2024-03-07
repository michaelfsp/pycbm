import pdbp
import os
import pycbm
import scipy.io as scio

example_RL_task_dir = "./examples/example_RL_task/"


def test_answer():
    fdata = scio.loadmat(
        os.path.join(example_RL_task_dir, "all_data.mat"), simplify_cells=True
    )
    data = fdata["data"]
    subj1 = data[0]
    subj2 = data[1]
