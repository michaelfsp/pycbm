import numpy as np

from pycbm.examples.example_2step_task.model_hybrid import model_hybrid


def model_mb(params, data):
    fx = np.full(7, np.nan)
    ip = [1, 3, 5, 6]
    fx[ip] = params
    fx[0] = -np.inf  # alpha1=0
    fx[2] = -np.inf  # lambda=0
    fx[4] = np.inf  # w=1
    F = model_hybrid(fx, data)
    return F
