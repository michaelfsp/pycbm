import numpy as np

from pycbm.examples.example_2step_task.model_hybrid import model_hybrid


def model_mf(params, data):
    fx = np.full(7, np.nan)
    ip = [0, 1, 2, 3, 5, 6]
    fx[ip] = params
    fx[4] = -np.inf  # w=0
    F = model_hybrid(fx, data)
    return F
