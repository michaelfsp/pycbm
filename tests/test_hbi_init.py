import numpy as np
import pytest

from pycbm.hbi import cbm_hbi_init


def test_cbm_hbi_init_rejects_nonfinite_laplace_outputs():
    bad_cbm_map = {
        "math": {
            "lme": np.array([0.0, 1.0]),
            "loglik": np.array([0.0, np.nan]),
            "theta": np.array([[0.1, 0.2], [0.3, 0.4]]),
            "Ainvdiag": np.array([[1.0, 1.0], [1.0, 1.0]]),
            "logdetA": np.array([0.0, 0.1]),
        },
        "input": {
            "prior": {
                "mean": np.array([0.0, 0.0]),
            }
        },
        "output": {
            "parameters": np.array([[0.1, 0.2], [0.3, 0.4]]),
        },
    }

    with pytest.raises(ValueError, match="Non-finite log likelihood loaded from cbm_lap"):
        cbm_hbi_init(
            flap=[bad_cbm_map],
            hyper={"b": 1.0, "v": 0.5, "s": 0.01},
            limInf=False,
            initialize_r="all_r_1",
        )
