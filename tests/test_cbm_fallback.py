import numpy as np
import pytest

import pycbm.cbm as cbm_module


def _simple_model(theta, data):
    return 0.0


def _failing_quad_lap(*args, **kwargs):
    return np.nan, np.nan * np.ones(2), np.nan * np.ones((2, 2)), np.nan, 0, None


def test_cbm_lap_prior_for_bads_uses_prior_precision(monkeypatch):
    monkeypatch.setattr(cbm_module, "cbm_quad_lap", _failing_quad_lap)

    prior = {"mean": np.zeros(2), "variance": 1.0}
    with pytest.warns(RuntimeWarning, match="Used the prior for 1"):
        cbm, success = cbm_module.cbm_lap(
            data=[None],
            model=_simple_model,
            prior=prior,
            fname="",
            pconfig={
                "parallel": False,
                "prior_for_bads": True,
                "tolgrad_liberal": [],
                "verbose": False,
                "save_data": False,
            },
        )

    assert success
    assert cbm["profile"]["optim"]["flag"] == [0]
    assert np.allclose(cbm["output"]["parameters"], np.zeros((1, 2)))
    assert np.allclose(cbm["math"]["A"][0], np.eye(2))
    assert np.allclose(cbm["math"]["Ainvdiag"][0], np.ones(2))
    assert np.isclose(cbm["math"]["logdetA"][0], 0.0)
    assert np.isfinite(cbm["output"]["log_evidence"][0])
