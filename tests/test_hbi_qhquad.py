import inspect
import os

import numpy as np
import pytest

import pycbm.hbi as hbi_module
from pycbm import cbm_lap


def _quadratic_log_likelihood(theta, observation):
    return -0.5 * (theta[0] - observation) ** 2


def test_hbi_qhquad_uses_subject_specific_warm_starts(monkeypatch):
    seen_inits = []

    def fake_cbm_quad_lap(data, model, prior, config, fid, mode):
        seen_inits.append(np.array(config["inits"], copy=True))
        theta = np.array(config["inits"], copy=True)
        return 0.0, theta, np.eye(len(theta)), np.zeros_like(theta), 1, None

    monkeypatch.setattr(hbi_module, "cbm_quad_lap", fake_cbm_quad_lap)

    qmutau = [{"a": np.array([0.0, 0.0]), "Etau": np.array([1.0, 1.0])}]
    qh = {"theta": [np.array([[1.0, 2.0], [3.0, 4.0]])]}
    pconfig = [{"verbose": False, "numba_optims": True}]

    out = hbi_module.hbi_qhquad(
        models=[lambda theta, data: 0.0],
        data=[None, None],
        pconfig=pconfig,
        qmutau=qmutau,
        qh=qh,
        fid=None,
        opt_parallel=False,
    )

    assert len(seen_inits) == 2
    assert np.allclose(seen_inits[0], np.array([1.0, 2.0]))
    assert np.allclose(seen_inits[1], np.array([3.0, 4.0]))
    assert np.allclose(out["theta"][0], np.array([[1.0, 2.0], [3.0, 4.0]]))
    assert out["prior_fallbacks"] == []


def test_hbi_warns_and_records_prior_fallbacks_in_quiet_mode(monkeypatch, tmp_path):
    data = [-1.0, 1.0]
    prior = {"mean": np.zeros(1), "variance": 1.0}
    config = {
        "verbose": False,
        "numinit": 0,
        "numinit_med": 0,
        "numinit_up": 0,
    }
    lapfile = str(tmp_path / "lap.pickle")
    _, success = cbm_lap(data, _quadratic_log_likelihood, prior, lapfile, pconfig=config)
    assert success
    fit_subject = hbi_module.cbm_quad_lap

    def fail_first_subject(observation, model, prior, config, fid, mode):
        if observation < 0:
            return np.nan, np.full(1, np.nan), np.full((1, 1), np.nan), np.nan, 0, 2
        return fit_subject(observation, model, prior, config, fid, mode)

    monkeypatch.setattr(hbi_module, "cbm_quad_lap", fail_first_subject)
    with pytest.warns(
        RuntimeWarning,
        match=r"first at iteration 1, model 1, subject 1.*profile\['prior_fallbacks'\]",
    ) as record:
        call_line = inspect.currentframe().f_lineno + 1
        fit = hbi_module.cbm_hbi(
            data,
            [_quadratic_log_likelihood],
            [lapfile],
            config={"verbose": False},
            optimconfigs=config,
        )
    assert os.path.realpath(record[0].filename) == os.path.realpath(__file__)
    assert record[0].lineno == call_line
    iterations = len(fit["math"]["prog"]) - 1
    assert fit["profile"]["prior_fallbacks"] == [
        (iteration, 1, 1) for iteration in range(1, iterations + 1)
    ]


def test_null_hbi_warning_location_and_profile_key(monkeypatch, tmp_path):
    data = [-1.0, 1.0]
    prior = {"mean": np.zeros(1), "variance": 1.0}
    config = {
        "verbose": False,
        "numinit": 0,
        "numinit_med": 0,
        "numinit_up": 0,
    }
    lap1 = str(tmp_path / "lap1.pickle")
    lap2 = str(tmp_path / "lap2.pickle")
    _, ok1 = cbm_lap(data, _quadratic_log_likelihood, prior, lap1, pconfig=config)
    _, ok2 = cbm_lap(data, _quadratic_log_likelihood, prior, lap2, pconfig=config)
    assert ok1 and ok2

    models = [_quadratic_log_likelihood, _quadratic_log_likelihood]
    fit = hbi_module.cbm_hbi(
        data,
        models,
        [lap1, lap2],
        config={"verbose": False},
        optimconfigs=config,
    )
    assert fit["profile"]["prior_fallbacks"] == []

    fit_subject = hbi_module.cbm_quad_lap

    def fail_first_subject(observation, model, prior, config, fid, mode):
        if observation < 0:
            return np.nan, np.full(1, np.nan), np.full((1, 1), np.nan), np.nan, 0, 2
        return fit_subject(observation, model, prior, config, fid, mode)

    monkeypatch.setattr(hbi_module, "cbm_quad_lap", fail_first_subject)

    # Wrapped call via cbm_hbi_null points to null_prior_fallbacks and this call site.
    with pytest.warns(
        RuntimeWarning,
        match=r"Null HBI.*profile\['null_prior_fallbacks'\]",
    ) as null_record:
        null_call_line = inspect.currentframe().f_lineno + 1
        fit_with_null = hbi_module.cbm_hbi_null(data, fit, models=models)
    assert os.path.realpath(null_record[0].filename) == os.path.realpath(__file__)
    assert null_record[0].lineno == null_call_line
    assert fit_with_null["profile"]["null_prior_fallbacks"]

    # Direct standalone call to cbm_hbi_hbi with limInf=True points to prior_fallbacks.
    hbi_cfg = hbi_module.cbm_hbi_config({"verbose": False})
    inits, priors = hbi_module.cbm_hbi_init(
        flap=[lap1, lap2],
        hyper={"b": 1.0, "v": 0.5, "s": 0.01},
        limInf=True,
        initialize_r=hbi_cfg["initialize"],
    )
    user_input = {
        "models": models,
        "fcbm_maps": [lap1, lap2],
        "fname": None,
        "config": {"verbose": False},
        "optimconfigs": [config, config],
    }
    with pytest.warns(
        RuntimeWarning,
        match=r"Null HBI.*profile\['prior_fallbacks'\]",
    ) as direct_record:
        direct_call_line = inspect.currentframe().f_lineno + 1
        standalone_null = hbi_module.cbm_hbi_hbi(data, user_input, inits, priors)
    assert os.path.realpath(direct_record[0].filename) == os.path.realpath(__file__)
    assert direct_record[0].lineno == direct_call_line
    assert standalone_null["profile"]["prior_fallbacks"]
