import numpy as np

import pycbm.hbi as hbi_module


def test_cbm_hbi_null_accepts_dict_and_writes_pxp(monkeypatch):
    cbm = {
        "input": {
            "models": ["m1", "m2"],
            "fcbm_maps": ["lap1", "lap2"],
            "config": {},
            "optimconfigs": [{}],
        },
        "math": {
            "qm": {"alpha": np.array([2.0, 3.0])},
            "bound": {"bound": {"L": 1.5}},
        },
        "output": {
            "protected_exceedance_prob": np.array([np.nan, np.nan]),
        },
    }

    def fake_config(config):
        return {"initialize": "all_r_1"}

    def fake_init(flap, hyper, limInf=False, initialize_r="all_r_1", families=None):
        return {"qh": None, "r": None, "bound": None}, {"hyper": hyper}

    def fake_hbi_hbi(data, user_input, inits, priors):
        return {
            "math": {"bound": {"bound": {"L": 0.5}}},
            "profile": {"prior_fallbacks": [(2, 1, 1)]},
        }

    def fake_exceedance(alpha, L=np.nan, L0=np.nan, calc_pxp_bor=False):
        return {
            "xp": np.array([0.2, 0.8]),
            "pxp": np.array([0.3, 0.7]),
            "bor": 0.1,
        }

    monkeypatch.setattr(hbi_module, "cbm_hbi_config", fake_config)
    monkeypatch.setattr(hbi_module, "cbm_hbi_init", fake_init)
    monkeypatch.setattr(hbi_module, "cbm_hbi_hbi", fake_hbi_hbi)
    monkeypatch.setattr(hbi_module, "cbm_hbi_exceedance", fake_exceedance)

    out = hbi_module.cbm_hbi_null(data=[], fname_cbm=cbm)

    assert np.allclose(out["output"]["protected_exceedance_prob"], np.array([0.3, 0.7]))
    assert np.isclose(out["output"]["bor"], 0.1)
    assert out["profile"]["null_prior_fallbacks"] == [(2, 1, 1)]
