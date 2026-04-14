import numpy as np

import pycbm.hbi as hbi_module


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
