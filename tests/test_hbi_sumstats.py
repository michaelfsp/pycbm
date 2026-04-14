import numpy as np

from pycbm.hbi import hbi_sumstats


def test_hbi_sumstats_floors_nonpositive_and_nonfinite_sdiag():
    theta = [np.array([[0.0, 0.0], [0.0, 0.0]])]
    ainvdiag = [np.array([[-1.0, np.nan], [-2.0, -3.0]])]
    r = np.array([[0.5, 0.5]])

    nbar, thetabar, sdiag = hbi_sumstats(r, {"theta": theta, "Ainvdiag": ainvdiag})

    eps = np.finfo(float).eps
    assert np.isclose(nbar[0], 1.0)
    assert np.allclose(thetabar[0], np.array([0.0, 0.0]))
    assert np.all(np.isfinite(sdiag[0]))
    assert np.all(sdiag[0] >= eps)


def test_hbi_sumstats_handles_zero_responsibility_without_invalid_variance():
    theta = [np.array([[1.0, 2.0], [3.0, 4.0]])]
    ainvdiag = [np.array([[0.1, 0.2], [0.3, 0.4]])]
    r = np.array([[0.0, 0.0]])

    nbar, thetabar, sdiag = hbi_sumstats(r, {"theta": theta, "Ainvdiag": ainvdiag})

    assert np.isclose(nbar[0], 0.0)
    assert np.all(np.isfinite(thetabar[0]))
    assert np.all(np.isfinite(sdiag[0]))
    assert np.all(sdiag[0] > 0)
