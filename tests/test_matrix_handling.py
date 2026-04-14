import numpy as np
import pytest

from pycbm.cbm import _prepare_spd_matrix


def test_prepare_spd_matrix_repairs_finite_near_spd_matrix():
    matrix = np.array([[1.0, 1.0 + 1e-10], [1.0 + 1e-10, 1.0]])

    repaired, upper_chol, jitter = _prepare_spd_matrix(
        matrix, "near-spd test matrix", repair=True
    )

    assert jitter > 0
    assert np.all(np.isfinite(repaired))
    assert np.allclose(repaired, repaired.T)
    assert np.all(np.diag(upper_chol) > 0)


def test_prepare_spd_matrix_rejects_nonfinite_matrix():
    matrix = np.array([[1.0, np.nan], [np.nan, 1.0]])

    with pytest.raises(ValueError, match="must be a finite symmetric positive-definite matrix"):
        _prepare_spd_matrix(matrix, "bad matrix", repair=False)
