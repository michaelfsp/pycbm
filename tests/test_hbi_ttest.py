import numpy as np
import pytest
from scipy.stats import t

import pycbm


def make_mock_cbm():
    return {
        "math": {
            "qmutau": [
                {
                    "a": np.array([1.0, 2.0, 3.0]),
                    "he": np.array([0.5, 1.0, 2.0]),
                    "nk": 10,
                }
            ]
        }
    }


def test_cbm_hbi_ttest_broadcasts_scalar_m():
    cbm = make_mock_cbm()

    p_all, stats_all = pycbm.cbm_hbi_ttest(cbm, 0, 0.0)
    expected_t_all = np.array([2.0, 2.0, 1.5])
    expected_p_all = 2 * t.cdf(-np.abs(expected_t_all), 10)

    assert np.allclose(stats_all["tstat"], expected_t_all)
    assert np.allclose(p_all, expected_p_all)
    assert np.allclose(stats_all["pval"], expected_p_all)

    p_subset, stats_subset = pycbm.cbm_hbi_ttest(cbm, 0, 0.0, [0, 2])
    expected_t_subset = np.array([2.0, 1.5])
    expected_p_subset = 2 * t.cdf(-np.abs(expected_t_subset), 10)

    assert np.allclose(stats_subset["tstat"], expected_t_subset)
    assert np.allclose(p_subset, expected_p_subset)


def test_cbm_hbi_ttest_accepts_matching_vector_m():
    cbm = make_mock_cbm()

    p_val, stats = pycbm.cbm_hbi_ttest(cbm, 0, np.array([0.5, 1.0]), np.array([0, 2]))
    expected_t = np.array([1.0, 1.0])
    expected_p = 2 * t.cdf(-np.abs(expected_t), 10)

    assert np.allclose(stats["tstat"], expected_t)
    assert np.allclose(p_val, expected_p)


def test_cbm_hbi_ttest_rejects_mismatched_vector_m():
    cbm = make_mock_cbm()

    with pytest.raises(ValueError, match="The number of elements in m should match"):
        pycbm.cbm_hbi_ttest(cbm, 0, np.array([0.0, 1.0]), np.array([0, 1, 2]))
