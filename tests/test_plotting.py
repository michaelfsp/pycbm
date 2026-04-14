import numpy as np
from scipy.stats import t as t_dist

from pycbm.plotting import (
    _get_latent_scale,
    _normalize_style,
    _transformed_density_grid,
    _transformed_errorbar_summary,
    _transformed_interval_summary,
    sigmoid,
)


def test_normalize_style_aliases():
    assert _normalize_style("density") == "group_mean_posterior"
    assert _normalize_style("predictive") == "posterior_predictive"
    assert _normalize_style("group_mean_credible_interval") == (
        "group_mean_credible_interval"
    )


def test_errorbar_summary_matches_latent_plus_minus_hierarchical_error():
    center = 0.3
    hierarchical_error = 0.4

    center_t, lower_t, upper_t = _transformed_errorbar_summary(
        center, hierarchical_error, None
    )
    assert np.isclose(center_t, center)
    assert np.isclose(lower_t, center - hierarchical_error)
    assert np.isclose(upper_t, center + hierarchical_error)

    center_t, lower_t, upper_t = _transformed_errorbar_summary(
        center, hierarchical_error, "sigmoid"
    )
    assert np.isclose(center_t, sigmoid(center))
    assert np.isclose(lower_t, sigmoid(center - hierarchical_error))
    assert np.isclose(upper_t, sigmoid(center + hierarchical_error))


def test_latent_scale_matches_hbi_formulas():
    sigma = np.array([2.0, 3.0])
    nu = 5.0
    beta = 4.0

    group_scale = _get_latent_scale("group_mean_posterior", sigma, nu, beta)
    predictive_scale = _get_latent_scale("posterior_predictive", sigma, nu, beta)

    assert np.allclose(group_scale, np.sqrt(sigma / (nu * beta)))
    assert np.allclose(
        predictive_scale, np.sqrt(sigma * (1 + beta) / (nu * beta))
    )


def test_transformed_interval_summary_matches_transformed_quantiles():
    dist = t_dist(df=9, loc=0.2, scale=0.7)
    level = 0.95
    center_t, lower_t, upper_t = _transformed_interval_summary(
        dist, "exp", level=level
    )

    assert np.isclose(center_t, np.exp(dist.kwds["loc"]))
    assert np.isclose(lower_t, np.exp(dist.ppf(0.025)))
    assert np.isclose(upper_t, np.exp(dist.ppf(0.975)))


def test_transformed_density_grid_preserves_probability_mass():
    dist = t_dist(df=7, loc=0.3, scale=0.8)
    expected_mass = 0.999 - 0.001

    for transform in [None, "exp", "sigmoid"]:
        y_grid, density = _transformed_density_grid(dist, transform, num_points=4000)
        mass = np.trapz(density, y_grid)
        assert np.isclose(mass, expected_mass, atol=2e-3)
