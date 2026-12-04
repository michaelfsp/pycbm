from types import SimpleNamespace
import warnings

import numpy as np
import pytest
from scipy.optimize import OptimizeWarning

import pycbm.optim as optim
from pycbm.config import cbm_optim_config


def test_scipy_stops_when_separate_gradient_tolerance_is_met():
    def objective(x):
        return 30_000 + 500 * (x @ x), 1_000 * x

    init = np.array([1e-8])
    assert objective(init)[0] == objective(np.zeros_like(init))[0]
    config = cbm_optim_config(
        1, {"algorithm": "L-BFGS-B", "ftol": 1e-12, "gtol": 1e-4}
    )
    result = optim.optim_scipy(objective, init, config, grad=True)
    assert result.success
    assert result.nit == 0
    np.testing.assert_array_equal(result.x, init)


def test_scipy_passes_explicit_tolerances_alongside_generic_tol(monkeypatch):
    monkeypatch.setattr(optim.sciopt, "minimize", lambda **kwargs: kwargs)
    config = cbm_optim_config(
        1, {"algorithm": "L-BFGS-B", "tol": 1e-12, "ftol": 1e-10, "gtol": 1e-4}
    )
    args = optim.optim_scipy(None, np.zeros(1), config)
    assert args["tol"] == 1e-12
    assert args["options"]["ftol"] == 1e-10
    assert args["options"]["gtol"] == 1e-4


@pytest.mark.parametrize("key", ["ftol", "gtol"])
@pytest.mark.parametrize("bad_value", [True, False, -1e-4, np.nan, np.inf, "1e-4"])
def test_config_rejects_boolean_and_invalid_tolerances(key, bad_value):
    with pytest.raises(ValueError, match=f"{key} must be a finite nonnegative number"):
        cbm_optim_config(1, {"algorithm": "L-BFGS-B", key: bad_value})


@pytest.mark.parametrize(
    ("interface", "algorithm", "extra"),
    [
        ("scipy", "BFGS", {"ftol": 1e-12}),
        ("scipy", "Newton-CG", {"gtol": 1e-4}),
        ("jaxopt", "BFGS", {"ftol": 1e-12}),
        ("jaxopt", "LBFGS", {"gtol": 1e-4}),
        ("optimagic", "BFGS", {"gtol": 1e-4}),
    ],
)
def test_config_rejects_unsupported_tolerance_solver_combinations(
    interface, algorithm, extra
):
    with pytest.raises(ValueError, match="not supported"):
        cbm_optim_config(1, {"interface": interface, "algorithm": algorithm, **extra})


@pytest.mark.parametrize(
    "algorithm", ["BFGS", "L-BFGS-B", "trust-ncg", "trust-exact", "trust-krylov"]
)
@pytest.mark.parametrize("gtol", [1e-4, 0.0])
def test_scipy_forwards_gtol_for_supported_methods(monkeypatch, algorithm, gtol):
    monkeypatch.setattr(optim.sciopt, "minimize", lambda **kwargs: kwargs)
    config = cbm_optim_config(1, {"algorithm": algorithm, "gtol": gtol})
    args = optim.optim_scipy(None, np.zeros(1), config)
    assert args["options"]["gtol"] == gtol


@pytest.mark.parametrize(
    "algorithm", ["trust-ncg", "trust-exact", "trust-krylov"]
)
def test_scipy_trust_region_solves_without_unknown_option_warnings(algorithm):
    def fun(x):
        return (
            0.5 * (x[0] - 1.0) ** 2
            + 2.0 * (x[1] + 2.0) ** 2
            + 0.1 * (x[0] - 1.0) ** 4
        )

    def grad(x):
        return np.array(
            [
                (x[0] - 1.0) + 0.4 * (x[0] - 1.0) ** 3,
                4.0 * (x[1] + 2.0),
            ]
        )

    def hess(x):
        return np.array(
            [
                [1.0 + 1.2 * (x[0] - 1.0) ** 2, 0.0],
                [0.0, 4.0],
            ]
        )

    config = cbm_optim_config(2, {"algorithm": algorithm, "gtol": 1e-6})
    with warnings.catch_warnings():
        warnings.simplefilter("error", OptimizeWarning)
        result = optim.optim_scipy(
            fun, np.array([-2.0, 3.0]), config, grad=grad, hess=hess
        )
    assert result.success
    assert np.max(np.abs(result.jac)) <= 1e-6
    np.testing.assert_allclose(result.x, np.array([1.0, -2.0]), atol=1e-6)


@pytest.mark.parametrize(
    ("extra", "expected_tol"),
    [
        ({}, 1e-6),
        ({"gtol": None}, 1e-6),
        ({"tol": 1e-8}, 1e-8),
        ({"tol": 1e-12, "gtol": 1e-4}, 1e-4),
        ({"gtol": 0.0}, 0.0),
        ({"gtol": 1e-4}, 1e-4),
    ],
)
def test_jaxopt_bfgs_preserves_default_and_handles_explicit_gtol(
    monkeypatch, extra, expected_tol
):
    jaxopt = pytest.importorskip("jaxopt")
    seen = {}

    class FakeBFGS:
        def __init__(self, **kwargs):
            seen.update(kwargs)

        def run(self, init):
            state = SimpleNamespace(
                error=0.0,
                value=0.0,
                grad=np.zeros_like(init),
                num_grad_eval=1,
                num_fun_eval=1,
                iter_num=1,
            )
            return np.zeros_like(init), state

    monkeypatch.setattr(jaxopt, "BFGS", FakeBFGS)
    config = cbm_optim_config(1, {"interface": "jaxopt", "algorithm": "BFGS", **extra})
    res = optim.optim_jaxopt(lambda x: 0.5 * (x @ x), np.zeros(1), config)
    assert seen["tol"] == expected_tol
    assert res.success is True


@pytest.mark.parametrize("tol", [None, 1e-12])
def test_jaxopt_bfgs_real_solve_reports_success_and_failure_consistently(tol):
    pytest.importorskip("jaxopt")

    def rosenbrock(x):
        return (1.0 - x[0]) ** 2 + 10.0 * (x[1] - x[0] ** 2) ** 2

    init = np.array([-1.2, 1.0])

    converged_config = cbm_optim_config(
        2,
        {
            "interface": "jaxopt",
            "algorithm": "BFGS",
            "tol": tol,
            "gtol": 1e-4,
            "maxiter": 200,
        },
    )
    converged = optim.optim_jaxopt(rosenbrock, init, converged_config)
    assert converged.success is True
    assert np.linalg.norm(converged.jac) <= 1e-4
    if tol is not None:
        assert np.linalg.norm(converged.jac) > tol
    np.testing.assert_allclose(converged.x, np.array([1.0, 1.0]), atol=1e-3)

    unconverged_config = cbm_optim_config(
        2,
        {
            "interface": "jaxopt",
            "algorithm": "BFGS",
            "tol": tol,
            "gtol": 1e-4,
            "maxiter": 1,
        },
    )
    unconverged = optim.optim_jaxopt(rosenbrock, init, unconverged_config)
    assert unconverged.success is False
    assert np.linalg.norm(unconverged.jac) > 1e-4

    default_unconverged_config = cbm_optim_config(
        2,
        {
            "interface": "jaxopt",
            "algorithm": "BFGS",
            "tol": None,
            "maxiter": 1,
        },
    )
    default_unconverged = optim.optim_jaxopt(
        rosenbrock, init, default_unconverged_config
    )
    assert default_unconverged.success is False
    assert np.linalg.norm(default_unconverged.jac) > 1e-6


@pytest.mark.parametrize("parallel", [False, True])
@pytest.mark.parametrize("verbose", [False, True])
def test_failed_start_reports_reason_regardless_of_verbose(
    monkeypatch, capsys, parallel, verbose
):
    original = optim.optim_scipy

    def optimizer_with_one_failure(h, init, **kwargs):
        if init[0] == 1:
            raise ValueError("invalid trial point")
        return original(h, init, **kwargs)

    monkeypatch.setattr(optim, "optim_scipy", optimizer_with_one_failure)
    if parallel:
        # Exercise the worker result and the aggregation without starting Ray.
        worker = optim.cbm_optim_shard._function
        monkeypatch.setattr(optim, "cbm_optim_shard", SimpleNamespace(remote=worker))
        monkeypatch.setattr(optim.ray, "get", lambda results: results)

    config = cbm_optim_config(
        1,
        {
            "algorithm": "L-BFGS-B",
            "parallel_inits": parallel,
            "verbose": verbose,
            "explicit_hess": False,
            "objective_limit": None,
        },
    )

    result = optim.cbm_optim(
        lambda x: (0.5 * (x @ x), x),
        config,
        config["range"],
        grad=True,
        hess=lambda x: np.eye(len(x)),
        numrep=0,
        init0=np.array([[1.0], [0.2]]),
    )

    assert result[4:6] == (1, 2)
    output = capsys.readouterr().out
    assert "failure for 1 of 2 starts (1 × ValueError: invalid trial point)" in output
    assert "A different start passed the fit checks." in output
