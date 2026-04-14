import pickle
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import t as t_dist


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def none(x):
    return x


def _logit(y):
    eps = np.finfo(float).eps
    y = np.clip(y, eps, 1 - eps)
    return np.log(y / (1 - y))


def _get_transform_spec(transform):
    if transform == "sigmoid":
        return sigmoid, _logit, lambda x: sigmoid(x) * (1 - sigmoid(x))
    if transform == "exp":
        return np.exp, np.log, np.exp
    if transform == "none" or transform is None:
        return none, none, lambda x: np.ones_like(x, dtype=float)
    raise ValueError(
        "transform entries must be one of 'sigmoid', 'exp', 'none', or None"
    )


def _transformed_density_grid(dist, transform=None, num_points=300):
    """Return y-grid and density on the displayed scale.

    The latent HBI posteriors are defined on the unconstrained parameter scale.
    When plotting transformed parameters, use a change-of-variables correction
    so the displayed curve is the density of the transformed variable itself.
    """
    forward, _, derivative = _get_transform_spec(transform)
    x_grid = np.linspace(dist.ppf(0.001), dist.ppf(0.999), num_points)
    y_grid = forward(x_grid)
    density = dist.pdf(x_grid) / np.maximum(
        derivative(x_grid), np.finfo(float).tiny
    )
    finite = np.isfinite(y_grid) & np.isfinite(density)
    return y_grid[finite], density[finite]


def _transformed_errorbar_summary(center, hierarchical_error, transform=None):
    """Return the transformed image of the latent center +/- hierarchical error."""
    forward, _, _ = _get_transform_spec(transform)
    center_t = forward(center)
    lower_t = forward(center - hierarchical_error)
    upper_t = forward(center + hierarchical_error)
    return center_t, lower_t, upper_t


def _transformed_interval_summary(dist, transform=None, level=0.95):
    """Return the transformed median and central interval of a latent distribution."""
    lower_q = 0.5 * (1 - level)
    upper_q = 0.5 * (1 + level)
    lower = dist.ppf(lower_q)
    upper = dist.ppf(upper_q)
    forward, _, _ = _get_transform_spec(transform)
    return forward(dist.kwds["loc"]), forward(lower), forward(upper)


def _normalize_style(style):
    style_aliases = {
        "density": "group_mean_posterior",
        "predictive": "posterior_predictive",
    }
    style = style_aliases.get(style, style)
    valid_styles = {
        "errorbar",
        "group_mean_posterior",
        "posterior_predictive",
        "group_mean_credible_interval",
        "posterior_predictive_interval",
    }
    if style not in valid_styles:
        raise ValueError(
            "style must be one of 'errorbar', 'group_mean_posterior', "
            "'posterior_predictive', 'group_mean_credible_interval', "
            "'posterior_predictive_interval' (legacy aliases: 'density', "
            "'predictive')"
        )
    return style


def _get_latent_scale(style, sigma, nu, beta):
    if style in {"group_mean_posterior", "group_mean_credible_interval"}:
        return np.sqrt(sigma / (nu * beta))
    if style in {"posterior_predictive", "posterior_predictive_interval"}:
        return np.sqrt(sigma * (1 + beta) / (nu * beta))
    raise ValueError(f"style {style} does not define a latent Student-t scale")


def _get_parameter_panel_metadata(style, level):
    pct = int(round(level * 100))
    if style == "errorbar":
        return "Group mean parameter", "Hierarchical Error Summary"
    if style == "group_mean_posterior":
        return "Group mean parameter", "Group Mean Posterior"
    if style == "posterior_predictive":
        return "New-subject parameter", "Posterior Predictive for New Subject"
    if style == "group_mean_credible_interval":
        return (
            "Group mean parameter",
            f"Group Mean {pct}% Credible Interval",
        )
    if style == "posterior_predictive_interval":
        return (
            "New-subject parameter",
            f"Posterior Predictive {pct}% Interval for New Subject",
        )
    raise ValueError(f"Unsupported style {style}")


def cbm_hbi_plot(
    cbm,
    model_names=None,
    param_names=None,
    transform=None,
    k=None,
    style="errorbar",
    level=0.95,
):
    """Plot HBI model comparison and group-parameter summaries.

    Parameters
    ----------
    cbm : str or dict
        Path to a saved HBI result or an in-memory cbm output dictionary.
    model_names : list of str, optional
        Labels for the models.
    param_names : list of str, optional
        Labels for the parameters of the selected model.
    transform : list of {"sigmoid", "exp", "none"} or None, optional
        Optional parameter-wise transforms applied for visualization.
    k : int or None, optional
        Index of the model to plot. If omitted, the most frequent model is used.
    style : {"errorbar", "group_mean_posterior", "posterior_predictive",
             "group_mean_credible_interval", "posterior_predictive_interval"}, optional
        Visualization used for the group-parameter panel.

        - ``"errorbar"`` plots the transformed image of the latent summary
          ``a_k +/- he``. This preserves the original HBI hierarchical-error
          interpretation and is not a 95% interval.
        - ``"group_mean_posterior"`` plots the marginal posterior over the group
          mean ``mu_k``.
        - ``"posterior_predictive"`` plots the posterior predictive distribution
          for a new subject parameter ``h*_k``. This is not the same quantity as
          the posterior over the group-level latent variables ``q(mu_k, tau_k)``.
        - ``"group_mean_credible_interval"`` plots a central credible interval
          derived from the marginal posterior over ``mu_k``.
        - ``"posterior_predictive_interval"`` plots a central interval derived
          from the posterior predictive distribution for ``h*_k``.

    level : float, optional
        Central interval probability used by the interval styles. Default is 0.95.

        Legacy aliases ``"density"`` and ``"predictive"`` are still accepted.
    """
    style = _normalize_style(style)
    if not 0 < level < 1:
        raise ValueError("level must be between 0 and 1")

    try:
        with open(cbm, "rb") as pickle_file:
            cbm = pickle.load(pickle_file)
    except FileNotFoundError:
        if not isinstance(cbm, dict):
            raise Exception("Invalid cbm file or object")

    # For loading from file, use: cbm = load_cbm_data(cbm_filename)

    freq = cbm["output"]["model_frequency"]
    pxp = cbm["output"]["protected_exceedance_prob"]
    if np.all(np.isnan(pxp)):
        print(
            "There is no protected exceedance probability as cbm_hbi_null has not been executed\nPlotting exceedance probability instead...",
            end="\n",
        )
        pxp = cbm["output"]["exceedance_prob"]
        xplabel = "XP"
    else:
        xplabel = "PXP"

    K = len(freq)

    # Assign generic model names if not provided
    if model_names is None:
        model_names = [f"model{i + 1}" for i in range(K)]

    # Determine the model of interest
    if k is None:
        k = np.argmax(freq)
        print("Plotting the group parameters of the most frequent model")

    # Assign generic parameter names if not provided
    x = cbm["output"]["group_mean"][k]
    D = len(x)
    if param_names is None:
        param_names = [f"$h_{i + 1}$" for i in range(D)]  # Added $ for LaTeX formatting

    if len(param_names) != D:
        raise ValueError(f"The dimension of param_names should be {D}")

    do_transform = transform is not None
    if do_transform and len(transform) != D:
        raise ValueError(
            f"The dimension of parameter transform should match the number of parameters: {D}"
        )

    # for illustration purpose only
    pxp = np.where(pxp < 0.005, 0.005, pxp)
    # Apply transforms to the latent a_k +/- he summary. For monotone transforms,
    # this preserves the meaning of the original hierarchical-error display.
    tx, txh, txl = (
        np.array(x),
        np.array(x),
        np.array(x),
    )  # Initialize transformed arrays
    for i in range(D):
        transform_name = transform[i] if do_transform else None
        tx[i], txl[i], txh[i] = _transformed_errorbar_summary(
            x[i],
            cbm["output"]["group_hierarchical_errorbar"][k][i],
            transform_name,
        )

    # Plotting
    with sns.axes_style("ticks"):
        sns.set_color_codes("deep")
        # sns.set_theme()
        # Bayesian model comparison plot
        # Exceedance probabilities
        # f = plt.figure(figsize=(10, 5))
        # ax1 = plt.subplot(1, 2, 1, frameon=False, sharey=True)
        f, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 5), sharey=False)
        f.suptitle("Bayesian Model Comparison")
        # plt.bar(
        ax1.bar(
            model_names,
            pxp,
            color="r",
            # alpha=0.8,
        )
        ax1.set_ylim(0, 1)
        ax1.set_ylabel(f"{xplabel}")
        # plt.xticks([])

        # Model frequencies
        # ax2 = plt.subplot(1, 2, 2, frameon=False, sharey=ax1)
        # plt.bar(model_names, freq, color="b", alpha=0.8)
        ax2.bar(
            model_names,
            freq,
            color="b",
            # alpha=0.8,
        )
        ax2.set_ylim(0, 1)
        ax2.set_ylabel("Model frequency")
        # plt.xticks([])

        # Add some spacing between the subplots
        plt.subplots_adjust(wspace=0.3)
        # plt.tight_layout()

        # Parameters plot
        plt.figure()
        ylabel, title_prefix = _get_parameter_panel_metadata(style, level)
        if style in {
            "group_mean_posterior",
            "posterior_predictive",
            "group_mean_credible_interval",
            "posterior_predictive_interval",
        }:
            qmt = cbm["math"]["qmutau"][k]
            nu = qmt["nu"]
            beta = qmt["beta"]
            sigma = np.array(qmt["sigma"])
            df = 2 * nu
            scales = _get_latent_scale(style, sigma, nu, beta)

            for i in range(D):
                mean_i = x[i]
                scale_i = scales[i]
                dist = t_dist(df=df, loc=mean_i, scale=scale_i)
                transform_name = transform[i] if do_transform else None
                if style in {"group_mean_posterior", "posterior_predictive"}:
                    # For monotone transforms, applying the transform to the
                    # latent location yields the displayed posterior median.
                    forward, _, _ = _get_transform_spec(transform_name)
                    y_plot, pdf = _transformed_density_grid(dist, transform_name)
                    pdf_norm = pdf / pdf.max() * 0.4

                    plt.fill_betweenx(
                        y_plot,
                        i,
                        i + pdf_norm,
                        alpha=0.3,
                        color="b",
                    )
                    plt.plot(i, forward(mean_i), "ko", markersize=5, zorder=5)
                else:
                    center_i, lower_i, upper_i = _transformed_interval_summary(
                        dist, transform_name, level=level
                    )
                    plt.errorbar(
                        i,
                        center_i,
                        yerr=[[center_i - lower_i], [upper_i - center_i]],
                        fmt="o",
                        color="b",
                    )
        else:
            for i in range(D):
                plt.errorbar(
                    i,
                    tx[i],
                    yerr=[[tx[i] - txl[i]], [txh[i] - tx[i]]],
                    fmt="o",
                    label=param_names[i],
                    color="b",
                )
        plt.xticks(range(D), param_names, rotation=45, ha="right")
        plt.ylabel(ylabel)
        plt.title(f"{title_prefix}: {model_names[k]}")
        plt.tight_layout()

    plt.show()
