import pickle
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np


# Example transformation functions
def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def none(x):
    return x


def cbm_hbi_plot(cbm, model_names=None, param_names=None, transform=None, k=None):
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
    # Apply transformations if provided
    tx, txh, txl = (
        np.array(x),
        np.array(x),
        np.array(x),
    )  # Initialize transformed arrays
    if do_transform:
        for i, func in enumerate(transform):
            if func == "sigmoid":
                func = sigmoid
            elif func == "exp":
                func = np.exp
            elif func == "none" or func is None:
                func = none

            tx[i] = func(x[i])
            # Assuming error bars are symmetric for simplification; modify as needed
            txh[i] = func(x[i] + cbm["output"]["group_hierarchical_errorbar"][k][i])
            txl[i] = func(x[i] - cbm["output"]["group_hierarchical_errorbar"][k][i])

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
        # plt.subplot(1, 2, 2)
        plt.figure()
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
        plt.ylabel("Group parameters")
        plt.title(f"Parameters of {model_names[k]}")
        plt.tight_layout()

    plt.show()
