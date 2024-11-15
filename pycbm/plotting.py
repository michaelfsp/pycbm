import pickle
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
        model_names = [f"model{i+1}" for i in range(K)]

    # Determine the model of interest
    if k is None:
        k = np.argmax(freq)
        print("Plotting the group parameters of the most frequent model")

    # Assign generic parameter names if not provided
    x = cbm["output"]["group_mean"][k]
    D = len(x)
    if param_names is None:
        param_names = [f"$h_{i+1}$" for i in range(D)]  # Added $ for LaTeX formatting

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
    # Bayesian model comparison plot
    plt.figure(figsize=(10, 5))
    plt.title("Bayesian Model Comparison")
    ax1 = plt.subplot(1, 2, 1, frameon=False)
    plt.bar(
        model_names,
        pxp,
        color="r",
        alpha=0.6,
    )
    plt.ylim(0, 1)
    plt.ylabel(f"{xplabel}")
    plt.xticks([])
    ax2 = plt.subplot(1, 2, 2, frameon=False, sharey=ax1)
    plt.bar(model_names, freq, color="b", alpha=0.6)
    plt.ylim(0, 1)
    plt.ylabel("Model frequency")
    plt.xticks([])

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
        )
    plt.xticks(range(D), param_names, rotation=45, ha="right")
    plt.ylabel("Parameter Estimate")
    plt.title(f"Parameters of {model_names[k]}")

    plt.tight_layout()
    plt.show()


# Example usage (assuming `cbm` data structure is ready and appropriately formatted)
# cbm_hbi_plot(cbm, model_names=['Model 1', 'Model 2'], param_names=['Param 1', 'Param 2'], transform=[none, sigmoid], k=0)
