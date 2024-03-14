import matplotlib.pyplot as plt
import numpy as np


# Example transformation functions
def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def none(x):
    return x


def cbm_hbi_plot(cbm, model_names=None, param_names=None, transform=None, k=None):
    # Check if 'cbm' is a filename, assuming a Python dictionary is passed directly
    # For loading from file, use: cbm = load_cbm_data(cbm_filename)

    freq = cbm["output"]["model_frequency"]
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

    do_transform = transform is not None
    if do_transform and len(transform) != D:
        raise ValueError(
            "The dimension of the transform functions should match the number of parameters."
        )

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
            tx[i] = func(x[i])
            # Assuming error bars are symmetric for simplification; modify as needed
            txh[i] = func(x[i] + cbm["output"]["group_hierarchical_errorbar"][k][i])
            txl[i] = func(x[i] - cbm["output"]["group_hierarchical_errorbar"][k][i])

    # Plotting
    plt.figure(figsize=(10, 5))

    # Bayesian model comparison plot
    plt.subplot(1, 2, 1)
    plt.bar(model_names, freq, color="b", alpha=0.6, label="Model Frequency")
    plt.bar(
        model_names,
        cbm["output"]["protected_exceedance_prob"],
        color="r",
        alpha=0.6,
        label="PXP",
    )
    plt.ylabel("Probability")
    plt.title("Bayesian Model Comparison")
    plt.legend()

    # Parameters plot
    plt.subplot(1, 2, 2)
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
