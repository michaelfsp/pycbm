import numpy as np
from scipy.stats import beta, gamma
from scipy.special import expit


def cbm_hbi_exceedance(alpha, L=np.nan, L0=np.nan, calc_pxp_bor=False, Nsamp=1e6):
    """
    Calculate exceedance probabilities, protected exceedance probabilities,
    and the Bayesian Omnibus Risk (BOR).

    Parameters:
    ----------
    alpha : array-like
        Parameters of q(m) computed by cbm_hbi representing the Dirichlet distribution.
    L : float, optional
        Log-evidence computed by cbm_hbi. Required if calc_pxp_bor is True.
    L0 : float, optional
        Log-evidence under the null hypothesis computed by cbm_hbi_null. Required if calc_pxp_bor is True.
    calc_pxp_bor : bool, default=False
        Whether to return protected exceedance probabilities and Bayesian Omnibus Risk as separate outputs.
    Nsamp : int, default=1e6
        Number of samples to use in computing exceedance probability. Only applicable
        when number of models is larger than 2 (K>2), as for K=2 a sampling approach
        is not required.

    Returns:
    -------
    if calc_pxp_bor is False:
        exceedance : dict
            A dictionary containing all exceedance information ('xp', 'pxp', 'bor', 'alpha', 'L', 'L0').
    if calc_pxp_bor is True:
        exceedance : dict
            A dictionary containing all exceedance information.
        xp : ndarray
            Exceedance probabilities for each model.
        pxp : ndarray
            Protected exceedance probabilities for each model.
        bor : float
            Bayesian Omnibus Risk.
    """
    if calc_pxp_bor:
        if np.isnan(L) or np.isnan(L0):
            raise ValueError(
                "For computing pxp and bor, L0 (log-evidence under the null) is required!"
            )

    xp, pxp, bor = compute_exceedance(alpha, L, L0, Nsamp)

    exceedance = {"xp": xp, "pxp": pxp, "bor": bor, "alpha": alpha, "L": L, "L0": L0}
    if calc_pxp_bor:
        return exceedance, xp, pxp, bor
    else:
        return exceedance


def compute_exceedance(alpha, L=np.nan, L0=np.nan, Nsamp=1e6):
    """
    Computes the exceedance probability (XP) for a given set of Dirichlet parameters (alpha). If the
    log-evidence (L), log-evidence under the null hypothesis (L0) are provided, it also returns
    the protected exceedance probability (PXP) and the Bayesian Omnibus Risk (BOR).

    Parameters:
    alpha : array-like
        Dirichlet parameters representing the prior probabilities of each model.
    L : float
        Log-evidence of the model.
    L0 : float
        Log-evidence under the null hypothesis.
    Nsamp : int
        Number of samples to use for estimating exceedance probabilities
        when comparing more than two models.

    Returns:
    xp : ndarray
        Exceedance probabilities for each model.
    pxp : ndarray
        Protected exceedance probabilities for each model.
    bor : float
        Bayesian Omnibus Risk.
    """
    if np.any(alpha <= 0):
        raise ValueError("All alpha parameters must be positive when finite.")

    K = len(alpha)

    # Check for infinite values in alpha
    inf_indices = np.where(np.isinf(alpha))[0]

    if len(inf_indices) > 0:
        # If there are infinite alpha values, probability concentrates there.
        xp = np.zeros(K)
        # Distribute probability equally among components with infinite alpha
        xp[inf_indices] = 1.0 / len(inf_indices)

    else:
        if K == 2:
            xp = np.array(
                [beta.cdf(0.5, alpha[1], alpha[0]), beta.cdf(0.5, alpha[0], alpha[1])]
            )
        else:
            # Comparison of >2 models: use sampling approach
            xp = dirichlet_exceedance(alpha, Nsamp)

    # The direct implementation of the expression bor = 1 / (1 + np.exp(L - L0))
    # is numerically unstable when L is much larger than L0
    # However, 1 / (1 + np.exp(L - L0)) is equivalent to sigmoid(-(L - L0)), where sigmoid is the logistic sigmoid function
    # Scipy has a numerically stable implementatin of the logistic sigmoid function as scipy.special.expit
    # which we will use instead
    bor = expit(-(L - L0))

    # Compute protected exceedance probs - Eq 7 in Rigoux et al.
    pxp = (1 - bor) * xp + bor / K

    return xp, pxp, bor


def dirichlet_exceedance(alpha, Nsamp=1e6):
    """
    Compute exceedance probabilities for a Dirichlet distribution.

    Parameters:
    alpha : array-like
        Dirichlet parameters.
    Nsamp : int, optional
        Number of samples used to compute exceedance probabilities. Default is 1e6.

    Returns:
    xp : ndarray
        Exceedance probabilities.
    """
    Nk = len(alpha)

    # Perform sampling in blocks to manage memory usage
    blk = int(np.ceil(Nsamp * Nk * 8 / 2**28))
    blk_sizes = np.full(blk, Nsamp // blk, dtype=int)
    blk_sizes[-1] += Nsamp % blk  # Adjust the last block size

    xp = np.zeros(Nk)

    for blk_size in blk_sizes:
        # Sample from univariate gamma densities then normalize
        r = np.zeros((blk_size, Nk))
        for k in range(Nk):
            r[:, k] = gamma.rvs(alpha[k], scale=1, size=blk_size)

        # Normalize rows to sum to 1
        r /= np.sum(r, axis=1, keepdims=True)

        # Compute exceedance probabilities
        max_indices = np.argmax(r, axis=1)
        xp += np.histogram(max_indices, bins=np.arange(Nk + 1))[0]

    xp /= Nsamp
    return xp
