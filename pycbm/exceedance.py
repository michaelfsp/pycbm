import numpy as np
from scipy.stats import beta, gamma


def cbm_hbi_exceedance(alpha, L=np.nan, L0=np.nan, calc_pxp_bor=False):
    """
    Calculate exceedance probabilities, protected exceedance probabilities,
    and the Bayesian Omnibus Risk (BOR).

    Parameters:
    - alpha: Parameters of q(m) computed by cbm_hbi.
    - L: Log-evidence computed by cbm_hbi.
    - L0: Log-evidence under the null hypothesis computed by cbm_hbi_null.

    Returns:
    - exceedance: A dict containing all exceedance info.
    - xp: Exceedance probability.
    - pxp: Protected exceedance probability.
    - bor: Bayesian Omnibus Risk.
    """
    if calc_pxp_bor:
        if np.isnan(L) or np.isnan(L0):
            raise ValueError(
                "For computing pxp and bor, L0 (log-evidence under the null) is required!"
            )

    Nsamp = 1e6
    xp, pxp, bor = compute_exceedance(alpha, L, L0, Nsamp)

    exceedance = {"xp": xp, "pxp": pxp, "bor": bor, "alpha": alpha, "L": L, "L0": L0}
    if calc_pxp_bor:
        return exceedance, xp, pxp, bor
    else:
        return exceedance


def compute_exceedance(alpha, L, L0, Nsamp):
    K = len(alpha)
    if K == 2:
        # Comparison of 2 models
        xp = np.array(
            [beta.cdf(0.5, alpha[1], alpha[0]), beta.cdf(0.5, alpha[0], alpha[1])]
        )
    else:
        # Comparison of >2 models: use sampling approach
        xp = dirichlet_exceedance(alpha, Nsamp)

    bor = 1 / (1 + np.exp(L - L0))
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
