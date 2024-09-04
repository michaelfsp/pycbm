import os
import scipy.io as sio
import numpy as np
from scipy.stats import beta, gamma

from .config import cbm_hbi_config
from .hbi import cbm_hbi_hbi, cbm_hbi_init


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
    Nk = len(alpha)
    # Perform sampling in blocks to manage memory usage
    blk = np.ceil(Nsamp * Nk * 8 / 2**28)
    blk = [Nsamp // blk] * blk
    blk[-1] = Nsamp - sum(blk[:-1])

    xp = np.zeros(Nk)
    for b in blk:
        # Sample from univariate gamma densities then normalise
        r = gamma.rvs(alpha, size=(b, Nk))
        r /= r.sum(axis=1, keepdims=True)

        # Exceedance probabilities
        j = np.argmax(r, axis=1)
        xp += np.bincount(j, minlength=Nk)

    xp /= Nsamp
    return xp


def cbm_hbi_null(data, fname_cbm):
    """
    cbm_hbi_null implements hierarchical Bayesian inference (HBI) under the null hypothesis.

    Parameters:
    data: Data for all subjects.
    fname_cbm: The fitted cbm (or its file path) by cbm_hbi.

    Returns:
    cbm, cbm0: Updated cbm structure and cbm0 result.
    """

    inputisfile = False
    if isinstance(fname_cbm, str):
        inputisfile = True
        fname = fname_cbm
        fcbm = sio.loadmat(fname)
        cbm = fcbm["cbm"]

    if inputisfile:
        fdir, fname0 = os.path.split(fname)
        fname0 = os.path.join(fdir, f"{os.path.splitext(fname0)[0]}_null.mat")

    models = cbm["input"]["models"]
    fcbm_maps = cbm["input"]["fcbm_maps"]
    config = cbm["input"]["config"]
    optimconfigs = cbm["input"]["optimconfigs"]
    isnull = True

    if "flog" in config:
        if isinstance(config["flog"], str):
            fdir, flog = os.path.split(config["flog"])
            flog_ext = os.path.splitext(config["flog"])[1]
            flog = os.path.join(fdir, f"{os.path.splitext(flog)[0]}_null{flog_ext}")
            config["flog"] = flog

    if "fname_prog" in config:
        if isinstance(config["fname_prog"], str):
            fdir, fname_prog = os.path.split(config["fname_prog"])
            fname_prog = os.path.join(
                fdir, f"{os.path.splitext(fname_prog)[0]}_null.mat"
            )
            config["fname_prog"] = fname_prog

    # Save the input structure
    user_input = {
        "models": models,
        "fcbm_maps": fcbm_maps,
        "fname": fname0,
        "config": config,
        "optimconfigs": optimconfigs,
    }

    # Hyper (prior) parameters
    b = 1
    v = 0.5
    s = 0.01

    hyper = {"b": b, "v": v, "s": s}
    isnull = True

    config = cbm_hbi_config(config)
    inits, priors = cbm_hbi_init(fcbm_maps, hyper, isnull, config["initialize"])

    # Run HBI
    cbm0 = cbm_hbi_hbi(data, user_input, inits, priors)

    # Use cbm0 to compute protected exceedance probability
    alpha = cbm["math"]["qm"]["alpha"]
    L = cbm["math"]["bound"]["bound"]["L"]
    L0 = cbm0["math"]["bound"]["bound"]["L"]
    cbm["exceedance"] = cbm_hbi_exceedance(alpha, L, L0)

    # Update cbm
    cbm["output"]["protected_exceedance_prob"] = cbm["exceedance"]["pxp"]
    if inputisfile:
        sio.savemat(fname, {"cbm": cbm})

    return cbm, cbm0


# Additional helper functions would need to be translated as well:
# cbm_hbi_config, cbm_hbi_init, cbm_hbi_hbi, and cbm_hbi_exceedance
