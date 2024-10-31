from functools import partial
import pycbm.jax

jax, jnp = pycbm.jax._lazy_import_jax()
# import jax.numpy as jnp

# from jax import jit, jacfwd, hessian, devices
# cpu_device = jax.devices("cpu")[0]

# import diskcache

# diskcache = diskcache.Cache(directory="../cachedir")


def cbm_loggaussian_jax(theta, model, prior, data, Gconf="off", Hconf="off"):
    """
    Computes log-Gaussian of a joint model and prior.

    Parameters:
    - theta: Parameters vector.
    - model: Function handle to the model, which should accept theta and data, and return log-likelihood, gradient, and Hessian as needed.
    - prior: Dictionary with 'mean' and 'precision' (inverse of variance) of the prior distribution.
    - data: Data to be passed to the model.
    - Gconf: Configuration flag for gradient ('on' or 'off').
    - Hconf: Configuration flag for Hessian ('on' or 'off').

    Returns:
    - F: Log-likelihood of the joint model and prior.
    - G: Gradient of the log-likelihood (optional).
    - H: Hessian of the log-likelihood (optional).
    """

    # Determine mode based on gradient and Hessian configuration
    mode = 0
    if Gconf.lower() == "off" and Hconf.lower() == "off":
        mode = 1
    elif Gconf.lower() == "on" and Hconf.lower() == "off":
        mode = 2
    elif Gconf.lower() == "on" and Hconf.lower() == "on":
        mode = 3
    if mode == 0:
        raise ValueError("Bad config of gradient and Hessian")

    # Compute prior log-probability, gradient, and Hessian
    d = len(theta)
    mu = prior["mean"]
    T = prior["precision"]
    # logdetT = 2 * jnp.sum(jnp.log(jnp.diag(jax.scipy.linalg.cholesky(T))))
    logdetT = 2 * jnp.sum(jnp.log(jnp.diag(jnp.linalg.cholesky(T, upper=True))))

    theta = theta.reshape(-1, 1)  # Ensure theta is a column vector
    mu = mu.reshape(-1, 1)  # Ensure mu is a column vector

    prior_logp = (
        -d / 2 * jnp.log(2 * jnp.pi)
        + 0.5 * logdetT
        - 0.5 * jnp.dot((theta - mu).T, jnp.dot(T, (theta - mu)))
    )
    prior_dlogp = -jnp.dot(T, (theta - mu))
    prior_ddlogp = -T

    # Model evaluation based on mode
    if mode == 1:
        F = model(theta, data)  # Returning logpdf(X|theta)
        G = jnp.nan
        H = jnp.nan
    elif mode == 2:
        F, G = model(theta, data)  # Returning logpdf(X|theta)
        H = jnp.nan
    elif mode == 3:
        F, G, H = model(theta, data)  # Returning logpdf(X|theta)

    # Combine model and prior contributions
    # F += prior_logp.item()  # convert to scalar
    F = F + prior_logp.astype(float)
    # if not jnp.all(jnp.isnan(G)):
    # G += prior_dlogp.reshape(-1)  # ensure G is a 1D array
    G = G + prior_dlogp.reshape(-1)
    # if not jnp.all(jnp.isnan(H)):
    # H += prior_ddlogp
    H = H + prior_ddlogp

    # return F[0, 0], G, H
    return F[0, 0], G, H


# @partial(jit, static_argnames=["model", "data", "Gconf", "Hconf"])
# @partial(jit, static_argnames=["model", "Gconf", "Hconf"])
def neglogloggaussian_jax(theta, model, prior, data, Gconf, Hconf):
    # Placeholder for cbm_loggaussian; replace with actual function implementation
    F, G, H = cbm_loggaussian_jax(theta, model, prior, data, Gconf, Hconf)
    F = -F
    G = -G
    H = -H
    return F


# The main function runs faster on the CPU
neglogloggaussian_jaxjit = jax.jit(
    neglogloggaussian_jax,
    static_argnames=("model", "Gconf", "Hconf"),
    # TODO: this should become an option flag
    # device=cpu_device,
)
# The Jacobian and Hessian run faster on the GPU, which is the default when available
neglogloggaussian_jax_jac = jax.jit(
    jax.grad(neglogloggaussian_jax),
    static_argnames=("model", "Gconf", "Hconf"),
)
# neglogloggaussian_jax_jac = jacfwd(neglogloggaussian_jax)

# TODO: remove this flag once it is decided which is more efficient
prejit = "fromjac"
if not prejit:
    neglogloggaussian_jax_hess = jax.hessian(neglogloggaussian_jax)
elif prejit == "fromjac":

    def hjac(theta, model, prior, data, Gconf, Hconf):
        return neglogloggaussian_jaxjitjac(theta, model, prior, data, Gconf, Hconf)[1]

    neglogloggaussian_jax_hess = jax.jit(
        jax.jacfwd(hjac), static_argnames=("model", "Gconf", "Hconf")
    )
else:
    neglogloggaussian_jax_hess = jax.jit(
        jax.hessian(neglogloggaussian_jax),
        static_argnames=("model", "Gconf", "Hconf"),
    )


# This doesn't seem to be faster
@partial(jax.jit, static_argnames=("model", "Gconf", "Hconf"))
def neglogloggaussian_jaxjitjac(theta, model, prior, data, Gconf, Hconf):
    return jax.value_and_grad(neglogloggaussian_jax)(
        theta, model, prior, data, Gconf, Hconf
    )


# @partial(jax.jit, static_argnames=("model", "Gconf", "Hconf"))
# def neglogloggaussian_jaxjitjac(theta, model, prior, data, Gconf, Hconf):
#     h = neglogloggaussian_jax(theta, model, prior, data, Gconf, Hconf)
#     jac = jax.grad(neglogloggaussian_jax)(theta, model, prior, data, Gconf, Hconf)
#     return h, jac


@partial(jax.jit, static_argnames=("model", "Gconf", "Hconf"))
def neglogloggaussian_jaxjitjachess(theta, model, prior, data, Gconf, Hconf):
    h = neglogloggaussian_jax(theta, model, prior, data, Gconf, Hconf)
    jac = jax.grad(neglogloggaussian_jax)(theta, model, prior, data, Gconf, Hconf)
    hess = jax.hessian(neglogloggaussian_jax)(theta, model, prior, data, Gconf, Hconf)
    return h, jac, hess
