import sys
from jax import config

config.update("jax_enable_x64", True)

# TODO: check whether all of these instances of jax_enable_x64 are really necessary


def _lazy_import_jax():
    """Lazy import JAX only if it is not already imported"""
    if "jax" in sys.modules and "jax.numpy" in sys.modules:
        # If JAX and jax.numpy are already imported just return them
        jax = sys.modules["jax"]
        jnp = sys.modules["jax.numpy"]
        jax.config.update("jax_enable_x64", True)

    else:
        try:
            import jax
            import jax.numpy as jnp

            jax.config.update("jax_enable_x64", True)
            # cpu_device = jax.devices("cpu")[0]

        except ImportError:
            raise ImportError("JAX is not installed. Please install JAX.")
    # return jax, jnp, cpu_device
    return jax, jnp


# from .examples import model_dualRL_jax, model_RL_jax
# from .cbm_jax import cbm_loggaussian_jax, neglogloggaussian_jax

# TODO: always use cpu_device as defined at the module level (here) and not at the file level
