from jax import config

config.update("jax_enable_x64", True)

import pdbp

from .cbm import (
    cbm_lap,
    cbm_loggaussian,
    cbm_quad_lap,
    neglogloggaussian,
    quad_map,
)

from .optim import cbm_optim, OptimResults
from .config import cbm_hbi_config, cbm_optim_config
from .utils import (
    save_cbm_to_file,
    validate_flog,
    validate_fname,
    cbm_check_input,
    logging,
)
from .cbm_jax import cbm_loggaussian_jax, neglogloggaussian_jax
from .hbi import (
    cbm_hbi,
    cbm_hbi_hbi,
    cbm_hbi_init,
    cbm_hbi_null,
    hbi_bound,
    hbi_prog,
    hbi_qhquad,
    hbi_qHZ,
    hbi_qm,
    hbi_qmutau,
    hbi_sumstats,
)

from .plotting import cbm_hbi_plot

from .examples import model_dualRL, model_dualRL_jax, model_RL, model_RL_jax
