from jax import config

config.update("jax_enable_x64", True)

import pdbp
from .cbm import (
    cbm_hbi_config,
    validate_fname,
    validate_flog,
    cbm_hbi,
    cbm_hbi_init,
    cbm_hbi_hbi,
    logging,
    hbi_sumstats,
    hbi_qmutau,
    hbi_qm,
    hbi_qHZ,
    hbi_qhquad,
    hbi_prog,
    hbi_bound,
    save_cbm_to_file,
    cbm_check_input,
    cbm_loggaussian,
    cbm_quad_lap,
    quad_map,
    neglogloggaussian,
    neglogloggaussian_jax,
    cbm_optim,
    cbm_optim_config,
    cbm_lap,
)
from .examples import model_RL, model_dualRL, model_RL_jax, model_dualRL_jax
from .plotting import cbm_hbi_plot
from .jax import cbm_loggaussian_jax
