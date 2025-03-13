# Welcome to pyCBM's documentation!

```{toctree}
---
hidden: false
maxdepth: 2
caption: Contents:
---
background
hbi_model
hbi_algorithm
exceedance
group_posterior
different_from_matlab
```

pyCBM is a Python implementation of the Hierarchical Bayesian Inference (HBI) algorithm introduced by [Piray et al. (2019)](https://doi.org/10.1371/journal.pcbi.1007043). The HBI algorithm is a variational Bayesian inference method that uses mean field approximation to:

1. Perform model selection at the group level
2. Estimate model frequencies in the population 
3. Infer model parameters for individual subjects

## Key Features

- Pure Python implementation of the HBI algorithm
- Support for comparing multiple computational models
- Efficient parameter estimation using variational inference
- Built-in model comparison metrics
- Extensible model interface

## Getting Started

```python
import pycbm

# Define your models
models = [model1, model2, model3]

# Create HBI instance

# Fit models to data
```

## Documentation Structure

This documentation is structured to provide a comprehensive guide to pyCBM:

*   **Background:** Provides an overview of Bayesian inference and its applications in cognitive modeling.
*   **HBI Model:** Explains the mathematical formulation of the Hierarchical Bayesian Inference model.
*   **HBI Algorithm:** Details the steps involved in the HBI algorithm, including initialization, parameter estimation, and model comparison.
*   **Different from MATLAB:** Highlights the differences between the Python implementation and the original MATLAB code.

## Acknowledgements
Thanks to Dean Rance for feedback on this documentation.

## Indices and tables

- {ref}`genindex`
- {ref}`modindex`
- {ref}`search`
