# pyCBM: Computational and Behavioral Modeling in Python

pyCBM is a Python implementation of the Hierarchical Bayesian Inference (HBI) algorithm introduced by Payam Piray _et al_ in [Hierarchical Bayesian Inference for Concurrent Model Fitting and Comparison for Group Studies](https://doi.org/10.1371/journal.pcbi.1007043) and associated methods. It is based on the [Computational and Behavioral Modeling](https://github.com/payampiray/cbm) MATLAB toolbox by Payam Piray and attempts to follow its interface, hence the package name pyCBM.

It features some improvements over the original MATLAB toolbox, including:
- hability to use JAX models for automatic differentiation and GPU acceleration
- expanded choice of minimization solvers

## Documentation
The documentation is available at: https://michaelfsp.github.io/pycbm

## Acknowledgements
I would like to thank Dean Rance for valuable input regarding this documentation.

## References
Piray, Payam, Amir Dezfouli, Tom Heskes, Michael J. Frank, and Nathaniel D. Daw. “Hierarchical Bayesian Inference for Concurrent Model Fitting and Comparison for Group Studies.” Edited by Hugues Berry. PLOS Computational Biology 15, no. 6 (June 18, 2019): e1007043. https://doi.org/10.1371/journal.pcbi.1007043.
