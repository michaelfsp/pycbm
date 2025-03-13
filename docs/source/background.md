# Background

## Laplace approximation
Supposing the distribution $p(\mathbf{z})$ is a probability density over continuous variables defined by:

$$
p(\mathbf{z}) = f(\mathbf{z})/Z
$$

where $Z$ is the normalization coefficient. The Laplace approximation aims to find a Gaussian approximation $q(\mathbf{z})$ to $p(\mathbf{z})$ {cite}`Bishop2006`:

$$
q(\mathbf{z}) = \frac{\lvert \mathbf{A} \rvert ^ {1/2}}{(2 \pi)^{M/2}} \exp \left\{ - \frac{1}{2}(\mathbf{z} - \mathbf{z}_0)^\top \mathbf{A}(\mathbf{z} - \mathbf{z}_0) \right\} = \mathcal{N}(\mathbf{z} \mid \mathbf{z}_0, \mathbf{A}^{-1})
$$

where $\mathbf{z}_0$ is the mode of $p(\mathbf{z})$, thus the maximum of $f(\mathbf{z})$:

$$
\mathbf{z}_0 = \operatorname*{arg\,max}_{\mathbf{z}} f(\mathbf{z})
$$

and $\mathbf{A}$ is the negative of the Hessian matrix of $\ln f(\mathbf{z})$ evaluated at $\mathbf{z}_0$

$$
\mathbf{A} = -\nabla \nabla \ln f(\mathbf{z}) \rvert_{\mathbf{z}=\mathbf{z}_0}
$$

Bayesian model comparison involves computing model evidences, which are obtained by integrating the likelihood function over the parameter space. The Laplace approximation is convenient for model comparison because having the form of a Gaussian means the value of the integral is analytically defined and can be quickly computed, as we shall see below (NHI).

## Non-hierarchical inference (NHI)
Non-hierarchical inference NHI can be used for model fitting and comparison as an alternative to hierarchical methods like HBI but can also be used to initialize the HBI method (see below) {cite}`Piray2019`. One can use NHI to estimate parameters for each subject independently according to some fixed prior. Assuming a Gaussian prior with $\mu_0$ and $V_0$ as prior mean and variance, the joint density of the data and parameters, or unnormalized posterior, is then:

$$
\ell_{kn}(\mathbf h) = p(x_n \mid M_k,\mathbf h) \mathcal{N}(\mathbf h \mid \mu_0,V_0)
$$

where $x_n$ is the $n$th dataset, $M_k$ the $k$th model and $h$ the corresponding parameter vector with size $D_k$.

Using the Laplace approximation (see above) the evidence of model $k$ for subject $n$ can be approximated as:

$$
L_{NHI}^{kn} = \ln \ell_{kn}(\boldsymbol{\theta}_{kn}) + \frac{1}{2} D_k \ln 2 \pi - \frac{1}{2} \ln \lvert \mathbf A_{kn} \rvert
$$

where

$$
\boldsymbol{\theta}_{kn} = \operatorname*{arg\,max}_{\mathbf{h}} \ell_{kn}(\mathbf{h})
$$

$$
\mathbf{A}_{kn} = -\nabla \nabla \ln \ell_{kn}(\mathbf{h}) \rvert_{\mathbf{h}=\boldsymbol{\theta}_{kn}}
$$

### Practical considerations

#### Rescaling of parameters
When using a Gaussian prior, parameters that are not normally distributed should be rescaled. For example a learning rate $\alpha \in \left[0, 1\right]$ one can use the sigmoid function to map a normally distributed $\bar{\alpha}$ to the apropriate range:

$$
\alpha = \sigma(\bar{\alpha}) = (1 + \exp(-\bar{\alpha}))^{-1}
$$

For strictly positive parameters, such as the softmax inverse temperature $\beta$, the exponential function can be used:

$$
\beta = \exp(\bar{\beta})
$$

#### Choice of priors
{cite}`Piray2019` offers a reasoning for a choice of weakly informative priors for parameters. Choosing a Gaussian with $\mu_0=0$ and $V_0 = 6.25$ means that for parameters constrained in the unit range:
- the prior mean is in the middle of their theoretical range
- the difference between the maximum and minimum 'penalty' caused by the prior is less than one chance-level choice in 90% of the theoretical range of the parameter


**References**
```{eval-rst}
.. bibliography:: refs.bib
    :filter: docname in docnames
```
