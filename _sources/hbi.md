# HBI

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


## Model
Starting from an observed dataset $X = \{ x_1, ..., x_N\}$


## Algorithm
Four main steps:
1. Summary statistics
2. Update estimates of the posterior over group parameters
3. Update estimates of the posterior over each individual parameter
4. Update estimates of responsibility of each model in generating each individual data.

In detail:

0. Initialize hyperparameters

    1. Initialize $\theta_{kn}$ and $A_{kn}$ by fitting all models separately to all subjecs with some initial prior (see NHI; `cbm_lap`).
    2. Set $\boldsymbol{\alpha}_0 = \mathbf{1}_k$ (`cbm_hbi_init`)
    3. Set the prior means for each model's parameters to zero: $\mathbf{a}_{0k} = \mathbf{0}_{D_k}$, where $D_k$ is the number of parameters, i.e. dimensionality, of model $k$. (`cbm_hbi_init`)
    4. Set parameters $b$ and $\nu$ to reflect the assumption that priors account for one sample (`cbm_hbi_init`):

        $$
        b = 1\\
        \nu = \frac{1}{2}
        $$

    5. Set parameter $s$ to have a small positive value in order to let $\boldsymbol{\sigma}_k$ be driven dominantly by data. The default is $s = 0.01$. This ensures that if a model "loses", i.e. takes no responsibility, then it's parameters converge with very small variance to the prior parameter means $\textbf{a}_{0k}$ (`cbm_hbi_init`).

1. Calculate the summary statistics (`hbi_sumstats`).

    1. number of subjects explained by model $k$

    $$
    \bar{N}_k = \sum_{n} r_{kn}
    $$

    1. population level parameter mean for model $k$

    $$
    \bar{\boldsymbol{\theta}}_k = \frac{1}{\bar{N}_k} \sum_n r_{kn}\boldsymbol{\theta}_{kn}
    $$

    1. population level parameter variances for model $k$

    $$
    \bar{\mathbf{V}}_k = \frac{1}{\bar{N}_k} \sum_n r_{kn} (\boldsymbol\theta_{kn} \boldsymbol\theta_{kn}^\top - \bar{\boldsymbol\theta}_k \bar{\boldsymbol\theta}_k^\top + \mathbf A_{kn}^{-1})
    $$

2. Update parameters of $q(\boldsymbol{\mu}, \boldsymbol{\tau}, \mathbf{m})$ for all models (`hbi_qmutau`; `hbi_qm` for the $\alpha$ update)

$$
\mathbf{a}_k = \frac{1}{\bar{N}_k+ b} ( \bar{N}_k \bar{\boldsymbol{\theta}}_k + b \mathbf{a}_0)
$$

$$
\beta_k = b + \bar{N}_k
$$

$$
\boldsymbol{\sigma}_k = \mathbf{s} + \frac{1}{2} \operatorname*{diag} \left(\bar{N}_k \bar{\mathbf{V}}_k + \frac{b \bar{N}_k}{b + \bar{N}_k} (\bar{\boldsymbol{\theta}}_k - \mathbf{a}_0) (\bar{\boldsymbol{\theta}}_k - \mathbf{a}_0^\top)\right)
$$

$$
\nu_k = \nu + \frac{1}{2} \bar{N}_k
$$


$$
\alpha_k = \alpha_0 + \bar{N}_k
$$

3. Update the individual posterior parameters $\boldsymbol{\theta}_{kn}$, $\mathbf{A}_{kn}$ and $f_{kn}$ by obtaining a quadratic approximation of the joint density of the data and parameters $\ell_{kn}(\mathbf{h})$:

$$
\ell_{kn}(\mathbf{h}) = p(\textbf{x}_n \mid \mathbf{h}, M_k) \mathcal{N}(\mathbf{h} \mid \mathbb{E}[\boldsymbol\mu_k], \mathbb{E}[\mathbf T_k]^{-1})
$$

where $\mathbb{E}[\boldsymbol\mu_k] = \mathbf a_k$ and $\mathbb E[\mathbf T]^{-1} = \frac{1}{\nu_k} \operatorname*{diag} (\boldsymbol \sigma_k)$.

$$
\ell_{kn}(\mathbf{h}) \approx \ell_{kn}(\boldsymbol \theta_{kn}) \exp\left(-\frac{1}{2} (\mathbf{h}_{kn} - \boldsymbol{\theta}_{kn})^\top \mathbf{A}_{kn} (\mathbf{h}_{kn} - \boldsymbol{\theta}_{kn}) \right)
$$

Using the Laplace approximation (see above) we can compute the parameters of the that approximation as in NHI:

$$
\boldsymbol{\theta}_{kn} = \operatorname*{arg\,max}_{\mathbf{h}} \ell_{kn}(\mathbf{h})
$$

$$
\mathbf{A}_{kn} = -\nabla \nabla \ln \ell_{kn}(\mathbf{h}) \rvert_{\mathbf{h}=\boldsymbol{\theta}_{kn}}
$$

4. Update the model responsibilities:

$$
r_{kn} = \frac{\rho_{kn}}{\sum_{j=1}^{K} \rho_{jn}},
$$

with

$$
\ln \rho_{kn} = \ln \ell_{kn} + \frac{1}{2} D_k \ln 2\pi - \frac{1}{2} \ln |\mathbf{A}_{kn}| + \lambda_k + \mathbb{E}[\ln m_k]
$$
$$
\lambda_k = \frac{D_k}{2} \left( \Psi(\nu_k) - \log \nu_k - \frac{1}{\beta_k} \right)
$$

(by the properties of the Dirichlet distribution)

$$
\mathbb{E}[\log m_k] = \Psi(\alpha_k) - \Psi\left(\sum_{k=1}^K \alpha_k \right)
$$

where $\Psi$ is the digamma function, the logarithmic derivative of the gamma function:

$$
\Psi(a) = \frac{\mathrm{d}}{\mathrm{d}a} \ln \Gamma(a) = \frac{\Gamma'(a)}{\Gamma(a)}.
$$

5. Compute the change in normalized value of parameters between two consecutive iterations, $j-1$ and $j$, as a convergence measure (`hbi_prog`):

$$
\hat{d} = \sqrt{\frac{1}{K} \sum_k \frac{1}{D_k} \sum_i \left(\hat{\theta}_{ki}^j - \hat{\theta}_{ki}^{j-1}\right)^2}
$$

where $\hat\theta^j_{ki}$ is defined according to summary statistics (see step 1) on the $j$th iteration:

$$
\hat{\theta}_{ki}^j = \frac{\overline{\theta}_{ki}}{\sqrt{\overline{V}_{ki}}}
$$

If $\hat d < \text{tolx}$ stop iteration, otherwise go to 1. Default value of covergence criterium is $\text{tolx}=0.01$.

**References**
```{eval-rst}
.. bibliography:: refs.bib
    :filter: docname in docnames
```
