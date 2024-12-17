# HBI

## NHI
NHI can be used for comaprison but also to initialize the HBI method (see below). With $\mu_0$ and $V_0$ as prior mean and variance:

$$
l(h) = p(x_n|M_k,h) N(h|\mu_0,V_0)
$$

where $x_n$ is the $n$th dataset, $M_k$ the $k$th model and $h$ the corresponding parameter vector with size $D_k$.

Model evidence of model $k$ for subject $n$ can be calculated as:

$$
L_{NHI}^{kn} = \text{log} f_{kn} + \frac{1}{2} D_k \text{log} 2 \pi - \frac{1}{2} \text{log} \lvert A_{kn} \rvert
$$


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

    1. Initialize $\theta_{kn}$ and $A_{kn}$ by fitting all models separately to all subjecs with some initial Gaussian prior.
    2. Set $\vec{\alpha}_0 = \mathbf{1}_k$
    3. Set the prior means for each model's parameters to zero: $\vec{a}_{0k} = \mathbf{0}_d$, where $d$ is the number of parameters, i.e. dimensionality, of model $k$.
    4. Set parameters $b$ and $\nu$ to reflect the assumption that priors account for one sample:

        $$
        b = 1
        \nu = \frac{1}{2}
        $$

    5. Set parameter $s$ to have a small positive in order to let $\boldsymbol{\sigma}_k$ be driven dominantly by data. The default is $s = 0.01$. This ensures that if a model "loses", i.e. takes no responsibility, then it's parameters converge with very small variance to the prior parameter means $\textbf{a}_{0k}$

1. Calculate the summary statistics (`hbi_sumstats`).

    1. number of subjects explained by model $k$

    $$
    \bar{N}_k = \sum_{n} r_{kn}
    $$

    1. population level parameter mean for model $k$

    $$
    \bar{\vec{\theta}}_k = \frac{1}{\bar{N}_k} \sum_n r_{kn}\vec{\theta}_{kn}
    $$

    1. population level parameter variances for model $k$

    $$
    \bar{\vec{V}}_k = \frac{1}{\bar{N}_k} \sum_n r_{kn} (\theta_{kn} \theta_{kn}^T - \bar{\theta}_k \bar{\theta}_k^T + A_{kn}^{-1})
    $$

2. Update parameters of $q(\vec{\mu}, \vec{\tau}, \vec{m})$ for all models (`hbi_qmutau`; `hbi_qm` for the $\alpha$ update)

$$
\vec{a}_k = \frac{1}{\bar{N}_k+ b} ( \bar{N}_k \bar{\vec{\theta}}_k + b \vec{a}_0)
$$

$$
\beta_k = b + \bar{N}_k
$$

Should it be $\vec{s}_k$ here instead of $\vec{s}$?

$$
\vec{\sigma}_k = \vec{s} + \frac{1}{2} \text{diag} (\bar{N}_k \bar{\vec{V}}_k + \frac{b \bar{N}_k}{b + \bar{N}_k} (\bar{\vec{\theta}}_k - \vec{a}_0) (\bar{\vec{\theta}}_k - \vec{a}_0^T))
$$

$$
\nu_k = \nu + \frac{1}{2} \bar{N}_k
$$


$$
\alpha_k = \alpha_0 + \bar{N}_k
$$

3. Update the individual posterior parameters $\boldsymbol{\theta}_{kn}$, $\mathbf{A}_{kn}$ and $f_{kn}$ by obtaining a quadratic approximation of the function $l_{kn}(\vec{h})$ with respect to $\vec{h}$:

$$
l_{kn}(\vec{h}) = p(\textbf{x}_n | \vec{h}, M_k) \mathcal{N}(\vec{h} | \mathbb{E}[\mu_k], \mathbb{E}[T_k]^{-1})
$$
