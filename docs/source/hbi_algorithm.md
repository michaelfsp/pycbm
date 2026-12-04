# HBI algorithm

## Inference

We want to compute $p(\mathbf{H}, \mathbf{Z}, \boldsymbol{\mu}, \boldsymbol{\tau}, \mathbf{m} \mid \mathbf{X})$. However, because this is intractable for our probabilistic model, we will employ an approximation to this posterior:

$$
q(\mathbf{H}, \mathbf{Z}, \boldsymbol{\mu}, \boldsymbol{\tau}, \mathbf{m}) \approx
p(\mathbf{H}, \mathbf{Z}, \boldsymbol{\mu}, \boldsymbol{\tau}, \mathbf{m} \mid \mathbf{X})
$$

We use a mean-field approach assuming the posterior can be factorized as:

$$
q(\mathbf{H}, \mathbf{Z}, \boldsymbol{\mu}, \boldsymbol{\tau}, \mathbf{m}) = q(\mathbf{H}, \mathbf{Z})q(\boldsymbol{\mu}, \boldsymbol{\tau}, \mathbf{m})
$$

The posterior $q(\boldsymbol{\mu}, \boldsymbol{\tau}, \mathbf{m})$ can be further factorized into terms that only depend that only depend on $\boldsymbol \mu$ and $\boldsymbol \tau$ and terms that only depend on $\mathbf{m}$:

$$
q(\boldsymbol{\mu}, \boldsymbol{\tau}, \mathbf{m}) = q(\boldsymbol{\mu}, \boldsymbol{\tau})q(\mathbf{m})
$$

Hence the approximate posterior can be factorized in three components:

$$
q(\mathbf{H}, \mathbf{Z}, \boldsymbol{\mu}, \boldsymbol{\tau}, \mathbf{m}) = q(\mathbf{H}, \mathbf{Z})q(\boldsymbol{\mu}, \boldsymbol{\tau})q(\mathbf{m})
$$

which are given by (see {cite}`Piray2019` for derivation details):

$$
\begin{align*}
q(\mathbf H, \mathbf Z) &= \prod_k \prod_n r_{kn}^{z_{kn}} \mathcal{N}(\mathbf h_{kn} | \boldsymbol \theta_{kn}, \mathbf A_{kn}^{-1})^{z_{kn}} \\
q(\boldsymbol \mu, \boldsymbol \tau) &= \prod_k \mathcal{N}(\boldsymbol \mu_k | \mathbf{a}_k, \text{diag}(\beta_k \boldsymbol \tau_k)^{-1}) \mathcal{G}(\boldsymbol \tau_k | \nu_k, \boldsymbol \sigma_k) \\
q(\mathbf m) &= \text{Dir}(\mathbf{m} | \boldsymbol{\alpha})
\end{align*}
$$

where:
- $0 \leq r_{kn} \leq 1$ is the responsibility of model $k$ for subject $n$
- $\boldsymbol \theta_{kn}$ is the mean and $\mathbf A_{kn}$ the precision, respectively, of subject level Gaussian distribution of parameter value estimates
- $\nu_k$ and $\beta_k$ are scalars
- $\mathbf{a}_k$, $\boldsymbol \tau_k$ and $\boldsymbol \sigma_k$ are vectors of length $D_k$
- $\mathcal{N}$ and $\mathcal{G}$ are the Gaussian and Gamma distributions, respectively
- $\mathcal{G}(\boldsymbol \tau_k | \nu_k, \boldsymbol \sigma_k) = \prod_{i=1}^{D_k} \mathcal{G}(\tau_{ki} \mid \nu_{k}, \sigma_{ki})$
- $\boldsymbol \alpha$ is a vector of length $K$

## Algorithm
After initialization, the HBI algorithm iterates over four main steps until convergence:
1. Compute population level summary statistics
2. Update estimates of the posterior over group parameters
3. Update estimates of the posterior over each individual's parameters
4. Update estimates of responsibility of each model in generating each individual data.

### Steps

#### 0. Initialize

##### 0.1 Initialize variables
- Initialize $\theta_{kn}$ and $A_{kn}$ by fitting all models separately to all subjecs with some initial prior (see NHI; `cbm_lap` for implementation details).
- Initilialize responsibilities $r_{kn}$ for all subjects and models (see `cbm_hbi_init` for implementation details). The default procedure is to set all $r_{kn} = 1$, i.e. as if $z_{kn} = 1$ for all $z_{kn}$. Alternatively, it is also possible to use a variational approach to estimating the posterior belief $q(m_i = k \mid \mathbf x_i)$ that model $k$ generated the data for the $i$th subject (see option `'cluster_r'` in `cbm_hbi_config` and `init_cluster_r` for implementation details).

##### 0.2 Set hyperparameters
(See `cbm_hbi_init` for implementation details)
- Set $\boldsymbol{\alpha}_0 = \mathbf{1}_k$
- Set the prior means for each model's parameters to zero: $\mathbf{a}_{0k} = \mathbf{0}_{D_k}$, where $D_k$ is the number of parameters, i.e. dimensionality, of model $k$
- Set parameters $b$ and $v$ to reflect the assumption that priors account for one sample:

    $$
    b = 1\\
    v = \frac{1}{2}
    $$

- Set parameter $s$ to have a small positive value in order to let $\boldsymbol{\sigma}_k$ be driven dominantly by data. The default is $s = 0.01$. This ensures that if a model "loses", i.e. takes no responsibility, then it's parameters converge with very small variance to the prior parameter means $\textbf{a}_{0k}$

#### 1. Calculate population level summary statistics
(See `hbi_sumstats` for implementation details.)

Compute:

- number of subjects explained by model $k$

$$
\bar{N}_k = \sum_{n} r_{kn}
$$

- population level parameter mean for model $k$

$$
\bar{\boldsymbol{\theta}}_k = \frac{1}{\bar{N}_k} \sum_n r_{kn}\boldsymbol{\theta}_{kn}
$$

- population level parameter variances for model $k$

$$
\bar{\mathbf{V}}_k = \frac{1}{\bar{N}_k} \sum_n r_{kn} (\boldsymbol\theta_{kn} \boldsymbol\theta_{kn}^\top - \bar{\boldsymbol\theta}_k \bar{\boldsymbol\theta}_k^\top + \mathbf A_{kn}^{-1})
$$

#### 2. Update estimates of the posterior over group parameters
(See `hbi_qmutau` for implementation details and `hbi_qm` for the implementation details of the $\alpha$ update.)

Update the parameters of $q(\boldsymbol{\mu}, \boldsymbol{\tau}, \mathbf{m})$ for all models:

$$
\mathbf{a}_k = \frac{1}{\bar{N}_k+ b} ( \bar{N}_k \bar{\boldsymbol{\theta}}_k + b \mathbf{a}_{0k})
$$

$$
\beta_k = b + \bar{N}_k
$$

$$
\boldsymbol{\sigma}_k = \mathbf{s} + \frac{1}{2} \operatorname{diag} \left(\bar{N}_k \bar{\mathbf{V}}_k + \frac{b \bar{N}_k}{b + \bar{N}_k} (\bar{\boldsymbol{\theta}}_k - \mathbf{a}_{0k}) (\bar{\boldsymbol{\theta}}_k - \mathbf{a}_{0k}^\top)\right)
$$

$$
\nu_k = v + \frac{1}{2} \bar{N}_k
$$


$$
\alpha_k = \alpha_{0k} + \bar{N}_k
$$

#### 3. Update parameters of the posterior over each individual's parameters
(See `hbi_qhquad` for implementation details.)

Update the individual posterior parameters $\boldsymbol{\theta}_{kn}$, $\mathbf{A}_{kn}$ and $f_{kn}$ by obtaining a quadratic approximation of the joint density of the data and parameters $\ell_{kn}(\mathbf{h})$:


$$
\ell_{kn}(\mathbf{h}) = p(\mathbf{x}_n \mid \mathbf{h}, M_k) \mathcal{N}(\mathbf{h} \mid \mathbb{E}[\boldsymbol\mu_k], \mathbb{E}[\mathbf T_k]^{-1})
$$

where $\mathbb{E}[\boldsymbol\mu_k] = \mathbf a_k$ and $\mathbb E[\mathbf T_k]^{-1} = \frac{1}{\nu_k} \operatorname*{diag} (\boldsymbol \sigma_k)$.

$$
\ell_{kn}(\mathbf{h}) \approx f_{kn} \exp\left(-\frac{1}{2} (\mathbf{h}_{kn} - \boldsymbol{\theta}_{kn})^\top \mathbf{A}_{kn} (\mathbf{h}_{kn} - \boldsymbol{\theta}_{kn}) \right)
$$

Using the Laplace approximation (see above) we can compute the parameters of the approximation as in NHI:

$$
\boldsymbol{\theta}_{kn} = \operatorname*{arg\,max}_{\mathbf{h}} \ln \ell_{kn}(\mathbf{h})
$$

$$
\mathbf{A}_{kn} = -\nabla \nabla \ln \ell_{kn}(\mathbf{h}) \rvert_{\mathbf{h}=\boldsymbol{\theta}_{kn}}
$$

$$
f_{kn} = \ell_{kn}(\boldsymbol \theta_{kn})
$$

#### 4. Update the model responsibilities:

$$
r_{kn} = \frac{\rho_{kn}}{\sum_{j=1}^{K} \rho_{jn}},
$$

with

$$
\ln \rho_{kn} = \ln f_{kn} + \frac{1}{2} D_k \ln 2\pi - \frac{1}{2} \ln |\mathbf{A}_{kn}| + \lambda_k + \mathbb{E}[\ln m_k]
$$
$$
\lambda_k = \frac{D_k}{2} \left( \Psi(\nu_k) - \ln \nu_k - \frac{1}{\beta_k} \right)
$$

By the properties of the Dirichlet distribution:

$$
\mathbb{E}[\ln m_k] = \Psi(\alpha_k) - \Psi\left(\sum_{k=1}^K \alpha_k \right)
$$

where $\Psi$ is the digamma function, the logarithmic derivative of the gamma function:

$$
\Psi(a) = \frac{\mathrm{d}}{\mathrm{d}a} \ln \Gamma(a) = \frac{\Gamma'(a)}{\Gamma(a)}.
$$

#### 5. Check for convergence
(See `hbi_prog` for implementation details.)

Compute the change in normalized value of parameters between two consecutive iterations, $j-1$ and $j$, as a convergence measure:

$$
\hat{d} = \sqrt{\frac{1}{K} \sum_k \frac{1}{D_k} \sum_i^{D_k} \left(\hat{\theta}_{ki}^j - \hat{\theta}_{ki}^{j-1}\right)^2}
$$

where $\hat\theta^j_{ki}$ and $\bar V_{ki}$ are the $i$th element of the population parameter vectors $\bar{\boldsymbol{\theta}}_k$ and $\bar{\mathbf{V}}_k$ on the $j$th iteration (see step 1: calculate population level summary statistics):

$$
\hat{\theta}_{ki}^j = \frac{\overline{\theta}_{ki}}{\sqrt{\overline{V}_{ki}}}
$$

If $\hat d < \text{tolx}$ stop iteration, otherwise go to 1. Default value of covergence criterium is $\text{tolx}=0.01$. See `tolx` in `cbm_hbi_config`. Additionally a maximum number of iterations over the HBI loop can be defined as an additional stopping criterium. The default value is set to `50` iterations (see `maxiter` in `cbm_hbi_config`).

#### Diagnosing individual fits

Each HBI update tries the group-prior mean and the previous subject estimate as
starting points, in addition to any configured random starts. A failed start is
reported with the solver reason even when `verbose=False`, noting when another
start passed the fit checks. When no start passes the optimizer,
gradient and Hessian checks, HBI uses the group-prior mean and precision and
issues a runtime warning. The fit profile stores one-based
`(iteration, model, subject)` tuples in `prior_fallbacks`. After
`cbm_hbi_null`, `null_prior_fallbacks` records this information for the null fit.

For SciPy L-BFGS-B, the generic `tol` sets both the relative objective
tolerance and the gradient tolerance. A very tight gradient tolerance can
make the line search continue after changes in the objective become too small
to resolve numerically. To tune the two criteria independently, set `ftol`
and `gtol` in the optimizer configuration. pyCBM checks the returned
gradient against `tolgrad` and checks Hessian curvature separately.

### Computation dependency graph

```mermaid
:align: center
:caption: Computation dependency graph
graph TD

    %%{init: {"flowchart": {"defaultRenderer": "elk"}, "themeVariables": {"fontSize": "20px"}} }%%
    classDef hyperparam fill:#ffecec
    classDef q fill:#f9ffec

    %%"secondaryColor": "#FFCC00",
    %%"tertiaryColor": "#AA55EE"
    %%#ffffde #ECECFF #fff4dd#f96ECE

    subgraph hyperparameters
        a0k(["$$\vec{a_{0k}}$$"]):::hyperparam
        b([$$b$$]):::hyperparam
        v([$$v$$]):::hyperparam
        s(["$$\vec{s}$$"]):::hyperparam
        alpha0(["$$\vec{\alpha_0}$$"]):::hyperparam
    end

    thetabark("$$\vec{\bar{\theta}_k}$$")
    Vbark("$$\bar{V}_k$$")
    Nbark("$$\bar{N}_k$$")
    rkn("$$r_{kn}$$")
    thetakn("$$\vec{\theta_{kn}}$$")
    Akn("$$A_{kn}$$")

    thetakn --> thetabark
    rkn --> thetabark
    Nbark --> thetabark

    rkn --> Nbark

    Akn --> Vbark
    thetakn --> Vbark
    thetabark --> Vbark
    rkn --> Vbark
    Nbark --> Vbark

    ak("$$\vec{a_k}$$")
    betak($$\beta_k$$)
    sigmak("$$\vec{\sigma_k}$$")
    nuk("$$\nu_k$$")
    alphak("$$\alpha_k$$")

    Nbark --> ak
    b --> ak
    thetabark --> ak
    a0k --> ak

    b --> betak
    Nbark --> betak

    a0k --> sigmak
    thetabark --> sigmak
    b --> sigmak
    Nbark --> sigmak
    Vbark --> sigmak
    s --> sigmak

    v --> nuk
    Nbark --> nuk

    alpha0 --> alphak
    Nbark --> alphak

    lknh("$$\ell_{kn}(\vec{h})$$")

    ak --> lknh
    sigmak --> lknh
    nuk --> lknh
    
    lknh --> thetakn

    thetakn --> Akn
    lknh --> Akn

    rhokn("$$\rho_{kn}$$")

    rhokn --> rkn

    lknh --> rhokn
    thetakn --> rhokn
    Akn --> rhokn

    nuk --> rhokn
    betak --> rhokn
    alphak --> rhokn

    alphak --> qm
    
    nuk --> qmutau
    sigmak --> qmutau
    ak --> qmutau
    betak --> qmutau

    thetakn --> qHZ
    Akn --> qHZ
    rkn --> qHZ

    subgraph components["variational factors"]
        qmutau("$$q(\mu,\tau)$$"):::q
        qm("$$q(m)$$"):::q
        qHZ("$$q(H,Z)$$"):::q
    end
    qHZmutaum("$$q(H,Z,\mu,\tau,m)$$"):::q

    qm --> qHZmutaum
    qmutau --> qHZmutaum
    qHZ --> qHZmutaum

    classDef factors fill:#eee,stroke:#000,stroke-width:1px,color:#000
    class components factors
    class hyperparameters factors
```


**References**
```{eval-rst}
.. bibliography:: refs.bib
    :filter: docname in docnames
```
