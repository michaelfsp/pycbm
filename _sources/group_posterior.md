# Group posteriors and statistical testing of parameter values

## Posterior over group parameters
After fitting of the data to the approximate probabilistic model one might be interested in characterizing the posterior over group parameters' mean value $p(\boldsymbol\mu_k \mid \mathbf{X})$. This can be approximated by a closed form solution {cite}`Piray2019`, and is reproduced here:

$$
\begin{aligned}
p\bigl(\boldsymbol{\mu}_k \mid \mathbf X\bigr) &\approx
\int q\bigl( \boldsymbol{\mu}_k, \boldsymbol{\tau}_k \bigr) \mathrm{d} \boldsymbol{\tau}_k \\
&= \int \mathcal{N}\bigl(\boldsymbol{\mu}_k \mid \mathbf{a}_k,\bigl(\beta_k\boldsymbol{\tau}_k\bigr)^{-1}\bigr)
    \mathcal{G}\bigl(\boldsymbol{\tau}_k \mid \nu_k,\boldsymbol{\sigma}_k\bigr)\mathrm{d}\boldsymbol{\tau}_k \\
&= \mathcal{St}\bigl(\boldsymbol{\mu}_k \mid \mathbf{a}_k,\boldsymbol{\eta}_k,n_k\bigr)
\end{aligned}
$$

, where:
- $\mathcal{St}$ is the Student's t distribution
- $n_k = 2\nu_k = 2v + \bar{N}_k$ as the parameter defining the degrees of freedom for the Student's t distribution
- $\boldsymbol \eta_k = \nu_k \beta_k \boldsymbol \sigma_k^{-1}$ as the inverse-scale parameter for the Student's t distribution

The posterior distribution over the mean of $i$-th group parameter of the $k$-th model can be written as {cite}`Piray2019`:

$$
p(\mu_{ki} \mid \mathbf X) = \mathcal{St} \biggl( \frac{\mu_{ki} - a_{ki}}{s_{ki} / \sqrt{n_k}} \biggm| n_k \biggr)
$$

, where $s_{ki} = \sqrt{\frac{2}{\beta_k} \sigma_{ki}}$ (see [HBI's group parameter posterior update step](hbi_algorithm.md#update-estimates-of-the-posterior-over-group-parameters)).

## Statistical testing of parameter values
From the marginal distribution for population-level group parameters it is possible to derive a signficance test against a specific value. For example, if a given parameter's 95% credible interval does not include 0, then that parameter is considered to be significantly different from 0 a $P < 0.05$ {cite}`Piray2019`.

**References**
```{eval-rst}
.. bibliography:: refs.bib
    :filter: docname in docnames
```
