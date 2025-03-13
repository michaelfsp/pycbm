# Exceedance probabilities

## Exceedance probability
A useful model selection metric is the exceedance probability {cite}`Stephan2009`. The exceedance probability of the $k$-th model, $\phi_k$, is defined as the probability that the model $M_k$ is more likely than any of the other models in the considered model space {cite}`Piray2019`:

$$
\phi_k = \mathrm{Prob}(m_k > m_j | \boldsymbol \alpha), \quad \forall j \neq k
$$

In `pycbm` the exceedance probability is through a closed form expression for the cases when number of models $K$ is equal to 2 and by sampling when $K>2$. Refer to `pycbm.exceedance` for implementation details.

## Protected exceedance probability
The protected exceedance probability is a more robust model selection measure as it corrects the exceedance probability by taking into account the possibility that any differences between models are merely due to chance, and has been introduced in {cite:t}`Rigoux2014a`. The protected exceedance probability of the $k$-th model, $\tilde{\phi}_k$ is given by {cite}`Piray2019`:

$$
\tilde{\phi}_k = \phi_k \bigl(1 - P_0\bigr) + \frac{1}{K} P_0
$$

, where 

$$
P_0 = \frac{1}{1 + \exp\bigl(L - L_0\bigr)}
$$

, with $L$ as the evidence lower bound (ELBO). $L_0$ corresponds to the ELBO under the null hypothesis that there is no difference in model frequencies, which in `pycbm` is obtained by rerunning the HBI algorithm and computing the ELBO when taking the limit $\boldsymbol \alpha_0 \to +\infty$, i.e:

$$
\forall k \in \{1,\dots,n\}, \quad \alpha_{0,k} \to \infty
$$

See `pycbm.hbi.cbm_hbi_null` for implementation details.

**References**
```{eval-rst}
.. bibliography:: refs.bib
    :filter: docname in docnames
```
