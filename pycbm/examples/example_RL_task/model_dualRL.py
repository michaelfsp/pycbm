import numpy as np
import jax.numpy as jnp


def model_dualRL(parameters, subj):
    # Extract parameters
    nd_alpha1 = parameters[0]  # normally-distributed alpha1
    alpha1 = 1 / (
        1 + np.exp(-nd_alpha1)
    )  # alpha1, transformed to be between zero and one

    nd_alpha2 = parameters[1]  # normally-distributed alpha2
    alpha2 = 1 / (
        1 + np.exp(-nd_alpha2)
    )  # alpha2, transformed to be between zero and one

    nd_beta = parameters[2]
    beta = np.exp(nd_beta)

    # Unpack data
    actions = subj["actions"]  # 1 for action=1 and 2 for action=2
    outcome = subj["outcome"]  # 1 for outcome=1 and 0 for outcome=0

    # Number of trials
    T = len(outcome)

    # Initialize Q-values for both actions
    q = np.zeros(2)  # Q-value for both actions initialized at 0

    # Initialize probability of choice as NaNs; will be filled below
    p = np.full(T, np.nan)

    for t in range(T):
        # Probability of action 1
        p1 = 1 / (1 + np.exp(-beta * (q[0] - q[1])))

        # Probability of action 2
        p2 = 1 - p1

        # Read info for the current trial
        a = actions[t]  # action on this trial
        o = outcome[t]  # outcome on this trial

        # Store probability of the chosen action
        if a == 1:
            p[t] = p1
        elif a == 2:
            p[t] = p2

        # Prediction error
        delta = o - q[a - 1]  # Adjust for zero-based indexing in Python

        # Decide which alpha to use based on the sign of the prediction error
        if delta >= 0:
            alpha = alpha1
        else:
            alpha = alpha2

        # Update Q-value for the taken action
        q[a - 1] += alpha * delta  # Adjust for zero-based indexing in Python

    # Calculate log-likelihood
    loglik = np.sum(
        np.log(p + np.finfo(float).eps)
    )  # Use np.finfo(float).eps as equivalent to MATLAB's eps
    return loglik


def model_dualRL_jax(parameters, subj):
    # Extract parameters
    nd_alpha1 = parameters[0]  # normally-distributed alpha1
    alpha1 = 1 / (
        1 + jnp.exp(-nd_alpha1)
    )  # alpha1, transformed to be between zero and one

    nd_alpha2 = parameters[1]  # normally-distributed alpha2
    alpha2 = 1 / (
        1 + jnp.exp(-nd_alpha2)
    )  # alpha2, transformed to be between zero and one

    nd_beta = parameters[2]
    beta = jnp.exp(nd_beta)

    # Unpack data
    actions = subj["actions"]  # 1 for action=1 and 2 for action=2
    outcome = subj["outcome"]  # 1 for outcome=1 and 0 for outcome=0

    # Number of trials
    T = len(outcome)

    # Initialize Q-values for both actions
    q = jnp.zeros(2)  # Q-value for both actions initialized at 0

    # Initialize probability of choice as NaNs; will be filled below
    p = jnp.full(T, jnp.nan)

    for t in range(T):
        # Probability of action 1
        p1 = 1 / (1 + jnp.exp(-beta * (q[0] - q[1])))

        # Probability of action 2
        p2 = 1 - p1

        # Read info for the current trial
        a = actions[t]  # action on this trial
        o = outcome[t]  # outcome on this trial

        # Store probability of the chosen action
        # if a == 1:
        #     # p = p.at[t].set(p1.item())
        #     # p = p.at[t].set(p1.astype(float))
        #     p1 = p1.reshape(())
        #     p = p.at[t].set(p1)
        # elif a == 2:
        #     # p = p.at[t].set(p2.item())
        #     # p = p.at[t].set(p2.astype(float))
        #     p2 = p2.reshape(())
        #     p = p.at[t].set(p2)

        p_chosen = jnp.where(a == 1, p1.reshape(()), p2.reshape(()))
        p = p.at[t].set(p_chosen)

        # Prediction error
        delta = o - q[a - 1]  # Adjust for zero-based indexing in Python

        # Decide which alpha to use based on the sign of the prediction error
        # if delta >= 0:
        #     alpha = alpha1
        # else:
        #     alpha = alpha2

        alpha = jnp.where(delta >= 0, alpha1, alpha2)

        # Update Q-value for the taken action
        # q = q.at[a - 1].set(
        #     (q[a - 1] + alpha * delta).item()
        # )  # Adjust for zero-based indexing in Python
        # q = q.at[a - 1].set(
        #     (q[a - 1] + alpha * delta)[0]
        # )  # Adjust for zero-based indexing in Python
        q = q.at[a - 1].set(
            (q[a - 1] + alpha * delta).reshape(())
        )  # Adjust for zero-based indexing in Python

    # Calculate log-likelihood
    loglik = jnp.sum(
        jnp.log(p + jnp.finfo(jnp.dtype(p)).eps)
    )  # Use np.finfo(float).eps as equivalent to MATLAB's eps
    return loglik
