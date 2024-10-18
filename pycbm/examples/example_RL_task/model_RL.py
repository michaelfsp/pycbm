import numpy as np
import numba


def model_RL(parameters, subj):
    # Extract normally-distributed alpha and beta from parameters
    nd_alpha = parameters[0]
    alpha = 1 / (
        1 + np.exp(-nd_alpha)
    )  # alpha (transformed to be between zero and one)

    nd_beta = parameters[1]
    beta = np.exp(nd_beta)

    # Unpack data from subj
    actions = subj["actions"]  # 1 for action=1 and 2 for action=2
    outcome = subj["outcome"]  # 1 for outcome=1 and 0 for outcome=0

    # Number of trials
    T = len(outcome)

    njit = True
    if njit:
        loglik = sumlogsoftmax(T, actions, outcome, alpha, beta)

    else:
        # Initialize Q-values for both actions
        q = np.zeros(2)  # Q-value for both actions initialized at 0

        # Initialize probability of choice as NaNs; will be filled below
        p = np.full(T, np.nan)

        for t in range(T):
            # Probability of action 1 (equivalent to the softmax function)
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
            delta = o - q[a - 1]  # Adjusted index for Python (zero-based indexing)
            # Update Q-value for the taken action
            q[a - 1] += alpha * delta  # Adjusted index for Python

        # Calculate log-likelihood
        loglik = np.sum(
            np.log(p + np.finfo(float).eps)
        )  # np.finfo(float).eps is used instead of MATLAB's eps
    return loglik


@numba.njit
def sumlogsoftmax(T, actions, outcome, alpha, beta):
    epsilon = 1e-16
    # Initialize Q-values for both actions
    q = np.zeros(2)  # Q-value for both actions initialized at 0

    # Initialize probability of choice as NaNs; will be filled below
    p = np.full(T, np.nan)

    for t in range(T):
        # Probability of action 1 (equivalent to the softmax function)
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
        delta = o - q[a - 1]  # Adjusted index for Python (zero-based indexing)
        # Update Q-value for the taken action
        q[a - 1] += alpha * delta  # Adjusted index for Python

    # Calculate log-likelihood
    loglik = np.sum(np.log(p + epsilon))
    return loglik
