import numpy as np

# from scipy.linalg import block_diag
import numba


def model_hybrid(params, data):
    choice1 = data["choice1"]
    # transit = data["transit"]
    state2 = data["state2"]
    choice2 = data["choice2"]
    outcome = data["outcome"]
    return _model_hybrid(params, choice1, state2, choice2, outcome)


@numba.njit
def _model_hybrid(params, choice1, state2, choice2, outcome):
    fxu = lambda t: 1.0 / (1.0 + np.exp(-t))
    fxp = lambda t: np.exp(t)

    alpha1 = fxu(params[0])
    alpha2 = fxu(params[1])
    lambda_ = fxu(params[2])
    tau = fxp(params[3])
    weight = fxu(params[4])
    phi = params[5]
    beta = fxp(params[6])

    # %-------------------------
    b = np.array([tau * weight, tau * (1.0 - weight), phi, beta])

    # %%
    # unpack data
    # a1v = data["choice1"]
    # a2v = data["choice2"]
    # rv = data["outcome"]
    # s2v = data["state2"]
    a1v = choice1
    a2v = choice2
    rv = outcome
    s2v = state2

    missed = (a1v == 0) | (a2v == 0) | (rv == 0)
    # a1v[missed] = []
    # a2v[missed] = []
    # rv[missed] = []
    # s2v[missed] = []
    a1v = a1v[~missed]
    a2v = a2v[~missed]
    rv = rv[~missed]
    s2v = s2v[~missed]
    rv = np.where(rv == 2, 0, rv)

    T = len(rv)
    n = np.zeros((3, 2))
    QTD = np.zeros((3, 2))
    QMB = np.zeros(2)
    rep = np.zeros(2)

    xQTD1 = np.full(T, np.nan)
    xQTD2 = np.full(T, np.nan)
    xQMB = np.full(T, np.nan)
    xrep = np.full(T, np.nan)

    for t in range(T):
        s2 = s2v[t] - 1  # convert to zero-indexed
        a1 = a1v[t] - 1  # convert to zero-indexed
        a2 = a2v[t] - 1  # convert to zero-indexed

        # TODO: check nota1 and nota2
        nota1 = 3 - a1 - 2
        nota2 = 3 - a2 - 2
        # breakpoint()
        xQTD1[t] = QTD[0, a1] - QTD[0, nota1]
        xQTD2[t] = QTD[s2, a2] - QTD[s2, nota2]
        xQMB[t] = QMB[a1] - QMB[nota1]
        xrep[t] = rep[a1] - rep[nota1]

        r = rv[t]

        # Update Q values
        delta1 = QTD[s2, a2] - QTD[0, a1]
        QTD[0, a1] += alpha1 * delta1

        delta2 = r - QTD[s2, a2]
        QTD[s2, a2] += alpha2 * delta2
        QTD[0, a1] += alpha1 * lambda_ * delta2

        # update transition probabilities
        n[s2, a1] += 1
        # transition to sB follwoing aA plus sC following aB
        n1 = n[1, 0] + n[2, 1]
        # or vice versa, to sC following aA plus sB following aB
        n2 = n[2, 0] + n[1, 1]

        ptr = np.zeros((3, 2))
        if n1 > n2:
            ptr[1, 0] = 0.7
            ptr[2, 1] = 0.7
            ptr[2, 0] = 0.3
            ptr[1, 1] = 0.3
        elif n1 < n2:
            ptr[1, 0] = 0.3
            ptr[2, 1] = 0.3
            ptr[2, 0] = 0.7
            ptr[1, 1] = 0.7
        else:
            ptr[1, 0] = 0.5
            ptr[2, 1] = 0.5
            ptr[2, 0] = 0.5
            ptr[1, 1] = 0.5

        for aj in range(2):
            QMB[aj] = ptr[1, aj] * np.max(QTD[1, :]) + ptr[2, aj] * np.max(QTD[2, :])

        # Update repetition history
        rep.fill(0)
        rep[a1] = 1

    x = np.column_stack((xQMB, xQTD1, xrep))

    # X = np.block([[x], [xQTD2.reshape(-1, 1)]])
    # X = block_diag(x, xQTD2[:, np.newaxis])
    # X = np.block(
    #     [
    #         [x, np.zeros((x.shape[0], 1))],
    #         [np.zeros((xQTD2.size, x.shape[1])), xQTD2[:, np.newaxis]],
    #     ]
    # )
    x_with_zero_column = np.concatenate((x, np.zeros((x.shape[0], 1))), axis=1)
    zero_matrix = np.zeros((xQTD2.size, x.shape[1]))
    xQTD2_column = xQTD2[:, np.newaxis]

    X = np.concatenate(
        (
            x_with_zero_column,
            np.concatenate((zero_matrix, xQTD2_column), axis=1),
        ),
        axis=0,
    )

    # %----
    z = X * b
    f = 1.0 / (1.0 + np.exp(-np.sum(z, axis=1)))
    eps = 1e-16
    # eps = np.finfo(float).eps
    F = np.sum(np.log(f + eps))
    return F
