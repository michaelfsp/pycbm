from .model_hybrid import model_hybrid

def model_mb(params, data):
    fx = np.nan(7)
    ip = [2, 4 ,6, 7]
    fx[ip] = params
    fx[0] = -np.inf  # alpha1=0
    fx[2] = -np.inf  # lambda=0
    fx[4] = np.inf  # w=1
    F = model_hybrid(fx, data)
    return F
