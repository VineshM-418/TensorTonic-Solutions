import numpy as np

def bernoulli_pmf_and_moments(x: list, p: float) -> dict:
    """
    Returns a dictionary with pmf, mean, and variance.
    """
    
    x_arr = np.asarray(x)
    probs = np.array([1.0 - p, p])
    return {"pmf": probs[x_arr], "mean": p, "variance": p * (1.0 - p)}