import numpy as np

def bernoulli_pmf_and_moments(x: list, p: float) -> dict:
    """
    Returns a dictionary with pmf, mean, and variance.
    """
    x = np.array(x)


    return {
        "pmf": [p if i == 1 else (1-p) for i in x], 
        "mean": p, 
        "variance": p * (1-p)
    }