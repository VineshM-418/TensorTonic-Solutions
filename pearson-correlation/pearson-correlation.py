import numpy as np

def pearson_correlation(X: list) -> np.ndarray:
    """
    Returns the correlation matrix as a NumPy array.
    """
    x = np.asarray(X)
    cov = (x - np.mean(x,axis=0)).T @ (x - np.mean(x,axis=0)) / (x.shape[0] - 1)
    sig = np.sqrt(np.diag(cov))

    return cov / np.outer(sig,sig)