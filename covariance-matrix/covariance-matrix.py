import numpy as np

def covariance_matrix(X: list) -> np.ndarray:
    """
    Returns the covariance matrix as a NumPy array.
    """
    X = np.asarray(X)

    N = X.shape[0]

    x_mean = np.mean(X,axis=0)

    x_bar = X - x_mean

    return (x_bar.T @ x_bar )/(N - 1)