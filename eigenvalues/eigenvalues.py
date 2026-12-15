import numpy as np

def calculate_eigenvalues(matrix: list) -> np.ndarray:
    """
    Returns a sorted NumPy array of real eigenvalues.
    """
    x = np.array(matrix)

    return np.sort(np.linalg.eigvals(x).real)