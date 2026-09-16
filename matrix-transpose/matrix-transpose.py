import numpy as np

def matrix_transpose(A: list) -> np.ndarray:
    """
    Returns the transposed matrix as a NumPy array.
    """

    n = len(A)
    m = len(A[0])

    transposed = np.zeros((m,n))

    for i in range(n):
        for j in range(m):

            transposed[j][i] = A[i][j]

    return transposed
