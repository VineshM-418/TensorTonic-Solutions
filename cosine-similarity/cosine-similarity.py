import numpy as np

def cosine_similarity(a: list, b: list) -> float:
    """
    Returns the cosine similarity as a Python float.
    """

    a = np.array(a)
    b = np.array(b)

    numerator = np.sum(np.dot(a,b))
    mod_a = np.sqrt(np.sum(a**2))
    mod_b = np.sqrt(np.sum(b**2))

    if not mod_a or not mod_b :return 0.0

    return numerator/(mod_a * mod_b)