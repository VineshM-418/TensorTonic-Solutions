import numpy as np

def sample_var_std(x: list) -> dict:
    """
    Returns a dictionary with variance and standard_deviation.
    """

    x = np.array(x)
    x_ = np.mean(x)

    c = x - x_

    sq = np.sum(c**2)
    var = sq/(len(x) -1)

    std = np.sqrt(var)

    return  {"variance": var, "standard_deviation": std}