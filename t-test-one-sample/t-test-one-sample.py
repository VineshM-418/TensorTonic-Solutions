import numpy as np

def t_test_one_sample(x: list, mu0: float) -> float:
    """
    Returns the t-statistic as a float.
    """
    
    x = np.asarray(x)
    n = len(x)
    s = np.std(x,ddof=1)

    return (np.mean(x)- mu0)/(s/np.sqrt(n))