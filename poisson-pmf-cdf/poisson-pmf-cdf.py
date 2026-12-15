import math

def poisson_pmf_cdf(lam: float, k: int) -> dict:
    """
    Returns a dictionary with pmf and cdf.
    """
    pmf = 0
    cdf = 0

    for i in range(k + 1):

        if i == k :
            pmf = math.exp(-lam) * math.pow(lam,k) / math.factorial(k)
            cdf += pmf

        else:

            cdf += math.exp(-lam) * math.pow(lam,i) / math.factorial(i)


    return  {"pmf": pmf, "cdf": cdf}