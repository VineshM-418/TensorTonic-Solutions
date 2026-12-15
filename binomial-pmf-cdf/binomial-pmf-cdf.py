import math

def binomial_pmf_cdf(n: int, p: float, k: int) -> dict:
    """
    Returns a dictionary with pmf and cdf.
    """
    pdf = 0
    cdf = 0
    for i in range(k+1):
        
        if i == k:
            pdf = ( math.factorial(n)/( math.factorial(i) *  math.factorial(n-i))) *(p**(i))*(1-p)**(n-i)
            cdf += pdf

        else:
            cdf += ( math.factorial(n)/( math.factorial(i) *  math.factorial(n-i))) *(p**(i))*(1-p)**(n-i)

    return {"pmf": pdf, "cdf": cdf}        