import numpy as np

def bootstrap_mean(x: list, n_bootstrap: int = 1000, ci: float = 0.95, seed: int = 0) -> dict:
    """
    Returns a dictionary with bootstrap_mean, lower, and upper.
    """

    x = np.asarray(x)
    rng = np.random.default_rng(seed=seed)

    n = len(x)

    b_samples = rng.choice(x,(n_bootstrap,n ),replace=True)

    xb = np.mean(b_samples,axis=1)

    xb_mean = np.mean(xb) 
    

    i = (1 - ci )/2
    
    lower = np.percentile(xb,i * 100)
    upper = np.percentile(xb,(i+ci)  * 100)

    return {"bootstrap_mean": xb_mean, "lower": lower, "upper": upper}