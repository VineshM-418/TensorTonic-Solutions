import numpy as np

def dropout(
    x: list,
    p: float = 0.5,
    rng: np.random.Generator = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns (output, dropout_pattern) as NumPy arrays matching the shape of x.
    """

    
    x = np.array(x)
    
    mask =  (1 / (1-p))* rng.binomial(1,1 - p,size=x.shape)


    return mask * x , mask