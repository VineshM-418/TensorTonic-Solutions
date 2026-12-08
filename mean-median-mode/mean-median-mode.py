from collections import Counter
import numpy as np

def mean_median_mode(x: list) -> dict:
    """
    Returns a dictionary with mean, median, and mode.
    """
    c = Counter(x)
    x = np.array(x)
  
    print(c.most_common(1))
    mode = sorted(c.most_common(1)),key= lambda x : x[0])[0][0]

    return {
        "mean":np.mean(x),
        "median":np.median(x),
        "mode":mode
    }