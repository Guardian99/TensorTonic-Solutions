import numpy as np
import math
from collections.abc import Iterable

def sigmoid(x: list | float) -> np.ndarray | float:
    """
    Returns the sigmoid value for a scalar or each element of a list.
    """
    # Write code here
    if isinstance(x, (int, float)):
        return float(1 / (1 + np.exp(-x)))
    
    arr = np.asarray(x, dtype=float)
    return 1 / (1 + np.exp(-arr))