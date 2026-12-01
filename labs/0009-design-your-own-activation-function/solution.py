# --- cell 1 ---
import numpy as np

def activation(x):
    '''
    Apply ReLU activation function element-wise.

    Args:
        x: numpy array of any shape (raw neuron outputs)

    Returns:
        numpy array of same shape (activated outputs)
    '''

    result = np.maximum(0, x)

    return result