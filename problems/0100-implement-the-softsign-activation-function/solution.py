def softsign(x: float) -> float:
    """
    Implements the Softsign activation function.

    Args:
        x (float): Input value

    Returns:
        float: The Softsign of the input
    """
    # Your code here
    result = x/(1+((x*x))**(1/2))
    return round(result, 4)