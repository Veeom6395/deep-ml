
import numpy as np

def divide_on_feature(X, feature_i, threshold):
    # Get the values of the selected feature
    feature_values = X[:, feature_i]

    # Create two subsets using boolean masking
    X_1 = X[feature_values >= threshold]
    X_2 = X[feature_values < threshold]

    return [X_1, X_2]
