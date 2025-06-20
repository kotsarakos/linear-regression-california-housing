import numpy as np
import pandas as pd


class LinearRegression:

    # Initialize the parameters w and b
    def __init__(self):
        self.w = None  
        self.b = None  


    # Fits the linear regression model to the training data
    # by solving the normal equation to find weights (w) and bias (b)
    def fit(self, X, y):

        # numpy arrays for x, y
        X = np.asarray(X)
        y = np.asarray(y)

        # Check dimensions
        if X.ndim != 2 or y.ndim != 1 or X.shape[0] != y.shape[0]:
            raise ValueError("X must be 2D and y must be 1D with matching first dimension.")

        # Append a column of ones to X to account for the b term
        X_ext = np.hstack((X, np.ones((X.shape[0], 1))))

        # Compute parameters using the Normal Equation
        theta = np.linalg.inv(X_ext.T.dot(X_ext)).dot(X_ext.T).dot(y)

        # Split the parameter vector into weights and b term
        self.w = theta[:-1]  # All elements are the weights, apart from the last one 
        self.b = theta[-1]  # Last element is the b term


    # Returns predictions for the given input data using the learned weights and b term
    def predict(self, X):
        
        # Ensure the model has been trained
        if self.w is None or self.b is None:
            raise ValueError("Model is not trained.")

        # Convert input to numpy array
        X = np.asarray(X)

        # Check input shape matches the number of features
        if X.ndim != 2 or X.shape[1] != self.w.shape[0]:
            raise ValueError("Input shape mismatch with trained model.")

        # Return predictions
        return X.dot(self.w) + self.b


    # Evaluates the model by computing the mean squared error on the given data
    def evaluate(self, X, y):
        # Convert y to numpy array
        y = np.asarray(y)

        # Predict output
        y_hat = self.predict(X)

        # Compute Mean Squared Error (MSE)
        mse = ((y_hat - y) ** 2).mean()

        # Return predictions and MSE
        return y_hat, mse


