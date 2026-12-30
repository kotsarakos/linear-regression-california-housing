import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from linear_regression import LinearRegression # my class
from sklearn.linear_model import LinearRegression as SklearnLinearRegression
from sklearn.metrics import mean_squared_error


def main():
    # Load dataset
    data = fetch_california_housing()
    X = data.data       # features(N x p)
    y = data.target     # output values


    # === Question 3.1: Single evaluation with random_state=42 ===
    # Split the dataset using random_state=42
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    # Train the custom model
    model = LinearRegression()
    model.fit(X_train, y_train)

    # Evaluate on test set
    _, mse_test = model.evaluate(X_test, y_test)
    rmse_test = np.sqrt(mse_test)

    # Evaluate the model on the training set
    _, mse_train = model.evaluate(X_train, y_train)
    rmse_train = np.sqrt(mse_train)

    # Print the results
    print("\n--- Question 3.1: Fixed split evaluation (random_state=42) ---")
    print(f"Train RMSE: {rmse_train:.4f}")
    print(f"Test RMSE: {rmse_test:.4f}")


    # === Question 3.2: 20 repetitions with my LinearRegression ===
    # Perform the training and evaluation 20 times using different random seeds
    rmse_values = []

    for seed in range(20):
        # Split data 
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=seed)

        # Create and train model
        model = LinearRegression()
        model.fit(X_train, y_train)

        # Evaluate only on test set
        _, mse_test = model.evaluate(X_test, y_test)
        rmse_test = np.sqrt(mse_test)

        rmse_values.append(rmse_test)

    # Calculation of the mean and standard deviation of the RMSE
    rmse_values = np.array(rmse_values)
    mean_rmse = np.mean(rmse_values)
    std_rmse = np.std(rmse_values)

    print(f"\n--- Results from 20 repetitions: My LinearRegression ---")
    print(f"Mean RMSE: {mean_rmse:.4f}")
    print(f"Standard Deviation of RMSE: {std_rmse:.4f}")


    # === Question 3.3: 20 repetitions with sklearn LinearRegression ===
    rmse_sklearn = []

    for seed in range(20):
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=seed)

        model = SklearnLinearRegression()
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        rmse_sklearn.append(rmse)

    # Calculation of the mean and standard deviation of the RMSE
    rmse_sklearn = np.array(rmse_sklearn)
    mean_sklearn = np.mean(rmse_sklearn)
    std_sklearn = np.std(rmse_sklearn)

    print("\n--- Results from 20 repetitions: SklearnLinearRegression ---")
    print(f"Mean RMSE: {mean_sklearn:.4f}")
    print(f"Standard Deviation: {std_sklearn:.4f}")


if __name__ == "__main__":
    main()
