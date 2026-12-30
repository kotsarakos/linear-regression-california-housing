import numpy as np
import pytest
from sklearn.linear_model import LinearRegression as SklearnLinearRegression

from linear_regression import LinearRegression


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 4))
    y = X @ np.array([1.5, -2.0, 0.5, 3.0]) + 4.0 + rng.normal(scale=0.1, size=200)
    return X, y


def test_recovers_exact_weights():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(50, 3))
    y = X @ np.array([1.0, 2.0, 3.0]) + 4.0
    model = LinearRegression()
    model.fit(X, y)
    np.testing.assert_allclose(model.w, [1.0, 2.0, 3.0], atol=1e-8)
    assert model.b == pytest.approx(4.0)


def test_matches_sklearn(data):
    X, y = data
    ours = LinearRegression()
    ours.fit(X, y)
    ref = SklearnLinearRegression().fit(X, y)
    np.testing.assert_allclose(ours.w, ref.coef_, atol=1e-8)
    assert ours.b == pytest.approx(ref.intercept_)
    np.testing.assert_allclose(ours.predict(X), ref.predict(X), atol=1e-8)


def test_evaluate_returns_mse(data):
    X, y = data
    model = LinearRegression()
    model.fit(X, y)
    y_hat, mse = model.evaluate(X, y)
    assert mse == pytest.approx(np.mean((y_hat - y) ** 2))


def test_collinear_features_still_fit(data):
    # A duplicated column makes X^T X singular; inverting it used to crash
    X, y = data
    X_dup = np.hstack([X, X[:, :1]])
    model = LinearRegression()
    model.fit(X_dup, y)
    ref = SklearnLinearRegression().fit(X_dup, y)
    np.testing.assert_allclose(model.predict(X_dup), ref.predict(X_dup), atol=1e-8)


def test_evaluate_rejects_column_vector_y(data):
    # A (n, 1) y used to broadcast against the (n,) predictions and give a wrong MSE
    X, y = data
    model = LinearRegression()
    model.fit(X, y)
    with pytest.raises(ValueError):
        model.evaluate(X, y.reshape(-1, 1))


def test_predict_before_fit_raises():
    with pytest.raises(ValueError, match="not trained"):
        LinearRegression().predict(np.zeros((1, 2)))


def test_fit_rejects_bad_shapes():
    with pytest.raises(ValueError):
        LinearRegression().fit(np.zeros(5), np.zeros(5))
    with pytest.raises(ValueError):
        LinearRegression().fit(np.zeros((5, 2)), np.zeros(4))


def test_predict_rejects_wrong_feature_count(data):
    X, y = data
    model = LinearRegression()
    model.fit(X, y)
    with pytest.raises(ValueError, match="mismatch"):
        model.predict(X[:, :2])
