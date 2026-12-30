<p align="center">
  <img src="assets/banner.svg" alt="Linear regression from scratch on California Housing: predicted against actual house values for the test set, with a test RMSE of 0.728" width="100%">
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.9%2B-818cf8?style=flat-square&labelColor=0a0d1f&logo=python&logoColor=white">
  <img alt="NumPy" src="https://img.shields.io/badge/NumPy-least%20squares-22d3ee?style=flat-square&labelColor=0a0d1f&logo=numpy&logoColor=white">
  <img alt="scikit-learn" src="https://img.shields.io/badge/checked%20against-scikit--learn-34d399?style=flat-square&labelColor=0a0d1f&logo=scikitlearn&logoColor=white">
  <img alt="Tests" src="https://img.shields.io/badge/tests-8%20pytest-6366f1?style=flat-square&labelColor=0a0d1f&logo=pytest&logoColor=white">
</p>

A linear regression model written from scratch with NumPy, trained on the
[California Housing](https://scikit-learn.org/stable/datasets/real_world.html#california-housing-dataset)
dataset and compared with scikit-learn's `LinearRegression`. Both reach the same
error, down to the fourth decimal.

## Contents

- [How the model works](#how-the-model-works)
- [Results](#results)
- [Run it](#run-it)
- [Project layout](#project-layout)

## How the model works

Each of the 20,640 rows is a census district in California with 8 features
(median income, house age, average rooms, average bedrooms, population, average
occupancy, latitude, longitude). The target is the median house value, in units
of 100,000 USD.

The model predicts

$$\hat{y} = \mathbf{w}^\top \mathbf{x} + b$$

and picks $\mathbf{w}$ and $b$ that minimise the squared error on the training
set. Adding a column of ones to $X$ folds the bias into one parameter vector
$\theta = [\mathbf{w};\ b]$, and the best $\theta$ is the solution of the
Normal Equation:

$$\theta = (X^\top X)^{-1} X^\top \mathbf{y}$$

`fit()` gets that solution with `np.linalg.lstsq`, which solves the same
least-squares problem without inverting $X^\top X$. That keeps it numerically
stable, and it still gives an answer when two features are collinear and
$X^\top X$ has no inverse.

The class has three methods:

| Method | What it does |
| --- | --- |
| `fit(X, y)` | Solves for `w` and `b`. `X` must be 2D and `y` 1D with the same number of rows. |
| `predict(X)` | Returns `X @ w + b`. Raises if the model is not trained or the feature count differs. |
| `evaluate(X, y)` | Returns the predictions and the mean squared error. |

## Results

All splits keep 70% of the rows for training and 30% for testing. Errors are
RMSE, in units of 100,000 USD.

**One split** (`random_state=42`)

| Set | RMSE |
| --- | ---: |
| Train | 0.7234 |
| Test | 0.7284 |

**20 splits** (`random_state` 0 to 19)

| Model | Mean RMSE | Std |
| --- | ---: | ---: |
| This implementation | 0.7299 | 0.0075 |
| scikit-learn `LinearRegression` | 0.7299 | 0.0075 |

The two models solve the same problem, so they learn the same weights and the
results match. A typical prediction is off by about 73,000 USD. Train and test error
are almost equal, so the model is not overfitting: a straight line is simply too
simple for house prices.

The banner plots a sample of the test set from the `random_state=42` split. The
column of points at 5 comes from the dataset itself, where house values are
capped at 500,000 USD.

## Run it

```bash
pip install -r requirements.txt

python test_lr.py   # the three experiments above
pytest              # unit tests for the model
```

`test_lr.py` downloads the dataset through scikit-learn the first time it runs
and caches it in `~/scikit_learn_data`.

The unit tests in `test_linear_regression.py` use small synthetic data, so they
run offline in under a second. They check that the model recovers known weights,
matches scikit-learn, handles collinear features and rejects inputs with the
wrong shape.

## Project layout

```
linear_regression.py         the LinearRegression class
test_lr.py                   the experiments: one split, 20 splits, scikit-learn
test_linear_regression.py    pytest unit tests
requirements.txt             numpy, scikit-learn, pytest
assets/banner.svg            the banner above
```

<br>

<p align="center">
  <sub>Made by <a href="https://github.com/kotsarakos"><b>Konstantinos Kotsaras</b></a> · <a href="https://kotsaras.dev">kotsaras.dev</a></sub>
</p>
