# Linear Regression Implementation – AI Project

This project includes a custom implementation of the Linear Regression algorithm and a comparison with `scikit-learn`'s implementation, using the California Housing dataset.

## Files
- `linear_regression.py`: Custom `LinearRegression` class using NumPy.
- `test_lr.py`: Runs experiments for:
  - **Question 3.1**: Single evaluation using a fixed train/test split (`random_state=42`)
  - **Question 3.2**: Repeated evaluation (20 runs) using the custom model
  - **Question 3.3**: Same experiment using `sklearn`'s `LinearRegression`

## Requirements
- Python ≥ 3.7
- NumPy
- scikit-learn

You can install required packages with:
```bash
pip install numpy scikit-learn
```

## How to Run

1. Make sure both files (`linear_regression.py` and `test_lr.py`) are in the same directory.
2. Open a terminal and run:
```bash
python test_lr.py
```

You will see printed RMSE results for all 3 questions.
