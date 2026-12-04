import numpy as np


def fit_regression(X, y):
    # Вычисление оценок коэффициентов методом МНК
    coefficients = np.linalg.solve(X.T @ X, X.T @ y)

    return coefficients

def predict(X, coefficients):
    # Расчет предсказанных значений
    return X @ coefficients

def calculate_residuals(y, predicted):
    # Вычисление МНК-остатков
    return y - predicted