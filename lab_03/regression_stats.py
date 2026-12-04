import numpy as np
from scipy.stats import t


def calculate_rss(residuals):
    # Остаточная сумма квадратов
    return np.sum(residuals ** 2)


def calculate_variance(X, residuals):
    # Оценка дисперсии случайной ошибки
    n, p = X.shape
    return calculate_rss(residuals) / (n - p)


def calculate_standard_error(X, residuals):
    # Стандартная ошибка регрессии
    return np.sqrt(calculate_variance(X, residuals))


def calculate_r_squared(y, residuals):
    # Коэффициент детерминации
    rss = calculate_rss(residuals)
    tss = np.sum((y - np.mean(y)) ** 2)

    return 1 - rss / tss


def calculate_covariance(X, residuals):
    # Ковариационная матрица коэффициентов
    variance = calculate_variance(X, residuals)

    return variance * np.linalg.inv(X.T @ X)


def calculate_coefficient_errors(X, residuals):
    # Стандартные ошибки коэффициентов
    covariance = calculate_covariance(X, residuals)

    return np.sqrt(np.diag(covariance))


def calculate_confidence_intervals(
        X, coefficients, residuals, alpha=0.05):

    n, p = X.shape

    errors = calculate_coefficient_errors(X, residuals)

    # Критическое значение Стьюдента
    t_critical = t.ppf(1 - alpha / 2, n - p)

    # Границы доверительных интервалов
    lower = coefficients - t_critical * errors
    upper = coefficients + t_critical * errors

    return lower, upper