from data import load_data
import matplotlib.pyplot as plt
from plots import (
    plot_predictions,
    plot_residuals,
    plot_residual_histogram,
    plot_confidence_intervals,
    save_all_plots
)
from regression import (
    fit_regression,
    predict,
    calculate_residuals
)
from regression_stats import (
    calculate_rss,
    calculate_variance,
    calculate_standard_error,
    calculate_r_squared,
    calculate_coefficient_errors,
    calculate_confidence_intervals
)

X, y, feature_names, substances = load_data()

# Построение регрессионной модели
coefficients = fit_regression(X, y)
predicted = predict(X, coefficients)
residuals = calculate_residuals(y, predicted)

print("Оценки коэффициентов регрессии:")

for name, value in zip(feature_names, coefficients):
    print(f"{name:12s}: {value:10.6f}")

print("\nПервые пять расчетных значений logP:")
print(predicted[:5])

print("\nПервые пять МНК-остатков:")
print(residuals[:5])

print("\nСумма остатков:", residuals.sum())

# Статистические характеристики
rss = calculate_rss(residuals)
variance = calculate_variance(X, residuals)
standard_error = calculate_standard_error(X, residuals)
r_squared = calculate_r_squared(y, residuals)

print("\nСтатистические характеристики модели:")
print(f"Остаточная сумма квадратов: {rss:.6f}")
print(f"Оценка дисперсии ошибки: {variance:.6f}")
print(f"Стандартная ошибка регрессии: {standard_error:.6f}")
print(f"Коэффициент детерминации R²: {r_squared:.6f}")
print(f"Количество степеней свободы: {X.shape[0] - X.shape[1]}")

# Стандартные ошибки и доверительные интервалы
errors = calculate_coefficient_errors(X, residuals)

lower, upper = calculate_confidence_intervals(
    X, coefficients, residuals
)

print("\n95% доверительные интервалы:")
print("-" * 85)

print(
    f"{'Коэффициент':12s}"
    f"{'Оценка':>12s}"
    f"{'Ст. ошибка':>14s}"
    f"{'Нижняя':>12s}"
    f"{'Верхняя':>12s}"
    f"{'Значимость':>15s}"
)

print("-" * 85)

for name, value, error, low, high in zip(
        feature_names, coefficients, errors, lower, upper):

    significant = "Да" if low > 0 or high < 0 else "Нет"

    print(
        f"{name:12s}"
        f"{value:12.6f}"
        f"{error:14.6f}"
        f"{low:12.6f}"
        f"{high:12.6f}"
        f"{significant:>15s}"
    )

print("-" * 85)

plot_predictions(y, predicted)

plot_residuals(predicted, residuals)

plot_residual_histogram(residuals)

plot_confidence_intervals(
    feature_names, coefficients, lower, upper
)

save_all_plots()
plt.show()