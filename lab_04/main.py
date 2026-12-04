import numpy as np

from data import load_data, normalize_data
from perceptron import Perceptron
from training import train
from comparison import train_sklearn
from metrics import calculate_metrics, feature_importance
from plots import (
    plot_learning_curves,
    plot_comparison,
    plot_predictions,
    plot_feature_importance
)


X, y, features = load_data()
X_normalized, scaler = normalize_data(X)

hidden_sizes = [2, 4, 8, 16, 32]
learning_rate = 0.01
tol = 1e-6
max_iterations = 50000

methods = {
    "Постоянная скорость": 0.0,
    "Уменьшающаяся скорость": 0.0001
}

results = {}

# Обучение моделей двумя способами
for method, decay in methods.items():

    print(f"\n{method}")
    results[method] = {}

    for n_hidden in hidden_sizes:

        model = Perceptron(
            n_inputs=X.shape[1],
            n_hidden=n_hidden,
            seed=42
        )

        initial_loss = np.mean(
            (y - model.predict(X_normalized)) ** 2
        )

        result = train(
            model,
            X_normalized,
            y,
            learning_rate=learning_rate,
            tol=tol,
            max_iterations=max_iterations,
            decay=decay
        )

        results[method][n_hidden] = {
            "model": model,
            "initial_loss": initial_loss,
            **result
        }

        print(f"\nКоличество нейронов: {n_hidden}")
        print(f"Начальная ошибка: {initial_loss:.6f}")
        print(f"Конечная ошибка: {result['loss']:.6f}")
        print("Количество итераций:", result["iterations"])
        print(f"Норма градиента: {result['gradient_norm']:.8f}")
        print("Сходимость:", result["converged"])

# Сравнение результатов
print("\nСравнение методов обучения:")
print("-" * 75)

print(
    f"{'Нейроны':>8}"
    f"{'Пост. MSE':>15}"
    f"{'Уменьш. MSE':>15}"
    f"{'Пост. градиент':>18}"
    f"{'Уменьш. градиент':>19}"
)

print("-" * 75)

for n_hidden in hidden_sizes:

    constant = results["Постоянная скорость"][n_hidden]
    decreasing = results["Уменьшающаяся скорость"][n_hidden]

    print(
        f"{n_hidden:>8}"
        f"{constant['loss']:>15.6f}"
        f"{decreasing['loss']:>15.6f}"
        f"{constant['gradient_norm']:>18.8f}"
        f"{decreasing['gradient_norm']:>19.8f}"
    )

# Сравнение с библиотечной реализацией
sklearn_results = {}

print("\nОбучение моделей scikit-learn:")

for n_hidden in hidden_sizes:

    result = train_sklearn(
        X_normalized, y, n_hidden
    )

    sklearn_results[n_hidden] = result

    print(f"\nКоличество нейронов: {n_hidden}")
    print(f"Конечная MSE: {result['loss']:.6f}")
    print("Количество итераций:", result["iterations"])


print("\nСравнение всех реализаций:")
print("-" * 75)

print(
    f"{'Нейроны':>8}"
    f"{'Пост. MSE':>20}"
    f"{'Уменьш. MSE':>20}"
    f"{'Sklearn MSE':>20}"
)

print("-" * 75)

for n_hidden in hidden_sizes:

    constant = results["Постоянная скорость"][n_hidden]
    decreasing = results["Уменьшающаяся скорость"][n_hidden]
    sklearn = sklearn_results[n_hidden]

    print(
        f"{n_hidden:>8}"
        f"{constant['loss']:>20.6f}"
        f"{decreasing['loss']:>20.6f}"
        f"{sklearn['loss']:>20.6f}"
    )

print("-" * 75)

print("\nСтатистические характеристики моделей:")
print("-" * 85)

print(
    f"{'Метод':<25}"
    f"{'Нейроны':>8}"
    f"{'MSE':>12}"
    f"{'RMSE':>12}"
    f"{'MAE':>12}"
    f"{'R2':>12}"
)

print("-" * 85)

for method, models in results.items():

    for n_hidden, result in models.items():

        predictions = result["model"].predict(
            X_normalized
        )

        quality = calculate_metrics(y, predictions)
        result["metrics"] = quality

        print(
            f"{method:<25}"
            f"{n_hidden:>8}"
            f"{quality['mse']:>12.6f}"
            f"{quality['rmse']:>12.6f}"
            f"{quality['mae']:>12.6f}"
            f"{quality['r2']:>12.6f}"
        )


# Оценка моделей scikit-learn
for n_hidden, result in sklearn_results.items():

    quality = calculate_metrics(
        y, result["predictions"]
    )

    result["metrics"] = quality

    print(
        f"{'Scikit-learn':<25}"
        f"{n_hidden:>8}"
        f"{quality['mse']:>12.6f}"
        f"{quality['rmse']:>12.6f}"
        f"{quality['mae']:>12.6f}"
        f"{quality['r2']:>12.6f}"
    )

print("-" * 85)

# Выбор модели с минимальной ошибкой
best_hidden = min(
    hidden_sizes,
    key=lambda n: results[
        "Постоянная скорость"
    ][n]["loss"]
)

best_model = results[
    "Постоянная скорость"
][best_hidden]["model"]

# Анализ вклада регрессоров
importance = feature_importance(
    best_model, X_normalized
)

indices = np.argsort(importance)[::-1]

print("\nАнализ вклада регрессоров:")
print("Количество скрытых нейронов:", best_hidden)

print("-" * 40)
print(f"{'Регрессор':<20}{'Значимость, %':>20}")
print("-" * 40)

for i in indices:

    print(
        f"{features[i]:<20}"
        f"{importance[i]:>20.6f}"
    )

print("-" * 40)

print("Суммарная значимость:", np.sum(importance))

# Построение графиков обучения
plot_learning_curves(
    results["Постоянная скорость"],
    "Обучение с постоянной скоростью",
    "loss_constant.png"
)

plot_learning_curves(
    results["Уменьшающаяся скорость"],
    "Обучение с уменьшающейся скоростью",
    "loss_decreasing.png"
)

# Сравнение среднеквадратичной ошибки
plot_comparison(
    results,
    sklearn_results,
    hidden_sizes,
    metric="mse",
    ylabel="MSE",
    title="Сравнение ошибок моделей",
    filename="mse_comparison.png"
)

# Сравнение коэффициентов детерминации
plot_comparison(
    results,
    sklearn_results,
    hidden_sizes,
    metric="r2",
    ylabel="Коэффициент детерминации R²",
    title="Сравнение качества моделей",
    filename="r2_comparison.png"
)

# Экспериментальные и расчетные значения
plot_predictions(
    y,
    best_model.predict(X_normalized)
)

# Значимость регрессоров
plot_feature_importance(
    features,
    importance
)

print("\nВсе графики сохранены в папку results.")