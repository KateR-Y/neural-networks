import numpy as np

def calculate_metrics(y, predictions):
    # Остатки модели
    residuals = y - predictions

    # Показатели качества
    mse = np.mean(residuals ** 2)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(residuals))

    ss_res = np.sum(residuals ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)

    r2 = 1 - ss_res / ss_tot

    return {
        "mse": mse,
        "rmse": rmse,
        "mae": mae,
        "r2": r2
    }


def feature_importance(model, X):
    # Прямое распространение
    _, Z1, _ = model.forward(X)

    # Производные выхода по входным признакам
    gradients = (
        model.relu_derivative(Z1) * model.W2
    ) @ model.W1.T

    # Средняя абсолютная чувствительность
    importance = np.mean(
        np.abs(gradients), axis=0
    )

    # Нормирование значимости в процентах
    total = np.sum(importance)

    if total > 0:
        importance = importance / total * 100

    return importance