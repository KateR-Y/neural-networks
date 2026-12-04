import numpy as np

def train(
    model, X, y,
    learning_rate=0.01,
    tol=1e-6,
    max_iterations=50000,
    decay=0.0
):
    n = len(y)
    history = []
    converged = False

    for iteration in range(1, max_iterations + 1):

        # Прямое распространение
        y_pred, Z1, A1 = model.forward(X)

        # Ошибка и функция потерь
        error = y_pred - y
        loss = np.mean(error ** 2)
        history.append(loss)

        # Градиенты выходного слоя
        dW2 = (2 / n) * (A1.T @ error)
        db2 = 2 * np.mean(error)

        # Градиенты скрытого слоя
        dZ1 = (
            error[:, None] * model.W2
            * model.relu_derivative(Z1)
        )

        dW1 = (2 / n) * (X.T @ dZ1)
        db1 = 2 * np.mean(dZ1, axis=0)

        # Норма градиента
        gradient_norm = np.sqrt(
            np.sum(dW1 ** 2)
            + np.sum(db1 ** 2)
            + np.sum(dW2 ** 2)
            + db2 ** 2
        )

        # Проверка сходимости
        if gradient_norm < tol:
            converged = True
            break

        if iteration == max_iterations:
            break

        # Скорость обучения
        lr = learning_rate / (
            1 + decay * (iteration - 1)
        )

        # Обновление весов и смещений
        model.W1 -= lr * dW1
        model.b1 -= lr * db1
        model.W2 -= lr * dW2
        model.b2 -= lr * db2

    return {
        "history": np.array(history),
        "iterations": iteration,
        "converged": converged,
        "loss": history[-1],
        "gradient_norm": gradient_norm
    }