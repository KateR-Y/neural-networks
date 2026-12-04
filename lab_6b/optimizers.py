import numpy as np

from data import (
    SEED,
    DIFF_STEP,
    MOMENTUM,
    BETA1,
    BETA2,
    EPSILON
)


def loss_function(
        model, params, x, y,
        reg=0.0, mask=None
):
    #Сумма квадратов ошибок с квадратичным штрафом
    predictions = model(x, params)

    loss = np.sum((y - predictions)**2)

    if reg > 0:
        if mask is None:
            mask = np.ones_like(params)

        loss += reg * np.sum(mask * params**2)

    return loss


def numerical_gradient(
        function, params, h=DIFF_STEP
):
    #численный градиент методом центральных разностей
    gradient = np.zeros_like(params, dtype=float)

    for i in range(len(params)):
        p_plus = params.copy()
        p_minus = params.copy()

        p_plus[i] += h
        p_minus[i] -= h

        gradient[i] = (
            function(p_plus) - function(p_minus)
        ) / (2 * h)

    return gradient


def train(
        model,
        initial_params,
        x,
        y,
        method="GD",
        learning_rate=0.005,
        epochs=3000,
        batch_size=None,
        reg=0.0,
        mask=None,
        seed=SEED
):
    #Обучение модели выбранным методом оптимизации

    rng = np.random.default_rng(seed)

    params = initial_params.copy().astype(float)

    n = len(x)

    if batch_size is None or method == "GD":
        batch_size = n

    if not 1 <= batch_size <= n:
        raise ValueError("Некорректный размер батча.")

    if mask is None:
        mask = np.ones_like(params)

    # Вспомогательные переменные оптимизаторов
    velocity = np.zeros_like(params)

    first_moment = np.zeros_like(params)
    second_moment = np.zeros_like(params)

    updates = 0

    history = [
        loss_function(model, params, x, y)
    ]

    objective_history = [
        loss_function(
            model, params, x, y, reg, mask
        )
    ]

    for epoch in range(epochs):

        # Перемешивание выборки перед каждой эпохой
        if method == "GD":
            indices = np.arange(n)
        else:
            indices = rng.permutation(n)

        for start in range(0, n, batch_size):

            batch = indices[start:start + batch_size]

            xb = x[batch]
            yb = y[batch]

            # Масштабирование штрафа для минибатча
            batch_reg = reg * len(batch) / n

            def batch_loss(p):
                return loss_function(
                    model,
                    p,
                    xb,
                    yb,
                    batch_reg,
                    mask
                )

            updates += 1

            # Классический и стохастический спуск
            if method in ("GD", "SGD"):

                gradient = numerical_gradient(
                    batch_loss, params
                )

                params -= learning_rate * gradient

            # Импульс Нестерова
            elif method == "Nesterov":

                lookahead = params + MOMENTUM * velocity

                gradient = numerical_gradient(
                    batch_loss, lookahead
                )

                velocity = (
                    MOMENTUM * velocity
                    - learning_rate * gradient
                )

                params += velocity

            # Метод Adam
            elif method == "Adam":

                gradient = numerical_gradient(
                    batch_loss, params
                )

                first_moment = (
                    BETA1 * first_moment
                    + (1 - BETA1) * gradient
                )

                second_moment = (
                    BETA2 * second_moment
                    + (1 - BETA2) * gradient**2
                )

                m_hat = first_moment / (
                    1 - BETA1**updates
                )

                v_hat = second_moment / (
                    1 - BETA2**updates
                )

                params -= (
                    learning_rate * m_hat
                    / (np.sqrt(v_hat) + EPSILON)
                )

            else:
                raise ValueError(
                    f"Неизвестный метод: {method}"
                )

            if not np.all(np.isfinite(params)):
                raise RuntimeError(
                    f"Расходимость метода {method}"
                )

        # Ошибка рассчитывается на всей выборке
        current_loss = loss_function(
            model, params, x, y
        )

        current_objective = loss_function(
            model, params, x, y, reg, mask
        )

        history.append(current_loss)
        objective_history.append(current_objective)

    return {
        "params": params,
        "history": np.array(history),
        "objective_history": np.array(objective_history),
        "epochs": epochs,
        "updates": updates,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "regularization": reg,
        "method": method,
        "loss": history[-1],
        "objective": objective_history[-1]
    }