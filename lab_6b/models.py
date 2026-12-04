import numpy as np

MODEL_NAMES = {
    "linear": "Линейная модель",
    "quadratic": "Квадратичная модель",
    "neural": "Двухслойный перцептрон"
}

PARAMETER_NAMES = {
    "linear": ["w1", "b1"],
    "quadratic": ["w1", "w2", "b1"],
    "neural": [
        "w11", "b11",
        "w12", "b12",
        "w21", "w22", "b21"
    ]
}


def relu(z):
    return np.maximum(0, z)


def linear_model(x, params):
    w1, b1 = params

    return w1 * x + b1


def quadratic_model(x, params):
    w1, w2, b1 = params

    return w1 * x**2 + w2 * x + b1


def neural_model(x, params):
    w11, b11, w12, b12, w21, w22, b21 = params

    # Скрытый слой
    h1 = relu(w11 * x + b11)
    h2 = relu(w12 * x + b12)

    # Выходной слой
    return relu(w21 * h1 + w22 * h2 + b21)


MODELS = {
    "linear": linear_model,
    "quadratic": quadratic_model,
    "neural": neural_model
}


def initialize_parameters(model_name):
    #Начальные параметры моделей
    if model_name == "linear":
        return np.array([0.1, 0.5])

    if model_name == "quadratic":
        return np.array([0.1, 0.1, 0.5])

    if model_name == "neural":
        return np.array([
            1.0, 0.1,
            1.0, -0.8,
            0.5, -0.2, 0.5
        ])

    raise ValueError("Неизвестная модель.")


def regularization_mask(model_name):
    #Штраф применяется к весам, но не к смещениям
    names = PARAMETER_NAMES[model_name]

    return np.array([
        1.0 if name.startswith("w") else 0.0
        for name in names
    ])