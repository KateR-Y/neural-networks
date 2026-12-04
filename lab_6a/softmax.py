import numpy as np


def softmax(z):
    #Численно устойчивое вычисление Softmax
    z = np.asarray(z, dtype=float)

    exp_z = np.exp(z - np.max(z))

    return exp_z / np.sum(exp_z)


def softmax_jacobian(z):
    #Aналитическое вычисление матрицы Якоби
    y = softmax(z)

    # Производные для разных индексов
    J = -np.outer(y, y)

    # Диагональные производные
    # Устойчивая форма без вычитания близких чисел
    for i in range(len(y)):
        other_sum = np.sum(np.delete(y, i))
        J[i, i] = y[i] * other_sum

    return J


def numerical_jacobian(z, h=1e-4):
    #Численное вычисление производных
    z = np.asarray(z, dtype=float)
    n = len(z)

    J = np.zeros((n, n))

    for j in range(n):
        z_plus = z.copy()
        z_minus = z.copy()

        z_plus[j] += h
        z_minus[j] -= h

        J[:, j] = (
            softmax(z_plus) - softmax(z_minus)
        ) / (2 * h)

    return J


def analyze_softmax(z):
    #Анализ значений Softmax и его производных
    y = softmax(z)

    J = softmax_jacobian(z)
    J_numerical = numerical_jacobian(z)

    return {
        "z": z,
        "y": y,
        "jacobian": J,
        "numerical_jacobian": J_numerical,
        "max_probability": np.max(y),
        "max_derivative": np.max(np.abs(J)),
        "jacobian_norm": np.linalg.norm(J),
        "row_sums": np.sum(J, axis=1),
        "column_sums": np.sum(J, axis=0),
        "max_difference": np.max(
            np.abs(J - J_numerical)
        )
    }