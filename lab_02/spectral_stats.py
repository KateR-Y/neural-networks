import numpy as np

from jacobi import jacobi


def calculate_eigenvalues(matrices):
    eigenvalues = []

    for matrix in matrices:
        values, _ = jacobi(matrix)
        eigenvalues.append(np.sort(values))

    return np.array(eigenvalues)


def calculate_spacings(eigenvalues):
    n = eigenvalues.shape[1]
    k = n // 2

    # Разность центральной пары собственных чисел
    return eigenvalues[:, k] - eigenvalues[:, k - 1]


def normalize_spacings(spacings):
    mean = np.mean(spacings)

    if mean <= 0:
        raise ValueError("Средняя разность должна быть положительной")

    return spacings / mean