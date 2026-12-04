import numpy as np

def objective(z):
    #Исследуемая функция
    return (
        1
        - 0.5 * np.exp(-10 * (z - 0.65)**2)
        - 0.45 * np.exp(-50 * (z - 0.35)**2)
    )


def golden_section(func, a, b, tol=1e-10):
    #Поиск минимума методом золотого сечения
    ratio = (np.sqrt(5) - 1) / 2

    c = b - ratio * (b - a)
    d = a + ratio * (b - a)

    fc = func(c)
    fd = func(d)

    iterations = 0

    while abs(b - a) > tol:
        if fc < fd:
            b = d
            d = c
            fd = fc

            c = b - ratio * (b - a)
            fc = func(c)
        else:
            a = c
            c = d
            fc = fd

            d = a + ratio * (b - a)
            fd = func(d)

        iterations += 1

    z_min = (a + b) / 2

    return {
        "z": z_min,
        "f": func(z_min),
        "iterations": iterations
    }


def find_minima(a=-0.5, b=1.5, points=2001):
    #Определение локальных и глобального минимумов
    z = np.linspace(a, b, points)
    values = objective(z)

    minima = []

    for i in range(1, len(z) - 1):
        if values[i] < values[i - 1] and \
                values[i] < values[i + 1]:

            result = golden_section(
                objective,
                z[i - 1],
                z[i + 1]
            )

            minima.append(result)

    if not minima:
        raise RuntimeError("Минимумы не найдены.")

    global_minimum = min(
        minima,
        key=lambda item: item["f"]
    )

    return minima, global_minimum