import numpy as np
import matplotlib.pyplot as plt

from ensembles import gaussian_ensemble, binary_ensemble
from spectral_stats import (
    calculate_eigenvalues,
    calculate_spacings,
    normalize_spacings
)
from plots import plot_histogram, save_all_plots


rng = np.random.default_rng(42)

sizes = [2, 4, 16]
count = 1000

ensembles = [
    ("Гауссов ансамбль", gaussian_ensemble),
    ("Дискретный ансамбль", binary_ensemble)
]

for name, generator in ensembles:
    for n in sizes:

        matrices = generator(n, count, rng)

        eigenvalues = calculate_eigenvalues(matrices)
        spacings = calculate_spacings(eigenvalues)
        normalized = normalize_spacings(spacings)

        print(f"\n{name}, {n}×{n}")
        print("Количество матриц:", count)
        print("Средняя разность:", np.mean(spacings))
        print("Среднее после нормирования:", np.mean(normalized))

        plot_histogram(normalized, n, name)

save_all_plots()
plt.show()