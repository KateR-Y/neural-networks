import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

RESULTS_DIR = Path(__file__).resolve().parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)


def wigner(s):
    return (np.pi * s / 2) * np.exp(-np.pi * s**2 / 4)


def plot_histogram(spacings, n, name):
    s = np.linspace(0, max(4, np.max(spacings)), 500)

    plt.figure(figsize=(8, 5))

    plt.hist(
        spacings,
        bins=40,
        density=True,
        color="steelblue",
        edgecolor="white",
        alpha=0.8,
        label="Численный эксперимент"
    )

    plt.plot(
        s, wigner(s),
        color="darkred",
        linewidth=2,
        label="Распределение Вигнера"
    )

    plt.title(f"{name}, размер матриц {n}×{n}")
    plt.xlabel("Нормированная разность s")
    plt.ylabel("Плотность вероятности")
    plt.legend()
    plt.grid(alpha=0.2)
    plt.tight_layout()

def save_all_plots():
    for number in plt.get_fignums():
        fig = plt.figure(number)
        fig.savefig(
            RESULTS_DIR / f"figure_{number}.png",
            dpi=300,
            bbox_inches="tight"
        )