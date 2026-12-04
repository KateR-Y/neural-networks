import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

RESULTS_DIR = Path(__file__).resolve().parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)


def plot_predictions(y, predicted):
    # Сравнение экспериментальных и расчетных значений
    plt.figure(figsize=(8, 6))

    plt.scatter(
        y, predicted,
        color="steelblue",
        edgecolor="white",
        alpha=0.8
    )

    limits = [
        min(y.min(), predicted.min()),
        max(y.max(), predicted.max())
    ]

    plt.plot(
        limits, limits,
        color="darkred",
        linestyle="--",
        label="Идеальное совпадение"
    )

    plt.xlabel("Экспериментальные значения logP")
    plt.ylabel("Расчетные значения logP")
    plt.title("Сравнение экспериментальных и расчетных значений")
    plt.legend()
    plt.grid(alpha=0.2)
    plt.tight_layout()


def plot_residuals(predicted, residuals):
    # Зависимость остатков от расчетных значений
    plt.figure(figsize=(8, 5))

    plt.scatter(
        predicted, residuals,
        color="steelblue",
        edgecolor="white",
        alpha=0.8
    )

    plt.axhline(0, color="darkred", linestyle="--")

    plt.xlabel("Расчетные значения logP")
    plt.ylabel("МНК-остатки")
    plt.title("Распределение остатков регрессии")
    plt.grid(alpha=0.2)
    plt.tight_layout()


def plot_residual_histogram(residuals):
    # Гистограмма распределения остатков
    plt.figure(figsize=(8, 5))

    plt.hist(
        residuals,
        bins=15,
        density=True,
        color="steelblue",
        edgecolor="white",
        alpha=0.8
    )

    plt.axvline(0, color="darkred", linestyle="--")

    plt.xlabel("МНК-остатки")
    plt.ylabel("Плотность вероятности")
    plt.title("Гистограмма распределения остатков")
    plt.grid(alpha=0.2)
    plt.tight_layout()


def plot_confidence_intervals(names, coefficients, lower, upper):
    # Доверительные интервалы коэффициентов
    plt.figure(figsize=(9, 10))

    positions = np.arange(len(names))

    for i in positions:
        significant = lower[i] > 0 or upper[i] < 0
        color = "darkgreen" if significant else "steelblue"

        plt.errorbar(
            coefficients[i],
            i,
            xerr=[[coefficients[i] - lower[i]],
                  [upper[i] - coefficients[i]]],
            fmt="o",
            color=color,
            capsize=4
        )

    plt.axvline(0, color="darkred", linestyle="--")
    plt.yticks(positions, names)
    plt.gca().invert_yaxis()

    plt.xlabel("Значение коэффициента")
    plt.ylabel("Коэффициенты регрессии")
    plt.title("95% доверительные интервалы")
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