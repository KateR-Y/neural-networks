from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from data import X, Y, BATCH_SIZES, REGULARIZATION
from golden_section import objective
from models import MODELS, MODEL_NAMES
from experiments import select_result, best_result


RESULTS_DIR = Path(__file__).resolve().parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

COLORS = {
    "GD": "#457B9D",
    "SGD": "#E76F51",
    "Nesterov": "#2A9D8F",
    "Adam": "#9B5DE5"
}

MODEL_COLORS = {
    "linear": "#457B9D",
    "quadratic": "#E76F51",
    "neural": "#2A9D8F"
}

BATCH_COLORS = [
    "#457B9D",
    "#E76F51",
    "#2A9D8F",
    "#9B5DE5",
    "#D4A017"
]

METHODS = ["GD", "SGD", "Nesterov", "Adam"]

plt.rcParams.update({
    "font.size": 11,
    "figure.dpi": 120,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.spines.top": False,
    "axes.spines.right": False
})


def save_plot(filename):
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


def plot_minima(minima, global_minimum):
    #График функции и найденных минимумов
    z = np.linspace(-0.2, 1.2, 1000)

    plt.figure(figsize=(9, 5))

    plt.plot(
        z,
        objective(z),
        color="#457B9D",
        linewidth=2,
        label="f(z)"
    )

    for i, minimum in enumerate(minima):

        plt.scatter(
            minimum["z"],
            minimum["f"],
            color="#E76F51",
            s=65,
            zorder=5,
            label="Локальные минимумы" if i == 0 else None
        )

        plt.annotate(
            f'z = {minimum["z"]:.5f}\n'
            f'f = {minimum["f"]:.5f}',
            (minimum["z"], minimum["f"]),
            xytext=(10, 25),
            textcoords="offset points"
        )

    plt.scatter(
        global_minimum["z"],
        global_minimum["f"],
        color="#2A9D8F",
        marker="*",
        s=180,
        zorder=6,
        label="Глобальный минимум"
    )

    plt.xlabel("z")
    plt.ylabel("f(z)")
    plt.title("Поиск минимума методом золотого сечения")
    plt.legend()

    save_plot("task1_minimum.png")


def plot_gd_models(results):
    #Аппроксимация данных классическим спуском
    x_grid = np.linspace(0, 2, 400)

    plt.figure(figsize=(9, 5))

    plt.scatter(
        X, Y,
        color="#303030",
        s=45,
        zorder=5,
        label="Исходные данные"
    )

    for name, model in MODELS.items():

        result = select_result(
            results, name, "GD", len(X)
        )

        plt.plot(
            x_grid,
            model(x_grid, result["params"]),
            linewidth=2,
            color=MODEL_COLORS[name],
            label=MODEL_NAMES[name]
        )

    plt.xlabel("x")
    plt.ylabel("y")
    plt.title("Аппроксимация методом градиентного спуска")
    plt.legend()

    save_plot("task2_gd_models.png")


def plot_gd_learning(results):
    #Кривые обучения классического спуска
    plt.figure(figsize=(9, 5))

    for name in MODELS:

        result = select_result(
            results, name, "GD", len(X)
        )

        plt.semilogy(
            result["history"],
            color=MODEL_COLORS[name],
            linewidth=1.8,
            label=MODEL_NAMES[name]
        )

    plt.xlabel("Эпоха")
    plt.ylabel("SSE")
    plt.title("Обучение классическим градиентным спуском")
    plt.legend()

    save_plot("task2_gd_learning.png")


def plot_batch_learning(results, model_name, method):
    #Влияние размера минибатча на обучение
    plt.figure(figsize=(9, 5))

    for batch, color in zip(
            BATCH_SIZES, BATCH_COLORS
    ):

        result = select_result(
            results,
            model_name,
            method,
            batch
        )

        plt.semilogy(
            result["history"],
            color=color,
            linewidth=1.3,
            alpha=0.9,
            label=f"Batch = {batch}"
        )

    plt.xlabel("Эпоха")
    plt.ylabel("SSE")

    plt.title(
        f"{method}: {MODEL_NAMES[model_name]}"
    )

    plt.legend()

    save_plot(
        f"batch_learning_{method}_{model_name}.png"
    )


def plot_batch_comparison(results, model_name):
    #Сравнение ошибок при разных размерах батчей
    plt.figure(figsize=(9, 5))

    for method in ["SGD", "Nesterov", "Adam"]:

        errors = []

        for batch in BATCH_SIZES:

            result = select_result(
                results,
                model_name,
                method,
                batch
            )

            errors.append(
                result["metrics"]["SSE"]
            )

        plt.plot(
            BATCH_SIZES,
            errors,
            marker="o",
            linewidth=1.8,
            color=COLORS[method],
            label=method
        )

    gd = select_result(
        results, model_name, "GD", len(X)
    )

    plt.axhline(
        gd["metrics"]["SSE"],
        color=COLORS["GD"],
        linestyle="--",
        label="GD"
    )

    plt.xticks(BATCH_SIZES)
    plt.xlabel("Размер батча")
    plt.ylabel("SSE")
    plt.title(MODEL_NAMES[model_name])
    plt.legend()

    save_plot(
        f"batch_comparison_{model_name}.png"
    )


def plot_optimizer_comparison(
        results, model_name, batch_size=4
):
    #Сравнение четырех методов оптимизации
    plt.figure(figsize=(9, 5))

    for method in METHODS:

        batch = (
            len(X)
            if method == "GD"
            else batch_size
        )

        result = select_result(
            results,
            model_name,
            method,
            batch
        )

        plt.semilogy(
            result["history"],
            linewidth=1.5,
            color=COLORS[method],
            label=f"{method}, batch={batch}"
        )

    plt.xlabel("Эпоха")
    plt.ylabel("SSE")

    plt.title(
        f"Сравнение методов: "
        f"{MODEL_NAMES[model_name]}"
    )

    plt.legend()

    save_plot(
        f"optimizer_comparison_{model_name}.png"
    )


def plot_best_models(results):
    #Графики лучших вариантов каждой модели
    x_grid = np.linspace(0, 2, 400)

    plt.figure(figsize=(9, 5))

    plt.scatter(
        X, Y,
        color="#303030",
        s=45,
        zorder=5,
        label="Исходные данные"
    )

    for name, model in MODELS.items():

        result = best_result(results, name)

        plt.plot(
            x_grid,
            model(x_grid, result["params"]),
            color=MODEL_COLORS[name],
            linewidth=2,
            label=(
                f'{MODEL_NAMES[name]} '
                f'({result["method"]})'
            )
        )

    plt.xlabel("x")
    plt.ylabel("y")
    plt.title("Сравнение лучших моделей")
    plt.legend()

    save_plot("best_models.png")


def plot_regularization(
        results, model_name, batch_size=4
):
    #Влияние регуляризации на ошибку и норму весов
    fig, axes = plt.subplots(
        1, 2,
        figsize=(12, 5)
    )

    for method in METHODS:

        batch = (
            len(X)
            if method == "GD"
            else batch_size
        )

        errors = []
        norms = []

        for reg in REGULARIZATION:

            result = select_result(
                results,
                model_name,
                method,
                batch,
                reg
            )

            errors.append(
                result["metrics"]["SSE"]
            )

            norms.append(
                result["weights_norm"]
            )

        axes[0].plot(
            REGULARIZATION,
            errors,
            marker="o",
            color=COLORS[method],
            label=method
        )

        axes[1].plot(
            REGULARIZATION,
            norms,
            marker="o",
            color=COLORS[method],
            label=method
        )

    axes[0].set_ylabel("SSE")
    axes[0].set_title("Ошибка аппроксимации")

    axes[1].set_ylabel("Норма весов")
    axes[1].set_title("Величина весов")

    for ax in axes:

        ax.set_xlabel("Коэффициент регуляризации")
        ax.set_xscale("symlog", linthresh=0.01)
        ax.set_xticks(REGULARIZATION)
        ax.set_xticklabels(
            [str(value) for value in REGULARIZATION]
        )
        ax.legend()

    fig.suptitle(
        MODEL_NAMES[model_name],
        fontsize=13
    )

    save_plot(
        f"regularization_{model_name}.png"
    )


def plot_regularized_models(
        results, model_name, method="Adam",
        batch_size=4
):
    #Аппроксимация при разных коэффициентах штрафа
    x_grid = np.linspace(0, 2, 400)

    plt.figure(figsize=(9, 5))

    plt.scatter(
        X, Y,
        color="#303030",
        s=45,
        zorder=5,
        label="Исходные данные"
    )

    model = MODELS[model_name]

    for reg, color in zip(
            REGULARIZATION, BATCH_COLORS
    ):

        result = select_result(
            results,
            model_name,
            method,
            batch_size,
            reg
        )

        plt.plot(
            x_grid,
            model(x_grid, result["params"]),
            linewidth=1.8,
            color=color,
            label=f"λ = {reg}"
        )

    plt.xlabel("x")
    plt.ylabel("y")

    plt.title(
        f"Регуляризация: {MODEL_NAMES[model_name]}"
    )

    plt.legend()

    save_plot(
        f"regularized_models_{model_name}.png"
    )