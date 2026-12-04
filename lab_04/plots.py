import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

RESULTS_DIR = Path(__file__).resolve().parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.size": 11,
    "figure.dpi": 120,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.spines.top": False,
    "axes.spines.right": False
})

COLORS = [
    "#457B9D",
    "#E76F51",
    "#2A9D8F",
    "#9B5DE5",
    "#E9C46A"
]


def save_plot(filename):
    plt.tight_layout()
    plt.savefig(
        RESULTS_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )
    plt.show()
    plt.close()


def plot_learning_curves(models, title, filename):
    plt.figure(figsize=(10, 6))

    for (n_hidden, result), color in zip(
        models.items(), COLORS
    ):
        history = result["history"]

        plt.plot(
            np.arange(1, len(history) + 1),
            history,
            label=f"{n_hidden} нейронов",
            color=color,
            linewidth=1.5
        )

    plt.yscale("log")
    plt.xlabel("Номер итерации")
    plt.ylabel("Среднеквадратичная ошибка")
    plt.title(title)
    plt.legend()

    save_plot(filename)


def plot_comparison(
    results, sklearn_results,
    hidden_sizes, metric, ylabel,
    title, filename
):
    plt.figure(figsize=(10, 6))

    # Результаты собственной реализации
    for (method, models), color in zip(
        results.items(), COLORS
    ):
        values = [
            models[n]["metrics"][metric]
            for n in hidden_sizes
        ]

        plt.plot(
            hidden_sizes,
            values,
            marker="o",
            linewidth=2,
            color=color,
            label=method
        )

    # Результаты библиотечной реализации
    sklearn_values = [
        sklearn_results[n]["metrics"][metric]
        for n in hidden_sizes
    ]

    plt.plot(
        hidden_sizes,
        sklearn_values,
        marker="s",
        linewidth=2,
        linestyle="--",
        color=COLORS[2],
        label="Scikit-learn"
    )

    plt.xticks(hidden_sizes)
    plt.xlabel("Количество скрытых нейронов")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()

    save_plot(filename)


def plot_predictions(y, predictions):
    plt.figure(figsize=(7, 7))

    plt.scatter(
        y,
        predictions,
        color=COLORS[0],
        edgecolors="white",
        s=65,
        alpha=0.85,
        label="Расчетные значения"
    )

    # Линия идеального совпадения
    lower = min(y.min(), predictions.min())
    upper = max(y.max(), predictions.max())

    plt.plot(
        [lower, upper],
        [lower, upper],
        linestyle="--",
        color=COLORS[1],
        label="Идеальное совпадение"
    )

    plt.xlabel("Экспериментальные значения logP")
    plt.ylabel("Расчетные значения logP")
    plt.title("Качество аппроксимации перцептрона")
    plt.axis("equal")
    plt.legend()

    save_plot("predictions.png")


def plot_feature_importance(features, importance):
    # Сортировка регрессоров по значимости
    indices = np.argsort(importance)

    names = np.array(features)[indices]
    values = importance[indices]

    colors = [
        COLORS[2] if name in ["PSA", "HBA1", "HBA2"]
        else COLORS[0]
        for name in names
    ]

    plt.figure(figsize=(10, 9))

    plt.barh(
        names,
        values,
        color=colors,
        alpha=0.9
    )

    for i, value in enumerate(values):
        plt.text(
            value + 0.15,
            i,
            f"{value:.2f}%",
            va="center",
            fontsize=9
        )

    plt.xlim(0, max(values) * 1.2)
    plt.xlabel("Относительная значимость, %")
    plt.ylabel("Регрессоры")
    plt.title("Анализ чувствительности перцептрона")

    save_plot("feature_importance.png")