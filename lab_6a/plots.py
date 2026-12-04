from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm


RESULTS_DIR = Path(__file__).resolve().parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

COLORS = [
    "#457B9D",
    "#E76F51",
    "#2A9D8F",
    "#9B5DE5",
    "#E9C46A"
]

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

    plt.show()
    plt.close()


def plot_parameter_comparison(df):
    #Сравнение количества параметров моделей
    fig, axes = plt.subplots(
        1, 2, figsize=(13, 5)
    )

    for i, d in enumerate(df["D"].unique()):
        subset = df[df["D"] == d]
        color = COLORS[i % len(COLORS)]

        axes[0].plot(
            subset["N"],
            subset["Attention"],
            marker="o",
            linestyle="--",
            color=color,
            label=f"Self-Attention, D={d}"
        )

        axes[0].plot(
            subset["N"],
            subset["Perceptron"],
            marker="s",
            color=color,
            label=f"Перцептрон, D={d}"
        )

        axes[1].plot(
            subset["N"],
            subset["Ratio"],
            marker="o",
            color=color,
            label=f"D={d}"
        )

    axes[0].set_title("Количество параметров")
    axes[0].set_xlabel("Количество входных векторов N")
    axes[0].set_ylabel("Количество параметров")
    axes[0].set_yscale("log")
    axes[0].legend(fontsize=8)

    axes[1].set_title("Отношение количества параметров")
    axes[1].set_xlabel("Количество входных векторов N")
    axes[1].set_ylabel("Перцептрон / Self-Attention")
    axes[1].set_yscale("log")
    axes[1].legend()

    fig.suptitle("Сравнение архитектур")

    save_plot("task1_parameter_comparison.png")


def plot_attention_matrix_size(df):
    #Зависимость размера матрицы внимания от N
    subset = df.drop_duplicates(subset="N")

    plt.figure(figsize=(9, 5))

    plt.plot(
        subset["N"],
        subset["Attention matrix"],
        marker="o",
        linewidth=2,
        color=COLORS[0]
    )

    plt.xlabel("Количество входных векторов N")
    plt.ylabel("Количество элементов")
    plt.title("Размер матрицы внимания")

    save_plot("task1_attention_matrix_size.png")


def draw_matrix(ax, matrix, title, cmap="viridis",
                vmin=None, vmax=None):
    #Oтображение матрицы с численными значениями
    image = ax.imshow(
        matrix,
        cmap=cmap,
        aspect="auto",
        vmin=vmin,
        vmax=vmax
    )

    ax.set_title(title)
    ax.grid(False)

    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            value = matrix[i, j]

            normalized = image.norm(value)
            color = "white" if normalized < 0.5 else "black"

            ax.text(
                j, i,
                f"{value:.3f}",
                ha="center",
                va="center",
                color=color,
                fontsize=9
            )

    return image


def plot_attention_matrices(result):
    #Матрицы внимания до и после перестановки
    fig, axes = plt.subplots(
        1, 3, figsize=(14, 4.5)
    )

    matrices = [
        result["A"],
        result["A_permuted"],
        result["A_expected"]
    ]

    titles = [
        "Исходная матрица A",
        "Матрица после перестановки",
        "Матрица PᵀAP"
    ]

    for ax, matrix, title in zip(axes, matrices, titles):
        draw_matrix(
            ax, matrix, title,
            vmin=0, vmax=1
        )

        ax.set_xlabel("Запрос")
        ax.set_ylabel("Ключ")

    fig.suptitle("Преобразование матрицы внимания")

    save_plot("task2_attention_matrices.png")


def plot_equivariance(result):
    #Сравнение результатов проверки эквивариантности
    fig, axes = plt.subplots(
        1, 3, figsize=(14, 4.5)
    )

    matrices = [
        result["Y_permuted"],
        result["Y_expected"],
        result["difference"]
    ]

    titles = [
        "Sa(XP)",
        "Sa(X)P",
        "Разность результатов"
    ]

    limit = max(
        np.max(np.abs(matrices[0])),
        np.max(np.abs(matrices[1]))
    )

    for i, (ax, matrix, title) in enumerate(
        zip(axes, matrices, titles)
    ):
        if i < 2:
            draw_matrix(
                ax, matrix, title,
                cmap="coolwarm",
                vmin=-limit,
                vmax=limit
            )
        else:
            draw_matrix(
                ax, matrix, title,
                cmap="coolwarm",
                vmin=-1e-12,
                vmax=1e-12
            )

            for label, value in zip(
                ax.texts, matrix.ravel()
            ):
                label.set_text(f"{value:.1e}")
                label.set_color("black")

        ax.set_xlabel("Номер вектора")
        ax.set_ylabel("Компонента вектора")

    fig.suptitle("Проверка эквивариантности самовнимания")

    save_plot("task2_equivariance.png")


def plot_softmax_values(z, y):
    #Исходные значения и вероятности Softmax
    fig, axes = plt.subplots(
        1, 2, figsize=(12, 5)
    )

    indices = np.arange(1, len(z) + 1)

    axes[0].bar(
        indices, z,
        color=COLORS[0]
    )

    axes[0].set_title("Исходные значения")
    axes[0].set_xlabel("Индекс i")
    axes[0].set_ylabel("zᵢ")
    axes[0].set_xticks(indices)

    axes[1].bar(
        indices, y,
        color=COLORS[2]
    )

    axes[1].set_title("Значения Softmax")
    axes[1].set_xlabel("Индекс i")
    axes[1].set_ylabel("yᵢ")
    axes[1].set_xticks(indices)
    axes[1].set_ylim(0, 1.1)

    fig.suptitle("Преобразование Softmax")

    save_plot("task3_softmax_values.png")


def plot_softmax_log(y):
    #Значения Softmax в логарифмическом масштабе
    indices = np.arange(1, len(y) + 1)

    plt.figure(figsize=(9, 5))

    plt.bar(indices, y, color=COLORS[2])

    plt.yscale("log")
    plt.xticks(indices)
    plt.xlabel("Индекс i")
    plt.ylabel("Вероятность")
    plt.title("Значения Softmax в логарифмическом масштабе")

    for i, value in zip(indices, y):
        plt.text(
            i, value * 1.5,
            f"{value:.2e}",
            ha="center",
            fontsize=10
        )

    plt.ylim(np.min(y) / 10, 10)

    save_plot("task3_softmax_log.png")


def plot_jacobian(J):
    #Визуализация матрицы частных производных
    fig, ax = plt.subplots(figsize=(9, 7))

    absolute = np.abs(J)
    positive = absolute[absolute > 0]

    image = ax.imshow(
        absolute,
        cmap="viridis",
        norm=LogNorm(
            vmin=np.min(positive),
            vmax=np.max(positive)
        )
    )

    for i in range(J.shape[0]):
        for j in range(J.shape[1]):
            normalized = image.norm(absolute[i, j])

            color = "white" if normalized < 0.5 else "black"

            ax.text(
                j, i,
                f"{J[i, j]:.2e}",
                ha="center",
                va="center",
                color=color,
                fontsize=9
            )

    ax.set_xticks(
        range(J.shape[1]),
        [f"z{i + 1}" for i in range(J.shape[1])]
    )

    ax.set_yticks(
        range(J.shape[0]),
        [f"y{i + 1}" for i in range(J.shape[0])]
    )

    ax.set_xlabel("Входные переменные")
    ax.set_ylabel("Выходные переменные")
    ax.set_title("Матрица Якоби функции Softmax")
    ax.grid(False)

    fig.colorbar(
        image,
        ax=ax,
        label="Абсолютная величина производной"
    )

    save_plot("task3_jacobian.png")