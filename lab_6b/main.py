import time

import numpy as np
import pandas as pd

from data import (
    X,
    Y,
    EPOCHS,
    BATCH_SIZES,
    LEARNING_RATES,
    REGULARIZATION
)

from golden_section import find_minima

from models import (
    MODELS,
    MODEL_NAMES,
    PARAMETER_NAMES
)

from experiments import (
    run_basic_experiments,
    run_regularized_experiments,
    results_to_dataframe,
    select_result,
    best_result
)

from plots import (
    RESULTS_DIR,
    plot_minima,
    plot_gd_models,
    plot_gd_learning,
    plot_batch_learning,
    plot_batch_comparison,
    plot_optimizer_comparison,
    plot_best_models,
    plot_regularization,
    plot_regularized_models
)


pd.set_option("display.max_columns", None)
pd.set_option("display.width", 180)

np.set_printoptions(
    precision=6,
    suppress=True
)


def print_header(title):
    print("\n" + "=" * 85)
    print(title)
    print("=" * 85)


def print_table(df, columns):
    print(
        df[columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )


def print_parameters(result):
    names = PARAMETER_NAMES[
        result["model_name"]
    ]

    for name, value in zip(
            names, result["params"]
    ):
        print(f"  {name} = {value:.8f}")


def main():

    start_time = time.perf_counter()

    print_header(
        "СТОХАСТИЧЕСКИЙ ГРАДИЕНТНЫЙ СПУСК "
        "И ЕГО МОДИФИКАЦИИ"
    )

    print(f"Количество наблюдений: {len(X)}")
    print(f"Количество эпох: {EPOCHS}")
    print(f"Размеры батчей: {BATCH_SIZES}")
    print(f"Скорости обучения: {LEARNING_RATES}")
    print(f"Коэффициенты штрафа: {REGULARIZATION}")

    print("\nИсходная выборка:")
    print(
        pd.DataFrame({
            "x": X,
            "y": Y
        }).to_string(index=False)
    )

    print_header(
        "ЗАДАЧА 1. МЕТОД ЗОЛОТОГО СЕЧЕНИЯ"
    )

    minima, global_minimum = find_minima()

    for i, minimum in enumerate(minima, start=1):

        print(f"\nМинимум № {i}")
        print(f"z = {minimum['z']:.10f}")
        print(f"f(z) = {minimum['f']:.10f}")
        print(f"Итерации: {minimum['iterations']}")

    print("\nГлобальный минимум:")
    print(f"z = {global_minimum['z']:.10f}")
    print(f"f(z) = {global_minimum['f']:.10f}")

    plot_minima(minima, global_minimum)

    pd.DataFrame(minima).to_csv(
        RESULTS_DIR / "minima.csv",
        index=False
    )

    print_header(
        "ОБУЧЕНИЕ МОДЕЛЕЙ БЕЗ РЕГУЛЯРИЗАЦИИ"
    )

    basic_results = run_basic_experiments()

    basic_df = results_to_dataframe(
        basic_results
    )

    basic_df.to_csv(
        RESULTS_DIR / "basic_results.csv",
        index=False
    )

    columns = [
        "Model", "Method", "Batch",
        "Epochs", "Updates",
        "SSE", "MSE", "RMSE", "MAE", "R2"
    ]

    print_header(
        "ЗАДАЧА 2. КЛАССИЧЕСКИЙ "
        "ГРАДИЕНТНЫЙ СПУСК"
    )

    gd_df = basic_df[
        basic_df["Method"] == "GD"
    ]

    print_table(gd_df, columns)

    for model_name in MODELS:

        result = select_result(
            basic_results,
            model_name,
            "GD",
            len(X)
        )

        print(f"\n{MODEL_NAMES[model_name]}")

        print(
            f'Начальная SSE: '
            f'{result["history"][0]:.8f}'
        )

        print(
            f'Конечная SSE: '
            f'{result["loss"]:.8f}'
        )

        print("Параметры модели:")

        print_parameters(result)

    plot_gd_models(basic_results)
    plot_gd_learning(basic_results)

    print_header(
        "ЗАДАЧА 3. СТОХАСТИЧЕСКИЙ "
        "ГРАДИЕНТНЫЙ СПУСК"
    )

    sgd_df = basic_df[
        basic_df["Method"] == "SGD"
    ]

    print_table(sgd_df, columns)

    for model_name in MODELS:

        result = best_result(
            basic_results,
            model_name,
            "SGD"
        )

        print(
            f"\n{MODEL_NAMES[model_name]}:"
            f'\n  Лучший размер батча: '
            f'{result["batch_size"]}'
            f'\n  SSE = '
            f'{result["metrics"]["SSE"]:.8f}'
        )

        plot_batch_learning(
            basic_results,
            model_name,
            "SGD"
        )

    print_header(
        "ЗАДАЧА 4. МЕТОД НЕСТЕРОВА И ADAM"
    )

    advanced_df = basic_df[
        basic_df["Method"].isin(
            ["Nesterov", "Adam"]
        )
    ]

    print_table(advanced_df, columns)

    for model_name in MODELS:

        for method in ["Nesterov", "Adam"]:

            plot_batch_learning(
                basic_results,
                model_name,
                method
            )

        plot_batch_comparison(
            basic_results,
            model_name
        )

        plot_optimizer_comparison(
            basic_results,
            model_name,
            batch_size=4
        )

    print_header(
        "СРАВНЕНИЕ ЛУЧШИХ РЕЗУЛЬТАТОВ "
        "ВСЕХ МЕТОДОВ"
    )

    best_rows = []

    for model_name in MODELS:

        for method in [
            "GD", "SGD", "Nesterov", "Adam"
        ]:

            result = best_result(
                basic_results,
                model_name,
                method
            )

            best_rows.append({
                "Model": model_name,
                "Method": method,
                "Batch": result["batch_size"],
                "Updates": result["updates"],
                **result["metrics"]
            })

    best_df = pd.DataFrame(best_rows)

    print(
        best_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.8f}"
        )
    )

    best_df.to_csv(
        RESULTS_DIR / "best_results.csv",
        index=False
    )

    print("\nЛучшие параметры каждой модели:")

    for model_name in MODELS:

        result = best_result(
            basic_results,
            model_name
        )

        print(f"\n{MODEL_NAMES[model_name]}")
        print(f'Метод: {result["method"]}')
        print(f'Батч: {result["batch_size"]}')
        print(f'SSE: {result["loss"]:.8f}')

        print_parameters(result)

    plot_best_models(basic_results)

    print_header(
        "ЗАДАЧА 5. КВАДРАТИЧНАЯ РЕГУЛЯРИЗАЦИЯ"
    )

    all_results = run_regularized_experiments(
        basic_results
    )

    all_df = results_to_dataframe(
        all_results
    )

    all_df.to_csv(
        RESULTS_DIR / "all_results.csv",
        index=False
    )

    regularized_df = all_df[
        (
            (all_df["Method"] == "GD")
            & (all_df["Batch"] == len(X))
        )
        |
        (
            (all_df["Method"] != "GD")
            & (all_df["Batch"] == 4)
        )
    ]

    print_header(
        "СРАВНЕНИЕ РЕЗУЛЬТАТОВ РЕГУЛЯРИЗАЦИИ"
    )

    print_table(
        regularized_df,
        [
            "Model", "Method", "Batch",
            "Lambda", "SSE", "R2",
            "Objective", "Weights norm"
        ]
    )

    regularized_df.to_csv(
        RESULTS_DIR / "regularization_results.csv",
        index=False
    )

    for model_name in MODELS:

        plot_regularization(
            all_results,
            model_name,
            batch_size=4
        )

        plot_regularized_models(
            all_results,
            model_name,
            method="Adam",
            batch_size=4
        )

    print_header("ИТОГОВЫЕ РЕЗУЛЬТАТЫ")

    print(
        f"Экспериментов без регуляризации: "
        f"{len(basic_results)}"
    )

    print(
        f"Общее количество экспериментов: "
        f"{len(all_results)}"
    )

    for model_name in MODELS:

        result = best_result(
            basic_results,
            model_name
        )

        print(f"\n{MODEL_NAMES[model_name]}")
        print(f'Лучший метод: {result["method"]}')
        print(f'Размер батча: {result["batch_size"]}')
        print(f'SSE = {result["metrics"]["SSE"]:.8f}')
        print(f'R2 = {result["metrics"]["R2"]:.8f}')

    elapsed = time.perf_counter() - start_time

    print(f"\nВремя выполнения: {elapsed:.2f} с")

    print(
        f"\nГрафики и таблицы сохранены в:\n"
        f"{RESULTS_DIR}"
    )

    print("\nВсе задачи выполнены.")


if __name__ == "__main__":
    main()