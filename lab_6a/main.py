from pathlib import Path

import numpy as np
import pandas as pd

from parameters import (
    attention_parameters,
    attention_matrix_elements,
    perceptron_parameters,
    compare_parameters
)

from attention import (
    SelfAttention,
    permutation_matrix,
    check_equivariance
)

from softmax import analyze_softmax

from plots import (
    plot_parameter_comparison,
    plot_attention_matrix_size,
    plot_attention_matrices,
    plot_equivariance,
    plot_softmax_values,
    plot_softmax_log,
    plot_jacobian
)


RESULTS_DIR = Path(__file__).resolve().parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)


def print_section(title):
    print("\n" + "=" * 75)
    print(title)
    print("=" * 75)


def save_matrix(matrix, filename):
    pd.DataFrame(matrix).to_csv(
        RESULTS_DIR / filename,
        index=False,
        header=False
    )


def task1():
    print("ЗАДАЧА 1. КОЛИЧЕСТВО ПАРАМЕТРОВ")

    n = 4
    d = 8
    h = n * d

    print("\nОбщие формулы:")
    print("Self-Attention: 3D² + 3D")
    print("Матрица внимания: N² элементов")
    print("Перцептрон: 2NDH + H + ND")
    print("При H = ND: 2(ND)² + 2ND")

    print("\nПример расчета:")
    print(f"N = {n}")
    print(f"D = {d}")
    print(f"H = {h}")

    print(
        f"\nПараметры Self-Attention: "
        f"{attention_parameters(d)}"
    )

    print(
        f"Элементы матрицы внимания: "
        f"{attention_matrix_elements(n)}"
    )

    print(
        f"Параметры перцептрона: "
        f"{perceptron_parameters(n, d, h)}"
    )

    n_values = [2, 4, 8, 16, 32, 64]
    d_values = [4, 8, 16, 32]

    df = compare_parameters(n_values, d_values)

    print("\nСравнение архитектур:")
    print(df.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    ))

    df.to_csv(
        RESULTS_DIR / "task1_parameters.csv",
        index=False
    )

    return df


def task2():
    print("ЗАДАЧА 2. ЭКВИВАРИАНТНОСТЬ САМОВНИМАНИЯ")

    n = 4
    d = 3

    rng = np.random.default_rng(42)

    # Входные векторы расположены по столбцам
    X = rng.normal(0, 1, (d, n))

    # Матрица перестановки из условия задачи
    P = np.array([
        [0, 0, 1, 0],
        [1, 0, 0, 0],
        [0, 0, 0, 1],
        [0, 1, 0, 0]
    ])

    model = SelfAttention(d)

    result = check_equivariance(X, P, model)

    np.set_printoptions(
        precision=6,
        suppress=True
    )

    print("\nИсходная матрица X:")
    print(X)

    print("\nМатрица перестановки P:")
    print(P)

    print("\nМатрица XP:")
    print(result["X_permuted"])

    print("\nИсходная матрица внимания A:")
    print(result["A"])

    print("\nМатрица внимания после перестановки:")
    print(result["A_permuted"])

    print("\nМатрица P.T @ A @ P:")
    print(result["A_expected"])

    print("\nSa(X):")
    print(result["Y"])

    print("\nSa(XP):")
    print(result["Y_permuted"])

    print("\nSa(X)P:")
    print(result["Y_expected"])

    print("\nРазность результатов:")
    print(result["difference"])

    print(
        f"\nМаксимальная абсолютная ошибка: "
        f"{result['max_error']:.6e}"
    )

    print(
        f"Эквивариантность подтверждена: "
        f"{result['equivariant']}"
    )

    print(
        f"Преобразование матрицы внимания подтверждено: "
        f"{result['attention_equivariant']}"
    )

    # Дополнительная проверка на разных размерностях
    print("\nДополнительные численные эксперименты:")

    tests = []

    for n_test in [4, 8, 16, 32]:
        for d_test in [2, 4, 8]:

            X_test = rng.normal(
                0, 1, (d_test, n_test)
            )

            P_test = permutation_matrix(
                n_test, seed=123
            )

            model_test = SelfAttention(d_test)

            test = check_equivariance(
                X_test, P_test, model_test
            )

            tests.append({
                "N": n_test,
                "D": d_test,
                "Max error": test["max_error"],
                "Equivariant": test["equivariant"]
            })

    tests_df = pd.DataFrame(tests)

    print(tests_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.6e}"
    ))

    tests_df.to_csv(
        RESULTS_DIR / "task2_equivariance_tests.csv",
        index=False
    )

    matrices = {
        "X": result["X"],
        "P": result["P"],
        "attention": result["A"],
        "attention_permuted": result["A_permuted"],
        "attention_expected": result["A_expected"],
        "output_permuted": result["Y_permuted"],
        "output_expected": result["Y_expected"],
        "difference": result["difference"]
    }

    for name, matrix in matrices.items():
        save_matrix(
            matrix,
            f"task2_{name}.csv"
        )

    return result


def task3():
    print("ЗАДАЧА 3. ПРОИЗВОДНЫЕ ФУНКЦИИ SOFTMAX")

    z = np.array(
        [-3, 1, 100, 5, -1],
        dtype=float
    )

    result = analyze_softmax(z)

    y = result["y"]
    J = result["jacobian"]

    np.set_printoptions(
        precision=6,
        suppress=False,
        linewidth=150
    )

    print("\nИсходный вектор z:")
    print(z)

    print("\nЗначения Softmax:")

    for i, value in enumerate(y, start=1):
        print(f"y{i} = {value:.10e}")

    print(f"\nСумма вероятностей: {np.sum(y):.10f}")

    print("\nМатрица Якоби:")
    print(J)

    print("\nВсе 25 частных производных:")

    for i in range(len(z)):
        for j in range(len(z)):
            print(
                f"dy{i + 1}/dz{j + 1} = "
                f"{J[i, j]:.10e}"
            )

    print("\nЧисленная матрица Якоби:")
    print(result["numerical_jacobian"])

    print("\nСуммы элементов строк:")
    print(result["row_sums"])

    print("\nСуммы элементов столбцов:")
    print(result["column_sums"])

    print(
        f"\nМаксимальная вероятность: "
        f"{result['max_probability']:.10e}"
    )

    print(
        f"Максимальный модуль производной: "
        f"{result['max_derivative']:.10e}"
    )

    print(
        f"Норма матрицы Якоби: "
        f"{result['jacobian_norm']:.10e}"
    )

    print(
        f"Максимальное расхождение производных: "
        f"{result['max_difference']:.10e}"
    )

    values_df = pd.DataFrame({
        "Index": np.arange(1, len(z) + 1),
        "z": z,
        "Softmax": y
    })

    values_df.to_csv(
        RESULTS_DIR / "task3_softmax.csv",
        index=False
    )

    labels_y = [
        f"y{i + 1}" for i in range(len(z))
    ]

    labels_z = [
        f"z{i + 1}" for i in range(len(z))
    ]

    pd.DataFrame(
        J,
        index=labels_y,
        columns=labels_z
    ).to_csv(
        RESULTS_DIR / "task3_jacobian.csv"
    )

    pd.DataFrame(
        result["numerical_jacobian"],
        index=labels_y,
        columns=labels_z
    ).to_csv(
        RESULTS_DIR / "task3_numerical_jacobian.csv"
    )

    print("\nВывод:")
    print("Softmax находится в состоянии насыщения.")
    print("Вероятность y3 практически равна единице.")
    print("Остальные вероятности близки к нулю.")
    print("Все частные производные крайне малы.")
    print("Это свидетельствует о затухании градиентов.")

    return result


def main():

    parameters_df = task1()
    attention_result = task2()
    softmax_result = task3()

    # Задача 1
    plot_parameter_comparison(parameters_df)
    plot_attention_matrix_size(parameters_df)

    # Задача 2
    plot_attention_matrices(attention_result)
    plot_equivariance(attention_result)

    # Задача 3
    plot_softmax_values(
        softmax_result["z"],
        softmax_result["y"]
    )

    plot_softmax_log(softmax_result["y"])
    plot_jacobian(softmax_result["jacobian"])


if __name__ == "__main__":
    main()