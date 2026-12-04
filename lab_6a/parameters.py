import pandas as pd


def attention_parameters(d):
    #Количество обучаемых параметров Q, K и V
    weights = 3 * d ** 2
    biases = 3 * d

    return weights + biases


def attention_matrix_elements(n):
    #Количество элементов матрицы внимания
    return n ** 2


def perceptron_parameters(n, d, h=None):
    #Количество параметров двухслойного перцептрона
    input_size = n * d
    output_size = n * d

    if h is None:
        h = input_size

    weights = input_size * h + h * output_size
    biases = h + output_size

    return weights + biases


def compare_parameters(n_values, d_values):
    #Сравнение количества параметров моделей
    results = []

    for d in d_values:
        for n in n_values:
            attention = attention_parameters(d)
            matrix = attention_matrix_elements(n)
            perceptron = perceptron_parameters(n, d)

            results.append({
                "N": n,
                "D": d,
                "Attention": attention,
                "Attention matrix": matrix,
                "Perceptron": perceptron,
                "Ratio": perceptron / attention
            })

    return pd.DataFrame(results)