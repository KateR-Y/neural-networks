import numpy as np


def softmax_columns(z):
    #Вычисление Softmax по столбцам
    z = z - np.max(z, axis=0, keepdims=True)
    exp_z = np.exp(z)

    return exp_z / np.sum(exp_z, axis=0, keepdims=True)


class SelfAttention:

    def __init__(self, d, seed=42):
        rng = np.random.default_rng(seed)

        # Матрицы весов запросов, ключей и значений
        self.Wq = rng.normal(0, 1 / np.sqrt(d), (d, d))
        self.Wk = rng.normal(0, 1 / np.sqrt(d), (d, d))
        self.Wv = rng.normal(0, 1 / np.sqrt(d), (d, d))

        # Векторы смещений
        self.bq = rng.normal(0, 0.1, (d, 1))
        self.bk = rng.normal(0, 0.1, (d, 1))
        self.bv = rng.normal(0, 0.1, (d, 1))

        self.d = d

    def forward(self, X):
        #Прямое вычисление самовнимания

        # Формирование запросов, ключей и значений
        Q = self.Wq @ X + self.bq
        K = self.Wk @ X + self.bk
        V = self.Wv @ X + self.bv

        # Вычисление оценок внимания
        scores = K.T @ Q / np.sqrt(self.d)

        # Матрица внимания
        A = softmax_columns(scores)

        # Выход блока самовнимания
        Y = V @ A

        return Y, A


def permutation_matrix(n, seed=42):
    #Создание случайной матрицы перестановки
    rng = np.random.default_rng(seed)
    permutation = rng.permutation(n)

    return np.eye(n)[:, permutation]


def check_equivariance(X, P, model):
    #Проверка эквивариантности самовнимания

    # Самовнимание для исходной матрицы
    Y, A = model.forward(X)

    # Перестановка входных векторов
    X_permuted = X @ P

    # Самовнимание после перестановки
    Y_permuted, A_permuted = model.forward(X_permuted)

    # Перестановка исходного результата
    Y_expected = Y @ P
    A_expected = P.T @ A @ P

    # Разность результатов
    difference = Y_permuted - Y_expected

    return {
        "X": X,
        "P": P,
        "X_permuted": X_permuted,
        "Y": Y,
        "A": A,
        "Y_permuted": Y_permuted,
        "Y_expected": Y_expected,
        "A_permuted": A_permuted,
        "A_expected": A_expected,
        "difference": difference,
        "max_error": np.max(np.abs(difference)),
        "equivariant": np.allclose(
            Y_permuted, Y_expected,
            atol=1e-12, rtol=0
        ),
        "attention_equivariant": np.allclose(
            A_permuted, A_expected,
            atol=1e-12, rtol=0
        )
    }