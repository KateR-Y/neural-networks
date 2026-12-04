import numpy as np
import math


def jacobi(A, eps=1e-12, max_iterations=100000):
    try:
        if np.iscomplexobj(A):
            raise ValueError("Матрица должна быть действительной")
        A = np.array(A, dtype=float, copy=True)
    except (ValueError, TypeError, OverflowError) as error:
        raise ValueError("Некорректная матрица") from error

    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("Матрица должна быть квадратной")

    if A.shape[0] == 0:
        raise ValueError("Матрица не должна быть пустой")

    if not np.all(np.isfinite(A)):
        raise ValueError("Элементы матрицы должны быть конечными")

    if not np.array_equal(A, A.T):
        raise ValueError("Матрица должна быть симметричной")

    try:
        eps = float(eps)
    except (ValueError, TypeError, OverflowError) as error:
        raise ValueError("Некорректная точность") from error

    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("Точность должна быть положительной")

    if (isinstance(max_iterations, bool)
            or not isinstance(max_iterations, int)
            or max_iterations <= 0):
        raise ValueError("Некорректное число итераций")

    n = A.shape[0]
    V = np.eye(n)
    iterations = 0

    scale = np.max(np.abs(A))

    if scale == 0:
        return np.zeros(n), V

    with np.errstate(over="raise", invalid="raise",
                     divide="raise", under="ignore"):

        try:
            A /= scale

            while True:
                S = np.sum(np.triu(A, k=1) ** 2)

                if S < eps:
                    eigenvalues = np.diag(A).copy() * scale
                    order = np.argsort(eigenvalues)

                    return eigenvalues[order], V[:, order]

                for p in range(n - 1):
                    for q in range(p + 1, n):

                        apq = float(A[p, q])

                        if apq == 0:
                            continue

                        if iterations >= max_iterations:
                            raise RuntimeError(
                                "Метод Якоби не сошёлся"
                            )

                        d = float(A[q, q] - A[p, p])

                        if d == 0:
                            t = 1.0
                        else:
                            b = 2 * apq
                            t = b / (
                                d + math.copysign(
                                    math.hypot(d, b), d
                                )
                            )

                        c = 1 / math.sqrt(1 + t ** 2)
                        s = t * c

                        A[p, p] -= apq * t
                        A[q, q] += apq * t
                        A[p, q] = A[q, p] = 0

                        for r in range(n):
                            if r != p and r != q:
                                arp = A[r, p]
                                arq = A[r, q]

                                A[r, p] = A[p, r] = (
                                    arp - s * (
                                        arq + s / (1 + c) * arp
                                    )
                                )

                                A[r, q] = A[q, r] = (
                                    arq + s * (
                                        arp - s / (1 + c) * arq
                                    )
                                )

                            vrp = V[r, p]
                            vrq = V[r, q]

                            V[r, p] = vrp * c - vrq * s
                            V[r, q] = vrp * s + vrq * c

                        iterations += 1

        except FloatingPointError as error:
            raise ArithmeticError(
                "Ошибка численного вычисления"
            ) from error