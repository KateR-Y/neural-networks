import numpy as np
from jacobi import jacobi


A = np.array([
    [4, 2, 1],
    [2, 3, 2],
    [1, 2, 5]
], dtype=float)

eigenvalues, eigenvectors = jacobi(A)

print("Исходная матрица:")
print(A)

print("\nСобственные числа:")
print(eigenvalues)

print("\nСобственные векторы:")
print(eigenvectors)