import numpy as np
import pytest

from jacobi import jacobi


def test_eigenvalues():
    A = np.array([
        [4, 2, 1],
        [2, 3, 2],
        [1, 2, 5]
    ], dtype=float)

    values, _ = jacobi(A)
    expected = np.linalg.eigvalsh(A)

    assert np.allclose(values, expected, atol=1e-5)


def test_eigenvectors():
    A = np.array([
        [4, 2, 1],
        [2, 3, 2],
        [1, 2, 5]
    ], dtype=float)

    values, vectors = jacobi(A)

    assert np.allclose(
        A @ vectors,
        vectors @ np.diag(values),
        atol=1e-5
    )


def test_orthogonality():
    A = np.array([
        [4, 2, 1],
        [2, 3, 2],
        [1, 2, 5]
    ], dtype=float)

    _, vectors = jacobi(A)

    assert np.allclose(
        vectors.T @ vectors,
        np.eye(3),
        atol=1e-10
    )


def test_diagonal_matrix():
    A = np.diag([5, 1, 3])

    values, vectors = jacobi(A)

    assert np.allclose(values, [1, 3, 5])
    assert np.allclose(
        A @ vectors,
        vectors @ np.diag(values)
    )


def test_zero_matrix():
    A = np.zeros((3, 3))

    values, vectors = jacobi(A)

    assert np.allclose(values, np.zeros(3))
    assert np.allclose(vectors, np.eye(3))


def test_identity_matrix():
    values, vectors = jacobi(np.eye(3))

    assert np.allclose(values, np.ones(3))
    assert np.allclose(vectors, np.eye(3))


def test_single_element():
    values, vectors = jacobi([[7]])

    assert np.allclose(values, [7])
    assert np.allclose(vectors, [[1]])


def test_equal_diagonal_elements():
    A = np.array([
        [2, 1],
        [1, 2]
    ])

    values, _ = jacobi(A)

    assert np.allclose(values, [1, 3])


@pytest.mark.parametrize("n", [2, 5, 10, 20])
def test_random_symmetric_matrix(n):
    rng = np.random.default_rng(42)

    B = rng.normal(size=(n, n))
    A = (B + B.T) / 2

    values, vectors = jacobi(A)
    expected = np.linalg.eigvalsh(A)

    assert np.allclose(values, expected, atol=1e-5)
    assert np.allclose(
        A @ vectors,
        vectors @ np.diag(values),
        atol=1e-5
    )


@pytest.mark.parametrize("scale", [1e-150, 1e150])
def test_matrix_scaling(scale):
    A = scale * np.array([
        [2, 1],
        [1, 2]
    ])

    values, _ = jacobi(A)

    assert np.allclose(
        values / scale,
        [1, 3],
        atol=1e-10
    )


@pytest.mark.parametrize("A", [
    [[1, 2, 3], [4, 5, 6]],
    [[1, 2], [3, 4]],
    [],
    [1, 2, 3],
    [[np.nan]],
    [[np.inf]],
    [[1 + 2j]],
    [["abc"]]
])
def test_invalid_matrix(A):
    with pytest.raises(ValueError):
        jacobi(A)


@pytest.mark.parametrize("eps", [
    0, -1, np.nan, np.inf, "abc"
])
def test_invalid_precision(eps):
    with pytest.raises(ValueError):
        jacobi(np.eye(2), eps=eps)


@pytest.mark.parametrize("limit", [
    0, -1, 1.5, True
])
def test_invalid_iteration_limit(limit):
    with pytest.raises(ValueError):
        jacobi(np.eye(2), max_iterations=limit)


def test_iteration_limit():
    A = np.array([
        [4, 2, 1],
        [2, 3, 2],
        [1, 2, 5]
    ])

    with pytest.raises(RuntimeError):
        jacobi(A, max_iterations=1)


def test_original_matrix_unchanged():
    A = np.array([
        [4., 2.],
        [2., 3.]
    ])

    original = A.copy()
    jacobi(A)

    assert np.array_equal(A, original)