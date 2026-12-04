import numpy as np

def gaussian_ensemble(n, count, rng):
    matrices = rng.normal(0, 1, size=(count, n, n))
    return matrices + matrices.transpose(0, 2, 1)

def binary_ensemble(n, count, rng):
    matrices = rng.choice([-1, 1], size=(count, n, n))
    return matrices + matrices.transpose(0, 2, 1)