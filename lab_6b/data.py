import numpy as np

X = np.array([
    0.03, 0.19, 0.34, 0.46,
    0.78, 0.81, 1.08, 1.18,
    1.39, 1.60, 1.65, 1.90
])

Y = np.array([
    0.67, 0.85, 1.05, 1.00,
    1.40, 1.50, 1.30, 1.54,
    1.55, 1.68, 1.73, 1.60
])

SEED = 42
EPOCHS = 3000
DIFF_STEP = 1e-5

BATCH_SIZES = [1, 2, 4, 6, 12]

LEARNING_RATES = {
    "GD": 0.005,
    "SGD": 0.001,
    "Nesterov": 0.0005,
    "Adam": 0.01
}

MOMENTUM = 0.9
BETA1 = 0.9
BETA2 = 0.999
EPSILON = 1e-8

REGULARIZATION = [0.0, 0.01, 0.1, 1.0]