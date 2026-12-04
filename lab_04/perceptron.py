import numpy as np

class Perceptron:

    def __init__(self, n_inputs, n_hidden, seed=42):
        rng = np.random.default_rng(seed)

        # Веса и смещения скрытого слоя
        self.W1 = rng.normal(
            0, np.sqrt(2 / n_inputs),
            size=(n_inputs, n_hidden)
        )
        self.b1 = np.zeros(n_hidden)

        # Веса и смещение выходного слоя
        self.W2 = rng.normal(
            0, np.sqrt(1 / n_hidden),
            size=n_hidden
        )
        self.b2 = 0.0

    @staticmethod
    def relu(z):
        return np.maximum(0, z)

    @staticmethod
    def relu_derivative(z):
        return (z > 0).astype(float)

    def forward(self, X):
        # Расчет скрытого слоя
        Z1 = X @ self.W1 + self.b1
        A1 = self.relu(Z1)

        # Расчет выходного слоя
        y_pred = A1 @ self.W2 + self.b2

        return y_pred, Z1, A1

    def predict(self, X):
        y_pred, _, _ = self.forward(X)
        return y_pred