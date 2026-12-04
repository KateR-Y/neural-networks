import numpy as np
from sklearn.neural_network import MLPRegressor


def train_sklearn(X, y, n_hidden):
    model = MLPRegressor(
        hidden_layer_sizes=(n_hidden,),
        activation="relu",
        solver="sgd",
        learning_rate="constant",
        learning_rate_init=0.01,
        max_iter=50000,
        tol=1e-6,
        alpha=0.0,
        momentum=0.0,
        batch_size=len(y),
        shuffle=False,
        random_state=42,
        n_iter_no_change=50000
    )

    model.fit(X, y)

    predictions = model.predict(X)
    mse = np.mean((y - predictions) ** 2)

    return {
        "model": model,
        "predictions": predictions,
        "loss": mse,
        "iterations": model.n_iter_,
        "history": model.loss_curve_
    }