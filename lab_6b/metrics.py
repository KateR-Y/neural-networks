import numpy as np

def calculate_metrics(y, predictions):
    #Расчет характеристик качества модели
    residuals = y - predictions

    sse = np.sum(residuals**2)

    mse = np.mean(residuals**2)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(residuals))

    ss_tot = np.sum((y - np.mean(y))**2)

    r2 = 1 - sse / ss_tot

    return {
        "SSE": sse,
        "MSE": mse,
        "RMSE": rmse,
        "MAE": mae,
        "R2": r2
    }


def weights_norm(params, mask):
    #Евклидова норма весов модели
    return np.sqrt(
        np.sum(mask * params**2)
    )