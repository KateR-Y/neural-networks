import numpy as np
import pandas as pd
from pathlib import Path

DATA_PATH = Path(__file__).resolve().parent / "lipo.csv"

def load_data():
    df = pd.read_csv(DATA_PATH)

    substances = df["Вещество"].to_numpy()
    y = df["logP"].to_numpy(dtype=float)

    features = df.drop(columns=["Вещество", "logP"])
    feature_names = features.columns.tolist()
    X = features.to_numpy(dtype=float)

    X = np.column_stack((np.ones(len(y)), X))
    feature_names.insert(0, "Intercept")

    return X, y, feature_names, substances