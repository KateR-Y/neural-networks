import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler

DATA_PATH = Path(__file__).resolve().parent / "lipo.csv"


def load_data():
    df = pd.read_csv(DATA_PATH, sep=None, engine="python")
    df.columns = df.columns.str.strip()

    features = [
        "RNH2", "R2NH", "R3N", "ROPO3", "ROH",
        "RCHO", "RCOR", "RCOOH", "RCOOR", "ROR",
        "RSO2NR", "RSR", "RF", "RCl", "RBr",
        "RSO2R", "C", "RINGS", "AROMATIC",
        "HBA1", "HBA2", "HBD", "PSA", "MR"
    ]

    X = df[features].to_numpy(dtype=float)
    y = df["logP"].to_numpy(dtype=float)

    return X, y, features


def normalize_data(X):
    scaler = StandardScaler()
    X_normalized = scaler.fit_transform(X)

    return X_normalized, scaler