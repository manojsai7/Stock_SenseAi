"""Shared training/serving contract for the directly supervised next-close model."""
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/price"
ART = ROOT / "models_price"
VERSION = "cnn-lstm-price-v1"
FEATURES = ["Open", "High", "Low", "Close", "Volume", "MA20"]
WINDOW = 30


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def clean(frame):
    df = frame.copy()
    df["Date"] = pd.to_datetime(df.Date).dt.strftime("%Y-%m-%d")
    df = df.drop_duplicates("Date", keep="last").sort_values("Date")
    mask = ((df[FEATURES[:5]] > 0).all(axis=1) &
            (df.High >= df[["Open", "Close"]].max(axis=1)) &
            (df.Low <= df[["Open", "Close"]].min(axis=1)) &
            np.isfinite(df[FEATURES[:5]]).all(axis=1))
    df = df.loc[mask].reset_index(drop=True)
    df["MA20"] = df.Close.rolling(20).mean()
    return df


def scale(x, meta):
    return ((x - np.array(meta["min"])) / np.array(meta["range"])).astype("float32")


def prices(output, meta):
    return np.asarray(output).reshape(-1).astype(float) * meta["range"][3] + meta["min"][3]

