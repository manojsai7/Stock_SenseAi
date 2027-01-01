"""python -m scripts.train_price. Train offline only. Each split is by target date."""
import os
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "3")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
import json
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from sklearn.neighbors import KNeighborsRegressor
from ml.price import ART, DATA, FEATURES, WINDOW, VERSION, clean, scale, prices, digest


def build(hybrid):
    L = keras.layers
    inputs = x = L.Input((WINDOW, 6))
    if hybrid:
        x = L.Conv1D(32, 3, activation="relu", padding="same")(x)
        x = L.MaxPooling1D(2)(x)
    x = L.LSTM(24)(x)
    x = L.Dropout(.15)(x)
    x = L.Dense(12, activation="relu")(x)
    delta = L.Dense(1, kernel_initializer="zeros")(x)
    # Identity path anchors the level outside the training range. Loss is on next close.
    last = L.Flatten()(L.Cropping1D((WINDOW-1, 0))(inputs))
    anchor = L.Dense(1, use_bias=False, trainable=False,
                     kernel_initializer=keras.initializers.Constant([[0.],[0.],[0.],[1.],[0.],[0.]]))(last)
    model = keras.Model(inputs, L.Add()([anchor, delta]))
    model.compile(keras.optimizers.Adam(.001), loss="mse")
    return model


def metrics(y, pred, prev):
    err = pred - y
    return dict(mse=float(np.mean(err**2)), rmse=float(np.sqrt(np.mean(err**2))),
                mae=float(np.mean(abs(err))), mape=float(np.mean(abs(err/y))*100),
                direction=float(np.mean(np.sign(pred-prev)==np.sign(y-prev))*100))


def run(path, paper):
    symbol = path.stem
    raw = pd.read_csv(path)
    if paper:
        raw = raw[raw.Date < "2025-01-01"]
    if raw.empty:
        return
    df = clean(raw)
    jumps = df.loc[df.Close.pct_change().abs() > .20, "Date"].tolist()
    if jumps:
        raise ValueError((symbol, "Review possible corporate actions", jumps))
    frame = df.dropna().reset_index(drop=True)
    values = frame[FEATURES].to_numpy(float)
    n = len(frame)-WINDOW
    a, b = int(.7*n), int(.85*n)
    if n < 150:
        raise ValueError("Insufficient windows")
    directory = ART / ("paper" if paper else "current") / symbol
    directory.mkdir(parents=True, exist_ok=True)
    train = values[:a+WINDOW]
    dates = frame.Date.iloc[WINDOW:].tolist()
    meta = dict(symbol=symbol, pipeline_version=VERSION, features=FEATURES, window=WINDOW,
                min=train.min(axis=0).tolist(), range=np.ptp(train, axis=0).tolist(),
                rows=len(df), excluded=sorted(set(raw.Date)-set(df.Date)), data_hash=digest(path),
                start=df.Date.iloc[0], end=dates[-1], train_end=dates[a-1],
                validation_end=dates[b-1], test_start=dates[b], split=[a,b-a,n-b])
    if min(meta["range"]) <= 0:
        raise ValueError("Constant input")
    scaled = scale(values, meta)
    X = np.array([scaled[i:i+WINDOW] for i in range(n)])
    y = scaled[WINDOW:,3:4]
    actual = values[WINDOW+b:,3]
    prev = values[WINDOW+b-1:-1,3]
    preds = {"Previous close":prev}
    knn = KNeighborsRegressor(5).fit(X[:a].reshape(a,-1),y[:a])
    preds["KNN"] = prices(knn.predict(X[b:].reshape(n-b,-1)),meta)
    for hybrid in [False, True]:
        keras.backend.clear_session()
        keras.utils.set_random_seed(42)
        model = build(hybrid)
        losses, best, stale = [], np.inf, 0
        rng = np.random.default_rng(42)
        for epoch in range(24):
            order = rng.permutation(a)
            for i in range(0,a,64):
                idx = order[i:i+64]
                model.train_on_batch(X[idx], y[idx])
            val = model(X[:b],training=False).numpy()
            err = (val-y[:b])**2
            loss = float(err[a:].mean())
            losses.append([float(err[:a].mean()), loss])
            if loss < best:
                best, stale, weights = loss, 0, model.get_weights()
            else:
                stale += 1
                if stale >= 5:
                    break
        model.set_weights(weights)
        preds["CNN-LSTM" if hybrid else "LSTM"] = prices(model(X[b:],training=False),meta)
    meta["loss"] = losses
    meta["epoch"] = int(np.argmin(np.array(losses)[:,1]))+1
    meta["metrics"] = {k:metrics(actual,v,prev) for k,v in preds.items()}
    meta["ledger"] = [dict(date=d, actual=float(actual[i]), **{k:float(v[i]) for k,v in preds.items()})
                      for i,d in enumerate(dates[b:])]
    dest = directory/"model.keras"
    model.save(dest)
    meta["model_hash"] = digest(dest)
    loaded = keras.models.load_model(dest,compile=False)
    np.testing.assert_allclose(prices(loaded(X[b:],training=False),meta),preds["CNN-LSTM"],atol=.001)
    (directory/"report.json").write_text(json.dumps(meta,allow_nan=False),encoding="utf8")
    print(symbol, paper, meta["split"], meta["excluded"], {k:round(v["mae"],3) for k,v in meta["metrics"].items()},flush=True)


if __name__ == "__main__":
    for paper in [False, True]:
        for path in sorted(DATA.glob("*.csv")):
            run(path, paper)

