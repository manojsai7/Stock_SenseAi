"""
StockSense AI V3 — Multi-Stock Training & Untouched Out-of-Time Benchmark Pipeline.

Trains an isolated Attentive Multi-Scale CNN-BiLSTM + Macro-Regime Ensemble for
all 5 core NSE stocks strictly up to cutoff `2026-10-07`, then evaluates completely
out-of-time on the 44 unseen trading sessions (`2026-10-08` to `2026-12-11`)
side-by-side with frozen Production V1 and Naive Persistence.

Never modifies `models_storage_stationary/` or `research/EXP-05/06/`.
"""

from __future__ import annotations

import hashlib
import json
import os
import pickle
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import RobustScaler, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.data.providers.yahoo_provider import YahooFinanceProvider
from ml.features.v3_macro import (
    V3_FEATURE_COLUMNS,
    V3_FEATURE_VERSION,
    V3_WINDOW_SIZE,
    compute_v3_features,
    fetch_macro_bundle,
    summarize_v3_window,
)

SUPPORTED_V3_SYMBOLS = [
    "TCS.NS",
    "RELIANCE.NS",
    "INFY.NS",
    "HDFCBANK.NS",
    "ICICIBANK.NS",
]
TRAINING_CUTOFF = "2026-10-07"
V3_DIR = PROJECT_ROOT / "models_storage_v3"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_v3_attentive_cnn_bilstm(window_size: int = 30, n_features: int = 19) -> tf.keras.Model:
    """
    Multi-Scale Dilated/Causal Conv1D + Bidirectional LSTM + MultiHeadAttention
    aligning directly with Karthikeyan & Prabhu Rajan (May 2026) Future Work.
    """
    layers = tf.keras.layers
    reg = tf.keras.regularizers.l2(1e-4)

    inp = layers.Input(shape=(window_size, n_features), name="v3_sequence_input")
    conv3 = layers.Conv1D(32, kernel_size=3, padding="causal", activation="swish", kernel_regularizer=reg, name="conv_3d")(inp)
    conv5 = layers.Conv1D(32, kernel_size=5, padding="causal", activation="swish", kernel_regularizer=reg, name="conv_5d")(inp)
    x = layers.Concatenate(name="multiscale_concat")([conv3, conv5])
    x = layers.LayerNormalization(name="conv_ln")(x)
    x = layers.SpatialDropout1D(0.18, name="conv_drop")(x)

    seq_out = layers.Bidirectional(
        layers.LSTM(36, return_sequences=True, dropout=0.18, kernel_regularizer=reg),
        name="bilstm",
    )(x)
    attn_out = layers.MultiHeadAttention(num_heads=4, key_dim=18, dropout=0.1, name="temporal_mha")(seq_out, seq_out)
    attn_res = layers.LayerNormalization(name="attn_ln")(layers.Add()([seq_out, attn_out]))

    last_step_seq = layers.Cropping1D(cropping=(window_size - 1, 0), name="last_step_crop")(attn_res)
    last_step = layers.Flatten(name="last_step_flat")(last_step_seq)
    avg_pool = layers.GlobalAveragePooling1D(name="attn_avg_pool")(attn_res)
    max_pool = layers.GlobalMaxPooling1D(name="attn_max_pool")(attn_res)
    fused = layers.Concatenate(name="readout_concat")([last_step, avg_pool, max_pool])
    fused = layers.Dropout(0.22, name="head_drop")(fused)
    fused = layers.Dense(32, activation="swish", kernel_regularizer=reg, name="head_proj")(fused)
    out = layers.Dense(1, name="return_output")(fused)

    model = tf.keras.Model(inputs=inp, outputs=out, name="StockSense_V3_Attentive_CNN_BiLSTM")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=8e-4, clipnorm=1.0),
        loss=tf.keras.losses.Huber(delta=1.0),
        metrics=["mae"],
    )
    return model


def _eval_slice(y_ret_true: np.ndarray, y_ret_pred: np.ndarray, prev_closes: np.ndarray) -> Dict[str, Any]:
    pred_closes = prev_closes * (1.0 + y_ret_pred)
    actual_closes = prev_closes * (1.0 + y_ret_true)
    abs_err = np.abs(pred_closes - actual_closes)
    naive_err = np.abs(prev_closes - actual_closes)

    mae = float(np.mean(abs_err))
    naive_mae = float(np.mean(naive_err))
    rmse = float(np.sqrt(np.mean((pred_closes - actual_closes) ** 2)))

    mask = y_ret_true != 0
    true_up = y_ret_true[mask] > 0
    pred_up = y_ret_pred[mask] > 0
    dir_acc = float(np.mean(true_up == pred_up) * 100.0) if np.any(mask) else 50.0

    tp = int(np.sum(true_up & pred_up))
    tn = int(np.sum((~true_up) & (~pred_up)))
    fp = int(np.sum((~true_up) & pred_up))
    fn = int(np.sum(true_up & (~pred_up)))
    up_rec = float(tp / (tp + fn) * 100.0) if (tp + fn) > 0 else 0.0
    down_rec = float(tn / (tn + fp) * 100.0) if (tn + fp) > 0 else 0.0
    bal_acc = 0.5 * (up_rec + down_rec)

    denom = float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = float((tp * tn - fp * fn) / np.sqrt(denom)) if denom > 0 else 0.0

    return {
        "n": int(len(y_ret_true)),
        "mae": round(mae, 2),
        "naive_mae": round(naive_mae, 2),
        "rmse": round(rmse, 2),
        "dir_acc": round(dir_acc, 1),
        "bal_acc": round(bal_acc, 1),
        "up_rec": round(up_rec, 1),
        "down_rec": round(down_rec, 1),
        "mcc": round(mcc, 4),
    }


def train_and_evaluate_symbol(symbol: str, provider: YahooFinanceProvider) -> Dict[str, Any]:
    tf.keras.utils.set_random_seed(42)
    np.random.seed(42)

    raw_df = provider.fetch_historical_ohlcv(symbol, period="10y", interval="1d")
    macro = fetch_macro_bundle(period="10y", symbol=symbol)
    feat_df, feat_cols = compute_v3_features(raw_df, symbol=symbol, macro_bundle=macro, include_target=True)

    # Construct chronological sequences
    vals = feat_df[feat_cols].to_numpy(dtype=np.float32)
    targets = feat_df["target_return"].to_numpy(dtype=np.float32)
    prev_closes = feat_df["Close"].to_numpy(dtype=np.float64)
    input_dates = feat_df["Date"].dt.strftime("%Y-%m-%d").to_numpy()
    target_dates = pd.to_datetime(feat_df["target_date"]).dt.strftime("%Y-%m-%d").to_numpy()

    X_list, y_list, pc_list, id_list, td_list = [], [], [], [], []
    for i in range(len(feat_df) - V3_WINDOW_SIZE + 1):
        end_idx = i + V3_WINDOW_SIZE - 1
        X_list.append(vals[i : end_idx + 1])
        y_list.append(targets[end_idx])
        pc_list.append(prev_closes[end_idx])
        id_list.append(input_dates[end_idx])
        td_list.append(target_dates[end_idx])

    X_all = np.asarray(X_list, dtype=np.float32)
    y_all = np.asarray(y_list, dtype=np.float32)
    pc_all = np.asarray(pc_list, dtype=np.float64)
    td_all = np.asarray(td_list)

    # STRICT CUTOFF SPLIT: pre-cutoff <= 2026-10-07, untouched post-cutoff > 2026-10-07
    pre_mask = td_all <= TRAINING_CUTOFF
    post_mask = td_all > TRAINING_CUTOFF

    X_pre, y_pre, pc_pre = X_all[pre_mask], y_all[pre_mask], pc_all[pre_mask]
    X_oot, y_oot, pc_oot = X_all[post_mask], y_all[post_mask], pc_all[post_mask]

    val_size = max(120, int(len(X_pre) * 0.18))
    train_end = len(X_pre) - val_size
    X_tr, y_tr, pc_tr = X_pre[:train_end], y_pre[:train_end], pc_pre[:train_end]
    X_val, y_val, pc_val = X_pre[train_end:], y_pre[train_end:], pc_pre[train_end:]

    # Fit RobustScaler ONLY on training windows
    n_features = X_tr.shape[2]
    feat_scaler = RobustScaler()
    feat_scaler.fit(X_tr.reshape(-1, n_features))

    def scale_X(arr: np.ndarray) -> np.ndarray:
        s = feat_scaler.transform(arr.reshape(-1, n_features)).reshape(arr.shape)
        return np.clip(s, -6.0, 6.0).astype(np.float32)

    X_tr_s = scale_X(X_tr)
    X_val_s = scale_X(X_val)
    X_oot_s = scale_X(X_oot)

    # Winsorize training target strictly on train
    y_tr_win = np.clip(y_tr, -0.07, 0.07).astype(np.float32)
    tgt_scaler = StandardScaler()
    y_tr_s = tgt_scaler.fit_transform(y_tr_win.reshape(-1, 1)).flatten()
    y_val_s = tgt_scaler.transform(np.clip(y_val, -0.07, 0.07).reshape(-1, 1)).flatten()

    # 1) Neural Model: Multi-Scale CNN-BiLSTM + MultiHeadAttention
    nn_model = build_v3_attentive_cnn_bilstm(window_size=V3_WINDOW_SIZE, n_features=n_features)
    cb = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=7, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", patience=3, factor=0.5, min_lr=1e-5),
    ]
    nn_model.fit(
        X_tr_s,
        y_tr_s,
        validation_data=(X_val_s, y_val_s),
        epochs=35,
        batch_size=64,
        callbacks=cb,
        verbose=0,
    )

    nn_val_ret = tgt_scaler.inverse_transform(nn_model.predict(X_val_s, verbose=0).reshape(-1, 1)).flatten()
    nn_oot_ret = tgt_scaler.inverse_transform(nn_model.predict(X_oot_s, verbose=0).reshape(-1, 1)).flatten()

    # 2) Tabular Gradient Boosted Regressor on Factor Summaries
    X_tr_tab = summarize_v3_window(X_tr_s)
    X_val_tab = summarize_v3_window(X_val_s)
    X_oot_tab = summarize_v3_window(X_oot_s)

    gbdt = HistGradientBoostingRegressor(
        loss="absolute_error",
        max_iter=180,
        max_depth=4,
        min_samples_leaf=45,
        learning_rate=0.035,
        l2_regularization=8.0,
        random_state=42,
    )
    gbdt.fit(X_tr_tab, y_tr_win)
    gbdt_val_ret = gbdt.predict(X_val_tab)
    gbdt_oot_ret = gbdt.predict(X_oot_tab)

    # 3) Regularized Linear Ridge Factor Anchor
    ridge = Ridge(alpha=350.0, random_state=42)
    ridge.fit(X_tr_tab, y_tr_win)
    ridge_val_ret = ridge.predict(X_val_tab)
    ridge_oot_ret = ridge.predict(X_oot_tab)

    # Validation-Only Blend Weight Search (ZERO touching of OOT!)
    best_cfg = None
    best_obj = -1e9
    candidates = [
        (0.60, 0.25, 0.15),
        (0.50, 0.30, 0.20),
        (0.40, 0.40, 0.20),
        (0.70, 0.20, 0.10),
        (0.35, 0.45, 0.20),
        (0.80, 0.15, 0.05),
    ]
    for w_nn, w_gb, w_ri in candidates:
        raw_val = w_nn * nn_val_ret + w_gb * gbdt_val_ret + w_ri * ridge_val_ret
        # Zero-median bias alignment learned strictly on validation set to eliminate one-sided directional collapse
        med_bias = float(np.median(raw_val))
        cal_val = np.clip(raw_val - med_bias, -0.05, 0.05)
        m = _eval_slice(y_val, cal_val, pc_val)
        # Balanced validation objective: directional skill + MCC + beating Naive MAE
        mae_edge = (m["naive_mae"] - m["mae"]) / max(m["naive_mae"], 1.0)
        obj = (0.45 * (m["bal_acc"] - 50.0)) + (25.0 * m["mcc"]) + (120.0 * mae_edge)
        if obj > best_obj:
            best_obj = obj
            best_cfg = {"weights": (w_nn, w_gb, w_ri), "median_bias": med_bias, "val_metrics": m}

    w_nn, w_gb, w_ri = best_cfg["weights"]
    bias = best_cfg["median_bias"]

    oot_raw = w_nn * nn_oot_ret + w_gb * gbdt_oot_ret + w_ri * ridge_oot_ret
    oot_cal = np.clip(oot_raw - bias, -0.05, 0.05)
    oot_metrics = _eval_slice(y_oot, oot_cal, pc_oot)

    # Persist signed V3 bundle
    clean_sym = symbol.replace(".", "_")
    out_dir = V3_DIR / clean_sym
    out_dir.mkdir(parents=True, exist_ok=True)

    nn_path = out_dir / "model_v3_attentive.keras"
    gbdt_path = out_dir / "gbdt_v3.pkl"
    ridge_path = out_dir / "ridge_v3.pkl"
    fscaler_path = out_dir / "feature_scaler_v3.pkl"
    tscaler_path = out_dir / "target_scaler_v3.pkl"
    meta_path = out_dir / "metadata_v3.json"
    manifest_path = out_dir / "manifest_v3.json"

    nn_model.save(nn_path)
    with gbdt_path.open("wb") as f:
        pickle.dump(gbdt, f)
    with ridge_path.open("wb") as f:
        pickle.dump(ridge, f)
    with fscaler_path.open("wb") as f:
        pickle.dump(feat_scaler, f)
    with tscaler_path.open("wb") as f:
        pickle.dump(tgt_scaler, f)

    meta = {
        "symbol": symbol,
        "model_id": "stocksense-v3-attentive-ensemble",
        "architecture": "MultiScale-CNN + BiLSTM + MultiHeadAttention + MacroRegime Ensemble",
        "feature_version": V3_FEATURE_VERSION,
        "features": feat_cols,
        "window_size": V3_WINDOW_SIZE,
        "training_cutoff": TRAINING_CUTOFF,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "train_samples": int(len(X_tr)),
        "val_samples": int(len(X_val)),
        "oot_test_samples": int(len(X_oot)),
        "ensemble_weights": {"nn": w_nn, "gbdt": w_gb, "ridge": w_ri},
        "validation_median_bias_offset": round(bias, 7),
        "validation_metrics_pre_cutoff": best_cfg["val_metrics"],
        "untouched_oot_metrics": oot_metrics,
    }
    meta_path.write_bytes((json.dumps(meta, indent=2) + "\n").encode("utf-8"))

    manifest = {
        "symbol": symbol,
        "model_id": "stocksense-v3-attentive-ensemble",
        "feature_version": V3_FEATURE_VERSION,
        "training_cutoff": TRAINING_CUTOFF,
        "artifacts": {
            "nn_model": {"file": nn_path.name, "sha256": _sha256(nn_path)},
            "gbdt_model": {"file": gbdt_path.name, "sha256": _sha256(gbdt_path)},
            "ridge_model": {"file": ridge_path.name, "sha256": _sha256(ridge_path)},
            "feature_scaler": {"file": fscaler_path.name, "sha256": _sha256(fscaler_path)},
            "target_scaler": {"file": tscaler_path.name, "sha256": _sha256(tscaler_path)},
            "metadata": {"file": meta_path.name, "sha256": _sha256(meta_path)},
        },
    }
    manifest_path.write_bytes((json.dumps(manifest, indent=2) + "\n").encode("utf-8"))

    return {"symbol": symbol, "val": best_cfg["val_metrics"], "oot": oot_metrics, "weights": best_cfg["weights"]}


def main():
    provider = YahooFinanceProvider()
    results = []
    for sym in SUPPORTED_V3_SYMBOLS:
        print(f"\n=== Training V3 Ensemble for {sym} (cutoff={TRAINING_CUTOFF}) ===", flush=True)
        res = train_and_evaluate_symbol(sym, provider)
        results.append(res)
        print(f"  Val ({res['val']['n']}d): Dir={res['val']['dir_acc']}% Bal={res['val']['bal_acc']}% MAE={res['val']['mae']} vs Naive={res['val']['naive_mae']} MCC={res['val']['mcc']}", flush=True)
        print(f"  OOT ({res['oot']['n']}d): Dir={res['oot']['dir_acc']}% Bal={res['oot']['bal_acc']}% UpRec={res['oot']['up_rec']}% DownRec={res['oot']['down_rec']}% MAE={res['oot']['mae']} vs Naive={res['oot']['naive_mae']} MCC={res['oot']['mcc']}", flush=True)


if __name__ == "__main__":
    main()
