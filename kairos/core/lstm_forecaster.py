"""LSTM forecaster (Agent 3 upgrade) — real PyTorch, runs on MPS/CPU.

Replaces the AR(p) forecaster with a small LSTM trained per sector across the
country panel. This mirrors the thesis's deep-learning forecasting (LSTM/TFT,
Ch. 16.9) at a runnable scale:

  - Input: sliding windows of log VA_Q growth per country, plus EMP growth,
    I_GFCF growth and the historical CRISIS dummy as extra covariates, plus
    the country's VoC class as a static one-hot.
  - The LSTM learns temporal dynamics shared across countries (panel pooling).
  - Output: multi-step-ahead growth forecast, then a crisis-overlay haircut.

Production split, mirroring how kairos/rl/train.py + agent_competitive_rl
handle the MADDPG policy: TRAINING (train_lstm_forecaster) is a separate,
explicit step that persists weights + metadata to outputs/; INFERENCE
(forecast_panel_lstm) just loads that cache and is fast. If no cache exists
yet, inference auto-trains once (KAIROS_LSTM_AUTOTRAIN=1, default) so a
first-time user still gets a real forecast. Falls back to a historical-mean
drift if torch is unavailable or a series is too short.
"""
from __future__ import annotations
import hashlib
import json
import os
import time
import warnings
import numpy as np
import pandas as pd

from .config import CFG

warnings.filterwarnings("ignore")

VOC_CLASSES = ["CME", "MME", "DME"]
FEATURES = ["growth", "emp_growth", "gfcf_growth", "crisis"]  # + VOC one-hot


def _safe_log(x):
    return np.log(np.clip(x, 1e-6, None))


def _annualize(g: float) -> float:
    """`g` is already an annual growth rate (panel_ts is one row per
    country-YEAR — VA_Q's "_Q" suffix means chain-linked volume, not
    quarterly), so there is nothing to compound here. Kept as a named
    pass-through (rather than inlining `g` at each call site) so the point
    forecast and the interval_80 bounds all stay in the same units by
    construction."""
    return g


def _config_hash(lookback: int, horizon: int, hidden: int) -> str:
    """A SCHEMA check, not a semantic one: this forces a retrain if a feature
    is added/removed/renamed (FEATURES changes) or lookback/horizon/hidden
    change, but NOT if _country_features()'s formula for an existing,
    same-named feature is edited — that would silently keep a stale cached
    model that was trained on the old semantics. Bump one of these values (or
    add a version field) if you ever change a feature's formula in place."""
    cfg = {"features": FEATURES, "voc_classes": VOC_CLASSES,
           "lookback": lookback, "horizon": horizon, "hidden": hidden}
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:12]


def _country_features(sub: pd.DataFrame, lookback: int, horizon: int):
    """Per-country chronological feature matrix + the growth target series, or
    None if the series is too short to build even one window."""
    va = sub["VA_Q"].to_numpy()
    if len(va) < lookback + horizon + 1:
        return None
    emp = sub["EMP"].to_numpy()
    gfcf = sub["I_GFCF"].to_numpy()
    crisis = sub["CRISIS"].to_numpy() if "CRISIS" in sub.columns else np.zeros(len(sub))
    growth = np.diff(_safe_log(va))
    emp_g = np.diff(_safe_log(emp))
    gfcf_g = np.diff(_safe_log(gfcf))
    crisis_t = crisis[1:]
    voc = sub["voc"].iloc[0] if "voc" in sub.columns else "MME"
    onehot = np.array([1.0 if voc == k else 0.0 for k in VOC_CLASSES])
    feats = np.column_stack([growth, emp_g, gfcf_g, crisis_t,
                             np.tile(onehot, (len(growth), 1))])
    return feats, growth


def _make_windows(features: np.ndarray, target_growth: np.ndarray,
                  lookback: int, horizon: int):
    X, y = [], []
    for i in range(len(target_growth) - lookback - horizon + 1):
        X.append(features[i:i + lookback])
        y.append(target_growth[i + lookback:i + lookback + horizon])
    return X, y


def _build_dataset(panel_ts: pd.DataFrame, lookback: int, horizon: int,
                   val_frac: float = 0.2):
    """Pool windows across countries into train/val sets, split TEMPORALLY per
    country (last val_frac of each country's own windows held out, not a
    random shuffle) so validation never leaks future information into
    training. Also returns each country's most recent window for inference."""
    train_X, train_y, val_X, val_y = [], [], [], []
    last_windows = {}
    for c, sub in panel_ts.sort_values("year").groupby("country"):
        r = _country_features(sub.sort_values("year"), lookback, horizon)
        if r is None:
            continue
        feats, growth = r
        Xc, yc = _make_windows(feats, growth, lookback, horizon)
        if Xc:
            n_val = max(1, int(len(Xc) * val_frac)) if len(Xc) > 4 else 0
            n_train = len(Xc) - n_val
            train_X += Xc[:n_train]; train_y += yc[:n_train]
            if n_val:
                val_X += Xc[n_train:]; val_y += yc[n_train:]
        last_windows[c] = feats[-lookback:]
    return train_X, train_y, val_X, val_y, last_windows


def _last_windows(panel_ts: pd.DataFrame, lookback: int, horizon: int):
    out = {}
    for c, sub in panel_ts.sort_values("year").groupby("country"):
        r = _country_features(sub.sort_values("year"), lookback, horizon)
        if r is not None:
            out[c] = r[0][-lookback:]
    return out


def _build_model(in_dim: int, hidden: int, horizon: int, device):
    import torch.nn as nn

    class LSTMForecaster(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(in_dim, hidden, batch_first=True)
            self.head = nn.Linear(hidden, horizon)

        def forward(self, x):
            out, (h, _) = self.lstm(x)
            return self.head(h[-1])

    return LSTMForecaster().to(device)


def train_lstm_forecaster(sector: str, lookback: int = 6, horizon: int = 3,
                          hidden: int = 32, epochs_max: int = 120,
                          patience: int = 12, lr: float = 0.01) -> dict:
    """Train once, persist weights + metadata to outputs/. Uses an early-stop
    on a temporally-held-out validation split (see _build_dataset) instead of
    a fixed epoch count, so it stops when it stops improving rather than
    over/underfitting a fixed budget."""
    import torch
    from ..data.loader import load_panel

    panel_ts = load_panel(sector=sector)
    train_X, train_y, val_X, val_y, last_windows = _build_dataset(panel_ts, lookback, horizon)
    if len(train_X) < 20:
        raise ValueError(f"not enough data to train an LSTM forecaster for sector {sector}")
    if not (np.isfinite(np.array(train_X)).all() and np.isfinite(np.array(train_y)).all()):
        # A NaN here would otherwise silently poison every epoch's val-loss
        # comparison (NaN < best_val is always False), so best_state would
        # never update and the corrupted final-epoch weights would get
        # persisted and reused on every future inference until manually
        # deleted. Fail loudly instead — the caller (forecast_panel_lstm)
        # already falls back to the mean-drift forecaster on any exception.
        raise ValueError(f"non-finite values in LSTM training data for sector {sector}")

    device = torch.device(CFG.torch_device())
    Xtr = torch.tensor(np.array(train_X), dtype=torch.float32, device=device)
    Ytr = torch.tensor(np.array(train_y), dtype=torch.float32, device=device)
    has_val = len(val_X) > 0
    if has_val:
        Xva = torch.tensor(np.array(val_X), dtype=torch.float32, device=device)
        Yva = torch.tensor(np.array(val_y), dtype=torch.float32, device=device)
    in_dim = Xtr.shape[2]

    model = _build_model(in_dim, hidden, horizon, device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = torch.nn.MSELoss()

    best_val = float("inf")
    best_state = None
    bad_epochs = 0
    epoch = 0
    for epoch in range(epochs_max):
        model.train()
        opt.zero_grad()
        loss = loss_fn(model(Xtr), Ytr)
        loss.backward()
        opt.step()
        if has_val:
            model.eval()
            with torch.no_grad():
                vloss = float(loss_fn(model(Xva), Yva))
            if vloss < best_val - 1e-6:
                best_val, best_state, bad_epochs = vloss, {k: v.clone() for k, v in model.state_dict().items()}, 0
            else:
                bad_epochs += 1
                if bad_epochs >= patience:
                    break
        else:
            # No validation split (tiny-panel edge case) means no criterion to
            # pick a "best" epoch against, so this is really just "the last
            # epoch's weights" — early stopping can't trigger here (bad_epochs
            # never increments), training always runs the full epochs_max.
            best_val = float(loss.detach())
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    val_resid_std = val_rmse = val_mae = None
    if has_val:
        model.eval()
        with torch.no_grad():
            vpred = model(Xva).cpu().numpy()
        resid = vpred - np.array(val_y)
        val_resid_std = float(np.std(resid))
        val_rmse = float(np.sqrt(np.mean(resid ** 2)))
        val_mae = float(np.mean(np.abs(resid)))

    meta = {
        "sector": sector, "config_hash": _config_hash(lookback, horizon, hidden),
        "lookback": lookback, "horizon": horizon, "hidden": hidden, "in_dim": in_dim,
        "epochs_trained": epoch + 1, "val_rmse": val_rmse, "val_mae": val_mae,
        "val_residual_std": val_resid_std, "n_train_windows": len(train_X),
        "n_val_windows": len(val_X), "trained_at": time.time(),
    }
    torch.save(model.state_dict(), CFG.out_dir / f"lstm_forecaster_{sector}.pt")
    (CFG.out_dir / f"lstm_forecaster_{sector}_meta.json").write_text(json.dumps(meta, indent=2))
    return {"model": model, "meta": meta, "last_windows": last_windows, "device": device}


def forecast_panel_lstm(panel_ts: pd.DataFrame, nowcast: dict | None = None,
                        sector: str | None = None, lookback: int = 6,
                        horizon: int = 3, hidden: int = 32) -> dict:
    """Inference-only: loads the cached model for `sector` if present and
    compatible (same feature/config hash), otherwise auto-trains once. Reports
    a backtest RMSE and an 80% uncertainty interval per country alongside the
    point forecast, both derived from the training-time validation split."""
    crisis_prob = (nowcast or {}).get("crisis_prob", {})
    try:
        import torch
    except Exception:  # noqa: BLE001
        return _fallback(panel_ts, crisis_prob)
    if sector is None:
        return _fallback(panel_ts, crisis_prob)

    cfg_hash = _config_hash(lookback, horizon, hidden)
    path = CFG.out_dir / f"lstm_forecaster_{sector}.pt"
    meta_path = CFG.out_dir / f"lstm_forecaster_{sector}_meta.json"

    meta = None
    if path.exists() and meta_path.exists():
        try:
            cached = json.loads(meta_path.read_text())
            if cached.get("config_hash") == cfg_hash:
                meta = cached
        except Exception:  # noqa: BLE001
            meta = None

    cached_run = meta is not None
    if meta is None:
        if os.getenv("KAIROS_LSTM_AUTOTRAIN", "1") != "1":
            return _fallback(panel_ts, crisis_prob)
        try:
            trained = train_lstm_forecaster(sector, lookback, horizon, hidden)
        except Exception:  # noqa: BLE001
            return _fallback(panel_ts, crisis_prob)
        model, meta, last_windows, device = (trained["model"], trained["meta"],
                                              trained["last_windows"], trained["device"])
    else:
        device = torch.device(CFG.torch_device())
        model = _build_model(meta["in_dim"], meta["hidden"], meta["horizon"], device)
        try:
            model.load_state_dict(torch.load(path, map_location=device))
        except Exception:  # noqa: BLE001
            return _fallback(panel_ts, crisis_prob)
        model.eval()
        last_windows = _last_windows(panel_ts, meta["lookback"], meta["horizon"])

    val_std = meta.get("val_residual_std")
    out = {}
    model.eval()
    with torch.no_grad():
        for c, win in last_windows.items():
            xi = torch.tensor(win[None, ...], dtype=torch.float32, device=device)
            fc = model(xi).cpu().numpy().ravel()
            mean_g = float(np.mean(fc))
            annual = _annualize(mean_g)
            cp = float(crisis_prob.get(c, 0.0))
            adjusted = float(np.clip(annual - 0.12 * cp, -0.6, 0.4))
            interval = None
            if val_std is not None:
                lo = float(np.clip(_annualize(mean_g - 1.28 * val_std) - 0.12 * cp, -0.9, 0.9))
                hi = float(np.clip(_annualize(mean_g + 1.28 * val_std) - 0.12 * cp, -0.9, 0.9))
                interval = [round(lo, 4), round(hi, 4)]
            out[c] = {"base_annual_growth": round(annual, 4), "crisis_prob": round(cp, 3),
                      "adjusted_growth": round(adjusted, 4), "model": "LSTM",
                      "interval_80": interval}
    out["_meta"] = {
        "model": "LSTM", "device": str(device), "sector": sector, "cached": cached_run,
        "val_rmse": meta.get("val_rmse"), "val_mae": meta.get("val_mae"),
        "epochs_trained": meta.get("epochs_trained"), "n_train_windows": meta.get("n_train_windows"),
        "lookback": meta.get("lookback"), "horizon": meta.get("horizon"),
    }
    return out


def _fallback(panel_ts, crisis_prob):
    out = {}
    for c, sub in panel_ts.sort_values("year").groupby("country"):
        g = np.diff(_safe_log(sub["VA_Q"].to_numpy()))
        base = float(np.nanmean(g)) if len(g) else 0.0
        annual = _annualize(base)
        cp = float(crisis_prob.get(c, 0.0))
        out[c] = {"base_annual_growth": round(annual, 4), "crisis_prob": round(cp, 3),
                  "adjusted_growth": round(float(np.clip(annual - 0.12 * cp, -0.6, 0.4)), 4),
                  "model": "mean-drift", "interval_80": None}
    out["_meta"] = {"model": "mean-drift (torch unavailable)", "device": "cpu"}
    return out
