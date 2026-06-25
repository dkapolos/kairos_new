"""LSTM forecaster (Agent 3 upgrade) — real PyTorch, runs on MPS/CPU.

Replaces the AR(p) forecaster with a small LSTM trained per sector across the
country panel. This mirrors the thesis's deep-learning forecasting (LSTM/TFT,
Ch. 16.9) at a runnable scale:

  - Input: sliding windows of log VA_Q growth per country.
  - The LSTM learns temporal dynamics shared across countries (panel pooling),
    with the country's VoC class as a static one-hot covariate.
  - Output: multi-step-ahead growth forecast, then a crisis-overlay haircut.

Falls back to a historical-mean drift if torch is unavailable or a series is too
short. Device is auto-selected: MPS on Apple Silicon, else CPU.
"""
from __future__ import annotations
import warnings
import numpy as np
import pandas as pd

from .config import CFG

warnings.filterwarnings("ignore")

VOC_CLASSES = ["CME", "MME", "DME"]


def _safe_log(x):
    return np.log(np.clip(x, 1e-6, None))


def _make_windows(growth: np.ndarray, voc_onehot: np.ndarray,
                  lookback: int, horizon: int):
    """Build (X, y) windows. X carries growth + static VoC covariate per step."""
    X, y = [], []
    for i in range(len(growth) - lookback - horizon + 1):
        win = growth[i:i + lookback]
        tgt = growth[i + lookback:i + lookback + horizon]
        # each timestep: [growth_t, voc_onehot...]
        feat = np.column_stack([win, np.tile(voc_onehot, (lookback, 1))])
        X.append(feat)
        y.append(tgt)
    return X, y


def _build_dataset(panel_ts: pd.DataFrame, lookback: int, horizon: int):
    Xs, ys = [], []
    per_country_last = {}   # last window per country for inference
    for c, sub in panel_ts.sort_values("year").groupby("country"):
        va = sub["VA_Q"].to_numpy()
        if len(va) < lookback + horizon + 1:
            continue
        growth = np.diff(_safe_log(va))
        voc = sub["voc"].iloc[0] if "voc" in sub.columns else "MME"
        onehot = np.array([1.0 if voc == k else 0.0 for k in VOC_CLASSES])
        X, y = _make_windows(growth, onehot, lookback, horizon)
        Xs += X; ys += y
        # last available window for forecasting this country's future
        if len(growth) >= lookback:
            last = growth[-lookback:]
            per_country_last[c] = np.column_stack([last, np.tile(onehot, (lookback, 1))])
    return Xs, ys, per_country_last


def forecast_panel_lstm(panel_ts: pd.DataFrame, nowcast: dict | None = None,
                        lookback: int = 6, horizon: int = 3,
                        epochs: int = 60, hidden: int = 32) -> dict:
    """Train a small LSTM on the sector panel and forecast per-country growth."""
    crisis_prob = (nowcast or {}).get("crisis_prob", {})
    try:
        import torch
        import torch.nn as nn
    except Exception:  # noqa: BLE001
        return _fallback(panel_ts, crisis_prob)

    Xs, ys, last_windows = _build_dataset(panel_ts, lookback, horizon)
    if len(Xs) < 20:
        return _fallback(panel_ts, crisis_prob)

    device = torch.device(CFG.torch_device())
    X = torch.tensor(np.array(Xs), dtype=torch.float32, device=device)
    Y = torch.tensor(np.array(ys), dtype=torch.float32, device=device)
    in_dim = X.shape[2]

    class LSTMForecaster(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(in_dim, hidden, batch_first=True)
            self.head = nn.Linear(hidden, horizon)

        def forward(self, x):
            out, (h, _) = self.lstm(x)
            return self.head(h[-1])

    model = LSTMForecaster().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    loss_fn = nn.MSELoss()
    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        pred = model(X)
        loss = loss_fn(pred, Y)
        loss.backward()
        opt.step()
    final_loss = float(loss.detach().cpu())

    # forecast each country from its last window
    model.eval()
    out = {}
    with torch.no_grad():
        for c, win in last_windows.items():
            xi = torch.tensor(win[None, ...], dtype=torch.float32, device=device)
            fc = model(xi).cpu().numpy().ravel()
            mean_g = float(np.mean(fc))
            annual = (1 + mean_g) ** 4 - 1 if abs(mean_g) < 0.5 else mean_g * 4
            cp = float(crisis_prob.get(c, 0.0))
            adjusted = float(np.clip(annual - 0.12 * cp, -0.6, 0.4))
            out[c] = {"base_annual_growth": round(annual, 4),
                      "crisis_prob": round(cp, 3),
                      "adjusted_growth": round(adjusted, 4),
                      "model": "LSTM"}
    out["_meta"] = {"model": "LSTM", "device": str(device),
                    "train_loss": round(final_loss, 6), "n_windows": len(Xs),
                    "lookback": lookback, "horizon": horizon}
    return out


def _fallback(panel_ts, crisis_prob):
    out = {}
    for c, sub in panel_ts.sort_values("year").groupby("country"):
        g = np.diff(_safe_log(sub["VA_Q"].to_numpy()))
        base = float(np.nanmean(g)) if len(g) else 0.0
        annual = (1 + base) ** 4 - 1 if abs(base) < 0.5 else base * 4
        cp = float(crisis_prob.get(c, 0.0))
        out[c] = {"base_annual_growth": round(annual, 4), "crisis_prob": round(cp, 3),
                  "adjusted_growth": round(float(np.clip(annual - 0.12 * cp, -0.6, 0.4)), 4),
                  "model": "mean-drift"}
    out["_meta"] = {"model": "mean-drift (torch unavailable)", "device": "cpu"}
    return out
