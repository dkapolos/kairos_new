"""MC-1 extension — a diffusion model as an 8th, deliberately *unlabeled*
generator.

Unlike the 7 generators in dgp.py, this one has no known analytical form: it
is a small DDPM (Ho et al., 2020) trained on the union of the 7 known-DGP
samples (dgp.py's generate_all(), an unlimited synthetic corpus — no real
historical data is used or needed). Its job here is not "produce realistic
crisis scenarios" — the real panel (kairos/data/loader.py) is annual,
1995-present, ~20-30 countries, i.e. a few hundred rows total, nowhere near
enough to train a generative model on honestly. Its job is to be an
out-of-family novelty probe for dgp_select.py's selectors: does
rule_select/llm_select recognize when a sample doesn't come from any of the
7 known parametric processes, or does it confidently mis-file it as one of
them anyway? See dgp_select.benchmark_novelty().

Each training sequence is standardized per-sample (channel-wise z-score)
before it reaches the model, so the network learns shapes/dynamics rather
than each DGP's raw scale — coint_i1's cumulative-sum trend and
linear_ols's O(1) level would otherwise dominate the loss unevenly. Samples
drawn back out are left in that standardized space (label "diffusion",
meta["standardized"]=True); the diagnostics dgp_select.py runs (Breusch-Pagan,
ADF, Durbin-Watson/Ljung-Box, sup-Wald, skewness) are scale-invariant, so
this doesn't affect the novelty test.

Production split, mirroring lstm_forecaster.py: TRAINING
(train_diffusion_generator) is a separate, explicit step that persists
weights + metadata to outputs/; INFERENCE (diffusion_generate) loads that
cache and is fast, auto-training once if absent
(KAIROS_DIFFUSION_AUTOTRAIN=1, default). Falls back to a block-bootstrap
mixer across the 7 known families if torch is unavailable — clearly labeled
as a fallback, not a trained diffusion model.
"""
from __future__ import annotations
import hashlib
import json
import os
import time
import numpy as np

from .config import CFG
from .dgp import generate_all

SEQ_LEN = 120          # fixed sequence length — matches dgp.py's default n
N_STEPS = 200          # diffusion timesteps
HIDDEN = 32            # conv channel width
LABEL = "diffusion"    # NOT added to dgp.DGP_LABELS — out-of-family by design


def _config_hash(hidden: int, n_steps: int, seq_len: int) -> str:
    cfg = {"hidden": hidden, "n_steps": n_steps, "seq_len": seq_len}
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:12]


def _standardize(v: np.ndarray) -> np.ndarray:
    mu, sd = float(v.mean()), float(v.std())
    return (v - mu) / (sd + 1e-8)


def _training_corpus(samples_per_dgp: int, base_seed: int) -> np.ndarray:
    """(N, 2, SEQ_LEN) array of standardized [y, x_primary] sequences pooled
    across all 7 known DGPs (generate_all's default n=SEQ_LEN)."""
    samples = generate_all(samples_per_dgp=samples_per_dgp, n=SEQ_LEN, base_seed=base_seed)
    out = np.zeros((len(samples), 2, SEQ_LEN), dtype=np.float32)
    for i, s in enumerate(samples):
        y = np.asarray(s["y"], dtype=np.float64).ravel()[:SEQ_LEN]
        x = np.asarray(s["X"], dtype=np.float64)[:, 0][:SEQ_LEN]
        out[i, 0] = _standardize(y)
        out[i, 1] = _standardize(x)
    return out


# ----------------------------- model -----------------------------
def _build_model(hidden: int, device):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class TimeEmbed(nn.Module):
        def __init__(self, dim=64):
            super().__init__()
            self.dim = dim
            self.mlp = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))

        def forward(self, t):
            half = self.dim // 2
            freqs = torch.exp(-np.log(10000.0) * torch.arange(half, device=t.device) / half)
            args = t[:, None].float() * freqs[None]
            emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
            return self.mlp(emb)

    class ResBlock(nn.Module):
        def __init__(self, ch, temb_dim):
            super().__init__()
            self.norm1 = nn.GroupNorm(8, ch)
            self.conv1 = nn.Conv1d(ch, ch, 3, padding=1)
            self.norm2 = nn.GroupNorm(8, ch)
            self.conv2 = nn.Conv1d(ch, ch, 3, padding=1)
            self.temb_proj = nn.Linear(temb_dim, ch)

        def forward(self, x, temb):
            h = self.conv1(F.silu(self.norm1(x)))
            h = h + self.temb_proj(temb)[:, :, None]
            h = self.conv2(F.silu(self.norm2(h)))
            return x + h

    class DenoiseNet(nn.Module):
        def __init__(self, channels=2, hidden=hidden, temb_dim=64, n_blocks=4):
            super().__init__()
            self.time_embed = TimeEmbed(temb_dim)
            self.in_conv = nn.Conv1d(channels, hidden, 3, padding=1)
            self.blocks = nn.ModuleList([ResBlock(hidden, temb_dim) for _ in range(n_blocks)])
            self.out_norm = nn.GroupNorm(8, hidden)
            self.out_conv = nn.Conv1d(hidden, channels, 3, padding=1)

        def forward(self, x, t):
            temb = self.time_embed(t)
            h = self.in_conv(x)
            for b in self.blocks:
                h = b(h, temb)
            return self.out_conv(F.silu(self.out_norm(h)))

    return DenoiseNet().to(device)


def _schedule(n_steps: int, device):
    import torch
    betas = torch.linspace(1e-4, 0.02, n_steps, device=device)
    alphas = 1.0 - betas
    alpha_bars = torch.cumprod(alphas, dim=0)
    return betas, alphas, alpha_bars


def _reverse_sample(model, betas, alphas, alpha_bars, n_samples: int, device):
    import torch
    with torch.no_grad():
        x = torch.randn(n_samples, 2, SEQ_LEN, device=device)
        for t in reversed(range(len(betas))):
            tt = torch.full((n_samples,), t, device=device, dtype=torch.long)
            eps = model(x, tt)
            alpha_t, ab_t, beta_t = alphas[t], alpha_bars[t], betas[t]
            mean = (x - beta_t / torch.sqrt(1 - ab_t) * eps) / torch.sqrt(alpha_t)
            if t > 0:
                x = mean + torch.sqrt(beta_t) * torch.randn_like(x)
            else:
                x = mean
    return x


# ----------------------------- train / infer -----------------------------
def train_diffusion_generator(samples_per_dgp: int = 100, base_seed: int = 0,
                              hidden: int = HIDDEN, n_steps: int = N_STEPS,
                              epochs: int = 300, batch_size: int = 64,
                              lr: float = 2e-3) -> dict:
    """Train once, persist weights + metadata to outputs/."""
    import torch
    import torch.nn.functional as F

    device = torch.device(CFG.torch_device())
    corpus = _training_corpus(samples_per_dgp, base_seed)
    X = torch.tensor(corpus, dtype=torch.float32, device=device)
    n = X.shape[0]

    model = _build_model(hidden, device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    betas, alphas, alpha_bars = _schedule(n_steps, device)

    final_loss = float("nan")
    for _ in range(epochs):
        perm = torch.randperm(n, device=device)
        running, seen = 0.0, 0
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            x0 = X[idx]
            t = torch.randint(0, n_steps, (x0.shape[0],), device=device)
            noise = torch.randn_like(x0)
            ab = alpha_bars[t][:, None, None]
            xt = torch.sqrt(ab) * x0 + torch.sqrt(1 - ab) * noise
            pred = model(xt, t)
            loss = F.mse_loss(pred, noise)
            opt.zero_grad()
            loss.backward()
            opt.step()
            running += float(loss.detach()) * x0.shape[0]
            seen += x0.shape[0]
        final_loss = running / seen

    meta = {
        "config_hash": _config_hash(hidden, n_steps, SEQ_LEN),
        "hidden": hidden, "n_steps": n_steps, "seq_len": SEQ_LEN,
        "samples_per_dgp": samples_per_dgp, "base_seed": base_seed,
        "epochs": epochs, "final_loss": final_loss, "trained_at": time.time(),
    }
    torch.save(model.state_dict(), CFG.out_dir / "diffusion_dgp.pt")
    (CFG.out_dir / "diffusion_dgp_meta.json").write_text(json.dumps(meta, indent=2))
    return {"model": model, "meta": meta, "device": device}


def _load_meta() -> dict | None:
    path = CFG.out_dir / "diffusion_dgp_meta.json"
    if not path.exists():
        return None
    try:
        meta = json.loads(path.read_text())
    except Exception:  # noqa: BLE001
        return None
    expected = _config_hash(meta.get("hidden", HIDDEN), meta.get("n_steps", N_STEPS),
                            meta.get("seq_len", SEQ_LEN))
    if meta.get("config_hash") != expected:
        return None
    return meta


def _fallback_generate(n_samples: int, seed: int) -> list[dict]:
    """torch unavailable — block-bootstrap mixer across the 7 known families'
    standardized sequences. Not a diffusion model; labeled as such."""
    rng = np.random.default_rng(seed)
    corpus = _training_corpus(samples_per_dgp=20, base_seed=seed)
    n_blocks, block_len = 6, SEQ_LEN // 6
    out = []
    for _ in range(n_samples):
        y_parts, x_parts = [], []
        for _b in range(n_blocks):
            src = corpus[rng.integers(0, len(corpus))]
            start = rng.integers(0, SEQ_LEN - block_len + 1)
            y_parts.append(src[0, start:start + block_len])
            x_parts.append(src[1, start:start + block_len])
        y = np.concatenate(y_parts)[:SEQ_LEN]
        x = np.concatenate(x_parts)[:SEQ_LEN]
        out.append({"label": LABEL, "y": y, "X": x.reshape(-1, 1),
                    "meta": {"generator": "block_bootstrap_fallback", "standardized": True,
                             "note": "torch unavailable — not a trained diffusion model"}})
    return out


def diffusion_generate(n_samples: int = 1, seed: int = 0) -> list[dict]:
    """Sample n_samples synthetic (y, X) sequences from the trained diffusion
    model, in the same {"label", "y", "X", "meta"} shape dgp.generate()
    returns, so dgp_select.py's diagnostics()/rule_select()/llm_select() run
    on them unmodified. label is always "diffusion" — deliberately not one
    of DGP_LABELS, since the point is testing whether a selector notices
    data that isn't from any of the 7 known families (see
    dgp_select.benchmark_novelty)."""
    try:
        import torch
    except Exception:  # noqa: BLE001
        return _fallback_generate(n_samples, seed)

    meta = _load_meta()
    if meta is None:
        if os.getenv("KAIROS_DIFFUSION_AUTOTRAIN", "1") != "1":
            return _fallback_generate(n_samples, seed)
        try:
            trained = train_diffusion_generator()
        except Exception:  # noqa: BLE001
            return _fallback_generate(n_samples, seed)
        model, meta, device = trained["model"], trained["meta"], trained["device"]
    else:
        device = torch.device(CFG.torch_device())
        model = _build_model(meta["hidden"], device)
        try:
            model.load_state_dict(torch.load(CFG.out_dir / "diffusion_dgp.pt", map_location=device))
        except Exception:  # noqa: BLE001
            return _fallback_generate(n_samples, seed)
        model.eval()

    torch.manual_seed(seed)
    betas, alphas, alpha_bars = _schedule(meta["n_steps"], device)
    x = _reverse_sample(model, betas, alphas, alpha_bars, n_samples, device)
    arr = x.cpu().numpy()
    return [
        {"label": LABEL, "y": arr[i, 0], "X": arr[i, 1].reshape(-1, 1),
         "meta": {"generator": "ddpm", "standardized": True, "config_hash": meta["config_hash"]}}
        for i in range(n_samples)
    ]
