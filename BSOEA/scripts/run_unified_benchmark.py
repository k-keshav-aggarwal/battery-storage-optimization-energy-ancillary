#!/usr/bin/env python3
"""
scripts/run_unified_benchmark.py
================================
Reproducible end-to-end benchmark generating all metrics in artifacts_v3/:
  1. Block-causal DAM detection benchmark (iForest, VAE, Diffusion, LSTM-AE, GRU-AE, MV-LSTM, GNN-AE)
  2. Clean Arbitrage & Q-Learning / DQN / Heuristic / LP Ablations + EFCs + Co-Optimization
  3. Adversarial Spoofing, Break-Even Precision (p*), Clean Filter Cost, and Transfer Matrix
     evaluated consistently on BOTH the proposed GRU-AE Tabular Q-Learning controller AND
     the 24-h Causal Rolling LP benchmark.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy import sparse, stats
from scipy.optimize import linprog
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import MinMaxScaler, StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.attack import ATTACKS
from src.classify import (
    auroc_on,
    conservative_threshold,
    select_detector_threshold,
    train_classifier,
)
from src.data import TRAIN_END, VAL_END, load_long
from src.detect import run_detectors
from src.evaluate import classification_report_at, recovery_pct
from src.features import FEATURE_COLS, build_causal_features, expected_price_causal

torch.set_num_threads(4)

# ---------------------------------------------------------------------------
# Unified Physical & Market Parameters (Exact Match to Paper Section III)
# ---------------------------------------------------------------------------
P_MAX = 10.0
C_MWH = 10.0
DT = 1.0
ETA = float(np.sqrt(0.80))  # 0.894427191... (80% round-trip efficiency)
C_FEE = 0.50                # $/MWh on grid power (P_dis + P_ch)
C_DEG = 2.50                # $/MWh on internal discharge throughput (P_dis / eta)
E0 = 5.0                    # Initial SoC = 50%
SEQ_LEN = 24
SEEDS = [0, 1, 2, 3, 4]
CUTOFF_DATE = pd.Timestamp("2026-03-16 23:00:00")
OUT_DIR = REPO_ROOT / "artifacts_v3"


def load_unified_data():
    df_long = load_long(str(REPO_ROOT / "data_cache"))
    df_long = df_long[df_long["datetime"] <= CUTOFF_DATE].reset_index(drop=True)

    agg = (
        df_long.groupby("datetime")
        .agg({"SP15": "mean", "NonSpin": "mean", "RegDown": "mean", "RegUp": "mean", "Spin": "mean"})
        .reset_index()
        .sort_values("datetime")
    )
    full_idx = pd.date_range(agg["datetime"].min(), agg["datetime"].max(), freq="h")
    obs_mask = pd.Series(True, index=agg["datetime"]).reindex(full_idx, fill_value=False).values
    hourly = (
        agg.set_index("datetime")
        .reindex(full_idx)
        .interpolate(limit_direction="both")
        .rename_axis("datetime")
        .reset_index()
    )

    wide = (
        df_long.pivot_table(index="datetime", columns="node", values="SP15", aggfunc="mean")
        .reindex(full_idx)
        .interpolate(limit_direction="both")
    )
    wide = wide[["TH_NP15_GEN-APND", "TH_SP15_GEN-APND", "TH_ZP26_GEN-APND"]].rename(
        columns={"TH_NP15_GEN-APND": "NP15", "TH_SP15_GEN-APND": "SP15_node", "TH_ZP26_GEN-APND": "ZP26"}
    )

    tr_mask = (hourly["datetime"] < TRAIN_END).values
    va_mask = ((hourly["datetime"] >= TRAIN_END) & (hourly["datetime"] < VAL_END)).values
    te_mask = (hourly["datetime"] >= VAL_END).values
    return hourly, wide, obs_mask, tr_mask, va_mask, te_mask


def reference_anomaly_flags(prices: np.ndarray, tr_mask: np.ndarray) -> np.ndarray:
    s = pd.Series(prices)
    med = s.rolling(24 * 30, min_periods=48).median().bfill()
    mad = (s - med).abs().rolling(24 * 30, min_periods=48).median().bfill().replace(0, 1e-6)
    rz = (s - med) / (1.4826 * mad)
    p_lo = np.quantile(prices[tr_mask], 0.005)
    p_hi = np.quantile(prices[tr_mask], 0.995)
    return ((rz.abs().values > 4.0) | (prices < p_lo) | (prices > p_hi)).astype(int)


def make_dam_blocks(arr: np.ndarray, seq_len: int = SEQ_LEN) -> np.ndarray:
    """Non-overlapping midnight-aligned 24-h DAM blocks (block-causal)."""
    n, d = arr.shape
    rem = n % seq_len
    if rem:
        arr = np.vstack([arr, np.zeros((seq_len - rem, d))])
    return arr.reshape(-1, seq_len, d)


# ---------------------------------------------------------------------------
# Detector Models (Exact Match to Paper Section III-D & Repo Architecture)
# ---------------------------------------------------------------------------
class GRUAutoencoder(nn.Module):
    def __init__(self, in_dim: int = 1, hidden: int = 32, latent: int = 4, seq_len: int = SEQ_LEN):
        super().__init__()
        self.enc = nn.GRU(in_dim, hidden, batch_first=True)
        self.enc_fc = nn.Linear(hidden, latent)
        self.dec_fc = nn.Linear(latent, hidden)
        self.dec = nn.GRU(hidden, hidden, batch_first=True)
        self.out = nn.Linear(hidden, in_dim)
        self.seq_len = seq_len

    def forward(self, x):
        _, h = self.enc(x)
        z = self.enc_fc(h[-1])
        h0 = self.dec_fc(z).unsqueeze(1).repeat(1, self.seq_len, 1)
        dec_out, _ = self.dec(h0)
        return self.out(dec_out)


class LSTMAutoencoder(nn.Module):
    def __init__(self, in_dim: int = 1, hidden: int = 32, latent: int = 4, seq_len: int = SEQ_LEN):
        super().__init__()
        self.enc = nn.LSTM(in_dim, hidden, batch_first=True)
        self.enc_fc = nn.Linear(hidden, latent)
        self.dec_fc = nn.Linear(latent, hidden)
        self.dec = nn.LSTM(hidden, hidden, batch_first=True)
        self.out = nn.Linear(hidden, in_dim)
        self.seq_len = seq_len

    def forward(self, x):
        _, (h, _) = self.enc(x)
        z = self.enc_fc(h[-1])
        h0 = self.dec_fc(z).unsqueeze(1).repeat(1, self.seq_len, 1)
        dec_out, _ = self.dec(h0)
        return self.out(dec_out)


class VAEModel(nn.Module):
    def __init__(self, input_dim: int = SEQ_LEN, latent_dim: int = 6, hidden: int = 48):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(input_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
        self.mu = nn.Linear(hidden, latent_dim)
        self.logvar = nn.Linear(hidden, latent_dim)
        self.dec = nn.Sequential(
            nn.Linear(latent_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, input_dim)
        )

    def forward(self, x):
        b, t, d = x.shape
        xf = x.reshape(b, -1)
        h = self.enc(xf)
        mu, logvar = self.mu(h), self.logvar(h).clamp(-8, 8)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar) if self.training else mu
        return torch.sigmoid(self.dec(z)).reshape(b, t, d), mu, logvar


class DDPMDetector(nn.Module):
    def __init__(self, seq_len: int = SEQ_LEN, hidden: int = 96, n_steps: int = 60):
        super().__init__()
        self.n_steps = n_steps
        self.net = nn.Sequential(
            nn.Linear(seq_len + 1, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, seq_len)
        )
        s = 0.008
        steps = torch.arange(n_steps + 1, dtype=torch.float32)
        f = torch.cos(((steps / n_steps) + s) / (1 + s) * np.pi / 2) ** 2
        alpha_bar = f / f[0]
        self.register_buffer("alphas_bar", alpha_bar[1:].clamp(1e-5, 0.9999))

    def loss(self, x0):
        b = x0.shape[0]
        xf = x0.reshape(b, -1)
        t = torch.randint(0, self.n_steps, (b,))
        ab = self.alphas_bar[t].unsqueeze(1)
        eps = torch.randn_like(xf)
        xt = torch.sqrt(ab) * xf + torch.sqrt(1.0 - ab) * eps
        pred = self.net(torch.cat([xt, t.float().unsqueeze(1) / self.n_steps], dim=1))
        return nn.functional.mse_loss(pred, eps)

    @torch.no_grad()
    def recon_score(self, x0):
        b = x0.shape[0]
        xf = x0.reshape(b, -1)
        errs = []
        torch.manual_seed(0)
        for frac in (0.15, 0.35, 0.55):
            t_idx = int(self.n_steps * frac)
            t_vec = torch.full((b, 1), float(t_idx) / self.n_steps)
            ab = self.alphas_bar[t_idx]
            for _ in range(2):
                eps = torch.randn_like(xf)
                xt = torch.sqrt(ab) * xf + torch.sqrt(1.0 - ab) * eps
                pred_eps = self.net(torch.cat([xt, t_vec], dim=1))
                errs.append(((pred_eps - eps).pow(2) / (1.0 - ab)).numpy())
        return np.mean(errs, axis=0)


class GraphAttentionLayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.W = nn.Linear(in_dim, out_dim, bias=False)
        self.a = nn.Linear(2 * out_dim, 1, bias=False)

    def forward(self, x):
        h = self.W(x)
        n = h.shape[1]
        hi = h.unsqueeze(2).expand(-1, -1, n, -1)
        hj = h.unsqueeze(1).expand(-1, n, -1, -1)
        e = nn.functional.leaky_relu(self.a(torch.cat([hi, hj], dim=-1)).squeeze(-1), negative_slope=0.2)
        alpha = torch.softmax(e, dim=-1)
        return torch.einsum("bij,bjd->bid", alpha, h)


class GNNAutoencoder(nn.Module):
    def __init__(self, n_nodes: int = 3, gat_hidden: int = 8, gru_hidden: int = 32, latent: int = 4, seq_len: int = SEQ_LEN):
        super().__init__()
        self.gat1 = GraphAttentionLayer(1, gat_hidden)
        self.gat2 = GraphAttentionLayer(gat_hidden, gat_hidden)
        self.enc_gru = nn.GRU(n_nodes * gat_hidden, gru_hidden, batch_first=True)
        self.fc_enc = nn.Linear(gru_hidden, latent)
        self.fc_dec = nn.Linear(latent, gru_hidden)
        self.dec_gru = nn.GRU(gru_hidden, gru_hidden, batch_first=True)
        self.out = nn.Linear(gru_hidden, n_nodes)

    def forward(self, x):
        b, t, n = x.shape
        h = torch.relu(self.gat1(x.reshape(b * t, n, 1)))
        h = torch.relu(self.gat2(h)).reshape(b, t, n * h.shape[-1])
        _, hn = self.enc_gru(h)
        z = self.fc_enc(hn[-1])
        h0 = self.fc_dec(z).unsqueeze(1).repeat(1, t, 1)
        dec_out, _ = self.dec_gru(h0)
        return self.out(dec_out)


def train_and_score_block_ae(model_type: str, w_tr: np.ndarray, w_all: np.ndarray, n_hours: int, seed: int, epochs: int = 25, batch_size: int = 32):
    torch.manual_seed(seed + 10000)
    np.random.seed(seed + 10000)
    n_nodes = w_tr.shape[2]
    if model_type == "GRU-AE":
        model = GRUAutoencoder(in_dim=n_nodes)
    elif model_type in ("LSTM-AE", "MV-LSTM"):
        model = LSTMAutoencoder(in_dim=n_nodes)
    elif model_type == "GNN-AE":
        model = GNNAutoencoder(n_nodes=n_nodes)
    elif model_type == "VAE":
        model = VAEModel(input_dim=SEQ_LEN)
    elif model_type == "Diffusion":
        model = DDPMDetector(seq_len=SEQ_LEN)
    else:
        raise ValueError(model_type)

    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-3)
    x_tr = torch.tensor(w_tr, dtype=torch.float32)
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x_tr), batch_size=batch_size, shuffle=True)

    model.train()
    for _ in range(epochs):
        for (bx,) in loader:
            opt.zero_grad()
            if model_type == "VAE":
                recon, mu, lv = model(bx)
                loss = nn.functional.mse_loss(recon, bx) - 0.5 * 0.5 * torch.mean(1 + lv - mu.pow(2) - lv.exp()) / SEQ_LEN
            elif model_type == "Diffusion":
                loss = model.loss(bx)
            else:
                recon = model(bx)
                loss = nn.functional.mse_loss(recon, bx)
            loss.backward()
            opt.step()

    model.eval()
    x_all = torch.tensor(w_all, dtype=torch.float32)
    with torch.no_grad():
        if model_type == "Diffusion":
            err_mat = model.recon_score(x_all)
            scores_raw = err_mat.flatten()[:n_hours]
            recon_series = None
        elif model_type == "VAE":
            recon, _, _ = model(x_all)
            scores_raw = (x_all - recon).pow(2).mean(dim=2).numpy().flatten()[:n_hours]
            recon_series = recon[:, :, 0].numpy().flatten()[:n_hours]
        else:
            recon = model(x_all)
            scores_raw = (x_all - recon).pow(2).mean(dim=2).numpy().flatten()[:n_hours]
            sp_idx = 1 if n_nodes == 3 else 0
            recon_series = recon[:, :, sp_idx].numpy().flatten()[:n_hours]
    return scores_raw, recon_series, model


def train_normalize(raw: np.ndarray, tr_mask: np.ndarray) -> np.ndarray:
    lo = float(np.quantile(raw[tr_mask], 0.01))
    hi = float(np.quantile(raw[tr_mask], 0.99))
    span = hi - lo if (hi - lo) > 1e-12 else 1.0
    return np.clip((raw - lo) / span, 0.0, 1.0)


def causal_rank(raw: np.ndarray, tr_mask: np.ndarray) -> np.ndarray:
    """Strictly causal empirical CDF percentile against training observations only."""
    ref_sorted = np.sort(raw[tr_mask])
    return np.searchsorted(ref_sorted, raw, side="right") / float(len(ref_sorted))


def best_f1_budget(scores_val: np.ndarray, y_val: np.ndarray, budgets=(0.005, 0.01, 0.02, 0.03, 0.05, 0.10)) -> float:
    best_f1, best_b = -1.0, budgets[1]
    n = len(scores_val)
    for b in budgets:
        cut = max(1, int(np.ceil(n * b)))
        thr = np.sort(scores_val)[-cut]
        f1 = f1_score(y_val, (scores_val >= thr).astype(int), zero_division=0)
        if f1 > best_f1:
            best_f1, best_b = f1, b
    return float(best_b)


def eval_detector_metrics(scores: np.ndarray, y: np.ndarray, va_mask: np.ndarray, te_mask: np.ndarray, budget: float | None = None):
    if budget is None:
        budget = best_f1_budget(scores[va_mask], y[va_mask])
    ts, tl = scores[te_mask], y[te_mask]
    cut = max(1, int(np.ceil(len(ts) * budget)))
    thr = np.sort(ts)[-cut]
    pred = (ts >= thr).astype(int)
    return {
        "budget": float(budget),
        "auroc": float(roc_auc_score(tl, ts)),
        "ap": float(average_precision_score(tl, ts)),
        "precision": float(precision_score(tl, pred, zero_division=0)),
        "recall": float(recall_score(tl, pred, zero_division=0)),
        "f1": float(f1_score(tl, pred, zero_division=0)),
        "pred_test": pred,
    }


# ---------------------------------------------------------------------------
# Battery Physics, Closed-Form Co-Opt Reserves, LP, Heuristic, Q-Learning, DQN
# ---------------------------------------------------------------------------
def simulate_step_clip(p_dis_req: float, p_ch_req: float, e_soc: float) -> tuple[float, float, float]:
    p_dis = float(np.clip(p_dis_req, 0.0, min(ETA * e_soc / DT, P_MAX)))
    p_ch = float(np.clip(p_ch_req, 0.0, min((C_MWH - e_soc) / (ETA * DT), P_MAX)))
    if p_dis > 0 and p_ch > 0:
        p_ch = 0.0
    e_next = float(np.clip(e_soc + (ETA * p_ch - p_dis / ETA) * DT, 0.0, C_MWH))
    return p_dis, p_ch, e_next


def step_reward(p_clear: float, p_dis: float, p_ch: float) -> float:
    return float((p_clear * (p_dis - p_ch) - C_FEE * (p_dis + p_ch) - C_DEG * (p_dis / ETA)) * DT)


def allocate_hourly_reserves_exact(p_dis: float, p_ch: float, e_soc: float, p_ru: float, p_rd: float, p_sp: float, p_nsp: float):
    """Exact closed-form solution to the 4-variable hourly reserve LP (Eqs. 6-9)."""
    u_tot = max(0.0, P_MAX - p_dis)
    u_spin = min(u_tot, max(0.0, ETA * e_soc / DT - p_dis))
    d_lim = min(max(0.0, P_MAX - p_ch), max(0.0, (C_MWH - e_soc) / (ETA * DT) - p_ch))

    crd = d_lim if p_rd > 0 else 0.0
    cru, csp, cnsp = 0.0, 0.0, 0.0
    best_spin_p = max(p_ru, p_sp)
    if p_nsp > max(0.0, best_spin_p):
        cnsp = u_tot
    else:
        if best_spin_p > 0:
            if p_ru >= p_sp:
                cru = u_spin
            else:
                csp = u_spin
        rem = max(0.0, u_tot - u_spin)
        if p_nsp > 0:
            cnsp = rem
    rev = float(p_ru * cru + p_rd * crd + p_sp * csp + p_nsp * cnsp) * DT
    return rev, cru, crd, csp, cnsp


def evaluate_actions(actions_req: np.ndarray, p_settle: np.ndarray, as_prices=None) -> dict:
    n = len(p_settle)
    e = E0
    cash = 0.0
    throughput_int = 0.0
    as_tot = {"ru": 0.0, "rd": 0.0, "sp": 0.0, "nsp": 0.0}
    soc_arr = np.zeros(n)
    for t in range(n):
        a = actions_req[t]
        p_dis, p_ch, e_next = simulate_step_clip(-a * P_MAX if a < 0 else 0.0, a * P_MAX if a > 0 else 0.0, e)
        cash += step_reward(p_settle[t], p_dis, p_ch)
        throughput_int += (p_dis / ETA) * DT
        if as_prices is not None:
            _, cru, crd, csp, cnsp = allocate_hourly_reserves_exact(
                p_dis, p_ch, e, as_prices[0][t], as_prices[1][t], as_prices[2][t], as_prices[3][t]
            )
            as_tot["ru"] += as_prices[0][t] * cru * DT
            as_tot["rd"] += as_prices[1][t] * crd * DT
            as_tot["sp"] += as_prices[2][t] * csp * DT
            as_tot["nsp"] += as_prices[3][t] * cnsp * DT
        e = e_next
        soc_arr[t] = e
    term = float(np.mean(p_settle) * ETA * e)
    as_sum = sum(as_tot.values())
    return {
        "cash_profit": cash,
        "as_rev": as_tot,
        "as_total": as_sum,
        "terminal_value": term,
        "total_profit": cash + as_sum + term,
        "efc": throughput_int / C_MWH,
        "soc": soc_arr,
    }


def solve_lp_block(prices, soc0: float, term_price: float, as_prices=None):
    h = len(prices)
    tv = term_price * ETA
    c_dis = -(prices - C_FEE - C_DEG / ETA)
    c_ch = prices + C_FEE
    r_idx = np.arange(h)
    rows = [r_idx, r_idx, r_idx, r_idx[1:]]
    cols = [r_idx, h + r_idx, 2 * h + r_idx, 2 * h + r_idx[:-1]]
    vals = [np.full(h, 1.0 / ETA), np.full(h, -ETA), np.ones(h), np.full(h - 1, -1.0)]
    A_eq = sparse.csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(h, 3 * h))
    b_eq = np.zeros(h)
    b_eq[0] = soc0
    c_s = np.zeros(h)
    c_s[-1] = -tv
    if as_prices is None:
        res = linprog(
            c=np.concatenate([c_dis, c_ch, c_s]),
            A_eq=A_eq,
            b_eq=b_eq,
            bounds=[(0, P_MAX)] * (2 * h) + [(0, C_MWH)] * h,
            method="highs",
        )
        if not res.success:
            raise RuntimeError(res.message)
        return res.x[:h], res.x[h : 2 * h], None

    A_eq = sparse.hstack([A_eq, sparse.csc_matrix((h, 4 * h))], format="csc")
    ub_r, ub_c, ub_v = [], [], []
    row0 = 0
    for off in (0, 3 * h, 5 * h, 6 * h):
        ub_r.append(row0 + r_idx); ub_c.append(off + r_idx); ub_v.append(np.ones(h))
    row0 += h
    for off in (h, 4 * h):
        ub_r.append(row0 + r_idx); ub_c.append(off + r_idx); ub_v.append(np.ones(h))
    row0 += h
    for off in (0, 3 * h, 5 * h):
        ub_r.append(row0 + r_idx); ub_c.append(off + r_idx); ub_v.append(np.full(h, 1.0 / ETA))
    ub_r.append(row0 + r_idx[1:]); ub_c.append(2 * h + r_idx[:-1]); ub_v.append(np.full(h - 1, -1.0))
    row0 += h
    for off in (h, 4 * h):
        ub_r.append(row0 + r_idx); ub_c.append(off + r_idx); ub_v.append(np.full(h, ETA))
    ub_r.append(row0 + r_idx[1:]); ub_c.append(2 * h + r_idx[:-1]); ub_v.append(np.ones(h - 1))

    b_ub = np.concatenate([
        np.full(h, P_MAX),
        np.full(h, P_MAX),
        np.r_[soc0, np.zeros(h - 1)],
        np.r_[C_MWH - soc0, np.full(h - 1, C_MWH)],
    ])
    A_ub = sparse.csc_matrix((np.concatenate(ub_v), (np.concatenate(ub_r), np.concatenate(ub_c))), shape=(4 * h, 7 * h))
    p_ru, p_rd, p_sp, p_nsp = as_prices
    c_vec = np.concatenate([c_dis, c_ch, c_s, -p_ru, -p_rd, -p_sp, -p_nsp])
    bounds = [(0, P_MAX)] * (2 * h) + [(0, C_MWH)] * h + [(0, P_MAX)] * (4 * h)
    res = linprog(c=c_vec, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if not res.success:
        raise RuntimeError(res.message)
    x = res.x
    return x[:h], x[h : 2 * h], (x[3 * h : 4 * h], x[4 * h : 5 * h], x[5 * h : 6 * h], x[6 * h : 7 * h])


def run_rolling_lp(p_decision: np.ndarray, p_settle: np.ndarray, horizon: int = 24, as_prices=None) -> dict:
    n = len(p_decision)
    soc = E0
    cash = 0.0
    as_rev = {"ru": 0.0, "rd": 0.0, "sp": 0.0, "nsp": 0.0}
    throughput_int = 0.0
    soc_trace = np.zeros(n)
    ref = float(np.median(p_decision[:min(horizon, n)]))
    for start in range(0, n, horizon):
        end = min(start + horizon, n)
        as_blk = None if as_prices is None else tuple(arr[start:end] for arr in as_prices)
        d_blk, c_blk, res_blk = solve_lp_block(p_decision[start:end], soc, ref, as_blk)
        for k in range(end - start):
            idx = start + k
            p_dis, p_ch, soc_next = simulate_step_clip(d_blk[k], c_blk[k], soc)
            cash += step_reward(p_settle[idx], p_dis, p_ch)
            throughput_int += (p_dis / ETA) * DT
            if res_blk is not None:
                as_rev["ru"] += as_prices[0][idx] * res_blk[0][k] * DT
                as_rev["rd"] += as_prices[1][idx] * res_blk[1][k] * DT
                as_rev["sp"] += as_prices[2][idx] * res_blk[2][k] * DT
                as_rev["nsp"] += as_prices[3][idx] * res_blk[3][k] * DT
            soc = soc_next
            soc_trace[idx] = soc
        ref = float(np.median(p_decision[max(0, end - 168):end]))
    term = float(np.mean(p_settle) * ETA * soc)
    as_sum = sum(as_rev.values())
    return {
        "cash_profit": cash,
        "as_rev": as_rev,
        "as_total": as_sum,
        "terminal_value": term,
        "total_profit": cash + as_sum + term,
        "efc": throughput_int / C_MWH,
        "soc": soc_trace,
    }


def run_heuristic(p_obs: np.ndarray, p_settle: np.ndarray, flag: np.ndarray | None = None, as_prices=None) -> dict:
    s = pd.Series(p_obs)
    lo = s.rolling(24 * 30, min_periods=48).quantile(0.25).bfill().values
    hi = s.rolling(24 * 30, min_periods=48).quantile(0.75).bfill().values
    acts = np.zeros(len(p_obs))
    for t in range(len(p_obs)):
        f = bool(flag[t]) if flag is not None else False
        if f and p_obs[t] >= hi[t]:
            acts[t] = -1.0
        elif f and p_obs[t] <= lo[t]:
            acts[t] = 1.0
        elif p_obs[t] >= hi[t]:
            acts[t] = -0.5
        elif p_obs[t] <= lo[t]:
            acts[t] = 0.5
    return evaluate_actions(acts, p_settle, as_prices=as_prices)


def run_directional_spread(prices: np.ndarray, flag: np.ndarray, hold_hours: int = 24) -> dict:
    s = pd.Series(prices)
    lo = s.rolling(24 * 30, min_periods=48).quantile(0.25).bfill().values
    hi = s.rolling(24 * 30, min_periods=48).quantile(0.75).bfill().values
    trades = []
    for t in range(len(prices) - hold_hours):
        if not flag[t]:
            continue
        p0, p1 = prices[t], prices[t + hold_hours]
        if p0 >= hi[t]:
            trades.append((p0 - p1) - C_FEE)
        elif p0 <= lo[t]:
            trades.append((p1 - p0) - C_FEE)
    arr = np.array(trades, dtype=float)
    return {
        "total_profit": float(arr.sum()) if len(arr) else 0.0,
        "n_trades": int(len(arr)),
        "win_rate": float((arr > 0).mean() * 100.0) if len(arr) else 0.0,
    }


ACTIONS = np.array([-1.0, 0.0, 1.0])


def discretize_linear_z(prices: np.ndarray, aux: np.ndarray | None, p_mean: float, p_std: float, a_scale_hi: float = 1.0):
    pz = np.clip(((prices - p_mean) / max(p_std, 1e-6) + 3.0) / 6.0 * 10.0, 0, 9).astype(int)
    if aux is None:
        az = np.zeros(len(prices), dtype=int)
    else:
        az = np.clip((aux / max(a_scale_hi, 1e-6)) * 5.0, 0, 4).astype(int)
    return pz, az


def train_tabular_q(p_tr, aux_tr, p_mean: float, p_std: float, a_scale_hi: float, seed: int, use_aux: bool, episodes: int = 30, alpha: float = 0.15, gamma: float = 0.95):
    rng = np.random.default_rng(seed + 42)
    Q = np.zeros((10, 5, 5, 3), dtype=float)
    pz, az = discretize_linear_z(p_tr, aux_tr if use_aux else None, p_mean, p_std, a_scale_hi)
    n = len(p_tr)
    for ep in range(episodes):
        eps = 0.30 + (0.02 - 0.30) * ep / max(1, episodes - 1)
        e = E0
        for t in range(n - 1):
            sz = min(4, int(e / C_MWH * 5))
            s = (pz[t], az[t], sz)
            ai = int(rng.integers(0, 3)) if rng.random() < eps else int(np.argmax(Q[s]))
            act = ACTIONS[ai]
            p_dis, p_ch, e_next = simulate_step_clip(-act * P_MAX if act < 0 else 0.0, act * P_MAX if act > 0 else 0.0, e)
            r = step_reward(p_tr[t], p_dis, p_ch)
            sz2 = min(4, int(e_next / C_MWH * 5))
            Q[s][ai] += alpha * (r + gamma * np.max(Q[pz[t + 1], az[t + 1], sz2]) - Q[s][ai])
            e = e_next
    return Q


def eval_tabular_q(Q, p_dec, p_settle, aux_dec, p_mean: float, p_std: float, a_scale_hi: float, use_aux: bool, as_prices=None) -> dict:
    pz, az = discretize_linear_z(p_dec, aux_dec if use_aux else None, p_mean, p_std, a_scale_hi)
    acts = np.zeros(len(p_dec))
    e = E0
    for t in range(len(p_dec)):
        sz = min(4, int(e / C_MWH * 5))
        ai = int(np.argmax(Q[pz[t], az[t], sz]))
        acts[t] = ACTIONS[ai]
        _, _, e = simulate_step_clip(-acts[t] * P_MAX if acts[t] < 0 else 0.0, acts[t] * P_MAX if acts[t] > 0 else 0.0, e)
    return evaluate_actions(acts, p_settle, as_prices=as_prices)


def train_eval_dqn(p_tr, a_tr, p_val, a_val, p_te, a_te, p_mean, p_std, a_mean, a_std, seed: int, use_anom: bool):
    torch.manual_seed(seed + 42)
    rng = np.random.default_rng(seed + 42)
    qnet = nn.Sequential(nn.Linear(3, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 3))
    tgt = nn.Sequential(nn.Linear(3, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 3))
    tgt.load_state_dict(qnet.state_dict())
    opt = torch.optim.Adam(qnet.parameters(), lr=1e-3)
    pz_tr = (p_tr - p_mean) / max(p_std, 1e-6)
    az_tr = np.zeros_like(pz_tr) if not use_anom else (a_tr - a_mean) / max(a_std, 1e-6)
    n = len(p_tr)
    buf, max_buf, step = [], 4000, 0
    for ep in range(15):
        eps = 0.30 + (0.02 - 0.30) * ep / 14.0
        start = int(rng.integers(0, max(1, n - 2000)))
        end = min(n - 1, start + 2000)
        e = E0
        for t in range(start, end):
            s = np.array([pz_tr[t], az_tr[t], e / C_MWH], dtype=np.float32)
            if rng.random() < eps:
                ai = int(rng.integers(0, 3))
            else:
                with torch.no_grad():
                    ai = int(qnet(torch.tensor(s).unsqueeze(0)).argmax().item())
            act = ACTIONS[ai]
            p_dis, p_ch, e_next = simulate_step_clip(-act * P_MAX if act < 0 else 0.0, act * P_MAX if act > 0 else 0.0, e)
            r = step_reward(p_tr[t], p_dis, p_ch) / 100.0
            s2 = np.array([pz_tr[t + 1], az_tr[t + 1], e_next / C_MWH], dtype=np.float32)
            if len(buf) >= max_buf:
                buf.pop(0)
            buf.append((s, ai, r, s2))
            e = e_next
            step += 1
            if len(buf) >= 64 and step % 8 == 0:
                idx = rng.choice(len(buf), size=64, replace=False)
                bs = torch.tensor(np.array([buf[i][0] for i in idx]), dtype=torch.float32)
                ba = torch.tensor([buf[i][1] for i in idx], dtype=torch.long)
                br = torch.tensor([buf[i][2] for i in idx], dtype=torch.float32)
                bs2 = torch.tensor(np.array([buf[i][3] for i in idx]), dtype=torch.float32)
                qp = qnet(bs).gather(1, ba.unsqueeze(1)).squeeze(1)
                with torch.no_grad():
                    qt = br + 0.95 * tgt(bs2).max(1).values
                loss = nn.functional.smooth_l1_loss(qp, qt)
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(qnet.parameters(), 1.0)
                opt.step()
                if step % 200 == 0:
                    tgt.load_state_dict(qnet.state_dict())

    def _ev(p_e, a_e):
        pz_e = (p_e - p_mean) / max(p_std, 1e-6)
        az_e = np.zeros_like(pz_e) if not use_anom else (a_e - a_mean) / max(a_std, 1e-6)
        acts = np.zeros(len(p_e))
        e = E0
        for t in range(len(p_e)):
            s = torch.tensor([pz_e[t], az_e[t], e / C_MWH], dtype=torch.float32).unsqueeze(0)
            with torch.no_grad():
                ai = int(qnet(s).argmax().item())
            acts[t] = ACTIONS[ai]
            _, _, e = simulate_step_clip(-acts[t] * P_MAX if acts[t] < 0 else 0.0, acts[t] * P_MAX if acts[t] > 0 else 0.0, e)
        return evaluate_actions(acts, p_e)["total_profit"]

    return _ev(p_val, a_val), _ev(p_te, a_te)


# ---------------------------------------------------------------------------
# Stage 1: Clean Benchmarks
# ---------------------------------------------------------------------------
def run_clean_stage():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    hourly, wide, obs_mask, tr_m, va_m, te_m = load_unified_data()
    dt = hourly["datetime"]
    p_all = hourly["SP15"].values
    ref_y = reference_anomaly_flags(p_all, tr_m)
    as_all = tuple(hourly[col].values for col in ["RegUp", "RegDown", "Spin", "NonSpin"])

    print(f"[DATA] Total={len(hourly)} h | Train={tr_m.sum()} (obs={(tr_m&obs_mask).sum()}) | Val={va_m.sum()} (obs={(va_m&obs_mask).sum()}) | Test={te_m.sum()} (obs={(te_m&obs_mask).sum()})")
    print(f"[DATA] Test ref anomalies: {ref_y[te_m].sum()} ({ref_y[te_m].mean()*100:.2f}%)")

    scaler_1d = MinMaxScaler().fit(p_all[tr_m].reshape(-1, 1))
    s_1d = scaler_1d.transform(p_all.reshape(-1, 1))
    w1_all = make_dam_blocks(s_1d)
    blk_tr = tr_m[:len(w1_all) * SEQ_LEN].reshape(-1, SEQ_LEN).min(axis=1) > 0.5
    w1_tr = w1_all[blk_tr]

    scaler_3d = MinMaxScaler().fit(wide.values[tr_m])
    s_3d = scaler_3d.transform(wide.values)
    w3_all = make_dam_blocks(s_3d)
    w3_tr = w3_all[blk_tr]

    # Single-node iForest uses causal price ratios/ramps/volatility/diurnal features (excluding robust_z to avoid label leakage)
    feats_causal = build_causal_features(dt, p_all)
    iso_cols = ["f_ratio_short", "f_ratio_long", "f_ramp", "f_accel", "f_vol_ratio", "f_hour_sin", "f_hour_cos"]
    x_if_sc = StandardScaler().fit(feats_causal.loc[tr_m, iso_cols].values).transform(feats_causal[iso_cols].values)

    det_names = ["iForest", "VAE", "Diffusion", "LSTM-AE", "GRU-AE", "MV-LSTM", "GNN-AE"]
    det_scores = {m: [] for m in det_names}
    det_runs = {m: [] for m in det_names}
    recon_errs = {m: [] for m in ["VAE", "LSTM-AE", "GRU-AE"]}
    gru_models = []

    for seed in SEEDS:
        iso = IsolationForest(contamination=0.05, random_state=seed, n_estimators=200).fit(x_if_sc[tr_m])
        s_iso = train_normalize(-iso.score_samples(x_if_sc), tr_m)
        det_scores["iForest"].append(s_iso)
        det_runs["iForest"].append(eval_detector_metrics(s_iso, ref_y, va_m, te_m))

        for mtype, wt, wa in [
            ("VAE", w1_tr, w1_all), ("Diffusion", w1_tr, w1_all),
            ("LSTM-AE", w1_tr, w1_all), ("GRU-AE", w1_tr, w1_all),
            ("MV-LSTM", w3_tr, w3_all), ("GNN-AE", w3_tr, w3_all),
        ]:
            ep = 40 if mtype in ("VAE", "Diffusion") else 25
            raw_s, recon_series, mod = train_and_score_block_ae(mtype, wt, wa, len(p_all), seed=seed, epochs=ep)
            s_norm = train_normalize(raw_s, tr_m)
            det_scores[mtype].append(s_norm)
            det_runs[mtype].append(eval_detector_metrics(s_norm, ref_y, va_m, te_m))
            if mtype == "GRU-AE":
                gru_models.append(mod)
            if mtype in recon_errs and recon_series is not None:
                recon_phys = scaler_1d.inverse_transform(recon_series.reshape(-1, 1)).flatten()
                rmse = float(np.sqrt(np.mean((p_all[te_m] - recon_phys[te_m]) ** 2)))
                mae = float(np.mean(np.abs(p_all[te_m] - recon_phys[te_m])))
                spk_hi = te_m & (ref_y == 1) & (p_all > np.quantile(p_all[tr_m], 0.90))
                bias_pct = float(np.mean((p_all[spk_hi] - recon_phys[spk_hi]) / p_all[spk_hi]) * 100.0) if spk_hi.any() else 0.0
                recon_errs[mtype].append({"rmse": rmse, "mae": mae, "spike_underest_pct": bias_pct})
        print(f"  [Detectors] seed {seed} done ({time.time()-t0:.1f}s)")

    det_summary, ens_scores, ens_metrics = {}, {}, {}
    for m in det_names:
        ranks = [causal_rank(s, tr_m) for s in det_scores[m]]
        ens_s = np.mean(ranks, axis=0)
        ens_scores[m] = ens_s
        ens_m = eval_detector_metrics(ens_s, ref_y, va_m, te_m)
        ens_metrics[m] = {k: v for k, v in ens_m.items() if k != "pred_test"}
        aurocs = [r["auroc"] for r in det_runs[m]]
        det_summary[m] = {
            "seed_auroc_mean": float(np.mean(aurocs)), "seed_auroc_std": float(np.std(aurocs, ddof=1)),
            "seed_ap_mean": float(np.mean([r["ap"] for r in det_runs[m]])),
            "seed_f1_mean": float(np.mean([r["f1"] for r in det_runs[m]])),
            "seed_prec_mean": float(np.mean([r["precision"] for r in det_runs[m]])),
            "seed_rec_mean": float(np.mean([r["recall"] for r in det_runs[m]])),
            "ensemble_auroc": ens_metrics[m]["auroc"], "ensemble_ap": ens_metrics[m]["ap"],
            "ensemble_precision": ens_metrics[m]["precision"], "ensemble_recall": ens_metrics[m]["recall"],
            "ensemble_f1": ens_metrics[m]["f1"], "ensemble_budget": ens_metrics[m]["budget"],
        }
        print(f"  {m:<10s} | Seed AUROC={det_summary[m]['seed_auroc_mean']:.3f}+/-{det_summary[m]['seed_auroc_std']:.3f} | Ens AUROC={det_summary[m]['ensemble_auroc']:.3f} | Prec={det_summary[m]['ensemble_precision']:.3f}")

    gru_ens = ens_scores["GRU-AE"]
    best_b_econ, best_val_p = 0.02, -1e9
    for b in (0.003, 0.005, 0.008, 0.01, 0.015, 0.02, 0.03, 0.05):
        cut = max(1, int(np.ceil(va_m.sum() * b)))
        fl = (gru_ens[va_m] >= np.sort(gru_ens[va_m])[-cut]).astype(int)
        vp = run_heuristic(p_all[va_m], p_all[va_m], fl)["total_profit"]
        if vp > best_val_p:
            best_val_p, best_b_econ = vp, b
    econ_m = eval_detector_metrics(gru_ens, ref_y, va_m, te_m, budget=best_b_econ)
    f1_heur_te = run_heuristic(p_all[te_m], p_all[te_m], eval_detector_metrics(gru_ens, ref_y, va_m, te_m)["pred_test"])["total_profit"]
    econ_heur_te = run_heuristic(p_all[te_m], p_all[te_m], econ_m["pred_test"])["total_profit"]

    p_tr, p_va, p_te = p_all[tr_m], p_all[va_m], p_all[te_m]
    as_va = tuple(arr[va_m] for arr in as_all)
    as_te = tuple(arr[te_m] for arr in as_all)

    lp_oracle_va = run_rolling_lp(p_va, p_va, horizon=len(p_va))
    lp_oracle_te = run_rolling_lp(p_te, p_te, horizon=len(p_te))
    lp_roll_va = run_rolling_lp(p_va, p_va, horizon=24)
    lp_roll_te = run_rolling_lp(p_te, p_te, horizon=24)
    heur_no_va = run_heuristic(p_va, p_va, None)
    heur_no_te = run_heuristic(p_te, p_te, None)

    det_flags_te, det_flags_va, per_detector_table = {}, {}, {}
    for m in ["iForest", "VAE", "Diffusion", "LSTM-AE", "GRU-AE"]:
        b = ens_metrics[m]["budget"]
        cut_v = max(1, int(np.ceil(va_m.sum() * b)))
        det_flags_va[m] = (ens_scores[m][va_m] >= np.sort(ens_scores[m][va_m])[-cut_v]).astype(int)
        cut_t = max(1, int(np.ceil(te_m.sum() * b)))
        det_flags_te[m] = (ens_scores[m][te_m] >= np.sort(ens_scores[m][te_m])[-cut_t]).astype(int)
        hd = run_heuristic(p_te, p_te, det_flags_te[m])
        sp = run_directional_spread(p_te, det_flags_te[m], hold_hours=24)
        per_detector_table[m] = {
            "heuristic_profit": hd["total_profit"], "heuristic_efc": hd["efc"],
            "spread_pnl": sp["total_profit"], "n_trades": sp["n_trades"], "win_rate": sp["win_rate"],
        }
    heur_gru_va = run_heuristic(p_va, p_va, det_flags_va["GRU-AE"])
    heur_gru_te = run_heuristic(p_te, p_te, det_flags_te["GRU-AE"])
    spread_va = run_directional_spread(p_va, det_flags_va["GRU-AE"], hold_hours=24)

    p_mean, p_std = float(np.mean(p_tr)), float(np.std(p_tr))
    vol24 = pd.Series(p_all).rolling(24, min_periods=4).std().bfill().values
    vol24_norm = np.clip(vol24 / max(float(np.quantile(vol24[tr_m], 0.99)), 1e-6), 0.0, 1.0)
    ablation_configs = {
        "Unconditioned": (None, False),
        "+ Rolling Vol.": (vol24_norm, True),
        "+ iForest": (ens_scores["iForest"], True),
        "+ LSTM-AE": (ens_scores["LSTM-AE"], True),
        "+ GRU-AE": (ens_scores["GRU-AE"], True),
        "+ GNN-AE": (ens_scores["GNN-AE"], True),
    }
    q_ablation, q_models_gru, q_models_uncond = {}, [], []
    for name, (aux, use_aux) in ablation_configs.items():
        va_profits, te_profits, te_efcs = [], [], []
        for seed in SEEDS:
            Q = train_tabular_q(p_tr, None if aux is None else aux[tr_m], p_mean, p_std, 1.0, seed=seed, use_aux=use_aux)
            rv = eval_tabular_q(Q, p_va, p_va, None if aux is None else aux[va_m], p_mean, p_std, 1.0, use_aux)
            rt = eval_tabular_q(Q, p_te, p_te, None if aux is None else aux[te_m], p_mean, p_std, 1.0, use_aux)
            va_profits.append(rv["total_profit"]); te_profits.append(rt["total_profit"]); te_efcs.append(rt["efc"])
            if name == "+ GRU-AE":
                q_models_gru.append(Q)
            if name == "Unconditioned":
                q_models_uncond.append(Q)
        q_ablation[name] = {
            "test_profits": te_profits, "test_mean": float(np.mean(te_profits)), "test_std": float(np.std(te_profits, ddof=1)),
            "val_profits": va_profits, "val_mean": float(np.mean(va_profits)), "val_std": float(np.std(va_profits, ddof=1)),
            "efc_mean": float(np.mean(te_efcs)), "efc_std": float(np.std(te_efcs, ddof=1)),
        }
        print(f"  [Q-Ablation] {name:<16s} | Test=${q_ablation[name]['test_mean']:,.0f}+/-{q_ablation[name]['test_std']:,.0f} | Val=${q_ablation[name]['val_mean']:,.0f} | EFC={q_ablation[name]['efc_mean']:.1f}")

    t_uncond, t_gru, t_lstm = q_ablation["Unconditioned"]["test_profits"], q_ablation["+ GRU-AE"]["test_profits"], q_ablation["+ LSTM-AE"]["test_profits"]
    welch_t, welch_p = stats.ttest_ind(t_gru, t_uncond, equal_var=False)
    welch_lstm_t, welch_lstm_p = stats.ttest_ind(t_gru, t_lstm, equal_var=False)
    _, mwu_p = stats.mannwhitneyu(t_gru, t_uncond, alternative="two-sided")
    lev_f, lev_p = stats.levene(t_uncond, t_gru)
    s_u, s_g = np.std(t_uncond, ddof=1), np.std(t_gru, ddof=1)
    f_ratio = float((s_u / max(s_g, 1e-9)) ** 2)
    f_p = float(2 * stats.f.sf(f_ratio, 4, 4))

    a_mean, a_std = float(np.mean(gru_ens[tr_m])), float(np.std(gru_ens[tr_m]))
    dqn_no_va, dqn_no_te, dqn_yes_va, dqn_yes_te = [], [], [], []
    for seed in SEEDS:
        vn, tn = train_eval_dqn(p_tr, gru_ens[tr_m], p_va, gru_ens[va_m], p_te, gru_ens[te_m], p_mean, p_std, a_mean, a_std, seed, False)
        vy, ty = train_eval_dqn(p_tr, gru_ens[tr_m], p_va, gru_ens[va_m], p_te, gru_ens[te_m], p_mean, p_std, a_mean, a_std, seed, True)
        dqn_no_va.append(vn); dqn_no_te.append(tn); dqn_yes_va.append(vy); dqn_yes_te.append(ty)

    coopt_oracle_te = run_rolling_lp(p_te, p_te, horizon=len(p_te), as_prices=as_te)
    coopt_lp_te = run_rolling_lp(p_te, p_te, horizon=24, as_prices=as_te)
    coopt_heur_te = run_heuristic(p_te, p_te, det_flags_te["GRU-AE"], as_prices=as_te)
    coopt_heur_nosig_te = run_heuristic(p_te, p_te, None, as_prices=as_te)
    coopt_q_uncond = [eval_tabular_q(Q, p_te, p_te, None, p_mean, p_std, 1.0, False, as_prices=as_te) for Q in q_models_uncond]
    coopt_q_gru = [eval_tabular_q(Q, p_te, p_te, gru_ens[te_m], p_mean, p_std, 1.0, True, as_prices=as_te) for Q in q_models_gru]
    coopt_summary = {
        "clairvoyant_coopt": {k: v for k, v in coopt_oracle_te.items() if k != "soc"},
        "rolling_lp_coopt": {k: v for k, v in coopt_lp_te.items() if k != "soc"},
        "heuristic_coopt": {k: v for k, v in coopt_heur_te.items() if k != "soc"},
        "heuristic_nosig_coopt": {k: v for k, v in coopt_heur_nosig_te.items() if k != "soc"},
        "q_uncond_coopt_mean": float(np.mean([x["total_profit"] for x in coopt_q_uncond])),
        "q_uncond_coopt_std": float(np.std([x["total_profit"] for x in coopt_q_uncond], ddof=1)),
        "q_gru_coopt_mean": float(np.mean([x["total_profit"] for x in coopt_q_gru])),
        "q_gru_coopt_std": float(np.std([x["total_profit"] for x in coopt_q_gru], ddof=1)),
        "q_gru_coopt_efc": float(np.mean([x["efc"] for x in coopt_q_gru])),
        "q_gru_energy_mean": float(np.mean([x["cash_profit"] + x["terminal_value"] for x in coopt_q_gru])),
        "q_gru_as_mean": float(np.mean([x["as_total"] for x in coopt_q_gru])),
        "q_gru_as_breakdown": {k: float(np.mean([x["as_rev"][k] for x in coopt_q_gru])) for k in ["ru", "rd", "sp", "nsp"]},
    }
    print(f"  [Co-Opt] Q+GRU={coopt_summary['q_gru_coopt_mean']:,.0f} | Q-Uncond={coopt_summary['q_uncond_coopt_mean']:,.0f} | Heur={coopt_summary['heuristic_coopt']['total_profit']:,.0f} | LP={coopt_summary['rolling_lp_coopt']['total_profit']:,.0f}")

    ts0 = time.perf_counter()
    _ = build_causal_features(dt.iloc[:1000], p_all[:1000])
    feat_ms = (time.perf_counter() - ts0) * 1000 / 1000.0
    x_1w, x_3w = torch.tensor(w1_all[:1], dtype=torch.float32), torch.tensor(w3_all[:1], dtype=torch.float32)

    def _time_torch(mod, x_in):
        mod.eval()
        with torch.no_grad():
            for _ in range(50):
                _ = mod(x_in)
            arr = []
            for _ in range(300):
                st = time.perf_counter(); _ = mod(x_in); arr.append((time.perf_counter() - st) * 1000)
        return float(np.median(arr))

    _ = _time_torch(gru_models[0], x_1w)
    gru_ms = _time_torch(gru_models[0], x_1w)
    lstm_ms = _time_torch(LSTMAutoencoder(in_dim=1), x_1w)
    gnn_ms = _time_torch(GNNAutoencoder(n_nodes=3), x_3w)

    out = {
        "data_stats": {
            "total_hours": int(len(hourly)),
            "train_hours": int(tr_m.sum()), "train_obs": int((tr_m & obs_mask).sum()),
            "val_hours": int(va_m.sum()), "val_obs": int((va_m & obs_mask).sum()),
            "test_hours": int(te_m.sum()), "test_obs": int((te_m & obs_mask).sum()),
            "test_ref_anomalies": int(ref_y[te_m].sum()), "test_ref_pct": float(ref_y[te_m].mean() * 100.0),
        },
        "detector_summary": det_summary,
        "recon_errors": {
            m: {
                "rmse_mean": float(np.mean([x["rmse"] for x in v])),
                "rmse_std": float(np.std([x["rmse"] for x in v], ddof=1)),
                "mae_mean": float(np.mean([x["mae"] for x in v])),
                "spike_underest_pct": float(np.mean([x["spike_underest_pct"] for x in v])),
            } for m, v in recon_errs.items()
        },
        "threshold_recal": {
            "f1_prec": ens_metrics["GRU-AE"]["precision"], "f1_heur_profit": f1_heur_te,
            "econ_budget": best_b_econ, "econ_prec": econ_m["precision"], "econ_heur_profit": econ_heur_te,
        },
        "benchmarks": {
            "clairvoyant_lp": {"test": lp_oracle_te["total_profit"], "val": lp_oracle_va["total_profit"], "efc": lp_oracle_te["efc"]},
            "rolling_lp_24h": {"test": lp_roll_te["total_profit"], "val": lp_roll_va["total_profit"], "efc": lp_roll_te["efc"]},
            "heuristic_no_sig": {"test": heur_no_te["total_profit"], "val": heur_no_va["total_profit"], "efc": heur_no_te["efc"]},
            "heuristic_gru_sig": {"test": heur_gru_te["total_profit"], "val": heur_gru_va["total_profit"], "efc": heur_gru_te["efc"]},
            "spread_gru": {
                "test": per_detector_table["GRU-AE"]["spread_pnl"], "trades": per_detector_table["GRU-AE"]["n_trades"],
                "win_pct": per_detector_table["GRU-AE"]["win_rate"], "val": spread_va["total_profit"], "val_trades": spread_va["n_trades"],
            },
            "dqn_no_sig": {"test_mean": float(np.mean(dqn_no_te)), "test_std": float(np.std(dqn_no_te, ddof=1)), "val_mean": float(np.mean(dqn_no_va)), "val_std": float(np.std(dqn_no_va, ddof=1))},
            "dqn_gru_sig": {"test_mean": float(np.mean(dqn_yes_te)), "test_std": float(np.std(dqn_yes_te, ddof=1)), "val_mean": float(np.mean(dqn_yes_va)), "val_std": float(np.std(dqn_yes_va, ddof=1))},
        },
        "q_ablation": q_ablation,
        "stats_tests": {
            "welch_t": float(welch_t), "welch_p": float(welch_p),
            "welch_lstm_t": float(welch_lstm_t), "welch_lstm_p": float(welch_lstm_p),
            "mwu_p": float(mwu_p), "levene_f": float(lev_f), "levene_p": float(lev_p),
            "f_ratio": f_ratio, "f_p": f_p,
            "sd_red_pct": float((s_u - s_g) / s_u * 100.0), "var_red_pct": float((1.0 - (s_g / s_u) ** 2) * 100.0),
            "efc_red_pct": float((q_ablation["Unconditioned"]["efc_mean"] - q_ablation["+ GRU-AE"]["efc_mean"]) / q_ablation["Unconditioned"]["efc_mean"] * 100.0),
        },
        "per_detector": per_detector_table,
        "cooptimization": coopt_summary,
        "latency_ms": {"feat_per_hr": feat_ms, "gru_ae": gru_ms, "lstm_ae": lstm_ms, "gnn_ae": gnn_ms},
    }
    with open(OUT_DIR / "clean_results.json", "w") as f:
        json.dump(out, f, indent=2)

    df_scored = hourly[["datetime", "SP15"]].copy()
    df_scored["ref_anomaly"] = ref_y
    for m in det_names:
        df_scored[m] = ens_scores[m]
    df_scored.to_pickle(OUT_DIR / "scored_unified.pkl")
    np.save(OUT_DIR / "clean_soc_q_gru.npy", eval_tabular_q(q_models_gru[0], p_te, p_te, gru_ens[te_m], p_mean, p_std, 1.0, True)["soc"])
    np.save(OUT_DIR / "clean_soc_q_uncond.npy", eval_tabular_q(q_models_uncond[0], p_te, p_te, None, p_mean, p_std, 1.0, False)["soc"])
    np.save(OUT_DIR / "clean_soc_lp.npy", lp_roll_te["soc"])
    print(f"[CLEAN STAGE COMPLETE] Saved to {OUT_DIR / 'clean_results.json'} in {time.time()-t0:.1f}s")


# ---------------------------------------------------------------------------
# Stage 2: Adversarial Defense, Break-Even Precision, & Transfer (Both Q+GRU & LP)
# ---------------------------------------------------------------------------
def run_adversarial_stage():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    hourly, _, _, tr_m, va_m, te_m = load_unified_data()
    dt = hourly["datetime"]
    p_true = hourly["SP15"].values
    p_tr = p_true[tr_m]
    p_mean, p_std = float(np.mean(p_tr)), float(np.std(p_tr))

    s1 = MinMaxScaler().fit(p_tr.reshape(-1, 1))
    w1_all = make_dam_blocks(s1.transform(p_true.reshape(-1, 1)))
    blk_tr = tr_m[:len(w1_all) * SEQ_LEN].reshape(-1, SEQ_LEN).min(axis=1) > 0.5
    w1_tr = w1_all[blk_tr]

    q_tables, gru_aes = [], []
    for seed in SEEDS:
        raw_s, _, mod = train_and_score_block_ae("GRU-AE", w1_tr, w1_all, len(p_true), seed=seed, epochs=25)
        sorted_tr_raw = np.sort(raw_s[tr_m])
        s_rank = np.searchsorted(sorted_tr_raw, raw_s, side="right") / float(len(sorted_tr_raw))
        Q = train_tabular_q(p_tr, s_rank[tr_m], p_mean, p_std, 1.0, seed=seed, use_aux=True)
        gru_aes.append((mod, sorted_tr_raw))
        q_tables.append(Q)

    def score_gru_test(mod, sorted_tr_raw, p_dec_te):
        w = make_dam_blocks(s1.transform(p_dec_te.reshape(-1, 1)))
        mod.eval()
        with torch.no_grad():
            x = torch.tensor(w, dtype=torch.float32)
            raw = (x - mod(x)).pow(2).mean(dim=2).numpy().flatten()[: len(p_dec_te)]
        return np.searchsorted(sorted_tr_raw, raw, side="right") / float(len(sorted_tr_raw))

    def eval_both_controllers(p_dec_te, p_set_te, seed: int):
        v_lp = run_rolling_lp(p_dec_te, p_set_te, horizon=24)["total_profit"]
        mod, sorted_tr_raw = gru_aes[seed]
        g_sc = score_gru_test(mod, sorted_tr_raw, p_dec_te)
        v_ql = eval_tabular_q(q_tables[seed], p_dec_te, p_set_te, g_sc, p_mean, p_std, 1.0, True)["total_profit"]
        return v_lp, v_ql

    fams = ["naive", "adaptive", "sinusoidal"]
    fam_cache = {}
    for fam in fams:
        for seed in SEEDS:
            ak = ATTACKS[fam](p_true, seed=seed)
            ds = run_detectors(dt, ak.observed, tr_m, seed=seed, epochs=25)
            fs = ds.ensemble >= select_detector_threshold(ds.ensemble, va_m, budget=0.12)
            xs = build_causal_features(dt, ak.observed, detector_scores=ds.as_dict())
            ex = expected_price_causal(dt, ak.observed)
            lp_c, ql_c = eval_both_controllers(p_true[te_m], p_true[te_m], seed)
            lp_a, ql_a = eval_both_controllers(ak.observed[te_m], p_true[te_m], seed)
            fam_cache[(fam, seed)] = (ak, ds, fs, xs, ex, lp_c, ql_c, lp_a, ql_a)

    clean_det_cache = {}
    for seed in SEEDS:
        det_c = run_detectors(dt, p_true, tr_m, seed=seed, epochs=25)
        fl_c = det_c.ensemble >= select_detector_threshold(det_c.ensemble, va_m, budget=0.12)
        feats_c = build_causal_features(dt, p_true, detector_scores=det_c.as_dict())
        ex_c = expected_price_causal(dt, p_true)
        clean_det_cache[seed] = (fl_c, feats_c, ex_c)

    clean_overhead = {"lp": [], "ql": []}
    atk_results = {}
    be_rows_lp, be_rows_ql, rz_rows_lp, rz_rows_ql = [], [], [], []

    for atk_name in fams:
        runs = []
        for seed in SEEDS:
            atk, det, flagged, feats, expected, lp_clean, ql_clean, lp_atk, ql_atk = fam_cache[(atk_name, seed)]
            p_obs, y = atk.observed, atk.mask.astype(int)
            clf = train_classifier(feats, y, flagged, fit_mask=tr_m, val_mask=va_m, seed=seed)
            thr_cons = conservative_threshold(clf.p_synthetic, y, flagged, va_m, target_precision=0.99)

            if atk_name == "naive":
                fl_c, feats_c, ex_c = clean_det_cache[seed]
                p_c = np.zeros(len(p_true))
                p_c[fl_c] = clf.model.predict_proba(feats_c[FEATURE_COLS].values[fl_c])[:, 1]
                p_clean_filt = np.where((p_c >= thr_cons)[te_m], ex_c[te_m], p_true[te_m])
                lp_cf, ql_cf = eval_both_controllers(p_clean_filt, p_true[te_m], seed)
                clean_overhead["lp"].append((lp_cf - lp_clean) / abs(lp_clean) * 100.0)
                clean_overhead["ql"].append((ql_cf - ql_clean) / abs(ql_clean) * 100.0)

            pt, po, ex = p_true[te_m], p_obs[te_m], expected[te_m]
            f_f1 = (clf.p_synthetic >= clf.threshold)[te_m]
            f_cons = (clf.p_synthetic >= thr_cons)[te_m]
            f_ora = atk.mask[te_m]

            lp_f1, ql_f1 = eval_both_controllers(np.where(f_f1, ex, po), pt, seed)
            lp_cons, ql_cons = eval_both_controllers(np.where(f_cons, ex, po), pt, seed)
            lp_ora, ql_ora = eval_both_controllers(np.where(f_ora, ex, po), pt, seed)

            rep_cons = classification_report_at(clf.p_synthetic, y, flagged, te_m, thr_cons)
            runs.append({
                "seed": seed,
                "detect_recall": float((flagged & (y == 1))[te_m].sum() / max((y[te_m] == 1).sum(), 1)),
                "clf_auroc": auroc_on(clf.p_synthetic, y, flagged, te_m),
                "cons_prec": rep_cons["precision"], "cons_rec": rep_cons["recall"],
                "lp_dmg": (lp_atk - lp_clean) / abs(lp_clean) * 100.0,
                "lp_rec_f1": recovery_pct(lp_f1, lp_atk, lp_clean),
                "lp_rec_cons": recovery_pct(lp_cons, lp_atk, lp_clean),
                "lp_rec_ora": recovery_pct(lp_ora, lp_atk, lp_clean),
                "ql_dmg": (ql_atk - ql_clean) / abs(ql_clean) * 100.0,
                "ql_rec_f1": recovery_pct(ql_f1, ql_atk, ql_clean),
                "ql_rec_cons": recovery_pct(ql_cons, ql_atk, ql_clean),
                "ql_rec_ora": recovery_pct(ql_ora, ql_atk, ql_clean),
            })

            pred_be = ((clf.p_synthetic >= clf.threshold) & flagged)[te_m]
            tp_m, fp_m = pred_be & f_ora, pred_be & (~f_ora)
            ntp, nfp = int(tp_m.sum()), int(fp_m.sum())
            if ntp > 0 and nfp > 0:
                lp_tp, ql_tp = eval_both_controllers(np.where(tp_m, ex, po), pt, seed)
                lp_fp, ql_fp = eval_both_controllers(np.where(fp_m, ex, po), pt, seed)
                for lst, v0, vtp, vfp in [(be_rows_lp, lp_atk, lp_tp, lp_fp), (be_rows_ql, ql_atk, ql_tp, ql_fp)]:
                    s_tp, l_fp = (vtp - v0) / ntp, (vfp - v0) / nfp
                    p_st = l_fp / (l_fp - s_tp) if (l_fp < 0 and s_tp > 0) else np.nan
                    lst.append({"attack": atk_name, "seed": seed, "prec": ntp / (ntp + nfp), "saved_tp": s_tp, "lost_fp": l_fp, "p_star": p_st})

            z = feats["f_robust_z"].values
            best_k, best_v = 3.0, -1e9
            for k in np.arange(1.0, 8.1, 0.5):
                v_z = run_rolling_lp(np.where(z[va_m] > k, expected[va_m], p_obs[va_m]), p_true[va_m], 24)["total_profit"]
                if v_z > best_v:
                    best_v, best_k = v_z, k
            pred_z = z[te_m] > best_k
            ztp, zfp = pred_z & f_ora, pred_z & (~f_ora)
            nztp, nzfp = int(ztp.sum()), int(zfp.sum())
            if nztp > 0 and nzfp > 0:
                lp_ztp, ql_ztp = eval_both_controllers(np.where(ztp, ex, po), pt, seed)
                lp_zfp, ql_zfp = eval_both_controllers(np.where(zfp, ex, po), pt, seed)
                for lst, v0, vtp, vfp in [(rz_rows_lp, lp_atk, lp_ztp, lp_zfp), (rz_rows_ql, ql_atk, ql_ztp, ql_zfp)]:
                    s_tp, l_fp = (vtp - v0) / nztp, (vfp - v0) / nzfp
                    p_st = l_fp / (l_fp - s_tp) if (l_fp < 0 and s_tp > 0) else np.nan
                    lst.append({"attack": atk_name, "seed": seed, "prec": nztp / (nztp + nzfp), "saved_tp": s_tp, "lost_fp": l_fp, "p_star": p_st})

        atk_results[atk_name] = {
            k: {"mean": float(np.mean([r[k] for r in runs])), "std": float(np.std([r[k] for r in runs], ddof=1))}
            for k in runs[0] if k != "seed"
        }
        print(f"  [Attack:{atk_name:<10s}] AUROC={atk_results[atk_name]['clf_auroc']['mean']:.3f} | LP Dmg={atk_results[atk_name]['lp_dmg']['mean']:.2f}% Cons={atk_results[atk_name]['lp_rec_cons']['mean']:+.1f}% | QL Dmg={atk_results[atk_name]['ql_dmg']['mean']:.2f}% Cons={atk_results[atk_name]['ql_rec_cons']['mean']:+.1f}%")

    combos = [([s], t) for s, t in itertools.product(fams, fams)] + [([f for f in fams if f != t], t) for t in fams]
    transfer_rows = []
    for sources, target in combos:
        pair_runs = []
        for seed in SEEDS:
            feat_p, y_p, tr_p, va_p = [], [], [], []
            for src in sources:
                ak, _, fs, xs, _, _, _, _, _ = fam_cache[(src, seed)]
                kp = (tr_m | va_m) & fs
                feat_p.append(xs[kp]); y_p.append(ak.mask.astype(int)[kp]); tr_p.append(tr_m[kp]); va_p.append(va_m[kp])
            all_r = np.ones(sum(len(x) for x in feat_p), dtype=bool)
            y_cat, va_cat = np.concatenate(y_p), np.concatenate(va_p)
            clf_s = train_classifier(pd.concat(feat_p, ignore_index=True), y_cat, all_r, np.concatenate(tr_p), va_cat, seed=seed)
            thr_c = conservative_threshold(clf_s.p_synthetic, y_cat, all_r, va_cat, target_precision=0.99)

            ak_t, _, fs_t, xs_t, ex_t, lp_c, ql_c, lp_a, ql_a = fam_cache[(target, seed)]
            p_t = np.zeros(len(xs_t))
            p_t[fs_t] = clf_s.model.predict_proba(xs_t[FEATURE_COLS].values[fs_t])[:, 1]
            po, pt, ex = ak_t.observed[te_m], p_true[te_m], ex_t[te_m]
            p_def = np.where((p_t >= thr_c)[te_m], ex, po)
            lp_d, ql_d = eval_both_controllers(p_def, pt, seed)
            rep = classification_report_at(p_t, ak_t.mask.astype(int), fs_t, te_m, thr_c)
            pair_runs.append({
                "auroc": auroc_on(p_t, ak_t.mask.astype(int), fs_t, te_m),
                "prec": rep["precision"], "rec": rep["recall"],
                "lp_rec": recovery_pct(lp_d, lp_a, lp_c), "ql_rec": recovery_pct(ql_d, ql_a, ql_c),
            })
        src_lbl = "+".join(sources)
        row_s = {"source": src_lbl, "target": target}
        for k in pair_runs[0]:
            row_s[f"{k}_mean"] = float(np.mean([r[k] for r in pair_runs]))
            row_s[f"{k}_std"] = float(np.std([r[k] for r in pair_runs], ddof=1))
        transfer_rows.append(row_s)
        print(f"  [Transfer] {src_lbl:>20s} -> {target:<10s} | AUROC={row_s['auroc_mean']:.3f} | LP Rec={row_s['lp_rec_mean']:+6.1f}%+/-{row_s['lp_rec_std']:4.1f}% | QL Rec={row_s['ql_rec_mean']:+6.1f}%+/-{row_s['ql_rec_std']:4.1f}%")

    def _agg_be(rows):
        valid = [r for r in rows if np.isfinite(r["p_star"]) and 0 < r["p_star"] < 1.5]
        return {
            "n_runs": len(rows),
            "prec_mean": float(np.mean([r["prec"] for r in rows])) if rows else float("nan"),
            "saved_tp_mean": float(np.mean([r["saved_tp"] for r in rows])) if rows else float("nan"),
            "lost_fp_mean": float(np.mean([r["lost_fp"] for r in rows])) if rows else float("nan"),
            "p_star_mean": float(np.mean([r["p_star"] for r in valid])) if valid else float("nan"),
            "p_star_std": float(np.std([r["p_star"] for r in valid], ddof=1)) if len(valid) > 1 else 0.0,
            "per_attack": {
                a: {
                    "saved_tp": float(np.mean([r["saved_tp"] for r in rows if r["attack"] == a])),
                    "lost_fp": float(np.mean([r["lost_fp"] for r in rows if r["attack"] == a])),
                    "p_star": float(np.nanmean([r["p_star"] for r in rows if r["attack"] == a])),
                }
                for a in ["naive", "adaptive", "sinusoidal"] if any(r["attack"] == a for r in rows)
            },
        }

    adv_out = {
        "clean_overhead_pct": {
            "lp_mean": float(np.mean(clean_overhead["lp"])), "lp_std": float(np.std(clean_overhead["lp"], ddof=1)),
            "ql_mean": float(np.mean(clean_overhead["ql"])), "ql_std": float(np.std(clean_overhead["ql"], ddof=1)),
        },
        "attacks": atk_results,
        "breakeven_lp": {"learned": _agg_be(be_rows_lp), "robust_z": _agg_be(rz_rows_lp), "raw_learned": be_rows_lp},
        "breakeven_ql": {"learned": _agg_be(be_rows_ql), "robust_z": _agg_be(rz_rows_ql), "raw_learned": be_rows_ql},
        "transfer": transfer_rows,
    }
    with open(OUT_DIR / "adv_results.json", "w") as f:
        json.dump(adv_out, f, indent=2)
    print(f"[ADVERSARIAL STAGE COMPLETE] Saved to {OUT_DIR / 'adv_results.json'} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["clean", "adv", "all"], default="clean")
    args = ap.parse_args()
    if args.stage in ("clean", "all"):
        run_clean_stage()
    if args.stage in ("adv", "all"):
        run_adversarial_stage()
