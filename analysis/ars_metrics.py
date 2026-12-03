# -*- coding: utf-8 -*-
"""ars_metrics.py - numerics for the ARS revision toolkit (no file I/O).

All functions take per-clip arrays and an index vector `idx` (positions, repeats
allowed) so that a cluster-bootstrap replicate is just another `idx`.
"""
import numpy as np


def softmax(x):
    z = x - x.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def bin_index(v, n_bins):
    """Equal-width bins on [0, 1]: first bin [0, 1/n], others (lo, hi] (as analyze.ece15)."""
    return np.searchsorted(np.linspace(0.0, 1.0, n_bins + 1)[1:-1], v, side="left")


def ece15_loop(probs, targets, n_bins=15):
    """Reference loop implementation, identical to experiments/c2_c5_remediation/analyze.ece15."""
    conf = probs.max(axis=-1)
    correct = (probs.argmax(axis=-1) == targets).astype(np.float64)
    n = len(targets)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    out = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = ((conf >= lo) & (conf <= hi)) if i == 0 else ((conf > lo) & (conf <= hi))
        c = int(m.sum())
        if c:
            out += (c / n) * abs(float(correct[m].mean()) - float(conf[m].mean()))
    return float(out)


class Stage:
    """Per-clip quantities of one cell at one temperature."""

    def __init__(self, logits, y, T, n_bins=15):
        self.T = float(T)
        self.n_bins = n_bins
        self.p = softmax(logits / T)
        self.K = self.p.shape[1]
        self.conf = self.p.max(1)
        self.pred = self.p.argmax(1)
        self.correct = (self.pred == y).astype(np.float64)
        self.bins = bin_index(self.conf, n_bins)
        self.nll = -np.log(np.clip(self.p[np.arange(len(y)), y], 1e-12, 1.0))
        onehot = np.eye(self.K)[y]
        self.brier = ((self.p - onehot) ** 2).sum(1)
        # classwise: bin of p_k for every clip and class, flattened key k * n_bins + bin
        self.cw_key = (np.arange(self.K)[None, :] * n_bins + bin_index(self.p, n_bins))
        self.onehot = onehot
        # dense rank of confidence (ties share a rank) for fast replicate sorting
        _, inv = np.unique(self.conf, return_inverse=True)
        self.conf_rank = inv.astype(np.int64)


def ece(st, idx):
    b = st.bins[idx]
    sc = np.bincount(b, weights=st.conf[idx], minlength=st.n_bins)
    sa = np.bincount(b, weights=st.correct[idx], minlength=st.n_bins)
    return float(np.abs(sa - sc).sum() / len(idx))


def reliability_bins(st, idx):
    """Per bin: count, mean confidence, accuracy (NaN for empty bins)."""
    b = st.bins[idx]
    cnt = np.bincount(b, minlength=st.n_bins).astype(np.float64)
    sc = np.bincount(b, weights=st.conf[idx], minlength=st.n_bins)
    sa = np.bincount(b, weights=st.correct[idx], minlength=st.n_bins)
    with np.errstate(invalid="ignore", divide="ignore"):
        return cnt, sc / cnt, sa / cnt


def adaptive_ece(st, idx, n_bins=15):
    """Top-label ECE with equal-mass bins (np.array_split of the stable confidence order)."""
    conf, cor = st.conf[idx], st.correct[idx]
    o = np.argsort(conf, kind="stable")
    n = len(idx)
    return float(sum(len(b) / n * abs(cor[b].mean() - conf[b].mean())
                     for b in np.array_split(o, n_bins) if len(b)))


def classwise_ece(st, idx):
    """Mean over all K classes of the equal-width ECE of p_k against 1[y = k]."""
    nb, K = st.n_bins, st.K
    key = st.cw_key[idx].ravel()
    sp = np.bincount(key, weights=st.p[idx].ravel(), minlength=K * nb)
    sy = np.bincount(key, weights=st.onehot[idx].ravel(), minlength=K * nb)
    return float(np.abs(sy - sp).sum() / (len(idx) * K))


def aurc_curve(conf, err):
    """Selective risk at coverage k/n, k = 1..n, confidence descending; ties by expectation."""
    n = len(conf)
    o = np.argsort(-conf, kind="stable")
    c, e = conf[o], err[o].astype(np.float64)
    _, start, counts = np.unique(-c, return_index=True, return_counts=True)
    block_err = np.add.reduceat(e, start)
    blk = np.repeat(np.arange(len(start)), counts)
    before = np.concatenate([[0.0], np.cumsum(block_err)[:-1]])[blk]
    pos_in = np.arange(n) - start[blk] + 1
    cum_err = before + pos_in * (block_err / counts)[blk]
    return cum_err / np.arange(1, n + 1)


def aurc_from_rank(st, idx):
    """AURC, optimal AURC, E-AURC for a replicate, using the precomputed dense rank."""
    r = st.conf_rank[idx]
    err = 1.0 - st.correct[idx]
    n = len(idx)
    o = np.argsort(-r, kind="stable")
    rs, e = r[o], err[o]
    _, start, counts = np.unique(-rs, return_index=True, return_counts=True)
    block_err = np.add.reduceat(e, start)
    blk = np.repeat(np.arange(len(start)), counts)
    before = np.concatenate([[0.0], np.cumsum(block_err)[:-1]])[blk]
    pos_in = np.arange(n) - start[blk] + 1
    k = np.arange(1, n + 1)
    risk = (before + pos_in * (block_err / counts)[blk]) / k
    n_err = err.sum()
    opt = np.maximum(0.0, k - (n - n_err)) / k
    a, ao = float(risk.mean()), float(opt.mean())
    return a, ao, a - ao


def auroc_correct_vs_wrong(st, idx):
    """P(conf of a correct clip > conf of a wrong clip), ties 0.5; NaN if one group is empty."""
    r = st.conf_rank[idx].astype(np.float64)
    cor = st.correct[idx] > 0.5
    n1, n0 = int(cor.sum()), int((~cor).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    # average ranks of r (ties averaged)
    o = np.argsort(r, kind="stable")
    rs = r[o]
    _, start, counts = np.unique(rs, return_index=True, return_counts=True)
    avg = start + (counts + 1) / 2.0
    ranks = np.empty(len(r))
    ranks[o] = np.repeat(avg, counts)
    return float((ranks[cor].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def decision_metrics(pred, y, idx, neg, rare, K):
    """Temperature-invariant metrics (argmax only). neg: class index; rare: list of indices."""
    p, t = pred[idx], y[idx]
    out = {"acc": float((p == t).mean())}
    is_neg_t, is_neg_p = t == neg, p == neg
    nn, ni = int(is_neg_t.sum()), int((~is_neg_t).sum())
    fa = int((is_neg_t & ~is_neg_p).sum())
    miss = int((~is_neg_t & is_neg_p).sum())
    wrong_type = int((~is_neg_t & ~is_neg_p & (p != t)).sum())
    n_err = int((p != t).sum())
    nan = float("nan")
    out["false_alarm_rate"] = fa / nn if nn else nan
    out["missed_incident_rate"] = miss / ni if ni else nan
    out["n_false_alarm"] = float(fa)
    out["n_missed_incident"] = float(miss)
    out["n_wrong_incident_type"] = float(wrong_type)
    out["n_errors"] = float(n_err)
    out["frac_err_missed_incident"] = miss / n_err if n_err else nan
    out["frac_err_false_alarm"] = fa / n_err if n_err else nan
    out["frac_err_wrong_incident_type"] = wrong_type / n_err if n_err else nan
    rm = np.isin(t, rare)
    out["rare_recall_pooled"] = float((p[rm] == t[rm]).mean()) if rm.any() else nan
    cnt = np.bincount(t, minlength=K)
    hit = np.bincount(t, weights=(p == t).astype(np.float64), minlength=K)
    with np.errstate(invalid="ignore", divide="ignore"):
        rec = hit / cnt
    for k in range(K):
        out[f"recall_c{k}"] = float(rec[k]) if cnt[k] else nan
    return out


def stage_metrics(st, idx, adaptive_bins=15):
    out = {"ece": ece(st, idx), "conf": float(st.conf[idx].mean()),
           "nll": float(st.nll[idx].mean()), "brier": float(st.brier[idx].mean()),
           "adaptive_ece": adaptive_ece(st, idx, adaptive_bins), "classwise_ece": classwise_ece(st, idx),
           "auroc_conf_correct_vs_wrong": auroc_correct_vs_wrong(st, idx)}
    out["conf_minus_acc"] = out["conf"] - float(st.correct[idx].mean())
    out["aurc"], out["aurc_optimal"], out["e_aurc"] = aurc_from_rank(st, idx)
    return out


def confusion(pred, y, idx, K):
    return np.bincount(y[idx] * K + pred[idx], minlength=K * K).reshape(K, K)
