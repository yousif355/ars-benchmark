"""Analysis of SPEC-ARS-R1 (spec sections 8, 8b, 9, 10): metrics per model, cell and stage; BCa 95% cluster-bootstrap
intervals over source groups; paired differences; Clopper-Pearson for the rare classes; Spearman across cells; the
claim rules C1 to C4 as code. Extends the toolkit F:/HWID12_work/ars_revision_tools (ars_metrics.py, copied
byte-identical to rebuild/ars/ars_metrics.py, sha256 a6a5f565...91a5; its definitions are kept and imported).

Written with AI coding assistance on 2026-11-23 in SPEC-ARS-R1 micro-task A1a step 2g (task instruction
F:/HWID12_work/ars_rebuild/A1a/ars_A1a_task_instruction.md, sha256 e4bcaaff...9d76); by rule Q1 the researcher's code
written with AI assistance. Target path: rebuild/ars/analyze.py.

Fixed now (spec section 8, before any result):
  bootstrap   cluster bootstrap over the source groups of splits/v2 (the "group" column of
              runs/rebuild1/prereg_3p/groups_constrained.csv; rebuild/e1/crossfit.py GROUPS_REL), B = 10,000,
              numpy default_rng(20261130). ONE resample (a B x G matrix of group draws, drawn once) is shared by every
              model, cell and stage, so every difference is paired.
  BCa         bias correction z0 = Phi^-1(#{theta*_b < theta} / B + #{theta*_b = theta} / (2B)); acceleration a from
              the leave-one-group-out jackknife, a = sum d^3 / (6 (sum d^2)^1.5), d = mean(theta_(-g)) - theta_(-g);
              interval = the empirical quantiles (numpy "linear") of theta* at Phi(z0 + (z0 + z_q) / (1 - a (z0 +
              z_q))), q = 0.025, 0.975. Replicates that are NaN (an empty class in a resample) are dropped and counted;
              if every replicate equals theta, or a quantile level is not finite, the interval is reported as
              undefined with the reason (never replaced by another method).
  rare        pedestrian_hit, fire_or_explosions, objects_falling: k of n with the exact two-sided 95% Clopper-Pearson
              interval (V38-A12 A12-1, V38-A13 A13-2); no point recall of them is compared (no bootstrap of them).
  across      Spearman correlation over the 15 ARS cells of accuracy and post-T* ECE, with its BCa interval (the
              same resample in every cell).
  claims      C1: SUPPORTED if the BCa interval of post-T* ECE(HIGH) - ECE(clean) lies above 0 (per condition).
              C2: the statement is made from the Spearman value and its interval (no threshold; printed).
              C3: per matched level v, SUPPORTED if the interval of ECE(cond v) - ECE(G at s_v) lies above 0, else
                  C3_NOT_SUPPORTED ("the comparison did not establish excess miscalibration over the matched
                  geometric control"; B5 L116 1a, ARS-06, prereg.json analysis.c3_not_supported); undefined
                  intervals and matching shortfalls are reported separately.
              C4: per cell, LC_s1 - LC0_s1 in accuracy and post-T* ECE, with intervals (stated, no threshold).
              8b: per baseline against LC_s1, paired differences of accuracy, macro-F1, post-T* ECE, the mean accuracy
                  drop over the 15 cells and the mean post-T* ECE over the 15 cells, each with its interval,
                  reported whatever its sign.
Run path (A1a part 2, task instruction ars_A1a2_task_instruction.md, sha256 5bb314b4...d19f; note 1 N1, N2, N5;
hostile review A1aR-2, -11, -16, -25): python -B rebuild/ars/analyze.py run --inputs <manifest> --inputs-sha256 <sha>
--sv-sha256 <sha of the g_match record> --out-dir <new folder> --mode paper|provisional (A1d). The manifest names, per model (LC_s1, LC_s2, LC0_s1,
LC0_s2, and the A1b baselines), the infer.py npz of val and of cal1a with their sha256, and the s_v record; every file
is checked by its sha256. For each arm (N1: arm p primary, arm d in a separate folder with the same rules) and model:
every map of spec section 7 fitted on cal1a (calibration.py, fitted_on "cal1a", the rare classes asserted absent;
MD-TS and PTS on the 16 cal1a domains v00 to v15; PTS five fits, N2), applied unchanged to every val cell (v00,
v01 to v15, the three frozen G cells and only those, the two spec section 9 ablation cells); per model, cell and stage
the spec section 8 metrics with BCa intervals on the nine-class clips (prereg.json analysis.metric_clip_set; the
resample drawn once over all val clips, Masked); per rare class k of n with Clopper-Pearson; RG-13: the argmax-change
count of every method, accuracy, macro-F1, false-alarm rate and per-class recall of VS-R and Dirichlet reported as
classifier rows, and the decision metrics of argmax-preserving stages not repeated (equal to raw); a non-converged
fit flags every row of it (A1aR-16); PTS rows are the mean over the five fits, pts_spread.csv their minimum and
maximum; claims C1 to C4, the ablations and 8b (A1b baselines) in claims.json; a vector PDF of ECE after T* against
accuracy without any threshold line (B5 L105 2a).
Self-test: python -B rebuild/ars/analyze.py --selftest (synthetic data with known answers for every claim rule, and
the run path end to end on synthetic bundles).
A1a part 3 (B5 L114 1a, 4a, 5a, 6a): every input npz must have been computed on a CUDA T4 behind a gate record (meta
device, gpu, gate_record_sha256; prereg.json device), else STOP; a model may give its three frozen val G cells in a
second npz "val_g" (inference phase 2, after g_match), merged into its val npz after checking the same clip order,
targets, checkpoint and prereg record and disjoint cells; claims.json carries the narrowed scope (prereg.json
claims_scope, 6a) and the LC0 rule (prereg.json lc0, 7a). The readings of 4a and the arm-d rule of 5a are those of the
record (approved as written).
A1d (B5 L116 1a; second-eye review A1, sha256
c26bf669...f76): ARS-01, ARS-03: every input npz (val, val_g, cal1a) holds exactly the registered id sequence and
targets of its partition (common.verify_partition; the same routine as g_match.py), so the targets are equal across
models; ARS-04: run --mode paper needs the four LC runs and every registered baseline (prereg.json baselines.runs), and
--mode provisional labels every output PROVISIONAL and lists the missing runs; a model or baseline named and not given
is refused (no silent drop); ARS-05: every input npz is bound to its pinned gate record and to the registered checkpoint
or S5-17 selection record (common.verify_provenance; manifest keys "gate_record" per npz and "selection_record" per
LC0 model); ARS-06: the C3 wording above; ARS-07: the figure's interval bars are drawn from endpoint to endpoint.
A1d part 2 (B5 L117 1a to 5a; A1d hostile review A1dR-1 to A1dR-5): a name in "baselines" outside prereg.json
baselines.runs is refused; the provisional status names the missing runs (none, if every run is given) and no longer
says LC-only; the split lists are pinned (common.registered_partition); a malformed S5-17 SELECTED line is an ArsError;
the self-test runs paper mode end to end on one synthetic bundle per registered baseline.
C13 (B5 L159; task instruction F:/HWID12_work/ars_rebuild/N5L/ars_C13_task_instruction.md, sha256 beba0d95...cdb9):
load_npz_pinned accepts a non-T4 meta only when its manifest entry pins a platform record ("platform_record": {"path",
"sha256"}) that the meta's platform block names (platform_record.platform_of); run then calls
platform_record.verify_provenance, which is common.verify_provenance unchanged when no record is pinned and otherwise
requires the pinned T4 PASS gate record of the same checkpoint (common.py stays byte-unchanged: the registrations pin
it). No metric or analysis computation changes.
IMP-A4 (B5 L170 IMP-A3 P-1 (a), A15-3 (a) + s1; spec F:/HWID12_work/ars_rebuild/IMP/A4/IMP_A4_spec_draft1.md): the IMP
final model enters as IMP_E3 (the 3-seed ensemble) and IMP_s1 (its single member s1, reported beside it). Their
manifest entries, provenance and ensemble rule are in rebuild/ars/imp_model.py load_for_analysis (imported only when an
IMP name is given; IMP pins in rebuild/ars/imp_record.json, so prereg.json, common.py, infer.py, g_match.py and
platform_record.py stay byte-unchanged); IMP names are neither LC runs nor baselines, so --mode paper still needs the
four LC runs and every registered baseline. Every other line of run is applied to them unchanged.
IMP-A5 (B5 L171 Q-6 (a)): when an IMP name is analysed, every output header carries one more note line naming the
status of the IMP rows (imp_model.IMP_STATUS, the thesis final-model val reading); the analysis status line and every
row, fit and claim are unchanged.
"""
from __future__ import annotations

import argparse
import io
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.stats import beta as beta_dist
from scipy.stats import norm, rankdata

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
import ars_metrics as am  # noqa: E402  # pyright: ignore[reportMissingImports]
import platform_record as pr  # noqa: E402  # pyright: ignore[reportMissingImports]

B_DEFAULT = 10_000
RNG_SEED = 20261130
ALPHA = 0.05
N_BINS = 15
C3_NOT_SUPPORTED = ("NOT SUPPORTED: the comparison did not establish excess miscalibration over the matched geometric "
                    "control")                                  # B5 L116 1a (ARS-06); = prereg.json analysis
PROVISIONAL = "PROVISIONAL: not the paper analysis"           # B5 L117 3a (A1dR-1): the missing runs follow it
MODES = ("paper", "provisional")


class AnalysisError(Exception):
    pass


# ---------------------------------------------------------------- stage from probabilities
class StageP(am.Stage):
    """am.Stage built from probabilities (calibration maps other than a temperature); same fields and bins."""

    def __init__(self, probs, y, n_bins=N_BINS):  # noqa: D401  (am.Stage.__init__ is not called: it needs logits)
        self.T = float("nan")
        self.n_bins = n_bins
        self.p = np.asarray(probs, np.float64)
        self.K = self.p.shape[1]
        self.conf = self.p.max(1)
        self.pred = self.p.argmax(1)
        self.correct = (self.pred == y).astype(np.float64)
        self.bins = am.bin_index(self.conf, n_bins)
        self.nll = -np.log(np.clip(self.p[np.arange(len(y)), y], 1e-12, 1.0))
        onehot = np.eye(self.K)[y]
        self.brier = ((self.p - onehot) ** 2).sum(1)
        self.cw_key = (np.arange(self.K)[None, :] * n_bins + am.bin_index(self.p, n_bins))
        self.onehot = onehot
        _, inv = np.unique(self.conf, return_inverse=True)
        self.conf_rank = inv.astype(np.int64)


def macro_f1(pred, y, idx, labels):
    p, t = pred[idx], y[idx]
    f = []
    for c in labels:
        tp = float(((p == c) & (t == c)).sum())
        fp = float(((p == c) & (t != c)).sum())
        fn = float(((p != c) & (t == c)).sum())
        f.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f))


# ---------------------------------------------------------------- resampling
class Resample:
    """One cluster resample shared by every statistic: B draws of G groups with replacement."""

    def __init__(self, groups, B=B_DEFAULT, seed=RNG_SEED):
        groups = np.asarray(groups)
        self.names, self.code = np.unique(groups, return_inverse=True)
        self.G = len(self.names)
        self.members = [np.flatnonzero(self.code == g) for g in range(self.G)]
        self.B, self.seed = int(B), int(seed)
        self.draws = np.random.default_rng(self.seed).integers(0, self.G, size=(self.B, self.G))
        self.n = len(groups)

    def idx(self, b):
        return np.concatenate([self.members[g] for g in self.draws[b]])

    def jack_idx(self, g):
        return np.concatenate([self.members[h] for h in range(self.G) if h != g])

    def full(self):
        return np.arange(self.n)


def bca(stat, rs: Resample) -> dict:
    """stat(idx) -> float. Point value, BCa 95% interval, counts (module docstring)."""
    theta = float(stat(rs.full()))
    boot = np.array([stat(rs.idx(b)) for b in range(rs.B)], np.float64)
    jack = np.array([stat(rs.jack_idx(g)) for g in range(rs.G)], np.float64)
    return bca_from(theta, boot, jack)


def bca_from(theta, boot, jack) -> dict:
    out = {"point": theta, "lo": float("nan"), "hi": float("nan"), "B_used": 0, "B_nan": 0, "reason": ""}
    ok = np.isfinite(boot)
    out["B_nan"], out["B_used"] = int((~ok).sum()), int(ok.sum())
    bt = boot[ok]
    if not math.isfinite(theta) or len(bt) == 0:
        out["reason"] = "point value or every replicate undefined"
        return out
    if np.all(bt == theta):
        out["reason"] = "every replicate equals the point value"
        return out
    prop = (np.sum(bt < theta) + 0.5 * np.sum(bt == theta)) / len(bt)
    if not 0.0 < prop < 1.0:                       # review A1aR-15 (b): z0 infinite
        out["reason"] = f"point value outside the replicate range (share below {prop})"
        return out
    z0 = norm.ppf(prop)
    jk = jack[np.isfinite(jack)]
    if len(jk) < 2:                                # review A1aR-15 (a)
        out["reason"] = "jackknife undefined (fewer than 2 finite leave-one-group-out values)"
        return out
    d = jk.mean() - jk
    den = 6.0 * (np.sum(d ** 2) ** 1.5)
    a = float(np.sum(d ** 3) / den) if den > 0 else 0.0
    levels = []
    for q in (ALPHA / 2, 1 - ALPHA / 2):
        zq = norm.ppf(q)
        levels.append(norm.cdf(z0 + (z0 + zq) / (1 - a * (z0 + zq))))
    if not all(np.isfinite(levels)):
        out["reason"] = f"BCa level not finite (z0 {z0}, a {a})"
        return out
    lo, hi = np.quantile(bt, levels)
    out.update(lo=float(lo), hi=float(hi), z0=float(z0), a=a, levels=[float(v) for v in levels])
    return out


def clopper_pearson(k: int, n: int, alpha=ALPHA) -> dict:
    lo = 0.0 if k == 0 else float(beta_dist.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta_dist.ppf(1 - alpha / 2, k + 1, n - k))
    return {"k": int(k), "n": int(n), "lo": lo, "hi": hi}


def spearman(a, b) -> float:
    ra, rb = rankdata(a), rankdata(b)
    if np.std(ra) == 0 or np.std(rb) == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


# ---------------------------------------------------------------- claim rules (spec section 10)
def above_zero(iv: dict) -> bool:
    return math.isfinite(iv["lo"]) and iv["lo"] > 0


def claim_c1(ece_high: StageP, ece_clean: StageP, rs: Resample) -> dict:
    iv = bca(lambda i: am.ece(ece_high, i) - am.ece(ece_clean, i), rs)
    return {"rule": "C1", "interval": iv, "verdict": "SUPPORTED" if above_zero(iv) else "NOT SUPPORTED"}


def claim_c2(cells_post: list, rs: Resample) -> dict:
    def stat(i):
        return spearman([float(s.correct[i].mean()) for s in cells_post], [am.ece(s, i) for s in cells_post])
    iv = bca(stat, rs)
    return {"rule": "C2", "interval": iv, "verdict": "STATED FROM THE VALUE AND ITS INTERVAL"}


def claim_c3(cond_v: StageP, geo_v: StageP, rs: Resample) -> dict:
    iv = bca(lambda i: am.ece(cond_v, i) - am.ece(geo_v, i), rs)
    return {"rule": "C3", "interval": iv, "verdict": "SUPPORTED" if above_zero(iv) else C3_NOT_SUPPORTED}


def claim_c4(lc: StageP, lc0: StageP, rs: Resample) -> dict:
    return {"rule": "C4",
            "accuracy": bca(lambda i: float(lc.correct[i].mean() - lc0.correct[i].mean()), rs),
            "ece_post_tstar": bca(lambda i: am.ece(lc, i) - am.ece(lc0, i), rs),
            "verdict": "STATED WITH INTERVALS"}


def comparison_8b(base: dict, lc: dict, y, labels9, rs: Resample, mask=None) -> dict:
    """base, lc: {"clean": StageP (post-T*), "cells": [15 StageP post-T*]}; paired differences baseline - LC_s1, on
    the clips where mask is True (all clips if None; the run path passes the nine-class mask)."""
    def _b(stat, rs_):
        if mask is None:
            return bca(stat, rs_)
        m = np.asarray(mask, bool)
        return bca(lambda i: stat(i[m[i]]), rs_)
    def acc(s, i):
        return float(s.correct[i].mean())

    def mean_drop(m, i):
        c = acc(m["clean"], i)
        return float(np.mean([c - acc(s, i) for s in m["cells"]]))

    def mean_ece(m, i):
        return float(np.mean([am.ece(s, i) for s in m["cells"]]))
    out = {
        "accuracy": _b(lambda i: acc(base["clean"], i) - acc(lc["clean"], i), rs),
        "macro_f1_9": _b(lambda i: macro_f1(base["clean"].pred, y, i, labels9) - macro_f1(lc["clean"].pred, y, i,
                                                                                            labels9), rs),
        "ece_post_tstar": _b(lambda i: am.ece(base["clean"], i) - am.ece(lc["clean"], i), rs),
        "mean_accuracy_drop_15": _b(lambda i: mean_drop(base, i) - mean_drop(lc, i), rs),
        "mean_ece_post_tstar_15": _b(lambda i: mean_ece(base, i) - mean_ece(lc, i), rs)}
    return {"rule": "8b", "differences_baseline_minus_LC_s1": out, "verdict": "REPORTED AS MEASURED"}


# ---------------------------------------------------------------- self-test (synthetic, known answers)
def _synthetic(n_groups=120, per=3, K=12, acc=0.8, conf=0.8, seed=0, y=None):
    """Clips with accuracy ~acc and confidence ~conf: ECE ~ |conf - acc|. Pass y to share the labels."""
    rng = np.random.default_rng(seed)
    n = n_groups * per
    y = rng.integers(0, K, n) if y is None else y
    groups = np.repeat([f"G{g:04d}" for g in range(n_groups)], per)
    correct = rng.random(n) < acc
    pred = np.where(correct, y, (y + 1 + rng.integers(0, K - 1, n)) % K)
    p = np.full((n, K), (1 - conf) / (K - 1))
    p[np.arange(n), pred] = conf
    return y, groups, p


def selftest(B=2000) -> int:
    res = []

    def check(name, ok, detail=""):
        res.append(bool(ok))
        print(("PASS " if ok else "FAIL ") + name + (f" ({detail})" if detail else ""))
    # Clopper-Pearson against scipy's exact binomial interval
    from scipy.stats import binomtest
    ok = True
    for k, n in ((0, 5), (5, 5), (1, 4), (3, 11), (0, 1)):
        ci = binomtest(k, n).proportion_ci(confidence_level=0.95, method="exact")
        cp = clopper_pearson(k, n)
        ok &= abs(cp["lo"] - ci.low) < 1e-12 and abs(cp["hi"] - ci.high) < 1e-12
    check("Clopper-Pearson = scipy exact (5 cases)", ok)
    # BCa: interval of a mean covers the truth and is near the normal interval
    rng = np.random.default_rng(3)
    x = rng.normal(2.0, 1.0, 400)
    rs = Resample([f"g{i}" for i in range(400)], B=B, seed=RNG_SEED)
    iv = bca(lambda i: float(x[i].mean()), rs)
    se = x.std(ddof=1) / math.sqrt(len(x))
    check("BCa of a mean ~ normal interval", abs(iv["lo"] - (x.mean() - 1.96 * se)) < 0.25 * se
          and abs(iv["hi"] - (x.mean() + 1.96 * se)) < 0.25 * se, f"[{iv['lo']:.4f}, {iv['hi']:.4f}]")
    # C1 known answers: overconfident HIGH cell vs calibrated clean -> SUPPORTED; identical cells -> NOT SUPPORTED
    y, g, p_clean = _synthetic(acc=0.8, conf=0.8, seed=1)
    _, _, p_high = _synthetic(acc=0.5, conf=0.9, seed=2, y=y)
    rsg = Resample(g, B=B, seed=RNG_SEED)
    s_clean, s_high = StageP(p_clean, y), StageP(p_high, y)
    check("C1 SUPPORTED on an overconfident HIGH cell", claim_c1(s_high, s_clean, rsg)["verdict"] == "SUPPORTED")
    check("C1 NOT SUPPORTED on identical cells", claim_c1(s_clean, s_clean, rsg)["verdict"] == "NOT SUPPORTED")
    # null test with noise (review A1aR-14 c): two independent draws of the same calibration, finite interval
    _, _, p_null = _synthetic(acc=0.8, conf=0.8, seed=5, y=y)
    c1n = claim_c1(StageP(p_null, y), s_clean, rsg)
    check("C1 NOT SUPPORTED on a noise null pair, interval finite", c1n["verdict"] == "NOT SUPPORTED"
          and math.isfinite(c1n["interval"]["lo"]) and math.isfinite(c1n["interval"]["hi"]),
          f"[{c1n['interval']['lo']:.4f}, {c1n['interval']['hi']:.4f}]")
    # C3: same miscalibration in cond and G -> NOT SUPPORTED; cond worse -> SUPPORTED
    check("C3 SUPPORTED when cond ECE > G ECE", claim_c3(s_high, s_clean, rsg)["verdict"] == "SUPPORTED")
    check("C3 NOT SUPPORTED when equal, with the wording of B5 L116 1a (ARS-06)",
          claim_c3(s_high, s_high, rsg)["verdict"] == C3_NOT_SUPPORTED)
    # C2: accuracy falls and ECE rises over cells -> Spearman -1 with interval below 0
    cells = [StageP(_synthetic(acc=a, conf=0.9, seed=10 + j, y=y)[2], y) for j, a in enumerate(np.linspace(0.85, 0.4, 15))]
    c2 = claim_c2(cells, rsg)
    check("C2 Spearman = -1 on a monotone design", abs(c2["interval"]["point"] + 1) < 1e-12 and c2["interval"]["hi"] < 0,
          f"{c2['interval']['point']:.3f} [{c2['interval']['lo']:.3f}, {c2['interval']['hi']:.3f}]")
    # C4: LC better than LC0 by 0.3 accuracy -> interval of the difference around 0.3
    _, _, p_lc0 = _synthetic(acc=0.5, conf=0.8, seed=4, y=y)
    c4 = claim_c4(s_clean, StageP(p_lc0, y), rsg)
    check("C4 accuracy difference ~ +0.3 with interval above 0", above_zero(c4["accuracy"])
          and abs(c4["accuracy"]["point"] - 0.3) < 0.1, f"{c4['accuracy']['point']:.3f}")
    # 8b: baseline identical to LC -> every difference 0, interval undefined (all replicates 0), reported
    m = {"clean": s_clean, "cells": cells}
    c8 = comparison_8b(m, m, y, list(range(12)), rsg)
    d = c8["differences_baseline_minus_LC_s1"]
    check("8b identical models -> differences 0", all(v["point"] == 0 for v in d.values()))
    # StageP equals am.Stage on temperature-scaled logits
    z = np.random.default_rng(9).normal(0, 2, (300, 12))
    yy = np.random.default_rng(9).integers(0, 12, 300)
    a_st, b_st = am.Stage(z, yy, 1.7), StageP(am.softmax(z / 1.7), yy)
    i = np.arange(300)
    check("StageP = am.Stage (ECE, NLL, AURC)", abs(am.ece(a_st, i) - am.ece(b_st, i)) < 1e-12
          and abs(a_st.nll.mean() - b_st.nll.mean()) < 1e-12
          and am.aurc_from_rank(a_st, i) == am.aurc_from_rank(b_st, i))
    m9 = np.ones(len(y), bool)
    m9[:30] = False
    c8m = comparison_8b(m, {"clean": StageP(p_lc0, y), "cells": cells}, y, list(range(12)), rsg, m9)
    check("8b with a mask: accuracy difference ~ +0.3 with an interval above 0 (known gap)",
          above_zero(c8m["differences_baseline_minus_LC_s1"]["accuracy"]))
    for item in selftest_run(B=max(100, B // 20)):
        check(*item)
    print(f"{sum(res)}/{len(res)} passed")
    return 0 if all(res) else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("command", nargs="?", choices=("run",))
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--B", type=int, default=2000, help="replicates for the self-test only (the analysis uses 10,000)")
    ap.add_argument("--inputs")
    ap.add_argument("--inputs-sha256")
    ap.add_argument("--sv-sha256")
    ap.add_argument("--out-dir")
    ap.add_argument("--mode", choices=MODES, help="paper (every registered baseline needed) or provisional (ARS-04)")
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest(a.B)
    if a.command == "run" and a.inputs and a.inputs_sha256 and a.sv_sha256 and a.out_dir and a.mode:
        return run(Path(a.inputs), a.inputs_sha256, Path(a.out_dir), a.sv_sha256, mode=a.mode)
    ap.error("run --inputs --inputs-sha256 --sv-sha256 --out-dir --mode paper|provisional, or --selftest")
    return 2


# ======================================================================== A1a part 2: run path (A1aR-2 b to d)
# Inputs manifest (JSON, --inputs, sha256 given by --inputs-sha256): {"models": {name: {"val": {"path", "sha256"},
# "cal1a": {"path", "sha256"}}}, "s_v": {"path", "sha256"}, "baselines": [names of 8b baselines, A1b]}. Every file is
# checked by its sha256 before it is read. The val G cells read are exactly the three of the s_v record (spec L31;
# A1aR-2 e): no other val G cell is opened.
STAGES = ("raw", "tstar", "vs_restricted", "dirichlet_odir", "md_ts", "pts")
INTERVAL_METRICS = ("accuracy", "macro_f1_9", "conf", "ece", "adaptive_ece", "classwise_ece", "nll", "brier",
                    "false_alarm_rate", "aurc")
DECISION_METRICS = ("accuracy", "macro_f1_9", "false_alarm_rate")
ARS_CELLS = tuple(f"v{v:02d}" for v in range(1, 16))
COND_OF = {1: ("fog", "LOW"), 2: ("fog", "MEDIUM"), 3: ("fog", "HIGH"), 4: ("rain", "LOW"), 5: ("rain", "MEDIUM"),
           6: ("rain", "HIGH"), 7: ("low_light", "LOW"), 8: ("low_light", "MEDIUM"), 9: ("low_light", "HIGH"),
           10: ("motion_blur", "LOW"), 11: ("motion_blur", "MEDIUM"), 12: ("motion_blur", "HIGH"),
           13: ("camera_shake", "LOW"), 14: ("camera_shake", "MEDIUM"), 15: ("camera_shake", "HIGH")}
CODE_RELS_A = ("rebuild/ars/analyze.py", "rebuild/ars/ars_metrics.py", "rebuild/ars/ars_figures.py",
               "rebuild/ars/calibration.py", "rebuild/ars/g_match.py", "rebuild/ars/platform_record.py",
               "rebuild/ars/imp_model.py", "rebuild/ars/imp_record.json")                    # IMP-A4
IMP_NAMES = ("IMP_s1", "IMP_E3")          # = imp_model.ANALYSED (asserted in tests/test_ars_imp.py); IMP-A4


def check_versions() -> None:
    """COND_OF equals make_synthetic.VERSIONS (asserted, not assumed)."""
    repo = _HERE.parents[1]
    for p in (repo / "rebuild" / "synth", repo):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    import make_synthetic as ms  # noqa: E402  # pyright: ignore[reportMissingImports]
    got = {int(v["version"]): (v["condition"], v["severity"]) for v in ms.VERSIONS if v["version"]}
    if got != COND_OF:
        raise AnalysisError(f"make_synthetic.VERSIONS {got} != COND_OF")


class Masked(Resample):
    """Resample with cached replicate index arrays and masks (A1aR-25): the draws are made once over all clips of the
    partition; a statistic on a clip subset uses idx[mask[idx]] of the same draws."""

    def __init__(self, groups, B=B_DEFAULT, seed=RNG_SEED):
        super().__init__(groups, B, seed)
        self._boot = [Resample.idx(self, b) for b in range(self.B)]
        self._jack = [Resample.jack_idx(self, g) for g in range(self.G)]

    def idx(self, b):
        return self._boot[b]

    def jack_idx(self, g):
        return self._jack[g]


def bca_on(stat, rs: Resample, mask: np.ndarray) -> dict:
    """BCa of stat restricted to the clips where mask is True, on the shared draws."""
    return bca(lambda i: stat(i[mask[i]]), rs)


def load_npz_pinned(entry: dict) -> dict:
    import common as cm  # noqa: E402  # pyright: ignore[reportMissingImports]
    p = cm.refuse_path(entry["path"])
    cm.check_pin(p, entry["sha256"], "input")
    with np.load(p, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    d["meta"] = json.loads(str(d.pop("meta_json")))
    m = d["meta"]
    if not str(m.get("device", "")).startswith("cuda") or "T4" not in str(m.get("gpu", "")) \
            or not m.get("gate_record_sha256"):                                          # B5 L114 1a
        plat_ok = False                                          # C13 (B5 L159): only with the pinned platform record
        if m.get("gate_record_sha256") and (entry.get("platform_record") is not None or "platform" in m):
            try:
                plat_ok = pr.platform_of(entry, m, str(m.get("model")), None) is not None
            except cm.ArsError as exc:
                raise AnalysisError(f"{p}: {exc}") from None
        if not plat_ok:
            raise AnalysisError(f"{p}: meta device {m.get('device')!r} gpu {m.get('gpu')!r}, gate record "
                                f"{m.get('gate_record_sha256')!r}: not computed on the T4 behind a gate record")
    return d


def merge_val_g(val: dict, val_g: dict) -> dict:
    """The phase-2 npz of the three frozen val G cells merged into the phase-1 val npz (B5 L114 1a)."""
    mv, mg = val["meta"], val_g["meta"]
    for k in ("model", "partition", "checkpoint_sha256", "prereg_sha256", "store_npz"):     # store: A1a3R-4
        if mv.get(k) != mg.get(k):
            raise AnalysisError(f"val and val_g differ in meta {k}: {mv.get(k)!r} != {mg.get(k)!r}")
    for k in ("clip_id", "target"):
        if not np.array_equal(val[k], val_g[k]):
            raise AnalysisError(f"val and val_g differ in {k}")
    extra = [k for k in val_g if k not in ("clip_id", "target", "meta")]
    if any(k[:1] != "g" for k in extra) or set(extra) & set(val):
        raise AnalysisError("val_g holds a non-G member or a member of the val npz")
    if any(k[:1] == "g" and k[1:3].isdigit() for k in val):
        raise AnalysisError("the val npz already holds G cells; give them in one file only")
    out = {**val, **{k: val_g[k] for k in extra}}
    out["meta"] = {**mv, "sv_sha256": mg.get("sv_sha256"), "val_g_gate_record_sha256": mg.get("gate_record_sha256")}
    return out


def groups_of(ids, repo: Path, rel: str, sha256: str | None = None) -> np.ndarray:
    """The group of each id from the groups file (A1a2R-13: its sha256 pinned by prereg.json pins.groups)."""
    import csv as _csv
    if sha256 is not None:
        import common as cm  # noqa: E402  # pyright: ignore[reportMissingImports]
        cm.check_pin(Path(repo) / rel, sha256, "groups file")
    want = set(ids)
    g = {}
    with open(repo / rel, newline="", encoding="utf-8") as f:
        for r in _csv.DictReader(f):
            if r["id"] in want:
                g[r["id"]] = r["group"]
    missing = [i for i in ids if i not in g]
    if missing:
        raise AnalysisError(f"{rel}: no group for {missing[:5]}")
    return np.array([g[i] for i in ids])


def fit_maps(cal: dict, arm: str, groups_cal, pre: dict) -> dict:
    """Every calibration map of spec section 7 for one model and arm, fitted on cal1a (fitted_on 'cal1a')."""
    import calibration as calm  # noqa: E402  # pyright: ignore[reportMissingImports]
    import common as cm  # noqa: E402  # pyright: ignore[reportMissingImports]
    rare = [cm.CLASS_NAMES.index(c) for c in cm.RARE]
    bounds = tuple(pre["tstar"]["T_bounds"])
    z0, y = cal[f"v00_logits_{arm}"].astype(np.float64), cal["target"]
    ts = calm.TStar(z0, y, bounds, "cal1a", expect_absent=rare)
    vs = calm.VectorScaling(z0, y, ts.T, "cal1a", expect_absent=rare)
    dr = calm.Dirichlet(z0, y, groups_cal, ts.T, "cal1a", expect_absent=rare)
    dom = [c for c in ["v00"] + list(ARS_CELLS)]
    zz = np.vstack([cal[f"{c}_logits_{arm}"] for c in dom]).astype(np.float64)
    yy = np.concatenate([y] * len(dom))
    ee = np.vstack([cal[f"{c}_emb_{arm}"] for c in dom]).astype(np.float64)
    dd = np.concatenate([[c] * len(y) for c in dom])
    md = calm.MultiDomainTS(zz, yy, ee, dd, ts.T, bounds, "cal1a")
    pts = calm.PTSFive(zz, yy, pre["pts"]["weight_decay"], pre["pts"]["seeds"], "cal1a", **PTS_KW)
    return {"raw": calm.Raw(), "tstar": ts, "vs_restricted": vs, "dirichlet_odir": dr, "md_ts": md, "pts": pts}


PTS_KW: dict = {}                       # empty in the analysis (spec settings); the self-test shortens the fits


def stages_for(maps: dict, z: np.ndarray, emb: np.ndarray, y: np.ndarray) -> tuple[dict, dict]:
    """StageP per stage (PTS: a list of five) and the per-stage extras (argmax changes, MD-TS non-positive count)."""
    import calibration as calm  # noqa: E402  # pyright: ignore[reportMissingImports]
    z = z.astype(np.float64)
    out, extra = {}, {}
    for name in ("raw", "tstar", "vs_restricted", "dirichlet_odir"):
        p = maps[name].probs(z)
        out[name] = StageP(p, y)
        extra[name] = {"argmax_changes": calm.argmax_changes(z, p)}
    p, n_bad = maps["md_ts"].probs_count(z, emb.astype(np.float64))
    out["md_ts"] = StageP(p, y)
    extra["md_ts"] = {"argmax_changes": calm.argmax_changes(z, p), "nonpositive_T_replaced": n_bad}
    pe = maps["pts"].probs_each(z)
    out["pts"] = [StageP(q, y) for q in pe]
    extra["pts"] = {"argmax_changes": [calm.argmax_changes(z, q) for q in pe]}
    return out, extra


def metric(st, name: str, idx: np.ndarray, y, labels9, neg) -> float:
    if isinstance(st, list):                                   # PTS: mean over the five fits (N2)
        return float(np.mean([metric(s, name, idx, y, labels9, neg) for s in st]))
    if len(idx) == 0:
        return float("nan")
    if name == "accuracy":
        return float(st.correct[idx].mean())
    if name == "macro_f1_9":
        return macro_f1(st.pred, y, idx, labels9)
    if name == "conf":
        return float(st.conf[idx].mean())
    if name == "ece":
        return am.ece(st, idx)
    if name == "adaptive_ece":
        return am.adaptive_ece(st, idx, st.n_bins)
    if name == "classwise_ece":
        return am.classwise_ece(st, idx)
    if name == "nll":
        return float(st.nll[idx].mean())
    if name == "brier":
        return float(st.brier[idx].mean())
    if name == "false_alarm_rate":
        t = y[idx]
        m = t == neg
        return float((st.pred[idx][m] != neg).mean()) if m.any() else float("nan")
    if name == "aurc":
        return am.aurc_from_rank(st, idx)[0]
    raise AnalysisError(f"metric {name!r}")


def run_arm(models: dict, arm: str, sv: dict, pre: dict, rs: Masked, groups_cal: dict, flags: list,
            maps_of: dict) -> dict:
    """Every number of one arm. N1 (literal, prereg.json arms.arm_d_reading; A1a2R-4): the maps are fitted on the
    primary arm p (maps_of[model], fitted once) and applied unchanged to this arm's val logits. Rows: metrics with
    BCa intervals, per-class recall (raw, VS-R, Dirichlet), rare classes (Clopper-Pearson), confusion counts and
    reliability bins with counts (A1a2R-8), argmax changes with the RG-13 assertion (A1a2R-12), paired BCa
    differences of every argmax-preserving method minus T* (A1a2R-8)."""
    import common as cm  # noqa: E402  # pyright: ignore[reportMissingImports]
    rare = [cm.CLASS_NAMES.index(c) for c in cm.RARE]
    neg = cm.CLASS_NAMES.index(cm.NEGATIVE)
    labels9 = [k for k in range(12) if k not in rare]
    preserving = set(pre["rg13"]["argmax_preserving"])
    out: dict = {"arm": arm, "rows": [], "rare": [], "argmax": [], "pts_spread": [], "confusion": [],
                 "reliability": [], "diffs": [], "claims": {}}
    st_all: dict = {}
    g_cells = [sv["frozen_g_cells"][v] for v in ("LOW", "MEDIUM", "HIGH")]
    for name, d in models.items():
        val = d["val"]
        y = val["target"]
        mask9 = ~np.isin(y, rare)
        full9 = np.flatnonzero(mask9)
        allc = np.arange(len(y))
        maps = maps_of[name]
        cells = ["v00"] + list(ARS_CELLS) + list(dict.fromkeys(g_cells)) + \
            [c for c in ("abl_shuffle", "abl_rep8") if f"{c}_logits_{arm}" in val]
        for cell in cells:
            stg, extra = stages_for(maps, val[f"{cell}_logits_{arm}"], val[f"{cell}_emb_{arm}"], y)
            st_all[(name, cell)] = stg
            for stage in STAGES:
                st = stg[stage]
                nc = stage in ("vs_restricted", "dirichlet_odir") and maps[stage].fit_info.get("converged") is False
                ch = extra[stage]["argmax_changes"]
                if stage in preserving and any(int(c) != 0 for c in (ch if isinstance(ch, list) else [ch])):
                    raise AnalysisError(f"{name} {cell} {stage}: argmax changes {ch} for an argmax-preserving "
                                        "method (RG-13, A1a2R-12)")
                out["argmax"].append({"model": name, "cell": cell, "stage": stage, "argmax_preserving":
                                      stage in preserving, **extra[stage]})
                for mname in INTERVAL_METRICS:
                    if mname in DECISION_METRICS and stage in preserving and stage != "raw":
                        continue                                   # identical to raw: asserted above (RG-13)
                    iv = bca_on(lambda i, st=st, mname=mname: metric(st, mname, i, y, labels9, neg), rs, mask9)
                    out["rows"].append({"model": name, "cell": cell, "stage": stage, "metric": mname, **iv,
                                        "clip_set": "nine classes", "not_converged": nc,
                                        "argmax_preserving": stage in preserving})
                for k, s_ in enumerate(st if isinstance(st, list) else [st]):
                    cnt, mc, ac = am.reliability_bins(s_, full9)
                    for b in range(len(cnt)):
                        out["reliability"].append({"model": name, "cell": cell, "stage": stage, "fit": k, "bin": b,
                                                   "count": int(cnt[b]), "mean_conf": float(mc[b]),
                                                   "accuracy": float(ac[b])})
                if stage == "pts":
                    for mname in INTERVAL_METRICS:
                        v5 = [metric(s, mname, full9, y, labels9, neg) for s in st]
                        out["pts_spread"].append({"model": name, "cell": cell, "metric": mname, "mean": float(
                            np.mean(v5)), "min": float(np.min(v5)), "max": float(np.max(v5)), "fits": v5})
                if stage in ("raw", "vs_restricted", "dirichlet_odir"):
                    s0 = st
                    out["confusion"].append({"model": name, "cell": cell, "stage": stage, "clip_set": "all val clips",
                                             "counts": am.confusion(s0.pred, y, allc, 12).tolist()})
                    for c in rare:
                        m = y == c
                        k = int((s0.pred[m] == c).sum())
                        out["rare"].append({"model": name, "cell": cell, "stage": stage, "class": cm.CLASS_NAMES[c],
                                            **clopper_pearson(k, int(m.sum()))})
                    for c in labels9:
                        m = (y == c) & mask9
                        out["rows"].append({"model": name, "cell": cell, "stage": stage,
                                            "metric": f"recall_{cm.CLASS_NAMES[c]}", "point": float(
                                                (s0.pred[m] == c).mean()) if m.any() else float("nan"),
                                            "lo": float("nan"), "hi": float("nan"), "B_used": 0, "B_nan": 0,
                                            "reason": "point only (per-class recall)", "clip_set": "nine classes",
                                            "not_converged": nc, "argmax_preserving": stage in preserving})
            for stage in sorted(preserving - {"tstar"}):                    # paired method differences (RG-11)
                for mname in DIFF_METRICS:
                    a_, b_ = stg[stage], stg["tstar"]
                    iv = bca_on(lambda i, a_=a_, b_=b_, mname=mname: metric(a_, mname, i, y, labels9, neg)
                                - metric(b_, mname, i, y, labels9, neg), rs, mask9)
                    out["diffs"].append({"model": name, "cell": cell, "difference": f"{stage} - tstar",
                                         "metric": mname, **iv})
    out["_stages"] = st_all
    return out


DIFF_METRICS = ("ece", "adaptive_ece", "classwise_ece", "nll", "brier")


def c3_extras(iv: dict, sv: dict, lev: str) -> dict:
    """ARS-06: whether the interval is defined (with its reason if not) and the matching of level lev in the s_v
    record, reported next to the verdict and never folded into it."""
    lv = sv["levels"][lev]
    defined = math.isfinite(iv["lo"]) and math.isfinite(iv["hi"])
    return {"interval_defined": defined, "interval_undefined_reason": None if defined else iv.get("reason", ""),
            "matching": {"level": lev, "s_v": sv["frozen_strengths"][lev], "reached_within_tol":
                         lv["reached_within_tol"], "shortfall": lv["shortfall"]}}


def c3_lists(c3: dict) -> dict:
    """The two separate lists of ARS-06: C3 comparisons with an undefined interval, and levels whose s_v did not reach
    its target within 0.02 (the s_v record's shortfall)."""
    short = {}
    for e in c3.values():
        m = e["matching"]
        if not m["reached_within_tol"]:
            short[m["level"]] = {"s_v": m["s_v"], "shortfall": m["shortfall"]}
    return {"C3_undefined_intervals": {k: e["interval_undefined_reason"] for k, e in c3.items()
                                       if not e["interval_defined"]},
            "C3_matching_shortfalls": short}


def interval_segments(x: float, yv: float, acc: dict, ece: dict) -> list:
    """ARS-07: the bars of one point, each drawn from the interval's lower to its upper endpoint (never clipped at the
    point, which a BCa interval need not contain): the accuracy interval at height yv, the ECE interval at x; a bar
    with an undefined endpoint is not drawn."""
    segs = []
    if math.isfinite(acc["lo"]) and math.isfinite(acc["hi"]):
        segs.append(((acc["lo"], yv), (acc["hi"], yv)))
    if math.isfinite(ece["lo"]) and math.isfinite(ece["hi"]):
        segs.append(((x, ece["lo"]), (x, ece["hi"])))
    return segs


def claims(st_all, models, sv, rs, pre, labels9, neg) -> dict:
    import common as cm  # noqa: E402  # pyright: ignore[reportMissingImports]
    rare = [cm.CLASS_NAMES.index(c) for c in cm.RARE]
    y = models["LC_s1"]["val"]["target"]
    mask9 = ~np.isin(y, rare)
    post = "tstar"

    def ece_d(a, b):
        return bca_on(lambda i: am.ece(a, i) - am.ece(b, i), rs, mask9)
    c = {"C1": {}, "C3": {}, "C4": {}}
    s1 = lambda cell: st_all[("LC_s1", cell)][post]  # noqa: E731
    for cond in ("fog", "rain", "low_light", "motion_blur", "camera_shake"):
        v = [k for k, (cc, sev) in COND_OF.items() if cc == cond and sev == "HIGH"][0]
        iv = ece_d(s1(f"v{v:02d}"), s1("v00"))
        c["C1"][cond] = {"rule": "C1", "cell": f"v{v:02d}", "interval": iv,
                         "verdict": "SUPPORTED" if above_zero(iv) else "NOT SUPPORTED"}
    cells_post = [s1(cell) for cell in ARS_CELLS]

    def sp(i):
        i = i[mask9[i]]
        return spearman([float(s.correct[i].mean()) for s in cells_post], [am.ece(s, i) for s in cells_post])
    c["C2"] = {"rule": "C2", "interval": bca(sp, rs), "verdict": "STATED FROM THE VALUE AND ITS INTERVAL"}
    for lev in ("LOW", "MEDIUM", "HIGH"):
        gc = sv["frozen_g_cells"][lev]
        for cond in ("fog", "motion_blur"):
            v = [k for k, (cc, sev) in COND_OF.items() if cc == cond and sev == lev][0]
            iv = ece_d(s1(f"v{v:02d}"), s1(gc))
            c["C3"][f"{cond}_{lev}"] = {"rule": "C3", "cells": [f"v{v:02d}", gc], "interval": iv, "verdict":
                                        "SUPPORTED" if above_zero(iv) else C3_NOT_SUPPORTED, **c3_extras(iv, sv, lev)}
    c.update(c3_lists(c["C3"]))
    for a, b in (("LC_s1", "LC0_s1"), ("LC_s2", "LC0_s2")):
        if a not in models or b not in models:
            continue
        for cell in ["v00"] + list(ARS_CELLS):
            la, lb = st_all[(a, cell)][post], st_all[(b, cell)][post]
            c["C4"][f"{a}-{b}|{cell}"] = {
                "rule": "C4", "accuracy": bca_on(lambda i, la=la, lb=lb: float(la.correct[i].mean()
                                                                                - lb.correct[i].mean()), rs, mask9),
                "ece_post_tstar": ece_d(la, lb), "verdict": "STATED WITH INTERVALS"}
    c["ablations"] = {}
    for name in models:
        for cell in ("abl_shuffle", "abl_rep8"):
            if (name, cell) in st_all:
                a_, b_ = st_all[(name, cell)][post], st_all[(name, "v00")][post]
                c["ablations"][f"{name}|{cell}"] = {
                    "accuracy": bca_on(lambda i, s=a_: float(s.correct[i].mean()), rs, mask9),
                    "ece_post_tstar": bca_on(lambda i, s=a_: am.ece(s, i), rs, mask9),
                    "accuracy_minus_clean": bca_on(lambda i, s=a_, t=b_: float(s.correct[i].mean()
                                                                                 - t.correct[i].mean()), rs, mask9),
                    "ece_minus_clean": ece_d(a_, b_)}
    c["8b"] = {}
    for base in pre.get("_baselines", []):
        m_b = {"clean": st_all[(base, "v00")][post], "cells": [st_all[(base, x)][post] for x in ARS_CELLS]}
        m_l = {"clean": st_all[("LC_s1", "v00")][post], "cells": [st_all[("LC_s1", x)][post] for x in ARS_CELLS]}
        c["8b"][base] = comparison_8b(m_b, m_l, y, labels9, rs, mask9)
    return c


def fig_ece_acc(rows, cells, path, status, model="LC_s1"):
    """ECE after T* against accuracy per cell (no threshold line: B5 L105 2a), vector PDF, Okabe-Ito colours."""
    import ars_figures as af  # noqa: E402  # pyright: ignore[reportMissingImports]
    import matplotlib.pyplot as plt  # noqa: E402
    get = {(r["cell"], r["stage"], r["metric"]): r for r in rows if r["model"] == model}
    conds = ["fog", "rain", "low_light", "motion_blur", "camera_shake"]
    col = af.cond_colours(conds)
    fig, ax = plt.subplots(figsize=(5.2, 3.9))
    for cell in cells:
        acc, ece = get[(cell, "raw", "accuracy")], get[(cell, "tstar", "ece")]
        if cell.startswith("v") and cell != "v00":
            cond, sev = COND_OF[int(cell[1:])]
            c, mk = col[cond], af.SEV_MARK[sev]
        else:
            c, mk = "#000000", ("*" if cell == "v00" else "D")
        x, yv = acc["point"], ece["point"]
        for (x0, y0), (x1, y1) in interval_segments(x, yv, acc, ece):       # ARS-07: endpoint to endpoint
            ax.plot([x0, x1], [y0, y1], color=c, lw=0.5, solid_capstyle="butt")
        ax.plot([x], [yv], marker=mk, color=c, ms=5, ls="none")
    ax.set_xlabel("Accuracy (argmax), nine classes")
    ax.set_ylabel("ECE after T* (15 equal-width bins)")
    ax.set_ylim(bottom=0)
    ax.set_title(f"{model}: ECE after T* against accuracy per cell; bars: BCa 95 % cluster-bootstrap CI")
    af.save(fig, path, "ECE vs accuracy", status, "SPEC-ARS-R1")


def check_models(inp: dict, pre: dict, mode: str) -> tuple[list, list, str]:
    """ARS-04: (baselines named for 8b, registered baselines missing, status line). Refused: an unknown mode, a model
    outside the record, a name in "baselines" that is not in prereg.json baselines.runs (B5 L117 1a, A1dR-2), a named
    baseline that is not given, a given baseline that is not named, and in paper mode any missing LC run or registered
    baseline. Provisional mode: every output carries PROVISIONAL and the missing runs ("none" if every run is given;
    B5 L117 3a, A1dR-1)."""
    if mode not in MODES:
        raise AnalysisError(f"--mode {mode!r} is not one of {MODES}")
    lc = ("LC_s1", "LC_s2", "LC0_s1", "LC0_s2")
    reg = list(pre["baselines"]["runs"])
    given = list(inp["models"])
    named = list(inp.get("baselines", []))
    if not set(lc) <= set(given):
        raise AnalysisError(f"inputs name {sorted(given)}; {sorted(lc)} are needed")
    out = [m for m in given if m not in lc and m not in reg and m not in IMP_NAMES]               # IMP-A4
    if out:
        raise AnalysisError(f"models {out} are not in the record (LC runs and prereg.json baselines.runs)")
    foreign = [b for b in named if b not in reg]                                              # A1dR-2
    if foreign:
        raise AnalysisError(f"baselines {foreign} are not in prereg.json baselines.runs {reg}")
    absent = [b for b in named if b not in given]
    unnamed = [m for m in given if m in reg and m not in named]
    if absent or unnamed or len(named) != len(set(named)):
        raise AnalysisError(f"baselines named and not given {absent}, given and not named {unnamed}, or named twice")
    missing = [b for b in reg if b not in named]
    if mode == "paper" and missing:
        raise AnalysisError(f"--mode paper needs every registered baseline; missing {missing} (ARS-04, B5 L111)")
    status = cm_status() if mode == "paper" else f"{PROVISIONAL}; missing runs {missing or 'none'}; {cm_status()}"
    return named, missing, status


def cm_status() -> str:
    import common as cm  # noqa: E402  # pyright: ignore[reportMissingImports]
    return cm.STATUS


def run(inputs_path: Path, inputs_sha: str, out_dir: Path, sv_sha: str, B: int | None = None,
        mode: str = "paper") -> int:
    import common as cm  # noqa: E402  # pyright: ignore[reportMissingImports]
    check_versions()
    pre = cm.load_prereg()
    if pre["analysis"].get("c3_not_supported") != C3_NOT_SUPPORTED:                        # ARS-06
        raise AnalysisError("prereg.json analysis.c3_not_supported differs from the code's C3 wording")
    cm.check_pin(inputs_path, inputs_sha, "inputs manifest")
    inp = json.loads(Path(inputs_path).read_text(encoding="utf-8"))
    out_dir = cm.refuse_path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise AnalysisError(f"{out_dir} is not empty (never overwritten)")
    if inp["s_v"]["sha256"] != sv_sha:
        raise AnalysisError("--sv-sha256 differs from the inputs manifest")
    cm.check_pin(inp["s_v"]["path"], sv_sha, "s_v record")
    sv = json.loads(Path(inp["s_v"]["path"]).read_text(encoding="utf-8"))
    if sv.get("arm") != pre["arms"]["primary"] or sv.get("prereg_sha256") != pre["_sha256"]:
        raise AnalysisError("the s_v record names another arm or another prereg record")
    named, missing, status = check_models(inp, pre, mode)                                    # ARS-04
    if (sv.get("input") or {}).get("sha256") != inp["models"]["LC_s1"]["cal1a"]["sha256"]:          # A1a3R-4
        raise AnalysisError("the s_v record was computed from another LC_s1 cal1a npz than the one analysed")
    lc_pins = {"LC_s1": pre["pins"]["checkpoint_LC_s1"]["sha256"], "LC_s2": pre["pins"]["checkpoint_LC_s2"]["sha256"]}
    g_keep = set(sv["frozen_g_cells"].values())
    gpin = pre["pins"]["groups"]
    models, ids0, groups_cal = {}, None, {}
    reg = {p: cm.registered_partition(cm.REPO, p, pre) for p in ("val", "cal1a")}            # ARS-01, ARS-03
    for name, e in inp["models"].items():
        if name in IMP_NAMES:                                       # IMP-A4: members checked, IMP_E3 formed there
            import imp_model as im  # noqa: E402  # pyright: ignore[reportMissingImports]
            d = im.load_for_analysis(name, e, pre, reg, load_npz_pinned)
        else:
            d = {"val": load_npz_pinned(e["val"]), "cal1a": load_npz_pinned(e["cal1a"])}
            sel = e.get("selection_record")
            for part in ("val", "cal1a"):       # registered ids and targets, gate record, checkpoint (ARS-01, -03, -05)
                cm.verify_partition(d[part], part, pre, f"{name} {part} {e[part]['path']}", registered=reg[part])
                pr.verify_provenance(name, d[part]["meta"], e[part], pre, sel)     # C13: common's without a record
            if "val_g" in e:                                                                # B5 L114 1a, phase 2
                vg = load_npz_pinned(e["val_g"])
                cm.verify_partition(vg, "val", pre, f"{name} val_g {e['val_g']['path']}", registered=reg["val"])
                pr.verify_provenance(name, vg["meta"], e["val_g"], pre, sel)
                d["val"] = merge_val_g(d["val"], vg)
        for part in ("val", "cal1a"):
            m = d[part]["meta"]
            if m.get("model") != name or m.get("partition") != part:
                raise AnalysisError(f"{e[part]['path']}: meta {m.get('model')}/{m.get('partition')} != {name}/{part}")
            if m.get("prereg_sha256") != pre["_sha256"]:                                     # A1a2R-17
                raise AnalysisError(f"{e[part]['path']}: written under another prereg record")
        ck = {d[p]["meta"].get("checkpoint_sha256") for p in ("val", "cal1a")}
        if len(ck) != 1 or (name in lc_pins and ck != {lc_pins[name]}) or (name not in lc_pins and ck &
                                                                           set(lc_pins.values())):
            raise AnalysisError(f"{name}: checkpoint sha256 {ck} differs between partitions or from the pins "
                                "(A1a2R-17)")
        gk = [k for k in d["val"] if k[:1] == "g" and k[1:3].isdigit()]
        if gk and d["val"]["meta"].get("sv_sha256") != sv_sha:                                # A1a2R-3
            raise AnalysisError(f"{name}: val G cells computed without this s_v record")
        for k in [k for k in gk if k[:3] not in g_keep]:                                     # never read
            del d["val"][k]
        need = ["v00", *ARS_CELLS, *sorted(g_keep)]                                          # A1a3R-8
        miss = [f"{c}_{w}_{a}" for c in need for w in ("logits", "emb") for a in ("p", "d")
                if f"{c}_{w}_{a}" not in d["val"]]
        if miss:
            raise AnalysisError(f"{name}: val npz lacks {miss[:4]} (every ARS cell and the frozen G cells are needed)")
        ids = list(d["val"]["clip_id"])
        if ids0 is None:
            ids0 = ids
        elif ids != ids0:
            raise AnalysisError(f"{name}: val clip order differs (A1aR-25)")
        groups_cal[name] = groups_of(list(d["cal1a"]["clip_id"]), cm.REPO, gpin["path"], gpin["sha256"])
        models[name] = d
    assert ids0 is not None
    rs = Masked(groups_of(ids0, cm.REPO, gpin["path"], gpin["sha256"]), B=B or pre["analysis"]["B"],
                seed=pre["analysis"]["rng_seed"])
    pre["_baselines"] = named                                   # ARS-04: every named baseline is given (check_models)
    flags: list = []
    p_arm, d_arm = pre["arms"]["primary"], pre["arms"]["secondary"]
    maps_of = {}
    for name, d in models.items():                      # N1: fitted once, on arm p, cal1a only
        maps_of[name] = fit_maps(d["cal1a"], p_arm, groups_cal[name], pre)
        for k in ("vs_restricted", "dirichlet_odir"):
            if maps_of[name][k].fit_info.get("converged") is False:
                flags.append(f"{name}: {k} fit did not converge (A1aR-16); every row of it is flagged")
        ncv = sum(maps_of[name]["dirichlet_odir"].fit_info.get("cv_nonconverged_folds", []))
        if ncv:
            flags.append(f"{name}: {ncv} Dirichlet CV fold fits did not converge (A1aR-16)")
    n2 = {"flagged_at_bound": {n: {"tstar": m["tstar"].fit_info["at_bound"], "md_ts_domains":
                                   m["md_ts"].fit_info["domains_at_bound"]} for n, m in maps_of.items()},
          "n_flagged_fits": sum(int(m["tstar"].fit_info["at_bound"] is not None) + m["md_ts"].fit_info[
              "n_domains_at_bound"] for m in maps_of.values()),
          "statements": [pre["pts"]["report"], pre["deterministic_fits"]["statement"], pre["tstar"]["at_bound"]]}
    res = {}
    for arm in (p_arm, d_arm):
        res[arm] = run_arm(models, arm, sv, pre, rs, groups_cal, flags, maps_of)
        if arm == p_arm:                                 # N1: claims C1 to C4 use arm p only
            labels9 = [k for k in range(12) if cm.CLASS_NAMES[k] not in cm.RARE]
            res[arm]["claims"] = claims(res[arm]["_stages"], models, sv, rs, pre, labels9,
                                        cm.CLASS_NAMES.index(cm.NEGATIVE))
        else:
            res[arm]["claims"] = {"note": "N1: arm d is reported in tables only; the claims C1 to C4 use arm p"}
    imp_in = [n for n in IMP_NAMES if n in inp["models"]]
    imp_note: tuple = ()
    if imp_in:                                                                  # IMP-A5: B5 L171 Q-6 (a)
        import imp_model as im  # noqa: E402  # pyright: ignore[reportMissingImports]
        imp_note = (f"IMP rows ({', '.join(imp_in)}): status {im.IMP_STATUS}; the analysis status of this header "
                    f"applies to the other models",)
    header = cm.header_lines(Path(__file__), None, CODE_RELS_A,
                             notes=(f"inputs manifest sha256 {inputs_sha}; s_v record sha256 {sv_sha}",
                                    f"B {rs.B}, rng {rs.seed}, groups {rs.G}",
                                    f"mode {mode}; analysis status {status}") + imp_note)   # ARS-04: every output
    out_dir.mkdir(parents=True, exist_ok=True)
    import csv as _csv
    tables = (("rows", ("model", "cell", "stage", "metric", "point", "lo", "hi", "B_used", "B_nan", "reason",
                        "clip_set", "not_converged", "argmax_preserving")),
              ("rare", ("model", "cell", "stage", "class", "k", "n", "lo", "hi")),
              ("pts_spread", ("model", "cell", "metric", "mean", "min", "max", "fits")),
              ("argmax", ("model", "cell", "stage", "argmax_preserving", "argmax_changes", "nonpositive_T_replaced")),
              ("confusion", ("model", "cell", "stage", "clip_set", "counts")),
              ("reliability", ("model", "cell", "stage", "fit", "bin", "count", "mean_conf", "accuracy")),
              ("diffs", ("model", "cell", "difference", "metric", "point", "lo", "hi", "B_used", "B_nan", "reason")))
    for arm, r in res.items():
        sub = out_dir / ("primary_arm_p" if arm == p_arm else "secondary_arm_d")
        for key, cols in tables:
            buf = io.StringIO()
            w = _csv.writer(buf, lineterminator="\n")
            w.writerow(cols)
            for row in r[key]:
                w.writerow([json.dumps(row.get(c)) if isinstance(row.get(c), list) else row.get(c, "") for c in cols])
            cm.write_with_sidecar(sub / f"{key}.csv", header, buf.getvalue().encode("utf-8"))
        cm.write_json(sub / "claims.json", header, {"mode": mode, "analysis_status": status,
                                                    "missing_runs": missing, "arm": arm, "claims": r["claims"],
                                                    "flags": flags, "n2": n2, "scope": pre["claims_scope"],
                                                    "lc0": pre["lc0"]})
        cells = ["v00"] + list(ARS_CELLS) + list(dict.fromkeys(sv["frozen_g_cells"][v] for v in ("LOW", "MEDIUM",
                                                                                                  "HIGH")))
        fig_ece_acc(r["rows"], cells, sub / "fig_ece_vs_accuracy_LC_s1.pdf", status)
    cm.write_json(out_dir / "fits.json", header, {"analysis_status": status, "fitted_on_arm": p_arm, "fits": {
        n: {k: getattr(m, "fit_info", {}) for k, m in ms.items()} for n, ms in maps_of.items()}})
    print(f"analysis written to {out_dir}; mode {mode}; flags {len(flags)}; flagged at-bound fits "
          f"{n2['n_flagged_fits']}" + (f"; {PROVISIONAL}; missing runs {missing or 'none'}" if mode != "paper" else ""))
    return 0


def _syn_npz(path: Path, model: str, part: str, n_groups: int, rng, cells, skill: float, ids=None, y=None,
             meta=None):
    """A synthetic infer output: logits = noise + margin * onehot(y); the margin falls with the cell's severity
    (ARS: LOW, MEDIUM, HIGH; G: s / 3), so that g_match picks different strengths."""
    import common as cm  # noqa: E402  # pyright: ignore[reportMissingImports]
    ids = [f"{part}_c{i:04d}" for i in range(3 * n_groups)] if ids is None else ids
    n = len(ids)
    if y is None:
        rare = [cm.CLASS_NAMES.index(c) for c in cm.RARE]
        pool = [k for k in range(12) if k not in rare] if part == "cal1a" else list(range(12))
        y = rng.choice(pool, n)
        if part == "cal1a":
            for k, c in enumerate([k for k in range(12) if k not in rare]):
                y[k] = c                                       # every one of the nine classes present
    arrays = {"clip_id": np.array(ids), "target": np.asarray(y, np.int64)}
    lev = {"LOW": 1 / 3, "MEDIUM": 2 / 3, "HIGH": 1.0}
    # one noise draw per arm shared by every cell (A1a part 3): the drop of G(s) then equals the ARS drop at the same
    # severity exactly, so the known answer of g_match does not depend on per-cell noise of a 134-clip partition
    base = {arm: rng.normal(0, 1, (n, 12)) for arm in ("p", "d")}
    for cell in cells:
        if cell[:1] == "g":
            sev = int(cell[1:]) / 10.0 / 3.0
        elif cell[:1] == "v" and cell != "v00":
            sev = lev[COND_OF[int(cell[1:])][1]]
        else:
            sev = 0.0
        for arm in ("p", "d"):
            z = base[arm] + (skill * (1.0 - 0.6 * sev)) * np.eye(12)[y] * 3.0
            arrays[f"{cell}_logits_{arm}"] = z.astype(np.float32)
            arrays[f"{cell}_emb_{arm}"] = rng.normal(0, 1, (n, 256)).astype(np.float32)
        arrays[f"{cell}_n_low_light"] = np.zeros(n, np.int64)
        arrays[f"{cell}_n_windows"] = np.full(n, 10, np.int64)
    arrays["meta_json"] = np.array(json.dumps({"model": model, "partition": part, **(meta or {})}))
    buf = io.BytesIO()
    np.savez(buf, **arrays)  # pyright: ignore[reportArgumentType]
    path.write_bytes(buf.getvalue())
    return ids, y


RB_SYN = {"gpu": "Tesla T4", "torch": "synthetic", "cuda": "synthetic"}       # a synthetic torch readback (A1d)


def _syn_gate(path: Path, pre: dict, tag: str = "", verdict: str = "PASS") -> str:
    """A synthetic LC val-logit gate record with the fields infer.cmd_gate writes; returns its sha256."""
    import common as cm  # noqa: E402  # pyright: ignore[reportMissingImports]
    import infer  # noqa: E402  # pyright: ignore[reportMissingImports]
    rec = {"check": f"synthetic gate {tag}", "verdict": verdict, "differences": [] if verdict == "PASS" else ["x"],
           "device": "cuda", "gpu": "Tesla T4", "readback": RB_SYN, "rows": {}, "inputs": infer.gate_inputs(pre["pins"])}
    path.write_text(json.dumps(rec), encoding="utf-8")
    return cm.sha256_file(path)


def _syn_base_gate(path: Path, pre: dict, run_name: str, ck: str, epoch: int, reg_sha: str, verdict: str = "PASS",
                   config: str | None = None, route_table: str | None = None) -> str:
    """A synthetic baseline val-logit gate record with the fields rebuild/ars/baselines/infer_baseline.py writes
    (gate_inputs, epoch, readback; L134-L137, L272-L273); returns its sha256 (B5 L117 4a, A1dR-4)."""
    import common as cm  # noqa: E402  # pyright: ignore[reportMissingImports]
    rec = {"verdict": verdict, "differences": [] if verdict == "PASS" else ["x"], "device": "cuda", "gpu": "Tesla T4",
           "inputs": {"run": run_name, "registration_sha256": reg_sha, "checkpoint_sha256": ck,
                      "val_logits_sha256": "e" * 64,
                      "route_table_sha256": route_table or pre["pins"]["route_table"]["sha256"],
                      "config_sha256": config or pre["pins"]["config"]["sha256"]},
           "epoch": epoch, "readback": RB_SYN}
    path.write_text(json.dumps(rec), encoding="utf-8")
    return cm.sha256_file(path)


def _syn_s5_17(path: Path, pre: dict, name: str, epoch: int, sha: str) -> str:
    """A synthetic S5-17 selection record in the line format of runs/rebuild5/checks/mt67/s5_17_recompute.py."""
    import common as cm  # noqa: E402  # pyright: ignore[reportMissingImports]
    path.write_text(f"# S5-17 recompute, script x/s5_17_recompute.py sha256 {pre['pins']['s5_17_script']['sha256']}\n"
                    f"# run {name}; val_logits.npz sha256 x; metrics.csv sha256 y\n"
                    f"CHECK SELECTED: ok True: epoch {epoch} (argmax of the recomputed selection, earliest of ties); "
                    f"checkpoint checkpoints/epoch_{epoch:02d}.pt sha256 {sha}\nS5-17 PASS\n", encoding="utf-8")
    return cm.sha256_file(path)


def _rewrite_npz(src: Path, dst: Path, meta_update=None, **arrays_update) -> str:
    """A copy of an npz with some arrays or meta keys replaced (every other array byte-equal); returns its sha256."""
    import common as cm  # noqa: E402  # pyright: ignore[reportMissingImports]
    with np.load(src, allow_pickle=False) as z:
        a = {k: z[k] for k in z.files}
    a.update(arrays_update)
    if meta_update:
        a["meta_json"] = np.array(json.dumps({**json.loads(str(a["meta_json"])), **meta_update}))
    buf = io.BytesIO()
    np.savez(buf, **a)  # pyright: ignore[reportArgumentType]
    dst.write_bytes(buf.getvalue())
    return cm.sha256_file(dst)


def _ast_value(rel: str, name: str):
    """The literal value of a module-level assignment, read as text (no import)."""
    import ast
    import common as cm  # noqa: E402  # pyright: ignore[reportMissingImports]
    for node in ast.parse((cm.REPO / rel).read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) \
                and node.targets[0].id == name:
            return ast.literal_eval(node.value)
    return None


def selftest_run(B=200) -> list:
    """End to end on synthetic bundles with known answers (A1aR-2): LC0 has a lower skill than LC, so C4 accuracy
    differences lie above 0; only the frozen G cells are analysed and only with the s_v record's sha; a wrong s_v
    sha256, a wrong prereg record in a meta and LC0 given LC_s1's checkpoint are refused; arm d has no claims.
    A1d: the synthetic bundles carry the registered ids and targets, gate records and S5-17 selection records; a
    correctly hashed artifact with wrong ids, one altered target, an unbound or failing gate record, a wrong
    selection record and a paper-mode run without the baselines are refused (ARS-01 to ARS-05); the C3 wording and
    separate lists (ARS-06) and the endpoint-to-endpoint bars (ARS-07) are checked. A1d part 2: a foreign baseline
    name, the provisional status of a partial and a full baseline set, the split pins, a malformed SELECTED line, and
    paper mode end to end with the four registered baselines and their gate-record rejections (A1dR-1 to A1dR-5)."""
    import tempfile
    import common as cm  # noqa: E402  # pyright: ignore[reportMissingImports]
    import g_match as gm  # noqa: E402  # pyright: ignore[reportMissingImports]
    global PTS_KW
    res = []
    rng = np.random.default_rng(11)
    pre = cm.load_prereg()
    val_ids, yv = cm.registered_partition(cm.REPO, "val", pre)
    cal_ids, yc = cm.registered_partition(cm.REPO, "cal1a", pre)
    rare = [cm.CLASS_NAMES.index(c) for c in cm.RARE]
    cnt = {c: int((yv == cm.CLASS_NAMES.index(c)).sum()) for c in cm.RARE + (cm.NEGATIVE,)}
    res.append(("registered partitions: val 281 and cal1a 134 ids; cal1a holds no rare class; val holds "
                "pedestrian_hit 1, fire_or_explosions 4, objects_falling 5, negative_samples 110 (spec L14)",
                len(val_ids) == 281 and len(cal_ids) == 134 and not np.isin(yc, rare).any()
                and cnt == {"pedestrian_hit": 1, "fire_or_explosions": 4, "objects_falling": 5,
                            "negative_samples": 110}, f"{cnt}"))
    res.append(("the label source is the loader's (common.LABELS_REL = loader.MANIFEST_REL) and prereg.json "
                "baselines.runs = train_baseline.RUNS", cm.LABELS_REL == _ast_value("rebuild/data/loader.py",
                                                                                     "MANIFEST_REL")
                and list(pre["baselines"]["runs"]) == list(_ast_value("rebuild/ars/baselines/train_baseline.py",
                                                                      "RUNS") or {})))
    gcells = [gm.g_cell(s) for s in __import__("geo_control").GRID]
    cells_val = ["v00"] + list(ARS_CELLS) + gcells + ["abl_shuffle", "abl_rep8"]
    cells_cal = ["v00"] + list(ARS_CELLS) + gcells
    ck = {"LC_s1": pre["pins"]["checkpoint_LC_s1"]["sha256"], "LC_s2": pre["pins"]["checkpoint_LC_s2"]["sha256"],
          "LC0_s1": "a" * 64, "LC0_s2": "b" * 64}
    ep = {"LC_s1": pre["pins"]["checkpoint_LC_s1"]["epoch"], "LC_s2": pre["pins"]["checkpoint_LC_s2"]["epoch"],
          "LC0_s1": 7, "LC0_s2": 4}
    skills = (("LC_s1", 1.0), ("LC_s2", 1.0), ("LC0_s1", 0.3), ("LC0_s2", 0.3))
    PTS_KW = {"steps": 30, "lr": 1e-2}
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        g1 = _syn_gate(d / "gate_I1.json", pre, "I1")
        g2 = _syn_gate(d / "gate_I2.json", pre, "I2")
        gref1 = {"path": (d / "gate_I1.json").as_posix(), "sha256": g1}
        gref2 = {"path": (d / "gate_I2.json").as_posix(), "sha256": g2}

        def meta_of(name, gsha, **kw):
            return {"prereg_sha256": pre["_sha256"], "checkpoint_sha256": ck[name], "epoch": ep[name], "device":
                    "cuda", "gpu": "Tesla T4", "gate_record_sha256": gsha, "readback": RB_SYN, **kw}
        inp: dict = {"models": {}}
        for name, skill in skills:
            p = d / f"{name}_cal1a.npz"
            _syn_npz(p, name, "cal1a", 0, rng, cells_cal, skill, ids=cal_ids, y=yc, meta=meta_of(name, g1))
            inp["models"][name] = {"cal1a": {"path": p.as_posix(), "sha256": cm.sha256_file(p), "gate_record": gref1}}
            if name.startswith("LC0"):
                s = d / f"{name}_s5_17.txt"
                inp["models"][name]["selection_record"] = {"path": s.as_posix(),
                                                           "sha256": _syn_s5_17(s, pre, name, ep[name], ck[name])}
        lc1c = inp["models"]["LC_s1"]["cal1a"]
        rc = gm.main(["run", "--logits", lc1c["path"], "--expect-sha256", lc1c["sha256"], "--gate-record",
                      gref1["path"], "--gate-record-sha256", g1, "--out", (d / "sv.json").as_posix()])
        sv_sha = cm.sha256_file(d / "sv.json")
        for name, skill in skills:
            p = d / f"{name}_val.npz"
            if name == "LC_s2":                # phase 1 (no G cell) and phase 2 (the G cells) in two files (1a)
                _syn_npz(p, name, "val", 0, rng, [c for c in cells_val if c not in gcells], skill, ids=val_ids, y=yv,
                         meta=meta_of(name, g1))
                pg = d / f"{name}_val_g.npz"
                _syn_npz(pg, name, "val", 0, rng, gcells, skill, ids=val_ids, y=yv,
                         meta=meta_of(name, g2, sv_sha256=sv_sha))
                inp["models"][name]["val_g"] = {"path": pg.as_posix(), "sha256": cm.sha256_file(pg),
                                                "gate_record": gref2}
            else:
                _syn_npz(p, name, "val", 0, rng, cells_val, skill, ids=val_ids, y=yv,
                         meta=meta_of(name, g1, sv_sha256=sv_sha))
            inp["models"][name]["val"] = {"path": p.as_posix(), "sha256": cm.sha256_file(p), "gate_record": gref1}
        inp["s_v"] = {"path": (d / "sv.json").as_posix(), "sha256": sv_sha}
        pc = d / "LC_s1_cal1a_cpu.npz"
        _syn_npz(pc, "LC_s1", "cal1a", 0, rng, cells_cal, 1.0, ids=cal_ids, y=yc,
                 meta={"prereg_sha256": pre["_sha256"], "checkpoint_sha256": ck["LC_s1"], "device": "cpu",
                       "gpu": None, "gate_record_sha256": None})

        def write_inputs(obj, name):
            (d / name).write_text(json.dumps(obj), encoding="utf-8")
            return d / name, cm.sha256_file(d / name)
        ip, isha = write_inputs(inp, "inputs.json")

        def why(fn):
            """The refusal message of fn, or None if it was not refused."""
            try:
                fn()
            except (AnalysisError, cm.ArsError, gm.MatchError) as exc:
                return str(exc)
            return None

        def refused(fn):
            return why(fn) is not None

        def variant(n, edit, mode="provisional"):
            """Run on a copy of the manifest changed by edit(manifest); the refusal message or None."""
            obj = json.loads(json.dumps(inp))
            edit(obj)
            vp, vsha = write_inputs(obj, f"inputs_{n}.json")
            return why(lambda: run(vp, vsha, d / f"out_{n}", sv_sha, B=B, mode=mode))

        def entry(path, gref=None):
            return {"path": path.as_posix(), "sha256": cm.sha256_file(path), "gate_record": gref or gref1}
        res.append(("run: a wrong s_v sha256 is refused",
                    refused(lambda: run(ip, isha, d / "bad", "0" * 64, B=B, mode="provisional"))))
        res.append(("run: LC0_s1 given the LC_s1 files is refused (A1a2R-17)", variant(
            "lc0", lambda o: o["models"].__setitem__("LC0_s1", inp["models"]["LC_s1"])) is not None))
        res.append(("run: an input computed on the CPU (no T4, no gate record) is refused (B5 L114 1a)", variant(
            "cpu", lambda o: o["models"]["LC_s1"].__setitem__("cal1a", entry(pc))) is not None))
        res.append(("run: a val_g file of another model is refused (B5 L114 1a)", variant(
            "vg", lambda o: o["models"]["LC_s2"].__setitem__("val_g", inp["models"]["LC_s1"]["val"])) is not None))
        # A1a3R-8: every branch of merge_val_g, a missing frozen G cell, the s_v input binding (A1a3R-4)
        mv = {"meta": {"model": "M", "partition": "val", "checkpoint_sha256": "c", "prereg_sha256": "p",
                       "store_npz": {"a": "1"}}, "clip_id": np.array(["x", "y"]), "target": np.array([0, 1]),
              "v00_logits_p": np.zeros((2, 12))}
        mg = {"meta": {**mv["meta"], "sv_sha256": "s"}, "clip_id": mv["clip_id"], "target": mv["target"],
              "g10_logits_p": np.ones((2, 12))}
        cases = {"ok": (mv, mg), "store": (mv, {**mg, "meta": {**mg["meta"], "store_npz": {"b": "2"}}}),
                 "order": (mv, {**mg, "clip_id": np.array(["y", "x"])}), "target": (mv, {**mg, "target": np.array([1, 0])}),
                 "non-G member": (mv, {**mg, "v01_logits_p": np.ones((2, 12))}),
                 "member of val": (mv, {**mg, "v00_logits_p": np.ones((2, 12))}),
                 "G in both": ({**mv, "g20_logits_p": np.ones((2, 12))}, mg)}
        got = {}
        for k, (a_, b_) in cases.items():
            try:
                merge_val_g(a_, b_)
                got[k] = "merged"
            except AnalysisError:
                got[k] = "refused"
        res.append(("merge_val_g: merges disjoint G cells; refuses another store, clip order or target, a non-G "
                    "member, a member of the val npz, G cells in both files (A1a3R-8)",
                    got == {"ok": "merged", **{k: "refused" for k in cases if k != "ok"}}, f"{got}"))
        w = variant("nog", lambda o: o["models"]["LC_s2"].pop("val_g"))
        res.append(("run: a model whose val npz lacks the frozen G cells is an AnalysisError, not a KeyError (A1a3R-8)",
                    w is not None and "frozen G cells" in w, str(w)[:90]))
        palt = d / "LC_s1_cal1a_alt.npz"               # a valid, registered LC_s1 cal1a npz that g_match did not read
        _syn_npz(palt, "LC_s1", "cal1a", 0, rng, cells_cal, 1.0, ids=cal_ids, y=yc, meta=meta_of("LC_s1", g1))
        w = variant("svin", lambda o: o["models"]["LC_s1"].__setitem__("cal1a", entry(palt)))
        res.append(("run: an s_v record computed from another LC_s1 cal1a npz is refused (A1a3R-4)",
                    w is not None and "s_v record" in w, str(w)[:90]))
        # ---- A1d, ARS-01 and ARS-03: correctly hashed artifacts with wrong ids or one altered target
        src_v = Path(inp["models"]["LC_s2"]["val"]["path"])
        sw = np.array(val_ids)
        sw[[0, 1]] = sw[[1, 0]]
        tw = np.array(yv)
        tw[[0, 1]] = tw[[1, 0]]
        _rewrite_npz(src_v, d / "v_swapped.npz", clip_id=sw, target=tw)
        w = variant("ids", lambda o: o["models"]["LC_s2"].__setitem__("val", entry(d / "v_swapped.npz")))
        res.append(("ARS-01: a correctly hashed val npz whose ids are the val ids with two swapped (targets kept to "
                    "the ids) is refused", w is not None and "registered val sequence" in w, str(w)[:100]))
        src_c = Path(inp["models"]["LC_s2"]["cal1a"]["path"])
        _rewrite_npz(src_c, d / "c_valids.npz", clip_id=np.array(val_ids[:len(cal_ids)]), target=yv[:len(cal_ids)])
        w = variant("calids", lambda o: o["models"]["LC_s2"].__setitem__("cal1a", entry(d / "c_valids.npz")))
        res.append(("ARS-01: a correctly hashed npz tagged cal1a that holds 134 val clips with their true labels is "
                    "refused before any fit", w is not None and "registered cal1a sequence" in w, str(w)[:100]))
        k1 = int(np.flatnonzero(~np.isin(yv, rare))[0])
        ta = np.array(yv)
        ta[k1] = (ta[k1] + 1) % 12
        _rewrite_npz(src_v, d / "v_target.npz", target=ta)
        w = variant("tgt", lambda o: o["models"]["LC_s2"].__setitem__("val", entry(d / "v_target.npz")))
        res.append(("ARS-03: identical ids and logits, one altered target, is refused (targets equal across models "
                    "through the registered labels)", w is not None and "registered val labels" in w, str(w)[:100]))
        tc = np.array(yc)
        tc[0] = (tc[0] + 1) % 9
        _rewrite_npz(Path(lc1c["path"]), d / "c_target.npz", target=tc)
        e_t = entry(d / "c_target.npz")
        w = why(lambda: gm.main(["run", "--logits", e_t["path"], "--expect-sha256", e_t["sha256"], "--gate-record",
                                 gref1["path"], "--gate-record-sha256", g1, "--out", (d / "sv_t.json").as_posix()]))
        _rewrite_npz(Path(lc1c["path"]), d / "c_valids1.npz", clip_id=np.array(val_ids[:len(cal_ids)]),
                     target=yv[:len(cal_ids)])
        e_i = entry(d / "c_valids1.npz")
        w2 = why(lambda: gm.main(["run", "--logits", e_i["path"], "--expect-sha256", e_i["sha256"], "--gate-record",
                                  gref1["path"], "--gate-record-sha256", g1, "--out", (d / "sv_i.json").as_posix()]))
        res.append(("ARS-02: g_match refuses a correctly hashed LC_s1 cal1a npz with one altered target, and one "
                    "holding val clips, before any count", w is not None and "registered cal1a labels" in w
                    and w2 is not None and "registered cal1a sequence" in w2
                    and not (d / "sv_t.json").exists() and not (d / "sv_i.json").exists(), f"{str(w)[:60]} | "
                    f"{str(w2)[:60]}"))
        # ---- ARS-05: gate record and selection record
        gf = _syn_gate(d / "gate_fail.json", pre, "fail", verdict="FAIL")
        _rewrite_npz(src_c, d / "c_gfail.npz", meta_update={"gate_record_sha256": gf})
        w_a = variant("gfail", lambda o: o["models"]["LC_s2"].__setitem__("cal1a", entry(
            d / "c_gfail.npz", {"path": (d / "gate_fail.json").as_posix(), "sha256": gf})))
        w_b = variant("gpin", lambda o: o["models"]["LC_s2"]["cal1a"].__setitem__("gate_record", {
            "path": gref1["path"], "sha256": "0" * 64}))
        w_c = variant("gother", lambda o: o["models"]["LC_s2"]["cal1a"].__setitem__("gate_record", gref2))
        _rewrite_npz(src_c, d / "c_rb.npz", meta_update={"readback": {**RB_SYN, "torch": "other"}})
        w_d = variant("rb", lambda o: o["models"]["LC_s2"].__setitem__("cal1a", entry(d / "c_rb.npz")))
        w_e = variant("nogate", lambda o: o["models"]["LC_s2"]["cal1a"].pop("gate_record"))
        res.append(("ARS-05: refused: a FAIL gate record (correctly pinned), a gate record whose pin is wrong, a gate "
                    "record other than the one the meta names, a readback differing from the gate record's, no gate "
                    "record in the manifest", all(x is not None for x in (w_a, w_b, w_c, w_d, w_e))
                    and "does not authorise" in str(w_a) and "is not the pinned" in str(w_b)
                    and "not the one the npz meta names" in str(w_c) and "readback" in str(w_d)
                    and "no gate record" in str(w_e), " | ".join(str(x)[:40] for x in (w_a, w_b, w_c, w_d, w_e))))
        s_bad = d / "LC0_s1_s5_17_other.txt"
        sb = _syn_s5_17(s_bad, pre, "LC0_s1", ep["LC0_s1"], "c" * 64)
        w_f = variant("sel", lambda o: o["models"]["LC0_s1"].__setitem__("selection_record", {
            "path": s_bad.as_posix(), "sha256": sb}))
        w_g = variant("nosel", lambda o: o["models"]["LC0_s1"].pop("selection_record"))
        src_l0 = Path(inp["models"]["LC0_s1"]["cal1a"]["path"])
        _rewrite_npz(src_l0, d / "l0_badsha.npz", meta_update={"checkpoint_sha256": "a" * 63})
        w_h = variant("badsha", lambda o: o["models"]["LC0_s1"].__setitem__("cal1a", entry(d / "l0_badsha.npz")))
        _rewrite_npz(src_c, d / "lc2_epoch.npz", meta_update={"epoch": ep["LC_s2"] - 1})
        w_i = variant("ep", lambda o: o["models"]["LC_s2"].__setitem__("cal1a", entry(d / "lc2_epoch.npz")))
        res.append(("ARS-05: refused: an S5-17 record selecting another checkpoint, an LC0 run without a selection "
                    "record, a malformed checkpoint sha256, an LC_s2 npz naming another epoch than the pin",
                    all(x is not None for x in (w_f, w_g, w_h, w_i)) and "S5-17 record selects" in str(w_f)
                    and "no S5-17 selection record" in str(w_g) and "malformed" in str(w_h)
                    and "is not the pin" in str(w_i),
                    " | ".join(str(x)[:40] for x in (w_f, w_g, w_h, w_i))))
        reg_sha = "9" * 64
        bg = d / "gate_R2P1D_s1.json"
        brec = {"verdict": "PASS", "differences": [], "device": "cuda", "gpu": "Tesla T4", "epoch": 6, "readback": RB_SYN,
                "inputs": {"run": "R2P1D_s1", "registration_sha256": reg_sha, "checkpoint_sha256": "d" * 64,
                           "val_logits_sha256": "e" * 64, "route_table_sha256": pre["pins"]["route_table"]["sha256"],
                           "config_sha256": pre["pins"]["config"]["sha256"]}}
        bg.write_text(json.dumps(brec), encoding="utf-8")
        bref = {"path": bg.as_posix(), "sha256": cm.sha256_file(bg)}
        bmeta = {"model": "R2P1D_s1", "partition": "val", "checkpoint_sha256": "d" * 64, "epoch": 6, "device": "cuda",
                 "gpu": "Tesla T4", "gate_record_sha256": bref["sha256"], "readback": RB_SYN,
                 "registration_sha256": reg_sha}
        ok_b = why(lambda: cm.verify_provenance("R2P1D_s1", bmeta, {"path": "x", "gate_record": bref}, pre))
        bad_b = {"another run": {**bmeta, "model": "X3D_M_s1"}, "another checkpoint": {**bmeta, "checkpoint_sha256":
                 "f" * 64}, "another epoch": {**bmeta, "epoch": 5}, "another registration": {
                 **bmeta, "registration_sha256": "8" * 64}, "another GPU": {**bmeta, "gpu": "Tesla T4 b"}}
        got_b = {k: why(lambda m=m: cm.verify_provenance(m["model"], m, {"path": "x", "gate_record": bref}, pre))
                 is not None for k, m in bad_b.items()}
        res.append(("ARS-05 baseline: its own gate record binds run, checkpoint, epoch, registration and GPU",
                    ok_b is None and all(got_b.values()), f"{ok_b} {got_b}"))
        eq_w = {k: why(lambda m=m: pr.verify_provenance(m["model"], m, {"path": "x", "gate_record": bref}, pre)) ==
                why(lambda m=m: cm.verify_provenance(m["model"], m, {"path": "x", "gate_record": bref}, pre))
                for k, m in {"accept": bmeta, **bad_b}.items()}
        res.append(("C13: without a platform record platform_record.verify_provenance is common.verify_provenance (the "
                    "same acceptance and the same refusal messages on the T4 cases above)", all(eq_w.values()),
                    f"{eq_w}"))
        # ---- ARS-04: paper mode and the model set
        w = why(lambda: run(ip, isha, d / "out_paper", sv_sha, B=B, mode="paper"))
        full = {"models": {m: {} for m in ("LC_s1", "LC_s2", "LC0_s1", "LC0_s2", *pre["baselines"]["runs"])},
                "baselines": list(pre["baselines"]["runs"])}
        cmo = {"paper full": why(lambda: check_models(full, pre, "paper")),
               "absent": why(lambda: check_models({"models": {m: {} for m in full["models"]
                                                              if m != full["baselines"][-1]},
                                                   "baselines": full["baselines"]}, pre, "provisional")),
               "foreign X": why(lambda: check_models({**full, "baselines": full["baselines"] + ["X"]}, pre, "paper")),
               "unnamed": why(lambda: check_models({**full, "baselines": full["baselines"][:3]}, pre, "provisional")),
               "unknown": why(lambda: check_models({"models": {**full["models"], "M9": {}}, "baselines":
                                                    full["baselines"]}, pre, "paper")),
               "mode": why(lambda: check_models(full, pre, "final"))}
        res.append(("ARS-04: --mode paper on LC-only inputs is refused; check_models accepts the full set in paper mode "
                    "and refuses a registered baseline named and not given, a name outside baselines.runs, a given "
                    "baseline not named, a model outside the record and an unknown mode (A1d2R-2: each by its own "
                    "branch)", w is not None and "--mode paper needs" in w and cmo["paper full"] is None
                    and all(cmo[k] is not None for k in ("absent", "foreign X", "unnamed", "unknown", "mode"))
                    and "named and not given ['" in str(cmo["absent"])
                    and "not in prereg.json baselines.runs" in str(cmo["foreign X"])
                    and "given and not named ['" in str(cmo["unnamed"]), f"{str(w)[:50]} {cmo}"))
        rc2 = run(ip, isha, d / "out", sv_sha, B=B, mode="provisional")
        cl = json.loads((d / "out" / "primary_arm_p" / "claims.json").read_text(encoding="utf-8"))
        c4 = cl["claims"]["C4"]["LC_s1-LC0_s1|v00"]["accuracy"]
        res.append(("run: g_match and analyze exit 0, outputs with header", rc == 0 and rc2 == 0
                    and next(iter(cl)) == "header"))
        side = (d / "out" / "primary_arm_p" / "rows.csv.header.txt").read_text(encoding="utf-8")
        res.append(("ARS-04: the provisional run is labelled PROVISIONAL in claims.json and in the header of every "
                    "output, with the missing runs listed", cl["analysis_status"].startswith(PROVISIONAL)
                    and cl["missing_runs"] == list(pre["baselines"]["runs"]) and PROVISIONAL in side
                    and PROVISIONAL in "".join(json.loads((d / "out" / "fits.json").read_text(encoding="utf-8"))[
                        "header"]["lines"])))
        res.append(("run: C4 accuracy LC_s1 - LC0_s1 above 0 on clean (known skill gap)", above_zero(c4)))
        sv = json.loads((d / "sv.json").read_text(encoding="utf-8"))
        kept = set(sv["frozen_g_cells"].values())
        rows = (d / "out" / "primary_arm_p" / "rows.csv").read_text(encoding="utf-8")
        seen = {ln.split(",")[1] for ln in rows.splitlines()[1:] if ln.split(",")[1].startswith("g")}
        res.append(("run: g_match picks more than one strength on graded synthetic G cells, and only the frozen G "
                    "cells are analysed (A1aR-2 e)", seen == kept and len(kept) > 1,
                    f"s_v {sv['frozen_strengths']}, seen {sorted(seen)}"))
        c3 = cl["claims"]["C3"]                                        # A1a3R-9: the exact known answers
        c3_pts = {k: v["interval"]["point"] for k, v in c3.items()}
        res.append(("run: the synthetic design's exact answers: frozen cells g10, g20, g30 and every C3 point 0 "
                    "(cond v and G at s_v share their logits; A1a3R-9)",
                    sv["frozen_g_cells"] == {"LOW": "g10", "MEDIUM": "g20", "HIGH": "g30"} and len(c3_pts) == 6
                    and all(p == 0.0 for p in c3_pts.values()), f"{c3_pts}"))
        res.append(("ARS-06: every C3 verdict is the new wording, the six undefined intervals (every replicate 0) and "
                    "no matching shortfall are listed separately, and the g_match record names the gate record",
                    all(v["verdict"] == C3_NOT_SUPPORTED for v in c3.values())
                    and sorted(cl["claims"]["C3_undefined_intervals"]) == sorted(c3)
                    and cl["claims"]["C3_matching_shortfalls"] == {}
                    and all(v["matching"]["reached_within_tol"] for v in c3.values())
                    and sv["input"]["gate_record_sha256"] == g1))
        cd = json.loads((d / "out" / "secondary_arm_d" / "claims.json").read_text(encoding="utf-8"))
        res.append(("run: arm d written separately with no claim verdicts; maps fitted once on arm p (N1)",
                    "note" in cd["claims"] and json.loads((d / "out" / "fits.json").read_text(encoding="utf-8"))[
                        "fitted_on_arm"] == "p"))
        am_rows = (d / "out" / "primary_arm_p" / "argmax.csv").read_text(encoding="utf-8").splitlines()
        n_cells = 16 + len(kept) + 2
        res.append(("run: argmax-change count for every method and cell (RG-13)", len(am_rows) - 1 == 4 * n_cells * 6))
        conf = (d / "out" / "primary_arm_p" / "confusion.csv").read_text(encoding="utf-8").splitlines()
        rel = (d / "out" / "primary_arm_p" / "reliability.csv").read_text(encoding="utf-8").splitlines()
        dif = (d / "out" / "primary_arm_p" / "diffs.csv").read_text(encoding="utf-8").splitlines()
        res.append(("run: confusion counts (raw, VS-R, DIR), reliability bins (15 per stage and fit) and method "
                    "differences written (A1a2R-8)", len(conf) - 1 == 4 * n_cells * 3
                    and len(rel) - 1 == 4 * n_cells * (5 + 5) * 15 and len(dif) - 1 == 4 * n_cells * 3 * 5))
        res.append(("run: N2 count and statements in claims.json (A1a2R-11)", "n_flagged_fits" in cl["n2"]
                    and len(cl["n2"]["statements"]) == 3))
        res.append(("run: claims.json carries the narrowed scope (6a) and the LC0 rule (7a); the val_g file of LC_s2 "
                    "was merged (its frozen G cells analysed)", cl["scope"] == pre["claims_scope"]
                    and cl["lc0"] == pre["lc0"] and any(ln.startswith("LC_s2,g") for ln in rows.splitlines())))
        # ---- A1d part 2 (B5 L117 1a to 5a)
        runs_b = list(pre["baselines"]["runs"])
        ccase = {"LC_s2 named as a baseline": why(lambda: check_models({**full, "baselines": runs_b + ["LC_s2"]}, pre,
                                                                       "paper")),
                 "LC_s1 named as a baseline": why(lambda: check_models({**full, "baselines": runs_b + ["LC_s1"]}, pre,
                                                                       "provisional"))}
        res.append(("A1dR-2: a name in baselines that is not in prereg.json baselines.runs (LC_s2 in paper mode, LC_s1 "
                    "in provisional mode) is refused", all(v is not None and "not in prereg.json baselines.runs" in v
                                                           for v in ccase.values()), f"{ccase}"))
        part = {"models": {m: {} for m in ("LC_s1", "LC_s2", "LC0_s1", "LC0_s2", *runs_b[:2])}, "baselines": runs_b[:2]}
        st_part = check_models(part, pre, "provisional")[2]
        st_full = check_models(full, pre, "provisional")[2]
        res.append(("A1dR-1: the provisional status is worded from the missing runs: a partial baseline set lists "
                    "exactly the absent runs, the full set lists none, and no status says LC-only",
                    f"{PROVISIONAL}; missing runs {runs_b[2:]};" in st_part
                    and f"{PROVISIONAL}; missing runs none;" in st_full and "LC-only" not in st_part + st_full
                    and f"missing runs {runs_b};" in cl["analysis_status"], f"{st_part[:80]} | {st_full[:60]}"))
        ledger = (cm.REPO / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
        led = {ln.split()[-1]: ln.split()[0] for ln in ledger                # by path (A1d2R-3), not by line number
               if ln.split() and ln.split()[-1] in ("splits/v2/val.txt", "splits/v2/cal1a.txt")}
        fake = d / "fakeroot"
        (fake / cm.SPLIT_DIR_REL).mkdir(parents=True)
        (fake / cm.SPLIT_DIR_REL / "val.txt").write_text("\n".join(val_ids[::-1]) + "\n", encoding="utf-8")
        w_r = why(lambda: cm.registered_partition(fake, "val", pre))
        pre_np = {**pre, "pins": {k: v for k, v in pre["pins"].items() if k != "split_cal1a"}}
        w_n = why(lambda: cm.registered_partition(cm.REPO, "cal1a", pre_np))
        res.append(("A1dR-3: the split lists are pinned (prereg pins equal the SHA256SUMS lines of splits/v2/val.txt "
                    "and cal1a.txt); a reordered val list is refused by its pin before its ids are read; a record "
                    "without the pin is refused",
                    led == {"splits/v2/val.txt": pre["pins"]["split_val"]["sha256"],
                            "splits/v2/cal1a.txt": pre["pins"]["split_cal1a"]["sha256"]}
                    and w_r is not None and "split list val" in w_r and "is not the pinned" in w_r and w_n is not None
                    and "pins.split_cal1a" in w_n, f"{led} | {str(w_r)[:50]} | {str(w_n)[:50]}"))
        s5h = f"# S5-17 recompute, script x/s5_17_recompute.py sha256 {pre['pins']['s5_17_script']['sha256']}"
        bad_sel = {"epoch not a number": "CHECK SELECTED: ok True: epoch x7 (argmax) checkpoint "
                                         f"checkpoints/epoch_07.pt sha256 {'a' * 64}",
                   "line cut after epoch": "CHECK SELECTED: ok True: epoch "}
        got_sel = {k: why(lambda ln=ln: cm.s5_17_selected([s5h, "# run LC0_s1; x", ln, "S5-17 PASS"], "LC0_s1",
                                                          pre["pins"]["s5_17_script"]["sha256"]))
                   for k, ln in bad_sel.items()}
        res.append(("A1dR-5: a malformed SELECTED line is an ArsError (a refusal), not a ValueError or IndexError",
                    all(v is not None and "malformed SELECTED line" in v for v in got_sel.values()), f"{got_sel}"))
        # A1dR-4: paper mode end to end, one synthetic bundle per registered baseline (paper mode needs all of them)
        breg = "9" * 64
        inp_p = json.loads(json.dumps(inp))
        inp_p["baselines"] = runs_b
        for i, b in enumerate(runs_b):
            ck[b], ep[b] = str(i + 1) * 64, 6 + i
            gb = _syn_base_gate(d / f"gate_{b}.json", pre, b, ck[b], ep[b], breg)
            gbref = {"path": (d / f"gate_{b}.json").as_posix(), "sha256": gb}
            pcb, pvb = d / f"{b}_cal1a.npz", d / f"{b}_val.npz"
            _syn_npz(pcb, b, "cal1a", 0, rng, cells_cal, 0.6, ids=cal_ids, y=yc,
                     meta=meta_of(b, gb, registration_sha256=breg))
            _syn_npz(pvb, b, "val", 0, rng, cells_val, 0.6, ids=val_ids, y=yv,
                     meta=meta_of(b, gb, registration_sha256=breg, sv_sha256=sv_sha))
            inp_p["models"][b] = {"cal1a": entry(pcb, gbref), "val": entry(pvb, gbref)}
        pp, psha = write_inputs(inp_p, "inputs_paper.json")
        rc3 = run(pp, psha, d / "out_paper_full", sv_sha, B=B, mode="paper")
        clp = json.loads((d / "out_paper_full" / "primary_arm_p" / "claims.json").read_text(encoding="utf-8"))
        b8 = clp["claims"]["8b"]
        keys8 = ("accuracy", "macro_f1_9", "ece_post_tstar", "mean_accuracy_drop_15", "mean_ece_post_tstar_15")
        side_p = (d / "out_paper_full" / "primary_arm_p" / "rows.csv.header.txt").read_text(encoding="utf-8")
        res.append(("A1dR-4: paper mode with every registered baseline exits 0, is not labelled PROVISIONAL, and fills "
                    "8b for each baseline with the five differences; the known skill gap (baseline 0.6, LC_s1 1.0) "
                    "gives an accuracy interval below 0", rc3 == 0 and clp["mode"] == "paper"
                    and clp["missing_runs"] == [] and clp["analysis_status"] == cm.STATUS and PROVISIONAL not in side_p
                    and sorted(b8) == sorted(runs_b)
                    and all(sorted(b8[b]["differences_baseline_minus_LC_s1"]) == sorted(keys8) for b in runs_b)
                    and all(b8[b]["differences_baseline_minus_LC_s1"]["accuracy"]["hi"] < 0 for b in runs_b),
                    f"{ {b: b8[b]['differences_baseline_minus_LC_s1']['accuracy'].get('point') for b in b8} }"))
        b0 = runs_b[0]
        pcb0 = Path(inp_p["models"][b0]["cal1a"]["path"])

        def rebound(tag, **kw):
            """b0's cal1a npz naming a correctly pinned baseline gate record changed by kw."""
            g = _syn_base_gate(d / f"gate_{b0}_{tag}.json", pre, b0, ck[b0], ep[b0], breg, **kw)
            _rewrite_npz(pcb0, d / f"{b0}_cal1a_{tag}.npz", meta_update={"gate_record_sha256": g})
            return entry(d / f"{b0}_cal1a_{tag}.npz", {"path": (d / f"gate_{b0}_{tag}.json").as_posix(), "sha256": g})

        def variant_p(n, e_new):
            obj = json.loads(json.dumps(inp_p))
            obj["models"][b0]["cal1a"] = e_new
            vp, vsha = write_inputs(obj, f"inputs_p_{n}.json")
            return why(lambda: run(vp, vsha, d / f"out_p_{n}", sv_sha, B=B, mode="paper"))
        _rewrite_npz(pcb0, d / f"{b0}_cal1a_rb.npz", meta_update={"readback": {**RB_SYN, "torch": "other"}})
        wb = {"FAIL": variant_p("bfail", rebound("fail", verdict="FAIL")),
              "config": variant_p("bcfg", rebound("cfg", config="0" * 64)),
              "route table": variant_p("brt", rebound("rt", route_table="0" * 64)),
              "readback": variant_p("brb", entry(d / f"{b0}_cal1a_rb.npz", inp_p["models"][b0]["cal1a"]["gate_record"]))}
        res.append(("A1dR-4: in paper mode a baseline npz is refused when its correctly pinned gate record says FAIL or "
                    "names another config or route table, or when its readback differs from the gate record's",
                    all(v is not None and "does not authorise" in v for v in wb.values())
                    and "verdict 'FAIL'" in str(wb["FAIL"]) and "config or route table" in str(wb["config"])
                    and "config or route table" in str(wb["route table"]) and "readback" in str(wb["readback"]),
                    " | ".join(f"{k}: {str(v)[-60:]}" for k, v in wb.items())))
        # C13 (B5 L159): b0's val npz computed on the recorded platform, behind the pinned T4 gate record
        ref_rt = {"torch": "2.8.0+cu129", "cuda": "12.9", "cudnn": 91002, "gpu": "Tesla T4"}
        lap = "NVIDIA GeForce RTX 4050 Laptop GPU"
        rb_t4 = {"python": "3.13.16", **ref_rt, "gpu_total_bytes": 15636037632, "tf32_matmul": False,
                 "cudnn_deterministic": True, "CUBLAS_WORKSPACE_CONFIG": ":4096:8"}
        rb_lap = {**rb_t4, "python": "3.13.5", "gpu": lap, "gpu_total_bytes": 6438780928}
        pg = d / f"gate_{b0}_t4ref.json"
        pgrec = {**json.loads((d / f"gate_{b0}.json").read_text(encoding="utf-8")), "runtime": {"host": ref_rt},
                 "readback": rb_t4}
        pg.write_text(json.dumps(pgrec), encoding="utf-8")
        pgref = {"path": pg.as_posix(), "sha256": cm.sha256_file(pg)}

        def plat_rec(tag, **kw):
            r = {"schema": pr.PLATFORM_SCHEMA, "platform": {**ref_rt, "gpu": lap, "python": "3.13.5",
                                                            "gpu_total_bytes": 6438780928},
                 "reference": dict(ref_rt), "runs": [b0], "partition": "val", "v00_tolerance": 1e-4,
                 "gates": {b0: {"path": pg.as_posix(), "sha256": pgref["sha256"], "epoch": ep[b0],
                                "checkpoint_sha256": ck[b0]}}, "measurement": {"files": {"slice.json": "3" * 64}}}
            r.update(kw)
            f = d / f"platform_{tag}.json"
            f.write_text(json.dumps(r), encoding="utf-8")
            return {"path": f.as_posix(), "sha256": cm.sha256_file(f)}
        pref = plat_rec("ok")
        blk = {"record_sha256": pref["sha256"], "v00_tolerance": 1e-4, "v00_windows": 40,
               "v00_argmax_equal_windows": {"d": 40, "p": 40}, "v00_max_abs_diff": 5.7e-6}
        pvb0 = Path(inp_p["models"][b0]["val"]["path"])
        with np.load(pvb0, allow_pickle=False) as zp_:
            pmeta = {**json.loads(str(zp_["meta_json"])), "gpu": lap, "readback": rb_lap,
                     "gate_record_sha256": pgref["sha256"], "platform": blk}

        def pv(_tag, meta=None, gref=None, prec=None, pin=True):
            """(refusal of verify_provenance or None) for b0 val with META, gate GREF and platform pin PREC."""
            e_ = {"path": "x", "gate_record": gref or pgref}
            if pin:
                e_["platform_record"] = prec or pref
            return why(lambda: pr.verify_provenance(b0, meta or pmeta, e_, pre))
        pg2 = d / f"gate_{b0}_t4other.json"
        pg2.write_text(json.dumps({**pgrec, "check": "another T4 gate"}), encoding="utf-8")
        pg2ref = {"path": pg2.as_posix(), "sha256": cm.sha256_file(pg2)}
        pc = {"accept": pv("ok"),
              "no pin": pv("nopin", pin=False),
              "laptop meta without block or pin": pv("noblk", meta={k: v for k, v in pmeta.items() if k != "platform"},
                                                     pin=False),
              "T4 meta with a pin": pv("t4pin", meta={**pmeta, "gpu": "Tesla T4", "readback": rb_t4}),
              "wrong record hash": pv("hash", prec={**pref, "sha256": "0" * 64}),
              "meta names another record": pv("other", meta={**pmeta, "platform": {**blk, "record_sha256": "0" * 64}}),
              "wrong GPU": pv("gpu", meta={**pmeta, "gpu": "NVIDIA GeForce RTX 3060", "readback": {
                  **rb_lap, "gpu": "NVIDIA GeForce RTX 3060"}}),
              "wrong runtime in record": pv("rt", prec=plat_rec("rt", platform={**ref_rt, "gpu": lap, "cudnn": 91100,
                                                                              "python": "3.13.5",
                                                                              "gpu_total_bytes": 6438780928})),
              "tolerance 1e-5 in record": pv("tol", prec=plat_rec("tol", v00_tolerance=1e-5)),
              "difference above 1e-4": pv("above", meta={**pmeta, "platform": {**blk, "v00_max_abs_diff": 2e-4}}),
              "an argmax change": pv("argmax", meta={**pmeta, "platform": {
                  **blk, "v00_argmax_equal_windows": {"d": 39, "p": 40}}}),
              "unpinned T4 gate": pv("gate2", meta={**pmeta, "gate_record_sha256": pg2ref["sha256"]}, gref=pg2ref),
              "gate not on the reference runtime": None,
              "readback differs outside the own keys": pv("rb", meta={**pmeta, "readback": {
                  **rb_lap, "CUBLAS_WORKSPACE_CONFIG": None}}),
              "cal1a partition": pv("cal", meta={**pmeta, "partition": "cal1a"})}
        prun = plat_rec("run", runs=[runs_b[1]], gates={         # code review: the meta names THIS record
            runs_b[1]: {"path": "y", "sha256": "4" * 64, "epoch": 1, "checkpoint_sha256": "5" * 64}})
        pc["run not in record"] = pv("run", meta={**pmeta, "platform": {**blk, "record_sha256": prun["sha256"]}},
                                     prec=prun)
        pg3 = d / f"gate_{b0}_t4host.json"
        pg3.write_text(json.dumps({**pgrec, "runtime": {"host": {**ref_rt, "gpu": lap}}}), encoding="utf-8")
        pg3ref = {"path": pg3.as_posix(), "sha256": cm.sha256_file(pg3)}
        phost = plat_rec("host", gates={b0: {"path": pg3.as_posix(), "sha256": pg3ref["sha256"], "epoch": ep[b0],
                                             "checkpoint_sha256": ck[b0]}})
        hmeta = {**pmeta, "gate_record_sha256": pg3ref["sha256"], "platform": {**blk, "record_sha256": phost["sha256"]}}
        pc["gate not on the reference runtime"] = pv("host", meta=hmeta, gref=pg3ref, prec=phost)
        pg4 = d / f"gate_{b0}_t4copy.json"                       # positive control: the same form with the T4 host
        pg4.write_text(json.dumps({**pgrec, "check": "copy"}), encoding="utf-8")
        pg4ref = {"path": pg4.as_posix(), "sha256": cm.sha256_file(pg4)}
        pok = plat_rec("hostok", gates={b0: {"path": pg4.as_posix(), "sha256": pg4ref["sha256"], "epoch": ep[b0],
                                             "checkpoint_sha256": ck[b0]}})
        host_ok = pv("hostok", meta={**pmeta, "gate_record_sha256": pg4ref["sha256"], "platform": {
            **blk, "record_sha256": pok["sha256"]}}, gref=pg4ref, prec=pok)
        txt = {"run not in record": "is not a run of the platform record", "gate not on the reference runtime":
               "is not the platform record's reference", "unpinned T4 gate": "not the one the platform record pins",
               "readback differs outside the own keys": "outside", "difference above 1e-4": "above the tolerance",
               "an argmax change": "not every window", "meta names another record": "another platform record",
               "wrong GPU": "record's CUDA GPU", "cal1a partition": "is not the record's"}
        res.append(("C13 (B5 L159) verify_provenance: a laptop val npz with the pinned platform record, its block and "
                    "the pinned T4 gate passes; refused without the pin, without the block, for a T4 meta with a pin, "
                    "a wrong record hash, a meta naming another record, another GPU, another runtime or tolerance in "
                    "the record, a difference above 1e-4, an argmax change, an unpinned T4 gate, a gate whose runtime "
                    "is not the reference (its positive control with the reference runtime passes), another "
                    "readback, cal1a, a run outside the record, each for its own reason",
                    pc["accept"] is None and host_ok is None and all(v is not None for k, v in pc.items() if k != "accept")
                    and all(t in str(pc[k]) for k, t in txt.items()),
                    f"host_ok {host_ok} | " + " | ".join(f"{k}: {str(v)[-90:]}" for k, v in pc.items())))
        sha_pv = _rewrite_npz(pvb0, d / f"{b0}_val_platform.npz", meta_update={
            "gpu": lap, "readback": rb_lap, "gate_record_sha256": pgref["sha256"], "platform": blk})
        e_ok = {"path": (d / f"{b0}_val_platform.npz").as_posix(), "sha256": sha_pv, "gate_record": pgref,
                "platform_record": pref}
        lp = {"accept": why(lambda: load_npz_pinned(e_ok)),
              "no pin": why(lambda: load_npz_pinned({k: v for k, v in e_ok.items() if k != "platform_record"})),
              "T4 npz unchanged": why(lambda: load_npz_pinned(inp_p["models"][b0]["val"]))}

        def variant_v(n, e_new):
            obj = json.loads(json.dumps(inp_p))
            obj["models"][b0]["val"] = e_new
            vp, vsha = write_inputs(obj, f"inputs_v_{n}.json")
            return why(lambda: run(vp, vsha, d / f"out_v_{n}", sv_sha, B=B, mode="paper"))
        e2e = {"accept": variant_v("plat", e_ok),
               "no pin": variant_v("nopin", {k: v for k, v in e_ok.items() if k != "platform_record"})}
        same_rows = all((d / "out_v_plat" / a_ / "rows.csv").read_bytes() == (d / "out_paper_full" / a_ / "rows.csv")
                        .read_bytes() for a_ in ("primary_arm_p", "secondary_arm_d")) if e2e["accept"] is None else False
        cm_ok = {"model": "LC_s1", "partition": "cal1a", "prereg_sha256": pre["_sha256"], "checkpoint_sha256":
                 pre["pins"]["checkpoint_LC_s1"]["sha256"], "device": "cuda", "gpu": "Tesla T4",
                 "gate_record_sha256": "e" * 64}
        cm_lap = {**cm_ok, "gpu": lap, "platform": blk}
        res.append(("C13 site 7: g_match.check_meta is unchanged and accepts no non-T4 meta, so G matching never reads a "
                    "platform output: the T4 LC_s1 cal1a meta passes; a laptop meta with a platform block and the "
                    "laptop R2P1D_s1 val meta of the record's run are refused",
                    gm.check_meta(cm_ok, pre) == [] and len(gm.check_meta(cm_lap, pre)) == 1
                    and len(gm.check_meta({**pmeta, "prereg_sha256": pre["_sha256"]}, pre)) >= 2,
                    f"{gm.check_meta(cm_lap, pre)}"))
        res.append(("C13 (B5 L159) load_npz_pinned and run --mode paper: the platform npz with its pin is accepted and "
                    "gives rows.csv byte-equal to the T4 run of the same logits (no analysis computation changes); "
                    "without the pin it is refused; a T4 npz is accepted as before",
                    lp["accept"] is None and lp["no pin"] is not None and lp["T4 npz unchanged"] is None
                    and e2e["accept"] is None and e2e["no pin"] is not None and same_rows,
                    f"{lp} {e2e} rows equal {same_rows}"))
    sv_short = {"frozen_strengths": {"LOW": 1.0, "HIGH": 3.0}, "levels": {
        "LOW": {"reached_within_tol": True, "shortfall": None}, "HIGH": {"reached_within_tol": False, "shortfall": "7/20"}}}
    nan_iv = {"lo": float("nan"), "hi": float("nan"), "reason": "every replicate equals the point value"}
    fin_iv = {"lo": -0.01, "hi": 0.02, "reason": ""}
    c3u = {"fog_LOW": {**c3_extras(fin_iv, sv_short, "LOW")}, "fog_HIGH": {**c3_extras(nan_iv, sv_short, "HIGH")}}
    lists = c3_lists(c3u)
    res.append(("ARS-06: c3_lists reports an undefined interval with its reason and a matching shortfall with its "
                "level and s_v, apart from the verdict", lists == {
                    "C3_undefined_intervals": {"fog_HIGH": "every replicate equals the point value"},
                    "C3_matching_shortfalls": {"HIGH": {"s_v": 3.0, "shortfall": "7/20"}}}, f"{lists}"))
    res.append(("ARS-06: prereg.json analysis.c3_not_supported is the code's wording, and the old wording is gone",
                pre["analysis"]["c3_not_supported"] == C3_NOT_SUPPORTED
                and "follows the accuracy loss" not in C3_NOT_SUPPORTED))
    seg = interval_segments(0.5, 0.1, {"lo": 0.6, "hi": 0.7}, {"lo": 0.12, "hi": 0.2})
    seg_nan = interval_segments(0.5, 0.1, {"lo": float("nan"), "hi": 0.7}, {"lo": 0.0, "hi": 0.2})
    res.append(("ARS-07: a bar runs from the interval's lower to its upper endpoint even when the point lies outside "
                "it; a bar with an undefined endpoint is not drawn", seg == [((0.6, 0.1), (0.7, 0.1)),
                                                                           ((0.5, 0.12), (0.5, 0.2))]
                and seg_nan == [((0.5, 0.0), (0.5, 0.2))], f"{seg} {seg_nan}"))
    PTS_KW = {}
    return res


if __name__ == "__main__":
    sys.exit(main())
