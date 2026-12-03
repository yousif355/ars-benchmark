"""Calibration maps of SPEC-ARS-R1 (spec section 7; V38-A12 row A12-2; V38-A13 row A13-1), fitted on cal1a only.

Written with AI coding assistance on 2026-11-23 in SPEC-ARS-R1 micro-task A1a step 2e (task instruction
F:/HWID12_work/ars_rebuild/A1a/ars_A1a_task_instruction.md, sha256 e4bcaaff...9d76); by rule Q1 the researcher's code
written with AI assistance. Target path: rebuild/ars/calibration.py. Numerics only: no file is read or written here.

Inputs are clip logits z [n, 12] (float64 here), labels y [n] (class index of rebuild/hvt/model.py CLASS_NAMES) and,
where named, groups (source video), domains and clip embeddings. Every method returns an object with .fit_info and
.probs(z[, emb]) -> [n, 12] probabilities.

  raw      T = 1.
  T*       argmin over T of the mean NLL of softmax(z / T): bounded search on log T (scipy minimize_scalar, method
           "bounded", library default xatol 1e-05) within [log 0.05, log 20] (note 1 N2; the record
           rebuild/ars/prereg.json tstar.T_bounds, passed by the caller as T_bounds). An optimum within xatol of a
           bound is used and flagged (fit info "at_bound"); the caller counts and reports the flagged fits (N2).
  VS-R     restricted vector scaling (B5 L105 1c; A12-2, A13-1): z' = w * z + b; w, b fitted by mean NLL with
           L-BFGS (scipy L-BFGS-B, library defaults), start w = 1 / T*, b = 0, only for the classes present in the
           fitting labels; every absent class keeps w = 1 / T*, b = 0 (the T* map).
  DIR      Dirichlet calibration with ODIR (Kull et al., NeurIPS 2019): z' = W log softmax(z) + b; loss = mean NLL
           + lam / (K (K - 1)) * sum_{i != j} W_ij^2 + lam / K * sum_j b_j^2 (one lambda for the off-diagonal and
           the intercept terms, spec L46); start W = I / T*, b = 0 (the T*-equivalent map: softmax(log softmax(z) /
           T*) = softmax(z / T*)); the row and the column of every absent class stay at that map (W_rr = 1 / T*,
           other entries of row r and column r 0, b_r = 0). lambda from LAMBDA_GRID (9 values 1e-4 to 1e4, spec
           L46) by grouped 5-fold cross-validation (sklearn GroupKFold over the source groups; mean held-out NLL
           over the five folds; ties to the larger lambda); refit on all clips with the chosen lambda.
  MD-TS    multi-domain temperature scaling (Yu, Bates, Ma and Jordan, NeurIPS 2022, Algorithm 1): T*_d per domain
           (the T* search above on the clips of domain d); ordinary least squares, without regularisation, of
           T*_d on [1, e] over all clips of all domains (e = the clip embedding, the mean of the window
           penultimate vectors); at evaluation T(clip) = [1, e] @ beta; T <= 0 is counted and replaced by T* for
           that clip (spec L47).
  PTS      parameterized temperature scaling (Tomani, Cremers and Buettner, ECCV 2022), a PyTorch transcription of
           the authors' TensorFlow code github.com/tochris/pts-uncertainty, pts_calibrator.py at commit
           a4ba1440a77d6a189d2013cee275f60829836225 (A1a3R-7: read in part 1 without an archive, and read again
           once in part 3 and archived, below; the branch and commit date of part 1's text are not in the archived
           file and are not stated): logits clipped to [-100, 100] (tune/calibrate clip=1e2); input the logits sorted in
           decreasing order, top k; nlayers Dense(n_nodes, relu) with an L2 kernel penalty weight_decay * sum w^2
           (Keras regularizers.l2) on the hidden kernels only; Dense(1) output; temperature = |t| clipped to
           [1e-12, 1e12]; probabilities softmax(z / T) of the unsorted clipped logits; loss = mean squared error
           between the one-hot label and the probabilities (Keras MeanSquaredError: mean over classes and batch)
           plus the L2 penalty; Adam(lr) with the Keras defaults beta_1 0.9, beta_2 0.999, epsilon 1e-7; Glorot
           uniform kernels and zero biases (Keras Dense defaults); minibatches of batch_size drawn from a fresh
           permutation every pass (Keras fit shuffle=True), the last partial batch kept. Spec settings (L48): k 10,
           2 hidden layers of 5 units, lr 0.00005, batch 1000 (the whole set if smaller), 100,000 steps. N2:
           weight_decay 0 (the authors' code sets none) and five fitting seeds 20261130 to 20261134 (PTSFive; the
           reported metric is the mean over the five fits with their minimum and maximum).
           Known differences from the Keras original, stated (review A1aR-22; from the library definitions, not
           measured): this port computes in float64 (Keras float32 by default); torch.optim.Adam adds epsilon to
           sqrt(v_hat) while Keras Adam adds epsilon_hat to sqrt(v) inside the bias-corrected step, so the two
           updates differ slightly for the same epsilon.
           A1a part 3 (B5 L114 3a; hostile review A1a2R-9): the source was read once on 2026-11-23 05:07 UTC from
           raw.githubusercontent.com/tochris/pts-uncertainty/<commit above>/pts_calibrator.py (HTTP 200, 4,067 B) and
           archived outside the repository as F:/HWID12_work/ars_rebuild/A1a/pts_source/pts_calibrator.py, sha256
           01833b83d00d59dad662ce1a9b19112ce3e3cc7f21401dee5dba08cc72631974 (PTS_CODE source_sha256). Line check
           of this port against it: sort descending and top k (source L44-L49), nlayers Dense(n_nodes, relu) with
           kernel_regularizer l2(weight_decay) on the hidden layers only (L51-L53), Dense(1) without activation
           (L55), abs (L56), clip [1e-12, 1e12] and softmax of the logits over the temperature (L57-L58), Adam(lr)
           and MeanSquaredError (L62-L64), logits clipped to [-clip, clip] with clip 1e2 before fit and before
           predict (L84, L103): equal. weight_decay is a constructor argument without a default (L11, L41): the
           file sets no value (N2). Not in the file, so taken from the library defaults: the Adam betas and
           epsilon, the Dense initialisers and fit's shuffle. The file trains by epochs (L86); the spec fixes
           100,000 steps (L48), and this port counts steps.
The comparison of methods is reported on the classes present in the fitting partition (A12-2); that is the analysis'
job, not this module's.
A1a part 2 (note 1 N2, N5; hostile review A1aR-6, -7, -11, -16, -17, -18, -22, -23): every fitting class takes
fitted_on, which must be "cal1a" (RG-04), and expect_absent, the class indices that must be absent from the fitting
labels (the three rare classes on cal1a; None in synthetic tests); a fit that does not converge is kept and flagged
("converged": False in fit_info), and every result computed with it carries the flag (the analysis' job); MD-TS
returns the count of non-positive temperatures with the temperatures; argmax_changes counts the clips whose argmax a
map changes (RG-13). The deterministic fits (T*, VS-R, DIR with its CV, MD-TS OLS) are fitted once (N2).
"""
from __future__ import annotations

import math

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import log_softmax, logsumexp, softmax

K = 12
LAMBDA_GRID = tuple(10.0 ** e for e in range(-4, 5))      # 9 values, 1e-4 .. 1e4 (spec L46)
N_FOLDS = 5                                               # spec L46
PTS_SPEC = {"top_k": 10, "nlayers": 2, "n_nodes": 5, "lr": 5e-5, "batch_size": 1000, "steps": 100_000}   # spec L48
PTS_CODE = {"repo": "github.com/tochris/pts-uncertainty", "file": "pts_calibrator.py",
            "commit": "a4ba1440a77d6a189d2013cee275f60829836225",
            "source_sha256": "01833b83d00d59dad662ce1a9b19112ce3e3cc7f21401dee5dba08cc72631974",
            "logit_clip": 1e2, "t_clip": (1e-12, 1e12),
            "adam": {"beta_1": 0.9, "beta_2": 0.999, "epsilon": 1e-7}, "hidden_activation": "relu",
            "positivity": "abs"}
XATOL = 1e-5                                              # scipy minimize_scalar bounded: library default
FITTED_ON = "cal1a"                                       # RG-04, spec section 7: every map is fitted on cal1a


class TempError(Exception):
    pass


def check_fit_args(fitted_on: str, y: np.ndarray, expect_absent) -> list[int]:
    """RG-04 (A1aR-18): fitted_on must be "cal1a". A1aR-17: if expect_absent is given, the classes absent from y must
    be exactly those indices (the three rare classes on cal1a). Returns the present classes."""
    if fitted_on != FITTED_ON:
        raise TempError(f"fitted_on {fitted_on!r}: calibration maps are fitted on {FITTED_ON} only (RG-04)")
    pres = present_classes(y)
    if expect_absent is not None:
        absent = sorted(set(range(K)) - set(pres))
        if absent != sorted(int(c) for c in expect_absent):
            raise TempError(f"absent classes {absent} != expected {sorted(expect_absent)} (A13-1)")
    return pres


def nll(z: np.ndarray, y: np.ndarray) -> float:
    return float(-(log_softmax(z, axis=1)[np.arange(len(y)), y]).mean())


def present_classes(y: np.ndarray) -> list[int]:
    return sorted(set(int(c) for c in y))


# ---------------------------------------------------------------- T*
def fit_temperature(z: np.ndarray, y: np.ndarray, T_bounds: tuple[float, float]) -> tuple[float, dict]:
    """(T, info): the bounded search on log T within [log T_lo, log T_hi]; info["at_bound"] is "lower", "upper" or
    None (N2: an optimum within XATOL of a bound is used and flagged, never refused)."""
    lo, hi = (math.log(float(v)) for v in T_bounds)
    if not lo < hi:
        raise TempError(f"bounds {T_bounds} are not increasing")
    r = minimize_scalar(lambda lt: nll(z / math.exp(lt), y), bounds=(lo, hi), method="bounded",
                        options={"xatol": XATOL})
    if not r.success:  # pyright: ignore[reportAttributeAccessIssue]
        raise TempError(f"T* search failed: {r.message}")  # pyright: ignore[reportAttributeAccessIssue]
    lt = float(r.x)  # pyright: ignore[reportAttributeAccessIssue]
    at = "lower" if lt - lo <= XATOL else ("upper" if hi - lt <= XATOL else None)
    return math.exp(lt), {"T": math.exp(lt), "log_T": lt, "T_bounds": [float(v) for v in T_bounds], "xatol": XATOL,
                          "at_bound": at, "n": int(len(y)),
                          "nll": float(r.fun)}  # pyright: ignore[reportAttributeAccessIssue]


class Raw:
    name = "raw"

    def __init__(self):
        self.fit_info = {"T": 1.0}

    def probs(self, z, emb=None):
        return softmax(z, axis=1)


class TStar:
    name = "tstar"

    def __init__(self, z, y, T_bounds, fitted_on: str, expect_absent=None):
        check_fit_args(fitted_on, y, expect_absent)
        self.T, info = fit_temperature(z, y, T_bounds)
        self.fit_info = {**info, "fitted_on": fitted_on, "converged": True,
                         "flagged_at_bound": info["at_bound"] is not None}

    def probs(self, z, emb=None):
        return softmax(z / self.T, axis=1)


# ---------------------------------------------------------------- restricted vector scaling
class VectorScaling:
    name = "vs_restricted"

    def __init__(self, z, y, t_star: float, fitted_on: str, expect_absent=None):
        self.present = check_fit_args(fitted_on, y, expect_absent)
        m = len(self.present)
        w0 = np.full(K, 1.0 / t_star)
        b0 = np.zeros(K)
        idx = np.array(self.present)

        def unpack(theta):
            w, b = w0.copy(), b0.copy()
            w[idx], b[idx] = theta[:m], theta[m:]
            return w, b

        def f(theta):
            w, b = unpack(theta)
            zz = z * w + b
            ls = log_softmax(zz, axis=1)
            p = np.exp(ls)
            loss = -ls[np.arange(len(y)), y].mean()
            g = p.copy()
            g[np.arange(len(y)), y] -= 1.0
            g /= len(y)
            gw, gb = (g * z).sum(0), g.sum(0)
            return loss, np.concatenate([gw[idx], gb[idx]])

        r = minimize(f, np.concatenate([w0[idx], b0[idx]]), jac=True, method="L-BFGS-B")
        self.w, self.b = unpack(r.x)
        self.fit_info = {"present": self.present, "absent_kept_at_tstar": [c for c in range(K) if c not in idx],
                         "t_star": t_star, "converged": bool(r.success), "message": str(r.message),
                         "w": self.w.tolist(), "b": self.b.tolist(), "fitted_on": fitted_on}

    def probs(self, z, emb=None):
        return softmax(z * self.w + self.b, axis=1)


# ---------------------------------------------------------------- Dirichlet ODIR
def _dir_fit(lp, y, t_star, present, lam, start=None):
    """Fit W, b on log-probabilities lp; free entries: rows and columns of present classes (diag included)."""
    pres = np.array(present)
    free = np.zeros((K, K), bool)
    free[np.ix_(pres, pres)] = True
    W0 = np.eye(K) / t_star
    b0 = np.zeros(K)
    off = ~np.eye(K, dtype=bool)
    fb = np.zeros(K, bool)
    fb[pres] = True
    nW = int(free.sum())

    def unpack(theta):
        W, b = W0.copy(), b0.copy()
        W[free] = theta[:nW]
        b[fb] = theta[nW:]
        return W, b

    def f(theta):
        W, b = unpack(theta)
        zz = lp @ W.T + b
        ls = log_softmax(zz, axis=1)
        p = np.exp(ls)
        n = len(y)
        loss = -ls[np.arange(n), y].mean()
        loss += lam / (K * (K - 1)) * float((W[off] ** 2).sum()) + lam / K * float((b ** 2).sum())
        g = p.copy()
        g[np.arange(n), y] -= 1.0
        g /= n
        gW = g.T @ lp + 2.0 * lam / (K * (K - 1)) * (W * off)
        gb = g.sum(0) + 2.0 * lam / K * b
        return loss, np.concatenate([gW[free], gb[fb]])

    theta0 = np.concatenate([W0[free], b0[fb]]) if start is None else start
    r = minimize(f, theta0, jac=True, method="L-BFGS-B")
    W, b = unpack(r.x)
    return W, b, bool(r.success), str(r.message)


def _dir_probs(z, W, b):
    return softmax(log_softmax(z, axis=1) @ W.T + b, axis=1)


class Dirichlet:
    name = "dirichlet_odir"

    def __init__(self, z, y, groups, t_star: float, fitted_on: str, expect_absent=None, lambdas=LAMBDA_GRID,
                 n_folds=N_FOLDS):
        from sklearn.model_selection import GroupKFold
        self.present = check_fit_args(fitted_on, y, expect_absent)
        lp = log_softmax(z, axis=1)
        groups = np.asarray(groups)
        cv, cv_nonconverged = [], []
        folds = list(GroupKFold(n_splits=n_folds).split(lp, y, groups))
        for lam in lambdas:
            losses, nc = [], 0
            for tr, te in folds:
                # A13-1 (review A1aR-5): a class absent from the training fold keeps the T* map in that fold's fit
                W, b, ok_f, _ = _dir_fit(lp[tr], y[tr], t_star, present_classes(y[tr]), lam)
                nc += int(not ok_f)
                losses.append(nll(log_softmax(lp[te] @ W.T + b, axis=1), y[te]))
            cv.append(float(np.mean(losses)))
            cv_nonconverged.append(nc)
        fold_counts = [np.bincount(y[tr], minlength=K).tolist() for tr, _ in folds]
        best = min(cv)
        chosen = max(lam for lam, v in zip(lambdas, cv) if v == best)          # ties to the larger lambda
        self.lam = chosen
        self.W, self.b, ok, msg = _dir_fit(lp, y, t_star, self.present, chosen)
        self.fit_info = {"present": self.present, "t_star": t_star, "lambda_grid": list(lambdas),
                         "cv_mean_nll": cv, "lambda": chosen, "n_folds": n_folds,
                         "fold_sizes": [int(len(te)) for _, te in folds], "fold_train_class_counts": fold_counts,
                         "fold_train_absent": [[c for c in range(K) if cnt[c] == 0] for cnt in fold_counts],
                         "cv_nonconverged_folds": cv_nonconverged, "converged": ok, "message": msg,
                         "fitted_on": fitted_on}

    def probs(self, z, emb=None):
        return _dir_probs(z, self.W, self.b)


# ---------------------------------------------------------------- MD-TS
class MultiDomainTS:
    name = "md_ts"

    def __init__(self, z, y, emb, domains, t_star: float, T_bounds, fitted_on: str):
        check_fit_args(fitted_on, y, None)          # per-domain class sets differ; the pooled set is checked by T*
        domains = np.asarray(domains)
        self.t_star = t_star
        self.domain_T, flagged = {}, {}
        for d in sorted(set(domains.tolist())):
            m = domains == d
            self.domain_T[d], info = fit_temperature(z[m], y[m], T_bounds)
            if info["at_bound"] is not None:
                flagged[str(d)] = info["at_bound"]
        target = np.array([self.domain_T[d] for d in domains], np.float64)
        X = np.hstack([np.ones((len(emb), 1)), np.asarray(emb, np.float64)])
        self.beta, _, rank, _ = np.linalg.lstsq(X, target, rcond=None)
        # review A1aR-23: the embedding is a LayerNorm output (encoder.norm), whose coordinates satisfy one linear
        # relation sum_i (h_i - beta_i) / gamma_i = 0, so [1, h] has rank at most 256 of 257 columns; lstsq returns
        # the minimum-norm coefficients: the fitted temperatures are unique, the coefficients are not
        self.fit_info = {"domain_T": {str(k): v for k, v in self.domain_T.items()}, "rank": int(rank),
                         "n_coef": int(X.shape[1]), "n": int(len(y)), "t_star": t_star,
                         "T_bounds": [float(v) for v in T_bounds], "domains_at_bound": flagged,
                         "n_domains_at_bound": len(flagged), "fitted_on": fitted_on, "converged": True,
                         "rank_note": "LayerNorm output: rank <= n_coef - 1 by construction; fitted values unique"}

    def temperatures(self, emb) -> tuple[np.ndarray, int]:
        """(T per clip, count of predictions <= 0 replaced by T*) (spec L47; A1aR-23: the count is returned)."""
        X = np.hstack([np.ones((len(emb), 1)), np.asarray(emb, np.float64)])
        t = X @ self.beta
        bad = t <= 0
        return np.where(bad, self.t_star, t), int(bad.sum())

    def probs(self, z, emb=None):
        return self.probs_count(z, emb)[0]

    def probs_count(self, z, emb):
        if emb is None:
            raise TempError("MD-TS needs the clip embeddings")
        t, n_bad = self.temperatures(emb)
        return softmax(z / t[:, None], axis=1), n_bad


# ---------------------------------------------------------------- PTS
class PTS:
    name = "pts"

    def __init__(self, z, y, weight_decay: float, seed: int, fitted_on: str, top_k=PTS_SPEC["top_k"],
                 nlayers=PTS_SPEC["nlayers"], n_nodes=PTS_SPEC["n_nodes"], lr=PTS_SPEC["lr"],
                 batch_size=PTS_SPEC["batch_size"], steps=PTS_SPEC["steps"]):
        import torch
        check_fit_args(fitted_on, y, None)
        torch.manual_seed(int(seed))
        g = torch.Generator().manual_seed(int(seed))
        self.top_k, self.clip = top_k, PTS_CODE["logit_clip"]
        layers, width = [], top_k
        for _ in range(nlayers):
            lin = torch.nn.Linear(width, n_nodes, dtype=torch.float64)
            torch.nn.init.xavier_uniform_(lin.weight, generator=g)
            torch.nn.init.zeros_(lin.bias)
            layers += [lin, torch.nn.ReLU()]
            width = n_nodes
        out = torch.nn.Linear(width, 1, dtype=torch.float64)
        torch.nn.init.xavier_uniform_(out.weight, generator=g)
        torch.nn.init.zeros_(out.bias)
        self.net = torch.nn.Sequential(*layers, out)
        self.hidden = [m for m in layers if isinstance(m, torch.nn.Linear)]
        a = PTS_CODE["adam"]
        opt = torch.optim.Adam(self.net.parameters(), lr=lr, betas=(a["beta_1"], a["beta_2"]), eps=a["epsilon"])
        zt = torch.from_numpy(np.clip(z, -self.clip, self.clip)).to(torch.float64)
        oh = torch.nn.functional.one_hot(torch.from_numpy(np.asarray(y, np.int64)), K).to(torch.float64)
        n = len(y)
        bs = min(int(batch_size), n)
        perm, pos, losses = torch.randperm(n, generator=g), 0, []
        for step in range(int(steps)):
            if pos >= n:
                perm, pos = torch.randperm(n, generator=g), 0
            idx = perm[pos:pos + bs]
            pos += bs
            p = self._probs_t(zt[idx])
            loss = ((p - oh[idx]) ** 2).mean() + weight_decay * sum((m.weight ** 2).sum() for m in self.hidden)
            opt.zero_grad()
            loss.backward()
            opt.step()
            if step % 1000 == 0 or step == steps - 1:
                losses.append([step, float(loss.detach())])
        self.fit_info = {"code": PTS_CODE, "top_k": top_k, "nlayers": nlayers, "n_nodes": n_nodes, "lr": lr,
                         "batch_size": bs, "steps": int(steps), "weight_decay": weight_decay, "seed": int(seed),
                         "loss_trace": losses, "fitted_on": fitted_on, "converged": None,
                         "converged_note": "fixed step count (spec L48); no convergence check"}

    def _temperature_t(self, zt):
        import torch
        top = torch.sort(zt, dim=1, descending=True).values[:, :self.top_k]
        lo, hi = PTS_CODE["t_clip"]
        return torch.clamp(torch.abs(self.net(top)), lo, hi)

    def _probs_t(self, zt):
        import torch
        return torch.softmax(zt / self._temperature_t(zt), dim=1)

    def temperatures(self, z):
        import torch
        with torch.no_grad():
            zt = torch.from_numpy(np.clip(z, -self.clip, self.clip)).to(torch.float64)
            return self._temperature_t(zt).numpy()[:, 0]

    def probs(self, z, emb=None):
        import torch
        with torch.no_grad():
            zt = torch.from_numpy(np.clip(z, -self.clip, self.clip)).to(torch.float64)
            return self._probs_t(zt).numpy()


class PTSFive:
    """N2: one PTS fit per seed (the record's five seeds); probs_each gives the five probability sets, from which the
    analysis reports the mean metric with its minimum and maximum."""
    name = "pts"

    def __init__(self, z, y, weight_decay: float, seeds, fitted_on: str, **kw):
        self.fits = [PTS(z, y, weight_decay, int(s), fitted_on, **kw) for s in seeds]
        self.fit_info = {"seeds": [int(s) for s in seeds], "fits": [f.fit_info for f in self.fits],
                         "fitted_on": fitted_on, "report": "mean over the fits, with their minimum and maximum (N2)"}

    def probs_each(self, z):
        return [f.probs(z) for f in self.fits]


def argmax_changes(z: np.ndarray, probs: np.ndarray) -> int:
    """RG-13: the number of clips whose argmax under the map differs from the argmax of the raw logits."""
    return int((np.asarray(z).argmax(1) != np.asarray(probs).argmax(1)).sum())


def logsumexp_check(z):
    """Numerical guard used by the tests: finite log-normaliser for every row."""
    return bool(np.isfinite(logsumexp(z, axis=1)).all())
