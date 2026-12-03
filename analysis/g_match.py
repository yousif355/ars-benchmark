"""G matching of SPEC-ARS-R1 on cal1a (spec section 4, L31; A1a step 2f): choose and freeze the three strengths s_v
before any val G cell is read.

Written with AI coding assistance on 2026-11-23 in SPEC-ARS-R1 micro-task A1a step 2f (task instruction
F:/HWID12_work/ars_rebuild/A1a/ars_A1a_task_instruction.md, sha256 e4bcaaff...9d76); exact arithmetic and the run path
added in A1a part 2 (task instruction ars_A1a2_task_instruction.md, sha256 5bb314b4...d19f; note 1 N1, N5; hostile
review A1aR-2 (e), -12, -13); by rule Q1 the researcher's code written with AI assistance. Target path:
rebuild/ars/g_match.py. NOT RUN on real data in A1a.

Rule (spec L31): for each severity v in {LOW, MEDIUM, HIGH}, target_v = mean of the clean-minus-perturbed accuracy
drops of fog v and motion_blur v of LC_s1 on cal1a; s_v = argmin over the grid {0.5, ..., 3.0} of |drop_G(s) -
target_v|, ties to the smaller s; if no grid value is within 0.02 of target_v (min |drop_G(s) - target_v| > 0.02),
s_v = the largest s (3.0) and the shortfall target_v - drop_G(3.0) is reported (N5: confirmed as written, including
the case where s = 0.5 already overshoots). Accuracy = correct clips / clips of cal1a, the argmax of the pooled clip
logits against the label (no calibration stage enters). A1aR-12: every accuracy, drop, target and difference is an
exact fraction (fractions.Fraction of integer counts; 0.02 = 1/50), so ties and the 0.02 test are exact; floats are
written next to the fractions for reading only.
Arm: N1, the record's primary arm (prereg.json arms.primary, p).
Inputs of run: the cal1a clip-logit npz of infer.py for LC_s1 (meta model LC_s1, partition cal1a) with its sha256
(--expect-sha256); cells v00, the fog and motion_blur versions (from make_synthetic.VERSIONS: asserted, not assumed)
and g05 .. g30. Output: one JSON record (new file, header first) with every count, fraction, target, difference and
the three frozen strengths, and the input sha256; the record's sha256 is printed and is the value analyze.py
--sv-sha256 must be given (analyze reads the val G cells of these strengths only).
A1a part 3 (hostile review A1a2R-17; B5 L114 1a): the input meta must name the current prereg record, the pinned
LC_s1 checkpoint sha256, a CUDA T4 device and a gate record sha256 (check_meta); any mismatch is a STOP.
A1d (B5 L116 1a; second-eye review ARS-02, ARS-05): before any count, the input's clip ids must be exactly the
registered cal1a sequence and its targets the registered labels (common.verify_partition, the routine analyze.py uses),
and the input must be bound to its gate record, given by --gate-record with its sha256 (--gate-record-sha256), and to
the LC_s1 checkpoint pin (common.verify_provenance); the record names the gate record's sha256.
"""
from __future__ import annotations

import argparse
import json
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
REPO = _HERE.parents[1]
for p in (_HERE, REPO / "rebuild" / "synth", REPO):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import common as cm  # noqa: E402  # pyright: ignore[reportMissingImports]
import geo_control as geo  # noqa: E402  # pyright: ignore[reportMissingImports]

TOL = Fraction(1, 50)                        # spec L31: 0.02
SEVERITIES = ("LOW", "MEDIUM", "HIGH")
CODE_RELS = ("rebuild/ars/g_match.py", "rebuild/ars/geo_control.py", "rebuild/synth/make_synthetic.py")


class MatchError(Exception):
    pass


def g_cell(s: float) -> str:
    return f"g{int(round(s * 10)):02d}"


def correct_count(logits: np.ndarray, y: np.ndarray) -> int:
    return int((np.asarray(logits).argmax(1) == np.asarray(y)).sum())


def match(n: int, k_clean: int, k_fog: dict, k_mb: dict, k_g: dict) -> dict:
    """Integer correct counts over n clips: k_fog, k_mb severity -> count; k_g: s -> count (s in geo.GRID)."""
    if sorted(k_g) != sorted(geo.GRID):
        raise MatchError(f"G strengths {sorted(k_g)} != grid {geo.GRID}")
    acc = lambda k: Fraction(int(k), int(n))  # noqa: E731
    clean = acc(k_clean)
    drop_g = {s: clean - acc(k_g[s]) for s in geo.GRID}
    out = {"n": int(n), "correct_clean": int(k_clean), "accuracy_clean": str(clean), "accuracy_clean_float":
           float(clean), "drop_G": {str(s): str(d) for s, d in drop_g.items()},
           "drop_G_float": {str(s): float(d) for s, d in drop_g.items()}, "levels": {}}
    for v in SEVERITIES:
        df, dm = clean - acc(k_fog[v]), clean - acc(k_mb[v])
        target = (df + dm) / 2
        diffs = {s: abs(drop_g[s] - target) for s in geo.GRID}
        best = min(diffs.values())
        s_v = min(s for s in geo.GRID if diffs[s] == best)                 # ties to the smaller s (exact)
        reached = best <= TOL
        if not reached:
            s_v = max(geo.GRID)
        out["levels"][v] = {"target": str(target), "target_float": float(target), "drop_fog": str(df),
                            "drop_motion_blur": str(dm), "correct_fog": int(k_fog[v]), "correct_motion_blur":
                            int(k_mb[v]), "abs_diff": {str(s): str(d) for s, d in diffs.items()},
                            "s": s_v, "reached_within_tol": reached,
                            "shortfall": None if reached else str(target - drop_g[max(geo.GRID)]),
                            "shortfall_float": None if reached else float(target - drop_g[max(geo.GRID)])}
    out["frozen_strengths"] = {v: out["levels"][v]["s"] for v in SEVERITIES}
    return out


def check_meta(meta: dict, pre: dict) -> list[str]:
    """Why the input meta does not qualify (empty = it does): A1a2R-17 and B5 L114 1a."""
    why = []
    if meta.get("model") != "LC_s1" or meta.get("partition") != "cal1a":
        why.append(f"meta model {meta.get('model')!r} partition {meta.get('partition')!r}; G matching reads LC_s1 on "
                   "cal1a only (spec L31)")
    if meta.get("prereg_sha256") != pre["_sha256"]:
        why.append("meta prereg_sha256 is not the current prereg record")
    if meta.get("checkpoint_sha256") != pre["pins"]["checkpoint_LC_s1"]["sha256"]:
        why.append(f"meta checkpoint_sha256 {meta.get('checkpoint_sha256')!r} is not the LC_s1 pin")
    if not str(meta.get("device", "")).startswith("cuda") or "T4" not in str(meta.get("gpu", "")) \
            or not meta.get("gate_record_sha256"):
        why.append(f"meta device {meta.get('device')!r} gpu {meta.get('gpu')!r}: not computed on the T4 behind a gate "
                   "record (B5 L114 1a)")
    return why


def versions_of(condition: str) -> dict:
    import make_synthetic as ms  # noqa: E402  # pyright: ignore[reportMissingImports]
    got = {v["severity"]: int(v["version"]) for v in ms.VERSIONS if v["condition"] == condition}
    if sorted(got) != sorted(SEVERITIES):
        raise MatchError(f"make_synthetic.VERSIONS: {condition} severities {sorted(got)}")
    return got


def cmd_run(a) -> int:
    pre = cm.load_prereg()
    arm = pre["arms"]["primary"]
    path = cm.refuse_path(a.logits)
    cm.check_pin(path, a.expect_sha256, "LC_s1 cal1a logits")
    out = cm.refuse_path(a.out)
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["meta_json"]))
        why = check_meta(meta, pre)
        if why:
            raise MatchError(f"{path}: {why}")
        arrays = {"meta": meta, "clip_id": z["clip_id"], "target": z["target"]}
        cm.verify_partition(arrays, "cal1a", pre, f"LC_s1 cal1a {path}")                # ARS-02: ids and targets
        cm.verify_provenance("LC_s1", meta, {"path": path.as_posix(), "gate_record": {             # ARS-05
            "path": cm.refuse_path(a.gate_record).as_posix(), "sha256": a.gate_record_sha256}}, pre)
        y = z["target"]
        fog, mb = versions_of("fog"), versions_of("motion_blur")
        cells = ["v00"] + [f"v{fog[v]:02d}" for v in SEVERITIES] + [f"v{mb[v]:02d}" for v in SEVERITIES] + \
            [g_cell(s) for s in geo.GRID]
        missing = [c for c in cells if f"{c}_logits_{arm}" not in z.files]
        if missing:
            raise MatchError(f"{path}: cells {missing} missing for arm {arm}")
        k = {c: correct_count(z[f"{c}_logits_{arm}"], y) for c in cells}
    body = match(len(y), k["v00"], {v: k[f"v{fog[v]:02d}"] for v in SEVERITIES},
                 {v: k[f"v{mb[v]:02d}"] for v in SEVERITIES}, {s: k[g_cell(s)] for s in geo.GRID})
    rec = {"record": "SPEC-ARS-R1 frozen G strengths s_v (spec section 4 L31), written before any val G cell is read",
           "status": cm.STATUS, "arm": arm, "model": "LC_s1", "partition": "cal1a",
           "input": {"path": path.as_posix(), "sha256": a.expect_sha256, "checkpoint_sha256":
                     meta.get("checkpoint_sha256"), "gate_record_sha256": a.gate_record_sha256},
           "prereg_sha256": pre["_sha256"],
           "versions": {"fog": fog, "motion_blur": mb}, **body,
           "frozen_g_cells": {v: g_cell(body["frozen_strengths"][v]) for v in SEVERITIES}}
    header = cm.header_lines(Path(__file__), None, CODE_RELS, notes=("G matching on cal1a (spec L31; N1 arm p)",))
    sha = cm.write_json(out, header, rec)
    print(f"s_v {rec['frozen_strengths']}; record {out} sha256 {sha}")
    return 0


def selftest() -> int:
    res = []

    def check(name, ok, detail=""):
        res.append(bool(ok))
        print(("PASS " if ok else "FAIL ") + name + (f" ({detail})" if detail else ""))
    n = 400
    g = {s: 360 - int(20 * s) for s in geo.GRID}                       # drop_G(s) = 20 s / 400 = 0.05 s exactly
    r = match(n, 360, {"LOW": 340, "MEDIUM": 320, "HIGH": 300}, {"LOW": 340, "MEDIUM": 320, "HIGH": 300}, g)
    check("exact targets 0.05, 0.10, 0.15 -> s 1.0, 2.0, 3.0",
          r["frozen_strengths"] == {"LOW": 1.0, "MEDIUM": 2.0, "HIGH": 3.0})
    r = match(n, 360, {"LOW": 345, "MEDIUM": 320, "HIGH": 320}, {"LOW": 345, "MEDIUM": 320, "HIGH": 320}, g)
    check("exact tie (target 0.0375 between drops 0.025 and 0.05) -> smaller s 0.5",
          r["frozen_strengths"]["LOW"] == 0.5 and r["levels"]["LOW"]["abs_diff"]["0.5"]
          == r["levels"]["LOW"]["abs_diff"]["1.0"] == "1/80")
    r = match(n, 360, {"LOW": 340, "MEDIUM": 320, "HIGH": 160}, {"LOW": 340, "MEDIUM": 320, "HIGH": 160}, g)
    check("target 0.5 out of reach -> s 3.0, shortfall 7/20 reported",
          r["frozen_strengths"]["HIGH"] == 3.0 and not r["levels"]["HIGH"]["reached_within_tol"]
          and r["levels"]["HIGH"]["shortfall"] == "7/20")
    r = match(n, 360, {"LOW": 340, "MEDIUM": 320, "HIGH": 292}, {"LOW": 340, "MEDIUM": 320, "HIGH": 292}, g)
    check("minimum difference exactly 0.02 counts as reached (target 0.17, drop_G(3.0) 0.15 -> 1/50)",
          r["levels"]["HIGH"]["reached_within_tol"] and r["frozen_strengths"]["HIGH"] == 3.0
          and r["levels"]["HIGH"]["abs_diff"]["3.0"] == "1/50" and r["levels"]["HIGH"]["shortfall"] is None)
    r = match(n, 360, {"LOW": 340, "MEDIUM": 320, "HIGH": 291}, {"LOW": 340, "MEDIUM": 320, "HIGH": 291}, g)
    check("minimum difference 0.0225 (> 0.02) is not reached; s 3.0 with shortfall 9/400",
          not r["levels"]["HIGH"]["reached_within_tol"] and r["levels"]["HIGH"]["shortfall"] == "9/400")
    g2 = {s: 300 for s in geo.GRID}                                     # drop 0.15 at every s; target 0.05
    r = match(n, 360, {"LOW": 340, "MEDIUM": 320, "HIGH": 300}, {"LOW": 340, "MEDIUM": 320, "HIGH": 300}, g2)
    check("overshoot at s = 0.5 by more than 0.02 -> s 3.0 (N5, literal to spec L31), negative shortfall",
          r["frozen_strengths"]["LOW"] == 3.0 and Fraction(r["levels"]["LOW"]["shortfall"]) < 0)
    try:
        match(n, 360, {}, {}, {0.5: 360})
        check("incomplete grid refused", False)
    except MatchError:
        check("incomplete grid refused", True)
    pre = cm.load_prereg()
    ok = {"model": "LC_s1", "partition": "cal1a", "prereg_sha256": pre["_sha256"], "checkpoint_sha256":
          pre["pins"]["checkpoint_LC_s1"]["sha256"], "device": "cuda", "gpu": "Tesla T4", "gate_record_sha256": "e" * 64}
    bad = {"prereg": {**ok, "prereg_sha256": "0" * 64}, "checkpoint": {**ok, "checkpoint_sha256": "0" * 64},
           "cpu": {**ok, "device": "cpu", "gpu": None}, "no gate": {**ok, "gate_record_sha256": None},
           "model": {**ok, "model": "LC_s2"}}
    check("check_meta: the pinned meta passes; another prereg record, checkpoint, a CPU device, no gate record or "
          "another model is refused (A1a2R-17, B5 L114 1a)", check_meta(ok, pre) == []
          and all(len(check_meta(mm, pre)) == 1 for mm in bad.values()))
    ids, y = cm.registered_partition(REPO, "cal1a", pre)                      # A1d, ARS-02 (the shared routine)
    good = {"meta": {"partition": "cal1a"}, "clip_id": np.array(ids), "target": y}
    sw = np.array(ids)
    sw[[0, 1]] = sw[[1, 0]]
    ty = np.array(y)
    ty[[0, 1]] = ty[[1, 0]]
    alt = np.array(y)
    alt[0] = (alt[0] + 1) % 12
    vids = cm.read_list(REPO, "val")[:len(ids)]
    cases = {"swapped ids": {**good, "clip_id": sw, "target": ty}, "one altered target": {**good, "target": alt},
             "val ids tagged cal1a": {**good, "clip_id": np.array(vids)}, "tag val": {**good, "meta": {"partition":
                                                                                                    "val"}}}
    got = {}
    for k, arr in cases.items():
        try:
            cm.verify_partition(arr, "cal1a", pre, k)
            got[k] = "passed"
        except cm.ArsError:
            got[k] = "refused"
    try:
        cm.verify_partition(good, "cal1a", pre, "registered")
        ok_good = True
    except cm.ArsError:
        ok_good = False
    check("verify_partition: the registered cal1a ids and labels pass; swapped ids, one altered target, val ids "
          "tagged cal1a and another partition tag are refused (ARS-02)", ok_good
          and set(got.values()) == {"refused"}, f"{got}")
    f, m = versions_of("fog"), versions_of("motion_blur")
    check("fog and motion_blur versions read from make_synthetic.VERSIONS", sorted(f.values()) == [1, 2, 3]
          and len(m) == 3, f"fog {f}, motion_blur {m}")
    print(f"{sum(res)}/{len(res)} passed")
    return 0 if all(res) else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="SPEC-ARS-R1 G matching on cal1a")
    ap.add_argument("command", nargs="?", choices=("run",))
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--logits")
    ap.add_argument("--expect-sha256")
    ap.add_argument("--out")
    ap.add_argument("--gate-record")
    ap.add_argument("--gate-record-sha256")
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest()
    if a.command == "run" and a.logits and a.expect_sha256 and a.out and a.gate_record and a.gate_record_sha256:
        return cmd_run(a)
    ap.error("run --logits --expect-sha256 --gate-record --gate-record-sha256 --out, or --selftest")
    return 2


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (MatchError, cm.ArsError) as exc:
        print(f"STOP: {exc}", file=sys.stderr)
        sys.exit(2)
