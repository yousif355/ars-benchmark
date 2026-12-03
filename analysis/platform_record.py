"""The recorded local-platform path of SPEC-ARS-R1 (C13; B5 L159, N5L Q1 (a) and Q2 (a)).

Written with AI coding assistance on 2026-11-27 in SPEC-ARS-R1 step C13 (task instruction
F:/HWID12_work/ars_rebuild/N5L/ars_C13_task_instruction.md, sha256 beba0d95...cdb9; N5L report
F:/HWID12_work/ars_rebuild/N5L/ars_N5L_report.md, sha256 b740494d...5684, section 8 Q1 (a)); by rule Q1 the
researcher's code written with AI assistance. Target path: rebuild/ars/platform_record.py. No torch import.

Why a module of its own: rebuild/ars/common.py and rebuild/ars/infer.py are pinned at their C12 bytes by the baseline
registrations (runs/ars/baselines/registration_R2P1D.json and registration_X3D_M.json, code_sha256, checked on disk ==
HEAD == registered by train_baseline.registration_checks), by runs/rebuild5/registration_s5r_c.json and by
runs/ars/sv/s_v_record.json; rebuild/ars/g_match.py by the s_v record. Those three files stay byte-unchanged. The
behaviour the decision names for infer.t4_device, common.verify_provenance and g_match.check_meta is given here and in
infer_baseline.py (platform_device) and analyze.py; without a platform record every path calls the unchanged functions.

The record (load_platform_record; pinned by sha256): schema PLATFORM_SCHEMA; platform {gpu, torch, cuda, cudnn, python,
gpu_total_bytes} (a non-T4 GPU); reference {gpu, torch, cuda, cudnn} (the T4 of the gate records; torch, CUDA and cuDNN
equal the platform's); runs (registered baselines within PLATFORM_RUNS, the two jobs of B5 L159); partition "val"; v00_tolerance = PLATFORM_TOLERANCE (1e-4, B5 L159
Q2 (a)); gates {run: {path, sha256, epoch, checkpoint_sha256}} (the T4 PASS gate record of each run); measurement
{files: {name: sha256}}.
verify_provenance(name, meta, entry, pre, selection): for an entry without "platform_record" and a meta without
"platform", exactly common.verify_provenance. Otherwise it accepts a non-T4 meta only when the entry pins the record,
the meta's platform block names it and keeps the v00 rule (platform_of), and the gate record is the pinned T4 PASS
record of the same checkpoint and epoch with the reference runtime, whose readback equals the meta's in every key but
PLATFORM_RB_OWN, which equal the record's (platform_gate_why); then common.verify_provenance runs unchanged on the meta
with its gpu and readback replaced by the gate record's (the two fields just checked) and on the entry without the pin,
so every T4 check of the gate record (PASS, CUDA T4, run, checkpoint, epoch, registration, config, route table) holds.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import common as cm  # noqa: E402  # pyright: ignore[reportMissingImports]

PLATFORM_SCHEMA = "hwid12-ars-platform-record-v1"
PLATFORM_TOLERANCE = 1e-4                    # B5 L159 Q2 (a): max |v00 window logit difference|, fixed before the run
PLATFORM_RUNTIME_KEYS = ("torch", "cuda", "cudnn", "gpu")       # = train_baseline.RUNTIME_KEYS (asserted in a test)
PLATFORM_RB_OWN = ("python", "gpu", "gpu_total_bytes")          # readback keys the platform states itself
PLATFORM_RUNS = ("R2P1D_s1", "R2P1D_s2")    # B5 L159: "for these two jobs only" (hostile review C13R-2)


def load_platform_record(path, sha256: str, pre: dict | None = None) -> dict:
    """The pinned platform record (module docstring), checked by sha256 and by form; cm.ArsError otherwise. The
    record's sha256 is returned under "_sha256"."""
    if not cm.sha_ok(sha256):
        raise cm.ArsError(f"platform record sha256 {sha256!r} is missing or malformed")
    cm.check_pin(path, sha256, "platform record")
    rec = json.loads(Path(path).read_text(encoding="utf-8"))
    pre = pre if pre is not None else cm.load_prereg()
    why = []
    if not isinstance(rec, dict) or rec.get("schema") != PLATFORM_SCHEMA:
        raise cm.ArsError(f"platform record {path}: schema is not {PLATFORM_SCHEMA}")
    plat, ref = rec.get("platform"), rec.get("reference")
    if not isinstance(plat, dict) or any(k not in plat for k in PLATFORM_RUNTIME_KEYS + PLATFORM_RB_OWN):
        why.append("platform lacks a runtime or readback field")
    elif "T4" in str(plat["gpu"]):
        why.append("the platform GPU is a T4 (the T4 path needs no record)")
    if not isinstance(ref, dict) or any(k not in ref for k in PLATFORM_RUNTIME_KEYS) or "T4" not in str(ref.get("gpu")):
        why.append("reference is not a T4 runtime record")
    elif isinstance(plat, dict) and any(plat.get(k) != ref[k] for k in ("torch", "cuda", "cudnn")):
        why.append("torch, CUDA or cuDNN of the platform differ from the reference (B5 L159: equal)")
    runs = rec.get("runs")
    if not isinstance(runs, list) or not runs or not set(runs) <= set(pre["baselines"]["runs"]) \
            or not set(runs) <= set(PLATFORM_RUNS):
        why.append(f"runs {runs!r} are not registered baselines within {PLATFORM_RUNS} (B5 L159)")
    if rec.get("partition") != "val":
        why.append(f"partition {rec.get('partition')!r} is not val")
    tol = rec.get("v00_tolerance")
    if type(tol) is not float or tol != PLATFORM_TOLERANCE:
        why.append(f"v00_tolerance {tol!r} is not {PLATFORM_TOLERANCE} (B5 L159 Q2 (a))")
    gates = rec.get("gates")
    if not isinstance(gates, dict) or not isinstance(runs, list) or sorted(gates) != sorted(runs) or any(
            not isinstance(v, dict) or not cm.sha_ok(v.get("sha256")) or not cm.sha_ok(v.get("checkpoint_sha256"))
            or type(v.get("epoch")) is not int for v in gates.values()):
        why.append("gates do not name one gate sha256, epoch and checkpoint per run")
    meas = rec.get("measurement")
    files = meas.get("files") if isinstance(meas, dict) else None
    if not isinstance(files, dict) or not files or not all(cm.sha_ok(v) for v in files.values()):
        why.append("measurement files are not pinned by sha256")
    if why:
        raise cm.ArsError(f"platform record {path}: {why}")
    return {**rec, "_sha256": sha256}


def platform_of(entry: dict, meta: dict, name: str, pre: dict | None = None) -> dict | None:
    """None for an npz of the T4 path (no "platform_record" in its manifest entry and no "platform" block in its
    meta); else the record pinned by the entry, after checking that the meta names it, that the run and partition are
    the record's, that the device is the record's CUDA GPU, and that the meta's v00 statistics keep the rule
    (tolerance, every window's argmax equal). cm.ArsError otherwise, also for a platform meta without a pin."""
    pin, mp = entry.get("platform_record"), meta.get("platform")
    if pin is None and mp is None:
        return None
    if not isinstance(pin, dict) or not pin.get("path") or not cm.sha_ok(pin.get("sha256")):
        raise cm.ArsError(f"{name}: the npz meta has a platform block, or the entry names a platform record, without "
                          "a pinned platform record (path and sha256) in the inputs manifest")
    rec = load_platform_record(pin["path"], pin["sha256"], pre)
    why = []
    if not isinstance(mp, dict) or mp.get("record_sha256") != pin["sha256"]:
        why.append("the npz meta names another platform record or none")
    if name not in rec["runs"] or meta.get("model") != name:
        why.append(f"{name} is not a run of the platform record {rec['runs']}")
    if meta.get("partition") != rec["partition"]:
        why.append(f"partition {meta.get('partition')!r} is not the record's {rec['partition']!r}")
    if not str(meta.get("device", "")).startswith("cuda") or meta.get("gpu") != rec["platform"]["gpu"]:
        why.append(f"meta device {meta.get('device')!r} gpu {meta.get('gpu')!r} is not the record's CUDA GPU")
    if isinstance(mp, dict):
        nw, am_, mx = mp.get("v00_windows"), mp.get("v00_argmax_equal_windows"), mp.get("v00_max_abs_diff")
        if mp.get("v00_tolerance") != rec["v00_tolerance"]:
            why.append("the meta's v00 tolerance is not the record's")
        if type(nw) is not int or nw <= 0 or am_ != {"d": nw, "p": nw}:
            why.append(f"v00 windows {nw!r}, argmax-equal windows {am_!r}: not every window")
        if not isinstance(mx, float) or not math.isfinite(mx) or mx > rec["v00_tolerance"]:
            why.append(f"v00 max |difference| {mx!r} is above the tolerance or not finite")
    if why:
        raise cm.ArsError(f"{name}: platform record {pin['path']}: {why}")
    return rec


def platform_gate_why(rec: dict, gate_sha: str, meta: dict, plat: dict, name: str) -> list[str]:
    """For a baseline npz on the recorded platform: the gate record is the T4 PASS one the platform record pins
    (sha256, epoch, checkpoint, runtime.host = the reference); the meta readback equals the gate record's in every key
    but PLATFORM_RB_OWN, which equal the platform's. Empty = accepted."""
    why = []
    gp = plat["gates"].get(name) or {}
    if gate_sha != gp.get("sha256") or (gp.get("epoch"), gp.get("checkpoint_sha256")) != (
            meta.get("epoch"), meta.get("checkpoint_sha256")):
        why.append("the gate record, epoch or checkpoint is not the one the platform record pins")
    if rec.get("verdict") != "PASS" or rec.get("differences") != [] or "T4" not in str(rec.get("gpu", "")) \
            or rec.get("gpu") != plat["reference"]["gpu"]:
        why.append(f"gate verdict {rec.get('verdict')!r} gpu {rec.get('gpu')!r}: not the reference T4 PASS record")
    host = (rec.get("runtime") or {}).get("host") if isinstance(rec.get("runtime"), dict) else None
    if host != {k: plat["reference"][k] for k in PLATFORM_RUNTIME_KEYS}:
        why.append(f"gate runtime {host!r} is not the platform record's reference")
    rg, rm = rec.get("readback"), meta.get("readback")
    if not isinstance(rg, dict) or not isinstance(rm, dict) or set(rg) != set(rm):
        why.append("the readbacks of the gate record and the npz meta are missing or have other keys")
    else:
        if any(rg[k] != rm[k] for k in rg if k not in PLATFORM_RB_OWN):
            why.append("the torch readback of the gate record differs from the npz meta's outside "
                       f"{list(PLATFORM_RB_OWN)}")
        if any(rm.get(k) != plat["platform"][k] for k in PLATFORM_RB_OWN) or rg.get("gpu") != plat["reference"]["gpu"]:
            why.append("the readback python, GPU or GPU memory is not the platform record's")
    return why


def verify_provenance(name: str, meta: dict, entry: dict, pre: dict, selection: dict | None = None) -> None:
    """common.verify_provenance, with the recorded platform path (module docstring). cm.ArsError on a refusal."""
    plat = platform_of(entry, meta, name, pre)
    if plat is None:
        cm.verify_provenance(name, meta, entry, pre, selection)
        return
    g = entry.get("gate_record") or {}
    if not (g.get("path") and cm.sha_ok(g.get("sha256"))):
        raise cm.ArsError(f"{name}: the inputs manifest names no gate record with a sha256 for {entry.get('path')}")
    cm.check_pin(g["path"], g["sha256"], f"{name} gate record")
    rec = json.loads(Path(g["path"]).read_text(encoding="utf-8"))
    if not isinstance(rec, dict):
        raise cm.ArsError(f"{name}: gate record is not a JSON object")
    why = platform_gate_why(rec, g["sha256"], meta, plat, name)
    if why:
        raise cm.ArsError(f"{name}: gate record {g['path']} does not authorise this platform npz: {why}")
    view = {**meta, "gpu": rec.get("gpu"), "readback": rec.get("readback")}
    cm.verify_provenance(name, view, {k: v for k, v in entry.items() if k != "platform_record"}, pre, selection)
