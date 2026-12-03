"""Shared helpers of SPEC-ARS-R1 (ARS revision on the rebuild classifier; val partition, MJCSC-D-26-00157).

Written with AI coding assistance on 2026-11-23 in SPEC-ARS-R1 micro-task A1a (task instruction
F:/HWID12_work/ars_rebuild/A1a/ars_A1a_task_instruction.md, sha256 e4bcaaff...9d76; spec
F:/HWID12_work/ars_rebuild/ARS_rebuild_spec_draft3.md, sha256 1dbd8ad6...382ee, approved by B5 L112 1a (ii)); by rule
Q1 the researcher's code written with AI assistance. Target path: rebuild/ars/common.py.

What it holds
  partitions   ARS code reads only splits/v2/val.txt and splits/v2/cal1a.txt itself (spec section 11). Any path
               argument naming the test list, a test cache, TEST_UNLOCK, cal1b or cal2 is refused before it is
               opened (refuse_path). Clip data are read only through rebuild/data/loader.py (the test lock).
  header       the spec4 header (rebuild/hvt/train.py HEADER_TAG ... HEADER_END, the fields of
               runs/rebuild4/checks/scan_headers.py REQUIRED) for every output: first lines of a text file, the
               key "header" first in a JSON file, a sidecar <file>.header.txt for any other file.
  writes       new files only (write_new): an existing output is never overwritten.
Status label of every output (spec L5): STATUS.
A1a part 2 (task instruction F:/HWID12_work/ars_rebuild/A1a/ars_A1a2_task_instruction.md, sha256 5bb314b4...d19f;
note 1 F:/HWID12_work/ars_rebuild/ARS_spec_draft3_note1.md, sha256 ff61b042...0d4): the frozen record
rebuild/ars/prereg.json (N1 arm, N2 values, N3 to N6 disclosures, input pins) is read by load_prereg and named with
its sha256 in every header (a code line); check_pin refuses an input whose sha256 is not the pinned value; every
header carries the N3 disclosure as a note line.
A1d (task instruction F:/HWID12_work/ars_rebuild/A1d/ars_A1d_task_instruction.md, sha256 586cf282...f0a7; B5 L116 1a;
second-eye review A1, ARS-01 to ARS-05): one shared
verification of every input npz, used by analyze.py and g_match.py. verify_partition: the clip ids are exactly the
registered sequence of splits/v2/<partition>.txt (read_list; the list file pinned by prereg.json pins.split_val and
pins.split_cal1a, B5 L117 2a) and the targets are exactly the registered labels
(registered_partition: the "class" column of runs/rebuild1/clip_manifest.csv, the file rebuild/data/loader.py
MANIFEST_REL reads and infer.py writes as target through loader.select; pinned by prereg.json pins.clip_manifest; an
excluded or unknown id is refused, as the loader refuses it); the partition tag of the meta is not trusted alone.
verify_provenance: the gate record of the npz, pinned by sha256 in the inputs manifest, equals the meta's
gate_record_sha256, says PASS with no difference on a CUDA T4 whose GPU name and torch readback equal the npz meta's,
and authorises this run (LC models: the LC_s1 val-logit gate of the session, infer.check_gate_record against the prereg
pins, authorises every LC run; a baseline: its own gate record naming this run, checkpoint, epoch and registration);
run identity: LC_s1, LC_s2: the prereg checkpoint pins and epochs; LC0_s1, LC0_s2: the frozen S5-17 selection record,
pinned by sha256 in the inputs manifest, whose SELECTED line names the meta's epoch and checkpoint sha256; a baseline:
the checkpoint named by its own gate record (a consistency check of gate record and meta; no prereg pin of the
baseline registration record). A missing or malformed sha256 is refused.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SPEC_NAME = "SPEC-ARS-R1"
SPEC_FILE = "F:/HWID12_work/ars_rebuild/ARS_rebuild_spec_draft3.md"
SPEC_SHA256 = "1dbd8ad68757476d24d3715c976b7f869e74a67cbf5ce669b5635f56e5b382ee"
STATUS = "paper result on val (MJCSC revision); not a thesis result; test never opened"
PARTITIONS = ("val", "cal1a")
SPLIT_DIR_REL = "splits/v2"
HEADER_TAG = "# HWID12 SPEC-REBUILD-4 HEADER v1"      # rebuild/hvt/train.py L269
HEADER_END = "# END HEADER"                            # rebuild/hvt/train.py L270
# substrings (lower case, "/" separators) of a path that ARS code never opens (spec section 11; A1a Rules)
FORBIDDEN = ("test.txt", "test_unlock", "cache_index_test", "window_cache/test", "/test/", "cal1b", "cal2")
CLASS_NAMES = ("collision_with_motorcycle", "collision_with_stationary_object", "head_on_collision", "rear_collision",
               "side_collision", "rollover", "other_crash", "pedestrian_hit", "drifting_or_skidding",
               "fire_or_explosions", "objects_falling", "negative_samples")   # rebuild/hvt/model.py L68-L72; checked
RARE = ("pedestrian_hit", "fire_or_explosions", "objects_falling")              # rebuild/hvt/model.py L74 (A5-3)
NEGATIVE = "negative_samples"
PREREG_REL = "rebuild/ars/prereg.json"
N3_NOTE = ("N3: the loader reads the ids of cal1b and cal2 for its disjointness check, and the cal1b and cal2 rows of "
           "cache_index.csv when it resolves references (as stage_cal1a.py reads the index); the export ships "
           "splits/v2/cal1b.txt and cal2.txt; no clip data of cal1b or cal2 is read (A1a2R-18)")
PREREG_KEYS = ("arms", "tstar", "pts", "deterministic_fits", "rg13", "rare_classes", "analysis", "disclosures", "pins",
               "baselines")
LABELS_REL = "runs/rebuild1/clip_manifest.csv"         # rebuild/data/loader.py MANIFEST_REL (L55); asserted in tests
LC_FAMILY = ("LC_s1", "LC_s2", "LC0_s1", "LC0_s2")
HEX = frozenset("0123456789abcdef")


class ArsError(Exception):
    """A refused path, input or state; nothing more is written."""


def load_prereg(path=None) -> dict:
    """The frozen record (N1 to N6, pins) with the checks that make a silent edit visible: the primary arm is p and the
    secondary d (N1), the T bounds are [0.05, 20] (N2), PTS weight_decay 0.0 and the seeds 20261130 to 20261134 (N2),
    the rare classes are RARE; the record's sha256 is returned under the key "_sha256"."""
    p = Path(path) if path is not None else REPO / PREREG_REL
    raw = p.read_bytes()
    rec = json.loads(raw.decode("utf-8"))
    missing = [k for k in PREREG_KEYS if k not in rec]
    if missing:
        raise ArsError(f"{p}: missing keys {missing}")
    a, t, s = rec["arms"], rec["tstar"], rec["pts"]
    bad = []
    if (a.get("primary"), a.get("secondary")) != ("p", "d"):
        bad.append(f"arms {a.get('primary')!r}/{a.get('secondary')!r} != p/d (N1)")
    if list(t.get("T_bounds", [])) != [0.05, 20.0]:
        bad.append(f"T_bounds {t.get('T_bounds')} != [0.05, 20.0] (N2)")
    if s.get("weight_decay") != 0.0 or list(s.get("seeds", [])) != list(range(20261130, 20261135)):
        bad.append(f"pts {s} != weight_decay 0.0, seeds 20261130..20261134 (N2)")
    if tuple(rec["rare_classes"].get("names", ())) != RARE:
        bad.append("rare classes differ from RARE")
    if bad:
        raise ArsError(f"{p}: {bad}")
    rec["_sha256"] = sha256_bytes(raw)
    return rec


def check_pin(path, sha256: str, what: str) -> str:
    """sha256 of the file at path; ArsError if it is not the pinned value."""
    got = sha256_file(refuse_path(path))
    if got != sha256:
        raise ArsError(f"{what} {path}: sha256 {got} is not the pinned {sha256}")
    return got


def refuse_path(p) -> Path:
    """Return Path(p) unless it names a partition or file ARS code never opens."""
    s = str(p).replace(chr(92), "/").lower()
    for f in FORBIDDEN:
        if f in s:
            raise ArsError(f"refused path {p}: names {f!r} (spec section 11; RG-05)")
    return Path(p)


def read_list(root: Path, partition: str) -> list[str]:
    """The clip ids of splits/v2/<partition>.txt, for partition val or cal1a only."""
    if partition not in PARTITIONS:
        raise ArsError(f"partition {partition!r} is not one of {PARTITIONS}")
    path = refuse_path(Path(root) / SPLIT_DIR_REL / f"{partition}.txt")
    ids = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if len(ids) != len(set(ids)):
        raise ArsError(f"repeated id in {path}")
    return ids


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def readback() -> dict:
    """Torch precision and determinism state as read back (the fields of the spec4 header)."""
    import torch
    gpu, gpu_bytes = None, None
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        gpu, gpu_bytes = p.name, int(p.total_memory)
    return {"python": platform.python_version(), "torch": torch.__version__,
            "cuda": torch.version.cuda,  # pyright: ignore[reportAttributeAccessIssue]
            "cudnn": torch.backends.cudnn.version(), "gpu": gpu, "gpu_total_bytes": gpu_bytes,
            "tf32_matmul": torch.backends.cuda.matmul.allow_tf32, "tf32_cudnn": torch.backends.cudnn.allow_tf32,
            "float32_matmul_precision": torch.get_float32_matmul_precision(),
            "cudnn_deterministic": torch.backends.cudnn.deterministic,
            "cudnn_benchmark": torch.backends.cudnn.benchmark,
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "deterministic_warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
            "CUBLAS_WORKSPACE_CONFIG": os.environ.get("CUBLAS_WORKSPACE_CONFIG")}


def header_lines(script: Path, config: Path | None, code_rels: tuple[str, ...], amp: bool = False,
                 scaler: bool = False, notes: tuple[str, ...] = ()) -> list[str]:
    """The spec4 header: every field of scan_headers.py REQUIRED once, the script, the code lines, notes."""
    rb = readback()
    lines = [HEADER_TAG]
    for k in ("python", "torch", "cuda", "cudnn", "gpu", "gpu_total_bytes", "tf32_matmul", "tf32_cudnn",
              "float32_matmul_precision"):
        lines.append(f"# {k} {rb[k]}")
    lines += [f"# amp_fp16 {bool(amp)}", f"# grad_scaler {bool(scaler)}"]
    for k in ("cudnn_deterministic", "cudnn_benchmark", "deterministic_algorithms", "deterministic_warn_only",
              "CUBLAS_WORKSPACE_CONFIG"):
        lines.append(f"# {k} {rb[k]}")
    if config is None:
        lines.append("# config none")
    else:
        lines.append(f"# config {Path(config).as_posix()} sha256 {sha256_file(config)}")
    lines.append(f"# script {Path(script).as_posix()} sha256 {sha256_file(script)}")
    lines.append(f"# spec {SPEC_NAME} sha256 {SPEC_SHA256}")
    lines.append(f"# status {STATUS}")
    for rel in sorted(set(code_rels) | {"rebuild/ars/common.py", PREREG_REL}):
        lines.append(f"# code {rel} sha256 {sha256_file(REPO / rel)}")
    lines += [f"# note {n}" for n in (N3_NOTE,) + tuple(notes)]
    lines.append(HEADER_END)
    return lines


def header_dict(lines: list[str]) -> dict:
    return {"tag": lines[0][2:], "lines": [ln[2:] for ln in lines[1:-1]]}


def write_new(path, data: bytes) -> str:
    """Write a new file (refused if it exists); return its sha256."""
    path = refuse_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "xb") as f:
        f.write(data)
    return sha256_bytes(data)


def write_text(path, header: list[str], body: list[str]) -> str:
    return write_new(path, ("\n".join(header + body) + "\n").encode("utf-8"))


def write_json(path, header: list[str], obj: dict) -> str:
    if "header" in obj:
        raise ArsError("the key 'header' is reserved")
    data = {"header": header_dict(header), **obj}
    return write_new(path, (json.dumps(data, indent=1, sort_keys=False) + "\n").encode("utf-8"))


def write_with_sidecar(path, header: list[str], data: bytes) -> str:
    """A binary or CSV output and its sidecar <file>.header.txt (the header and the file's sha256)."""
    path = Path(path)
    sha = write_new(path, data)
    write_new(path.with_name(path.name + ".header.txt"),
              ("\n".join(header) + f"\n# file {path.name} sha256 {sha}\n").encode("utf-8"))
    return sha


def check_class_names() -> None:
    """CLASS_NAMES and RARE equal rebuild/hvt/model.py (read as text: no torch import needed)."""
    import ast
    tree = ast.parse((REPO / "rebuild/hvt/model.py").read_text(encoding="utf-8"))
    found = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id in ("CLASS_NAMES", "RARE"):
                found[node.targets[0].id] = ast.literal_eval(node.value)
    if tuple(found.get("CLASS_NAMES", ())) != CLASS_NAMES or tuple(found.get("RARE", ())) != RARE:
        raise ArsError(f"class names differ from rebuild/hvt/model.py: {found}")


# ---------------------------------------------------------------- A1d: shared verification of every input npz
def sha_ok(s) -> bool:
    """A sha256 written as 64 lower-case hex digits."""
    return isinstance(s, str) and len(s) == 64 and set(s) <= HEX


def registered_partition(root, partition: str, pre: dict):
    """(ids, targets) of a partition: the ids of splits/v2/<partition>.txt in their order (the list file checked by
    sha256 against prereg.json pins.split_<partition>, B5 L117 2a, A1dR-3), and the index in CLASS_NAMES of each id's
    "class" in the clip manifest (prereg.json pins.clip_manifest, checked by sha256)."""
    import csv
    import numpy as np
    root = Path(root)
    if partition not in PARTITIONS:
        raise ArsError(f"partition {partition!r} is not one of {PARTITIONS}")
    spin = pre["pins"].get(f"split_{partition}") or {}
    if spin.get("path") != f"{SPLIT_DIR_REL}/{partition}.txt" or not sha_ok(spin.get("sha256")):
        raise ArsError(f"prereg pins.split_{partition} {spin!r} does not pin {SPLIT_DIR_REL}/{partition}.txt")
    check_pin(root / spin["path"], spin["sha256"], f"split list {partition} (registered id sequence)")
    ids = read_list(root, partition)
    pin = pre["pins"]["clip_manifest"]
    if pin["path"] != LABELS_REL:
        raise ArsError(f"prereg pins.clip_manifest path {pin['path']!r} != {LABELS_REL!r}")
    check_pin(root / LABELS_REL, pin["sha256"], "clip manifest (registered labels)")
    want, rows = set(ids), {}
    with open(root / LABELS_REL, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["id"] in want:
                if r["id"] in rows:
                    raise ArsError(f"{LABELS_REL}: id {r['id']} has more than one row")
                rows[r["id"]] = r
    bad = [i for i in ids if i not in rows or rows[i]["exclusion"] or rows[i]["class"] not in CLASS_NAMES]
    if bad:
        raise ArsError(f"{LABELS_REL}: {len(bad)} {partition} id(s) missing, excluded or of an unknown class: {bad[:5]}")
    return ids, np.array([CLASS_NAMES.index(rows[i]["class"]) for i in ids], np.int64)


def verify_partition(arrays: dict, partition: str, pre: dict, what: str, root=None, registered=None) -> None:
    """ArsError unless the npz arrays hold exactly the registered id sequence and targets of the partition (ARS-01 to
    ARS-03): the meta partition tag alone is not trusted. registered: (ids, targets) already read, or None."""
    import numpy as np
    meta = arrays.get("meta") or {}
    if meta.get("partition") != partition:
        raise ArsError(f"{what}: meta partition {meta.get('partition')!r} != {partition!r}")
    ids, y = registered if registered is not None else registered_partition(root or REPO, partition, pre)
    got = [str(x) for x in np.asarray(arrays["clip_id"]).tolist()]
    if got != list(ids):
        k = next((j for j, (a, b) in enumerate(zip(got, ids)) if a != b), min(len(got), len(ids)))
        raise ArsError(f"{what}: clip ids are not the registered {partition} sequence ({len(got)} ids, registered "
                       f"{len(ids)}; first difference at position {k})")
    t = np.asarray(arrays["target"])
    if t.shape != y.shape or not np.issubdtype(t.dtype, np.integer) or not np.array_equal(t, y):
        n = int((t != y).sum()) if t.shape == y.shape else -1
        raise ArsError(f"{what}: targets are not the registered {partition} labels ({n} differ)")


def s5_17_selected(lines: list[str], name: str, want_script_sha: str) -> tuple[int, str]:
    """(epoch, checkpoint sha256) of a frozen S5-17 selection record of run name; the text checks of
    infer.model_checkpoint (last line, frozen script sha256, '# run' line, one SELECTED line naming its checkpoint)."""
    if not lines or lines[-1] != "S5-17 PASS":
        raise ArsError("S5-17 record: last line is not 'S5-17 PASS'")
    first = lines[0].split()
    if not (lines[0].startswith("# S5-17 recompute, script ") and len(first) >= 6 and first[-2] == "sha256"
            and first[-1] == want_script_sha):
        raise ArsError("S5-17 record: the first line does not name the frozen S5-17 script sha256")
    runl = [ln for ln in lines if ln.startswith("# run ")]
    if len(runl) != 1 or runl[0].split()[2].rstrip(";") != name:
        raise ArsError(f"S5-17 record: the '# run' line {runl[:1]} does not name {name}")
    sel = [ln for ln in lines if ln.startswith("CHECK SELECTED: ok True: epoch ")]
    if len(sel) != 1:
        raise ArsError("S5-17 record: no single 'CHECK SELECTED: ok True' line")
    parts = sel[0].split()
    try:                                                    # B5 L117 5a (A1dR-5): a malformed line is an ArsError
        epoch, sha = int(parts[5]), parts[-1]
    except (IndexError, ValueError) as exc:
        raise ArsError(f"S5-17 record: malformed SELECTED line ({exc})") from None
    if f"checkpoints/epoch_{epoch:02d}.pt" not in sel[0] or not sha_ok(sha):
        raise ArsError("S5-17 record: the SELECTED line does not name its checkpoint and a sha256")
    return epoch, sha


def verify_provenance(name: str, meta: dict, entry: dict, pre: dict, selection: dict | None = None) -> None:
    """ArsError unless the npz of run name is bound to a passing gate record and to the registered checkpoint
    (ARS-05; module docstring). entry: the inputs-manifest entry of the npz with "gate_record": {"path", "sha256"};
    selection: {"path", "sha256"} of the S5-17 record (LC0 runs only)."""
    pins = pre["pins"]
    baselines = tuple(pre["baselines"]["runs"])
    if name not in LC_FAMILY + baselines:
        raise ArsError(f"{name}: not a model of the record (LC {LC_FAMILY}, baselines {baselines})")
    for k in ("gate_record_sha256", "checkpoint_sha256"):
        if not sha_ok(meta.get(k)):
            raise ArsError(f"{name}: meta {k} {meta.get(k)!r} is missing or malformed")
    if meta.get("model") != name:
        raise ArsError(f"{name}: meta model {meta.get('model')!r}")
    g = entry.get("gate_record") or {}
    if not (g.get("path") and sha_ok(g.get("sha256"))):
        raise ArsError(f"{name}: the inputs manifest names no gate record with a sha256 for {entry.get('path')}")
    check_pin(g["path"], g["sha256"], f"{name} gate record")
    if g["sha256"] != meta["gate_record_sha256"]:
        raise ArsError(f"{name}: the pinned gate record is not the one the npz meta names")
    rec = json.loads(Path(g["path"]).read_text(encoding="utf-8"))
    if not isinstance(rec, dict):
        raise ArsError(f"{name}: gate record is not a JSON object")
    if not str(meta.get("device", "")).startswith("cuda") or "T4" not in str(meta.get("gpu", "")):
        raise ArsError(f"{name}: meta device {meta.get('device')!r} gpu {meta.get('gpu')!r}: not a CUDA T4")
    if name in LC_FAMILY:
        import infer  # noqa: E402  # pyright: ignore[reportMissingImports]
        why = infer.check_gate_record(rec, pins, meta.get("gpu"))
    else:
        inp = rec.get("inputs") or {}
        why = []
        if rec.get("verdict") != "PASS" or rec.get("differences") != []:
            why.append(f"verdict {rec.get('verdict')!r}")
        if not str(rec.get("device", "")).startswith("cuda") or "T4" not in str(rec.get("gpu", "")) \
                or rec.get("gpu") != meta.get("gpu"):
            why.append(f"gate device {rec.get('device')!r} gpu {rec.get('gpu')!r}")
        if inp.get("run") != name or inp.get("checkpoint_sha256") != meta["checkpoint_sha256"] \
                or rec.get("epoch") != meta.get("epoch"):
            why.append("the gate record names another run, checkpoint or epoch")
        if not sha_ok(inp.get("registration_sha256")) or inp.get("registration_sha256") != meta.get(
                "registration_sha256"):
            why.append("the gate record and the npz meta name different registration records")
        if inp.get("config_sha256") != pins["config"]["sha256"] or \
                inp.get("route_table_sha256") != pins["route_table"]["sha256"]:
            why.append("the gate record's config or route table is not the prereg pin")
    if rec.get("readback") != meta.get("readback"):
        why.append("the torch readback of the gate record differs from the npz meta's")
    if why:
        raise ArsError(f"{name}: gate record {g['path']} does not authorise this npz: {why}")
    if name in ("LC_s1", "LC_s2"):
        pin = pins[f"checkpoint_{name}"]
        if meta["checkpoint_sha256"] != pin["sha256"] or meta.get("epoch") != pin["epoch"]:
            raise ArsError(f"{name}: checkpoint {meta['checkpoint_sha256']} epoch {meta.get('epoch')} is not the pin")
    elif name in LC_FAMILY:
        s = selection or {}
        if not (s.get("path") and sha_ok(s.get("sha256"))):
            raise ArsError(f"{name}: the inputs manifest names no S5-17 selection record with a sha256")
        check_pin(s["path"], s["sha256"], f"{name} S5-17 selection record")
        ep, sha = s5_17_selected(Path(s["path"]).read_text(encoding="utf-8").splitlines(), name,
                                 pins["s5_17_script"]["sha256"])
        if (ep, sha) != (meta.get("epoch"), meta["checkpoint_sha256"]):
            raise ArsError(f"{name}: the S5-17 record selects epoch {ep} checkpoint {sha}; the npz meta names "
                           f"{meta.get('epoch')} {meta['checkpoint_sha256']}")
        if sha in {pins["checkpoint_LC_s1"]["sha256"], pins["checkpoint_LC_s2"]["sha256"]}:
            raise ArsError(f"{name}: the checkpoint is an LC pin")
