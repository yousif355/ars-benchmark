"""Geometric control G of SPEC-ARS-R1 (spec section 4; B5 L102 7b, L105 3a): one warp per clip, constant over its
frames, with strength s.

Written with AI coding assistance on 2026-11-23 in SPEC-ARS-R1 micro-task A1a step 2b (task instruction
F:/HWID12_work/ars_rebuild/A1a/ars_A1a_task_instruction.md, sha256 e4bcaaff...9d76); by rule Q1 the researcher's code
written with AI assistance. Target path: rebuild/ars/geo_control.py.

Family (spec section 4, L30): rotation 5 s degrees, translation 5 s % of width and height, shear 5 s degrees,
perspective distortion 0.05 s; signs and directions drawn from a seeded generator keyed by clip id; bilinear, fill 0.
Grid s in GRID = {0.5, 1.0, 1.5, 2.0, 2.5, 3.0}.

Choices written here (no value beyond the spec; each is a reading of the spec's words, listed for review):
  seed        seed_of(clip_id) = the ars_transforms.make_instance_seed rule (L85-L87: first 8 bytes of
              sha256("<global>|<clip>|<condition>|<severity>"), little endian, & 2^63 - 1) with the synthesis global
              seed 20261123 (Q23 a; make_synthetic.SYNTH_SEED), condition "geometric" and severity "all". The key has
              no strength, so a clip keeps its signs and directions at every s and the family is monotone in s.
  draws       numpy default_rng(seed_of(clip_id)), in this order: sign_rot, sign_tx, sign_ty, sign_shear (each -1 or
              +1, rng.choice([-1, 1])), shear_axis (rng.integers(0, 2): 0 = x, 1 = y), then for each of the four
              corners (top-left, top-right, bottom-right, bottom-left) the signs of its x and y displacement.
  transform   pixel coordinates (x right, y down), centre c = ((W - 1) / 2, (H - 1) / 2). Forward map F = P o A:
                A = T(c + t) R(theta) S T(-c), theta = sign_rot * 5 s deg, t = (sign_tx * 0.05 s W,
                    sign_ty * 0.05 s H), S = [[1, tan(phi), 0], [0, 1, 0]] (x shear) or [[1, 0, 0], [tan(phi), 1,
                    0]] (y shear), phi = sign_shear * 5 s deg;
                P = the homography that moves each image corner by (sx * 0.05 s W, sy * 0.05 s H), sx and sy its
                    drawn signs (the "perspective distortion 0.05 s", as a fraction of width and height).
              Output pixel q takes the input value at F^-1(q), bilinear (torch grid_sample, align_corners=True on
              pixel coordinates), zeros outside the image (fill 0). uint8 in, uint8 out: round half to even of
              value * 255 after clamping to [0, 1], as make_synthetic.synth_clip does.
  s = 0       F is the identity matrix; the output equals the input exactly (test_geo_control.py checks it).
"""
from __future__ import annotations

import hashlib
import math

import numpy as np
import torch
import torch.nn.functional as F

GLOBAL_SEED = 20261123                       # make_synthetic.SYNTH_SEED (Q23 a)
CONDITION, SEVERITY = "geometric", "all"
GRID = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0)        # spec section 4 L30
ROT_DEG, SHIFT_FRAC, SHEAR_DEG, PERSP_FRAC = 5.0, 0.05, 5.0, 0.05      # per unit of s (spec section 4 L30)


class GeoError(Exception):
    pass


def seed_of(clip_id: str) -> int:
    payload = f"{GLOBAL_SEED}|{clip_id}|{CONDITION}|{SEVERITY}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little") & 0x7FFFFFFFFFFFFFFF


def draws(clip_id: str) -> dict:
    rng = np.random.default_rng(seed_of(clip_id))
    d: dict = {k: int(rng.choice([-1, 1])) for k in ("sign_rot", "sign_tx", "sign_ty", "sign_shear")}
    d["shear_axis"] = int(rng.integers(0, 2))
    d["corner_signs"] = [[int(rng.choice([-1, 1])), int(rng.choice([-1, 1]))] for _ in range(4)]
    return d


def params(clip_id: str, s: float) -> dict:
    """The warp parameters of a clip at strength s (degrees, fractions of width and height)."""
    s = float(s)
    if not (s >= 0.0 and math.isfinite(s)):
        raise GeoError(f"strength {s} is not a finite value >= 0")
    d = draws(clip_id)
    return {"s": s, "rotation_deg": d["sign_rot"] * ROT_DEG * s,
            "translation_frac": (d["sign_tx"] * SHIFT_FRAC * s, d["sign_ty"] * SHIFT_FRAC * s),
            "shear_deg": d["sign_shear"] * SHEAR_DEG * s, "shear_axis": "xy"[d["shear_axis"]],
            "corner_shift_frac": [(sx * PERSP_FRAC * s, sy * PERSP_FRAC * s) for sx, sy in d["corner_signs"]],
            "seed": seed_of(clip_id)}


def _homography(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """3x3 H with H [x, y, 1]^T ~ [u, v, 1]^T for four point pairs (src -> dst), h33 = 1."""
    a, b = [], []
    for (x, y), (u, v) in zip(src, dst):
        a.append([x, y, 1, 0, 0, 0, -u * x, -u * y]); b.append(u)
        a.append([0, 0, 0, x, y, 1, -v * x, -v * y]); b.append(v)
    h = np.linalg.solve(np.array(a, np.float64), np.array(b, np.float64))
    return np.append(h, 1.0).reshape(3, 3)


def forward_matrix(p: dict, width: int, height: int) -> np.ndarray:
    """F = P o A of the module docstring, float64 [3, 3], pixel coordinates."""
    cx, cy = (width - 1) / 2.0, (height - 1) / 2.0
    th = math.radians(p["rotation_deg"])
    tx, ty = p["translation_frac"][0] * width, p["translation_frac"][1] * height
    tn = math.tan(math.radians(p["shear_deg"]))
    shear = np.array([[1, tn, 0], [0, 1, 0], [0, 0, 1]], np.float64) if p["shear_axis"] == "x" else \
        np.array([[1, 0, 0], [tn, 1, 0], [0, 0, 1]], np.float64)
    rot = np.array([[math.cos(th), -math.sin(th), 0], [math.sin(th), math.cos(th), 0], [0, 0, 1]], np.float64)
    to_c = np.array([[1, 0, -cx], [0, 1, -cy], [0, 0, 1]], np.float64)
    back = np.array([[1, 0, cx + tx], [0, 1, cy + ty], [0, 0, 1]], np.float64)
    a = back @ rot @ shear @ to_c
    corners = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], np.float64)
    moved = corners + np.array([[fx * width, fy * height] for fx, fy in p["corner_shift_frac"]], np.float64)
    persp = _homography(corners, moved)
    return persp @ a


def warp(frames: np.ndarray, clip_id: str, s: float) -> np.ndarray:
    """uint8 [n, H, W, 3] -> the clip warped at strength s (one warp for every frame), uint8 [n, H, W, 3]."""
    if not isinstance(frames, np.ndarray) or frames.dtype != np.uint8 or frames.ndim != 4 or frames.shape[3] != 3:
        raise GeoError("frames must be uint8 [n, H, W, 3]")
    n, h, w, _ = frames.shape
    inv = np.linalg.inv(forward_matrix(params(clip_id, s), w, h))
    ys, xs = np.meshgrid(np.arange(h, dtype=np.float64), np.arange(w, dtype=np.float64), indexing="ij")
    pts = np.stack([xs.ravel(), ys.ravel(), np.ones(h * w)])          # output pixel q
    src = inv @ pts
    sx, sy = src[0] / src[2], src[1] / src[2]                          # input position F^-1(q)
    gx = 2.0 * sx / (w - 1) - 1.0                                      # align_corners=True normalisation
    gy = 2.0 * sy / (h - 1) - 1.0
    grid = torch.from_numpy(np.stack([gx, gy], -1).reshape(1, h, w, 2).astype(np.float32))
    with torch.no_grad():
        x = torch.from_numpy(np.ascontiguousarray(frames)).permute(0, 3, 1, 2).to(torch.float32).div_(255.0)
        y = F.grid_sample(x, grid.expand(n, -1, -1, -1), mode="bilinear", padding_mode="zeros", align_corners=True)
        out = y.clamp_(0.0, 1.0).mul_(255.0).round_().to(torch.uint8).permute(0, 2, 3, 1).contiguous()
    return out.numpy()
