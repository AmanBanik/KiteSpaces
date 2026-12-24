"""Deterministic CC0-1.0 synthetic hard-negative PDF-annotation habit generator.

Produces realistic non-math scribbles that should trigger `__reject__` (index 44):
- straight, tilted, double, and wavy underlines
- cross-outs and diagonal scratch loops
- rectangular/oval boxes circling text
- arrows and spirals (complementing Quick, Draw! categories)
- partial strokes sliced from real symbol clusters
- 2-3 real symbols concatenated horizontally (simulating cursive margin words)
- dots, ticks, and stray click hooks
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

Stroke = list[tuple[float, float]]
Cluster = list[Stroke]


def _jitter_pts(pts: Stroke, rng: np.random.Generator, sigma: float = 0.015) -> Stroke:
    return [
        (float(x + rng.normal(0.0, sigma)), float(y + rng.normal(0.0, sigma)))
        for x, y in pts
    ]


def _underline(rng: np.random.Generator) -> Cluster:
    length = float(rng.uniform(1.0, 2.4))
    tilt = float(rng.uniform(-0.10, 0.10))
    n = int(rng.integers(10, 22))
    xs = np.linspace(0.0, length, n)
    amp = float(rng.uniform(0.06, 0.14))
    freq = float(rng.uniform(3.0, 6.5)) * math.pi / length
    phase = float(rng.uniform(0.0, math.tau))
    s1 = [(float(x), float(tilt * x + amp * math.sin(freq * x + phase))) for x in xs]
    out = [_jitter_pts(s1, rng, 0.010)]
    if rng.random() < 0.25:
        gap = float(rng.uniform(0.14, 0.26))
        out.append(_jitter_pts([(x, y + gap) for x, y in s1], rng, 0.010))
    return out


def _crossout(rng: np.random.Generator) -> Cluster:
    n_zig = int(rng.integers(4, 12))
    w = float(rng.uniform(0.8, 2.0))
    h = float(rng.uniform(0.25, 0.9))
    pts: Stroke = []
    for i in range(n_zig):
        x = w * i / max(n_zig - 1, 1) + float(rng.uniform(-0.08, 0.08))
        y = (0.0 if i % 2 == 0 else h) + float(rng.uniform(-0.08, 0.08))
        pts.append((float(x), float(y)))
    return [_jitter_pts(pts, rng, 0.012)]


def _box_or_oval(rng: np.random.Generator) -> Cluster:
    w = float(rng.uniform(0.9, 2.2))
    h = float(rng.uniform(0.35, 1.1))
    if rng.random() < 0.5:
        # Loose hand-drawn rectangle circling text
        corners = [(0.0, 0.0), (w, 0.0), (w, h), (0.0, h), (0.0, 0.0)]
        pts: Stroke = []
        for (ax, ay), (bx, by) in zip(corners, corners[1:]):
            for t in np.linspace(0.0, 1.0, 5, endpoint=False):
                pts.append((ax + float(t) * (bx - ax), ay + float(t) * (by - ay)))
        pts.append(corners[-1])
        return [_jitter_pts(pts, rng, 0.025)]
    # Loose oval/loop
    n = int(rng.integers(14, 28))
    turns = float(rng.uniform(0.9, 1.35))
    ts = np.linspace(0.0, math.tau * turns, n)
    pts = [(0.5 * w * math.cos(float(t)), 0.5 * h * math.sin(float(t))) for t in ts]
    return [_jitter_pts(pts, rng, 0.02)]


def _arrow(rng: np.random.Generator) -> Cluster:
    length = float(rng.uniform(0.8, 1.8))
    angle = float(rng.uniform(0.0, math.tau))
    ca, sa = math.cos(angle), math.sin(angle)
    head = float(rng.uniform(0.18, 0.35)) * length

    def rot(px: float, py: float) -> tuple[float, float]:
        return (px * ca - py * sa, px * sa + py * ca)

    shaft = [rot(float(t) * length, 0.0) for t in np.linspace(0.0, 1.0, 8)]
    h1 = [rot(length - head, -0.55 * head), rot(length, 0.0)]
    h2 = [rot(length - head, 0.55 * head), rot(length, 0.0)]
    if rng.random() < 0.5:
        return [_jitter_pts(shaft, rng), _jitter_pts(h1 + h2[1:], rng)]
    return [_jitter_pts(shaft, rng), _jitter_pts(h1, rng), _jitter_pts(h2, rng)]


def _spiral(rng: np.random.Generator) -> Cluster:
    n = int(rng.integers(24, 48))
    turns = float(rng.uniform(1.8, 3.8))
    direction = 1.0 if rng.random() < 0.5 else -1.0
    ts = np.linspace(0.0, turns * math.tau, n)
    pts = [
        (float(0.1 + 0.08 * t) * math.cos(direction * float(t)),
         float(0.1 + 0.08 * t) * math.sin(direction * float(t)))
        for t in ts
    ]
    return [_jitter_pts(pts, rng, 0.01)]


def _dot_or_hook(rng: np.random.Generator) -> Cluster:
    if rng.random() < 0.5:
        return [[(float(rng.uniform(-1, 1)), float(rng.uniform(-1, 1)))]]
    # Tiny mouse-click hook / stray tick
    n = int(rng.integers(3, 6))
    pts = [(float(i * 0.05), float(rng.uniform(-0.04, 0.04))) for i in range(n)]
    return [_jitter_pts(pts, rng, 0.02)]


def _partial_slice(rng: np.random.Generator, pool: Sequence[Cluster]) -> Cluster:
    cluster = pool[int(rng.integers(0, len(pool)))]
    stroke = cluster[int(rng.integers(0, len(cluster)))]
    if len(stroke) < 4:
        return _dot_or_hook(rng)
    frac = float(rng.uniform(0.25, 0.55))
    keep = max(2, int(len(stroke) * frac))
    start = int(rng.integers(0, max(1, len(stroke) - keep + 1)))
    return [list(stroke[start : start + keep])]


def _normalize_height(cluster: Cluster) -> tuple[Cluster, float, float]:
    pts = [p for s in cluster for p in s]
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    h = max(max_y - min_y, 1.0e-3)
    w = max(max_x - min_x, 1.0e-3)
    cy = 0.5 * (min_y + max_y)
    norm = [[((x - min_x) / h, (y - cy) / h) for x, y in s] for s in cluster]
    return norm, w / h, 1.0


def _concat_word(rng: np.random.Generator, pool: Sequence[Cluster]) -> Cluster:
    n_syms = int(rng.integers(2, 4))
    out: Cluster = []
    cursor_x = 0.0
    for _ in range(n_syms):
        cluster = pool[int(rng.integers(0, len(pool)))]
        norm, width_norm, _ = _normalize_height(cluster)
        scale = float(rng.uniform(0.75, 1.25))
        y_off = float(rng.uniform(-0.15, 0.15))
        for s in norm:
            out.append([(cursor_x + x * scale, y * scale + y_off) for x, y in s])
        cursor_x += width_norm * scale + float(rng.uniform(0.08, 0.30))
    return out


def generate_hard_negatives(
    count: int,
    seed: int = 20261224,
    symbol_pool: Sequence[Cluster] | None = None,
) -> list[Cluster]:
    """Generates `count` diverse CC0-1.0 PDF-annotation hard-negative clusters."""
    rng = np.random.default_rng(seed)
    has_pool = bool(symbol_pool)
    out: list[Cluster] = []
    for _ in range(count):
        r = float(rng.random())
        if r < 0.22:
            out.append(_underline(rng))
        elif r < 0.38:
            out.append(_crossout(rng))
        elif r < 0.52:
            out.append(_box_or_oval(rng))
        elif r < 0.62:
            out.append(_arrow(rng))
        elif r < 0.70:
            out.append(_spiral(rng))
        elif r < 0.76 or not has_pool:
            out.append(_dot_or_hook(rng))
        elif r < 0.88:
            assert symbol_pool is not None
            out.append(_partial_slice(rng, symbol_pool))
        else:
            assert symbol_pool is not None
            out.append(_concat_word(rng, symbol_pool))
    return out
