"""Generates and verifies 100 golden 32x32 rasterization parity clusters."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ML_LAB_DIR = Path(__file__).resolve().parents[1]
if str(ML_LAB_DIR) not in sys.path:
    sys.path.insert(0, str(ML_LAB_DIR))

from rasterizer import (  # noqa: E402
    DEFAULT_STROKE_WIDTH_PX,
    RASTER_PIXELS,
    RASTER_SIZE,
    augment_strokes,
    rasterize_strokes,
)

GOLDEN_PATH = Path(__file__).resolve().parent / "golden_clusters.json"


def _build_100_clusters() -> list[dict]:
    rng = np.random.default_rng(20261224)
    cases: list[dict] = []

    def add(name: str, strokes: list[list[tuple[float, float]]], width: float = DEFAULT_STROKE_WIDTH_PX) -> None:
        arr = rasterize_strokes(strokes, stroke_width_px=width)
        cases.append(
            {
                "name": name,
                "stroke_width_px": float(width),
                "strokes": [[[float(x), float(y)] for x, y in s] for s in strokes],
                "expected": [float(v) for v in arr.reshape(-1)],
            }
        )

    # Edge cases (10)
    add("empty", [])
    add("single_dot_origin", [[(0.0, 0.0)]])
    add("single_dot_offset", [[(123.5, -456.25)]])
    add("dup_points", [[(10.0, 20.0), (10.0, 20.0), (10.0, 20.0)]])
    add("hline_pos", [[(0.0, 5.0), (100.0, 5.0)]])
    add("vline_neg", [[(-7.0, -50.0), (-7.0, 50.0)]])
    add("diag_tiny", [[(0.0, 0.0), (1e-4, 1e-4)]])
    add("diag_huge", [[(-5e4, 2e4), (5e4, -2e4)]])
    add("width_narrow", [[(0.0, 0.0), (10.0, 20.0), (20.0, 0.0)]], width=1.6)
    add("width_wide", [[(0.0, 0.0), (10.0, 20.0), (20.0, 0.0)]], width=2.4)

    # Hand-crafted canonical multi-stroke templates (10)
    add("plus", [[(0.0, 5.0), (10.0, 5.0)], [(5.0, 0.0), (5.0, 10.0)]])
    add("equal", [[(0.0, 3.0), (10.0, 3.0)], [(0.0, 7.0), (10.0, 7.0)]])
    add("neq", [[(0.0, 3.0), (10.0, 3.0)], [(0.0, 7.0), (10.0, 7.0)], [(2.0, 10.0), (8.0, 0.0)]])
    add("pi", [[(0.0, 1.0), (10.0, 1.0)], [(2.5, 1.0), (2.5, 9.0)], [(7.5, 1.0), (7.5, 9.0)]])
    add("sigma_upper", [[(9.0, 0.0), (0.0, 0.0), (5.0, 5.0), (0.0, 10.0), (9.0, 10.0)]])
    add("integral", [[(6.0, 0.0), (4.5, 1.5), (4.0, 5.0), (3.5, 8.5), (2.0, 10.0)]])
    add("leq", [[(9.0, 1.0), (1.0, 4.5), (9.0, 8.0)], [(1.0, 10.0), (9.0, 10.0)]])
    add("forall", [[(0.0, 0.0), (5.0, 10.0), (10.0, 0.0)], [(2.0, 5.0), (8.0, 5.0)]])
    add("circle_approx", [[(math.cos(t), math.sin(t)) for t in np.linspace(0.0, 2.0 * math.pi, 24)]])
    add("multi_dot_plus_seg", [[(0.0, 0.0)], [(10.0, 0.0), (10.0, 10.0)], [(0.0, 10.0)]])

    # 80 randomized multi-stroke clusters spanning varied aspect ratios & widths
    for i in range(80):
        n_strokes = int(rng.integers(1, 5))
        origin_x = float(rng.uniform(-200.0, 200.0))
        origin_y = float(rng.uniform(-200.0, 200.0))
        scale_x = float(rng.uniform(0.5, 80.0))
        scale_y = float(rng.uniform(0.5, 80.0))
        strokes: list[list[tuple[float, float]]] = []
        for _ in range(n_strokes):
            n_pts = int(rng.integers(1, 14))
            pts = []
            x = origin_x + float(rng.uniform(-0.5, 0.5)) * scale_x
            y = origin_y + float(rng.uniform(-0.5, 0.5)) * scale_y
            pts.append((x, y))
            for _ in range(n_pts - 1):
                x += float(rng.normal(0.0, 0.35)) * scale_x
                y += float(rng.normal(0.0, 0.35)) * scale_y
                pts.append((x, y))
            strokes.append(pts)
        width = float(rng.choice([1.6, 1.8, 2.0, 2.2, 2.4]))
        add(f"rand_{i:02d}", strokes, width=width)

    assert len(cases) == 100
    return cases


def test_golden_clusters_fixture_matches_python() -> None:
    if not GOLDEN_PATH.is_file():
        GOLDEN_PATH.write_text(json.dumps(_build_100_clusters()), encoding="utf-8")
    cases = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    assert len(cases) == 100
    for case in cases:
        got = rasterize_strokes(case["strokes"], stroke_width_px=case["stroke_width_px"]).reshape(-1)
        exp = np.asarray(case["expected"], dtype=np.float32)
        assert got.shape == (RASTER_PIXELS,)
        assert np.all(np.isfinite(got))
        assert float(got.min()) >= 0.0
        assert float(got.max()) <= 1.0
        assert float(np.max(np.abs(got - exp))) <= (1.0 / 255.0)


def test_augment_strokes_preserves_shape_and_bounds() -> None:
    rng = np.random.default_rng(7)
    base = [[(0.0, 0.0), (10.0, 0.0)], [(5.0, -5.0), (5.0, 5.0)]]
    for _ in range(25):
        aug, width = augment_strokes(base, rng)
        assert len(aug) == 2
        assert 1.6 <= width <= 2.4
        img = rasterize_strokes(aug, stroke_width_px=width)
        assert img.shape == (RASTER_SIZE, RASTER_SIZE)
        assert np.all(np.isfinite(img))
        assert float(img.sum()) > 10.0


def test_classes_json_frozen_contract() -> None:
    classes_path = ML_LAB_DIR / "classes.json"
    data = json.loads(classes_path.read_text(encoding="utf-8"))
    assert data["num_classes"] == 45
    assert data["reject_index"] == 44
    classes = data["classes"]
    assert len(classes) == 45
    assert [c["index"] for c in classes] == list(range(45))
    assert classes[44]["id"] == "__reject__"
    assert len({c["id"] for c in classes}) == 45


if __name__ == "__main__":
    GOLDEN_PATH.parent.mkdir(parents=True, exist_ok=True)
    GOLDEN_PATH.write_text(json.dumps(_build_100_clusters()), encoding="utf-8")
    print(f"Wrote 100 golden clusters to {GOLDEN_PATH}")
