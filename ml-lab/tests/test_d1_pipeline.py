"""Tests for D1 commercial-clean manifest verifier and synthetic hard negatives."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ML_LAB_DIR = Path(__file__).resolve().parents[1]
if str(ML_LAB_DIR) not in sys.path:
    sys.path.insert(0, str(ML_LAB_DIR))

from rasterizer import rasterize_strokes  # noqa: E402
from synthetic_negatives import generate_hard_negatives  # noqa: E402
from verify_dataset_manifest import verify_manifest  # noqa: E402


def test_synthetic_hard_negatives_valid_with_and_without_pool() -> None:
    pool = [[[(0.0, 0.0), (10.0, 0.0)], [(5.0, -5.0), (5.0, 5.0)]]]
    for use_pool in (False, True):
        clusters = generate_hard_negatives(40, seed=123, symbol_pool=pool if use_pool else None)
        assert len(clusters) == 40
        for c in clusters:
            img = rasterize_strokes(c)
            assert img.shape == (32, 32)
            assert np.all(np.isfinite(img))
            assert float(img.sum()) > 0.0


def test_verify_manifest_blocks_non_commercial_sources(tmp_path: Path) -> None:
    counts = {str(i): 10 for i in range(45)}

    bad = tmp_path / "bad.json"
    bad.write_text(
        json.dumps(
            {
                "sources": [
                    {"name": "mathwriting", "license": "CC-BY-NC-SA-4.0", "url": "https://example.invalid"}
                ],
                "class_counts": counts,
            }
        ),
        encoding="utf-8",
    )
    errs = verify_manifest(bad)
    assert any("disallowed license" in e for e in errs)
    assert any("mathwriting" in e for e in errs)

    good = tmp_path / "good.json"
    good.write_text(
        json.dumps(
            {
                "sources": [
                    {"name": "hwrt", "license": "ODbL-1.0", "url": "https://zenodo.org/records/50022"},
                    {"name": "quickdraw", "license": "CC-BY-4.0", "url": "https://storage.googleapis.com/quickdraw_dataset"},
                    {"name": "synthetic_pdf_habits", "license": "CC0-1.0", "url": "local://synthetic_negatives.py"},
                ],
                "class_counts": counts,
            }
        ),
        encoding="utf-8",
    )
    assert verify_manifest(good) == []
