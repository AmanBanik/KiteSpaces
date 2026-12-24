"""Builds writer-disjoint, commercial-clean D1 dataset artifacts for KiteSpaces Snappy 2D-CNN.

Sources (all strictly commercial-clean; zero MathWriting/CROHME):
- HWRT / Detexify raw online strokes (`ODbL-1.0`) from Zenodo record 50022
- Google Quick, Draw! simplified vectors (`CC-BY-4.0`) — 14 non-math doodle categories
- Locally generated PDF-annotation hard negatives (`CC0-1.0`) via `synthetic_negatives.py`

Outputs (under untracked `ml-datasets/prepared/`):
- `train_clusters.pkl`: raw vector clusters `(strokes, label)` for on-the-fly vector augmentation in D2
- `cal_x.npy`, `cal_y.npy`: unaugmented 32x32 float32 bitmaps for temperature scaling
- `val_x.npy`, `val_y.npy`: unaugmented writer-disjoint 32x32 float32 bitmaps for final evaluation
- `val_ood_x.npy`: unaugmented OOD / `__reject__` subset for false-trigger benchmarking
- `dataset_manifest.json`: SHA-256 provenance, licenses, per-class counts, writer-disjoint proof
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import pickle
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

ML_LAB_DIR = Path(__file__).resolve().parent
if str(ML_LAB_DIR) not in sys.path:
    sys.path.insert(0, str(ML_LAB_DIR))

from rasterizer import rasterize_strokes  # noqa: E402
from synthetic_negatives import generate_hard_negatives  # noqa: E402
from verify_dataset_manifest import verify_manifest  # noqa: E402

Stroke = list[tuple[float, float]]
Cluster = list[Stroke]

# HWRT symbol_id mapping verified directly against `symbols.csv` from Zenodo 50022.
HWRT_SYMBOL_MAP: dict[str, tuple[int, ...]] = {
    "alpha": (82,),
    "beta": (87,),
    "gamma": (117,),
    "delta": (151,),
    "Delta": (152,),
    "epsilon": (157, 158),       # \epsilon, \varepsilon
    "theta": (155, 837),         # \theta, \vartheta
    "lambda": (162,),
    "mu": (164,),
    "pi": (81,),
    "rho": (169, 170),           # \rho, \varrho
    "sigma": (89,),
    "Sigma": (116,),
    "tau": (171,),
    "phi": (174, 176),           # \phi, \varphi
    "omega": (180,),
    "plus": (196,),
    "minus": (195,),
    "neq": (698,),
    "approx": (601,),
    "leq": (185, 728),           # \leq, \leqslant
    "geq": (186, 711),           # \geq, \geqslant
    "lt": (187,),
    "gt": (188,),
    "times": (513,),
    "div": (526,),
    "pm": (524,),
    "infty": (944,),
    "propto": (194, 644),        # \propto, \varpropto
    "equiv": (603,),
    "rightarrow": (59, 823),     # \rightarrow, \shortrightarrow
    "int": (183,),
    "sum": (88,),
    "prod": (574,),
    "partial": (182,),
    "nabla": (951,),
    "sqrt": (960,),              # \sqrt{}
    "in": (888,),
    "notin": (889,),
    "subset": (189,),
    "cup": (511,),
    "cap": (530,),
    "forall": (882,),
}

# 12 unambiguous Quick, Draw! doodle categories for `__reject__`.
# Note: `triangle` (== Delta) and `line` (== minus) are excluded because after
# aspect-preserving 24x24 normalization they are visually identical to valid STEM symbols
# (long underlines are rejected geometrically in `kite-ui` using raw PDF stroke aspect ratio).
QUICKDRAW_CATEGORIES = (
    "squiggle",
    "zigzag",
    "circle",
    "square",
    "cloud",
    "star",
    "lightning",
    "face",
    "house",
    "ocean",
    "snake",
    "rainbow",
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


# HWRT bulk/anonymous Detexify contributor bucket (138k rows from many anonymous web users).
HWRT_ANONYMOUS_USER_ID = "16925"


def _split_for_sample(user_id: str, raw_data: str) -> tuple[str, bool]:
    """Deterministic 75/10/15 split.

    Identified writers (`user_id != "16925"`) are assigned strictly as a whole writer
    so `train`/`cal`/`val` have zero identified-writer overlap. The anonymous Detexify
    bulk bucket (`"16925"`) is split deterministically by stroke-payload hash.
    """
    is_anonymous = user_id == f"hwrt:{HWRT_ANONYMOUS_USER_ID}"
    key = f"anon:{raw_data}" if is_anonymous else user_id
    digest = hashlib.blake2b(key.encode("utf-8"), digest_size=4).digest()
    bucket = int.from_bytes(digest, "little") % 100
    if bucket < 75:
        return "train", is_anonymous
    if bucket < 85:
        return "cal", is_anonymous
    return "val", is_anonymous


def _split_for_key(key: str) -> str:
    """Deterministic 75/10/15 split for Quick, Draw! sample IDs."""
    digest = hashlib.blake2b(key.encode("utf-8"), digest_size=4).digest()
    bucket = int.from_bytes(digest, "little") % 100
    if bucket < 75:
        return "train"
    if bucket < 85:
        return "cal"
    return "val"


def _stroke_bbox(stroke: Stroke) -> tuple[float, float, float, float]:
    xs = [p[0] for p in stroke]
    ys = [p[1] for p in stroke]
    return min(xs), min(ys), max(xs), max(ys)


def _is_flat_bar(stroke: Stroke) -> bool:
    if len(stroke) < 2:
        return False
    min_x, min_y, max_x, max_y = _stroke_bbox(stroke)
    w = max_x - min_x
    h = max_y - min_y
    return w > 1.0 and h / w < 0.30


def _derive_equal_from_equiv(cluster: Cluster) -> Cluster | None:
    """Takes two adjacent horizontal bars from a clean 3-bar `\\equiv` symbol."""
    if len(cluster) != 3 or not all(_is_flat_bar(s) for s in cluster):
        return None
    bars = sorted(cluster, key=lambda s: 0.5 * (_stroke_bbox(s)[1] + _stroke_bbox(s)[3]))
    # Pick top pair or bottom pair deterministically based on coordinate parity.
    cx = bars[0][0][0]
    return [bars[0], bars[1]] if int(abs(cx)) % 2 == 0 else [bars[1], bars[2]]


def _derive_equal_from_neq(cluster: Cluster) -> Cluster | None:
    """Removes the diagonal slash from a clean 3-stroke `\\neq` symbol."""
    if len(cluster) != 3:
        return None
    flat = [s for s in cluster if _is_flat_bar(s)]
    if len(flat) != 2:
        return None
    return sorted(flat, key=lambda s: 0.5 * (_stroke_bbox(s)[1] + _stroke_bbox(s)[3]))


def _derive_minus_from_equiv(cluster: Cluster) -> Cluster | None:
    """Takes the middle horizontal bar from a clean 3-bar `\\equiv` symbol."""
    if len(cluster) != 3 or not all(_is_flat_bar(s) for s in cluster):
        return None
    bars = sorted(cluster, key=lambda s: 0.5 * (_stroke_bbox(s)[1] + _stroke_bbox(s)[3]))
    return [bars[1]]


def _derive_plus_from_pm(cluster: Cluster) -> Cluster | None:
    """Removes the bottom horizontal bar from a clean 3-stroke `\\pm` symbol."""
    if len(cluster) != 3:
        return None
    # Identify the lowest stroke (strictly horizontal bar below the others).
    ranked = sorted(cluster, key=lambda s: 0.5 * (_stroke_bbox(s)[1] + _stroke_bbox(s)[3]))
    bottom = ranked[2]
    if not _is_flat_bar(bottom):
        return None
    top_two = [ranked[0], ranked[1]]
    top_max_y = max(_stroke_bbox(s)[3] for s in top_two)
    bot_cy = 0.5 * (_stroke_bbox(bottom)[1] + _stroke_bbox(bottom)[3])
    if bot_cy <= top_max_y * 0.85:
        return None
    return top_two


def _parse_hwrt_strokes(raw_json: str) -> Cluster | None:
    try:
        raw = json.loads(raw_json)
    except json.JSONDecodeError:
        return None
    cluster: Cluster = []
    for raw_stroke in raw:
        pts: Stroke = []
        for p in raw_stroke:
            x = float(p["x"])
            y = float(p["y"])
            if np.isfinite(x) and np.isfinite(y):
                pts.append((x, y))
        if pts:
            cluster.append(pts)
    return cluster if cluster else None


def _rasterize_split(items: list[tuple[Cluster, int]]) -> tuple[np.ndarray, np.ndarray]:
    n = len(items)
    xs = np.empty((n, 1, 32, 32), dtype=np.float32)
    ys = np.empty((n,), dtype=np.int64)
    for idx, (cluster, label) in enumerate(items):
        xs[idx, 0] = rasterize_strokes(cluster)
        ys[idx] = label
    return xs, ys


def build_dataset(
    hwrt_dir: Path,
    quickdraw_dir: Path,
    out_dir: Path,
    classes_path: Path,
    max_per_class_train: int = 1200,
    max_per_class_cal: int = 140,
    max_per_class_val: int = 250,
    qd_per_category: int = 760,
    synthetic_neg_train: int = 3800,
    synthetic_neg_cal: int = 500,
    synthetic_neg_val: int = 900,
) -> Path:
    classes_data = json.loads(classes_path.read_text(encoding="utf-8"))
    class_id_to_idx = {c["id"]: int(c["index"]) for c in classes_data["classes"]}
    reject_idx = int(classes_data["reject_index"])

    sid_to_class: dict[int, int] = {}
    for cid, sids in HWRT_SYMBOL_MAP.items():
        idx = class_id_to_idx[cid]
        for sid in sids:
            sid_to_class[sid] = idx

    eq_idx = class_id_to_idx["equal"]
    plus_idx = class_id_to_idx["plus"]
    minus_idx = class_id_to_idx["minus"]
    equiv_idx = class_id_to_idx["equiv"]
    neq_idx = class_id_to_idx["neq"]
    pm_idx = class_id_to_idx["pm"]

    rng = np.random.default_rng(20261224)

    # Collect HWRT raw items grouped by split & class (writer-disjoint via user_id hash).
    hwrt_by_split: dict[str, dict[int, list[Cluster]]] = {
        "train": defaultdict(list),
        "cal": defaultdict(list),
        "val": defaultdict(list),
    }
    writers_by_split: dict[str, set[str]] = {
        "train": set(),
        "cal": set(),
        "val": set(),
    }

    derived_counts: Counter[str] = Counter()
    derived_caps = {
        "train": {"eq": 1200, "plus": 650, "minus": 450},
        "cal": {"eq": 140, "plus": 90, "minus": 70},
        "val": {"eq": 250, "plus": 150, "minus": 110},
    }
    split_caps = {
        "train": max_per_class_train,
        "cal": max_per_class_cal,
        "val": max_per_class_val,
    }
    anon_counts: Counter[str] = Counter()

    for csv_name in ("train-data.csv", "test-data.csv"):
        csv_path = hwrt_dir / csv_name
        with csv_path.open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f, delimiter=";")
            for row in reader:
                sid = int(row["symbol_id"])
                cls_idx = sid_to_class.get(sid)
                if cls_idx is None:
                    continue
                user_id = f"hwrt:{row['user_id'].strip()}"
                raw_data = row["data"]
                split, is_anon = _split_for_sample(user_id, raw_data)
                cluster = _parse_hwrt_strokes(raw_data)
                if cluster is None:
                    continue

                if is_anon:
                    anon_counts[split] += 1
                else:
                    writers_by_split[split].add(user_id)

                cap = split_caps[split]
                if len(hwrt_by_split[split][cls_idx]) < cap:
                    hwrt_by_split[split][cls_idx].append(cluster)

                # Authentic real-human derived samples for symbols under-represented in Detexify
                # (preserving exact split assignment so zero leakage occurs).
                d_caps = derived_caps[split]
                if cls_idx == equiv_idx:
                    if derived_counts[f"{split}:eq"] < d_caps["eq"] and len(hwrt_by_split[split][eq_idx]) < cap:
                        eq_c = _derive_equal_from_equiv(cluster)
                        if eq_c is not None:
                            hwrt_by_split[split][eq_idx].append(eq_c)
                            derived_counts[f"{split}:eq"] += 1
                    if derived_counts[f"{split}:minus"] < d_caps["minus"] and len(hwrt_by_split[split][minus_idx]) < cap:
                        m_c = _derive_minus_from_equiv(cluster)
                        if m_c is not None:
                            hwrt_by_split[split][minus_idx].append(m_c)
                            derived_counts[f"{split}:minus"] += 1
                elif (
                    cls_idx == neq_idx
                    and derived_counts[f"{split}:eq"] < d_caps["eq"]
                    and len(hwrt_by_split[split][eq_idx]) < cap
                ):
                    eq_c = _derive_equal_from_neq(cluster)
                    if eq_c is not None:
                        hwrt_by_split[split][eq_idx].append(eq_c)
                        derived_counts[f"{split}:eq"] += 1
                elif (
                    cls_idx == pm_idx
                    and derived_counts[f"{split}:plus"] < d_caps["plus"]
                    and len(hwrt_by_split[split][plus_idx]) < cap
                ):
                    p_c = _derive_plus_from_pm(cluster)
                    if p_c is not None:
                        hwrt_by_split[split][plus_idx].append(p_c)
                        derived_counts[f"{split}:plus"] += 1

    # Verify strict zero writer overlap across splits.
    assert not (writers_by_split["train"] & writers_by_split["cal"]), "train/cal writer leak!"
    assert not (writers_by_split["train"] & writers_by_split["val"]), "train/val writer leak!"
    assert not (writers_by_split["cal"] & writers_by_split["val"]), "cal/val writer leak!"

    # Parse Quick, Draw! simplified vectors (`CC-BY-4.0`) for `__reject__` (index 44).
    qd_by_split: dict[str, list[Cluster]] = {"train": [], "cal": [], "val": []}
    qd_sources: list[dict[str, Any]] = []
    for cat in QUICKDRAW_CATEGORIES:
        ndjson_path = quickdraw_dir / f"{cat}.ndjson"
        if not ndjson_path.is_file():
            raise FileNotFoundError(f"missing Quick, Draw! file: {ndjson_path}")
        cat_count = 0
        with ndjson_path.open("r", encoding="utf-8") as f:
            for line in f:
                if cat_count >= qd_per_category:
                    break
                if not line.strip():
                    continue
                rec = json.loads(line)
                key_id = str(rec.get("key_id", f"{cat}:{cat_count}"))
                drawing = rec.get("drawing", [])
                cluster: Cluster = []
                for s in drawing:
                    if len(s) >= 2 and len(s[0]) == len(s[1]) and len(s[0]) > 0:
                        cluster.append([(float(x), float(y)) for x, y in zip(s[0], s[1])])
                if not cluster:
                    continue
                split = _split_for_key(f"qd:{cat}:{key_id}")
                qd_by_split[split].append(cluster)
                cat_count += 1
        qd_sources.append(
            {
                "name": f"quickdraw_{cat}",
                "license": "CC-BY-4.0",
                "url": f"https://storage.googleapis.com/quickdraw_dataset/full/simplified/{cat}.ndjson",
                "sha256": _sha256_file(ndjson_path),
                "samples": cat_count,
            }
        )

    # Assemble final split lists (positive symbols + QuickDraw + synthetic PDF-habit negatives).
    splits: dict[str, list[tuple[Cluster, int]]] = {"train": [], "cal": [], "val": []}
    split_ood: dict[str, list[tuple[Cluster, int]]] = {"train": [], "cal": [], "val": []}
    syn_counts = {"train": synthetic_neg_train, "cal": synthetic_neg_cal, "val": synthetic_neg_val}
    total_class_counts: Counter[int] = Counter()

    for split_idx, split in enumerate(("train", "cal", "val")):
        symbol_pool: list[Cluster] = []
        for cls_idx in range(reject_idx):
            cls_items = hwrt_by_split[split][cls_idx]
            for c in cls_items:
                splits[split].append((c, cls_idx))
                total_class_counts[cls_idx] += 1
                if len(symbol_pool) < 4000:
                    symbol_pool.append(c)

        # Synthetic hard negatives drawn strictly from this split's own symbol pool.
        syn_negs = generate_hard_negatives(
            syn_counts[split], seed=20261224 + split_idx * 97, symbol_pool=symbol_pool
        )
        for c in qd_by_split[split]:
            splits[split].append((c, reject_idx))
            split_ood[split].append((c, reject_idx))
            total_class_counts[reject_idx] += 1
        for c in syn_negs:
            splits[split].append((c, reject_idx))
            split_ood[split].append((c, reject_idx))
            total_class_counts[reject_idx] += 1

        rng.shuffle(splits[split])

    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "train_clusters.pkl").open("wb") as f:
        pickle.dump(splits["train"], f, protocol=pickle.HIGHEST_PROTOCOL)

    cal_x, cal_y = _rasterize_split(splits["cal"])
    val_x, val_y = _rasterize_split(splits["val"])
    val_ood_x, _ = _rasterize_split(split_ood["val"])

    np.save(out_dir / "cal_x.npy", cal_x)
    np.save(out_dir / "cal_y.npy", cal_y)
    np.save(out_dir / "val_x.npy", val_x)
    np.save(out_dir / "val_y.npy", val_y)
    np.save(out_dir / "val_ood_x.npy", val_ood_x)

    hwrt_tar = hwrt_dir / "2015-01-28-data.tar"
    sources: list[dict[str, Any]] = [
        {
            "name": "hwrt_2015_01_28",
            "license": "ODbL-1.0",
            "url": "https://zenodo.org/records/50022/files/2015-01-28-data.tar",
            "sha256": _sha256_file(hwrt_tar) if hwrt_tar.is_file() else "",
            "note": "Produced Work neural network weights; derived equal/plus/minus from equiv/neq/pm preserve user_id split",
        },
        *qd_sources,
        {
            "name": "synthetic_pdf_habits",
            "license": "CC0-1.0",
            "url": "local://ml-lab/synthetic_negatives.py",
            "sha256": _sha256_file(ML_LAB_DIR / "synthetic_negatives.py"),
            "samples": sum(syn_counts.values()),
        },
    ]

    manifest = {
        "schema_version": 1,
        "classes_json_sha256": _sha256_file(classes_path),
        "num_classes": 45,
        "reject_index": reject_idx,
        "writer_overlap": {
            "train_cal": len(writers_by_split["train"] & writers_by_split["cal"]),
            "train_val": len(writers_by_split["train"] & writers_by_split["val"]),
            "cal_val": len(writers_by_split["cal"] & writers_by_split["val"]),
        },
        "identified_writer_counts": {k: len(v) for k, v in writers_by_split.items()},
        "anonymous_bucket_16925_counts": dict(sorted(anon_counts.items())),
        "split_totals": {k: len(v) for k, v in splits.items()},
        "val_ood_count": int(len(val_ood_x)),
        "derived_counts": dict(sorted(derived_counts.items())),
        "split_class_counts": {
            split: {
                str(cls_idx): sum(1 for _, y in splits[split] if y == cls_idx)
                for cls_idx in range(45)
            }
            for split in ("train", "cal", "val")
        },
        "class_counts": {str(i): int(total_class_counts[i]) for i in range(45)},
        "sources": sources,
    }

    manifest_path = out_dir / "dataset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    errs = verify_manifest(manifest_path)
    if errs:
        raise RuntimeError("Manifest license verification failed:\n" + "\n".join(errs))

    print(f"Prepared D1 dataset in {out_dir}")
    print(f"  splits: train={len(splits['train'])} cal={len(cal_y)} val={len(val_y)} val_ood={len(val_ood_x)}")
    print(f"  writers (identified): {manifest['identified_writer_counts']} overlap={manifest['writer_overlap']}")
    print(f"  anonymous bucket 16925 rows: {manifest['anonymous_bucket_16925_counts']}")
    print(f"  derived: {dict(sorted(derived_counts.items()))}")
    min_tr = min(manifest["split_class_counts"]["train"].values())
    min_va = min(manifest["split_class_counts"]["val"].values())
    print(f"  min class count: train={min_tr} val={min_va}")
    return manifest_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Build writer-disjoint M6.5-D D1 dataset")
    workspace_root = ML_LAB_DIR.parents[1]
    parser.add_argument("--hwrt-dir", type=Path, default=workspace_root / "ml-datasets/raw/hwrt")
    parser.add_argument("--quickdraw-dir", type=Path, default=workspace_root / "ml-datasets/raw/quickdraw")
    parser.add_argument("--out-dir", type=Path, default=workspace_root / "ml-datasets/prepared")
    parser.add_argument("--classes", type=Path, default=ML_LAB_DIR / "classes.json")
    args = parser.parse_args()
    build_dataset(args.hwrt_dir, args.quickdraw_dir, args.out_dir, args.classes)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
