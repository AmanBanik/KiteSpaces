"""Trains KiteSpaces M6.5-D Depthwise-Separable 32x32 2D-CNN on RTX 5060 (tf_sm120).

- Keeps `tf_sm120` 100% untouched (zero `tf2onnx`, zero pip installs).
- Uses class-balanced real-data vector-space augmentations before exact 32x32 rasterization.
- Folds BatchNormalization cleanly into Conv/DWConv weights and saves NCHW arrays to `.npz`
  for direct opset-17 per-axis symmetric INT8 `DequantizeLinear` ONNX export in `.venv-ml`.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import pickle
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ML_LAB_DIR = Path(__file__).resolve().parent
if str(ML_LAB_DIR) not in sys.path:
    sys.path.insert(0, str(ML_LAB_DIR))

from rasterizer import augment_strokes, rasterize_strokes  # noqa: E402
from verify_dataset_manifest import verify_manifest  # noqa: E402


def _raster_worker(args: tuple[list[tuple[list[list[tuple[float, float]]], int, bool]], int]) -> tuple[np.ndarray, np.ndarray]:
    tasks, seed = args
    rng = np.random.default_rng(seed)
    n = len(tasks)
    xs = np.empty((n, 32, 32, 1), dtype=np.float32)
    ys = np.empty((n,), dtype=np.int32)
    for idx, (cluster, label, do_aug) in enumerate(tasks):
        if do_aug:
            aug, width = augment_strokes(cluster, rng)
            img = rasterize_strokes(aug, stroke_width_px=width)
        else:
            img = rasterize_strokes(cluster)
        xs[idx, :, :, 0] = img
        ys[idx] = label
    return xs, ys


def build_augmented_training_arrays(
    train_clusters_path: Path,
    reject_idx: int,
    target_per_pos_class: int,
    target_reject: int,
    seed: int = 20261224,
    workers: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    t0 = time.perf_counter()
    with train_clusters_path.open("rb") as f:
        raw_items = pickle.load(f)

    by_class: dict[int, list] = defaultdict(list)
    for cluster, label in raw_items:
        by_class[int(label)].append(cluster)

    rng = np.random.default_rng(seed)
    tasks: list[tuple] = []

    for cls_idx in range(reject_idx):
        pool = by_class[cls_idx]
        if not pool:
            raise RuntimeError(f"training split has zero samples for class {cls_idx}")
        # Always include 1x unaugmented real samples to match clean inference distribution.
        for c in pool:
            tasks.append((c, cls_idx, False))
        # Fill remaining target with vector-space augmented samples.
        need = max(target_per_pos_class - len(pool), 0)
        if need > 0:
            picks = rng.integers(0, len(pool), size=need)
            for p in picks:
                tasks.append((pool[int(p)], cls_idx, True))

    rej_pool = by_class[reject_idx]
    for c in rej_pool:
        tasks.append((c, reject_idx, False))
    rej_need = max(target_reject - len(rej_pool), 0)
    if rej_need > 0:
        picks = rng.integers(0, len(rej_pool), size=rej_need)
        for p in picks:
            tasks.append((rej_pool[int(p)], reject_idx, True))

    rng.shuffle(tasks)
    n_workers = max(1, min(workers, mp.cpu_count()))
    chunk_size = (len(tasks) + n_workers - 1) // n_workers
    chunks = [
        (tasks[i : i + chunk_size], seed + 1009 * (k + 1))
        for k, i in enumerate(range(0, len(tasks), chunk_size))
    ]

    if n_workers > 1:
        with mp.Pool(processes=n_workers) as pool:
            parts = pool.map(_raster_worker, chunks)
    else:
        parts = [_raster_worker(chunks[0])]

    x_all = np.concatenate([p[0] for p in parts], axis=0)
    y_all = np.concatenate([p[1] for p in parts], axis=0)
    dt = time.perf_counter() - t0
    rej_frac = 100.0 * float((y_all == reject_idx).mean())
    print(f"Prepared {len(y_all)} training bitmaps in {dt:.1f}s (workers={n_workers}, __reject__={rej_frac:.1f}%)")
    return x_all, y_all


def _fold_conv_bn(kernel_hwio: np.ndarray, gamma: np.ndarray, beta: np.ndarray, mean: np.ndarray, var: np.ndarray, eps: float) -> tuple[np.ndarray, np.ndarray]:
    """Folds BatchNorm into standard Conv2D kernel (returns NCHW `(O, I, kH, kW)` + `(O,)` bias)."""
    inv_std = gamma / np.sqrt(var + eps)
    w_nchw = np.transpose(kernel_hwio, (3, 2, 0, 1)).astype(np.float32)
    w_folded = w_nchw * inv_std.reshape(-1, 1, 1, 1).astype(np.float32)
    b_folded = (beta - mean * inv_std).astype(np.float32)
    return w_folded, b_folded


def _fold_dwconv_bn(kernel_hwin: np.ndarray, gamma: np.ndarray, beta: np.ndarray, mean: np.ndarray, var: np.ndarray, eps: float) -> tuple[np.ndarray, np.ndarray]:
    """Folds BatchNorm into DepthwiseConv2D (multiplier=1; returns ONNX `(C, 1, kH, kW)` + `(C,)` bias)."""
    inv_std = gamma / np.sqrt(var + eps)
    # Keras depthwise kernel is (kH, kW, C_in, 1); ONNX grouped Conv (group=C) expects (C_in, 1, kH, kW).
    w_nchw = np.transpose(kernel_hwin, (2, 3, 0, 1)).astype(np.float32)
    w_folded = w_nchw * inv_std.reshape(-1, 1, 1, 1).astype(np.float32)
    b_folded = (beta - mean * inv_std).astype(np.float32)
    return w_folded, b_folded


def main() -> int:
    parser = argparse.ArgumentParser(description="Train M6.5-D Snappy DS-CNN on RTX 5060 (tf_sm120)")
    workspace_root = ML_LAB_DIR.parents[1]
    parser.add_argument("--data-dir", type=Path, default=workspace_root / "ml-datasets/prepared")
    parser.add_argument("--classes", type=Path, default=ML_LAB_DIR / "classes.json")
    parser.add_argument("--out-npz", type=Path, default=workspace_root / "ml-datasets/prepared/snappy_2d_weights.npz")
    parser.add_argument("--epochs", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--target-pos", type=int, default=2200)
    parser.add_argument("--target-reject", type=int, default=26000)
    parser.add_argument("--lr", type=float, default=2.5e-3)
    parser.add_argument("--seed", type=int, default=20261224)
    args = parser.parse_args()

    errs = verify_manifest(args.data_dir / "dataset_manifest.json")
    if errs:
        raise RuntimeError("Dataset license verification failed:\n" + "\n".join(errs))

    classes_data = json.loads(args.classes.read_text(encoding="utf-8"))
    num_classes = int(classes_data["num_classes"])
    reject_idx = int(classes_data["reject_index"])

    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers

    tf.keras.utils.set_random_seed(args.seed)
    gpus = tf.config.list_physical_devices("GPU")
    print(f"TF {tf.__version__} GPUs: {gpus}")
    for g in gpus:
        tf.config.experimental.set_memory_growth(g, True)

    train_x, train_y = build_augmented_training_arrays(
        args.data_dir / "train_clusters.pkl",
        reject_idx=reject_idx,
        target_per_pos_class=args.target_pos,
        target_reject=args.target_reject,
        seed=args.seed,
    )
    # Prepare validation & calibration arrays in NHWC for Keras.
    val_x = np.transpose(np.load(args.data_dir / "val_x.npy"), (0, 2, 3, 1)).astype(np.float32)
    val_y = np.load(args.data_dir / "val_y.npy").astype(np.int32)
    train_y_oh = np.eye(num_classes, dtype=np.float32)[train_y]
    val_y_oh = np.eye(num_classes, dtype=np.float32)[val_y]

    # Build clean BN-foldable Depthwise-Separable 2D-CNN (~32K params folded -> ~38-45 KB INT8 ONNX).
    inp = keras.Input(shape=(32, 32, 1), name="image")

    def conv_bn_relu6(x, filters: int, kernel: int, stride: int, name: str):
        x = layers.Conv2D(filters, kernel, strides=stride, padding="same", use_bias=False, name=f"{name}_conv")(x)
        x = layers.BatchNormalization(epsilon=1e-5, name=f"{name}_bn")(x)
        x = layers.ReLU(max_value=6.0, name=f"{name}_relu6")(x)
        return x

    def dw_sep_block(x, out_ch: int, stride: int, name: str):
        x = layers.DepthwiseConv2D(3, strides=stride, padding="same", use_bias=False, name=f"{name}_dw")(x)
        x = layers.BatchNormalization(epsilon=1e-5, name=f"{name}_dw_bn")(x)
        x = layers.ReLU(max_value=6.0, name=f"{name}_dw_relu6")(x)
        x = layers.Conv2D(out_ch, 1, strides=1, padding="valid", use_bias=False, name=f"{name}_pw")(x)
        x = layers.BatchNormalization(epsilon=1e-5, name=f"{name}_pw_bn")(x)
        x = layers.ReLU(max_value=6.0, name=f"{name}_pw_relu6")(x)
        return x

    x = conv_bn_relu6(inp, 24, 3, 1, "stem")
    x = dw_sep_block(x, 32, 2, "b1")
    x = dw_sep_block(x, 48, 1, "b2")
    x = dw_sep_block(x, 72, 2, "b3")
    x = dw_sep_block(x, 104, 1, "b4")
    x = dw_sep_block(x, 144, 2, "b5")
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(0.20, name="drop")(x)
    logits = layers.Dense(num_classes, name="head")(x)

    model = keras.Model(inp, logits, name="snappy_2d_dscnn")
    model.summary()

    steps_per_epoch = int(np.ceil(len(train_x) / args.batch_size))
    lr_sched = keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=args.lr,
        decay_steps=steps_per_epoch * args.epochs,
        alpha=0.01,
    )
    opt = keras.optimizers.AdamW(learning_rate=lr_sched, weight_decay=2e-4)
    loss_fn = keras.losses.CategoricalCrossentropy(from_logits=True, label_smoothing=0.04)

    model.compile(optimizer=opt, loss=loss_fn, metrics=["accuracy"])

    ckpt_path = args.out_npz.with_suffix(".best.weights.h5")
    cb = keras.callbacks.ModelCheckpoint(
        filepath=str(ckpt_path),
        monitor="val_accuracy",
        mode="max",
        save_best_only=True,
        save_weights_only=True,
        verbose=1,
    )

    t_train = time.perf_counter()
    hist = model.fit(
        train_x,
        train_y_oh,
        validation_data=(val_x, val_y_oh),
        epochs=args.epochs,
        batch_size=args.batch_size,
        shuffle=True,
        callbacks=[cb],
        verbose=2,
    )
    print(f"Training completed in {time.perf_counter() - t_train:.1f}s")

    model.load_weights(str(ckpt_path))
    val_logits_keras = model.predict(val_x, batch_size=512, verbose=0)
    val_acc = float((val_logits_keras.argmax(axis=1) == val_y).mean())
    print(f"Best checkpoint val top-1 accuracy (45-class): {val_acc * 100:.2f}%")

    # Fold all BatchNorm layers into Conv/DWConv weights & export clean NCHW `.npz`.
    exported: dict[str, np.ndarray] = {}

    def export_conv(prefix: str, conv_name: str, bn_name: str, is_dw: bool = False) -> None:
        k = model.get_layer(conv_name).get_weights()[0]
        gamma, beta, mean, var = model.get_layer(bn_name).get_weights()
        eps = float(model.get_layer(bn_name).epsilon)
        if is_dw:
            w, b = _fold_dwconv_bn(k, gamma, beta, mean, var, eps)
        else:
            w, b = _fold_conv_bn(k, gamma, beta, mean, var, eps)
        exported[f"{prefix}_w"] = w
        exported[f"{prefix}_b"] = b

    export_conv("stem", "stem_conv", "stem_bn", is_dw=False)
    for bname in ("b1", "b2", "b3", "b4", "b5"):
        export_conv(f"{bname}_dw", f"{bname}_dw", f"{bname}_dw_bn", is_dw=True)
        export_conv(f"{bname}_pw", f"{bname}_pw", f"{bname}_pw_bn", is_dw=False)

    head_w, head_b = model.get_layer("head").get_weights()
    # Gemm with transB=1 expects shape (out_features, in_features).
    exported["head_w"] = head_w.T.astype(np.float32)
    exported["head_b"] = head_b.astype(np.float32)

    # Sanity metadata for parity verification in `.venv-ml`.
    exported["parity_sample_x"] = np.transpose(val_x[:32], (0, 3, 1, 2)).astype(np.float32)
    exported["parity_sample_logits"] = val_logits_keras[:32].astype(np.float32)
    exported["best_val_acc"] = np.array([val_acc], dtype=np.float32)
    exported["train_samples"] = np.array([len(train_y)], dtype=np.int64)
    exported["epochs_completed"] = np.array([len(hist.history.get("val_accuracy", []))], dtype=np.int64)

    args.out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out_npz, **exported)
    total_params = sum(v.size for k, v in exported.items() if k.endswith("_w") or k.endswith("_b"))
    print(f"Saved folded NCHW weights to {args.out_npz} ({total_params:,} folded params)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
