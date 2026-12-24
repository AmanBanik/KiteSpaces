"""Exports folded-BN `.npz` weights to opset-17 per-axis INT8 `DequantizeLinear` ONNX,
calibrates scalar temperature `T` on `cal_x`/`cal_y`, and runs all `guide_ml.md` §6 gates.

Runs in isolated `.venv-ml` (`onnx` + `onnxruntime` CPU, zero `tf2onnx`).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

ML_LAB_DIR = Path(__file__).resolve().parent
if str(ML_LAB_DIR) not in sys.path:
    sys.path.insert(0, str(ML_LAB_DIR))


def _quantized_weight_nodes(
    name: str,
    weight_fp32: np.ndarray,
    axis: int = 0,
) -> tuple[list[onnx.TensorProto], onnx.NodeProto, str]:
    """Symmetric per-axis INT8 weight quantization via `DequantizeLinear` (tract-onnx safe)."""
    reduce_axes = tuple(i for i in range(weight_fp32.ndim) if i != axis)
    max_abs = np.max(np.abs(weight_fp32), axis=reduce_axes)
    scales = np.maximum(max_abs / 127.0, 1.0e-8).astype(np.float32)
    bcast = [weight_fp32.shape[axis] if i == axis else 1 for i in range(weight_fp32.ndim)]
    q_w = np.clip(np.round(weight_fp32 / scales.reshape(bcast)), -127, 127).astype(np.int8)
    z_p = np.zeros_like(scales, dtype=np.int8)

    q_name = f"{name}_int8"
    s_name = f"{name}_scale"
    z_name = f"{name}_zp"
    dq_out = f"{name}_dq"
    inits = [
        numpy_helper.from_array(q_w, name=q_name),
        numpy_helper.from_array(scales, name=s_name),
        numpy_helper.from_array(z_p, name=z_name),
    ]
    node = helper.make_node(
        "DequantizeLinear",
        inputs=[q_name, s_name, z_name],
        outputs=[dq_out],
        axis=axis,
    )
    return inits, node, dq_out


def build_onnx_graph(
    weights: dict[str, np.ndarray],
    quantize_int8: bool,
    num_classes: int,
    out_path: Path,
) -> onnx.ModelProto:
    inits: list[onnx.TensorProto] = []
    nodes: list[onnx.NodeProto] = []

    # Shared ReLU6 clip bounds
    inits.append(numpy_helper.from_array(np.array(0.0, dtype=np.float32), name="clip_min"))
    inits.append(numpy_helper.from_array(np.array(6.0, dtype=np.float32), name="clip_max"))

    def add_w(name: str, arr: np.ndarray, axis: int = 0) -> str:
        if quantize_int8:
            w_inits, dq_node, dq_out = _quantized_weight_nodes(name, arr.astype(np.float32), axis=axis)
            inits.extend(w_inits)
            nodes.append(dq_node)
            return dq_out
        inits.append(numpy_helper.from_array(arr.astype(np.float32), name=name))
        return name

    def add_conv(inp: str, prefix: str, kernel: int, stride: int, pads: list[int], groups: int = 1) -> str:
        w = weights[f"{prefix}_w"]
        b = weights[f"{prefix}_b"].astype(np.float32)
        w_in = add_w(f"{prefix}_w", w, axis=0)
        b_name = f"{prefix}_b"
        inits.append(numpy_helper.from_array(b, name=b_name))
        conv_out = f"{prefix}_conv"
        relu_out = f"{prefix}_relu6"
        nodes.append(
            helper.make_node(
                "Conv",
                inputs=[inp, w_in, b_name],
                outputs=[conv_out],
                kernel_shape=[kernel, kernel],
                strides=[stride, stride],
                pads=pads,
                group=groups,
            )
        )
        nodes.append(helper.make_node("Clip", inputs=[conv_out, "clip_min", "clip_max"], outputs=[relu_out]))
        return relu_out

    x = add_conv("image", "stem", kernel=3, stride=1, pads=[1, 1, 1, 1], groups=1)
    for bname, stride in (("b1", 2), ("b2", 1), ("b3", 2), ("b4", 1), ("b5", 2)):
        dw_ch = int(weights[f"{bname}_dw_w"].shape[0])
        # TensorFlow/Keras `padding='same'` on even dims with k=3, s=2 pads [top=0, left=0, bottom=1, right=1].
        dw_pads = [0, 0, 1, 1] if stride == 2 else [1, 1, 1, 1]
        x = add_conv(x, f"{bname}_dw", kernel=3, stride=stride, pads=dw_pads, groups=dw_ch)
        x = add_conv(x, f"{bname}_pw", kernel=1, stride=1, pads=[0, 0, 0, 0], groups=1)

    nodes.append(helper.make_node("GlobalAveragePool", inputs=[x], outputs=["gap"]))
    nodes.append(helper.make_node("Flatten", inputs=["gap"], outputs=["flat"], axis=1))

    hw_in = add_w("head_w", weights["head_w"], axis=0)
    inits.append(numpy_helper.from_array(weights["head_b"].astype(np.float32), name="head_b"))
    nodes.append(helper.make_node("Gemm", inputs=["flat", hw_in, "head_b"], outputs=["logits"], transB=1))

    graph = helper.make_graph(
        nodes=nodes,
        name="snappy_2d_dscnn",
        inputs=[helper.make_tensor_value_info("image", TensorProto.FLOAT, ["N", 1, 32, 32])],
        outputs=[helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["N", num_classes])],
        initializer=inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(out_path))
    return model


def _softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    scaled = logits / max(temperature, 1.0e-4)
    shifted = scaled - np.max(scaled, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=1, keepdims=True)


def _nll(logits: np.ndarray, labels: np.ndarray, temperature: float) -> float:
    probs = _softmax(logits, temperature)
    p_true = np.clip(probs[np.arange(len(labels)), labels], 1.0e-12, 1.0)
    return float(-np.mean(np.log(p_true)))


def _ece(probs: np.ndarray, labels: np.ndarray, bins: int = 15) -> float:
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    acc = (pred == labels).astype(np.float64)
    ece = 0.0
    n = float(len(labels))
    for i in range(bins):
        lo = i / bins
        hi = (i + 1) / bins
        mask = (conf > lo) & (conf <= hi) if i > 0 else (conf >= lo) & (conf <= hi)
        if np.any(mask):
            ece += (float(mask.sum()) / n) * abs(float(acc[mask].mean()) - float(conf[mask].mean()))
    return ece


def fit_temperature(cal_logits: np.ndarray, cal_y: np.ndarray) -> float:
    """Grid + golden-section NLL minimization for scalar temperature T > 0."""
    best_t = 1.0
    best_nll = _nll(cal_logits, cal_y, 1.0)
    for t in np.geomspace(0.25, 4.0, 121):
        val = _nll(cal_logits, cal_y, float(t))
        if val < best_nll:
            best_nll = val
            best_t = float(t)
    # Local refine
    lo, hi = max(0.1, best_t * 0.8), best_t * 1.25
    for t in np.linspace(lo, hi, 81):
        val = _nll(cal_logits, cal_y, float(t))
        if val < best_nll:
            best_nll = val
            best_t = float(t)
    return best_t


def _run_ort(model_path: Path, x: np.ndarray, batch_size: int = 512) -> np.ndarray:
    sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    outs = []
    for i in range(0, len(x), batch_size):
        outs.append(sess.run(["logits"], {"image": x[i : i + batch_size]})[0])
    return np.concatenate(outs, axis=0)


def main() -> int:
    parser = argparse.ArgumentParser(description="Export INT8 Snappy 2D-CNN ONNX and evaluate D2 gates")
    workspace_root = ML_LAB_DIR.parents[1]
    parser.add_argument("--npz", type=Path, default=workspace_root / "ml-datasets/prepared/snappy_2d_weights.npz")
    parser.add_argument("--data-dir", type=Path, default=workspace_root / "ml-datasets/prepared")
    parser.add_argument("--classes", type=Path, default=ML_LAB_DIR / "classes.json")
    parser.add_argument("--out-dir", type=Path, default=workspace_root / "ml-datasets/exported")
    parser.add_argument("--min-prob", type=float, default=0.85)
    parser.add_argument("--min-margin", type=float, default=0.25)
    args = parser.parse_args()

    classes_data = json.loads(args.classes.read_text(encoding="utf-8"))
    num_classes = int(classes_data["num_classes"])
    reject_idx = int(classes_data["reject_index"])
    idx_to_id = {int(c["index"]): c["id"] for c in classes_data["classes"]}

    raw = np.load(args.npz)
    weights = {k: raw[k] for k in raw.files}

    fp32_path = args.out_dir / "snappy_2d_fp32.onnx"
    int8_path = args.out_dir / "snappy_2d_int8.onnx"
    build_onnx_graph(weights, quantize_int8=False, num_classes=num_classes, out_path=fp32_path)
    build_onnx_graph(weights, quantize_int8=True, num_classes=num_classes, out_path=int8_path)

    fp32_bytes = fp32_path.stat().st_size
    int8_bytes = int8_path.stat().st_size
    print(f"Exported FP32: {fp32_path} ({fp32_bytes / 1024:.1f} KB)")
    print(f"Exported INT8: {int8_path} ({int8_bytes / 1024:.1f} KB)")

    # 1. Verify Keras folded-BN parity against FP32 ONNX
    px = weights["parity_sample_x"]
    keras_logits = weights["parity_sample_logits"]
    ort_fp32_sample = _run_ort(fp32_path, px)
    fold_diff = float(np.max(np.abs(keras_logits - ort_fp32_sample)))
    print(f"Keras -> ONNX FP32 max logit diff (BN folding): {fold_diff:.6f}")

    cal_x = np.load(args.data_dir / "cal_x.npy").astype(np.float32)
    cal_y = np.load(args.data_dir / "cal_y.npy").astype(np.int64)
    val_x = np.load(args.data_dir / "val_x.npy").astype(np.float32)
    val_y = np.load(args.data_dir / "val_y.npy").astype(np.int64)
    val_ood_x = np.load(args.data_dir / "val_ood_x.npy").astype(np.float32)

    val_fp32_logits = _run_ort(fp32_path, val_x)
    val_int8_logits = _run_ort(int8_path, val_x)
    acc_fp32 = float((val_fp32_logits.argmax(axis=1) == val_y).mean())
    acc_int8 = float((val_int8_logits.argmax(axis=1) == val_y).mean())
    drop_pp = (acc_fp32 - acc_int8) * 100.0
    print(f"Val top-1 (45-class): FP32={acc_fp32 * 100:.2f}%  INT8={acc_int8 * 100:.2f}%  drop={drop_pp:.2f} pp")

    # 2. Temperature scaling on held-out calibration split
    cal_int8_logits = _run_ort(int8_path, cal_x)
    ece_before = _ece(_softmax(val_int8_logits, 1.0), val_y)
    temp = fit_temperature(cal_int8_logits, cal_y)
    val_probs = _softmax(val_int8_logits, temp)
    ece_after = _ece(val_probs, val_y)
    print(f"Temperature T={temp:.4f} | Val ECE: {ece_before:.4f} -> {ece_after:.4f}")

    # 3. Per-class recall & top confusions
    preds = val_probs.argmax(axis=1)
    recalls = {}
    weak = []
    for cls_idx in range(num_classes):
        mask = val_y == cls_idx
        n_cls = int(mask.sum())
        r = float((preds[mask] == cls_idx).mean()) if n_cls > 0 else 0.0
        recalls[idx_to_id[cls_idx]] = {"recall": round(r, 4), "count": n_cls}
        if r < 0.85:
            weak.append((idx_to_id[cls_idx], r, n_cls))

    confusions: Counter[tuple[str, str]] = Counter()
    for t, p in zip(val_y, preds):
        if t != p:
            confusions[(idx_to_id[int(t)], idx_to_id[int(p)])] += 1

    # Positive-only top-1 & acceptance coverage
    pos_mask = val_y != reject_idx
    pos_top1 = float((preds[pos_mask] == val_y[pos_mask]).mean())
    sorted_p = np.sort(val_probs, axis=1)
    top1_p = sorted_p[:, -1]
    top2_p = sorted_p[:, -2]
    margin = top1_p - top2_p
    accepted = (preds != reject_idx) & (top1_p >= args.min_prob) & (margin >= args.min_margin)
    pos_accept_correct = float(((preds[pos_mask] == val_y[pos_mask]) & accepted[pos_mask]).mean())
    pos_accept_wrong = float(((preds[pos_mask] != val_y[pos_mask]) & accepted[pos_mask]).mean())

    # 4. OOD false-trigger gate on val_ood_x
    ood_logits = _run_ort(int8_path, val_ood_x)
    ood_probs = _softmax(ood_logits, temp)
    ood_pred = ood_probs.argmax(axis=1)
    ood_sorted = np.sort(ood_probs, axis=1)
    ood_margin = ood_sorted[:, -1] - ood_sorted[:, -2]
    ood_fp = (ood_pred != reject_idx) & (ood_sorted[:, -1] >= args.min_prob) & (ood_margin >= args.min_margin)
    ood_fp_rate = float(ood_fp.mean())
    ood_fp_classes = Counter(idx_to_id[int(c)] for c in ood_pred[ood_fp])

    # 5. Latency quick probe (CPU ORT single-sample)
    sess = ort.InferenceSession(str(int8_path), providers=["CPUExecutionProvider"])
    sample = val_x[:1]
    for _ in range(20):
        sess.run(["logits"], {"image": sample})
    t0 = time.perf_counter()
    for _ in range(200):
        sess.run(["logits"], {"image": sample})
    ort_ms = (time.perf_counter() - t0) * 1000.0 / 200.0

    # Save calibration + parity metadata + eval report
    meta = {
        "schema_version": 1,
        "model_file": int8_path.name,
        "model_bytes": int8_bytes,
        "temperature": round(temp, 6),
        "reject_index": reject_idx,
        "min_prob": args.min_prob,
        "min_margin": args.min_margin,
        "num_classes": num_classes,
    }
    (args.out_dir / "snappy_2d_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # Save Rust tract-onnx parity fixture (16 val samples + expected INT8 logits)
    parity_fixture = {
        "temperature": round(temp, 6),
        "samples": [
            {
                "input": [float(v) for v in val_x[i, 0].reshape(-1)],
                "expected_logits": [float(v) for v in val_int8_logits[i]],
                "label": int(val_y[i]),
            }
            for i in range(16)
        ],
    }
    (args.out_dir / "snappy_2d_parity.json").write_text(json.dumps(parity_fixture), encoding="utf-8")

    report = {
        "fp32_bytes": fp32_bytes,
        "int8_bytes": int8_bytes,
        "keras_to_onnx_max_diff": fold_diff,
        "val_top1_fp32": acc_fp32,
        "val_top1_int8": acc_int8,
        "val_pos_top1_int8": pos_top1,
        "fp32_to_int8_drop_pp": drop_pp,
        "temperature": temp,
        "ece_before": ece_before,
        "ece_after": ece_after,
        "pos_accept_correct_rate": pos_accept_correct,
        "pos_accept_wrong_rate": pos_accept_wrong,
        "ood_false_trigger_rate": ood_fp_rate,
        "ood_false_trigger_count": int(ood_fp.sum()),
        "ood_total": int(len(val_ood_x)),
        "ood_fp_top_classes": ood_fp_classes.most_common(10),
        "weak_classes_below_85": weak,
        "top_confusions": confusions.most_common(15),
        "ort_cpu_single_ms": ort_ms,
        "per_class_recall": recalls,
    }
    (args.out_dir / "d2_eval_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== D2 QUANTITATIVE GATES ===")
    print(f"  Size <= 250 KB      : {int8_bytes / 1024:.1f} KB -> {'PASS' if int8_bytes <= 250 * 1024 else 'FAIL'}")
    print(f"  FP32->INT8 <= 1.0pp : {drop_pp:.2f} pp -> {'PASS' if drop_pp <= 1.0 else 'FAIL'}")
    print(f"  Val Top-1 >= 92.0%  : {acc_int8 * 100:.2f}% (pos={pos_top1 * 100:.2f}%) -> {'PASS' if acc_int8 >= 0.92 else 'FAIL'}")
    print(f"  All class >= 85.0%  : {len(weak)} weak -> {'PASS' if not weak else 'FAIL'} {weak}")
    print(f"  OOD FP < 2.0%       : {ood_fp_rate * 100:.2f}% ({int(ood_fp.sum())}/{len(val_ood_x)}) -> {'PASS' if ood_fp_rate < 0.02 else 'FAIL'}")
    print(f"  Pos accept@gate     : correct={pos_accept_correct * 100:.2f}% wrong={pos_accept_wrong * 100:.2f}%")
    print(f"  ORT CPU single ms   : {ort_ms:.3f} ms")
    print(f"  Top confusions      : {confusions.most_common(10)}")
    if ood_fp_classes:
        print(f"  OOD FP top classes  : {ood_fp_classes.most_common(8)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
