#!/usr/bin/env python3
"""Stage pre-bundled native PDFium, ONNX Runtime, PP-OCRv4, and branding assets for KiteSpaces packages.

Uses Python standard library only so CI and developer hosts need zero pip dependencies
during release packaging. Supports both offline local resolution (for WSL2 smoke builds)
and SHA-256 verified downloads (for CI release builds).
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import tarfile
import tempfile
import urllib.request
import zipfile
from pathlib import Path

PDFIUM_SPECS = {
    "linux": {
        "vendor_dir": "chromium-8179-linux-x64",
        "url": "https://github.com/bblanchon/pdfium-binaries/releases/download/chromium%2F8179/pdfium-linux-x64.tgz",
        "sha256": "b4766a6bf2856efbcc6c3cc7d6ae9022bdc6bb36ddc1acdd92d1f1873f773f4b",
        "archive_member": "lib/libpdfium.so",
        "output_name": "libpdfium.so",
    },
    "windows": {
        "vendor_dir": "chromium-8179-windows-x64",
        "url": "https://github.com/bblanchon/pdfium-binaries/releases/download/chromium%2F8179/pdfium-win-x64.tgz",
        "sha256": "836a77c9053f624839c66010cddea7b675628a36b8831d2330178bb169d241b6",
        "archive_member": "bin/pdfium.dll",
        "output_name": "pdfium.dll",
    },
}

PPOCR_MODEL_SPEC = {
    "filename": "en_PP-OCRv4_rec_infer.onnx",
    "url": "https://huggingface.co/breezedeus/cnocr-ppocr-en_PP-OCRv4/resolve/main/en_PP-OCRv4_rec_infer.onnx",
    "sha256": "5ca59a096cf493d5fd5044b9ccc1bdea9229fbcf656bd76040ff80a00201ee16",
}

PPOCR_V4_EN_DICT: tuple[str, ...] = (
    *tuple("0123456789"),
    *tuple(":;<=>?@"),
    *tuple("ABCDEFGHIJKLMNOPQRSTUVWXYZ"),
    *tuple("[\\]^_`"),
    *tuple("abcdefghijklmnopqrstuvwxyz"),
    *tuple("{|}~"),
    *tuple("!\"#$%&'()*+,-./"),
    " ",
    " ",
)

ORT_SPECS = {
    "linux": {
        "url": "https://github.com/microsoft/onnxruntime/releases/download/v1.20.1/onnxruntime-linux-x64-1.20.1.tgz",
        "sha256": "67db4dc1561f1e3fd42e619575c82c601ef89849afc7ea85a003abbac1a1a105",
        "primary_lib": "libonnxruntime.so",
    },
    "windows": {
        "url": "https://github.com/microsoft/onnxruntime/releases/download/v1.20.1/onnxruntime-win-x64-1.20.1.zip",
        "sha256": "78d447051e48bd2e1e778bba378bec4ece11191c9e538cf7b2c4a4565e8f5581",
        "primary_lib": "onnxruntime.dll",
    },
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_file(url: str, dest: Path, expected_sha256: str | None = None) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "KiteSpaces-Packager/1.0"})
    with urllib.request.urlopen(req, timeout=180) as resp, dest.open("wb") as out:
        shutil.copyfileobj(resp, out)
    if expected_sha256 is not None:
        actual = sha256_file(dest)
        if actual.lower() != expected_sha256.lower():
            dest.unlink(missing_ok=True)
            raise RuntimeError(
                f"SHA-256 mismatch for {dest.name}: expected {expected_sha256}, got {actual}"
            )


def stage_pdfium(repo_root: Path, lib_dir: Path, target_os: str, offline_only: bool) -> Path:
    spec = PDFIUM_SPECS[target_os]
    out_path = lib_dir / spec["output_name"]
    local_candidate = repo_root / "vendor" / "pdfium" / spec["vendor_dir"] / spec["output_name"]
    if local_candidate.is_file():
        shutil.copy2(local_candidate, out_path)
        return out_path

    if offline_only:
        raise FileNotFoundError(
            f"offline mode enabled and local PDFium binary missing at {local_candidate}"
        )

    with tempfile.TemporaryDirectory() as tmp:
        tgz_path = Path(tmp) / "pdfium.tgz"
        download_file(spec["url"], tgz_path, expected_sha256=spec["sha256"])
        with tarfile.open(tgz_path, "r:gz") as tar:
            member = tar.getmember(spec["archive_member"])
            extracted = tar.extractfile(member)
            if extracted is None:
                raise RuntimeError(f"missing {spec['archive_member']} in PDFium tarball")
            with out_path.open("wb") as dst:
                shutil.copyfileobj(extracted, dst)
    if target_os == "linux":
        out_path.chmod(0o755)
    return out_path


def write_ppocr_dict(dict_path: Path) -> None:
    dict_path.write_text("\n".join(PPOCR_V4_EN_DICT) + "\n", encoding="utf-8")


def stage_models(repo_root: Path, models_out: Path, offline_only: bool, allow_missing_ppocr: bool) -> None:
    models_out.mkdir(parents=True, exist_ok=True)
    src_models = repo_root / "assets" / "models"

    for static_name in ("stroke_math_snap.onnx", "stroke_vocab.json"):
        src = src_models / static_name
        if not src.is_file():
            raise FileNotFoundError(f"required model file missing: {src}")
        shutil.copy2(src, models_out / static_name)

    write_ppocr_dict(models_out / "ppocr_en_dict.txt")

    ppocr_dest = models_out / PPOCR_MODEL_SPEC["filename"]
    local_ppocr = src_models / PPOCR_MODEL_SPEC["filename"]
    if local_ppocr.is_file():
        actual = sha256_file(local_ppocr)
        if actual.lower() != PPOCR_MODEL_SPEC["sha256"].lower():
            raise RuntimeError(
                f"local {local_ppocr} failed SHA-256 verification: {actual}"
            )
        shutil.copy2(local_ppocr, ppocr_dest)
    elif not offline_only:
        download_file(
            PPOCR_MODEL_SPEC["url"],
            ppocr_dest,
            expected_sha256=PPOCR_MODEL_SPEC["sha256"],
        )
    elif not allow_missing_ppocr:
        raise FileNotFoundError(
            f"offline mode enabled and {local_ppocr} is missing; run ml-lab/fetch_ocr_model.py --download"
        )


def find_local_venv_ort(repo_root: Path, target_os: str) -> list[Path]:
    ws_root = repo_root.parent
    candidates: list[Path] = []
    if env_ort := os.environ.get("ORT_DYLIB_PATH"):
        p = Path(env_ort)
        if p.is_file():
            candidates.append(p)
            shared = p.parent / (
                "onnxruntime_providers_shared.dll"
                if target_os == "windows"
                else "libonnxruntime_providers_shared.so"
            )
            if shared.is_file():
                candidates.append(shared)
            return candidates

    venv_lib = ws_root / ".venv-ml" / "lib"
    if not venv_lib.is_dir():
        return []
    for py_dir in venv_lib.iterdir():
        capi = py_dir / "site-packages" / "onnxruntime" / "capi"
        if not capi.is_dir():
            continue
        if target_os == "linux":
            libs = sorted(
                p
                for p in capi.iterdir()
                if p.is_file()
                and (
                    p.name == "libonnxruntime.so"
                    or p.name.startswith("libonnxruntime.so.")
                    or p.name == "libonnxruntime_providers_shared.so"
                )
            )
            if libs:
                return libs
        else:
            dll = capi / "onnxruntime.dll"
            if dll.is_file():
                out = [dll]
                shared = capi / "onnxruntime_providers_shared.dll"
                if shared.is_file():
                    out.append(shared)
                return out
    return []


def stage_ort(repo_root: Path, lib_dir: Path, target_os: str, offline_only: bool) -> list[Path]:
    local_libs = find_local_venv_ort(repo_root, target_os)
    copied: list[Path] = []
    if local_libs:
        for src in local_libs:
            dest = lib_dir / src.name
            shutil.copy2(src, dest)
            if target_os == "linux":
                dest.chmod(0o755)
            copied.append(dest)
        if target_os == "linux":
            ensure_linux_ort_symlinks(lib_dir, copied)
        return copied

    if offline_only:
        raise FileNotFoundError(
            "offline mode enabled and no local ONNX Runtime shared library found (.venv-ml or ORT_DYLIB_PATH)"
        )

    spec = ORT_SPECS[target_os]
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / ("ort.zip" if target_os == "windows" else "ort.tgz")
        download_file(spec["url"], archive, expected_sha256=spec["sha256"])
        if target_os == "linux":
            with tarfile.open(archive, "r:gz") as tar:
                for member in tar.getmembers():
                    base = Path(member.name).name
                    if not member.isfile():
                        continue
                    if base.startswith("libonnxruntime.so") or base == "libonnxruntime_providers_shared.so":
                        extracted = tar.extractfile(member)
                        if extracted is None:
                            continue
                        dest = lib_dir / base
                        with dest.open("wb") as dst:
                            shutil.copyfileobj(extracted, dst)
                        dest.chmod(0o755)
                        copied.append(dest)
            ensure_linux_ort_symlinks(lib_dir, copied)
        else:
            with zipfile.ZipFile(archive, "r") as zf:
                for info in zf.infolist():
                    base = Path(info.filename).name
                    if info.is_dir():
                        continue
                    if base in ("onnxruntime.dll", "onnxruntime_providers_shared.dll"):
                        dest = lib_dir / base
                        with zf.open(info, "r") as src_f, dest.open("wb") as dst:
                            shutil.copyfileobj(src_f, dst)
                        copied.append(dest)
    if not copied:
        raise RuntimeError(f"failed extracting ONNX Runtime shared library for {target_os}")
    return copied


def ensure_linux_ort_symlinks(lib_dir: Path, staged_files: list[Path]) -> None:
    primary = next(
        (p for p in staged_files if p.name.startswith("libonnxruntime.so.")),
        None,
    )
    if primary is None:
        return
    for alias in ("libonnxruntime.so", "libonnxruntime.so.1"):
        link_path = lib_dir / alias
        if not link_path.exists():
            link_path.symlink_to(primary.name)


def stage_branding_and_icons(repo_root: Path, share_dir: Path) -> None:
    icons_out = share_dir / "assets" / "icons"
    branding_out = share_dir / "assets" / "branding"
    icons_out.mkdir(parents=True, exist_ok=True)
    branding_out.mkdir(parents=True, exist_ok=True)

    shutil.copytree(repo_root / "assets" / "icons", icons_out, dirs_exist_ok=True)
    shutil.copytree(repo_root / "assets" / "branding", branding_out, dirs_exist_ok=True)
    for doc_file in ("LICENSE-MIT", "LICENSE-APACHE", "THIRD_PARTY_NOTICES.md", "README.md"):
        src = repo_root / doc_file
        if src.is_file():
            shutil.copy2(src, share_dir / doc_file)


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage KiteSpaces runtime libraries, ML models, and branding assets")
    parser.add_argument("--target-os", choices=("linux", "windows"), required=True)
    parser.add_argument("--lib-dir", type=Path, required=True, help="Destination directory for PDFium and ORT libraries")
    parser.add_argument("--share-dir", type=Path, required=True, help="Destination root where assets/models, assets/icons, and assets/branding live")
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--offline-only", action="store_true", help="Do not perform network downloads")
    parser.add_argument(
        "--allow-missing-ppocr",
        action="store_true",
        help="In offline-only mode, allow skipping en_PP-OCRv4_rec_infer.onnx if absent locally",
    )
    args = parser.parse_args()

    args.lib_dir.mkdir(parents=True, exist_ok=True)
    args.share_dir.mkdir(parents=True, exist_ok=True)

    pdfium = stage_pdfium(args.repo_root, args.lib_dir, args.target_os, args.offline_only)
    ort_libs = stage_ort(args.repo_root, args.lib_dir, args.target_os, args.offline_only)
    stage_models(
        args.repo_root,
        args.share_dir / "assets" / "models",
        args.offline_only,
        args.allow_missing_ppocr,
    )
    stage_branding_and_icons(args.repo_root, args.share_dir)

    print(f"Staged PDFium: {pdfium}")
    print(f"Staged ORT:    {[p.name for p in ort_libs]}")
    print(f"Staged models: {args.share_dir / 'assets' / 'models'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
