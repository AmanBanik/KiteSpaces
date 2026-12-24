"""Commercial-clean license verifier for KiteSpaces M6.5-D Snappy datasets.

Hard-fails if any manifest source declares non-commercial (NC), share-alike (SA),
academic-only, MathWriting, or CROHME provenance.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ALLOWED_LICENSES = frozenset({"ODbL-1.0", "CC-BY-4.0", "CC0-1.0"})
FORBIDDEN_TOKENS = ("mathwriting", "crohme", "by-nc", "nc-sa", "non-commercial", "noncommercial")


def verify_manifest(manifest_path: Path) -> list[str]:
    """Returns a list of error strings; empty list means manifest is clean."""
    errors: list[str] = []
    if not manifest_path.is_file():
        return [f"manifest missing: {manifest_path}"]

    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    sources = data.get("sources", [])
    if not sources:
        errors.append("manifest contains zero sources")

    for src in sources:
        name = str(src.get("name", ""))
        lic = str(src.get("license", ""))
        url = str(src.get("url", ""))
        blob = f"{name} {lic} {url}".lower()

        if lic not in ALLOWED_LICENSES:
            errors.append(f"disallowed license {lic!r} for source {name!r} (allowed: {sorted(ALLOWED_LICENSES)})")
        for tok in FORBIDDEN_TOKENS:
            if tok in blob:
                errors.append(f"forbidden provenance token {tok!r} in source {name!r}")

    class_counts = data.get("class_counts", {})
    if len(class_counts) != 45:
        errors.append(f"expected 45 class_counts entries, got {len(class_counts)}")
    missing = [k for k, v in class_counts.items() if int(v) <= 0]
    if missing:
        errors.append(f"classes with zero samples: {missing}")

    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify dataset_manifest.json commercial-clean licenses")
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    errs = verify_manifest(args.manifest)
    if errs:
        for e in errs:
            print(f"FAIL: {e}", file=sys.stderr)
        return 1
    print(f"PASS: commercial-clean manifest verified ({args.manifest})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
