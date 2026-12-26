#!/usr/bin/env bash
set -euo pipefail

# Build an FHS-compliant Debian (.deb) package for KiteSpaces with pre-bundled
# PDFium, ONNX Runtime, Apache-2.0 PP-OCRv4 weights, desktop entry, and icons.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
VERSION="${KITEPDF_VERSION:-1.0.0}"
ARCH="amd64"
OUT_DIR="${REPO_ROOT}/target/dist"
OFFLINE_FLAG=""
ALLOW_MISSING_PPOCR=""
SKIP_BUILD=0

while [ "$#" -gt 0 ]; do
  case "$1" in
    --version) VERSION="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --offline) OFFLINE_FLAG="--offline-only"; shift ;;
    --allow-missing-ppocr) ALLOW_MISSING_PPOCR="--allow-missing-ppocr"; shift ;;
    --skip-build) SKIP_BUILD=1; shift ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done

VERSION="${VERSION#v}"
PKG_NAME="kitespaces_${VERSION}_${ARCH}"
WORK_DIR="$(mktemp -d "${TMPDIR:-/tmp}/kitespaces-deb.XXXXXX")"
trap 'rm -rf "${WORK_DIR}"' EXIT
PKG_ROOT="${WORK_DIR}/${PKG_NAME}"
BIN_PATH="${REPO_ROOT}/target/release/kitespaces"

if [ "${SKIP_BUILD}" -eq 0 ]; then
  echo "==> Building release binary (kitespaces)..."
  cargo build --manifest-path "${REPO_ROOT}/Cargo.toml" --release -p kite-ui --bin kitespaces
fi

if [ ! -f "${BIN_PATH}" ]; then
  echo "Error: release binary missing at ${BIN_PATH}" >&2
  exit 1
fi

rm -rf "${PKG_ROOT}"
mkdir -p \
  "${PKG_ROOT}/DEBIAN" \
  "${PKG_ROOT}/usr/bin" \
  "${PKG_ROOT}/usr/lib/kitepdf" \
  "${PKG_ROOT}/usr/share/kitepdf" \
  "${PKG_ROOT}/usr/share/applications" \
  "${PKG_ROOT}/usr/share/metainfo" \
  "${PKG_ROOT}/usr/share/icons/hicolor/64x64/apps" \
  "${PKG_ROOT}/usr/share/icons/hicolor/256x256/apps" \
  "${PKG_ROOT}/usr/share/icons/hicolor/512x512/apps" \
  "${OUT_DIR}"

install -m 0755 "${BIN_PATH}" "${PKG_ROOT}/usr/bin/kitespaces"

echo "==> Staging runtime libraries, OCR models, and branding assets..."
python3 "${REPO_ROOT}/packaging/scripts/stage_assets.py" \
  --target-os linux \
  --lib-dir "${PKG_ROOT}/usr/lib/kitepdf" \
  --share-dir "${PKG_ROOT}/usr/share/kitepdf" \
  --repo-root "${REPO_ROOT}" \
  ${OFFLINE_FLAG} \
  ${ALLOW_MISSING_PPOCR}

sed 's/^Icon=kitepdf$/Icon=kitespaces/' \
  "${REPO_ROOT}/packaging/common/kitepdf.desktop" \
  > "${PKG_ROOT}/usr/share/applications/kitespaces.desktop"
chmod 0644 "${PKG_ROOT}/usr/share/applications/kitespaces.desktop"
sed -e 's|<id>io\.github\.amanbanik\.KitePDF</id>|<id>io.github.amanbanik.KiteSpaces</id>|' \
    -e 's|<launchable type="desktop-id">kitepdf\.desktop</launchable>|<launchable type="desktop-id">kitespaces.desktop</launchable>|' \
  "${REPO_ROOT}/packaging/common/io.github.amanbanik.KitePDF.metainfo.xml" \
  > "${PKG_ROOT}/usr/share/metainfo/io.github.amanbanik.KiteSpaces.metainfo.xml"
chmod 0644 "${PKG_ROOT}/usr/share/metainfo/io.github.amanbanik.KiteSpaces.metainfo.xml"

install -m 0644 "${REPO_ROOT}/assets/icons/kitespaces-icon-64.png" \
  "${PKG_ROOT}/usr/share/icons/hicolor/64x64/apps/kitespaces.png"
install -m 0644 "${REPO_ROOT}/assets/icons/kitespaces-icon-256.png" \
  "${PKG_ROOT}/usr/share/icons/hicolor/256x256/apps/kitespaces.png"
install -m 0644 "${REPO_ROOT}/assets/icons/kitespaces-icon-512.png" \
  "${PKG_ROOT}/usr/share/icons/hicolor/512x512/apps/kitespaces.png"

INSTALLED_SIZE_KB="$(du -sk "${PKG_ROOT}/usr" | awk '{print $1}')"

cat > "${PKG_ROOT}/DEBIAN/control" <<EOF
Package: kitespaces
Version: ${VERSION}
Section: editors
Priority: optional
Architecture: ${ARCH}
Installed-Size: ${INSTALLED_SIZE_KB}
Replaces: kitepdf
Conflicts: kitepdf
Maintainer: Aman Banik <aman@kitespaces.local>
Homepage: https://github.com/AmanBanik/KiteSpaces
Depends: libc6 (>= 2.35), libfontconfig1, libxkbcommon0, libwayland-client0 | libx11-6
Recommends: xdg-desktop-portal, zenity
Description: Lightweight iGPU-first PDF reader, Sketch-Vector studio & Snappy ML viewer
 KiteSpaces renders PDFs inside a bounded 512x512 sliding-window tile pool pinned
 to LowPower integrated GPUs, pairs stylus-first Sketch-Vector markups with
 portable ISO 32000 /AP appearance streams, includes offline Snappy STEM stroke
 recognition and lazy-loaded Selection OCR, and ships AES-256 document tools.
EOF

cat > "${PKG_ROOT}/DEBIAN/postinst" <<'EOF'
#!/bin/sh
set -e
if command -v update-desktop-database >/dev/null 2>&1; then
  update-desktop-database -q /usr/share/applications || true
fi
if command -v gtk-update-icon-cache >/dev/null 2>&1; then
  gtk-update-icon-cache -q -f -t /usr/share/icons/hicolor || true
fi
exit 0
EOF
chmod 0755 "${PKG_ROOT}/DEBIAN/postinst"

cat > "${PKG_ROOT}/DEBIAN/postrm" <<'EOF'
#!/bin/sh
set -e
if command -v update-desktop-database >/dev/null 2>&1; then
  update-desktop-database -q /usr/share/applications || true
fi
if command -v gtk-update-icon-cache >/dev/null 2>&1; then
  gtk-update-icon-cache -q -f -t /usr/share/icons/hicolor || true
fi
exit 0
EOF
chmod 0755 "${PKG_ROOT}/DEBIAN/postrm"
chmod 0755 "${PKG_ROOT}" "${PKG_ROOT}/DEBIAN"
chmod 0644 "${PKG_ROOT}/DEBIAN/control"

DEB_PATH="${OUT_DIR}/${PKG_NAME}.deb"
dpkg-deb --build --root-owner-group "${PKG_ROOT}" "${DEB_PATH}"
(
  cd "${OUT_DIR}"
  sha256sum "${PKG_NAME}.deb" > "${PKG_NAME}.deb.sha256"
)

echo "==> Built Debian package: ${DEB_PATH}"
