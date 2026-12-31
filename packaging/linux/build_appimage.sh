#!/usr/bin/env bash
set -euo pipefail

# Build a self-contained AppImage (or verified AppDir layout) for KiteSpaces
# containing pre-bundled PDFium, ONNX Runtime, PP-OCRv4 weights, and icons.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
VERSION="${KITEPDF_VERSION:-1.0.1}"
ARCH="x86_64"
OUT_DIR="${REPO_ROOT}/target/dist"
OFFLINE_FLAG=""
ALLOW_MISSING_PPOCR=""
SKIP_BUILD=0
STAGE_ONLY=0
APPIMAGETOOL="${APPIMAGETOOL_BIN:-}"

while [ "$#" -gt 0 ]; do
  case "$1" in
    --version) VERSION="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --offline) OFFLINE_FLAG="--offline-only"; shift ;;
    --allow-missing-ppocr) ALLOW_MISSING_PPOCR="--allow-missing-ppocr"; shift ;;
    --skip-build) SKIP_BUILD=1; shift ;;
    --stage-only) STAGE_ONLY=1; shift ;;
    --appimagetool) APPIMAGETOOL="$2"; shift 2 ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done

VERSION="${VERSION#v}"
APPDIR="${REPO_ROOT}/target/pkg-appimage/KiteSpaces.AppDir"
BIN_PATH="${REPO_ROOT}/target/release/kitespaces"
OUT_NAME="KiteSpaces-${VERSION}-${ARCH}.AppImage"

if [ "${SKIP_BUILD}" -eq 0 ]; then
  echo "==> Building release binary (kitespaces)..."
  cargo build --manifest-path "${REPO_ROOT}/Cargo.toml" --release -p kite-ui --bin kitespaces
fi

if [ ! -f "${BIN_PATH}" ]; then
  echo "Error: release binary missing at ${BIN_PATH}" >&2
  exit 1
fi

rm -rf "${APPDIR}"
mkdir -p \
  "${APPDIR}/usr/bin" \
  "${APPDIR}/usr/lib" \
  "${APPDIR}/usr/share/kitepdf" \
  "${APPDIR}/usr/share/applications" \
  "${APPDIR}/usr/share/metainfo" \
  "${APPDIR}/usr/share/icons/hicolor/256x256/apps" \
  "${APPDIR}/usr/share/icons/hicolor/512x512/apps" \
  "${OUT_DIR}"

install -m 0755 "${BIN_PATH}" "${APPDIR}/usr/bin/kitespaces"

echo "==> Staging runtime libraries, OCR models, and branding assets into AppDir..."
python3 "${REPO_ROOT}/packaging/scripts/stage_assets.py" \
  --target-os linux \
  --lib-dir "${APPDIR}/usr/lib" \
  --share-dir "${APPDIR}/usr/share/kitepdf" \
  --repo-root "${REPO_ROOT}" \
  ${OFFLINE_FLAG} \
  ${ALLOW_MISSING_PPOCR}

echo "==> Staging non-excluded X11/xkbcommon/Wayland dlopen runtime libraries..."
# Exclude host/driver libraries listed in AppImage's excludelist (libc, libm,
# libX11, libxcb, libwayland-client, libfontconfig, libfreetype, libGL*/libEGL*,
# libdrm*, Mesa/Vulkan ICDs). Bundle only the small ABI-stable dlopen() libs
# required by winit/xkbcommon-dl on minimal hosts (e.g., AppImageHub Xvfb).
RUNTIME_DLOPEN_LIBS=(
  libxkbcommon-x11.so.0
  libxkbcommon.so.0
  libxcb-xkb.so.1
  libXcursor.so.1
  libXi.so.6
  libXrandr.so.2
  libXfixes.so.3
  libXrender.so.1
  libXext.so.6
  libwayland-egl.so.1
)
MULTIARCH="$(dpkg-architecture -qDEB_HOST_MULTIARCH 2>/dev/null || echo 'x86_64-linux-gnu')"
for soname in "${RUNTIME_DLOPEN_LIBS[@]}"; do
  src=""
  for dir in "/usr/lib/${MULTIARCH}" "/lib/${MULTIARCH}" "/usr/lib64"; do
    if [ -e "${dir}/${soname}" ]; then
      src="${dir}/${soname}"
      break
    fi
  done
  if [ -z "${src}" ] && command -v ldconfig >/dev/null 2>&1; then
    src="$(ldconfig -p | awk -v lib="${soname}" '$1 == lib && $2 ~ /x86-64/ { print $NF; exit }')"
  fi
  if [ -z "${src}" ] || [ ! -e "${src}" ]; then
    echo "Error: required runtime library ${soname} not found on build host" >&2
    exit 1
  fi
  cp -L "${src}" "${APPDIR}/usr/lib/${soname}"
  chmod 0755 "${APPDIR}/usr/lib/${soname}"
done

install -m 0644 "${REPO_ROOT}/packaging/common/kitespaces.desktop" \
  "${APPDIR}/kitespaces.desktop"
install -m 0644 "${REPO_ROOT}/packaging/common/kitespaces.desktop" \
  "${APPDIR}/usr/share/applications/kitespaces.desktop"
install -m 0644 "${REPO_ROOT}/packaging/common/io.github.amanbanik.KiteSpaces.metainfo.xml" \
  "${APPDIR}/usr/share/metainfo/io.github.amanbanik.KiteSpaces.metainfo.xml"

install -m 0644 "${REPO_ROOT}/assets/icons/kitespaces-icon-256.png" \
  "${APPDIR}/kitespaces.png"
install -m 0644 "${REPO_ROOT}/assets/icons/kitespaces-icon-256.png" \
  "${APPDIR}/.DirIcon"
install -m 0644 "${REPO_ROOT}/assets/icons/kitespaces-icon-256.png" \
  "${APPDIR}/usr/share/icons/hicolor/256x256/apps/kitespaces.png"
install -m 0644 "${REPO_ROOT}/assets/icons/kitespaces-icon-512.png" \
  "${APPDIR}/usr/share/icons/hicolor/512x512/apps/kitespaces.png"

cat > "${APPDIR}/AppRun" <<'EOF'
#!/bin/sh
HERE="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
export LD_LIBRARY_PATH="${HERE}/usr/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
exec "${HERE}/usr/bin/kitespaces" "$@"
EOF
chmod 0755 "${APPDIR}/AppRun"

if [ "${STAGE_ONLY}" -eq 1 ]; then
  echo "==> Staged KiteSpaces AppDir cleanly at: ${APPDIR}"
  exit 0
fi

if [ -z "${APPIMAGETOOL}" ] && command -v appimagetool >/dev/null 2>&1; then
  APPIMAGETOOL="$(command -v appimagetool)"
fi

if [ -z "${APPIMAGETOOL}" ]; then
  if [ -n "${OFFLINE_FLAG}" ]; then
    echo "Error: appimagetool not found and --offline mode enabled" >&2
    exit 1
  fi
  APPIMAGETOOL_URL="https://github.com/AppImage/appimagetool/releases/download/1.9.1/appimagetool-x86_64.AppImage"
  APPIMAGETOOL_SHA256="ed4ce84f0d9caff66f50bcca6ff6f35aae54ce8135408b3fa33abfc3cb384eb0"
  TOOL_PATH="${REPO_ROOT}/target/pkg-appimage/appimagetool-1.9.1-x86_64.AppImage"
  echo "==> Fetching pinned appimagetool 1.9.1 (SHA-256 verified)..."
  curl --proto '=https' --tlsv1.2 -fsSL "${APPIMAGETOOL_URL}" -o "${TOOL_PATH}"
  if ! echo "${APPIMAGETOOL_SHA256}  ${TOOL_PATH}" | sha256sum -c -; then
    rm -f "${TOOL_PATH}"
    echo "Error: SHA-256 mismatch for appimagetool-1.9.1-x86_64.AppImage" >&2
    exit 1
  fi
  chmod 0755 "${TOOL_PATH}"
  APPIMAGETOOL="${TOOL_PATH}"
fi

# Extract AppImage tool cleanly inside containers/WSL where FUSE may be unavailable.
export ARCH="${ARCH}"
export APPIMAGE_EXTRACT_AND_RUN=1
"${APPIMAGETOOL}" --no-appstream "${APPDIR}" "${OUT_DIR}/${OUT_NAME}"
chmod 0755 "${OUT_DIR}/${OUT_NAME}"

(
  cd "${OUT_DIR}"
  sha256sum "${OUT_NAME}" > "${OUT_NAME}.sha256"
)

echo "==> Built AppImage: ${OUT_DIR}/${OUT_NAME}"
