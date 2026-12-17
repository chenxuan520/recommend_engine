#!/usr/bin/env bash
set -euo pipefail

TAG="${TAG:-v2.0.0-models}"
REPO="${REPO:-chenxuan520/recommend_engine}"
DEST="${DEST:-models/v2}"
GH_PROXY="${GH_PROXY:-}"
FORCE=0

for arg in "$@"; do
  case "$arg" in
    --force) FORCE=1 ;;
    -h|--help)
      echo "Usage: [TAG=v2.0.0-models] [GH_PROXY=https://ghfast.top/] [DEST=models/v2] $0 [--force]"
      exit 0
      ;;
  esac
done

BASE_URL="https://github.com/${REPO}/releases/download/${TAG}"
if [ -n "$GH_PROXY" ]; then
  BASE_URL="${GH_PROXY%/}/${BASE_URL}"
fi

FILES=(
  "music_catalog_v2.json.gz"
  "music_audio_v2_int8.bin"
  "music_cf_v2_int8.bin"
)

mkdir -p "$DEST"

download_file() {
  local name="$1"
  local target="${DEST}/${name}"
  local tmp="${target}.part"
  local url="${BASE_URL}/${name}"

  if [ -s "$target" ] && [ "$FORCE" -eq 0 ]; then
    echo "Skip existing: ${target}"
    return 0
  fi

  echo "Downloading ${name} from ${url} ..."
  rm -f "$tmp"
  if command -v curl >/dev/null 2>&1; then
    curl -fL --retry 3 --retry-delay 2 -o "$tmp" "$url"
  elif command -v wget >/dev/null 2>&1; then
    wget -q --show-progress --tries=3 -O "$tmp" "$url"
  else
    echo "Error: curl or wget is required." >&2
    exit 1
  fi

  if [ ! -s "$tmp" ]; then
    echo "Error: downloaded empty file for ${name}" >&2
    rm -f "$tmp"
    exit 1
  fi
  mv -f "$tmp" "$target"
  echo "Ready: ${target}"
}

for f in "${FILES[@]}"; do
  download_file "$f"
done

echo "All v2 serving artifacts are ready in ${DEST}/"
