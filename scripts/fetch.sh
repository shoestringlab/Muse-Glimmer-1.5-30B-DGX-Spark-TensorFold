#!/usr/bin/env bash
# Download the pinned Muse Glimmer 1.5 checkpoint into MODEL_DIR, or with `drafter` the pinned NVFP4 DFlash-2 assistant
# into DRAFTER_DIR. Resumable (curl -C -); the weights are checked against pinned SHA-256 in scripts/prepare.sh.
# Usage: scripts/fetch.sh [DIR]  |  scripts/fetch.sh drafter [DIR]   (HF_TOKEN is sent when set; both repos are public)
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/config.sh

fetch_files() {
  local repo=$1 rev=$2 dir=$3
  shift 3
  local f
  local -a auth=()
  [[ -n "${HF_TOKEN:-}" ]] && auth=(-H "Authorization: Bearer $HF_TOKEN")
  mkdir -p "$dir"
  for f in "$@"; do
    mkdir -p "$dir/$(dirname "$f")"
    log "fetching $f from $repo@${rev:0:12}"
    curl -fL --retry 5 --retry-delay 5 -C - "${auth[@]}" -o "$dir/$f" \
      "https://huggingface.co/$repo/resolve/$rev/$f" \
      || die "could not fetch $f from $repo@${rev:0:12}"
  done
}

if [[ "${1:-}" == drafter ]]; then
  DIR="${2:-$DRAFTER_DIR}"
  fetch_files "$DRAFTER_REPO" "$DRAFTER_REV" "$DIR" \
    config.json hf_quant_config.json model.safetensors.index.json "$DRAFTER_NAME" LICENSE USAGE_POLICY.md
else
  DIR="${1:-$MODEL_DIR}"
  fetch_files "$MODEL_ID" "$HF_REVISION" "$DIR" "${MODEL_TARGET_FILES[@]}"
fi

if [[ "$DFLASH2" == 1 && "${1:-}" == drafter ]]; then
  log "drafter $DRAFTER_REPO@${DRAFTER_REV:0:12} is in $DIR"
else
  log "$MODEL_ID@${HF_REVISION:0:12} is in $DIR"
fi
