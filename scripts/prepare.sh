#!/usr/bin/env bash
# Prepare this Spark to serve Meta Muse Glimmer 1.5 30B NVFP4 with TensorFold's Zig engine (tensorfold-native, one GPU):
#   1. preflight: docker, the GPU, memory, disk
#   2. the image: tensorfold-native built from TensorFold at TF_REF (PR #10478's muse_glimmer CUDA family, branch muse-glimmer)
#      with Zig 0.17.0 on NVIDIA's PyTorch container, build target -Dgpu=spark (one stripped server for GB10 sm_121).
#      No recipe patches and no libtfgrammar: Muse Glimmer structured output is refused at this pin (StructuresUnsupported),
#      and auto tool calls ride the recipient dialect rather than a token grammar.
#   3. the checkpoint in MODEL_DIR: meta-models/Muse-Glimmer-1.5-30B-NVFP4 at the pinned HF revision, fetched by
#      scripts/fetch.sh when incomplete; config structural checks + pinned per-shard SHA-256 (the targets are 5 shards).
#   4. the drafter in DRAFTER_DIR: meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant (NVFP4 DFlash-2) at its pinned
#      revision, fetched by scripts/fetch.sh drafter when incomplete; config structural checks + pinned SHA-256.
# ./start.sh runs this by itself when needed. Safe to re-run: every step skips work that is already done.
# Pass --rebuild to rebuild the image from scratch, --rehash to hash the weights again.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
source ./scripts/config.sh

REBUILD=0
REHASH=0
for arg in "$@"; do
  case "$arg" in
    --rebuild) REBUILD=1 ;;
    --rehash) REHASH=1 ;;
    -h|--help) awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; exit 0 ;;
    *) die "unknown argument: $arg" ;;
  esac
done

mkdir -p "$KERNEL_CACHE" "$STATE_DIR"
exec 9>"$STATE_DIR/prepare.lock"
flock -n 9 || die "another prepare.sh is already running; wait for it or stop it"

log "Preflight checks"
_mem_here=$(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo)
if (( _mem_here < MEM_FLOOR_GIB )); then
  _msg="only ${_mem_here} GiB MemAvailable (the floor is MEM_FLOOR_GIB=$MEM_FLOOR_GIB): stop other work first"
  if [[ "${MEM_CHECK:-1}" == 0 ]]; then warn "$_msg"; else die "$_msg (MEM_CHECK=0 continues anyway)"; fi
fi
log "Memory: ${_mem_here} GiB MemAvailable (floor $MEM_FLOOR_GIB)"
command -v docker >/dev/null || die "docker is not installed"
docker info >/dev/null 2>&1 || die "cannot talk to the docker daemon (is your user in the docker group?)"
if ! command -v nvidia-smi >/dev/null; then warn "nvidia-smi not found"
elif ! nvidia-smi -L >/dev/null 2>&1; then warn "nvidia-smi failed: is the NVIDIA driver working?"
fi
docker info 2>/dev/null | grep -qi nvidia || warn "docker does not list an nvidia runtime; --gpus all may fail"

PATCHES_HASH=$(image_hash)
built_hash=$(docker image inspect -f '{{index .Config.Labels "tf.patches"}}' "$IMAGE" 2>/dev/null || true)
free_gb() { df -BG --output=avail "$1" 2>/dev/null | tail -1 | tr -dc '0-9'; }
DOCKER_ROOT=$(docker info -f '{{.DockerRootDir}}' 2>/dev/null || echo /var/lib/docker)
need_img=0; [[ $REBUILD -eq 0 && "$built_hash" == "$PATCHES_HASH" ]] || need_img=$IMAGE_FREE_GB
have=$(free_gb "$DOCKER_ROOT"); have=${have:-0}
(( have >= need_img )) || die "only ${have} GB free under Docker's root ($DOCKER_ROOT); the image needs ~${need_img} GB"
log "Disk: ${have} GB free under Docker's root"
have_home=$(free_gb "$HOME"); have_home=${have_home:-0}
(( have_home >= MODEL_FREE_GB )) || die "only ${have_home} GB free under $HOME; the checkpoint and drafter need ~${MODEL_FREE_GB} GB"
log "Disk: ${have_home} GB free under $HOME"

if [[ $REBUILD -eq 1 || "$built_hash" != "$PATCHES_HASH" ]]; then
  docker image inspect "$BASE_IMAGE" >/dev/null 2>&1 || { log "Pulling base image $BASE_IMAGE"; docker pull "$BASE_IMAGE"; }
  log "Building $IMAGE (TensorFold ${TF_REF:0:12} from $TF_REPO, Zig $ZIG_VERSION, CUDA -Dgpu=spark, hash $PATCHES_HASH)"
  ctx=$(mktemp -d "$STATE_DIR/build.XXXXXX")
  trap 'rm -rf -- "$ctx"' EXIT
  nocache=(); [[ $REBUILD -eq 1 ]] && nocache=(--no-cache)
  # shellcheck disable=SC2086  # DOCKER_BUILD_ARGS is a list of flags on purpose
  docker build ${DOCKER_BUILD_ARGS:-} "${nocache[@]}" -t "$IMAGE" --build-arg BASE_IMAGE="$BASE_IMAGE" \
    --build-arg TF_REPO="$TF_REPO" --build-arg TF_REF="$TF_REF" \
    --build-arg ZIG_VERSION="$ZIG_VERSION" --build-arg ZIG_SHA256="$ZIG_SHA256" \
    --build-arg PATCHES_HASH="$PATCHES_HASH" \
    -f - "$ctx" <<'DOCKERFILE'
ARG BASE_IMAGE=nvcr.io/nvidia/pytorch:26.07-py3
FROM ${BASE_IMAGE} AS build
ARG ZIG_VERSION
ARG ZIG_SHA256
RUN curl -fsSL -o /tmp/zig.tar.xz "https://ziglang.org/download/${ZIG_VERSION}/zig-aarch64-linux-${ZIG_VERSION}.tar.xz" && \
    echo "${ZIG_SHA256}  /tmp/zig.tar.xz" | sha256sum -c - && \
    mkdir -p /opt/zig && tar -xJf /tmp/zig.tar.xz -C /opt/zig --strip-components=1 && rm /tmp/zig.tar.xz && \
    /opt/zig/zig version
ARG TF_REPO
ARG TF_REF
RUN git init -q /tensorfold && cd /tensorfold && git remote add origin "${TF_REPO}" && \
    git fetch -q --depth 1 origin "${TF_REF}" && git checkout -q --detach FETCH_HEAD && \
    test "$(git rev-parse HEAD)" = "${TF_REF}"
# PR #10478's muse_glimmer CUDA family, product server for one architecture (GB10 sm_121, stripped by default).
RUN cd /tensorfold && \
    /opt/zig/zig build -Dgpu=spark -Dnvcc=/usr/local/cuda/bin/nvcc -Doptimize=fast --prefix /opt/tensorfold \
      -j"$(nproc)" && \
    test -x /opt/tensorfold/native/bin/tensorfold-native
RUN mkdir -p /opt/tensorfold/share/doc/tensorfold && cd /tensorfold && \
    for f in LICENSE LICENSE.md LICENSES NOTICE THIRD_PARTY_NOTICES.md; do \
      if [ -e "$f" ]; then cp -a "$f" /opt/tensorfold/share/doc/tensorfold/ || exit 1; fi; done

FROM ${BASE_IMAGE}
RUN apt-get update && \
    apt-get install -y --no-install-recommends ca-certificates && \
    rm -rf /var/lib/apt/lists/*
COPY --from=build /opt/tensorfold /opt/tensorfold
RUN ln -s /opt/tensorfold/native/bin/tensorfold-native /usr/local/bin/tensorfold-native
ARG PATCHES_HASH
LABEL tf.patches=${PATCHES_HASH} tf.kernels=embedded tf.family=muse_glimmer
ENV CUDA_CACHE_PATH=/cache/nv
WORKDIR /workspace
DOCKERFILE
  rm -rf -- "$ctx"; trap - EXIT
else
  log "Image $IMAGE already built with patches $PATCHES_HASH"
fi
docker run --rm --network none --entrypoint test "$IMAGE" -x /opt/tensorfold/native/bin/tensorfold-native ||
  die "$IMAGE has no tensorfold-native"
family_label=$(docker image inspect -f '{{index .Config.Labels "tf.family"}}' "$IMAGE" 2>/dev/null || true)
[[ "$family_label" == muse_glimmer ]] || die "$IMAGE has tf.family=${family_label:-?}, expected muse_glimmer (rebuild with scripts/prepare.sh --rebuild)"
log "Image $IMAGE: tensorfold-native, muse_glimmer family, kernel set embedded"

# ---- checkpoint completeness + fetch -----------------------------------------
target_complete() {
  local f
  [[ -s "$MODEL_DIR/config.json" && -s "$MODEL_DIR/generation_config.json" && -s "$MODEL_DIR/chat_template.jinja" &&
     -s "$MODEL_DIR/$MODEL_INDEX" && -s "$MODEL_DIR/$MODEL_TOKENIZER" ]] || return 1
  for f in "${MODEL_SHARDS[@]}"; do [[ -s "$MODEL_DIR/$f" ]] || return 1; done
  return 0
}
drafter_complete() {
  [[ -s "$DRAFTER_DIR/config.json" && -s "$DRAFTER_DIR/$DRAFTER_NAME" && -s "$DRAFTER_DIR/$MODEL_DRAFTER_INDEX" ]]
}
if [[ "${MODEL_FETCH:-0}" == 1 ]] && ! target_complete; then
  log "$MODEL_LABEL is not complete in $MODEL_DIR: fetching it (~17.4 GB on disk, resumable)"
  ./scripts/fetch.sh "$MODEL_DIR"
fi
if [[ "$DFLASH2" == 1 && "${DRAFTER_FETCH:-0}" == 1 ]] && ! drafter_complete; then
  log "The NVFP4 DFlash-2 assistant drafter is not complete in $DRAFTER_DIR: fetching it (~1.87 GB on disk, resumable)"
  ./scripts/fetch.sh drafter "$DRAFTER_DIR"
fi

log "Verifying the checkpoint at $MODEL_DIR ($MODEL_LABEL)"
[[ -d "$MODEL_DIR" ]] || die "MODEL_DIR=$MODEL_DIR is not a directory: point it at the Muse-Glimmer-1.5-30B-NVFP4 folder"
CHECK_PY_TARGET='
import json, os, sys
d = sys.argv[1]
cfg = json.load(open(os.path.join(d, "config.json")))
if cfg.get("model_type") != "muse_glimmer":
    sys.exit("model_type is %r, not muse_glimmer" % cfg.get("model_type"))
t = cfg.get("text_config") or {}
q = cfg.get("quantization_config") or {}
if str(q.get("quant_method", "")).lower() != "modelopt":
    sys.exit("not a ModelOpt checkpoint (quant_method %r)" % q.get("quant_method"))
if q.get("quant_algo") != "MIXED_PRECISION":
    sys.exit("quant_algo is %r, not MIXED_PRECISION" % q.get("quant_algo"))
if q.get("kv_cache_quant_algo") is not None:
    sys.exit("kv_cache_quant_algo is %r, expected None (CUDA serves BF16 KV only)" % q.get("kv_cache_quant_algo"))
ql = q.get("quantized_layers") or {}
text_entries = 0
for k, v in ql.items():
    if k.startswith("model.vision"):
        continue
    if not isinstance(v, dict):
        sys.exit("quantized layer %s is not an object" % k)
    if v.get("quant_algo") not in ("NVFP4", "W4A16_NVFP4") or v.get("group_size") != 16:
        sys.exit("quantized layer %s is %r" % (k, v))
    text_entries += 1
if text_entries == 0:
    sys.exit("no quantized text layers")
want = {"hidden_size": 6656, "intermediate_size": 19968, "num_hidden_layers": 52,
        "num_attention_heads": 32, "num_key_value_heads": 2, "head_dim": 128,
        "vocab_size": 202048, "sliding_window": 2048}
for k, v in want.items():
    if t.get(k) != v:
        sys.exit("text_config %s is %r, expected %r" % (k, t.get(k), v))
if t.get("max_position_embeddings") != 1048576:
    sys.exit("max_position_embeddings is %r, expected 1048576" % t.get("max_position_embeddings"))
lt = t.get("layer_types") or []
if len(lt) != 52:
    sys.exit("layer_types has %d entries, expected 52" % len(lt))
for i, kind in enumerate(lt):
    want_kind = "full_attention" if i % 4 == 3 else "sliding_attention"
    if kind != want_kind:
        sys.exit("layer_types[%d] is %r, expected %r" % (i, kind, want_kind))
rp = t.get("rope_parameters") or {}
if rp.get("rope_type") != "default" or abs(rp.get("rope_theta", 0) - 500000.0) > 1e-3:
    sys.exit("unexpected rope_parameters %r" % rp)
gc = json.load(open(os.path.join(d, "generation_config.json")))
if gc.get("eos_token_id") != [200001, 200008]:
    sys.exit("generation_config eos_token_id is %r, expected [200001, 200008]" % gc.get("eos_token_id"))
idx = json.load(open(os.path.join(d, os.environ["MODEL_INDEX"])))
shards = sorted(set(idx["weight_map"].values()))
expect = ["model-%05d-of-00005.safetensors" % i for i in range(1, 6)]
if shards != expect:
    sys.exit("index shards %r, expected %r" % (shards, expect))
for s in shards:
    p = os.path.join(d, s)
    if not os.path.isfile(p) or os.path.getsize(p) == 0:
        sys.exit("missing or empty shard %s" % s)
print("muse_glimmer, ModelOpt %s, %d layers (%d sliding / %d full), %d text quantized entries, %d tensors in %d shards" % (
    q.get("quant_algo"), t.get("num_hidden_layers"),
    sum(1 for k in lt if k == "sliding_attention"), sum(1 for k in lt if k == "full_attention"),
    text_entries, len(idx["weight_map"]), len(shards)))
'
info=$(MODEL_INDEX="$MODEL_INDEX" python3 -I -c "$CHECK_PY_TARGET" "$MODEL_DIR" 2>&1) ||
  die "the checkpoint at $MODEL_DIR is not ready: $info"
log "Checkpoint OK: $info"
for f in "${MODEL_SHARDS[@]}"; do
  [[ -s "$MODEL_DIR/$f" ]] || die "$MODEL_DIR/$f is missing or empty"
done

if [[ "$DFLASH2" == 1 ]]; then
  [[ -d "$DRAFTER_DIR" ]] || die "DRAFTER_DIR=$DRAFTER_DIR is not a directory: point it at Muse-Glimmer-1.5-30B-NVFP4-assistant"
  CHECK_PY_DRAFTER='
import json, os, sys
d = sys.argv[1]
cfg = json.load(open(os.path.join(d, "config.json")))
if cfg.get("architectures") != ["DFlash2DraftModel"]:
    sys.exit("architectures is %r, not DFlash2DraftModel" % cfg.get("architectures"))
df = cfg.get("dflash_config") or {}
want_df = {"block_size": 16, "mask_token_id": 201818, "target_layer_ids": [1, 13, 25, 37, 49],
           "conv_kernel_size": 2, "conv_group_size": 16, "selector_rank": 256, "selector_top_k": 16}
for k, v in want_df.items():
    if df.get(k) != v:
        sys.exit("dflash_config %s is %r, expected %r" % (k, df.get(k), v))
geom = {"hidden_size": 6656, "intermediate_size": 19968, "num_hidden_layers": 5,
        "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128,
        "vocab_size": 202048, "sliding_window": 2048}
for k, v in geom.items():
    if cfg.get(k) != v:
        sys.exit("drafter config %s is %r, expected %r" % (k, cfg.get(k), v))
q = cfg.get("quantization_config") or {}
if q.get("quant_method") != "modelopt" or q.get("quant_algo") != "W4A16_NVFP4" or q.get("kv_cache_quant_algo") is not None:
    sys.exit("drafter quantization_config unexpected: %r" % q)
for f in ["model.safetensors", "model.safetensors.index.json"]:
    p = os.path.join(d, f)
    if not os.path.isfile(p) or os.path.getsize(p) == 0:
        sys.exit("missing or empty drafter %s" % f)
print("DFlash2 draft, %d layers, block %d, window %d, taps %r, selector rank %d top %d, %s" % (
    cfg.get("num_hidden_layers"), df.get("block_size"), cfg.get("sliding_window"),
    df.get("target_layer_ids"), df.get("selector_rank"), df.get("selector_top_k"), q.get("quant_algo")))
'
  drafter_info=$(python3 -I -c "$CHECK_PY_DRAFTER" "$DRAFTER_DIR" 2>&1) ||
    die "the drafter at $DRAFTER_DIR is not ready: $drafter_info"
  log "DFlash2 drafter OK: $drafter_info ($DRAFTER_REPO@${DRAFTER_REV:0:12})"
fi

stamp=$(weights_stamp)
if [[ $REHASH -eq 0 && "$(cat "$VERIFIED_MARKER" 2>/dev/null)" == "$stamp" ]]; then
  log "SHA-256 already verified for these files (same size and mtime; --rehash checks again)"
else
  log "Hashing the target shards (~16.2 GiB on disk) and the drafter (~1.7 GiB); this takes a minute"
  for i in "${!MODEL_SHARDS[@]}"; do
    f="$MODEL_DIR/${MODEL_SHARDS[$i]}"
    size=$(stat -c '%s' "$f")
    [[ "$size" == "${MODEL_SHARD_BYTES[$i]}" ]] ||
      die "${MODEL_SHARDS[$i]} is $size bytes, expected ${MODEL_SHARD_BYTES[$i]} (pinned for $MODEL_LABEL)"
    got=$(sha256sum "$f" | cut -d' ' -f1)
    [[ "$got" == "${MODEL_SHARD_SHA256[$i]}" ]] ||
      die "${MODEL_SHARDS[$i]} SHA-256 is $got, not ${MODEL_SHARD_SHA256[$i]} (pinned for $MODEL_LABEL)"
  done
  tok_size=$(stat -c '%s' "$MODEL_DIR/$MODEL_TOKENIZER")
  [[ "$tok_size" == "$MODEL_TOKENIZER_BYTES" ]] || die "$MODEL_TOKENIZER is $tok_size bytes, expected $MODEL_TOKENIZER_BYTES"
  tok=$(sha256sum "$MODEL_DIR/$MODEL_TOKENIZER" | cut -d' ' -f1)
  [[ "$tok" == "$MODEL_TOKENIZER_SHA256" ]] || die "$MODEL_TOKENIZER SHA-256 is $tok, not $MODEL_TOKENIZER_SHA256"
  if [[ "$DFLASH2" == 1 ]]; then
    size=$(stat -c '%s' "$DRAFTER_DIR/$DRAFTER_NAME")
    [[ "$size" == "$DRAFTER_BYTES" ]] || die "$DRAFTER_NAME is $size bytes, expected $DRAFTER_BYTES ($DRAFTER_REPO@${DRAFTER_REV:0:12})"
    got=$(sha256sum "$DRAFTER_DIR/$DRAFTER_NAME" | cut -d' ' -f1)
    [[ "$got" == "$DRAFTER_SHA256" ]] || die "$DRAFTER_NAME SHA-256 is $got, not $DRAFTER_SHA256 ($DRAFTER_REPO@${DRAFTER_REV:0:12})"
  fi
  printf '%s' "$stamp" > "$VERIFIED_MARKER"
  sha_list="target 5 shards ${MODEL_SHARD_SHA256[0]:0:12}..., tokenizer ${MODEL_TOKENIZER_SHA256:0:12}"
  [[ "$DFLASH2" == 1 ]] && sha_list+=", DFlash2 ${DRAFTER_SHA256:0:12}"
  log "SHA-256 OK: $sha_list"
fi
prepared_state > "$PREPARED_MARKER"
log "Done. Start the server with ./start.sh (port $PORT)."
