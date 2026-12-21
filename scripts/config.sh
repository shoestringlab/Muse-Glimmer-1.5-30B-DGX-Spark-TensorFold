# Shared settings for start.sh, stop.sh and scripts/*.sh. A setting's value comes from the first of these that sets it:
#   1. the environment: `PORT=9000 ./start.sh`, `PREPARE=1 ./start.sh restart`
#   2. ./.env (KEY=value lines, read, never run)
# 3. the defaults below.
if [[ -f .env ]]; then
  while IFS= read -r _line || [[ -n "$_line" ]]; do
    [[ "$_line" =~ ^[[:space:]]*(export[[:space:]]+)?([A-Za-z_][A-Za-z0-9_]*)=(.*)$ ]] || continue
    _key=${BASH_REMATCH[2]}; _value=${BASH_REMATCH[3]}
    if [[ "$_value" =~ ^\"([^\"]*)\"[[:space:]]*(#.*)?$ || "$_value" =~ ^\'([^\']*)\'[[:space:]]*(#.*)?$ ]]; then
      _value=${BASH_REMATCH[1]}
    else
      _value=${_value%%#*}; _value=${_value%"${_value##*[![:space:]]}"}
    fi
    [[ -n "${!_key+set}" ]] || export "$_key=$_value"
  done < .env
fi
unset _line _key _value

# ---- checkpoint: Meta Muse Glimmer 1.5 30B NVFP4 -----------------------------
# Official ModelOpt NVFP4 checkpoint (quantization-aware distilled). Pinned revision: HF commit sha from the model API.
MODEL_ID="${MODEL_ID:-meta-models/Muse-Glimmer-1.5-30B-NVFP4}"
HF_REVISION="${HF_REVISION:-10be8b0abc62ea899ac715f7d9ad29517b203604}"
MODEL_DIR="${MODEL_DIR:-$HOME/models/hf/Muse-Glimmer-1.5-30B-NVFP4}"
MODEL_LABEL="${MODEL_LABEL:-Muse-Glimmer-1.5-30B-NVFP4}"
MODEL_MOUNT=/models/muse-glimmer
MODEL_SHARDS=(model-00001-of-00005.safetensors model-00002-of-00005.safetensors model-00003-of-00005.safetensors model-00004-of-00005.safetensors model-00005-of-00005.safetensors)
MODEL_SHARD_BYTES=(4453729620 4486716256 4486716240 2243357852 1730909928)
MODEL_SHARD_SHA256=(
  577b775ce43d7b3d25bc5e4ee0e7d816ec7ad5c0c9228e1381c6c8bb4c426ebc
  902df414111bb503977d1f9b37543d4bd4e97790344dfe4729e61f0952cb383d
  e7f1b594a42bf44e5777fd34736b5825ce87b7625dbc70d1577d95623d8dfddd
  8d18a0b35eaf0d2d4a0cb6d1bc4a5b5642e4659ae7e1e5b275006110d1aa8b4b
  331a47e37b049a1bc10e1c37bcc30ae8558046618ec048a491d5fac7f3fad32b
)
MODEL_TOKENIZER=tokenizer.json
MODEL_TOKENIZER_BYTES=28129897
MODEL_TOKENIZER_SHA256=c9dbee66967b58f31a7c27f723c3760da3526ccd0427578e8905b0abb0031c4d
MODEL_INDEX=model.safetensors.index.json
MODEL_TARGET_FILES=(config.json generation_config.json chat_template.jinja processor_config.json qat_quantization_spec.json hf_quant_config.json tokenizer_config.json "$MODEL_TOKENIZER" "$MODEL_INDEX" LICENSE USAGE_POLICY.md "${MODEL_SHARDS[@]}")
MODEL_TOTAL_SHARD_BYTES=17401429896
MODEL_FETCH="${MODEL_FETCH:-1}"
QUANT_LABEL="ModelOpt NVFP4 QAD checkpoint (quant_algo MIXED_PRECISION; W4A16_NVFP4 text layers group 16; NVFP4 embedding kernel tf_mg_embed_nvfp4; vision tower skipped by CUDA)"

# ---- drafter: Muse-Glimmer-1.5-30B-NVFP4-assistant (DFlash-2, NVFP4 W4A16) ---
# Meta's NVFP4 assistant checkpoint: 5 layers, block 16, window 2048, taps [1,13,25,37,49], selector rank 256 / top 16.
# TensorFold PR #10478 opens it as-is (openDrafter ignores --drafter-bits); it is the drafter choice for this recipe.
DRAFTER="${DRAFTER:-dflash2}"
DRAFTS="${DRAFTS:-1}"
[[ "$DRAFTS" =~ ^[01]$ ]] || { echo "DRAFTS is 0 or 1, not $DRAFTS" >&2; exit 1; }
[[ "$DRAFTS" == 0 || "$DRAFTER" == dflash2 ]] || { echo "DRAFTER is dflash2 (the only CUDA Muse Glimmer drafter in PR #10478), not $DRAFTER" >&2; exit 1; }
DRAFTER_DIR="${DRAFTER_DIR:-$HOME/models/hf/Muse-Glimmer-1.5-30B-NVFP4-assistant}"
DRAFTER_REPO="${DRAFTER_REPO:-meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant}"
DRAFTER_REV="${DRAFTER_REV:-29586efd3008f8df8f0c6fd573ec283e3cd85e43}"
DRAFTER_NAME=model.safetensors
DRAFTER_BYTES=1870223840
DRAFTER_SHA256=afc273ea55477d3a64e32082ad3b06f4b55004146d4f7e96e4f990eef0a07cfe
DRAFTER_MOUNT=/models/draft
DRAFTER_FETCH="${DRAFTER_FETCH:-1}"
DFLASH2=0; [[ "$DRAFTS" == 1 ]] && DFLASH2=1

# ---- the engine: TensorFold PR #10478 (muse_glimmer native CUDA family) ----
# TensorFold PR #10478 head bcbe19957 (branch muse-glimmer on the cswenor fork; reachable from upstream by sha and at refs/pull/10478/head).
# Adds the native CUDA muse_glimmer family (BF16 / ModelOpt NVFP4), the BF16 DFlash-2 drafter (--drafter), paged KV pool,
# host prompt cache, CUDA graphs; bcbe19957 also fixes BF16 DFlash-2 staging and a load-error double-free. Zig 0.17.0.
# Build: zig build -Dgpu=spark -Dnvcc=/usr/local/cuda/bin/nvcc -Doptimize=fast; the product server is tensorfold-native.
# No grammar library: Muse Glimmer structured output is refused (StructuresUnsupported) and required/named tool_choice needs
# a token grammar it does not offer; auto tool calls ride the recipient dialect (<atem:function_calls> -> OpenAI tool_calls).
TF_REPO="${TF_REPO:-https://github.com/ashhart/TensorFold.git}"
TF_REF="${TF_REF:-bcbe19957a4dfbbad18aef8425beb00f3b9d5fba}"
ZIG_VERSION="${ZIG_VERSION:-0.17.0}"
ZIG_SHA256="${ZIG_SHA256:-9e8d11661d4ae3bd57702a3832781e23ad151dde5798e16a5ccd503f65234ff8}"
BASE_IMAGE="${BASE_IMAGE:-nvcr.io/nvidia/pytorch:26.07-py3}"
TF_TAG="mgl-${TF_REF:0:7}"
IMAGE="${IMAGE:-tensorfold-muse-glimmer:${TF_TAG}}"
image_hash() {
  ( cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1
    sed -n "/<<'DOCKERFILE'/,/^DOCKERFILE\$/p" scripts/prepare.sh
    echo "$TF_REPO $TF_REF zig-$ZIG_VERSION $ZIG_SHA256 $BASE_IMAGE"
  ) | sha256sum | cut -c1-12
}
CONTAINER_NAME="${CONTAINER_NAME:-muse-glimmer-tf}"

# ---- serving shape -----------------------------------------------------------
SERVED_NAME="${SERVED_NAME:-muse-glimmer-1.5}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-$SERVED_NAME}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8890}"
CONTEXT="${CONTEXT:-32768}"
PARALLEL="${PARALLEL:-4}"
MAX_TOKENS="${MAX_TOKENS:-32768}"
THINKING="${THINKING:-1}"
# The Muse Glimmer chat template accepts reasoning_effort low|medium|high|xhigh (map strengths 8/32/256/512); its default is xhigh.
REASONING_EFFORT="${REASONING_EFFORT:-}"
# generation_config.json: do_sample true, temperature 1.0, top_p 0.95, top_k 64.
TEMPERATURE="${TEMPERATURE:-1.0}"
TOP_P="${TOP_P:-0.95}"
TOP_K="${TOP_K:-64}"
# Muse Glimmer CUDA stores exact BF16 KV: 13 global layers in 512-token BF16 pages, 39 sliding layers in fixed BF16 rings.
KV_DTYPE="${KV_DTYPE:-bf16}"
# Explicit prompt-cache budget in GiB; 16 GiB default keeps the host prompt cache on (0 disables it).
# The cache budget comes out of the pool pages and is included in the gate below; at 1M the 16 GiB cache
# consumes pool pages, so profiles pin 16 with a recomputed gate (PARALLEL=4 gate 106 GiB; 256K/P=16 gate 114 GiB).
PROMPT_CACHE_GIB="${PROMPT_CACHE_GIB:-16}"
export TENSORFOLD_MEMORY_RESERVE_GIB="${TENSORFOLD_MEMORY_RESERVE_GIB:-10}"

# ---- memory accounting (values from the PR receipt + engine arithmetic) -----
# PR #10478 receipt on GB10 sm_121: ModelOpt NVFP4 target 16.81 GiB on device; NVFP4 assistant drafter 1.55 GiB on device.
# The drafter also holds host codebooks pred/succ (202048 x 256 x 2 bytes each, ~0.19 GiB host). Gate rounds 18.55 -> 19 GiB.
# Scratch at CONTEXT=1048576: target po = round_rows(128) x chunks(2048) x 32 heads x 128 dim x 4 bytes = 4.0 GiB,
# plus pm/pl (64 MiB), logits (49.3 MiB), prompt row buffers (~0.3 GiB) = 4.20 GiB; drafter scratch ~0.13 GiB; gate 5 GiB.
# Fixed per stream: target sliding ring 39 layers x 2 x 2560 x 256 x 2 = 102,236,160 B; page table per slot 2048 x 4 = 8,192 B;
# DFlash-2 tap ring 2080 x 5 taps x 6656 x 2 = 138,444,800 B; drafter ring 5 x 2 x 2176 x 8 heads x 128 x 2 = 44,564,480 B.
# Drafter-on fixed total = 285,253,632 B (~272.0 MiB); drafter-off fixed = 102,244,352 B (~97.5 MiB).
# KV page: 13 full layers x 2(K,V) x 512 tokens x 256 kv_width x 2 bytes = 6,815,744 B (6.5 MiB); page_tokens 512.
# Engine window_rows=16: pool plan's window is CONTEXT+16, so pages = ceil((CONTEXT+16)/512) -> 2049 pages at 1M.
# kv_gib() = ceil((pages * 6,815,744 + fixed_stream_bytes + 256 MiB safety pad) / 1 GiB); at 1M drafter-on -> 14 GiB.
# mem_need_gib = WEIGHTS_GIB + PARALLEL*kv_gib + SCRATCH_GIB + PROMPT_CACHE_GIB + MEM_FLOOR_GIB.
# Profile pin at CONTEXT=1048576, PARALLEL=4, DRAFTS=1, PROMPT_CACHE_GIB=16: 19 + 4*14 + 5 + 16 + 10 = 106 GiB = 108,544 MiB.
# Exact arithmetic estimate (weights + codebooks 18.553 + scratch 4.330 + 4*2049 pages 52.025 + fixed 1.063 + cache 16 + reserve 10) = 101.97 GiB.
# Do NOT lower REQUIRED_FREE_MIB to fit; shrink PARALLEL instead.
KV_PAGE_BYTES=6815744
KV_WINDOW_ROWS=16
if [[ "$DRAFTS" == 1 ]]; then
  WEIGHTS_GIB="${WEIGHTS_GIB:-19}"
  SCRATCH_GIB="${SCRATCH_GIB:-5}"
  FIXED_STREAM_BYTES=285253632
else
  WEIGHTS_GIB="${WEIGHTS_GIB:-17}"
  SCRATCH_GIB="${SCRATCH_GIB:-5}"
  FIXED_STREAM_BYTES=102244352
fi
MEM_FLOOR_GIB="${MEM_FLOOR_GIB:-$TENSORFOLD_MEMORY_RESERVE_GIB}"
kv_gib() {
  local ctx=${1:-$CONTEXT}
  [[ "$ctx" =~ ^[0-9]+$ ]] || ctx=$CONTEXT
  local pages=$(( (ctx + KV_WINDOW_ROWS + 511) / 512 ))
  local bytes=$(( pages * KV_PAGE_BYTES + FIXED_STREAM_BYTES + 268435456 ))
  echo $(( (bytes + 1073741823) / 1073741824 ))
}
mem_need_gib() {
  local ctx=${1:-$CONTEXT}
  local par=${2:-$PARALLEL}
  local cache=${PROMPT_CACHE_GIB:-0}
  echo $(( WEIGHTS_GIB + par * $(kv_gib "$ctx") + SCRATCH_GIB + cache + MEM_FLOOR_GIB ))
}
MEM_NEED_GIB="${MEM_NEED_GIB:-}"

# ---- paths --------------------------------------------------------------------
KERNEL_CACHE="${KERNEL_CACHE:-$HOME/.cache/tensorfold-muse-glimmer}"
STATE_DIR="${STATE_DIR:-$HOME/.local/state/muse-glimmer-tf}"
LOG_DIR="${LOG_DIR:-$HOME/.cache/tensorfold-muse-glimmer/logs}"
IMAGE_FREE_GB="${IMAGE_FREE_GB:-40}"
MODEL_FREE_GB="${MODEL_FREE_GB:-25}"
PREPARED_MARKER="$STATE_DIR/prepared"
VERIFIED_MARKER="$STATE_DIR/verified"

_c() { [[ -t "$1" ]] && printf '\033[%sm' "$2" || true; }
log()  { printf '%s[%s]%s %s\n' "$(_c 1 '1;36')" "$(basename "$0")" "$(_c 1 0)" "$*"; }
warn() { printf '%s[%s] WARN:%s %s\n' "$(_c 2 '1;33')" "$(basename "$0")" "$(_c 2 0)" "$*" >&2; }
die()  { printf '%s[%s] ERROR:%s %s\n' "$(_c 2 '1;31')" "$(basename "$0")" "$(_c 2 0)" "$*" >&2; exit 1; }

# size and mtime of the weight files (and the drafter's): a change makes prepare.sh hash them again
MODEL_DRAFTER_INDEX=model.safetensors.index.json
weights_stamp() {
  local f out=""
  local -a files=("$MODEL_DIR/config.json" "$MODEL_DIR/$MODEL_INDEX" "$MODEL_DIR/$MODEL_TOKENIZER")
  for f in "${MODEL_SHARDS[@]}"; do files+=("$MODEL_DIR/$f"); done
  [[ "$DFLASH2" == 1 ]] && files+=("$DRAFTER_DIR/config.json" "$DRAFTER_DIR/$MODEL_DRAFTER_INDEX" "$DRAFTER_DIR/$DRAFTER_NAME")
  for f in "${files[@]}"; do
    out+="$(stat -c '%s %Y' "$f" 2>/dev/null || echo missing) "
  done
  echo "$out"
}
prepared_state() {
  local label
  label=$(docker image inspect -f '{{index .Config.Labels "tf.patches"}}' "$IMAGE" 2>/dev/null || echo missing)
  echo "model=$MODEL_DIR $(weights_stamp)image=$label hash=$(image_hash)"
}
