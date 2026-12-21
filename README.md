# Muse Glimmer 1.5 30B NVFP4 on one DGX Spark — TensorFold recipe

Meta's `meta-models/Muse-Glimmer-1.5-30B-NVFP4` checkpoint on TensorFold's Zig engine `tensorfold-native`, one GB10
(sm_121), CUDA, with the NVFP4 DFlash-2 assistant drafter. Text generation only (the checkpoint's vision tower is skipped
by CUDA). Format follows the Inkling 2 Spark recipe; TensorFold PR #10478 adds the `muse_glimmer` CUDA family.

## Pins

| What | Pin |
|---|---|
| Model | `meta-models/Muse-Glimmer-1.5-30B-NVFP4` @ `10be8b0abc62ea899ac715f7d9ad29517b203604` (HF commit sha), 5 shards (~17.4 GB decimal) |
| Drafter | `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant` @ `29586efd3008f8df8f0c6fd573ec283e3cd85e43` (DFlash-2, NVFP4 W4A16, 5 layers, block 16, window 2048, taps [1,13,25,37,49], selector rank 256 / top 16, ~1.87 GB) |
| Engine | TensorFold PR #10478 head `bcbe19957a4dfbbad18aef8425beb00f3b9d5fba` (branch `muse-glimmer`, cswenor fork; upstream `ashhart/TensorFold.git` via sha / `refs/pull/10478/head`). Base `d393119b3`; commit `bcbe19957` adds the BF16 DFlash-2 staging fix and load-error double-free fix. |
| Build | Zig `0.17.0` (`aarch64-linux`), base `nvcr.io/nvidia/pytorch:26.07-py3` (CUDA 13.3 nvcc in this base; PR receipt used CUDA 13.0), `zig build -Dgpu=spark -Dnvcc=/usr/local/cuda/bin/nvcc -Doptimize=fast --prefix /opt/tensorfold` — stripped single-GPU product server (all families, `tensorfold-native`), kernels embedded. No recipe patches, no libtfgrammar. |
| Image | `tensorfold-muse-glimmer:mgl-bcbe199`, label `tf.kernels=embedded tf.family=muse_glimmer tf.patches=<image hash>` |

Weights SHA-256 pins (HF API LFS oids; checked once per unchanged set, marker in `~/.local/state/muse-glimmer-tf/verified`):

- `model-00001-of-00005.safetensors` 4,453,729,620 B `577b775ce43d7b3d25bc5e4ee0e7d816ec7ad5c0c9228e1381c6c8bb4c426ebc`
- `model-00002-of-00005.safetensors` 4,486,716,256 B `902df414111bb503977d1f9b37543d4bd4e97790344dfe4729e61f0952cb383d`
- `model-00003-of-00005.safetensors` 4,486,716,240 B `e7f1b594a42bf44e5777fd34736b5825ce87b7625dbc70d1577d95623d8dfddd`
- `model-00004-of-00005.safetensors` 2,243,357,852 B `8d18a0b35eaf0d2d4a0cb6d1bc4a5b5642e4659ae7e1e5b275006110d1aa8b4b`
- `model-00005-of-00005.safetensors` 1,730,909,328 B `331a47e37b049a1bc10e1c37bcc30ae8558046618ec048a491d5fac7f3fad32b`
- `tokenizer.json` 28,129,897 B `c9dbee66967b58f31a7c27f723c3760da3526ccd0427578e8905b0abb0031c4d`
- drafter `model.safetensors` 1,870,223,840 B `afc273ea55477d3a64e32082ad3b06f4b55004146d4f7e96e4f990eef0a07cfe`

## The model (from the pinned checkpoint config and model card)

Dense causal transformer, 52 layers, hidden 6656, SwiGLU FFN intermediate 19,968, 32 query heads / 2 KV heads
(GQA 16:1), head_dim 128, vocab 202,048 (200,000 BPE + 2,048 special). Attention schedule repeats
`[sliding, sliding, sliding, full]`: 39 sliding-2048 layers (RoPE θ = 500,000, local layers only) plus 13 full-attention
layers (NoPE). Gated attention, centered post-norms (`post_norm_eps=1e-8`), `qk_scale_factor=3.87`,
`output_multiplier=0.19611613513818404`, final logit softcap 20.0, EOS `[200001, 200008]`, max position embeddings
1,048,576. A ~1.8B ViT-G/14 perception encoder is in the checkpoint config (mixed W4A16 NVFP4/MXFP8) and is skipped by
CUDA. Checkpoint quantization config: `quant_method=modelopt`, `quant_algo=MIXED_PRECISION`, `kv_cache_quant_algo=null`,
418 quantized text entries all group_size 16, mix of NVFP4 (FFN weights) and W4A16_NVFP4 (attention projections);
NVFP4 embedding kernel `tf_mg_embed_nvfp4`. Model card best practices: temperature 1.0, top_p 0.95, top_k 64;
reasoning_effort low/medium/high/xhigh (default xhigh).

The drafter config is a DFlash-2 draft model: 5 layers, 32 heads / 8 KV heads, hidden 6656, intermediate 19,968,
window 2048, block 16, mask token 201818, target taps `[1,13,25,37,49]`, conv kernel 2 / group 16, selector rank 256 /
top 16, ModelOpt W4A16_NVFP4, `kv_cache_quant_algo=null`.

## What the CUDA family serves — and refuses

- Checkpoints: BF16 or ModelOpt NVFP4 (W4A16); other quantization refused (`UnsupportedMuseGlimmerQuantization`).
- KV: exact BF16 only. TensorFold CUDA uses 13 full layers in 512-token BF16 pages and 39 sliding layers in fixed BF16
  rings (ring 2560 rows = prompt chunk 512 + window 2048 rounded to 64); `KV_DTYPE=bf16` is the only option here. Model
  card's NVFP4 global KV cache is a muse-inference feature, not implemented by this CUDA family.
- Drafter: NVFP4 DFlash-2 assistant loaded as-is (`openDrafter` ignores `--drafter-bits`); BF16 DFlash-2 assistant also
  supported by the engine but not pinned by this recipe. `DRAFTS=0` serves plain decode. Drafter uses 5 target tap
  rings (2080 rows per slot) and per-slot drafter KV rings (2176 rows).
- Vision: NOT implemented on CUDA. Image requests return `MuseGlimmerTextOnly`; the recipe never passes `--vision` and
  the profile is text-only.
- Structured output: refused (`StructuresUnsupported`); there is no grammar compiler / libtfgrammar in this recipe.
  Required or named `tool_choice` is refused (needs a token grammar); optional tool use is fine.
- Tool calls: auto tool calls ride the recipient dialect (`<atem:function_calls>` → OpenAI `tool_calls`), parsed by the
  server; not verified on this box yet — owed probe at bring-up.
- Reasoning: `--thinking` default in profile; template supports low/medium/high/xhigh strengths 8/32/256/512, default
  xhigh. There is no `enable_thinking` template switch: `chat_template_kwargs.enable_thinking=false` or
  `reasoning_effort: none` hides the self-reasoning trace from the reply and renders the lowest effort (low, 8); the
  model still thinks at low strength. `REASONING_EFFORT` accepts only the four template levels.
- Prompt cache: recipe defaults `PROMPT_CACHE_GIB=16`, so the host prompt cache is on by default; explicit budget `0`
  turns it off. The cache budget comes out of the pool pages and is included in the memory gate (see below): at 1M the
  16 GiB cache consumes pool pages, and profiles pin 16 with a recomputed gate. PR receipt verified chat prompt-cache
  reuse with the default active cache (`reused/reused`); raw `/v1/completions` does not cache. If you change the budget,
  recompute the gate or lower `PARALLEL`.
- Admission/refusals: `PastContext`, `NoFreeSlot`, `PastPages`, `ParallelPastRound` (at most 128 streams), no stream
  fitting after weights (`NoStreamFits`), non-finite logits; `--parallel` cap profile uses 4.

## Memory math (`CONTEXT=1048576`, `PARALLEL=4`, drafter on)

PR #10478 receipt on GB10 sm_121 measured NVFP4 target **16.81 GiB on device** and NVFP4 assistant **1.55 GiB on
device**; drafter host predecessor/successor codebooks add ~0.19 GiB. Source arithmetic at 1M:

- Weights gate: 16.81 + 1.55 + 0.19 = 18.55 GiB → **19 GiB**
- Target scratch: `po = 128 rows × 2048 chunks × 32 heads × 128 dim × 4 B = 4.0 GiB`; pm/pl = 64 MiB, logits 49.3 MiB,
  prompt buffers ~0.3 GiB (plus `partBytes`, tap_out etc.) → 4.20 GiB; drafter scratch ~0.13 GiB → **5 GiB**
- KV per stream at 1M: pages = ceil((1,048,576 + 16)/512) = 2049 pages × 6,815,744 B (13 full layers × K/V × 512 × 256
  × 2 B BF16) = 13.006 GiB; fixed = sliding ring 102,236,160 B + page table 8,192 B + DFlash-2 tap ring 138,444,800 B
  + drafter ring 44,564,480 B = 285,253,632 B (272.0 MiB); + 256 MiB safety pad → 13.522 GiB → gate ceil **14 GiB**
- Reserve: `TENSORFOLD_MEMORY_RESERVE_GIB=10` (pin explicit; engine default is 10% ≈ 12.2 GiB)
- Gate: `19 + 4×14 + 5 + 16 + 10 = 106 GiB` = **108,544 MiB** (`REQUIRED_FREE_MIB`); with `PROMPT_CACHE_GIB=0`
  it is `19 + 4×14 + 5 + 0 + 10 = 90 GiB` = **92,160 MiB**.

Exact component estimate (weights+codebooks 18.553 + scratch 4.330 + 4×2049 pages 52.025 + 4×fixed 1.063 + cache 16 +
reserve 10) = **101.97 GiB**, so the gate is conservative by ~4 GiB. Pool pages are planned by the engine after loading;
the recipe gate sizes four full windows at 1M; if idle MemAvailable is below the gate, stop other work or lower
`PARALLEL` — never lower `REQUIRED_FREE_MIB` to fit. Drafter-off gate: weights 17 + `PARALLEL`×ceil((pages×6,815,744 +
102,244,352 + 268,435,456)/1GiB) + 5 + cache + 10; at P=4 cache=16 it is 17+4×13+5+16+10=100 GiB (cache=0: 84 GiB).

Disk: target checkpoint 17,401,429,896 B (~16.2 GiB disk), drafter 1,870,223,840 B (~1.74 GiB disk), ~19.27 GB total;
image needs ~40 GB free under Docker root; recipe preflight requires 25 GB free under `$HOME`.

## Recipe receipt claims (PR #10478, GB10 sm_121, nvcc 13.0; receipt commit 9bde6a58 / measured tree 10d2adf5ba6f; head bcbe19957)

These are the PR's claims, **not measured on spark2 here**:

- NVFP4 + NVFP4 assistant, `tools/bench_concurrent.py --alone --serial --temperatures 0`: `code` 1× **44.6 tok/s**,
  `serial` 184 accepted / 0 plain drafted; `code` 4× aggregate **117.2 tok/s** (steady 122.7); `chat` 1× **32.5 tok/s**
  (162 accepted, prompt `reused/reused`); `chat` 4× aggregate **102.8 tok/s** (steady 102.7). Bit-exact / equal rows
  against serial `"draft": false`; concurrent equals solo.
- BF16 target + BF16 assistant 4.97 GiB: plain 4.5 tok/s → DFlash-2 20.4 tok/s (4.5×), 103/263 accepted,
  `sha=de8421ac91c2`, bit-exact (head bcbe19957). BF16 target + NVFP4 assistant 1.55 GiB: plain 4.49 tok/s
  (`sha=74ea826737edb0dd`) → DFlash-2 11.55 tok/s (2.57×), bit-exact.
- `tools/bench_openai.py`: NVFP4 + DFlash-2 `fibonacci-raw` median **44.44 tok/s** (ttft 0.158 s), `gpu-chat-no-think`
  median **32.44 tok/s** (ttft 0.245 s); verify 1..16 rows 71.55–72.96 ms, draft block 12.58 ms (0.839 ms/draft).
  BF16 verify 1..16 rows 222.08–225.28 ms, draft block 19.10 ms.
- `tools/bench_cache.py --tokens 64 --repeats 2 --streams 2 --require-cold`: cold first request (2,571 prompt tokens)
  ttft 2.343 s, decode 64.30 tok/s, repeated/concurrent rows bit-exact (`token_sha=b7ed75a56b10`). Chat prompt cache
  active; raw `/v1/completions` does not cache.
- Coverage: long context up to **127.3K** tokens tested; vision tower not implemented (host refusal test); sm_80/86/89/
  120 live runs not done (only sm_121 hardware). **1M context has not been exercised by this receipt** — owed needle probe.
- PR test comment: NVFP4 + NVFP4 assistant ready in 39 s, 21–54 tok/s single stream, 52 tok/s across four at
  `--context 65536`; BF16 segfault (fixed in bcbe19957); BF16 plain loads 65 s, 4.4 tok/s, 11.8 across four, ~100 GiB.

Model card claims (xhigh; not measured here): AA Intelligence Index v5.0.2 34; DeepSWE v1.1 74.1; Terminal-Bench 4.1
34.9; Terminal-Bench-Science 18.1; ALE v1.1 39.7; GDP.pdf 26.8; AutomationBench 65.0; DeepSearchQA 90.7; FrontierCode
26.2; OSWorld v2.1 32.1; VideoMME v2 66.0; MMMU Pro 80 (vision benchmarks do not apply to CUDA text-only). Model card
says NVFP4 shows 1.3% average accuracy loss vs INT4's 2.0% and "strongly consistent" with BF16.

## Usage

```bash
# defaults: CONTEXT 32768, PARALLEL 4, BF16 KV, DRAFTS 1 (NVFP4 assistant), thinking, prompt cache on (16 GiB)
./start.sh
CONTEXT=1048576 PARALLEL=4 ./start.sh        # profile muse-glimmer-1.5-tf-1m shape (gate 106 GiB; idle box needed)
DRY_RUN=1 CONTEXT=1048576 ./start.sh         # print docker command
./start.sh restart --context 1048576 --parallel 4 --allowed-host spark2.lan --allowed-host 192.168.1.7 --allowed-host llm-spark2.lan
DRAFTS=0 ./start.sh restart                  # plain decode
PROMPT_CACHE_GIB=0 ./start.sh restart        # disable host prompt cache (gate recomputes)
./stop.sh
scripts/fetch.sh                             # target only; scripts/fetch.sh drafter
scripts/prepare.sh                           # image + fetch + verify; --rebuild / --rehash
```

`start.sh` runs `scripts/prepare.sh` when `prepared_state` differs from the marker, checks the native CLI arguments,
stops/removes the predecessor container, rejects port conflicts on the bound address only (a LAN-IP nginx listener on
192.168.1.7:8890 does not block the loopback 127.0.0.1:8890 bind; wildcard/loopback listeners do), refuses below the
memory gate unless `MEM_CHECK=0` or `DRY_RUN=1`, forwards `TENSORFOLD_*` and `TF_*` container env vars
(`TENSORFOLD_API_KEY` by name), waits for `/health`, then runs a chat smoke test with reasoning off. Note the fleet's
bearer nginx vhost needs `--allowed-host` entries for LAN Host headers (profile passes `spark2.lan`, `192.168.1.7`,
`llm-spark2.lan` through `CLUSTER_START_ARGS`).

Env knobs: `MODEL_DIR`, `DRAFTER_DIR`, `MODEL_ID`, `HF_REVISION`, `DRAFTER_REPO`, `DRAFTER_REV`,
`CONTEXT`, `PARALLEL`, `MAX_TOKENS`, `THINKING`, `REASONING_EFFORT`, `DRAFTS`, `DRAFTER`, `TEMPERATURE`, `TOP_P`,
`TOP_K`, `KV_DTYPE`, `PROMPT_CACHE_GIB`, `SERVED_NAME`, `HOST`, `PORT`, `TENSORFOLD_MEMORY_RESERVE_GIB`, `WEIGHTS_GIB`,
`SCRATCH_GIB`, `MEM_FLOOR_GIB`, `MEM_NEED_GIB`, `PREPARE`, `DRY_RUN`, `FOREGROUND`, `WAIT_TIMEOUT`,
`IMAGE`, `TF_REPO`, `TF_REF`, `ZIG_VERSION`, `BASE_IMAGE`, `CONTAINER_NAME`, `KERNEL_CACHE`, `STATE_DIR`.

## Licence

- Muse Glimmer 1.5 weights, drafter heads and perception encoder: **Apache 2.0** (model card header + LICENSE), with
  Meta's Muse Glimmer 1.5 Usage Policy (`USAGE_POLICY.md`) applying to use.
- TensorFold: **Apache 2.0** (`LICENSE` in the pinned tree).
- The recipe scripts in this folder are licensed under the MIT License ([`LICENSE`](LICENSE)); upstream credits are in
  [CREDITS.md](CREDITS.md). The model card and usage policy travel with the downloaded checkpoint files.
