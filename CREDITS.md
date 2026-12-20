# Credits

This repository is a thin layer of scripts. Almost everything that makes it work was built by others. Its own work is
licensed under the MIT License ([`LICENSE`](LICENSE)). The image `scripts/prepare.sh` builds also carries TensorFold's
license files from the pinned checkout.

## Model

- **[Muse Glimmer 1.5](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4)** by Meta: the dense causal
  transformer and perception encoder, the ModelOpt NVFP4 quantization-aware-distilled checkpoint, the chat template and
  tokenizer this recipe serves. Apache-2.0, with Meta's Muse Glimmer 1.5 Usage Policy (`USAGE_POLICY.md`, shipped with
  the checkpoint). The model card is the source of the geometry, sampling defaults, reasoning effort levels and
  benchmark claims cited in `README.md` and the profile descriptor.
- **[Muse-Glimmer-1.5-30B-NVFP4-assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant)**
  by Meta: the NVFP4 W4A16 DFlash-2 draft model this recipe loads by default (`DRAFTS=1`). Apache-2.0 per the Muse
  Glimmer model card. Read unmodified from its pinned revision (`29586efd3008f8df8f0c6fd573ec283e3cd85e43`).
- **[DFlash](https://github.com/z-lab/dflash)** by Jian Chen, Yesheng Liang and Zhijian Liu (z-lab, MIT): block
  diffusion for speculative decoding, the method the draft model and its serving follow.
- **[DFlash-2](https://inco.ai/blog/dflash2/)** by Inco AI: the block-diffusion drafter variant and architecture used
  by Muse Glimmer 1.5's assistant (5 layers, block 16, window 2048, target taps `[1,13,25,37,49]`, top-16 bilinear
  selector). The TensorFold CUDA drafter implements its config and serving protocol; this recipe only supplies the
  pinned assistant checkpoint.
- The **perception encoder** (~1.8B ViT-G/14) is part of Meta's checkpoint and is skipped by this CUDA recipe: text
  generation only, no image input served.

## Engine

- **[TensorFold](https://github.com/ashhart/TensorFold)** by Ash Hart ([ashhart](https://github.com/ashhart)) and
  TensorFold contributors: the Zig engine (`tensorfold-native`), its lanes and drafter interfaces, shared CUDA kernels
  and kernel-contract framework. Apache-2.0 (code written before 0.6.0 also keeps its MIT notice). This recipe pins
  TensorFold PR #10478 head `bcbe19957a4dfbbad18aef8425beb00f3b9d5fba` (base `d393119b3`) and builds the stripped
  `-Dgpu=spark` server for GB10/sm_121.
- **Christopher Swenor** ([cswenor](https://github.com/cswenor)): the Muse Glimmer 1.5 native CUDA family in TensorFold
  **PR #10478** (`muse_glimmer` / `muse_glimmer_text`), including BF16 and ModelOpt NVFP4 text-decoder loading, the
  NVFP4 embedding kernel `tf_mg_embed_nvfp4`, BF16 paged global KV and sliding-window rings, the paged KV pool and
  prompt-cache snapshots, the DFlash-2 drafter (BF16 and NVFP4), recipient-dialect reply parsing, slot-independent CUDA
  graphs and the refusal/test coverage. Head `bcbe19957` adds the BF16 DFlash-2 staging fix and the load-error
  double-free fix found by PR testing. The stacked tensor-parallel follow-up PR #10514 is not used by this recipe.
- **KhiryMcCurn** ([KhiryMcCurn](https://github.com/KhiryMcCurn)): the DGX Spark test reported in PR #10478's
  comments, which exercised NVFP4 + NVFP4-assistant and BF16 drafter serving and surfaced the BF16 drafter staging
  segfault fixed at head `bcbe19957`.
- **TensorFold contributors** generally: the shared CUDA attention, linear, norm and embedding operators and kernel
  contract records/tests the `muse_glimmer` family builds on, the Zig build system and CUDA kernel tooling. TensorFold's
  PR #10478 receipt tools (`tools/bench_concurrent.py`, `tools/bench_openai.py`, `tools/bench_cache.py`,
  `tools/exact.py`) produced the measurements cited in `README.md` and the profile descriptor; those tools and the
  source receipts are not copied into this recipe.
- **[Zig](https://ziglang.org)** by the Zig Software Foundation and contributors (MIT): Zig 0.17.0 builds the engine.
- **NVIDIA**: the [PyTorch container](https://catalog.ngc.nvidia.com/orgs/nvidia/containers/pytorch) base
  (`nvcr.io/nvidia/pytorch:26.07-py3`) supplies the CUDA toolkit/nvcc, CUDA libraries and PyTorch runtime, and Model
  Optimizer / ModelOpt defines the checkpoint's NVFP4 format. CUDA kernel compilation follows TensorFold's CUDA build
  path.
- **Hugging Face Hub**: hosts the pinned model and assistant repositories referenced above; `scripts/fetch.sh`
  downloads their pinned files directly through the Hub resolve URLs.

## Recipe

- **MiaAI-Lab** (Mia's AI Lab): this repository's script shape is adapted from the
  [Inkling-2-Mini-DGX-Spark-TensorFold](https://github.com/MiaAI-Lab/Inkling-2-Mini-DGX-Spark-TensorFold) recipe
  (Apache-2.0), including its config precedence (`environment` over `.env` over defaults), resumable pinned-file
  fetching, prepared/verified state markers, image build and checkpoint checks, container lifecycle and log-noise
  filter, smoke test, and README/CREDITS structure. This recipe is authored for Muse Glimmer 1.5 and copies no patch
  stack from that recipe.
- **Peopoli llm-mgr lane conventions** (Shoestring Lab): the fleet's loopback-bind + bearer-vhost posture, Host-header
  allowlist flags for TensorFold's loopback request guard, bind-address-aware port-conflict check, memory gate
  accounting and staged-profile handoff notes shaped the launch scripts and profile documentation. No application code
  from llm-mgr is copied into this recipe.
- **Meta Muse Glimmer 1.5 model card and TensorFold PR #10478 receipt**: the sources for the architecture description,
  sampling/reasoning defaults, refusal semantics and the vendor/receipt claims clearly labelled as not measured on our
  kit in `README.md` and the profile descriptor.

## Measurements and provenance

- The performance figures in `README.md` and the profile's model.json are **claims from TensorFold PR #10478's
  receipt** (GB10 DGX Spark sm_121, Zig 0.17.0, CUDA nvcc 13.0; receipt commit `9bde6a58`, measured binary tree
  `10d2adf5ba6f`, head `bcbe19957`) and **Meta's model-card benchmarks**. They are not measurements made on the
  deployment box in this repository. The recipe README records the pinned checkpoint/drafter SHA-256 values from the
  Hugging Face API LFS metadata.
