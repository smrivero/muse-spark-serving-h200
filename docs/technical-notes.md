# Notes for serving run a83e797212244ae7: the patch of run 6f66beee4af04d5e plus per-shard QKV in sequence-parallel prefill

Patch against SGLang `297e54fd`: 54 files under `python/sglang`, 5,403 lines added, 309 removed, 13 new files. It is the patch of run `6f66beee4af04d5e` (2.413x) with one more change, section 3; everything else is unchanged. The patch is a stack of small, independent changes plus one large kernel (section 6, about half of the added lines). Upstream they would be separate pull requests; the sections below follow that split.

## How this was built and tested

- **Hardware.** A rented vast.ai machine with 2 x H200 NVL (one at a time), about 23 hours of rental in total. I never had an 8-GPU node: everything that depends on 8 GPUs was measured only by the judge's checks and runs listed below.
- **Model.** "R1" is a cut of the target: the first 20 of its 62 layers, with the real weights of the official checkpoint (layer 0 is BF16, layers 1 to 19 NVFP4), served with TP2/EP2 and the judge's other flags.
- **Draft.** The real DFlash draft reads a late target layer, so it cannot run on a 20-layer cut. Local runs used a dummy draft with a fixed acceptance of 4 tokens per round. Anything that could change acceptance or output quality was therefore judged by the official checks, not locally.
- **What the local runs checked.** The same token ids as the previous build on fixed prompts, no failed requests with 32 users, and throughput A/B between builds on the same host.

## Launch flags

| Flag | Change | Why |
|---|---|---|
| `--enable-hierarchical-cache` | dropped | See section 1. |
| `--enable-layernorm-sp` | added | Stock sequence-parallel prefill, wired here to the Hopper experts (section 2). |
| `--moe-runner-backend nvfp4_w4a16_sm90` | changed | Selects the Hopper NVFP4 expert kernel (section 6). |
| `--swa-full-tokens-ratio 0.15` | changed | Goes with freeing out-of-window KV slots (section 8). |
| `--hicache-size 132` | changed | Left over from earlier runs; it has no effect once HiCache is off. |

## Where the speedup comes from

Measured by the judge on my own runs and checks:

| Step | Evidence |
|---|---|
| HiCache off | check `b6e20058`: +24.3 % tok/s/GPU at 32 users over check `25922916`, nearly the same code with HiCache on |
| MoE block split over tokens in prefill, later the full sequence-parallel prefill | check `77312d1d`: +11.8 % at 32 users |
| Hopper NVFP4 expert kernel | check `8fc9c199`: +39 % at 16 users over my previous run |
| Freeing out-of-window KV slots, ratio 0.15 | check `d65d43b5`: +9.6 % at 32 users, usable KV 1.89 M to 3.56 M tokens |

Scored runs along the way: 1.039x (`8b6e62f5`), 1.587x (`677fa9da`), 1.958x (`e3b663a7`), 2.413x (`6f66beee`).

## 1. HiCache

With `--enable-hierarchical-cache` every chunk's KV is also written through to host memory. On this workload the GPU prefix cache already hits 92 %. Without the flag, tok/s/GPU at the judge rose by about 9 % with 1 user (check `4da5c494` against run `6f66beee`) and 24 % with 32 users (checks `25922916` and `b6e20058`). Dropping the flag is the whole change; no code is involved.

## 2. Prefill across the TP ranks

- **Sequence-parallel prefill on the Hopper experts.** Stock `--enable-layernorm-sp` dispatches rows to the experts. The Hopper kernel sees every token, so here SP gathers the token shards for the experts instead (`layernorm_sp_hook.py`, `layernorm_sp.py`, `muse_spark.py`). It uses NCCL gathers and reduce-scatters only, and applies above a floor derived from the custom all-reduce's size limit (the server log prints the value). Smaller forwards, which include decode, stay replicated.
- **Without the SP flag**, the MoE block alone is split over tokens (`_token_sharded_moe`). The decision uses shapes and static config only, so every rank joins the same collectives.
- **SP entry.** The text embedding reaches each rank as its own row block by reduce-scatter (`VocabParallelEmbedding.forward_row_shard`). Under a full prefill graph it stays replicated.
- **SP exit.** Only each request's last token is gathered when nothing reads the other rows (`logits_processor.py`).
- The RoPE table is sized to the served context plus a margin instead of the config's maximum.

## 3. QKV multiplied shard by shard (the only change against run 6f66beee4af04d5e)

- In sequence-parallel prefill each layer waited for the all-gather of the hidden states before its QKV GEMM. Stock already has a per-shard path for this, `_all_gather_matmul_cublas` in `kernels/ops/communication/sp_collective_gemm.py`: the peers' shards are copied on a second stream and one `torch.mm` runs per shard as it lands.
- That path sat behind a Blackwell check its cuBLAS backend does not need. The patch keeps the check for the CUTLASS backends only, and `layernorm_sp.py` routes the BF16 `qkv_proj` input to the per-shard path (`overlap_gather_with_matmul`).
- It applies to forwards of at least 8,192 tokens (`_GATHER_OVERLAP_MIN_TOKENS`). Smaller forwards keep the plain all-gather and GEMM, because with few rows per rank there is no GEMM time to hide behind the copies. The 8,192 is an estimate from one-GPU GEMM timings, not a measurement on 8 GPUs.
- Same bits: on one H200 the per-shard GEMMs equal the whole GEMM bit for bit in the 8-rank and 2-rank shapes, and on the 2 x H200 host the server returned the same token ids.
- Measured on 2 x H200 only: +1.7 % tok/s/GPU with 1 user and 80K-token prompts, +2.6 % with 32 users. It had not run on 8 GPUs before this run.
- When active, the server log says "Muse LayerNorm SP multiplies qkv shard by shard as the gather lands."

## 4. Attention and KV writes

- **Contiguous KV for long full-attention prefill.** For a single sequence with at least 4,096 new tokens and 32,768 context tokens, the FP8 KV is copied byte for byte into a contiguous scratch, so FA3 reads it through its TMA path instead of the paged one. It is never used for the draft block.
- **FP8 KV store in the fused QK-norm/RoPE kernel.** The kernel stores through a lookup table built from torch's own `.to(float8_e4m3fn)` for every BF16 bit pattern, so the bytes are the ones the stock writer produces.
- **EXTEND metadata.** One Triton kernel computes the integer metadata of an ordinary FA3 EXTEND with page size 1 (`prefill_metadata.py`). A host-only gate decides; any other configuration takes the stock path.
- **Verify step.** The target's attention metadata for the verify is planned once instead of pre-planned and re-planned (`dflash_worker_v2.py`). The draft block's attention (FA4, Hopper) gets a uniform query layout when its batch is structurally uniform. Both gates read host metadata only.

## 5. Host side

- **Chat tokenization.** Stock already caches the token ids of prompt segments per tokenizer. This patch also cuts a rendered chat prompt at its added tokens, so earlier turns, the system prompt and the tool list are encoded once and a later turn encodes only its new text (`parallel_prompt_encode.py`). The ids are the same as a full encode.
- The cache's LRU budget goes from 2^20 to 2^22 tokens. With many long conversations interleaved, the smaller budget evicted each conversation before its next turn.
- The tokenizer plan and the segment encoder are built once per tokenizer under a lock; requests that arrive together no longer each build one. The plan reads only the config sections it needs instead of serializing the whole tokenizer.
- The chat handler no longer decodes the prompt back to text when the request is sent as token ids (`serving_chat.py`). The other endpoints keep the text.
- `DeferredInputRelease` frees finished prompts' id lists after the next request is dispatched, instead of between the last output and the end of the stream.

## 6. Routed experts on Hopper

- **Kernel.** `kernels/jit/csrc/moe/nvfp4_w4a16_sm90.cuh` with its op and weight repack (`kernels/ops/moe/nvfp4_w4a16_sm90.py`, `kernels/ops/quantization/nvfp4_sm90_repack.py`): grouped NVFP4 x BF16 expert GEMMs for sm_90a, both in one persistent launch. The weights are repacked at load from the ModelOpt checkpoint into the kernel's layout: the same 4-bit codes and block scales, stored in a different order.
- **Build check.** `kernels/jit/utils/wgmma_rs_hazard.py` and a `post_build` hook in `load_jit`. The kernel issues `wgmma` from registers, and the loader rejects a build whose SASS shows the ptxas register-overwrite hazard.
- **Memory.** `torch.cuda.empty_cache()` before each layer's repack. Without it the allocator kept the native weights' segments and the KV pool lost 39 % of its tokens in a check.
- **Fewer launches.** The kernel returns each route's local expert id, so the caller's combine needs no separate id-mapping launches. `kSmallRoutes` goes from 1024 to 2048, which puts the 256-token decode bucket on the one-launch plan.
- **Wiring.** The backend is opt-in. `modelopt_quant.py` rejects it on a GPU that is not sm90 and for FusedMoE layers other than the Muse routed experts, with an error that says to use `marlin`.
- **Marlin.** `marlin_template.h` skips `ldmatrix` and `mma` for 16-row sub-blocks made only of padding rows (a macro restores the stock loops). It only affects the Marlin backend, which this run does not select for the target's routed experts.

## 7. BF16 experts and the router

- Triton tile configs for `E=32,N=4096` on `NVIDIA_H200` and `NVIDIA_H200_NVL` (four JSON files under `triton_3_8_0`).
- GEMM1 does not store rows of inactive routes when its only reader is the filtered `silu_and_mul`, which returns on those routes before reading them.
- GEMM2 leaves the rows of slots routed to other ranks unwritten, and the finalizer receives the slot ids and skips them. The finalizer also serves batches under 32 rows.
- For 8 tokens or fewer, the router logits use the existing `router_gemm` kernel in FP32 on Hopper as well, with the router weight stored K-major.
- Up to 136 tokens, the routing kernel adds the two FP32 partial products of the split router GEMM itself, with one IEEE round-to-nearest add, as `torch.add_` does. Above that the materialized add was faster on H200.
- The router is enqueued earlier on the side stream, and the pre-expert norm on the main stream before the router join. The TRT-LLM FP4 runner, which fuses that norm, is left as it was.
- Global-to-local expert ids come from a table shifted by one, so the drop sentinel needs no branch.
- The pooler's GEMM plus all-gather path is allowed on Hopper for 8 rows or fewer when multicast is available.

## 8. Speculative decoding and scheduler

- The draft's context projection is split by output columns over the TP ranks and gathered (`models/dflash.py`). This changes draft proposals only; every output token is still verified by the target.
- The draft's prefix KV for all layers is written by one kernel instead of a per-layer loop (`batched_prefix_store.py`).
- The selector walk writes into preallocated outputs, and the greedy argmax across ranks is finished by one small Triton kernel with `torch.argmax`'s first-maximum and NaN rules.
- A finished request's last output is sent before its radix-cache insert and release.
- Muse env defaults: the forced-off `SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS` is removed, used with `--swa-full-tokens-ratio 0.15`; `SGLANG_OPT_CUDA_GRAPH_FILL_FAST_PATH` defaults to on.

## Numerics

- No precision is lowered. Expert weights stay NVFP4 as in the checkpoint, activations BF16, KV FP8 as stock, sums FP32.
- Outputs are not bit-identical to stock in these places: the Hopper expert kernel (the order of its FP32 sums differs from Marlin's), the FP32 router GEMM for 8 tokens or fewer, the sequence-parallel collectives (reduction order), and the draft's split projection (draft only).
- Bit-exact by construction or by test: the weight repack, the FP8 KV lookup table, the contiguous KV copy, the routing add, the tokenization changes, the per-shard QKV GEMMs.
- Nothing on the output side is cached or replayed. The only cache added is the input-side tokenization cache described above.
- Run `6f66beee`, without section 3: prefill KL 0.048, decode KL 0.011, rescoring 0.96 and 0.97.

## Scope and known limits

- Thresholds in the patch (136 tokens, 8 rows, 4,096 and 32,768 tokens, 2048 routes, 8,192 tokens) are size crossovers measured or estimated on H200. None keys on the number of users or on the benchmark's prompts.
- The tokenization cache budget (2^22 tokens) is a constant. An upstream version should derive it from `--max-running-requests` and the context length.
- `router_gemm`'s `split_k` was not tuned on H200, and the contiguous-KV thresholds were chosen, not swept; the code comments say so.
- Unit tests for these changes live under `test/` in my tree and are not in the patch, which may only touch `python/sglang`.

## Upstream work used

SGLang `#50800` and `#50799` (the Hopper expert kernel and its build check), `#50802`, `#50051`, `#50084`, `#45895` and `#50432`; the token-split algorithm of vLLM `#63722`.
