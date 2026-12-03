# Faster Muse Spark 816B serving on H200: 2.50× stock SGLang

My entry to the serving track of the **Muse Spark Open Kernel Challenge** (November 2026). It is one patch to SGLang, scored at **2.500×** stock by the official judge on 8 × H200.

| | |
|---|---|
| Final run | `a83e797212244ae7` |
| Base | SGLang v0.5.23, commit `297e54fd` |
| Patch | [`patch/muse-spark-serving.patch`](patch/muse-spark-serving.patch): 54 files, +5,403 / −309 lines |
| Launch flags | [`launch-flags.txt`](launch-flags.txt) |
| Full details | [`docs/technical-notes.md`](docs/technical-notes.md), the notes sent with the run |

## The goal

Make SGLang serve `Muse-Spark-Open-816B-A42B-NVFP4` faster **without changing what the model computes**.

- **Model:** a Mixture-of-Experts model with 816B parameters, 62 layers, 256 experts per layer and 4-bit (NVFP4) expert weights.
- **Draft:** DFlash speculative decoding. A small model guesses 8 tokens and the big model checks them in one pass.
- **Hardware:** one node with 8 × H200 (TP8/EP8).
- **Traffic:** long, multi-turn coding conversations with 1, 4, 16 and 32 users at once. First prompts are longer than 70K tokens.
- **Score:** tokens per second per GPU at stock's per-user speed, divided by stock's. The final score is the geometric mean of the four loads.
- **Rules:** no lower precision, no skipped work, outputs that agree with stock, at most 2 GB more memory per GPU, and time to first token at most 2× stock's.

## Result

Measured by the official judge on 8 × H200:

| Concurrent users | 1 | 4 | 16 | 32 |
|---|---:|---:|---:|---:|
| Stock, tokens/s per GPU | 6,514 | 9,773 | 12,256 | 12,680 |
| This patch, tokens/s per GPU at stock's per-user speed | 15,373 | 24,398 | 32,089 | 32,089 |
| **Speedup** | **2.36×** | **2.50×** | **2.62×** | **2.53×** |

Quality stayed inside the judge's limits: prefill KL 0.048 (limit 0.11), decode KL 0.011 (limit 0.035).

How the official score grew:

| Date | Score | Main additions |
|---|---:|---|
| Nov 14 | 1.006× | First small kernel changes |
| Nov 15 | 1.011× | Less waiting around the router, fused prefill metadata |
| Nov 16 | 1.039× | Earlier router, fewer launches, smaller RoPE table |
| Nov 17 | 1.587× | Hopper MoE kernel, more KV memory |
| Nov 18 | 1.958× | Prefill split across the 8 GPUs |
| Nov 19 | 2.413× | Host cache off, faster chat front end |
| Nov 19 | **2.500×** | QKV multiplied shard by shard |

## Hardware I used, and what "R1" is

I never had access to an 8-GPU node.

| | Official judge | My test machine |
|---|---|---|
| GPUs | 8 × H200 | 2 × H200 NVL, rented, about 23 hours in total |
| Model | All 62 layers | **R1**: the first 20 layers |
| Parallelism | TP8/EP8 | TP2/EP2 |
| Draft | Real DFlash draft | Dummy draft, fixed at 4 accepted tokens per round |

**R1 is my own cut of the model**, with the real weights of its first 20 layers (layer 0 in BF16, layers 1 to 19 in NVFP4). It is not a separate model and has nothing to do with DeepSeek-R1. It exists because the full model does not fit on two GPUs. Its text output is not meaningful, but it runs the same kernels and code paths.

On R1 I checked that a new build returned the same tokens as the previous one where it should, had no failed requests with 32 users, and was faster on the same machine. Anything that depends on 8 GPUs, on the real draft or on output quality was measured only by the judge.

## Main difficulties

- **No 8-GPU node.** Communication across 8 GPUs could not be tested locally. The last change had never run on 8 GPUs before its scored run.
- **Few official measurements.** One scored run and three checks per day, and one check waited about 24 hours in the queue.
- **Small gains hide in noise.** Many changes were worth less than 1 %, close to the run-to-run difference.
- **A faster kernel that ate memory.** The new MoE kernel gave +39 % at 16 users, but the space for cached conversations (KV) dropped 39 %. Temporary buffers were fragmenting the GPU memory pool. Clearing PyTorch's cache before each layer is repacked fixed it.
- **Local tests that did not match the judge.** My local runs had the host cache off while the judge had it on. Finding that mismatch late led to one of the largest gains.

## The optimizations

### 1. Hopper kernel for the MoE experts
- **Problem:** the experts took an estimated 35–55 % of the time on stock's generic 4-bit kernel (Marlin).
- **Change:** ported and adapted the upstream SGLang kernel for H200 (`#50800`). It runs all the experts in one GPU launch. Weights are only reordered at load time; their values do not change.
- **Result:** **+39 % throughput at 16 users** (judge check).

### 2. Prefill split across the GPUs
- **Problem:** by my analysis, about 75 % of the dense work in the MoE block was repeated on all 8 GPUs.
- **Change:** each GPU handles only its share of the tokens. This grew into stock's sequence-parallel prefill (`--enable-layernorm-sp`), wired to the Hopper experts.
- **Result:** **+11.8 % at 32 users** for the first version (judge check). The run that added the full version, with other changes, went from 1.587× to 1.958×.

### 3. Host cache (HiCache) off
- **Problem:** SGLang also copied every conversation's KV to CPU memory, which cost time.
- **Change:** one flag removed. All 32 conversations already fit in GPU memory and the GPU prefix cache hit 92 % of the time.
- **Result:** **+24.3 % at 32 users** (judge check).

### 4. More room for conversations in GPU memory
- **Change:** free the sliding-window KV slots that are no longer needed, and give that memory to the full KV (`--swa-full-tokens-ratio 0.15`).
- **Result:** usable KV went from 1.89M to 3.56M tokens, and **+9.6 % at 32 users** (judge check).

### 5. QKV multiplied shard by shard
- **Problem:** in split prefill, every layer waited for all the data from the other GPUs before computing Q, K and V.
- **Change:** multiply each GPU's piece as soon as it arrives. It applies only to passes of 8,192 tokens or more.
- **Result:** **2.413× → 2.500×**. It was the only code change between those two runs.

### 6. Smaller pieces
- **Router:** starts earlier, uses fewer launches, and runs in FP32 for very small batches.
- **Attention:** long prefill reads the KV as one contiguous block, and the KV write is fused with the QK norm and RoPE.
- **DFlash:** the draft's context projection is split across GPUs, its KV is written by one kernel, and token selection uses fewer steps.
- **CPU side:** earlier turns are not tokenized again, the chat handler no longer decodes the prompt without need, and simultaneous first requests share one tokenizer plan.
- **BF16 experts:** tuned Triton configurations for H200, and no writing of unused rows.

## Is the output identical to stock?

Not bit for bit. No precision is lowered, but some sums run in a different order (the Hopper expert kernel and the collectives), and the router runs in FP32 for 8 tokens or fewer. The judge's quality checks passed. The [technical notes](docs/technical-notes.md#numerics) list what is bit-exact and what is not.

## Apply the patch

```bash
git clone https://github.com/sgl-project/sglang.git
cd sglang
git checkout 297e54fd105e974cdf401e5b4d20253a22c16f90
git apply /path/to/patch/muse-spark-serving.patch
```

Start the server with the flags in [`launch-flags.txt`](launch-flags.txt). You also need the model, its DFlash draft and 8 × H200. The thresholds were tuned or estimated for H200.

## How it was built

I directed AI coding agents that researched, wrote and tested the code. I set the priorities, ran the submissions and decided what went into each one.

## License and credits

Apache License 2.0, the same as SGLang. See [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE). The patch builds on SGLang and on upstream pull requests listed in `NOTICE`; the Hopper expert kernel is a port of upstream work.

This is a personal project and is not affiliated with the challenge's organizers.
