# Foundry recipe — SGLang

End-to-end serve scripts for SAVE / LOAD of CUDA graphs through the foundry SGLang
integration.

## Which versions

These recipes use the **dependency route**: SGLang declares Foundry as an optional
dependency (`sglang[foundry]`) and switches it on with its own server arguments
`--cuda-graph-persistence {save,load}` (plus optional `--cuda-graph-persistence-config`).
The adapter is part of upstream SGLang (sgl-project/sglang#42254); no fork is needed.

| Component | Version | Notes |
|---|---|---|
| SGLang | upstream SGLang (adapter `sglang.srt.utils.foundry_adapter`) | Requires Foundry integration API **2.x** with the minor its adapter asks for (`FOUNDRY_INTEGRATION_API_MIN_MINOR`); without `--cuda-graph-persistence` every Foundry call site is a no-op. |
| Foundry | `foundry-core 0.1.0rc5` (this tree: `INTEGRATION_API_VERSION = (2, 6)`) | `pip install "sglang[foundry]"`, or `pip install -e .` from this repo. Wheels after 0.1.0rc5 require torch >= 2.14 with the wheel's CUDA major (SGLang pins torch 2.14.1 / cu130); 0.1.0rc5 and earlier wheels match one torch/CUDA pair (see the top-level README). |

All scripts share one `foundry.toml` (`workspace_root = "foundry_archive"`); its `mode`
key, if present, is ignored — the flag's mode wins. Pick a script for your model +
parallelism, run `--save`, then `--load`, then query. Integration code:
[`../../python/foundry/integration/sglang/`](../../python/foundry/integration/sglang/);
design notes: [`../../docs/sglang/`](../../docs/sglang/). Numbers under **Validation**
were measured across the plugin and dependency routes on the same integration code.

## Files in this directory

```
recipe/sglang/
├── README.md                       # this file
├── foundry.toml                    # shared config (workspace_root = "foundry_archive"; mode comes from the flag)
├── serve_qwen3-mini.sh             # Qwen3-1.7B           single GPU
├── serve_qwen3-1.7b_tp.sh          # Qwen3-1.7B           tensor parallel (symm-mem allreduce)
├── serve_qwen3-1.7b_dp.sh          # Qwen3-1.7B           data parallel
├── serve_qwen3-30ba3b_ep.sh        # Qwen3-30B-A3B (MoE)  expert parallel (DeepEP + DP-attention)
├── serve_qwen3-30ba3b_ep_tpattn.sh # Qwen3-30B-A3B (MoE)  expert parallel, TP attention (symm-mem allreduce)
├── serve_qwen3-30ba3bfp8_ep_v2.sh  # Qwen3-30B-A3B-FP8    expert parallel, DeepEP v2 (NCCL symmetric windows)
├── serve_qwen3-30ba3bfp8_ep_v2_eagle3.sh # Qwen3-30B-A3B-FP8 + EAGLE3 draft, DeepEP v2 (speculative decoding graphs)
├── serve_qwen3-235ba22b.sh         # Qwen3-235B-A22B      MoE, FP8 (default) or bf16; tpep4, tp2ep4 (4 GPUs min), epN, tp4ep8
├── serve_qwen3.5-27b.sh            # Qwen3.5-27B          dense hybrid; single, dp2-8, tp2-8
├── serve_qwen3.5-35ba3b.sh         # Qwen3.5-35B-A3B      MoE hybrid; tp2/tp4, ep2-8, tpep2/tpep4
├── serve_qwen3.5-122ba10b.sh       # Qwen3.5-122B-A10B    MoE hybrid, FP8 (default) or bf16; ep4, tpep4, tp2ep4, ep8, tp4ep8
├── serve_deepseek-v4-flash.sh      # DeepSeek-V4-Flash    sgl-project FP8 checkpoint; epN (DP attention + DeepEP)
└── serve_glm-5.3-flash.sh          # GLM-5.3-Flash (FP8)  epN (DP attention + DeepEP, DSA)
```

Every script accepts the same trailing `--save` / `--load` flag. Scripts that scale
across GPUs take the parallel-size as the first positional argument:

```bash
bash serve_qwen3-mini.sh                       [--save|--load]
bash serve_qwen3-1.7b_tp.sh        <tp_size>   [--save|--load]
bash serve_qwen3-1.7b_dp.sh        <dp_size>   [--save|--load]
bash serve_qwen3-30ba3b_ep.sh          <ep_size>   [--save|--load]
bash serve_qwen3-30ba3b_ep_tpattn.sh   <ep_size>   [--save|--load]
bash serve_qwen3-30ba3bfp8_ep_v2.sh    <ep_size>   [--save|--load]
bash serve_qwen3-30ba3bfp8_ep_v2_eagle3.sh <ep_size> [--save|--load]
bash serve_qwen3-235ba22b.sh           <cfg>       [--save|--load]     # tpep4 | tp2ep4 | epN | tp4ep8; see "Qwen3.5 and DeepSeek" below
bash serve_qwen3.5-27b.sh              <cfg>       [--save|--load]     # see "Qwen3.5 and DeepSeek" below
bash serve_qwen3.5-35ba3b.sh           <cfg>       [--save|--load]
bash serve_qwen3.5-122ba10b.sh         <cfg>       [--save|--load]
bash serve_deepseek-v4-flash.sh        <epN>       [--save|--load]     # ep4, ep8, ...: no GPU-count check in the script
bash serve_glm-5.3-flash.sh            <epN>       [--save|--load]
```

Without `--save`/`--load` a script runs plain SGLang (the baseline). `SGL_EXTRA_ARGS`
appends extra `sglang serve` flags verbatim, e.g.
`SGL_EXTRA_ARGS="--cuda-graph-backend-prefill disabled"` to give a baseline the same
prefill-graph policy as a foundry LOAD that persists no prefill graphs (the default).

The scripts use `--cuda-graph-max-bs-decode`; the pre-0.5.18 alias `--cuda-graph-max-bs` was
removed upstream, so they no longer run on the 0.0.2-era fork branch as-is.

A single SAVE pass is enough — SGLang has no startup profile-forward, so there is no
non-determinism that requires a two-pass save (unlike the vLLM recipe).

**Run every engine with the common environment of [`set_env.sh`](set_env.sh)** (the scripts
source it; `source recipe/sglang/set_env.sh` yourself when launching sglang by hand):
`TORCHDYNAMO_DISABLE=1` (with it unset, SAVE fails at the first `@torch.compile` helper inside the
capture window on torch >= 2.14), `SGLANG_JIT_DEEPGEMM_PRECOMPILE=0`, `NVSHMEM_DISABLE_NCCL=1`
(NVSHMEM's per-team NCCL communicators cost ~2.4 s in every DeepEP bootstrap, native and LOAD alike,
and the low-latency kernels never use them), `NCCL_IB_DISABLE=1` + `NVSHMEM_REMOTE_TRANSPORT=none`
(single-node recipes: no InfiniBand discovery; export your own values for multi-node), and
`PYTORCH_CUDA_ALLOC_CONF=pinned_use_cuda_host_register:True,...` (faster pinned host buffers; the
flashinfer backend pins 8 MiB per captured batch size). Each variable keeps a value you already exported.

**Warm the JIT caches once per machine and model before the first SAVE:** run the recipe
once without `--save`/`--load`, wait for `/health`, stop it.
SAVE runs no eager forward, so each shape's first forward, and with it the first load of
every JIT kernel (Triton, DeepGEMM, FlashInfer), happens inside the capture window. Plain
SGLang's pre-capture warmup forwards build every kernel with capture-mode inputs, so
afterwards the caches under `SGLANG_CACHE_DIR` hold exactly the artifacts SAVE loads. An
eager run (`--disable-cuda-graph`) is not a substitute: it builds kernels for different
inputs. Any earlier graph-mode run of the same model on the machine (a baseline, a previous
SAVE) warms the caches too; a fresh container or a restored radix host does not.

LOAD maps the packed kernel image (default; `FOUNDRY_MMAP_ARCHIVE=0` reads it eagerly) instead of reading
4.7-5.5 GB into memory first: on 8xH200 that took the binary restore from 1.67 s to 0.10 s per rank
with identical output (measured with the archive in the page cache).

Because all scripts share `foundry.toml` (single `workspace_root = "foundry_archive"`), one
archive is written per host; run a fresh `rm -rf foundry_archive` whenever you change
model or topology before SAVE.

| Mode | Script | Model | Notes |
|---|---|---|---|
| Single GPU | `serve_qwen3-mini.sh` | Qwen3-1.7B | FlashInfer backend |
| Tensor parallel | `serve_qwen3-1.7b_tp.sh` | Qwen3-1.7B | torch symm-mem allreduce (pinned by Foundry); mirrors the vLLM TP recipe |
| Data parallel | `serve_qwen3-1.7b_dp.sh` | Qwen3-1.7B | one full replica/rank |
| Expert parallel | `serve_qwen3-30ba3b_ep.sh` | Qwen3-30B-A3B | DP-attention + DeepEP; fa3 backend; `SGL_MODEL=Qwen/Qwen3-30B-A3B-FP8` for FP8 |
| Expert parallel, TP attention | `serve_qwen3-30ba3b_ep_tpattn.sh` | Qwen3-30B-A3B | symm-mem allreduce + DeepEP (vLLM-shaped EP); uses the per-phase cuda-graph flags |
| Expert parallel, DeepEP v2 | `serve_qwen3-30ba3bfp8_ep_v2.sh` | Qwen3-30B-A3B-FP8 | NCCL symmetric windows + GIN instead of NVSHMEM; needs NCCL >= 2.30.7 (see below) |
| Speculative decoding | `serve_qwen3-30ba3bfp8_ep_v2_eagle3.sh` | Qwen3-30B-A3B-FP8 + `Tengyunw/qwen3_30b_moe_eagle3` | EAGLE3 on the DeepEP v2 layout: target-verify, draft-decode and draft-extend graphs are saved and restored (decode bs 1..32 validated) |
| Large MoE | `serve_qwen3-235ba22b.sh` | Qwen3-235B-A22B-FP8 | same `<cfg>` vocabulary as the Qwen3.5 scripts; validated tpep4 / tp2ep4 on 4xH200 at 0.7, chunked prefill 2048 |

## Activation: `--cuda-graph-persistence`

Each script is a plain `sglang serve` command. `--save` / `--load` appends
`--cuda-graph-persistence save|load --cuda-graph-persistence-config <dir>/foundry.toml`;
no mode runs plain SGLang (the baseline, also the JIT warm-up before the first SAVE).
Without the scripts, the equivalent is simply:

```bash
sglang serve --model-path Qwen/Qwen3-1.7B --cuda-graph-persistence save   # first start
sglang serve --model-path Qwen/Qwen3-1.7B --cuda-graph-persistence load   # later starts
```

The config argument is optional (default archive: `$SGLANG_CACHE_DIR/foundry/archive/<key>`,
keyed by the model, dtype, quantization, MoE runner backend, parallel sizes and versions;
`key.json` lists them). If Foundry
is not installed, SGLang stops at startup with the install hint
(`pip install "sglang[foundry]"`); a wrong integration-API major does the same. To check
by hand before launching: `python -P -m foundry.integration.sglang.preflight --toml recipe/sglang/foundry.toml --save|--load`.

### What Foundry pins, and what the scripts still set

On SAVE / LOAD, Foundry's resolution hooks pin every config that selects state a restored
graph cannot replay (custom all-reduce off, torch symm-mem all-reduce on, NCCL buffer
registration / cuMem / NVLS off, DeepGEMM precompile sweep off, two-batch overlap off,
memory-saver / graph-pool variants off, `--dsv4-attn-backend` not `trtllm`), print one
`[Foundry] pin:` line per value. A contrary explicit value, or a feature Foundry has no logic for
(speculative decoding other than EAGLE / EAGLE3 / NEXTN / DFLASH / NGRAM / DSPARK, LoRA, PD multiplexing, elastic-EP recapture, non-full
graph backends, a MoE dispatcher without `prebuild()`), is not an error: the server logs
`[Foundry] unsupported at <step>: <reason>; cuda-graph persistence disabled, continuing natively` and
captures its graphs natively (a SAVE that fell back marks its archive invalid). Full table:
[`docs/sglang/overview.md`](../../docs/sglang/overview.md#what-foundry-pins-and-why).
The scripts pass the collective flags (`--disable-custom-all-reduce --enable-torch-symm-mem`)
and source `set_env.sh` in every mode, so baseline, SAVE and LOAD capture the same
graph set; everything else they set is model/topology, not Foundry policy:

- the decode graph set (`--cuda-graph-max-bs-decode`, `--cuda-graph-bs-decode`,
  `--disable-cuda-graph-padding`, prefill graphs disabled where validated);
- DeepEP flags and dispatch caps on the EP rows, identical on SAVE and LOAD;
- the Mamba/GDN state-pool cap on the hybrid rows (`--max-mamba-cache-size`);
- identical flags and environment on SAVE and LOAD.

### Verify Foundry is active

The launcher prints `[Foundry] cuda graph persistence active: pid=<pid> mode=<save|load> config=<toml>`
and every scheduler logs `[Foundry] SGLang graph persistence active: mode=<save|load> workspace=<dir>`;
LOAD also logs `[Foundry] Loaded <N> SGLang <kind> graphs in <t>s` per graph set and rank, and every
scheduler ends its init with `[Foundry] init summary: cuda-graph persistence <mode>, <N> graphs saved|restored`
(or `... disabled at <step> (<reason>); graphs captured natively` after a fallback). No activation line
means the flag was not passed (SGLang ran natively).

## Installation

The recipes assume SGLang (with the Foundry adapter) and Foundry
are **pip-installed** in the same venv (editable is fine). Foundry is an optional SGLang
dependency — `pip install "sglang[foundry]"` pulls the matching `foundry-core` wheel;
the scripts set no `LD_PRELOAD` themselves (Foundry sets it around each scheduler spawn
and auto-detects `libcuda_hook.so` from its install). Use a dedicated env, kept separate
from the vLLM env so kernel pins don't clash:

```bash
python3.12 -m venv venv && source venv/bin/activate
# SGLang pulls the kernel stack as wheels (sglang-kernel, sgl-deep-ep, sgl-deep-gemm);
# the [foundry] extra adds foundry-core.
pip install "sglang[foundry]"
# ...or Foundry from this repo instead of the wheel:
# pip install "cmake>=4.0" ninja wheel pytest
# pushd foundry && pip install -e . --no-build-isolation && popd
```

Wheels after 0.1.0rc5 require `torch>=2.14` and load on any later torch of their CUDA major. For
another CUDA major, add its index, e.g. `--extra-index-url https://foundry-org.github.io/foundry/whl/cu128/`.

Foundry uses Boost header-only, so neither install needs a Boost runtime library or an
`LD_LIBRARY_PATH` entry. `foundry.ops` refuses to import under a torch older than 2.14 or
with another CUDA major than the one it was built with.

## Run (single GPU / DP)

```bash
# single GPU
rm -rf foundry_archive
bash serve_qwen3-mini.sh --save     # wait for "Application startup complete", then SIGTERM
bash serve_qwen3-mini.sh --load     # leave running

# query (separate shell)
curl -s http://0.0.0.0:12000/v1/completions -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen3-1.7B","prompt":"The capital of France is","max_tokens":12,"temperature":0}'

# data parallel (pick GPUs with CUDA_VISIBLE_DEVICES)
rm -rf foundry_archive
CUDA_VISIBLE_DEVICES=0,1 bash serve_qwen3-1.7b_dp.sh 2 --save
CUDA_VISIBLE_DEVICES=0,1 bash serve_qwen3-1.7b_dp.sh 2 --load

# tensor parallel (symm-mem allreduce inside the decode graphs)
rm -rf foundry_archive
CUDA_VISIBLE_DEVICES=0,1 bash serve_qwen3-1.7b_tp.sh 2 --save
CUDA_VISIBLE_DEVICES=0,1 bash serve_qwen3-1.7b_tp.sh 2 --load
```

TP notes: custom all-reduce (IPC-buffer registration per graph) and in-graph
pynccl are both replay paths foundry does not support; Foundry pins
custom all-reduce off and torch symm-mem on (the scripts pass both in every mode), so every decode-graph allreduce is a
`symm_mem.two_shot_all_reduce_` (TP=2 on Hopper) on the persistent symmetric
buffer foundry places deterministically. On hosts without usable multicast (no
IMEX channels), upstream sglang disables the communicator and silently falls
back to in-graph NCCL, which breaks LOAD; the optional fork branch
`symm-mem-no-multicast-fallback` (`50b4f5302d`) keeps it enabled on the
two-shot path. If a load aborts with `TorchSymmMemCommunicator ...
communicator is not available` in the log, the allreduce fell back to NCCL and
the archive is not replayable.

## Run (expert parallel / DeepEP)

The EP kernel stack is entirely wheel-provided by the sglang
install above (`sgl-deep-ep`, `sgl-deep-gemm`; fa3 inside `sglang-kernel`) — there is
nothing to build. Two things still matter:

- **NVSHMEM** — already in the env. cu13 `torch` pulls the `nvidia-nvshmem-cuXX`
  wheel as a dependency (`libnvshmem_host.so.3` under `site-packages/nvidia/nvshmem/lib/`).
  Foundry auto-detects it from the wheel (just like `libcuda_hook.so`) and
  `api.configure_subprocess` preloads it into each worker at spawn — no manual path, no TOML field.
- **NVSHMEM host/device versions must match.** The `sgl-deep-ep` wheel statically
  embeds its NVSHMEM *device* library; the preloaded *host* library must be the same
  version. The auto-detected `nvidia-nvshmem` wheel satisfies this. Overriding
  `nvshmem_host_path` in `foundry.toml` with a lib from another NVSHMEM build (e.g. an
  old vLLM ep_kernels workspace) aborts every rank at DeepEP init with
  `NVSHMEM device library version does not match with NVSHMEM host library version`.

(`foundry-0.0.2` branch only: DeepEP @ `9af0e0d`, `sgl-deep-gemm >= 0.1.2` and
`flash-attn-3` were hand-built — see that branch's README.)

```bash
rm -rf foundry_archive
CUDA_VISIBLE_DEVICES=0,1 bash serve_qwen3-30ba3b_ep.sh 2 --save
CUDA_VISIBLE_DEVICES=0,1 bash serve_qwen3-30ba3b_ep.sh 2 --load
curl -s http://0.0.0.0:12000/v1/completions -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen3-30B-A3B","prompt":"The capital of France is","max_tokens":12,"temperature":0}'
```

**EP with TP attention (symm-mem allreduce)** — `serve_qwen3-30ba3b_ep_tpattn.sh`.
The default EP recipe uses DP-attention, which needs no allreduce in the decode
graphs. This variant mirrors the vLLM EP topology instead: TP attention with its
allreduce routed through torch symm-mem (`--enable-torch-symm-mem`, custom AR
off, both pinned by Foundry) plus `--cuda-graph-backend-prefill disabled` — the prefill-graph disable
matters even for baseline runs of this topology, because without DP-attention
every rank dispatches the full prefill chunk and prefill-graph capture trips
DeepEP's `num_max_dispatch_tokens_per_rank` assert.

The EP script sets `--attn-dp-size <ep_size> --moe-a2a-backend deepep --deepep-mode low_latency
--moe-runner-backend deep_gemm --attention-backend fa3` and
`SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=256`; the script also passes `--enable-torch-symm-mem
--disable-custom-all-reduce` in every mode. `--enable-torch-symm-mem` routes the DP-attention gather
all-reduce through torch symmetric memory, the same path the TP recipes use; without it sglang uses pynccl for
that all-reduce (NCCL LL kernels do replay from restored graphs; the flag keeps the collective path uniform).
Communication state that sglang used to build lazily on the first eager forward (the DeepEP buffer, the logits
all-gather's symmetric-memory state) is built by sglang's own warmup before capture, at the same point on SAVE and
LOAD; Foundry only checks that it exists (`check_capture_state_prebuilt`); see `docs/sglang/hooks.md`.

## Qwen3.5 and DeepSeek

In `serve_qwen3.5-*.sh`, `serve_qwen3-235ba22b.sh` and `serve_deepseek-v4-flash.sh` the first
argument names the parallel topology with the vocabulary of the cold-start matrix that validated them
(`experimental/matrix3`): `single`, `dpN`, `tpN` (torch symm-mem allreduce), `epN` (DP attention + DeepEP
low-latency + DeepGEMM, capture bs per rank), `tpepN` (TP attention + EP; capture bs = N·k), and `tp2ep4` /
`tp2ep8` / `tp4ep8` (attention TP inside DP-attention groups + EP over all ranks; capture bs = a·k). All of them
capture every decode graph for bs 1..`MAXBS` (256) with `--disable-cuda-graph-padding` and prefill graphs
disabled, so a baseline run of the same script restores nothing but captures the identical graph set.
`--mem-fraction-static` defaults to the validated value per topology (`MEMFRAC` overrides it); the scripts set the
Mamba/GDN state-pool cap and the DeepEP token/QP limits themselves.

```bash
rm -rf foundry_archive
CUDA_VISIBLE_DEVICES=0,1,2,3 bash serve_qwen3.5-35ba3b.sh ep4 --save     # wait for /health, then SIGTERM
CUDA_VISIBLE_DEVICES=0,1,2,3 bash serve_qwen3.5-35ba3b.sh ep4 --load

rm -rf foundry_archive
bash serve_qwen3.5-122ba10b.sh tp4ep8 --save                             # 8 GPUs, FP8 checkpoint
bash serve_qwen3.5-122ba10b.sh tp4ep8 --load

rm -rf foundry_archive
bash serve_deepseek-v4-flash.sh ep4 --save                               # 4 GPUs (ep8 on 8); sgl-project/DeepSeek-V4-Flash-FP8
bash serve_deepseek-v4-flash.sh ep4 --load
bash serve_glm-5.3-flash.sh ep4 --save                                    # 4 GPUs (ep8 on 8); zai-org/GLM-5.3-Flash
bash serve_glm-5.3-flash.sh ep4 --load
```

Measured on 8×H100 (2026-09-16/17, fork `6272eb04c5`, foundry `coldstart` `f0700cf`; time to `/health` from
process start, log-based; TPOT at bs 1/8/32/128 within run-to-run noise and greedy output identical to the natively
captured engine in every row):

| Script, `<cfg>` | mem fraction | graphs/rank | Capture → restore | To `/health`: native graphs / LOAD |
|---|---:|---:|---:|---:|
| `serve_qwen3.5-27b.sh single` | 0.8 | 37 | 5.8 s → 0.31 s | 36.3 s / 33.7 s |
| `serve_qwen3.5-27b.sh tp4` | 0.8 | 256 | 37.9 s → 1.8 s | 69.2 s / 35.3 s |
| `serve_qwen3.5-27b.sh dp4` | 0.8 | 37 | 5.9 s → 0.27 s | 46.1 s / 43.2 s |
| `serve_qwen3.5-35ba3b.sh tp4` | 0.8 | 256 | 43.0 s → 2.1 s | 74.5 s / 35.8 s |
| `serve_qwen3.5-35ba3b.sh ep4` | 0.8 | 256 | 47.4 s → 4.1 s | 85.4 s / 49.7 s |
| `serve_qwen3.5-35ba3b.sh ep8` | 0.6 | 256 | 52.3 s → 4.2 s | 92.2 s / 58.4 s |
| `serve_qwen3.5-35ba3b.sh tpep4` | 0.8 | 256 (bs 4·k) | 54.4 s → 7.2 s | 85.1 s / 42.0 s |
| `serve_qwen3.5-122ba10b.sh ep4` (FP8) | 0.6 | 64 | 21.3 s → 1.1 s | 65.1 s / 50.6 s |
| `serve_qwen3.5-122ba10b.sh tpep4` (FP8) | 0.6 | 64 | 23.0 s → 1.3 s | 60.1 s / 43.2 s |
| `serve_qwen3.5-122ba10b.sh tp4ep8` (FP8) | 0.65 | 16 | 10.1 s → 0.6 s | 54.6 s / 54.3 s |
| `serve_qwen3.5-122ba10b.sh ep8` (bf16) | 0.6 | 32 | 11.7 s → 1.0 s | 56.0 s / 52.8 s |
| `serve_deepseek-v4-flash.sh ep8` | 0.7 | 256 | 106.9 s → 5.7 s | 154.5 s / 60.8 s |

The 122B rows restore fewer graphs than `MAXBS` because sglang caps the running requests per DP worker at the
GDN state-cache size (`--max-mamba-cache-size` divided by the state slots per request and by `dp`) and keeps only
the capture batch sizes below that cap: cache 256 on 4 DP workers gives 64 graphs, cache 64 on 8 gives 8, and the
attention-TP rows keep the multiples of the attention TP below the cap. The cap is deliberate on this model (see
the notes) and doubles as the graph-memory budget of the 8-rank rows.

Model notes:

- **Qwen3.5 hybrids (gated DeltaNet + attention).** The GDN state pool is a runtime-context override made inside
  sglang's memory-pool resolver; SAVE records it and LOAD replays it, so the pool has the same size on both sides.
  On the 122B model the pool must be capped (`--max-mamba-cache-size`, set by the script): sized from free memory
  it crowds out the graphs on 8 ranks and fails to size at all on 4 ranks at 0.6. The cap also bounds the
  concurrent requests per DP worker, and with them the decode graphs sglang captures (table above); raise it
  together with `--mem-fraction-static` headroom if more concurrency is needed. Pure TP of the FP8 MoE
  checkpoints (`tp4`, `tp8`) is rejected by sglang's block-quant sharding check; use the bf16 checkpoint or an EP
  topology.
- **TP attention rows (`tpepN`, `tpAepN`).** The capture list is multiples of the attention TP, so bs below it
  runs eagerly on the native and the restored engine alike (bs 1 TPOT ~60-100 ms in the table's source data).
  They also need less `--mem-fraction-static` than the DP-attention rows: TP attention adds symmetric-memory
  buffers and the graphs carry a·256 tokens per rank.
- **DeepSeek-V4-Flash.** On Hopper the stock checkpoint's FP4 experts are served TP-only by sglang; the all-FP8
  conversion `sgl-project/DeepSeek-V4-Flash-FP8` is the one that runs DP attention + DeepEP, and it is what the
  script uses. sglang's `dsv4` attention backend has a KV page of 256, and the DP-attention prefill chunk is divided
  by `dp`, hence `--chunked-prefill-size 2048`. The script takes any `<epN>` (validated ep4 on 4xH200, ep8 on
  8xH200) and passes it through; if a layout does not fit, sglang reports it. DeepSeek-V4.1-Flash is not in the fork's sglang
  tree. The script exports `SGLANG_DSV4_FP4_EXPERTS=0`: sglang assumes FP4 experts for DeepSeek-V4 unless it can
  probe a safetensors shard header, and without that probe (dummy weights) it builds FP4 experts that Hopper
  DeepGEMM rejects (`kPackedFP4 and (arch_major == 10 or 12)`). Validated on 8xH200 with dummy weights: SAVE 222 s,
  LOAD 72 s, 256 graphs restored in 7.0 s, identical output.
- **8-rank memory headroom.** LOAD keeps the recorded kernel images resident and maps the graph range in one step,
  so it needs a few GB more than SAVE; a LOAD that cannot map the range now fails at startup with the missing and
  free MB instead of hanging at the first request. Lower the fraction for SAVE and LOAD alike.
- **No eager warmup on SAVE.** SAVE runs only the one-time initialization that stream capture rejects
  (DeepGEMM's runtime init), with the allocation region suspended; the model's compiles and
  JIT loads happen inside the captured forward and are recorded. SAVE and LOAD therefore reach the graph range at
  the same cursor. Validated on 8xH200 (Qwen3-30B-A3B EP2: identical output).

## Validation

**Plugin route on upstream main, 4xH200, 2026-09-29** (sglang `fa090f7755`, foundry `sglang-registry` `d01dac4` /
`64b23ac`, venv, real Qwen3-30B-A3B-FP8 weights, `experimental/matrix3/coldstart.sh` with the env var instead of the
flag, not these scripts): EP4 (DP attention + DeepEP) and TP2, 128 decode graphs each, SAVE/LOAD offsets equal on
every rank, 0 `[HOOK] ERROR`, the activation line from the launcher and every scheduler, greedy output of 20 prompts
identical to the native graph engine. LOAD to `/health` 52.6 s (EP4) and 37.8 s (TP2), against 53.1 s and 38.7 s
on the fork with the in-tree flag; TPOT unchanged. Every table below was measured on the fork with the in-tree
flag.

**8xH200, 2026-09-23** (foundry `coldstart`, sglang fork `foundry` at `03ea13a545`, driver 595, dummy weights,
every decode batch size captured without padding, `experimental/matrix3/coldstart.sh`): the 100B+ recipes serve
and restore with greedy output identical across eager / native graph / LOAD. Time to `/health` eager / native
graph / LOAD and LOAD TPOT vs native at bs 1 / 8 / 32 / 128:

| Model, topology | graphs/rank | eager / graph / LOAD to `/health` | restore | TPOT LOAD vs native |
|---|---:|---|---:|---|
| Qwen3.5-122B-A10B-FP8, EP8 | 256 | 63 / 189 / 67 s | 4.9 s | +3.6 / +3.9 / -0.7 / -0.9 % |
| Qwen3.5-397B-A17B-FP8, EP8 | 128 | 58 / 136 / 66 s | 2.9 s | +0.8 / +3.5 / +0.2 / +0.1 % |
| GLM-5.3-Flash, EP8 | 256 | 120 / 324 / 128 s | 10.1 s | +1.6 / -1.1 / +10.2 / +9.7 % (single run) |
| Qwen3.5-122B-A10B-FP8, attn-TP4 + EP8 | 64 | 67 / 90 / 75 s | 2.0 s | eager bs1 / -0.6 / +4.7 / +2.6 % |
| Qwen3.5-122B-A10B bf16, EP8 | 256 | 65 / 141 / 71 s | 5.8 s | +2.5 / -0.1 / +20 (single run) / +4.0 % |
| DeepSeek-V4-Flash-FP8, EP8 | 256 | 99 (cold caches: 360 graph) / - / 72 s | 7.0 s | +0.6 / +1.0 / -10 / -6 % (single run) |
| Inkling-Small bf16, TP8+EP8 (state pool pinned) | 64 | 48 / 71 / 57 s | 1.9 s | -0.6 (bs 1 eager) / 0.0 / +1.7 / +12 % (single run) |
| Inkling-Small bf16, EP8 (DP attention; fork fixes 04b357d7f7..62854bec83) | 64 | - / 76 / 69 s | 2.8 s | -0.5 / -0.3 / +1.4 / -40 % (single run, bs 128 wave includes prefills) |

Also validated there (SAVE + LOAD, identical parity): Qwen3.5-122B attn-TP2+EP4 (FP8 and bf16), Qwen3.5-397B-FP8
attn-TP4+EP8, gpt-oss-120b EP4 / attn-TP4+EP4 / EP8, Qwen3.5-35B-A3B EP8 and attn-TP2+EP4, GLM-4.7-Flash EP8,
Qwen3-Next-80B EP8, Qwen3-30B-A3B (bf16, FP8) EP2 / TP2 / attn-TP2+EP2, Qwen3-1.7B single / DP2 / TP2. Not
servable in plain sglang on that host: DeepSeek-V4-Flash-FP8 (DeepGEMM has no ue8m0 layout on SM90),
Inkling-Small needs the fork's five DP-attention fixes (04b357d7f7..62854bec83), a911f6b66b for every TP-attention
topology (78112c5026 passed `reduce=` to the dense MLP layers, which failed at capture), and a pinned state pool
(report findings 14, 17 and 18). DeepSeek-V4-Flash-FP8 needs
`SGLANG_DSV4_FP4_EXPERTS=0` without a probe-able checkpoint (the script sets it). Hybrid (GDN/KDA/sconv) models: always set
`--max-mamba-cache-size` explicitly (at least `dp_size * cuda-graph-max-bs-decode` slots per request-slot): sglang
otherwise sizes the pool from free memory, silently caps the graph set, and the cap differs between the native
engine, SAVE and LOAD by a few requests, which breaks the capture of the largest shape.

**4xH200, 2026-09-24, reduced-layer validation** (foundry `coldstart` @ b4a1f7f, sglang fork `foundry` @ a911f6b66b,
driver 595, dummy weights, `--max-mamba-cache-size 4096`, 3 bench runs). Inkling-Small does not fit 4 ranks in bf16,
so these rows serve a 21-of-42-layer copy of its config (`experimental/matrix3/make_inkling_reduced.py`: same
per-layer architecture and local/global pattern). They validate restore and parity, not serving performance.
TPOT LOAD vs native at global concurrency 1 / 8 / 32 / 128 / 256 / 512:

| Model, topology | graphs/rank | eager / graph / LOAD to `/health` | restore | TPOT LOAD vs native |
|---|---:|---|---:|---|
| Inkling-Small-21L dummy (reduced-layer), EP4 (DP attention dp4) | 128 (1..128) | 48 / 96 / 56 s | 2.0 s | +0.2 / 0.0 / -0.8 / +0.2 / 0.0 / +1.3 % |
| Inkling-Small-21L dummy (reduced-layer), TP4 attention + EP4 | 128 (4..512 step 4) | 39 / 61 / 46 s | 1.6 s | eager C=1 / +1.3 / +0.7 / +0.6 / +2.7 / +2.6 % |

Per rank, sglang's capture-window `mem usage` is 13.6-15.1 GB (EP4) / 16.8-18.2 GB (TP4+EP4) under Foundry against
2.1 / 5.4 GB natively. The graphs themselves are 266 / 256 MiB. The rest is Foundry's pre-capture bootstraps, mainly
a 10.7 GiB DeepEP/NVSHMEM buffer that Inkling's TP-style MoE never uses (report finding 19). Foundry bootstraps every
runtime the flags declare, so do not declare backends the model does not use: serve Inkling with
`--moe-a2a-backend none` on SAVE and LOAD, as the Kimi / gpt-oss rows do. The KV pool is unaffected; post-capture
headroom is. That rerun has not been verified yet.

**8xH200, venv mode (no container), 2026-09-25** (foundry `coldstart` 220896e, sglang fork `foundry-prefill`
4f018fd052, driver 595 with the CUDA 13.3 forward-compat libcuda, environment from `experimental/host_setup_venv.sh`,
dummy weights, dense decode graph sets, `experimental/matrix3/coldstart.sh`, single bench run). Every row: `DONE
failed=[]`, greedy output identical between native graph and LOAD, 0 `[HOOK]` errors. Time to `/health` native graph
/ SAVE / LOAD, and LOAD TPOT vs native at global bs 1 / 8 / 32 / 128 (Inkling also 256 / 512):

| Model, topology | graphs/rank | graph / SAVE / LOAD to `/health` | restore | parity | TPOT LOAD vs native |
|---|---:|---|---:|---|---|
| Qwen3.5-122B-A10B-FP8, EP8 | 128 | 115 / 206 / 61 s | 2.05 s | OK | +1.0 / +0.7 / 0.0 / -2.8 % |
| Qwen3.5-122B-A10B-FP8, attn-TP2 + EP8 | 128 (2..256 step 2 per DP group) | 113 / 185 / 65 s | 4.27 s | OK | eager bs1 / -2.2 / -1.6 / -1.2 % |
| Qwen3.5-397B-A17B-FP8, EP8 | 128 | 132 / 177 / 64 s | 2.31 s | OK | +3.4 / +0.3 / +1.5 / -1.4 % |
| DeepSeek-V4-Flash-FP8, EP8 | 128 | 120 / 157 / 57 s | 2.77 s | OK | -1.0 / +0.4 / +4.8 / +0.7 % |
| GLM-5.3-Flash, EP8 | 128 | 168 / 303 / 112 s | 4.00 s | OK | -0.3 / -0.5 / +18 / +9.9 % (single run) |
| Inkling-Small bf16, TP8+EP8 (`--moe-a2a-backend none`) | 64 (8..512 step 8) | 65 / 109 / 51 s | 1.99 s | OK | eager bs1 / -0.6 / -0.8 / +3.5 / +2.1 / -3.2 % |
| Inkling-Small bf16, EP8 DP attention (a2a none) | 102 (pool cap) | 88 / 149 / 62 s | 3.60 s | OK | -0.4 / -0.5 / -0.3 / +8.4 / +0.1 / +0.2 % |
| Inkling-Small bf16, attn-TP4 + EP8 (a2a none, `--max-mamba-cache-size 5120`) | 128 (4..512 step 4 per DP group) | 105 / 141 / 64 s | 5.18 s | OK | eager bs1 / -1.4 / -0.4 / +2.9 / -0.2 / +11.8 % |
| Qwen3.5-27B, TP2 | 128 | 61 / 117 / 39 s | 1.03 s | OK | +0.3 / +0.2 / +0.5 / +0.1 % |
| Qwen3.5-27B, TP4 | 128 | 61 / 120 / 40 s | 1.03 s | OK | +0.5 / 0.0 / 0.0 / +0.6 % |
| Qwen3.5-122B-A10B-FP8, EP4 (4xH200, foundry d81543b, 2026-09-25) | 128 | 94 / 110 / 49 s | 1.70 s | OK | +2.8 / +0.1 / -1.4 / +7.2 % |
| Qwen3-30B-A3B, EP4 (4xH200, foundry d81543b, 2026-09-25) | 128 | 68 / 75 / 51 s | 1.49 s | OK | 0.0 / +0.3 / -7.6 / +3.7 % |

The SAVE column of every row above except the two `d81543b` rows predates foundry `d81543b`, which fixed the SAVE hook
over-reading every recorded fatbin to the end of its library's `.nv_fatbin` section (~30 s of dist init and GBs of
packed image per rank; the same holds for the SAVE numbers of the other tables here). After the fix the packed image
is 35 / 29 MB per rank (was 4-5 GB) and SAVE is 7-17 s behind the native graph engine at 128 graphs (serialization and
the manifest scale with the graph count). LOAD and TPOT are unaffected; archives saved before the fix still load.

Prefill graphs (`--cuda-graph-backend-prefill full`, buckets 64 / 128 / 256 / 512, 1024-token prompts at C = 8 / 32 /
128):

| Model, topology | graphs | native decode-only / native prefill / SAVE / LOAD to `/health` | restore prefill + decode | input tok/s, eager prefill -> LOAD | TTFT, eager prefill -> LOAD |
|---|---|---|---|---|---|
| Qwen3-235B-A22B-FP8, attn-TP4 + EP8 | 4 + 128 | 127 / 128 / 186 / 59 s | 0.91 + 4.64 s | 1.3k -> 5.0-6.3k (3.6-4.8x native) | 5.7-6.2x lower |
| Qwen3-30B-A3B, EP4 DP attention (4 GPUs) | 4 + 128 | 70 / 69 / 145 / 51 s | 0.77 + 1.39 s | 3.4-3.9k -> 8.3-15.6k | 2.8-4.7x lower |
| Qwen3-30B-A3B, TP4 + EP4 (4 GPUs) | 4 + 128 | 67 / 64 / 127 / 37 s | 0.80 + 1.83 s | 3.2k -> 10.1-11.5k | 3.1-4.1x lower |

LOAD matches the native prefill-graph engine: input throughput -5..+6%, TTFT -10..+9% (single runs). Under attention-TP4 x DP2 the per-group chunk is
128 tokens, so only the 64 and 128 buckets replay.

**Bare-host requirements.** A venv run on a host whose InfiniBand verbs devices exist but cannot be opened
(`/dev/infiniband/uverbs*` present, `open()` = `EPERM`) needs, before its numbers match the container's:
(1) `NCCL_IB_DISABLE=1` (plus `NVSHMEM_REMOTE_TRANSPORT=none`), or every engine spends ~40 s in NCCL's HCA probe
during `Init torch distributed`; (2) the `no_cdev_wait` `LD_PRELOAD` shim, or every DeepEP low-latency engine spends
~40 s once in NVSHMEM's IBGDA probe (native: the first captured shape; SAVE/LOAD: the pre-capture DeepEP bootstrap).
For SAVE and LOAD set `verbs_udev_wait_shim_path` in the graph-extension TOML; export it in the shell for native
engines as well so both sides are comparable; (3) memlock unlimited (checked by the probe; it was on that host) and a
pid limit well above the ~2800 tasks of an 8-rank engine. Details: `docs/bare-host-verbs-udev-wait.md`. With (1) and
(2), native capture and restore per graph match the container (397B EP8: 73.9 vs 75 s capture, 2.3 vs 2.9 s restore).

**8xH100, 2026-09-05.** Every recipe in this directory was run as shipped (8×H100 host, 2 GPUs
per multi-GPU run, foundry v0.0.3, sglang fork branch `foundry` at `f1d688e52`, CUDA 13.3
compat library, NCCL 2.30.7)
through `experimental/recipe_validate.sh`: SAVE, then plain SGLang twice (the noise
control; `SGL_EXTRA_ARGS="--cuda-graph-backend-prefill disabled"` so it skips prefill
graphs like a LOAD), then LOAD. Per engine: seconds to `/health`, sglang's own
`cuda_graph decode` timing (capture on SAVE / baseline, restore on LOAD), a TPOT sweep
(`experimental/bench_sglang.sh`, 3 runs, 64 output tokens) and 32 fixed greedy prompts
at concurrency 1 / 8 / 32 compared word-for-word.

| Recipe | Model | Graphs | Capture → restore | To `/health`: SGLang / LOAD | TPOT p50 LOAD vs SGLang (bs 1 / 8 / 32 / 128) |
|---|---|---:|---:|---:|---|
| `serve_qwen3-mini.sh` | Qwen3-1.7B | 52 | 3.3 s → 0.43 s | 27.1 s / 25.1 s | -1.0 / -0.5 / -0.3 / -1.8 % |
| `serve_qwen3-1.7b_dp.sh 2` | Qwen3-1.7B | 52 | 3.2 s → 0.36 s | 33.1 s / 33.1 s | -1.5 / +0.3 / -0.6 / +1.4 % |
| `serve_qwen3-1.7b_tp.sh 2` | Qwen3-1.7B | 20 | 2.5 s → 0.29 s | 27.1 s / 27.1 s | -1.3 / -1.2 / +0.5 / +0.4 % |
| `serve_qwen3-30ba3b_ep.sh 2` | Qwen3-30B-A3B | 20 | 6.0 s → 0.62 s | 43.1 s / 43.1 s | +0.5 / +0.0 / +0.4 / +0.3 % |
| `serve_qwen3-30ba3bfp8_ep_v2.sh 2` | Qwen3-30B-A3B-FP8 | 20 | 7.0 s → 0.42 s | 43.1 s / 41.2 s | +0.7 / +0.7 / +0.5 / -0.5 % |

Greedy completions: identical to plain SGLang for every recipe at concurrency 1 and,
except one prompt each on dp/tp at concurrency 32 and the MoE recipes at 8/32, at
higher concurrency too; in those cells the two plain-SGLang runs disagree with each
other by the same amount (batch composition changes accumulation order), so the
restored graphs sit inside SGLang's own run-to-run noise.

That table was measured with the earlier padded graph sets (20–52 decode graphs), where capture is only a few
seconds, so time-to-health is dominated by weight loading and the differences above
are small. Every script except `serve_qwen3-mini.sh` now captures all 256 decode graphs per rank by default
(`--cuda-graph-max-bs-decode 256 --disable-cuda-graph-padding`, `MAXBS` overrides; GLM-5.3-Flash 128, 122B FP8 ep8 64; on
the TP-attention EP rows the sizes are multiples of the attention TP size), where restore saves 25–50 s per engine
start (see the top-level README's Performance table).

## Prefill CUDA graphs

The scripts run SAVE / LOAD with prefill graphs disabled. To persist them, pass the backend and the same bucket
list on **both SAVE and LOAD** (and on the plain baseline):

```bash
# breakable prefill graphs (SGLang's CUDA default backend): attention runs eagerly between graph segments
SGL_EXTRA_ARGS="--cuda-graph-backend-prefill breakable --cuda-graph-bs-prefill 64 128 256 512 1024" \
    bash serve_qwen3.5-35ba3b.sh tp2 --save
# full prefill graphs
SGL_EXTRA_ARGS="--cuda-graph-backend-prefill full --attention-backend flashinfer --cuda-graph-bs-prefill 64 128 256 512 1024" \
    bash serve_qwen3-mini.sh --save
```

Where a script sets `--cuda-graph-backend-prefill disabled` itself, `SGL_EXTRA_ARGS` comes after it and wins.

- `breakable` needs Foundry integration API 2.6 and an SGLang whose breakable backend hands its capture to Foundry
  (sgl-project/sglang#54256); with another SGLang the request falls back to native capture with a
  `[Foundry] unsupported at server args` line. A breakable graph is archived as its graph segments plus the list of
  eager breaks between them; LOAD restores the segments and runs no forward.
- `full` graphs go through the same capture hook as decode graphs. Plain SGLang cannot capture full prefill graphs
  for every model: the Qwen3.5 hybrids and DeepSeek-V4-Flash fail natively; use `breakable` for those.
- A LOAD of an archive saved with another prefill backend or bucket list is refused: re-SAVE with the flags LOAD uses.
- Graph dedup (`SGLANG_ENABLE_CUDA_GRAPH_DEDUP`) is not supported together with persisted breakable graphs; keep it
  at `0`.

Validated with breakable prefill graphs on 2x H100 / 2x H200 (real weights; identical SAVE / LOAD allocation offsets,
outputs equal native): Qwen3-1.7B with the fa3, fa4, trtllm_mha and flashinfer attention backends; Qwen3-30B-A3B-FP8
TP2 and attention-DP 2 + EP2 + DeepEP; Qwen3.5-35B-A3B TP2, TP2 + EP2, and TP2 with MTP speculative decoding.

Under DP attention the per-rank prefill chunk is `chunked_prefill_size / dp`, and only buckets up to it replay.
Larger buckets are captured and restored but never used, so end the bucket list there. Under TP attention every
bucket up to the chunk replays.

## Unified memory

`--enable-unified-memory` (one KV arena shared by the attention and linear-attention pools) works with SAVE / LOAD
on an SGLang that carries sgl-project/sglang#54257; other SGLang versions reject the flag under
`--cuda-graph-persistence` and fall back natively. Pass it on the baseline, SAVE and LOAD alike:

```bash
SGL_EXTRA_ARGS="--enable-unified-memory" bash serve_qwen3.5-35ba3b.sh tp2            # baseline
SGL_EXTRA_ARGS="--enable-unified-memory" bash serve_qwen3.5-35ba3b.sh tp2 --save
SGL_EXTRA_ARGS="--enable-unified-memory" bash serve_qwen3.5-35ba3b.sh tp2 --load
```

- SAVE records the budget the arena was sized from; LOAD rebuilds the same plan from that record instead of
  measuring free memory again, so the arena has the same size and position on both sides. Check it in the logs:
  `KVArena allocated: total_bytes=...` must be equal on SAVE and LOAD.
- The arena under SAVE / LOAD is slightly smaller than in the baseline (0.2 to 0.5 GB per rank on H100 / H200): the
  budget comes from the memory that is free after the weights are loaded, and the flags Foundry pins leave a little
  less of it.

Validated (identical SAVE / LOAD allocation offsets and arena size, outputs equal the baseline): Qwen3.5-35B-A3B TP2
with the commands above (2x H100), Qwen3.5-2B TP1 / TP2, and Qwen3.5-35B-A3B attention-DP 2 + EP2 with MTP and
breakable prefill graphs (2x H200).

## DeepEP v2 (NCCL)

`serve_qwen3-30ba3bfp8_ep_v2.sh <ep_size> [--save|--load]` runs the MoE
all-to-all over DeepEP v2 (`--moe-a2a-backend deepep_v2`), i.e. NCCL
symmetric-memory windows and NCCL GIN (GDAKI/DOCA) rather than NVSHMEM.
Prototype status: validated on H100 EP=2/EP=4 with all 256 decode graphs.
v2 needs NCCL GIN, i.e.
an RDMA-capable NIC visible to the process: on a host whose verbs devices are
blocked, `ElasticBuffer.__init__` asserts `NCCL GIN is unavailable` at the
first MoE dispatch in plain SGLang, before any Foundry code runs (4xH200 bare
host, 2026-09-30).

Extra requirements:

```bash
# sgl-deep-ep's ElasticBuffer is compiled against NCCL 2.30.7 (torch pins 2.29.7)
pip install --no-deps nvidia-nccl-cu13==2.30.7
# 2.30.7 is a cuda13.3 build: on a 580.x (CUDA 13.0) host driver add the
# forward-compat library and put it first on LD_LIBRARY_PATH
apt-get install cuda-compat-13-3 && export LD_LIBRARY_PATH=/usr/local/cuda-13.3/compat:$LD_LIBRARY_PATH
```

Any later `pip install -e` of foundry re-resolves torch's NCCL pin; use
`--no-deps` or re-pin 2.30.7 afterwards.

What foundry does for v2 (all automatic): creates the `ElasticBuffer` at the
same pre-capture point on SAVE and LOAD (sglang's warmup prebuild),
reports success for `cuPointerSetAttribute(SYNC_MEMOPS)` on region memory
(DOCA requires it), and pins `NCCL_GRAPH_REGISTER=0`/`NCCL_LOCAL_REGISTER=0`
so no collective in a captured graph depends on registration state that a
restored graph cannot replay. `NCCL_CUMEM_ENABLE`, which Foundry pins to 0
for every other all-to-all backend, is left to sglang (1) with v2: do not
force it to 0.

## Archive layout

```
foundry_archive/
├── warmup_state.json              # KV-block sizing + MemoryPoolConfig (rank 0's copy)
└── rank_<N>/
    ├── graph_*.json + .cugraph    # one pair per captured graph
    ├── warmup_state.json          # per-rank copy (wins on LOAD)
    ├── graph_manifest.json        # topology groups + template assignments
    ├── fatbin_image_packed.img    # packed CUDA modules
    └── region_layout.json         # per-rank layout: start offset, watermark, live ranges
```

For DP / EP each rank gets its own `rank_<N>/`.

**Moving an archive to another machine:** move `SGLANG_CACHE_DIR` with it. The archive holds the
graphs, not the JIT kernel caches or the FlashInfer tuned tactics, which stay in SGLang's
cache. Without the caches LOAD rebuilds the eager kernels on first use; without a rank's
tactics file LOAD logs a warning and that rank's eager kernels (for example an eager prefill)
run FlashInfer's default tactics, so outputs can differ from a tuned native start. The
restored graphs keep the tactics captured at SAVE either way.

**Archive format note (LOAD template build).** A `.cugraph` written by the current SAVE carries the header flag
`FLAG_COMPLETE_KERNEL_ATTRS` when it holds every kernel-node attribute the JSON records (per-node programmatic stream
serialization and device-updatable live in spare node-table space; an access-policy window, or those attributes in the
common set, leave the flag unset). LOAD then builds each template's graph from the binary node table only. Archives
saved before this (or without the flag) still load unchanged, but their templates are built from the JSON copy, as
before, so they do not get that speedup: re-SAVE to get it. The format stays v2, so older foundry builds read new
archives too.

**Archive compatibility note (decode capture loop).** `region_layout.json` records `capture_loop_version = 2`: SAVE
and LOAD both run sglang's own decode capture loop and substitute only the capture. LOAD refuses, at setup, an
archive without it or with another value (saved by the older pre-pass code, whose allocation order it cannot
replay): re-SAVE.

## Troubleshooting

| Symptom | Likely cause |
|---|---|
| LOAD aborts at setup: `Foundry archive ... has capture_loop_version=None, this code needs 2: re-SAVE with the current code` | Archive saved by the older decode capture code. `rm -rf` it and re-SAVE. |
| `Reserved address … != requested base 0x600000000000` | VMM base collided with another allocation. Re-run; non-deterministic, the next run usually succeeds. |
| EP replay `illegal memory access` / `nvshmemx_cumodule_init not found` | `libnvshmem_host.so.3` not preloaded — foundry couldn't auto-detect the `nvidia-nvshmem` wheel. Confirm it's installed (`pip show nvidia-nvshmem-cu13`), or set `nvshmem_host_path` in both TOMLs. |
| `NVSHMEM device library version does not match with NVSHMEM host library version`, then segfault | A custom `nvshmem_host_path` in `foundry.toml` points at a different NVSHMEM build than the one inside the `sgl-deep-ep` wheel. Remove the override; foundry's auto-detected `nvidia-nvshmem` wheel matches. |
| `nvshmem_qp_depth >= (num_max_dispatch_tokens_per_rank + 1) * 2` | `SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK` too high for `NVSHMEM_QP_DEPTH`; lower it or raise the QP depth. |
| TP/EP LOAD aborts `[HOOK] ERROR: cuLinkAddData failed for segment 0 with error 209` (SAVE may log the same during pre-link); DP unaffected | Driver too old for the CUDA version NCCL was built with. Foundry device-links NCCL's kernel library on reload, and the driver's linker rejects fatbins from a newer toolkit even though `cuLibraryLoadData` (plain sglang) accepts them. Compare `nvidia-smi` (driver CUDA version) against the `+cudaX.Y` in `NCCL version 2.29.7+cuda13.2` in the worker log — the torch 2.13 cu130 wheel pins a 13.2-built NCCL, so a 13.0 driver (580.x) fails while 595.x works. After installing NCCL 2.30.7 (a cuda13.3 build) for DeepEP v2, *every* recipe, TP and EP included, needs the CUDA 13.3 compat library (or a 13.3-capable driver): with the 13.2 compat lib, the TP SAVE logs `cuLinkAddData failed ... 209 during pre-link` for NCCL's 128-segment device library and the LOAD then aborts. Fix: upgrade the driver, or install NVIDIA's forward-compat package (`apt-get install cuda-compat-13-2`, then `LD_LIBRARY_PATH=/usr/local/cuda-13.2/compat:$LD_LIBRARY_PATH`). Downgrading NCCL to a 13.0 build is not an option: torch 2.13 needs `ncclCommResume` (>= 2.29). |
| 8-rank engine (EP8 / TP4xEP8) inside a container: one scheduler dies at init with `RuntimeError: Resource temporarily unavailable` (first all_reduce) or `Fatal Python error: Aborted` on thread creation, the remaining ranks then spin at 100 % CPU with 0 % GPU utilization | Container pid limit. Rootless podman / docker default `--pids-limit 2048`; an 8-rank sglang engine needs roughly 2800 tasks (NCCL, DeepEP, tokenizer and compile worker threads). Raise it: `podman update --pids-limit 65536 <container>` (or `--pids-limit` at create time). Check the demand with the cgroup's `pids.current`. |
