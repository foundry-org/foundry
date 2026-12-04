# SGLang Save / Load Workflow

SAVE captures the graphs once and writes the archive; LOAD restores them instead of capturing. Both run `sglang serve` with the same model, flags, environment and GPU type.

## Commands

Foundry is switched on by SGLang's own flags; the recipe scripts append them for `--save` / `--load` and run plain SGLang without a mode:

```bash
sglang serve --model-path Qwen/Qwen3-1.7B --cuda-graph-persistence save   # first start
sglang serve --model-path Qwen/Qwen3-1.7B --cuda-graph-persistence load   # later starts
```

`--cuda-graph-persistence-config <toml>` is optional. Without it the archive is `$SGLANG_CACHE_DIR/foundry/archive/<key>` (the key, listed in `key.json`, covers the model, dtype, quantization, MoE runner backend, parallel sizes and versions). Foundry must be installed (`pip install "sglang[foundry]"`); otherwise SGLang stops at startup with an install hint. To check an install before serving:

```bash
python -P -m foundry.integration.sglang.preflight --toml recipe/sglang/foundry.toml --save   # or --load
```

The recipe scripts (`recipe/sglang/serve_*.sh`) pass the model and topology flags and source `set_env.sh`; see [`recipe/sglang/README.md`](../../recipe/sglang/README.md) for each script. The single-GPU script:

```bash
sglang serve --skip-server-warmup \
  --model-path Qwen/Qwen3-1.7B \
  --trust-remote-code --host 0.0.0.0 --port 12000 \
  --tp-size 1 --mem-fraction-static 0.6 --disable-radix-cache \
  --attention-backend flashinfer --cuda-graph-max-bs-decode 512 \
  --cuda-graph-persistence save \
  --cuda-graph-persistence-config recipe/sglang/foundry.toml
```

`--cuda-graph-max-bs-decode` drives the decode batch-size list that is captured. Multi-GPU scripts also pass `--disable-custom-all-reduce --enable-torch-symm-mem` in every mode so a baseline, SAVE and LOAD capture the same graph set. Foundry pins the configs that select state a restored graph cannot replay; see [`overview.md`](overview.md#what-foundry-pins-and-why).

### TOML

One shared file, `recipe/sglang/foundry.toml`, for SAVE and LOAD (the flag's mode replaces a `mode` key):

```toml
base_addr = 0x600000000000
region_size = "256GB"
workspace_root = "foundry_archive"
```

`workspace_root` is the archive directory (relative to the launch directory), `base_addr` / `region_size` the address range of the VMM region (default `512GB`). Optional keys: `nvshmem_host_path`, `verbs_udev_wait_shim_path`, `hook_library_path`, `graph_templates`. See [`memory-lifecycle.md`](memory-lifecycle.md) for the region.

### Run sequence

```bash
cd recipe/sglang
rm -rf foundry_archive                       # clean any prior archive

bash serve_qwen3-mini.sh --save              # wait for "Application startup complete", then SIGTERM
bash serve_qwen3-mini.sh --load              # leave running

curl -s http://0.0.0.0:12000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen3-1.7B","prompt":"The capital of France is",
       "max_tokens":12,"temperature":0}'
```

Warm the JIT caches (Triton, DeepGEMM, FlashInfer) once per machine and model before the first SAVE by running the script without a mode, as described in the recipe README. One SAVE is enough; there is no second pass. Remove the archive before a SAVE of another model or topology: one `workspace_root` holds one archive. An archive whose `capture_loop_version` differs from the code's is refused at LOAD; re-SAVE with the version you load with.

Multi-GPU example (Qwen3.5-35B-A3B, TP2):

```bash
rm -rf foundry_archive
bash serve_qwen3.5-35ba3b.sh tp2 --save
bash serve_qwen3.5-35ba3b.sh tp2 --load
```

## Archive layout

```
foundry_archive/
  key.json                                  # only with the default location: what the key covers
  warmup_state.json                         # shared copy: MemoryPoolConfig, context overrides, final_alloc_offset
  invalid.json                              # only when SAVE fell back to native capture
  rank_0/                                   # one directory per rank (rank_1, ...)
    warmup_state.json                       # per rank (wins on LOAD)
    graph_<i>_FULL_t<bs>_r<bs>_UX_pcN.json  # one per decode graph, i = SAVE order
    graph_<i>_FULL_t<bs>_r<bs>_UX_pcN.cugraph  # binary graph blob
    graph_manifest.json                     # topology groups for template + on-demand linking
    region_layout.json                      # start offset, final_alloc_offset, live ranges, capture_loop_version
    decode_graphs.json                      # decode-type scope kinds in capture order, output structures
    fatbin_image_packed.img                 # packed kernel binaries
    fatbin_entrypoint_packed.txt            # their entry-point index
```

Other graph files, written when the configuration has them (names from `graph_ops.py`, `breakable_ops.py`):

| Graphs | File name | Record |
|---|---|---|
| decode-type scope other than the plain target decode (speculative decoding) | `graph_<i>_DECODE-<kind>_t<size>_UX_pcN[_v<variant>].json` | `decode_graphs.json` |
| full prefill | `graph_<i>_PREFILL_t<tokens>_r<slots>_UX_pc<chunks>.json` | `prefill_graphs.json` |
| breakable prefill (one file per segment) | `graph_<i>_BCG<scope>_t<tokens>_s<segment>_UX_pc<chunks>.json` | `breakable_graphs.json` (`breakable_graphs_<scope>.json` for scope > 0) |

Each graph has a `.cugraph` beside its `.json`. The index `<i>` increments per saved graph, so files sort in SAVE order. FlashInfer tactics are not part of the archive.

## Expected logs

Real lines from Qwen3.5-35B-A3B TP2 on 2x H100 (dummy weights, `--cuda-graph-max-bs-decode 256 --disable-cuda-graph-padding`, prefill graphs disabled); rank 1 repeats rank 0's lines.

### Activation and pins

The launcher prints the env pins, then each process says it is active:

```
[Foundry] pin: NCCL_GRAPH_REGISTER=0 (was unset): NCCL registers the user buffers of graph-captured collectives on the host at capture time; a restored graph replays the kernels without the registration
[Foundry] SGLang graph persistence active: mode=save workspace=foundry_archive
[Foundry] cuda graph persistence active: pid=<pid> mode=save config=<path>/foundry.toml
[Foundry] pin: disable_custom_all_reduce=True (as given): custom all-reduce (v1 and v2) registers the graphs' buffers over CUDA IPC when graph_capture() exits, outside the recorded region
[Foundry] pin: cuda_graph_backend_decode='full' (was None)
[Foundry] pin: NCCL_CUMEM_ENABLE=0 (was unset): NCCL's cuMem buffers (P2P, NVLS) are mapped with driver flags Foundry's VMM region does not carry; the plain allocator keeps them at deterministic offsets
```

No activation line means the flag was not passed (SGLang ran natively). The full set of pin lines is in the table in [`overview.md`](overview.md#what-foundry-pins-and-why).

### SAVE

```
[TP0] [Foundry] SGLang rank=0 (tp_rank=0 pp_rank=0 dp_rank=None replica=0 attention_dp=False) workspace_dir=foundry_archive/rank_0
[TP0] [Foundry] SGLang graph extension setup completed in 0.005 s (binary restore 0.000 s, region reserve 0.001 s, cuBLAS handle 0.003 s)
[TP0] [Foundry] SGLang alloc_offset[before_memory_pool_config]=36846960640 (35140.00 MB) free=45429 MB
[TP0] [Foundry] Saved SGLang warmup state to foundry_archive/rank_0/warmup_state.json
[TP0] [Foundry] SGLang collective connections bootstrapped in 0.208s: tp:0(ws=2) + WORLD(ws=2)
[TP0] [Foundry] SGLang lazy runtimes bootstrapped in 0.000s
[TP0] [Foundry] SGLang layout start offset=69677875200
[TP0] [Foundry] Saved SGLang CUDA graph graph_0_FULL_t256_r256_UX_pcN.json key=ShapeKey(size=256, variant_label=None, attention_variant=None, logits_variant=None)
...
[TP0] [Foundry] SGLang alloc_offset[save_after_target_decode_capture]=70120374272 (66872.00 MB) free=12921 MB
[foundry] Saved graph_manifest.json (templates=on): 118 topology groups (118 templates, 138 on-demand, 138 stripped)
[TP0] [Foundry] SAVE packed the recorded binaries in 98.3 ms
[TP0] [Foundry] SGLang region layout: 548 live ranges (65522 MB) in the region, 422 MB of them above the layout start; span to the watermark 422 MB
[TP0] [Foundry] SGLang final_alloc_offset=70120374272
[TP0] [Foundry] init summary: cuda-graph persistence save, 256 graphs saved (foundry_archive/rank_0)
INFO:     Application startup complete.
```

Graphs are captured shape by shape in SGLang's own capture loop (`Capturing batches` progress bar); each saved graph logs one `Saved SGLang CUDA graph` line. With breakable prefill graphs each shape logs, for example, `[Foundry] Saved SGLang breakable prefill graph t=1024 pc=0: 41 segments (0 empty), 40 breaks, 161 tensors`.

### LOAD

```
[Foundry] SGLang graph persistence active: mode=load workspace=foundry_archive
[TP0] [Foundry] SGLang graph extension setup completed in 0.217 s (binary restore 0.212 s, region reserve 0.001 s, cuBLAS handle 0.003 s)
[foundry] exec pool prewarm: 256 graphs, 261309 nodes, 1997.8 ms (read 127.3, build 335.4, instantiate 1323.7); start 1796274297.900 end 1796274299.898 (epoch s); device free 80447 -> 78295 at peak -> 78295 MB after destroy; RSS 1486 -> 4030 -> 4033 MB
[TP0] [Foundry] SGLang reused saved memory pool config (1 context overrides replayed)
[TP0] [Foundry] SGLang collective connections bootstrapped in 0.132s: tp:0(ws=2) + WORLD(ws=2)
[TP0] [Foundry] SGLang alloc_offset[before_preallocate]=69677875200 (66450.00 MB) free=12409 MB
[TP0] [Foundry] LOAD memory restore: 13 live ranges (422 MB) mapped in 0.6 ms
[TP0] [Foundry] SGLang alloc_offset[after_preallocate]=69677875200 (66450.00 MB) free=11987 MB
[foundry] Using graph_manifest.json (118 topology groups)
[foundry] Phase 1: 256 graphs parsed in 34.4 ms (parse: 27.8, shell: 1.1), 118 topologies, 4 threads, 256 binary + 0 json
[foundry] Phase 2: 118 templates + 138 on-demand = 256 graphs built in 1123.3 ms (members: 138 execs instantiated, param/attr rewrite 105.1 ms, instantiate 625.8 ms, 290766 attribute calls), pipeline: ...
[TP0] [Foundry] Loaded 256 SGLang graphs in 1.190s (builds 1.182s, handover 0.008s)
[TP0] [Foundry] SGLang decode capture loop on LOAD: 1.606s (256 shapes, restore 1.190s, per-shape prep 0.860s)
[TP0] [Foundry] SGLang alloc_offset[after_load_all_graphs]=70120374272 (66872.00 MB) free=11765 MB
[TP0] [Foundry] init summary: cuda-graph persistence load, 256 graphs restored (foundry_archive/rank_0)
INFO:     Application startup complete.
```

Checks:

- `after_load_all_graphs` must equal SAVE's `final_alloc_offset` (here 70120374272 on both sides). A mismatch means SAVE and LOAD took different allocation paths; see [`memory-lifecycle.md`](memory-lifecycle.md).
- `Loaded N ... in X s` is Foundry's restore work only: `builds` is the time until the last build finished (Phase 1 + Phase 2 run on a background thread), `handover` the per-shape allocator replay and output reconstruction after the builds. `capture loop on LOAD: Y s` is the wall time of SGLang's own capture loop; `per-shape prep` is Y minus the time inside restore calls (SGLang's kernel warm-up, GC freeze, dummy batch and attention metadata per shape). The builds overlap the loop, so restore + prep can exceed Y.
- Every runner logs its own lines. With breakable prefill graphs and MTP speculative decoding (same model, TP2): `Loaded 5 SGLang breakable prefill graphs (205 segments) in 0.006s; capture loop on LOAD 0.780s (per-shape prep 0.773s)`, `Loaded 48 SGLang target_verify graphs in 0.253s (builds 0.251s, handover 0.002s)`, `SGLang target_verify capture loop on LOAD: 0.632s (48 shapes, restore 0.253s, per-shape prep 0.470s)`, then the `draft_decode` and `draft_extend` sets. Full prefill graphs log `Loaded N SGLang prefill graphs in ...` the same way.
- Every scheduler ends its init with the `init summary` line, or, after a fallback, `[Foundry] init summary: cuda-graph persistence <mode> disabled at <step> (<reason>); graphs captured natively`.

## Failure and fallback

A configuration Foundry cannot persist logs `[Foundry] unsupported at <step>: <reason>; cuda-graph persistence disabled, continuing natively` and starts natively; a SAVE that fell back writes `invalid.json` and its LOAD falls back at `archive`. The steps are listed in [`overview.md`](overview.md#unsupported-configurations-native-fallback). After LOAD starts restoring graphs a failure is an error. A LOAD with the default archive location and no archive there stops with `no archive at <path> ... run --cuda-graph-persistence save with these arguments first`.
