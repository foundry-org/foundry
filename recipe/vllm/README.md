# Foundry recipe — vLLM

SAVE / LOAD of CUDA graphs on a plain `vllm serve` (stock vLLM 0.34.x, V2 model runner) through the Foundry vLLM
plugin. Design and limits: [`docs/vllm/overview.md`](../../docs/vllm/overview.md). The integration is experimental.

## Files

```text
recipe/vllm/
├── README.md                 # this file
├── foundry.toml              # shared config; the mode comes from FOUNDRY_VLLM_MODE
└── serve_qwen3-30ba3b_tp.sh  # Qwen3-30B-A3B-FP8, tensor parallel
```

## Install

```bash
pip install vllm==0.34.0
pip install -e . --no-build-isolation   # from this repository
```

foundry-core 0.1.x on PyPI does not have this integration (it arrives with 0.2.0); install Foundry from this
repository until then. Installing it registers the `vllm.general_plugins` entry point `foundry`, which does nothing
unless `FOUNDRY_VLLM_CONFIG` names a Foundry TOML.

## Run

```bash
bash serve_qwen3-30ba3b_tp.sh 4 --save   # first time: records the memory plan, serves natively
# stop it (Ctrl-C) once it serves
bash serve_qwen3-30ba3b_tp.sh 4 --save   # captures, archives under VLLM_CACHE_ROOT, then serves
# stop it once it serves
bash serve_qwen3-30ba3b_tp.sh 4 --load   # restores the graphs instead of capturing
bash serve_qwen3-30ba3b_tp.sh 4          # plain vLLM, for a reference
```

The first SAVE of an engine is a recording start: it runs vLLM's memory profiling, keeps the sizes (the memory plan)
and serves natively. Every later SAVE and LOAD sizes memory from that plan without profiling, so both allocate
alike; a SAVE runs once (no second pass). The archive goes to `$VLLM_CACHE_ROOT/foundry/archive/<key>`, keyed by the
engine's identity (set `workspace_root` in `foundry.toml` to choose a directory). SAVE overwrites its `rank_<N>/`; LOAD checks that every rank finished its
SAVE with the same GPU, software, vLLM configuration and `VLLM_*` environment, and otherwise logs the difference and
starts natively.

Every Foundry run needs, on the vLLM command line:

- `--compilation-config '{"mode": 0}'`: SAVE and LOAD take the uncompiled path;
- `--no-enable-extensible-kv-cache`: the extensible KV cache remaps memory after capture.

Without them the plugin logs the reason and vLLM starts natively. Memory settings are vLLM's own (the default
`--gpu-memory-utilization`, or a fixed `--kv-cache-memory-bytes`); SAVE and LOAD must use the same ones. LOAD uses
SAVE's KV cache size, and starts natively if this GPU cannot hold it (docs/vllm/overview.md). vLLM's custom all-reduce
is turned off while Foundry is active; FlashInfer all-reduce (vLLM's default) is used instead.
