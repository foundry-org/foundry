# Validated vLLM models and configurations

This page summarizes the vLLM configurations that have completed Foundry
SAVE and LOAD. The measurements below apply to the stated model, hardware,
software revisions, and graph settings; they do not establish support for
other tensor-parallel configurations.

## Qwen3-32B BF16, TP=2, 2x H20

The two GPUs were on one NVLink-connected host. The
[`serve_qwen3-32b_tp.sh`](../../recipe/vllm/serve_qwen3-32b_tp.sh) recipe used
the V1 model runner, `FULL_DECODE_ONLY`, torch symmetric-memory allreduce,
and 256 decode graphs per rank. It disabled custom allreduce and
allreduce/RMSNorm fusion. LOAD enabled the companion vLLM fork's
`FOUNDRY_LOAD_ALLOW_COMPILE=1` option for forwards outside the restored
decode graphs, without a mixed-forward warmup.

| Model | Layout | Graphs per rank | Native vLLM -> LOAD: init to `/health` | Decode capture -> restore | TPOT delta at concurrency 1 / 8 / 32 / 128 |
|---|---|---:|---:|---:|---|
| Qwen3-32B BF16 | TP=2, 2x H20 | 256 decode | 66.061 -> **41.441 s** | 21 -> **1 s** | -0.1% / 0.0% / -0.1% / -0.1% |

The startup numbers are medians from five alternating process starts per
mode. Init to `/health` runs from process launch until the first successful
health response. The separate init-to-first-completed-request median was
66.335 -> **47.186 s**. For each mode and concurrency level, TPOT used one
warmup round followed by three measured rounds of 64 output tokens per
request; the table reports the median of per-round request p50 values. SAVE
time is excluded. Each process was new, while the two-pass SAVE archive,
vLLM compile cache, and OS page cache were reused.

The measured stack used Foundry `3e034b0865320478f33abc8e1028c6df62427d49`
plus the cached Triton selection fix and vLLM fork
`eed7819a258033030a03e0f56d8fc7543434e1dc` plus the LOAD compile option.
The Qwen3-32B weights were at revision
`9216db5781bf21249d130ec9da846c4624c16137`. Python 3.12.16,
PyTorch 2.11.0+cu130, Triton 3.6.0, vLLM
`0.1.dev18535+geed7819a2`, and Transformers 5.22.2 were installed.

A fresh two-pass SAVE completed and LOAD answered requests. Three single
greedy completions and two overlapping concurrent completions matched
ordinary vLLM byte for byte. Client overlap does not prove that a server
step contained a mixed prefill/decode batch. The checked topology used real
weights; other models, larger TP sizes, and other collective paths require
separate validation.
