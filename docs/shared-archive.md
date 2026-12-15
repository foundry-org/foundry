# Shared rank-bound archives

The ranks of an expert-parallel world SAVE graphs that differ only in a few
kernel-parameter words: the all-to-all kernels' rank argument (DeepEP low-latency
dispatch and combine, NIXL EP), plus words that differ between any two SAVEs (capture
noise). A **binding** lets every rank of the same world width LOAD one rank's archive
directory (the canonical rank's): each rank-dependent word is written with this rank's
value as the `.cugraph` is read, after a check that it holds the canonical rank's value.

Scope: one world width, any rank (and any survivor set of that width). An archive does
not serve another width.

## Producing a binding

`foundry.shared_archive` writes `foundry-rank-binding/1` JSON in one of two ways:

| | `derive(workspace, ...)` | `bind_declared(rank_dir, declarations, ranks)` |
|---|---|---|
| input | every `rank_<r>` of one SAVE | one rank's directory |
| rank arguments | declared kernels; the parameter is found on the captures when not given | declared kernels with their parameter index |
| other differing words | capture noise (positions from `controls` or a noise file) is reused as captured; anything else refuses | not seen |
| `method` | `derived` | `declared` |

`derive` also requires every byte outside kernel parameters, and every other file except
JSON twins and `ignore_files`, to be identical across ranks. Any refusal raises
`shared_archive.Refused` and writes nothing.

```bash
python -m foundry.shared_archive noise <workspace> <second-save> --out noise.json
python -m foundry.shared_archive derive <workspace> --noise noise.json --build deep_ep=<version>
python -m foundry.shared_archive declare <rank_dir> --ranks 0-3 \
    --arg deep_ep.low_latency_dispatch.rank=21 --arg deep_ep.low_latency_combine.rank=19 --out b.json
```

A binding records the canonical rank, the ranks it serves, the library `builds` of the
SAVE, the size and sha256 of every file of the canonical directory, and per site: the
file, node index, kernel name, parameter, byte offset, rule (`value = a + k * rank`) and
the canonical rank's value. `write_binding` returns its sha256 (the *pin*); the
integration records the pin in its own archive manifest.

The DeepEP low-latency dispatch kernel has the rank at parameter 21 in upstream DeepEP and
at 22 in sgl-deep-ep (an extra `x_global_scale` argument). `KNOWN_RANK_ARGUMENTS` leaves
the index open, and `derive` finds it per SAVE.

## LOAD

```python
from foundry import shared_archive

patches = shared_archive.plan(binding_path, canonical_rank_dir, rank, pin=pin, builds=builds)
shared_archive.apply(patches)   # before the graph loads and the exec-pool prewarm start
```

`plan` raises `Refused` unless the binding has the pinned sha256, names `rank`, was made
with the same `builds`, and the directory holds exactly the bound files (size and sha256;
`verify="size"` checks sizes only) with every site holding the canonical value. Call it
where the integration can still start natively.

`apply` installs the patches with `foundry.ops.set_param_patches`. While they are set,
`read_binary_graph_file` checks and writes them in every `.cugraph` it reads, and throws
(the LOAD fails) instead of writing when a site is missing, is in another kernel, or does
not hold the expected value; and instead of falling back to the JSON twin when a
`.cugraph` cannot be read or, for a file with sites, lacks complete kernel attributes.
`CUDAGraph.load` (the JSON path) refuses while patches are set. Kernels launched with an
argument buffer are patched in their buffer. `foundry.ops.param_patch_counts()` gives
(files patched, words written).

`set_param_patches` also takes name-matched patches (node `-1`: every kernel node whose
name contains the substring) with an expected value, for an integration that declares
sites by kernel name.
