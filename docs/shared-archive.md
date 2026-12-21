# Shared rank-bound archives

A **binding** lets ranks of the same world width LOAD one rank's archive directory
(the canonical rank's). When reading a `.cugraph`, Foundry checks the canonical
value of each declared rank argument and replaces it with the loading rank's value.
All other arguments, including weight pointers, keep their captured values.

## When ranks can share an archive

Prefer `derive` on a full SAVE of the target configuration. For example, if odd
ranks allocate a weight 512 bytes later than rank 0, the allocator can still finish
at the same offset on every rank. Replaying rank 0's graph would read the wrong
weight bytes. A stable, unexplained pointer difference causes `derive` to refuse
the archive. Never mark a live pointer as capture noise.

Check the device ordinal too. A graph saved with output tensors on `cuda:0`
cannot be shared as-is with a rank expecting them on `cuda:1`. One way to keep
the ordinal identical is to expose one GPU per process, if the collective backend
supports it.

`bind_declared` sees only one rank. Use it only when the integration has independently
established that all ranks can reuse the remaining arguments. Never use it to
bypass a refusal from `derive`. For example, some attention tensor-parallel
kernels compile the vocabulary shard boundaries into the binary. A rank argument
patch cannot change those constants. Keep separate archives in that case.

`plan` refuses declared bindings by default. After independently verifying the
layout and kernel binaries, the integration can pass `allow_declared=True`
to `plan` or use `check --allow-declared` on the command line.

Both methods check archive data. The integration must also ensure that live tensors
occupy the addresses the graph expects before replay, including after recovery or
grow. For example, compare each named weight's `data_ptr()` with the canonical
SAVE for the target width. On a mismatch, skip shared replay and capture natively.

## Producing a binding

`foundry.shared_archive` writes `foundry-rank-binding/1` JSON in one of two ways:

| | `derive(workspace, ...)` | `bind_declared(rank_dir, declarations, ranks)` |
|---|---|---|
| input | every `rank_<r>` of one SAVE | one rank's directory |
| rank arguments | declared kernels; the parameter is found on the captures when not given | declared kernels with their parameter index |
| other differing words | capture noise (sites from `controls` or a noise file) is reused as captured; anything else refuses | not seen |
| `method` | `derived` | `declared` |

Each rank directory must contain at least one `.cugraph` file, and its `.cugraph` files must
be at the top of the directory (patches are matched to a graph by file name when it is read).
`derive` also requires every byte outside kernel parameters, and every other file except
JSON twins and `ignore_files`, to be identical across ranks. Any refusal raises
`shared_archive.Refused` and writes nothing.

Only exclude a file after checking the fields needed for replay. For example,
SGLang's `warmup_state.json` includes a timestamp and memory pool settings.
Compare the settings across ranks before ignoring a timestamp difference.

```bash
python -m foundry.shared_archive derive <workspace> --control <save-b> --control <save-c> \
    --build deep_ep=<version>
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

## Capture noise and live pointers

Capture noise is matched by site: the file, node, parameter and byte offset of a
word that differs between two SAVEs of one rank. Noise at one node of a kernel
does not explain a difference at another node of the same kernel, which can be
a pointer that is stable per rank and differs between ranks.

Use at least two independent control SAVEs in addition to the primary SAVE,
with the same builds, world width and configuration. Uninitialized bytes can
coincidentally match between two captures of one rank but differ across ranks.
A single control can therefore miss noise and cause an intermittent refusal.

For repeated runs, collect sites across several SAVEs and reuse the reviewed
noise file (`foundry-noise/2`) with `derive(..., noise=read_noise(path))` or
`--noise`. Rebuild it when the kernels or configuration change; noise files of
the earlier format name kernels, not sites, and are refused.

```python
from foundry import shared_archive

sites = set()
for control in controls:
    other = shared_archive.rank_dirs(control)
    for rank, directory in shared_archive.rank_dirs(workspace).items():
        sites.update(shared_archive.noise_positions(directory, other[rank]))
shared_archive.write_noise("noise.json", sites)
```

**A varying word can be a live pointer.** Noise classification only shows that
the word changed between SAVEs. For example, NIXL can allocate communication
buffers outside Foundry's region at different addresses in each process.
`derive` can accept the archive while replay still dereferences an invalid
address. Audit noise sites and identify any external pointers. Relocate
them on LOAD by combining the integration's checked relocation patches with
the rank patches in a single `shared_archive.apply([*patches, *relocations])`
call. Each call replaces the previous patch set. If the integration cannot
establish a valid address for every live pointer, start natively.

## LOAD

```python
from foundry import shared_archive

patches = shared_archive.plan(
    binding_path, canonical_rank_dir, rank, pin=pin, builds=builds, world_size=world_size
)
shared_archive.apply(patches)   # before the graph loads and the exec-pool prewarm start
```

`plan` raises `Refused` unless the binding has the pinned sha256, names `rank`, was made
with the same `builds`, and the directory holds exactly the bound files (size and sha256;
`verify="size"` checks sizes only) with every site holding the canonical value, and, when
`world_size` is given, the binding is for this world width (pass it: a binding does not
serve another width). Every failure, including an unreadable binding or archive file, is a
`Refused`. Call it where the integration can still start natively.

`apply` installs the patches with `foundry.ops.set_param_patches`. While they are set,
`read_binary_graph_file` checks and writes them in every `.cugraph` it reads, and throws
(the LOAD fails) instead of writing when a site is missing, is in another kernel, or does
not hold the expected value; and instead of falling back to the JSON twin when a
`.cugraph` cannot be read or, for a file with sites, lacks complete kernel attributes.
`CUDAGraph.load` (the JSON path) refuses while patches are set. Kernels launched with an
argument buffer are patched in their buffer. For a partially stored final
parameter (for example, an NCCL launch), the entire patch must fit within the
stored bytes. `foundry.ops.param_patch_counts()` gives
(files patched, words written).

`set_param_patches` also takes name-matched patches (node `-1`: every kernel node whose
name contains the substring) with an expected value, for an integration that declares
sites by kernel name.
