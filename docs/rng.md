# RNG in captured graphs

A graph that draws from torch's default CUDA generator of the capturing device
(`torch.rand`, `dropout`, `bernoulli_`, `multinomial`, ...) is saved with the addresses of
its seed/offset buffers and its offset increment. On LOAD each replay takes (seed, offset)
from that generator and advances it by the increment, as torch's own replay does, so
`torch.manual_seed` and eager RNG in the LOAD process apply to loaded graphs too.

SAVE refuses, with `foundry.CaptureUnsupported` (a `RuntimeError`; message
`foundry capture: unsupported: ...` or `foundry save: unsupported: ...`):

- RNG from a `torch.Generator` other than the device's default generator
- RNG drawn on the capturing stream from a thread other than the capturing one (torch 2.14 /
  2.15; on 2.16 such a draw takes a pair torch pre-allocated and is saved)
- allocations on a non-capturing stream inside the capture body
- a CUDA allocator backend other than `native`
- a torch whose `memory_snapshot()` lacks `segment_pool_id` / `requested_size`, or whose
  capture RNG state fails the SAVE-time self-test
- any capture after a capture that failed (was refused, or its body raised) once its record
  window had allocated memory: LOAD cannot reproduce that allocation
- saving a graph after an earlier capture whose record window allocated memory was left
  unsaved, or before a graph captured earlier (save graphs in capture order)
- a capture without kernels whose record window allocated memory (an empty graph is not
  archived, so LOAD would not make the allocation); one whose window allocated nothing is
  adopted, and its save raises a plain `RuntimeError` ("has no nodes")
- `reserve_rng_pool()` after a capture began, or on a torch whose `philox_state` outside
  capture does not return the current seed/offset and advance it by the increment
- expandable segments (`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`) in Foundry's
  RNG pool

The SGLang integration turns these refusals, at capture or at save, into its native
fallback. torch refuses captures on the default stream.

Memory: Foundry's RNG pool takes one 2 MiB segment per device, created by
`foundry.reserve_rng_pool()` right after `set_allocation_region` on SAVE and LOAD alike,
plus about 1 KiB per live capture on SAVE (its seed/offset pair; another 2 MiB segment per
~2048 live captures, allocated inside the capture that needs it). With torch 2.16 the pairs
are pre-allocated on the capturing stream, so the first capture on each stream also
allocates a 2 MiB segment for that stream inside its window. The reserved 2 MiB is taken
before an engine measures free memory, so memory-sized pools (SGLang's KV cache) come out
slightly smaller.

Unsupported and not detected:

- RNG from a non-default `torch.Generator` drawn on the capturing stream by another thread
  whose state takes an address freed inside the same capture (torch 2.14 / 2.15)
- swapping the default generator's state (`graphsafe_set_state`) after a capture: torch's
  replay keeps the captured state, a loaded graph uses the generator's current one
