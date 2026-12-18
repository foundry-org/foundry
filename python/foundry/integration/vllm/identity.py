# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the Foundry project
"""Archive identity: what the graphs of an archive depend on.

SAVE writes the identity of its engine next to the graphs of every rank, in
the archive metadata it writes last (``rank_<N>/archive.json``). LOAD restores an
archive only when every rank of its world finished its SAVE and recorded the
identity LOAD computes for itself; otherwise it starts natively and logs the
first difference (``api.Unsupported`` at step ``"archive"``). Every rank reads
the whole archive, so the ranks of one engine decide alike.

The identity holds the GPU model and driver, the versions of the software
whose code ends up in the graphs, a digest of the vLLM configuration (vLLM's
own ``compile_factors`` plus the sizes that decide the captured shapes and the
KV geometry), a digest of the ``VLLM_*`` environment, which warm-ups run
before the captures (they decide the allocation sequence) and Foundry's
allocation region (the graphs hold absolute addresses
inside it). Only digests of the configuration and the environment are
recorded: they can hold paths and secrets.
"""

from __future__ import annotations

import dataclasses
import hashlib
import importlib.metadata
import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from foundry.integration.vllm.config import ARCHIVE

ARCHIVE_FORMAT = 1
# What a SAVE of an earlier integration left instead of ``archive.json``.
OLD_ARCHIVE_FILES = ("save_complete.json", "identity.json")

# Distributions whose code ends up in the captured graphs or decides what is
# captured. A missing one is recorded as None.
SOFTWARE = (
    "vllm",
    "torch",
    "flashinfer-python",
    "foundry-core",
    "nvidia-nccl-cu12",
    "nvidia-nccl-cu13",
    "nvidia-cublas-cu12",
    "nvidia-cublas-cu13",
    "nvidia-cublas",
    "nvidia-cutlass-dsl",
    "triton",
    "deep_gemm",
    "deep-gemm",
)

# VLLM_* environment variables (prefixes) that only affect logging, ports,
# timeouts, paths, credentials and the process layout.
RUNTIME_ONLY_VLLM_ENV = (
    "VLLM_API_KEY",
    "VLLM_CACHE_ROOT",
    "VLLM_CONFIG_ROOT",
    "VLLM_DIST_IDENT",
    # External-LB data parallelism: the environment form of ParallelConfig's
    # data_parallel_rank (and _rank_local), which compile_factors leaves out;
    # it differs on every rank of one engine. VLLM_DP_SIZE stays: it shapes
    # the world. VLLM_DP_MASTER_IP / _PORT are addresses (below).
    "VLLM_DP_RANK",
    "VLLM_ENABLE_V1_MULTIPROCESSING",
    "VLLM_ENGINE_ITERATION_TIMEOUT_S",
    "VLLM_HOST_IP",
    "VLLM_LOGGING",
    "VLLM_NO_USAGE_STATS",
    "VLLM_PLUGINS",
    "VLLM_PORT",
    "VLLM_RPC_TIMEOUT",
    "VLLM_WORKER_MULTIPROC_METHOD",
)

# VLLM_* names that are addresses and ports: vLLM's own (VLLM_DP_MASTER_PORT,
# VLLM_NIXL_SIDE_CHANNEL_HOST, ...) and the service links Kubernetes adds for
# a Service whose name starts with "vllm" (VLLM_ROUTER_SERVICE_HOST,
# VLLM_ROUTER_PORT_8000_TCP_ADDR, ...).
_ADDRESS_ENV = re.compile(
    r"(_SERVICE_HOST|_SERVICE_PORT(_\w+)?|_PORT(_\d+_(TCP|UDP|SCTP)(_(PROTO|PORT|ADDR))?)?"
    r"|_HOST|_ADDR|_IP)$"
)

# Settings outside vLLM's compile_factors that decide the captured shapes or
# the KV geometry the graphs address: (config attribute, field).
EXTRA_CONFIG_FACTORS = (
    ("cache_config", "gpu_memory_utilization"),
    ("cache_config", "num_gpu_blocks_override"),
    ("cache_config", "kv_cache_memory_bytes"),
    ("cache_config", "enable_prefix_caching"),
    ("scheduler_config", "max_num_seqs"),
    ("scheduler_config", "max_num_batched_tokens"),
    ("model_config", "max_model_len"),
    ("compilation_config", "cudagraph_mode"),
    ("compilation_config", "cudagraph_capture_sizes"),
    ("compilation_config", "max_cudagraph_capture_size"),
)

_COMPARED = (
    "format",
    "integration_api",
    "hardware",
    "software",
    "vllm_config_sha256",
    "vllm_env_sha256",
    "warmups",
    "world_size",
    "region",
)


def _sha256(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def vllm_config_digest(vllm_config: Any) -> str:
    """sha256 of vLLM's compile factors and ``EXTRA_CONFIG_FACTORS``.

    ``compile_factors`` already leaves out the rank, ports and other launch
    details, so the digest is the same on every rank of one engine.
    """
    factors = vllm_config.compile_factors()
    extra = {
        f"{owner}.{name}": getattr(getattr(vllm_config, owner, None), name, None)
        for owner, name in EXTRA_CONFIG_FACTORS
    }
    # KVTransferConfig.compile_factors() is empty. P/D roles and cache
    # layouts must match, but each process registers its own NIXL endpoint.
    transfer = vllm_config.kv_transfer_config
    if transfer is not None:
        extra["kv_transfer_config"] = {
            f.name: getattr(transfer, f.name)
            for f in dataclasses.fields(transfer)
            if f.name != "engine_id"
        }
    return _sha256({"compile_factors": factors, "extra": extra})


def vllm_env_digest(environ: Mapping[str, str]) -> str:
    """sha256 of the ``VLLM_*`` variables that can change the graphs (many of
    vLLM's switches are environment variables)."""
    described = sorted(
        (name, value)
        for name, value in environ.items()
        if name.startswith("VLLM_")
        and not name.startswith(RUNTIME_ONLY_VLLM_ENV)
        and not _ADDRESS_ENV.search(name)
    )
    return _sha256(described)


def software_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for name in SOFTWARE:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def describe_device() -> dict[str, Any]:
    """This process's current GPU and the driver."""
    import torch

    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    driver = None
    try:
        try:
            import pynvml
        except ImportError:  # vLLM vendors a copy
            from vllm.third_party import pynvml

        pynvml.nvmlInit()
        try:
            driver = pynvml.nvmlSystemGetDriverVersion()
        finally:
            pynvml.nvmlShutdown()
    except Exception:  # NVML is optional: the device fields still apply.
        pass
    return {
        "name": props.name,
        "compute_capability": f"{props.major}.{props.minor}",
        "memory_bytes": props.total_memory,
        "driver": driver,
        "cuda": torch.version.cuda,
    }


def compute_identity(
    *,
    config_digest: str,
    env_digest: str,
    hardware: Mapping[str, Any],
    software: Mapping[str, str | None],
    warmups: str,
    world_size: int,
    api_version: tuple[int, int],
    region: Mapping[str, Any],
) -> dict[str, Any]:
    """``warmups``: which warm-ups run before the captures (``"none"`` on the
    plugin path); an archive saved after other warm-ups was allocated in
    another sequence. ``region``: Foundry's allocation region (base address
    and sizes). The graphs hold absolute addresses inside it, so a LOAD with
    another region cannot use the archive; the layout checks compare offsets
    and cannot tell."""
    return {
        "format": ARCHIVE_FORMAT,
        "integration_api": list(api_version),
        "hardware": dict(hardware),
        "software": dict(software),
        "vllm_config_sha256": config_digest,
        "vllm_env_sha256": env_digest,
        "warmups": warmups,
        "world_size": world_size,
        "region": dict(region),
    }


def mismatch(recorded: Mapping[str, Any], current: Mapping[str, Any]) -> str | None:
    """The first part of ``current`` that differs from the recorded identity."""
    for key in _COMPARED:
        if recorded.get(key) != current[key]:
            return f"{key} differs: archive {recorded.get(key)!r}, this engine {current[key]!r}"
    return None


def archive_unusable_reason(
    workspace_root: str | Path, ranks: range | list[int], current: Mapping[str, Any]
) -> str | None:
    """Why ``workspace_root`` is not a complete archive of ``current`` for
    ``ranks``, or None when LOAD may restore it."""
    root = Path(workspace_root)
    for rank in ranks:
        path = root / f"rank_{rank}" / ARCHIVE
        try:
            recorded = json.loads(path.read_text())["identity"]
        except FileNotFoundError:
            if any((path.parent / old).exists() for old in OLD_ARCHIVE_FILES):
                return (
                    f"rank {rank}'s archive in {root} has an older Foundry format (no "
                    f"{ARCHIVE}); SAVE again"
                )
            return f"rank {rank} has no finished SAVE in {root}"
        except (OSError, ValueError, KeyError, TypeError) as e:
            return f"rank {rank}'s archive in {root} cannot be read: {e!r}"
        reason = mismatch(recorded, current)
        if reason is not None:
            return f"rank {rank}: {reason}"
    return None
