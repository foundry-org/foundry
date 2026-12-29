# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the Foundry project
"""Activation on a plain ``vllm serve``: the ``vllm.general_plugins`` route.

vLLM calls the entry point (``foundry_vllm_plugin:register``, which imports
this module only when ``FOUNDRY_VLLM_CONFIG`` is set) in every process that
builds an engine config, an engine core or a worker:

- a process without Foundry's hook (vLLM's API server) sets the ``spawn``
  start method and wraps the start of the engine-core process
  (``patches.patch_engine_core_spawn``), so that only that process gets
  ``api.child_environment`` (``LD_PRELOAD`` of the hook, the early region
  reservation); its workers inherit it. The API server's own environment,
  and the processes it starts later (JIT compilers), stay without the hook,
  as with SGLang's ``configure_subprocess``. The multiprocessing resource
  tracker, launched by the first ``spawn`` start inside that window, inherits
  it too; it makes no CUDA calls;
- a process with the hook preloaded (the engine core, the workers) checks the
  vLLM source the interim patches cover and installs them
  (``patches.install``), or falls back natively when the source differs.

A vLLM with its own interface (``--cuda-graph-persistence``, see
:func:`vllm_has_persistence_interface`) needs none of this: the plugin stands
aside and the flag drives Foundry through :mod:`.api`.
"""

from __future__ import annotations

import logging
import os

from foundry.integration.vllm import api, support

logger = logging.getLogger("vllm.foundry.plugin")

# vLLM's CUDA graph persistence interface (CudaGraphPersistenceBackend).
VLLM_INTERFACE = "vllm.v1.worker.gpu.cudagraph_persistence"


def vllm_has_persistence_interface() -> bool:
    """Whether this vLLM calls Foundry itself (``--cuda-graph-persistence``)."""
    import importlib.util

    try:
        return importlib.util.find_spec(VLLM_INTERFACE) is not None
    except ImportError:
        return False


def register() -> None:
    """Free when ``FOUNDRY_VLLM_CONFIG`` is unset. Idempotent."""
    path = os.environ.get(api.CONFIG_ENV)
    if not path:
        return
    if vllm_has_persistence_interface():
        logger.warning(
            "[foundry] this vLLM has --cuda-graph-persistence {save,load} and "
            "--cuda-graph-persistence-config <toml>; %s is ignored",
            api.CONFIG_ENV,
        )
        return
    if not api.activate(config_path=path, mode=os.environ.get(api.MODE_ENV) or None):
        return
    if not support.hook_preloaded():
        _prepare_engine_spawn()
        return
    reason = support.source_unsupported_reason()
    if reason is not None:
        api.deactivate(step="vllm source", reason=reason)
        return
    from foundry.integration.vllm import patches

    patches.install()


def _prepare_engine_spawn() -> None:
    """In a process without the hook (vLLM's API server): engine processes
    start with ``spawn`` (a forked child would not load the preload), and the
    engine core alone gets the hook's environment, around its ``start()``."""
    if os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING", "1") == "0":
        logger.warning(
            "[foundry] VLLM_ENABLE_V1_MULTIPROCESSING=0 runs the engine in this process, "
            "which started without Foundry's hook: CUDA graphs are captured natively"
        )
        return
    reason = support.spawn_unsupported_reason()
    if reason is not None:
        # The engine core then starts without the hook and runs natively.
        api.deactivate(step="vllm source", reason=reason)
        return
    from foundry.integration.vllm import patches

    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    patches.patch_engine_core_spawn()
