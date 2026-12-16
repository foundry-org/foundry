# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the Foundry project
"""Foundry CUDA graph persistence for vLLM's V2 model runner (MRV2).

``api`` is the versioned surface vLLM calls; ``plugin`` activates it on a plain
``vllm serve`` through the ``vllm.general_plugins`` entry point
(``FOUNDRY_VLLM_CONFIG``); ``patches`` holds the interim stand-ins for the vLLM
hooks that do not exist yet. See docs/vllm/overview.md.
"""

from foundry.integration.vllm.api import (
    CONFIG_ENV,
    INTEGRATION_API_VERSION,
    MODE_ENV,
    Unsupported,
)

__all__ = ["CONFIG_ENV", "INTEGRATION_API_VERSION", "MODE_ENV", "Unsupported"]
