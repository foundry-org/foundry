# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the Foundry project
"""``vllm.general_plugins`` entry point of Foundry (see ``pyproject.toml``).

vLLM imports every general plugin in every process it starts. This module sits
outside the ``foundry`` package so that importing it loads neither torch nor
``foundry.ops``: without ``FOUNDRY_VLLM_CONFIG`` it does nothing at all.
"""

import os

CONFIG_ENV = "FOUNDRY_VLLM_CONFIG"


def register() -> None:
    if not os.environ.get(CONFIG_ENV):
        return
    from foundry.integration.vllm.plugin import register as _register

    _register()
