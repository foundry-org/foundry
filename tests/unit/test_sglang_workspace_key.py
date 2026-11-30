# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the Foundry project
"""Default archive directory (no ``workspace_root`` in the TOML):
``<SGLANG_CACHE_DIR>/foundry/archive/<key>``. Plain namespaces, no sglang or GPU.

    pytest tests/unit/test_sglang_workspace_key.py -v
"""

import os
import subprocess
import sys
from types import SimpleNamespace

import pytest
from foundry.integration.sglang import config

ARGS = dict(model_path="Qwen/Qwen3.5-2B", tp_size=2, tp_rank=0, port=30000)


def _root(versions=None, **changes):
    args = SimpleNamespace(**{**ARGS, "cuda_graph_persistence": "save", **changes})
    fields = config.workspace_key_fields(args, versions or {"foundry_version": "f"})
    return config.default_workspace_root("/c", fields)


def test_rank_port_and_mode_share_one_directory():
    assert _root() == _root(tp_rank=1, port=31000, cuda_graph_persistence="load")
    assert os.path.dirname(_root()) == "/c/foundry/archive"


@pytest.mark.parametrize(
    "change",
    [{"model_path": "Qwen/Qwen3-1.7B"}, {"tp_size": 4}, {"versions": {"foundry_version": "g"}}],
    ids=["model", "tp", "version"],
)
def test_changed_identity_changes_the_directory(change):
    assert _root(**change) != _root()


def test_same_args_same_directory_across_interpreters():
    code = (
        "from types import SimpleNamespace as N\n"
        "from foundry.integration.sglang import config as c\n"
        "print(c.default_workspace_root('/c', c.workspace_key_fields(N(tp_size=2), {'v': 1})))\n"
    )
    roots = {
        subprocess.run(
            [sys.executable, "-c", code],
            env=dict(os.environ, PYTHONHASHSEED=seed),
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        for seed in ("0", "1", "4242")
    }
    assert len(roots) == 1, roots


def test_explicit_workspace_root_wins(monkeypatch):
    explicit = config.CUDAGraphExtensionConfig.from_mapping({"workspace_root": "mine"})
    monkeypatch.setattr(config, "_config", explicit)
    assert not config.resolve_default_workspace_root(SimpleNamespace(), "/c")
    assert explicit.workspace_root == "mine" and explicit.workspace_key is None
    default = config.CUDAGraphExtensionConfig.from_mapping({})
    monkeypatch.setattr(config, "_config", default)
    assert config.resolve_default_workspace_root(SimpleNamespace(), "/c")
    assert default.workspace_root.startswith("/c/foundry/archive/")
