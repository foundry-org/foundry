# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the Foundry project
"""The layout start and the end of the suspended allocation region empty
torch's cache on SAVE and LOAD and run no cyclic collection.

pytest tests/sgl/test_startup_collections.py -v
"""

from types import SimpleNamespace

import pytest

pytest.importorskip("sglang")

from foundry.integration.sglang import runtime as rt  # noqa: E402
from foundry.integration.sglang.config import CUDAGraphExtensionMode  # noqa: E402


@pytest.fixture
def calls(monkeypatch):
    seen = []
    monkeypatch.setattr(rt.gc, "collect", lambda *a: seen.append("collect") or 0)
    monkeypatch.setattr(rt.torch.cuda, "empty_cache", lambda: seen.append("empty_cache"))
    return seen


@pytest.mark.parametrize("mode", [CUDAGraphExtensionMode.SAVE, CUDAGraphExtensionMode.LOAD])
def test_layout_start_empties_the_cache_without_collecting(monkeypatch, calls, mode):
    monkeypatch.setattr(rt, "get_config", lambda: SimpleNamespace(mode=mode))
    monkeypatch.setattr(rt.cge, "get_current_alloc_offset", lambda: 0)
    rt.mark_layout_start()
    assert calls == ["empty_cache"]


def test_suspended_region_empties_the_cache_without_collecting(monkeypatch, calls):
    monkeypatch.setattr(rt.cge, "stop_allocation_region", lambda: calls.append("stop"))
    monkeypatch.setattr(rt.cge, "resume_allocation_region", lambda: calls.append("resume"))
    with rt.allocation_region_suspended():
        calls.append("body")
    assert calls == ["stop", "body", "empty_cache", "resume"]
