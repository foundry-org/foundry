# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the Foundry project
"""Restore one kernel launched below, above and then below the ordinary shared memory limit.

Only SAVE loads the probe library. LOAD has to opt in on the handles it rebuilt from
the archive. The kernel reports the actual byte count so a smaller launch cannot pass.
"""

import ctypes
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from _helpers import map_saved_layout, prefix_region, run_phase, save_layout

BASE_ADDR = 0x3F0000000000
ALLOW_NON_PORTABLE = 2
ALLOW_OVERSIZED = 3
PREFER_OVERSIZED = 4
# Include a mode the driver can set directly and a plain launch after the overrides.
LAUNCH_MODES = [PREFER_OVERSIZED, ALLOW_OVERSIZED, ALLOW_NON_PORTABLE, 0]
GRAPH_NAMES = ("graph.json", "member.json")


def _sizes(limit, index):
    # Same topology, different oversized byte counts for the template and its member.
    return [1024, int(limit) - index * 1024, 100 * 1024, 2048]


def _output():
    return torch.full((len(LAUNCH_MODES),), -1, dtype=torch.int32, device="cuda")


def _run_save(archive, limit, lib_path, opt_in):
    import foundry as fdry

    lib = ctypes.CDLL(lib_path)
    _, stream = prefix_region(BASE_ADDR)
    out = _output()
    if opt_in == "function":
        result = lib.enable_oversized_smem()
        assert result == 0, f"oversized shared memory opt-in failed: {result}"

    def launch(sizes):
        stream_ptr = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
        for i, size in enumerate(sizes):
            ptr = ctypes.c_void_p(out.data_ptr() + i * out.element_size())
            if opt_in == "launch" and LAUNCH_MODES[i]:
                result = lib.launch_with_smem_mode(ptr, size, stream_ptr, LAUNCH_MODES[i])
            else:
                result = lib.launch_smem_probe(ptr, size, stream_ptr)
            assert result == 0, f"launch with {size} bytes failed: {result}"

    with torch.cuda.stream(stream):
        launch(_sizes(limit, 0))
    torch.cuda.synchronize()
    assert out.tolist() == _sizes(limit, 0), "eager launches"
    for i, name in enumerate(GRAPH_NAMES):
        sizes = _sizes(limit, i)
        out.fill_(-1)
        graph = fdry.CUDAGraph()
        with fdry.graph(graph):
            launch(sizes)
        graph.replay()
        torch.cuda.synchronize()
        assert out.tolist() == sizes, "native replay"
        graph.save(os.path.join(archive, name))
    save_layout(archive)
    fdry.stop_allocation_region()


def _run_load(archive, limit, load_api):
    import foundry as fdry

    fdry.load_cuda_modules_and_libraries("hook_archive")
    prefix_region(BASE_ADDR)
    out = _output()
    paths = [os.path.join(archive, name) for name in GRAPH_NAMES]
    if load_api == "load":
        graphs = [fdry.CUDAGraph.load(path) for path in paths]
    else:
        fdry.CUDAGraph.start_exec_pool_prewarm(paths)
        map_saved_layout(archive)
        pending = fdry.CUDAGraph.start_graph_builds(paths)
        graphs = [g for g, _ in fdry.CUDAGraph.finish_graph_loads(pending)]
    for i in (0, 1, 0):
        out.fill_(-1)
        torch.cuda.synchronize()
        graphs[i].replay()
        torch.cuda.synchronize()
        assert out.tolist() == _sizes(limit, i)
    fdry.stop_allocation_region()


@pytest.fixture(scope="module")
def probe(tmp_path_factory):
    nvcc = shutil.which("nvcc")
    if nvcc is None or not torch.cuda.is_available():
        pytest.skip("CUDA toolkit and GPU required")
    major, minor = torch.cuda.get_device_capability()
    arch = f"sm_{major}{minor}"
    if arch not in subprocess.check_output([nvcc, "--list-gpu-code"], text=True).split():
        pytest.skip(f"nvcc does not support {arch}")
    tmp_path = tmp_path_factory.mktemp("smem_restore")
    lib = tmp_path / "libsmem_probe.so"
    subprocess.run(
        [
            nvcc,
            "-std=c++17",
            f"-arch={arch}",
            "-shared",
            "-Xcompiler",
            "-fPIC",
            "-cudart",
            "shared",
            str(Path(__file__).parent / "csrc/smem_probe.cu"),
            "-lcuda",
            "-o",
            str(lib),
        ],
        check=True,
    )
    limit = ctypes.CDLL(str(lib)).oversized_limit()
    assert limit >= 0, "failed to query oversized shared memory capacity"
    if limit <= torch.cuda.get_device_properties(0).shared_memory_per_block_optin:
        pytest.skip("oversized shared memory requires CUDA 13.4 and a supporting device")
    return limit, lib


@pytest.fixture(scope="module", params=["function", "launch"])
def saved(request, tmp_path_factory, probe):
    limit, lib = probe
    work = tmp_path_factory.mktemp(f"smem_{request.param}")
    run_phase(__file__, "save", work, limit, lib, request.param)
    return work, limit, request.param


def test_shared_memory_modes_archived(saved):
    work, _, opt_in = saved
    root = json.loads((work / "archive" / "graph.json").read_text())
    nodes = [n["params"] for n in root["nodes"] if n["type"] == "KernelNode"]
    func = [p["func_attrs"].get("shared_memory_mode", 0) for p in nodes]
    launch = [p["kernel_node_attrs"].get("sharedMemoryMode", 0) for p in nodes]
    assert func == [ALLOW_OVERSIZED if opt_in == "function" else 0] * len(LAUNCH_MODES)
    assert launch == (LAUNCH_MODES if opt_in == "launch" else [0] * len(LAUNCH_MODES))


@pytest.mark.parametrize("load_api", ["load", "builds"])
def test_oversized_shared_memory(saved, load_api):
    work, limit, _ = saved
    run_phase(__file__, "load", work, limit, load_api)


if __name__ == "__main__":
    mode, archive, *rest = sys.argv[1:]
    {"--save": _run_save, "--load": _run_load}[mode](archive, *rest)
