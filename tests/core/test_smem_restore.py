# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the Foundry project
"""Restore one kernel launched below, above and then below the ordinary shared memory limit.

Only SAVE loads the probe library. LOAD has to opt in on the handles it rebuilt from
the archive. The kernel reports the actual byte count so a smaller launch cannot pass.
"""

import ctypes
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from _helpers import map_saved_layout, prefix_region, run_phase, save_layout

BASE_ADDR = 0x3F0000000000


def _output(limit):
    sizes = [1024, int(limit), 2048]
    return sizes, torch.full((len(sizes),), -1, dtype=torch.int32, device="cuda")


def _run_save(archive, limit, lib_path):
    import foundry as fdry

    lib = ctypes.CDLL(lib_path)
    _, stream = prefix_region(BASE_ADDR)
    sizes, out = _output(limit)
    result = lib.enable_oversized_smem()
    assert result == 0, f"oversized shared memory opt-in failed: {result}"

    def launch():
        stream_ptr = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
        for i, size in enumerate(sizes):
            ptr = ctypes.c_void_p(out.data_ptr() + i * out.element_size())
            result = lib.launch_smem_probe(ptr, size, stream_ptr)
            assert result == 0, f"launch with {size} bytes failed: {result}"

    with torch.cuda.stream(stream):
        launch()
    torch.cuda.synchronize()
    assert out.tolist() == sizes, "eager launches"
    out.fill_(-1)
    graph = fdry.CUDAGraph()
    with fdry.graph(graph):
        launch()
    graph.replay()
    torch.cuda.synchronize()
    assert out.tolist() == sizes, "native replay"
    graph.save(os.path.join(archive, "graph.json"))
    save_layout(archive)
    fdry.stop_allocation_region()


def _run_load(archive, limit, load_api):
    import foundry as fdry

    fdry.load_cuda_modules_and_libraries("hook_archive")
    prefix_region(BASE_ADDR)
    sizes, out = _output(limit)
    path = os.path.join(archive, "graph.json")
    if load_api == "load":
        graph = fdry.CUDAGraph.load(path)
    else:
        map_saved_layout(archive)
        pending = fdry.CUDAGraph.start_graph_builds([path])
        ((graph, _),) = fdry.CUDAGraph.finish_graph_loads(pending)
    graph.replay()
    torch.cuda.synchronize()
    assert out.tolist() == sizes
    fdry.stop_allocation_region()


@pytest.fixture(scope="module")
def saved(tmp_path_factory):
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
    run_phase(__file__, "save", tmp_path, limit, lib)
    return tmp_path, limit


@pytest.mark.parametrize("load_api", ["load", "builds"])
def test_oversized_shared_memory(saved, load_api):
    work, limit = saved
    run_phase(__file__, "load", work, limit, load_api)


if __name__ == "__main__":
    mode, archive, *rest = sys.argv[1:]
    {"--save": _run_save, "--load": _run_load}[mode](archive, *rest)
