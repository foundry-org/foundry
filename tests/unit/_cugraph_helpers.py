# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the Foundry project
"""Synthetic ``.cugraph`` files (include/BinaryGraphFormat.h, format v3) for CPU tests.

Only what the kernel-parameter tests read is filled in: the header, the section
table (every section at index == type), kernel nodes with their names and
parameters (in the param-data section, or in an argument buffer), and empty
nodes. Import-light: stdlib only.
"""

from __future__ import annotations

import shutil
import struct
import subprocess
from pathlib import Path

COMPLETE_ATTRS = 1 << 5  # FLAG_COMPLETE_KERNEL_ATTRS
FLAGS = 0b111110  # dependencies, allocator events, output tensors, generators, complete attrs
SECTION_PARAM_DATA = 4
SECTION_ARG_BUFFER = 5


def u32(v: int) -> bytes:
    return struct.pack("<I", v)


def kernel(name: str, params: list[bytes], arg_buffer: bool = False, binary_hash: int = 0xABCDEF):
    """A kernel node; ``arg_buffer``: its parameters live in an argument buffer (the index
    entries are then offsets into that buffer)."""
    return ("kernel", name, params, arg_buffer, binary_hash)


def empty():
    return ("empty",)


def cugraph(nodes, flags: int = FLAGS, version: int = 3, extra: bytes = b"") -> bytes:
    """The bytes of a ``.cugraph`` holding ``nodes``; ``extra`` goes into the topology-key
    section (a byte outside every kernel parameter)."""
    strings, table, pidx, pdata, args = b"", b"", b"", b"", b""
    for i, node in enumerate(nodes):
        body = bytearray(160)
        if node[0] == "kernel":
            _k, name, params, arg_buffer, binary_hash = node
            struct.pack_into("<6I", body, 0, 32, 1, 1, 7, 1, 1)
            struct.pack_into("<Q", body, 28, binary_hash)
            struct.pack_into("<II", body, 36, len(strings), len(name))
            strings += name.encode()
            if arg_buffer:
                blob, off = b"".join(params), 0
                struct.pack_into("<IIII", body, 120, len(pidx), len(params), len(args), len(blob))
                for p in params:
                    pidx += struct.pack("<II", off, len(p))
                    off += len(p)
                args += blob
            else:
                struct.pack_into("<IIII", body, 120, len(pidx), len(params), 0xFFFFFFFF, 0)
                for p in params:
                    pidx += struct.pack("<II", len(pdata), len(p))
                    pdata += p
            ntype = 0
        else:
            ntype = 5
        table += u32(i) + bytes([ntype, 0, 0, 0]) + bytes(body)
    secs = [strings, table, b"", pidx, pdata, args, b"", b"", b"{}", b"", b"key" + extra]
    head = 64 + 24 * len(secs)
    entries, blob = b"", b""
    for t, data in enumerate(secs):
        entries += struct.pack("<IIQQ", t, 0, head + len(blob), len(data))
        blob += data + bytes(-len(data) % 8)
    hdr = struct.pack(
        "<8sIIIIIIII", b"CUGRAPH\0", version, flags, len(nodes), 0, 0, len(secs), 0, 0
    ).ljust(64, b"\0")
    return hdr + entries + blob


def section(data: bytes, t: int) -> tuple[int, int]:
    """(offset, size) of section ``t``."""
    n = struct.unpack_from("<I", data, 28)[0]  # FileHeader.num_sections
    for i in range(n):
        st, _p, off, size = struct.unpack_from("<IIQQ", data, 64 + 24 * i)
        if st == t:
            return off, size
    raise KeyError(t)


def build_param_patch_driver(out_dir: Path) -> Path | None:
    """Compile tests/unit/csrc/param_patch_driver.cpp (include/ParamPatch.h) with g++;
    None without a C++ compiler."""
    cxx = shutil.which("g++") or shutil.which("c++")
    if cxx is None:
        return None
    repo = Path(__file__).resolve().parents[2]
    out = out_dir / "param_patch_driver"
    src = repo / "tests" / "unit" / "csrc" / "param_patch_driver.cpp"
    subprocess.run(
        [cxx, "-std=c++17", "-O1", "-Wall", "-Werror", f"-I{repo / 'include'}", str(src)]
        + ["-o", str(out)],
        check=True,
    )
    return out


def run_param_patch_driver(
    driver: Path, path: Path, out: Path, patches
) -> tuple[str, bytes | None]:
    """Apply ``patches`` ((file, kernel, param, offset, width, value, expect, node)) to the
    bytes of ``path`` as read_binary_graph_file does: ("OK <words>", bytes) or ("THROW ...", None)."""
    out.unlink(missing_ok=True)
    argv = [str(driver), str(path), str(out)]
    for p in patches:
        argv += ["-" if p[0] == "" else str(p[0])] + [str(x) for x in p[1:]]
    line = subprocess.run(argv, capture_output=True, text=True, check=True).stdout.strip()
    return line, (out.read_bytes() if line.startswith("OK") else None)
