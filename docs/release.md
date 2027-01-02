# Releasing foundry-core

Foundry is published to PyPI as **`foundry-core`** (import name `foundry`).
Releases are built and uploaded by `.github/workflows/release.yml` when a
`v*` tag is pushed. This page covers the one-time setup, the release
checklist and how CUDA versions map to wheels.

## What a release contains

The native part of `foundry.ops` (`foundry/libfoundry_ops.so`) uses only the
LibTorch Stable ABI (C shims, target torch 2.14, `MIN_TORCH` in `setup.py`) and
no Python C API: it registers torch custom ops that `foundry/ops.py` calls
through `torch.ops.foundry`. One wheel therefore loads on every CPython >= 3.10,
on torch 2.14 and every later torch with the same CUDA major (it links
`libcudart.so.<major>`). Wheels are built once per CUDA major and architecture,
tagged `py3-none-manylinux_2_28_x86_64` and `py3-none-manylinux_2_28_aarch64`
(Grace: GH200, GB200), compiled against a torch of the target minor (2.14.x),
and declare `Requires-Dist: torch>=2.14` with no upper bound.

- **Architectures** (`BUILD_ARCHES` at the top of the workflow): each wheel is
  built natively on a GitHub-hosted runner of its architecture, x86_64 on
  `ubuntu-latest` in `pytorch/manylinux2_28-builder:cuda<X.Y>` and aarch64 on
  `ubuntu-24.04-arm` in `pytorch/manylinuxaarch64-builder:cuda<X.Y>`. Both
  wheels of a CUDA major share its version and its index; pip picks the one
  matching the machine.

- **The first CUDA of `BUILD_CUDAS`** (top of the workflow) goes to PyPI with
  the plain version.
- **Other CUDA majors** are built with a local version `X.Y.Z+cuNNN` so the
  file names do not collide; PyPI rejects local versions.
- **Every wheel** is attached to the GitHub Release and listed in the index of
  its CUDA, `https://foundry-org.github.io/foundry/whl/<cuda>/` (PEP 503, on
  the `gh-pages` branch; the links point at the Release assets with their
  sha256). The per-torch indexes `whl/<cuda>/torch<A.B>/` of 0.1.0rc2-rc5 stay
  as they are.
- The **sdist** goes to PyPI and to the GitHub Release. It contains the native
  sources and the vendored Boost headers.

| Release line | Build torch | Requires | Index | CPython | Platform |
|---|---|---|---|---|---|
| 0.1.1 and later | 2.14.1, cu130 | `torch>=2.14` | PyPI, `whl/cu130/` | >= 3.10 (one `py3-none` wheel per platform) | manylinux_2_28 x86_64, aarch64 |
| 0.1.0 | 2.14.1, cu130 | `torch>=2.14` | PyPI, `whl/cu130/` | >= 3.10 (one `py3-none` wheel) | manylinux_2_28 x86_64 |
| 0.1.0rc2-rc5 | 2.14.1 / 2.13.0, cu130 | `torch==` build torch | PyPI / `whl/cu130/torch2.13/` | 3.10-3.13 | manylinux_2_28 x86_64 |

SGLang depends on `foundry-core>=0.1.0,<0.2`, and its CI installs that range from PyPI, so every release of this line
reaches it at once: run SGLang's `--cuda-graph-persistence` test files with the new wheel before tagging.
A torch bump in SGLang needs no foundry-core release; run the smoke checklist
below on the new torch. Raising the stable-ABI target (`MIN_TORCH`) drops
support for older torch and needs a new minor line. Keep the table above, the
README installation table and `RELEASE.md` in sync with `BUILD_CUDAS`.

## One-time setup

### PyPI trusted publisher

The workflow uploads with [trusted publishing](https://docs.pypi.org/trusted-publishers/)
(OIDC), so no API token is stored in GitHub. Before the first release the
`foundry-core` project does not exist yet, so register a **pending
publisher**: log in to PyPI, open *Your account > Publishing > Add a new
pending publisher > GitHub*, and enter:

| Field | Value |
|---|---|
| PyPI project name | `foundry-core` |
| Owner | `foundry-org` |
| Repository name | `foundry` (the repository the tag is pushed to; use `foundry-priv` if releasing from there) |
| Workflow name | `release.yml` |
| Environment name | `pypi` |

After the first successful upload the pending publisher becomes a normal
publisher of the project (*Manage project > Publishing*). Add other
maintainers as project owners there.

### GitHub Pages for the wheel indexes

The `index` job pushes the per-pair indexes to the `gh-pages` branch (created
on the first release). Once, in *Settings > Pages*, set the source to *Deploy
from a branch*, branch `gh-pages`, folder `/ (root)`. The indexes are then
served at `https://<owner>.github.io/<repo>/whl/`. The branch holds only HTML
and `whl/manifest.json` (one entry per released wheel, accumulated across
releases); the wheels stay on the GitHub Releases.

### GitHub environment

In the repository: *Settings > Environments > New environment*, name it
`pypi`. Recommended: add required reviewers (the PyPI upload then waits for
approval) and a deployment branch/tag rule allowing tags `v*`. The release job
creates the GitHub Release with the workflow's `GITHUB_TOKEN`
(`contents: write`, granted in the workflow), so Actions must be allowed to
create releases (the default for a repository).

## Release checklist

1. **Vendor Boost** (once, and again when bumping Boost). On any Linux or macOS
   machine with curl and a C++ compiler:

   ```bash
   tools/release/vendor_boost.sh            # pinned Boost 1.90.0, SHA-256 checked
   git add third_party/boost
   git commit -m "[build] Vendor Boost 1.90.0 headers"
   ```

   The script builds `bcp`, copies the header subset Foundry includes, runs a
   header-only compile-and-link check and rewrites `third_party/boost/README.md`.
   The workflow fails early when `third_party/boost/boost/version.hpp` is
   missing. Another Boost: `BOOST_VERSION=1.92.0 BOOST_SHA256=<sha256> tools/release/vendor_boost.sh`
   (the checksum is published at
   `https://archives.boost.io/release/<ver>/source/boost_<ver_>.tar.bz2.json`).

2. **Bump the version** in `pyproject.toml` (`[project] version`), add the
   `RELEASE.md` section, and update `BUILD_CUDAS` / the tables if a CUDA
   major is added.

3. **Validate on a GPU host** before tagging. With docker:

   ```bash
   tools/release/build_wheel.sh --docker --python 3.12 --torch 2.14.1 --cuda cu130
   FOUNDRY_DOCKER_GPUS=all tools/release/build_wheel.sh --docker --python 3.12   # smoke against the real driver
   ```

   The script runs inside `pytorch/manylinux2_28-builder:cuda13.0`
   (`pytorch/manylinuxaarch64-builder:cuda13.0` on an aarch64 host), exactly as
   CI does, and leaves the repaired wheel of the host's architecture in
   `wheelhouse/`. Build and check the other architecture on a host of that
   architecture (or rely on the workflow's build of it). Then install that
   wheel into an SGLang venv with the same torch and run a recipe SAVE / LOAD
   (`recipe/sglang/`), which exercises `libcuda_hook.so` preloading from the
   installed package.

4. **Dry run on GitHub** (optional): *Actions > release > Run workflow* on the
   release branch with `publish = no`. It builds the sdist and all wheels and
   uploads them as workflow artifacts without publishing.

5. **Tag and push**:

   ```bash
   git tag v0.1.0rc2        # a pre-release: PEP 440 `0.1.0rc2`, the tag must equal `v` + the pyproject version
   git push pub v0.1.0rc2   # the remote that holds the trusted-publisher repo
   ```

   The plan job checks that the tag equals `v<pyproject version>`. Then:
   sdist, wheels (each repaired, checked and smoke-tested), the PyPI upload of
   the PyPI-pair wheels + sdist (waits for the `pypi` environment approval if
   configured), the GitHub Release `v0.1.0` with every wheel and the sdist
   attached, and the index update on `gh-pages`.

6. **Verify** in a fresh venv:

   ```bash
   pip install "torch==2.14.1" --index-url https://download.pytorch.org/whl/cu130
   pip install foundry-core==<version>   # must print "Requirement already satisfied: torch>=2.14"
   python -c "import foundry, foundry.integration.sglang.api as a; print(foundry.__version__, a.INTEGRATION_API_VERSION)"
   # the same wheel next to every newer torch release (and the newest nightly): see
   # "New torch release" below
   ```

## New torch release

No rebuild: the published wheel must keep working. Per new torch minor (and
before SGLang moves its pin), in a fresh venv with that torch (cu13x):

1. `pip install foundry-core==<current>`: pip must leave torch untouched
   (`Requirement already satisfied: torch>=2.14`); a torch older than 2.14
   must be refused at import (`foundry.ops needs torch >= 2.14`).
2. From a checkout, with the tests copied out of the tree so the installed
   package is imported (`foundry.__file__` in site-packages):
   `pytest tests/unit tests/core` on 1 GPU (includes the SAVE / LOAD
   round trips with RNG, cuBLAS and the RNG pool, and `test_rng_default_pool`).
3. One SGLang SAVE / LOAD row on that torch (1 GPU) once SGLang supports it.
4. If something fails, it is a torch behaviour change, not an ABI break (the
   stable C shims are versioned): the Python-level dependencies are
   `torch.cuda.CUDAGraph(keep_graph=True)` + `capture_begin(pool=)` /
   `capture_end` / `raw_cuda_graph()` / `pool()`, `Generator.philox_state`,
   `torch.cuda.MemPool` / `use_mem_pool`, the `torch.cuda.memory_snapshot()`
   fields (`segment_pool_id`, `blocks[].state/size/requested_size/address`,
   `stream`), `torch.cuda.get_allocator_backend`, the `TORCH_CUBLAS_WORKSPACE_CACHE` and
   `TORCH_CUBLASLT_UNIFIED_WORKSPACE` semantics (cuBLAS workspace; the torch
   version branch is in `foundry/ops.py`, `preallocate_cublas_workspaces`), and
   `torch._dynamo.config.disable`. Fix it with a
   runtime capability check that raises "unsupported" where the behaviour is
   used, and release a patch version; do not add an upper bound.

A PyPI version can never be re-uploaded. If a published release is broken,
yank it on PyPI and release the next patch version.

## Extra CUDA majors

- **Permanent:** append `{"cuda": "cu128", "torch": "2.14.0"}` to
  `BUILD_CUDAS` (the torch must be of the stable-ABI target minor; the plan
  job checks it against `setup.py` `MIN_TORCH`). Every tagged release then
  also builds those wheels (local version `+cu128`), attaches them to the
  GitHub Release and lists them in `whl/cu128/`. The builder image is derived
  from the CUDA tag and the architecture (`cu128` uses
  `pytorch/manylinux2_28-builder:cuda12.8` and
  `pytorch/manylinuxaarch64-builder:cuda12.8`); add `"image": "..."` (x86_64)
  or `"image_aarch64": "..."` to the entry to override it.
- **One-off:** *Run workflow* with `cuda = cu128`, `torch = 2.14.0`,
  `publish = yes`. Only that CUDA is built; it skips PyPI, uploads to the
  GitHub Release of `v<pyproject version>` (creating it if needed) and adds
  its index.

Users select the CUDA with its index, or install a wheel by URL:

```bash
pip install "foundry-core==0.1.0" --extra-index-url https://foundry-org.github.io/foundry/whl/cu128/
pip install "https://github.com/foundry-org/foundry/releases/download/v0.1.0/foundry_core-0.1.0+cu128-py3-none-manylinux_2_28_x86_64.whl"
```

## What the wheel build checks

`tools/release/build_wheel.sh` (CI and local) builds from a clean copy of the
tree with `FOUNDRY_WHEEL_BUILD=1 FOUNDRY_REQUIRE_VENDORED_BOOST=1` and then:

- `auditwheel repair --plat manylinux_2_28_<arch>` (`uname -m`), excluding `libtorch*`,
  `libc10*`, `libtorch_python`, `libcuda.so.1`, `libcudart*`, `libnvrtc*` (all
  provided by torch or the driver at runtime) and `libcuda_hook.so`, which must
  stay at `foundry/libcuda_hook.so` under that name because SGLang preloads it
  from there;
- fails if the wheel's `Requires-Dist: torch` pins the build torch (`==`) or
  `foundry/_build_info.py` lacks `STABLE_ABI_TARGET`;
- fails if `foundry/libcuda_hook.so`, `foundry/libfoundry_ops.so` or
  `foundry/ops.py` is missing, if the wheel is not `py3-none-manylinux` for the
  build architecture, if
  auditwheel grafted a renamed hook or a torch/CUDA/driver library, if either
  shared object has a Boost `DT_NEEDED`, if `libfoundry_ops.so` needs
  libpython / libtorch_python, uses a `Py*` or `at::`/`c10::`/`torch::` symbol,
  does not need `libcuda_hook.so` by that name, or lost its `$ORIGIN` RPATH;
- installs the wheel and the same torch into a clean venv and runs
  `import foundry, foundry.integration.sglang.api` and `import foundry.ops`.
  GitHub runners have no NVIDIA driver, so `libcuda.so.1` there is the CUDA
  toolkit stub (`lib64/stubs/libcuda.so`). That proves the loader resolves
  every library and the hook's driver-symbol table is complete, but it runs no
  CUDA; step 3 of the checklist covers that.
