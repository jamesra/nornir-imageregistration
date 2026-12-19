__all__ = [
    'ComputationLib',
    'HasCupy',
    'HasCuVS',
    'HasCudaDevice',
    'UsingCupy',
    'GetActiveComputationLib',
    'SetActiveComputationLib',
    'NORNIR_COMPUTATIONAL_LIBRARY_ENV',
]

from enum import Enum
import logging
import multiprocessing
import multiprocessing.reduction
import os

import nornir_pools

# One-time setup so CUDA DLLs (e.g. curand64_*.dll) are found when CUDA_PATH is set.
# Windows does not search CUDA_PATH\bin or \bin\x64 by default; add them to the DLL search path.
def _add_cuda_bin_to_dll_path():
    cuda_path = os.environ.get("CUDA_PATH")
    if not cuda_path or not os.path.isdir(cuda_path):
        return
    try:
        add_dll = os.add_dll_directory
    except AttributeError:
        return
    for subdir in (os.path.join("bin", "x64"), "bin"):
        bin_dir = os.path.join(cuda_path, subdir)
        if os.path.isdir(bin_dir):
            try:
                add_dll(bin_dir)
            except OSError:
                pass

_logger = logging.getLogger(__name__)

# Process-local effective backend (``numpy`` / ``cupy``). Owned by Nornir; never mutates
# ``CUDA_VISIBLE_DEVICES`` (container / orchestrator may pin GPUs there).
NORNIR_COMPUTATIONAL_LIBRARY_ENV = 'NORNIR_COMPUTATIONAL_LIBRARY'
NORNIR_COMPUTATIONAL_LIBRARY_REQUESTED_ENV = 'NORNIR_COMPUTATIONAL_LIBRARY_REQUESTED'
NORNIR_POOL_WORKER_ENV = 'NORNIR_POOL_WORKER'

# True once ``SetActiveComputationLib(cupy, allow_in_child=True)`` opts this child process
# in to CuPy; the CUDA preload and pathfinder patch, skipped in children by default, then run.
_cupy_child_opt_in = False  # type: bool

# Set in a child created by ``os.fork`` (fork or forkserver start methods). Such a child
# may inherit CUDA driver state from its parent, so CuPy stays refused there even with the
# opt-in; only spawned children (a fresh interpreter, the only method on Windows) qualify.
_forked_child = False  # type: bool


def _mark_forked_child() -> None:
    global _forked_child
    _forked_child = True


_register_at_fork = getattr(os, 'register_at_fork', None)  # POSIX only; Windows has no fork
if _register_at_fork is not None:
    _register_at_fork(after_in_child=_mark_forked_child)


def _skip_cuda_setup_in_child() -> bool:
    """True in a multiprocessing child that has not opted in to CuPy."""
    return multiprocessing.parent_process() is not None and not _cupy_child_opt_in


def _set_effective_computational_library_env(value: str) -> None:
    os.environ[NORNIR_COMPUTATIONAL_LIBRARY_ENV] = value


def _ensure_cuda_toolkit_env() -> None:
    """Point CuPy's pathfinder at the container CUDA toolkit when unset.

    Avoids the canary subprocess (``python -m cuda.pathfinder...``) that can fail
    when fork-pool workers are starting or when the debugger wraps ``sys.executable``.
    """
    if not os.environ.get('CUDA_PATH') and not os.environ.get('CUDA_HOME'):
        for candidate in ('/usr/local/cuda', '/usr/local/cuda-13', '/usr/local/cuda-13.1'):
            if os.path.isdir(candidate):
                os.environ['CUDA_PATH'] = candidate
                break
    cuda_path = os.environ.get('CUDA_PATH') or os.environ.get('CUDA_HOME')
    if cuda_path and os.path.isdir(cuda_path):
        lib64 = os.path.join(cuda_path, 'lib64')
        if os.path.isdir(lib64):
            prev = os.environ.get('LD_LIBRARY_PATH', '')
            if lib64 not in prev.split(':'):
                os.environ['LD_LIBRARY_PATH'] = (
                    f"{lib64}:{prev}" if prev else lib64
                )
    _add_cuda_bin_to_dll_path()
    _patch_pathfinder_canary_subprocess()
    _preload_cuda_runtime_libs()


_cuda_runtime_preloaded = False  # type: bool
_pathfinder_canary_patched = False  # type: bool


def _patch_pathfinder_canary_subprocess() -> None:
    """Replace cuda-pathfinder's canary subprocess with in-process library lookup.

    The canary runs ``python -m cuda.pathfinder...`` which often returns empty
    stdout under debugpy or when the debugger wraps ``sys.executable``.
    """
    global _pathfinder_canary_patched
    if _pathfinder_canary_patched:
        return
    if _skip_cuda_setup_in_child():
        return
    try:
        import functools
        from cuda.pathfinder._dynamic_libs import load_nvidia_dynamic_lib as pf_mod
        from cuda.pathfinder._dynamic_libs.lib_descriptor import LIB_DESCRIPTORS
        from cuda.pathfinder._dynamic_libs.platform_loader import LOADER
        from cuda.pathfinder._dynamic_libs.search_steps import SearchContext, find_via_ctk_root

        @functools.cache
        def _resolve_inprocess(libname: str, *, timeout: float = 10.0) -> str | None:
            desc = LIB_DESCRIPTORS.get(libname)
            if desc is None:
                return None
            loaded = LOADER.check_if_already_loaded_from_elsewhere(desc, False)
            if loaded is not None:
                return str(loaded.abs_path)
            ctk_root = os.environ.get('CUDA_PATH') or os.environ.get('CUDA_HOME')
            if ctk_root and os.path.isdir(ctk_root):
                find = find_via_ctk_root(SearchContext(desc), ctk_root)
                if find is not None:
                    return str(find.abs_path)
            loaded = LOADER.load_with_system_search(desc)
            if loaded is not None:
                return str(loaded.abs_path)
            return None

        canary = getattr(pf_mod, '_resolve_system_loaded_abs_path_in_subprocess', None)
        if canary is None:
            # cuda-pathfinder 1.10 dropped this private hook (1.7.63 failed every import on build2, 2026-12-14):
            # nothing to patch, so keep its own lookup.
            _pathfinder_canary_patched = True
            return
        canary.cache_clear()
        pf_mod._resolve_system_loaded_abs_path_in_subprocess = _resolve_inprocess
        try:
            import cuda.pathfinder._headers.find_nvidia_headers as _hdr_mod
            _hdr_mod._resolve_system_loaded_abs_path_in_subprocess = _resolve_inprocess
        except ImportError:
            pass
        _pathfinder_canary_patched = True
    except ImportError:
        pass


def _preload_cuda_runtime_libs() -> None:
    """Load ``cudart``/``curand`` in-process via ``CUDA_PATH`` (no canary subprocess).

    cuda-pathfinder's canary probe (``python -m cuda.pathfinder...``) can return empty
    stdout under debugpy or when fork-pool workers are starting. Preloading here
    satisfies CuPy's dynamic-library search without that subprocess.
    """
    global _cuda_runtime_preloaded
    if _cuda_runtime_preloaded:
        return
    if _skip_cuda_setup_in_child():
        return
    if not (os.environ.get('CUDA_PATH') or os.environ.get('CUDA_HOME')):
        return
    try:
        from cuda.pathfinder._dynamic_libs.load_nvidia_dynamic_lib import (
            load_nvidia_dynamic_lib,
        )
        load_nvidia_dynamic_lib('cudart')
        for libname in ('curand', 'cublas', 'cusparse', 'nvrtc'):
            try:
                load_nvidia_dynamic_lib(libname)
            except Exception:
                pass
        _cuda_runtime_preloaded = True
    except Exception:
        pass


class ComputationLib(Enum):
    numpy = 0
    cupy = 1

_has_cupy = False  # type: bool
_has_cuvs = False  # type: bool
_cupy_runtime_probed = False  # type: bool
_cupy_runtime_ok = False  # type: bool  # result of the one ``_probe_cupy_runtime`` run

# True while CuPy is the active backend only because it imported (nothing requested a
# backend). The first backend query then checks that a CUDA device answers; see
# ``_verify_default_cupy``.
_default_cupy_unverified = False  # type: bool

# Cached answer of ``HasCudaDevice``: device count (None until asked) and a log-friendly detail.
_cuda_device_count = None  # type: int | None
_cuda_device_probe_result = ''  # type: str

# If we are in a child process, we use numpy, GPU processing currently runs on a single process
_active_lib = None if multiprocessing.parent_process() is None else ComputationLib.numpy # type: ComputationLib | None

_env_lib = os.environ.get(NORNIR_COMPUTATIONAL_LIBRARY_ENV, '').strip().lower()
if _env_lib == 'numpy':
    _active_lib = ComputationLib.numpy if _active_lib is None else _active_lib
elif _env_lib == 'cupy' and _active_lib is None:
    _active_lib = ComputationLib.cupy

if multiprocessing.parent_process() is not None:
    _active_lib = ComputationLib.numpy

_ensure_cuda_toolkit_env()

try:
    import cupy as cp
    _has_cupy = True
    _default_cupy_unverified = _active_lib is None
    _active_lib = ComputationLib.cupy if _active_lib is None else _active_lib
    # cupyx.scipy.spatial.distance.cdist checks the same imports (cuvs.distance.pairwise_distance
    # or legacy pylibraft.distance). Neighbors-only cuvs (e.g. brute_force) is not enough.
    # Import-only probe; does not touch the CUDA runtime (fork-safe until GPU ops run).
    if _has_cupy and _active_lib == ComputationLib.cupy:
        _has_cuvs = False
        try:
            import cuvs.distance as _cuvs_distance  # type: ignore[reportMissingImports]
            getattr(_cuvs_distance, "pairwise_distance")
            _has_cuvs = True
        except (ImportError, AttributeError):
            try:
                import pylibraft.distance as _pylibraft_distance  # type: ignore[reportMissingImports]
                getattr(_pylibraft_distance, "pairwise_distance")
                _has_cuvs = True
            except (ImportError, AttributeError):
                _has_cuvs = False
except ModuleNotFoundError:
    cp = None
    _has_cupy = False
    _active_lib = ComputationLib.numpy if _active_lib is None else _active_lib
except ImportError:
    cp = None
    _has_cupy = False
    _active_lib = ComputationLib.numpy if _active_lib is None else _active_lib


def _reduce_cupy_array_to_host(array):
    """Pickle a CuPy array as its NumPy copy.

    Pool workers always run NumPy (``ConfigureForkPoolWorker``) and must never open a CUDA
    context, so whatever a CuPy session sends them, such as a tile whose grid transform holds
    device points, arrives as host arrays. This is what lets GPU sessions hand CPU-bound work
    (tile prewarp) to the process pools instead of running it serially.
    """
    import numpy
    return numpy.asarray, (array.get(),)


if cp is not None:
    multiprocessing.reduction.ForkingPickler.register(cp.ndarray, _reduce_cupy_array_to_host)


def _probe_cupy_runtime() -> bool:
    """Exercise required CUDA libs once; fall back to NumPy on failure.

    Deferred until CuPy is explicitly selected so fork-based CPU pools do not
    inherit a parent CUDA context initialized at import time.
    """
    global _active_lib, _cupy_runtime_probed, _cupy_runtime_ok, _cuda_runtime_preloaded, _pathfinder_canary_patched

    if _cupy_runtime_probed:
        # A failed probe stays failed: a second CuPy request must not switch to CuPy.
        if not _cupy_runtime_ok:
            _active_lib = ComputationLib.numpy
        return _cupy_runtime_ok and _active_lib == ComputationLib.cupy

    _cupy_runtime_probed = True
    if not _has_cupy or cp is None:
        return False

    _ensure_cuda_toolkit_env()

    last_exc: BaseException | None = None
    for attempt in (1, 2):
        _preload_cuda_runtime_libs()
        try:
            device_count = int(cp.cuda.runtime.getDeviceCount())
            if device_count < 1:
                raise RuntimeError("CuPy probe found zero CUDA devices")
            if not _cuda_runtime_preloaded:
                x = cp.ones((2, 2), dtype=cp.float32)
                if float(x.sum()) < 1.0:
                    raise RuntimeError("CuPy probe array sum unexpected")
            _cupy_runtime_ok = True
            return True
        except Exception as exc:
            last_exc = exc
            if attempt == 1:
                _pathfinder_canary_patched = False
                _cuda_runtime_preloaded = False
                continue
            break

    _active_lib = ComputationLib.numpy
    return False


def _verify_default_cupy() -> None:
    """Keep the import-time default of CuPy only if a CUDA device answers.

    Runs once, on the first backend query, when CuPy imported and nothing requested a
    backend (no ``NORNIR_COMPUTATIONAL_LIBRARY``, no ``SetActiveComputationLib``). It is
    deferred past import so importing the package never initializes CUDA. Without a
    device (no driver, ``CUDA_VISIBLE_DEVICES=-1``) the process falls back to NumPy with
    one warning. An explicit CuPy request skips this check, so there a missing device
    still fails on first use.
    """
    global _active_lib, _default_cupy_unverified
    _default_cupy_unverified = False
    if _active_lib != ComputationLib.cupy or HasCudaDevice():
        return
    _active_lib = ComputationLib.numpy
    _logger.warning(
        "CuPy is installed but no CUDA device answered (%s); using the NumPy backend. "
        "Set NORNIR_COMPUTATIONAL_LIBRARY=numpy to skip this check.", _cuda_device_probe_result)


def HasCudaDevice() -> bool:
    """Return True if CuPy imports and the CUDA runtime reports at least one device.

    ``HasCupy`` only says the package imports; in a container without a GPU driver, or
    with ``CUDA_VISIBLE_DEVICES=-1``, CuPy imports but every CUDA call fails. This asks
    ``cudaGetDeviceCount`` once per process and caches the answer. That initializes the
    CUDA driver, so never call it from a forked pool worker. Use it as a test skip guard
    for code that needs a real device.
    """
    global _cuda_device_count, _cuda_device_probe_result
    if _cuda_device_count is None:
        _cuda_device_count = 0
        if cp is None:
            _cuda_device_probe_result = "CuPy not importable"
        else:
            try:
                _cuda_device_count = int(cp.cuda.runtime.getDeviceCount())
                _cuda_device_probe_result = f"{_cuda_device_count} CUDA devices"
            except (RuntimeError, ImportError, OSError) as exc:  # CUDARuntimeError is a RuntimeError
                _cuda_device_probe_result = f"{type(exc).__name__}: {exc}"
    return _cuda_device_count > 0


def ConfigureForkPoolWorker() -> None:
    """Force NumPy backend in fork-based pool workers.

    Fork-server workers inherit the server's ``_active_lib`` (often CuPy) without
    re-running module import. Registered below as a ``nornir_pools`` worker-init hook,
    so ``nornir_pools.init_pool_process`` runs it and tile/transform work never
    triggers CUDA in a forked worker.

    Does not modify ``NORNIR_COMPUTATIONAL_LIBRARY`` (the build's requested
    backend); marks the worker with ``NORNIR_POOL_WORKER=1`` instead.
    """
    global _active_lib, _default_cupy_unverified
    if multiprocessing.parent_process() is None:
        return
    _active_lib = ComputationLib.numpy
    _default_cupy_unverified = False
    os.environ[NORNIR_POOL_WORKER_ENV] = '1'


# nornir_pools sits below this package, so it cannot import this function; it runs the hook instead
# (docs/decisions/0001-pools-worker-init-hook.md).
nornir_pools.register_worker_init(ConfigureForkPoolWorker)


def HasCuVS() -> bool:
    """Return True if the GPU distance stack needed by cupyx ``cdist`` is available.

    Matches ``cupyx.scipy.spatial.distance`` soft dependencies: ``cuvs.distance``
    or legacy ``pylibraft.distance``. CuPy must be active.

    GPU ``cdist`` uses this stack whenever inputs are CuPy. Nearest-neighbor
    search is gated separately in ``nearest_neighbor`` (``cKDTree`` below 4096
    points) because CuVS brute-force is O(N²) in 2D.

    :return: True if pairwise distance primitives are importable, False otherwise.
    """
    return _has_cupy and _has_cuvs

def HasCupy() -> bool:
    """Return True if the cupy package is available on this system.

    :return: True if cupy can be imported, False otherwise.
    """
    return _has_cupy

def UsingCupy() -> bool:
    """Return True if the active computation library is cupy.

    :return: True when active lib is cupy, False when numpy.
    """
    if _default_cupy_unverified:
        _verify_default_cupy()
    return _active_lib == ComputationLib.cupy

def TryInitCupyContext() -> bool:
    """Initialize the CuPy GPU context so later calls do not block on first use.

    Useful to avoid timeouts in tests. No-op when not using CuPy.

    :return: True if CuPy is active and context was used, False otherwise.
    :raises Exception: Propagated from CuPy/CUDA if GPU initialization or allocations fail.
    """

    if UsingCupy():
        if cp is None:
            return False
        if not _probe_cupy_runtime():
            return False
        result = cp.random.random((2, 2))
        result = cp.array((1, 2, 3))
        return True

    return False


def SetActiveComputationLib(lib: ComputationLib, *, allow_in_child: bool = False) -> None:
    """Set the active computation backend (numpy or cupy).

    Updates ``NORNIR_COMPUTATIONAL_LIBRARY`` for this process only. Does not
    modify ``CUDA_VISIBLE_DEVICES``; GPU visibility remains under container /
    orchestrator control.

    Multiprocessing children run NumPy and refuse CuPy unless ``allow_in_child`` is
    True. That opt-in is for workers of a **spawn**-context pool (e.g. GPU pair workers
    sharing one device): the child then does the CUDA runtime preload and pathfinder
    patch the main process does at import. A child created by ``fork`` / ``forkserver``
    is still refused, since it may inherit the parent's CUDA state.

    :param lib: ComputationLib.numpy or ComputationLib.cupy.
    :param allow_in_child: Permit CuPy in a spawned multiprocessing child.
    :raises ModuleNotFoundError: If cupy is requested but not available.
    :raises RuntimeError: If cupy is requested from a child process without
        ``allow_in_child``, or from a forked child.
    """
    global _active_lib, _cupy_runtime_probed, _cupy_child_opt_in, _default_cupy_unverified

    _default_cupy_unverified = False  # an explicit choice replaces the import-time default

    if lib == ComputationLib.cupy and not _has_cupy:
        raise ModuleNotFoundError("Cupy is not available")

    if lib == ComputationLib.cupy and multiprocessing.parent_process() is not None:
        if not allow_in_child:
            raise RuntimeError("Cupy untested in a child process; pass allow_in_child=True "
                               "from a spawn-context worker to opt in")
        if _forked_child:
            raise RuntimeError("Cupy refused in a forked child process (it may inherit the "
                               "parent's CUDA state); use a spawn-context pool")
        _cupy_child_opt_in = True

    if lib == ComputationLib.cupy:
        if _cupy_runtime_probed and _active_lib == ComputationLib.cupy:
            _set_effective_computational_library_env('cupy')
            return

        _ensure_cuda_toolkit_env()
        _active_lib = ComputationLib.cupy
        if not _probe_cupy_runtime():
            _active_lib = ComputationLib.numpy
            _set_effective_computational_library_env('numpy')
            _logger.warning(
                "CuPy runtime probe failed; using NumPy backend "
                "(NORNIR_COMPUTATIONAL_LIBRARY=%r, CUDA_VISIBLE_DEVICES=%r). "
                "Assemble will use TilesToImageParallel (CPU) instead of GPU TilesToImage. "
                "Nornir does not modify CUDA_VISIBLE_DEVICES; fix GPU visibility in the "
                "container or shell if CuPy was requested.",
                os.environ.get(NORNIR_COMPUTATIONAL_LIBRARY_ENV),
                os.environ.get('CUDA_VISIBLE_DEVICES'))
            return
        _set_effective_computational_library_env('cupy')
        return

    _active_lib = lib
    _set_effective_computational_library_env('numpy')


def GetActiveComputationLib() -> ComputationLib:
    """Return the currently active computation library (numpy or cupy).

    :return: ComputationLib.numpy or ComputationLib.cupy.
    """
    if _default_cupy_unverified:
        _verify_default_cupy()
    return _active_lib # type: ignore
