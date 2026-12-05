"""How ImageParamToImageArray / ImageParamToNumpyImageArray attach shared memory and memmap metadata.

Pool workers receive :class:`Shared_Mem_Metadata` or :class:`memmap_metadata` instead of pickled arrays
and attach through these two converters, so both must give the same view: the creator's values, its
read-only setting, and (for shared memory) a registry entry whose finalizer closes the handle when the
view is dropped.
"""

from __future__ import annotations

import gc
import weakref
from collections.abc import Callable, Iterator
from multiprocessing.shared_memory import SharedMemory
from unittest import mock

import nornir_imageregistration
import numpy as np
import pytest
from nornir_imageregistration.core import _core
from nornir_imageregistration.mmap_metadata import memmap_metadata

_CONVERTERS = pytest.mark.parametrize(
    "convert",
    (nornir_imageregistration.ImageParamToImageArray, nornir_imageregistration.ImageParamToNumpyImageArray),
    ids=("ImageParamToImageArray", "ImageParamToNumpyImageArray"))


def _registry() -> dict:
    """The module-level record of shared memory handles this process holds."""
    return getattr(_core, "__known_shared_memory_allocations")


def _release(meta: nornir_imageregistration.Shared_Mem_Metadata | memmap_metadata) -> None:
    """Drop views, unlink the block or file, and close the creator's handle."""
    gc.collect()
    nornir_imageregistration.unlink_shared_memory(meta)
    if isinstance(meta, nornir_imageregistration.Shared_Mem_Metadata) and meta.shared_memory is not None:
        meta.shared_memory.close()


@pytest.fixture
def shared_block() -> Iterator[Callable[[bool], tuple]]:
    """Create 3x5 float32 shared memory blocks filled with 0..14; release them after the test."""
    created: list = []

    def make(read_only: bool) -> tuple:
        with mock.patch.object(_core, "_posix_dev_shm_avail_bytes", return_value=None):
            meta, array = nornir_imageregistration.create_shared_memory_array((3, 5), dtype=np.float32,
                                                                              read_only=read_only)
        assert isinstance(meta, nornir_imageregistration.Shared_Mem_Metadata)
        array[:] = np.arange(15, dtype=np.float32).reshape(3, 5)
        created.append(meta)
        return meta, array

    yield make
    for meta in created:
        _release(meta)


@pytest.fixture
def memmap_block() -> Iterator[Callable[[bool, type], tuple]]:
    """Create 4x6 file-backed memmaps filled with 0..23 (or 1000..1023 for 16-bit); remove them after the test."""
    created: list = []

    def make(read_only: bool, dtype: type = np.float32) -> tuple:
        with mock.patch.object(_core, "_posix_dev_shm_avail_bytes", return_value=0):
            meta, array = nornir_imageregistration.create_shared_memory_array((4, 6), dtype=dtype,
                                                                              read_only=read_only)
        assert isinstance(meta, memmap_metadata)
        assert isinstance(array, np.memmap)
        offset = 1000 if np.dtype(dtype) == np.uint16 else 0
        array[:] = (np.arange(24) + offset).reshape(4, 6).astype(dtype)
        array.flush()
        created.append(meta)
        return meta, array

    yield make
    for meta in created:
        _release(meta)


@_CONVERTERS
@pytest.mark.parametrize("read_only", (True, False))
def test_shared_memory_view_has_the_creators_values_and_write_flag(convert, shared_block, read_only: bool) -> None:
    meta, array = shared_block(read_only)
    view = convert(meta)
    assert isinstance(view, np.ndarray)
    assert view.dtype == np.float32
    assert view.shape == (3, 5)
    np.testing.assert_array_equal(view, array)
    assert view.flags.writeable is not read_only
    if not read_only:
        view[2, 4] = -1
        assert array[2, 4] == -1, "a writable view must write through to the shared block"
    del view, array


@_CONVERTERS
def test_shared_memory_dtype_argument_does_not_convert(convert, shared_block) -> None:
    """The block's own dtype wins; *dtype* is ignored for shared memory."""
    meta, array = shared_block(True)
    view = convert(meta, np.float64)
    assert view.dtype == np.float32
    np.testing.assert_array_equal(view, array)
    del view, array


@_CONVERTERS
def test_shared_memory_attach_registers_a_finalizer_tied_to_the_view(convert, shared_block) -> None:
    meta, array = shared_block(True)
    view = convert(meta)
    handle, finalizer = _registry()[meta.name]
    assert isinstance(handle, SharedMemory)
    assert handle is not meta.shared_memory, "the attach must open its own handle"
    assert isinstance(finalizer, weakref.finalize)
    peeked = finalizer.peek()
    assert peeked is not None, "the finalizer ran before the view was dropped"
    watched, func, args, _ = peeked
    assert watched is view
    assert func is nornir_imageregistration.close_shared_memory
    assert args == (handle,)
    del view, watched, peeked  # peek() returned a strong reference to the view
    gc.collect()
    assert not finalizer.alive, "dropping the view must run its finalizer"
    assert handle.buf is None, "the finalizer must close the attach handle"
    del array


@_CONVERTERS
@pytest.mark.parametrize("read_only", (True, False))
def test_memmap_view_has_the_creators_values_and_mode(convert, memmap_block, read_only: bool) -> None:
    meta, array = memmap_block(read_only)
    view = convert(meta)
    assert isinstance(view, np.memmap)
    assert view.dtype == np.float32
    assert view.shape == (4, 6)
    np.testing.assert_array_equal(view, array)
    assert view.flags.writeable is not read_only
    if not read_only:
        view[3, 5] = -7
        view.flush()
        assert array[3, 5] == -7, "an r+ view must write through to the file"
    del view, array


@_CONVERTERS
def test_memmap_with_its_own_dtype_stays_file_backed(convert, memmap_block) -> None:
    meta, array = memmap_block(False)
    view = convert(meta, np.float32)
    assert isinstance(view, np.memmap)
    view[0, 0] = 42
    view.flush()
    assert array[0, 0] == 42, "no dtype change means no copy"
    del view, array


@_CONVERTERS
def test_memmap_with_another_dtype_is_cast_not_scaled(convert, memmap_block) -> None:
    """Unlike an ndarray, a 16-bit memmap read as float is cast as-is, not scaled to 0..1."""
    meta, array = memmap_block(False, np.uint16)
    view = convert(meta, np.float32)
    assert view.dtype == np.float32
    np.testing.assert_array_equal(view, np.arange(1000, 1024, dtype=np.float32).reshape(4, 6))
    view[0, 0] = 5
    assert array[0, 0] == 1000, "a cast is a copy, not a view of the file"
    del view, array


@_CONVERTERS
@pytest.mark.parametrize("imageparam", (42, [[1, 2], [3, 4]], None), ids=("int", "list", "None"))
def test_unsupported_image_param_raises_value_error(convert, imageparam) -> None:
    with pytest.raises(ValueError, match="not a numpy array or image file"):
        convert(imageparam)
