"""The strip area assembled on the GPU is capped by a constant and by the CuPy pool limit."""
from nornir_imageregistration import mosaic_tileset


def test_a_large_request_is_capped_at_the_gpu_ceiling() -> None:
    """The host estimate (512 Mpx on srv) is cut to the GPU ceiling when no pool limit is set."""
    assert mosaic_tileset.gpu_strip_area_px(536_870_912) == mosaic_tileset.GPU_STRIP_AREA_PX == 134_217_728


def test_a_small_request_is_left_alone() -> None:
    """A section smaller than the ceiling is assembled in one strip as before."""
    assert mosaic_tileset.gpu_strip_area_px(20_000_000) == 20_000_000


def test_the_pool_limit_bounds_the_area_at_the_measured_bytes_per_pixel() -> None:
    """A 2 GiB pool holds 2 GiB / 24 B per pixel, below the ceiling; no limit set (0) does not bound it."""
    two_gib = 2 * 2 ** 30
    assert mosaic_tileset.gpu_strip_area_px(536_870_912, two_gib) == two_gib / mosaic_tileset.GPU_STRIP_BYTES_PER_PX
    assert mosaic_tileset.gpu_strip_area_px(536_870_912, 0) == mosaic_tileset.GPU_STRIP_AREA_PX
    assert mosaic_tileset.gpu_strip_area_px(536_870_912, 64 * 2 ** 30) == mosaic_tileset.GPU_STRIP_AREA_PX
