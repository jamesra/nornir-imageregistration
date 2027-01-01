"""Absolute and relative tolerances for GPU-versus-host parity assertions.

Each value is defined here once. Values are unchanged; the measurement below is their source of evidence.

Measured 2027-01-01 on the RTX 4500 Ada (CUDA compute capability 8.9, CuPy 14.2.0, cuvs and pylibraft installed),
three runs of the seven parity test files, every np.testing.assert_allclose recorded (52 assertions per run):
the maximum |device - host| was exactly 0.0 for 23 of 27 distinct assertions and at most 1.14e-13 for the rest
(tests/transforms/test_linear_nd_cupy_fallback.py: 1.14e-13; test_one_way_rbf_gpu_host_parity.py: 7.1e-14;
test_gpu_component_host_only_worker.py: 1.4e-14). Every tier below is therefore at least 1e7 times looser than the
deviation seen on this GPU. The values stay loose on purpose until a second GPU or CuPy version has been measured.
PROVISIONAL: a tier can be tightened to a small multiple of np.finfo(float64).eps times the coordinate scale
(about 1e3 px) once another GPU host has been run; tightening without that risks failures on other GPUs.
"""

PARITY_ATOL_TIGHT = 1e-6  # PROVISIONAL, absolute, same units as the compared arrays; exact-arithmetic paths
PARITY_ATOL_FLOAT32 = 1e-5  # PROVISIONAL, absolute; float32 transform and interpolation round-off
PARITY_ATOL_LOOSE = 1e-4  # PROVISIONAL, absolute; chained float32 operations
PARITY_ATOL_LOOSEST = 1e-3  # PROVISIONAL, absolute; image-sized accumulations
PARITY_RTOL_LOOSE = 1e-4  # PROVISIONAL, relative to the host value
