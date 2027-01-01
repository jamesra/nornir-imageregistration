"""Absolute and relative tolerances for GPU-versus-host parity assertions.

Each value is defined here once. Source of every value: 100 times the larger of (a) the maximum |device - host|
measured per tier and (b) the round-off floor np.finfo(dtype).eps times the largest compared value, rounded up to
one significant figure, and never looser than the value the tier had before (James, 2027-01-01: "about 100x the
measured maximum").

Measured 2027-01-01 on the RTX 4500 Ada (CUDA compute capability 8.9, CuPy 14.2.0, cuvs and pylibraft installed),
the seven parity test files (test_cuvs_and_nearest_neighbor, test_gpu_component_host_only_worker,
test_grid_inverse_integer_query_gpu, test_one_way_rbf_gpu_host_parity, transforms/test_cpu_gpu_controlpoint_parity,
transforms/test_linear_nd_cupy_fallback, test_assemble_gpu_threaded): every np.testing.assert_allclose recorded,
51 tests passing, in three runs. Per tier, the maximum measured |device - host| and the round-off floor:

    tier     before  measured max  floor (eps x largest value)        value now
    TIGHT    1e-6    1.4e-14       2.0e-13 (float64, 893 px)          2e-11
    FLOAT32  1e-5    0.0           8.9e-8  (float32, 0.75)            9e-6
    LOOSE    1e-4    1.1e-13       2.2e-13 (float64, 999 px)          3e-11
    LOOSEST  1e-3    1.1e-13       1.1e-4  (float32, 950 px)          1e-3 (the floor x 100 is looser, so it stays)
    RTOL     1e-4    0.0           1.2e-7  (float32, relative)        2e-5

One card and one CuPy version were measured. Build2's srv has the same card. A different GPU or CuPy version may
need these values re-measured; rerun the seven files and record the maxima the same way.
"""

PARITY_ATOL_TIGHT = 2e-11  # absolute, px; float64 transform paths
PARITY_ATOL_FLOAT32 = 9e-6  # absolute, same units as the compared arrays; mixes float32 and float64 comparisons
PARITY_ATOL_LOOSE = 3e-11  # absolute, px; float64 chained transforms
PARITY_ATOL_LOOSEST = 1e-3  # absolute, px; float32 distance values up to about 950 px
PARITY_RTOL_LOOSE = 2e-5  # relative to the host value; float32
