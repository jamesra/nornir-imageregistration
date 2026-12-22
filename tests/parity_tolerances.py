"""Absolute and relative tolerances for GPU-versus-host parity assertions.

Each value is defined here once. PROVISIONAL: no measurement of the real GPU-to-host deviation backs
these numbers yet. A measurement that settles them: the maximum |device - host| of each parity test's
inputs on the RTX 4500 Ada, run once per image; tighten a tier to a small multiple of that maximum.
"""

PARITY_ATOL_TIGHT = 1e-6  # PROVISIONAL, absolute, same units as the compared arrays; exact-arithmetic paths
PARITY_ATOL_FLOAT32 = 1e-5  # PROVISIONAL, absolute; float32 transform and interpolation round-off
PARITY_ATOL_LOOSE = 1e-4  # PROVISIONAL, absolute; chained float32 operations
PARITY_ATOL_LOOSEST = 1e-3  # PROVISIONAL, absolute; image-sized accumulations
PARITY_RTOL_LOOSE = 1e-4  # PROVISIONAL, relative to the host value
