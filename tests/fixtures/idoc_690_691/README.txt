IDoc 690/691 section 016 downsample used for rotate-translate regression tests.

Center section for the source volume is 693. Section 690 is mapped (moving) and
registers into section 691 (control / target).

Files copied from IDocBuildTestBootstrapDebugging repro output. The bundled
StosBrute16 .stos file is the brute-force pipeline reference transform.

The bundled StosBrute16 transform (0.87 deg) is not the true pose of these images (checked 2026-12-14):
score_stos gives it masked NCC -0.006 with a misaligned overlay, while the RC2 IDoc pipeline pose (81.13 deg)
scores 0.133 and lines up. It stays as a starting transform for the refine tests; angle tests should not
treat it as ground truth.
