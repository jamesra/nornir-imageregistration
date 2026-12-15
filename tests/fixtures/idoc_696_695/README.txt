IDoc 696/695 section 016 downsample: a pair where log polar locks onto a wrong angle.

Center section for the source volume is 693. Section 696 is mapped (moving) and registers into section 695
(control / target). Blob and Mask images, as AlignSections registers them.

Log polar returns about 0 deg (or 174 deg flipped) with a confident angle peak (ratio 2.23), so its ambiguity
fallback never runs; the true rotation is about -97 deg (263 deg), found by a brute-force sweep (masked NCC r 0.35
against 0.09). James, q001990: check the finished log-polar pose and fall back to brute force when it scores low.

Files copied from the RC2 IDoc pipeline test output (TestIDocBuild, 2026-12-13).
