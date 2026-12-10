## sdim: circuit sampler against DEM sampler

Run 2026-12-10T22:57:18 to 2026-12-10T23:02:57: AMD EPYC 9V74 80-Core Processor, 2 cores, 7641 MB, Python 3.12.3; load average 2.6/2.8/3.5 at the start and 4.1/3.5/3.6 at the end; 1 thread(s) per tool; timeout 300.0 s per cell.
- sdim: numba 0.68.1, numpy 2.5.5, pymatching 2.4.0, sdim 1.4.0 (checkout), sdim_commit 6c36dc8

Two-proportion z-tests of the circuit sampler (frame) against the DEM sampler: every detector's and observable's non-zero rate, every pair's joint non-zero rate and, for d <= 16, every non-zero value of every detector. `threshold` is the Bonferroni |z| for a family-wise level of 1e-3 over all `tests`; `mean z^2` is near 1 when the samplers agree. `resolution` is the standard error of the difference of a rate at the median rate, so differences of a few times it are detected.

| circuit | verdict | tests | max abs z | threshold | mean z^2 | shots each | median rate | resolution |
|---|---|---|---|---|---|---|---|---|
| repetition-L3-r3-d2-dep-p0.01 | agree | 54 | 2.42 | 4.28 | 1.06 | 1,000,000 | 0.0650 | 3.5e-04 |
| repetition-L3-r3-d2-biased10-p0.01 | agree | 54 | 4.15 | 4.28 | 2.76 | 1,000,000 | 0.0431 | 2.9e-04 |
| repetition-L3-r3-d2-dep1-p0.01 | agree | 54 | 2.84 | 4.28 | 1.28 | 1,000,000 | 0.0687 | 3.6e-04 |
| repetition-L3-r3-d3-dep-p0.01 | agree | 63 | 2.47 | 4.32 | 0.84 | 1,000,000 | 0.0715 | 3.6e-04 |
| repetition-L3-r3-d3-biased10-p0.01 | agree | 63 | 2.88 | 4.32 | 1.26 | 1,000,000 | 0.0435 | 2.9e-04 |
| repetition-L3-r3-d3-dep1-p0.01 | agree | 63 | 2.59 | 4.32 | 1.08 | 1,000,000 | 0.0736 | 3.7e-04 |
| repetition-L3-r3-d5-dep-p0.01 | agree | 81 | 3.13 | 4.37 | 1.33 | 1,000,000 | 0.0772 | 3.8e-04 |
| repetition-L3-r3-d5-biased10-p0.01 | agree | 81 | 2.69 | 4.37 | 1.07 | 1,000,000 | 0.0436 | 2.9e-04 |
| repetition-L3-r3-d5-dep1-p0.01 | agree | 81 | 2.22 | 4.37 | 0.79 | 1,000,000 | 0.0780 | 3.8e-04 |
| repetition-L3-r3-d7-dep-p0.01 | agree | 99 | 2.41 | 4.41 | 1.27 | 1,000,000 | 0.0797 | 3.8e-04 |
| repetition-L3-r3-d7-biased10-p0.01 | agree | 99 | 2.76 | 4.41 | 0.88 | 1,000,000 | 0.0439 | 2.9e-04 |
| repetition-L3-r3-d7-dep1-p0.01 | agree | 99 | 2.47 | 4.41 | 1.01 | 1,000,000 | 0.0803 | 3.8e-04 |
| repetition-L3-r3-d65537-dep-p0.01 | agree | 45 | 2.26 | 4.24 | 0.81 | 1,000,000 | 0.0861 | 4.0e-04 |
| repetition-L3-r3-d65537-biased10-p0.01 | agree | 45 | 2.25 | 4.24 | 1.11 | 1,000,000 | 0.0438 | 2.9e-04 |
| repetition-L3-r3-d65537-dep1-p0.01 | agree | 45 | 1.50 | 4.24 | 0.50 | 1,000,000 | 0.0868 | 4.0e-04 |
| repetition-L3-r3-d2147483629-dep-p0.01 | agree | 45 | 2.24 | 4.24 | 0.87 | 1,000,000 | 0.0861 | 4.0e-04 |
| repetition-L3-r3-d2147483629-biased10-p0.01 | agree | 45 | 2.36 | 4.24 | 1.20 | 1,000,000 | 0.0438 | 2.9e-04 |
| repetition-L3-r3-d2147483629-dep1-p0.01 | agree | 45 | 1.62 | 4.24 | 0.50 | 1,000,000 | 0.0868 | 4.0e-04 |
| rotated-L3-r3-d2-dep-p0.01 | agree | 350 | 2.65 | 4.68 | 1.02 | 1,000,000 | 0.1096 | 4.4e-04 |
| rotated-L3-r3-d2-biased10-p0.01 | agree | 350 | 2.81 | 4.68 | 0.83 | 1,000,000 | 0.0665 | 3.5e-04 |
| rotated-L3-r3-d2-dep1-p0.01 | agree | 350 | 2.63 | 4.68 | 0.84 | 1,000,000 | 0.1329 | 4.8e-04 |
| rotated-L3-r3-d3-dep-p0.01 | agree | 375 | 3.20 | 4.69 | 0.93 | 1,000,000 | 0.1260 | 4.7e-04 |
| rotated-L3-r3-d3-biased10-p0.01 | agree | 375 | 3.51 | 4.69 | 0.84 | 1,000,000 | 0.0675 | 3.5e-04 |
| rotated-L3-r3-d3-dep1-p0.01 | agree | 375 | 3.38 | 4.69 | 0.99 | 1,000,000 | 0.1489 | 5.0e-04 |
| rotated-L3-r3-d5-dep-p0.01 | agree | 425 | 3.08 | 4.72 | 0.86 | 1,000,000 | 0.1409 | 4.9e-04 |
| rotated-L3-r3-d5-biased10-p0.01 | agree | 425 | 3.94 | 4.72 | 0.89 | 1,000,000 | 0.0679 | 3.6e-04 |
| rotated-L3-r3-d5-dep1-p0.01 | agree | 425 | 2.76 | 4.72 | 1.05 | 1,000,000 | 0.1633 | 5.2e-04 |
| rotated-L3-r3-d7-dep-p0.01 | agree | 475 | 3.52 | 4.74 | 1.02 | 1,000,000 | 0.1474 | 5.0e-04 |
| rotated-L3-r3-d7-biased10-p0.01 | agree | 475 | 3.31 | 4.74 | 0.99 | 1,000,000 | 0.0684 | 3.6e-04 |
| rotated-L3-r3-d7-dep1-p0.01 | agree | 475 | 3.15 | 4.74 | 0.87 | 1,000,000 | 0.1702 | 5.3e-04 |
| rotated-L3-r3-d65537-dep-p0.01 | agree | 325 | 3.99 | 4.67 | 1.41 | 1,000,000 | 0.1657 | 5.3e-04 |
| rotated-L3-r3-d65537-biased10-p0.01 | agree | 325 | 2.50 | 4.67 | 0.86 | 1,000,000 | 0.0685 | 3.6e-04 |
| rotated-L3-r3-d65537-dep1-p0.01 | agree | 325 | 3.32 | 4.67 | 1.10 | 1,000,000 | 0.1900 | 5.5e-04 |
| rotated-L3-r3-d2147483629-dep-p0.01 | agree | 325 | 3.73 | 4.67 | 1.36 | 1,000,000 | 0.1655 | 5.3e-04 |
| rotated-L3-r3-d2147483629-biased10-p0.01 | agree | 325 | 3.67 | 4.67 | 1.05 | 1,000,000 | 0.0685 | 3.6e-04 |
| rotated-L3-r3-d2147483629-dep1-p0.01 | agree | 325 | 3.26 | 4.67 | 1.13 | 1,000,000 | 0.1901 | 5.5e-04 |
| unrotated-L3-r3-d2-dep-p0.01 | agree | 740 | 3.03 | 4.83 | 0.99 | 1,000,000 | 0.1187 | 4.6e-04 |
| unrotated-L3-r3-d2-biased10-p0.01 | agree | 740 | 2.91 | 4.83 | 0.99 | 1,000,000 | 0.0648 | 3.5e-04 |
| unrotated-L3-r3-d2-dep1-p0.01 | agree | 740 | 2.99 | 4.83 | 1.01 | 1,000,000 | 0.1521 | 5.1e-04 |
| unrotated-L3-r3-d3-dep-p0.01 | agree | 777 | 2.60 | 4.84 | 0.78 | 1,000,000 | 0.1357 | 4.8e-04 |
| unrotated-L3-r3-d3-biased10-p0.01 | agree | 777 | 3.09 | 4.84 | 1.04 | 1,000,000 | 0.0658 | 3.5e-04 |
| unrotated-L3-r3-d3-dep1-p0.01 | agree | 777 | 3.31 | 4.84 | 1.00 | 1,000,000 | 0.1719 | 5.3e-04 |
| unrotated-L3-r3-d5-dep-p0.01 | agree | 851 | 3.06 | 4.86 | 1.01 | 1,000,000 | 0.1532 | 5.1e-04 |
| unrotated-L3-r3-d5-biased10-p0.01 | agree | 851 | 3.39 | 4.86 | 0.99 | 1,000,000 | 0.0662 | 3.5e-04 |
| unrotated-L3-r3-d5-dep1-p0.01 | agree | 851 | 3.26 | 4.86 | 0.92 | 1,000,000 | 0.1891 | 5.5e-04 |
| unrotated-L3-r3-d7-dep-p0.01 | agree | 925 | 3.14 | 4.88 | 1.04 | 1,000,000 | 0.1613 | 5.2e-04 |
| unrotated-L3-r3-d7-biased10-p0.01 | agree | 925 | 3.54 | 4.88 | 0.97 | 1,000,000 | 0.0666 | 3.5e-04 |
| unrotated-L3-r3-d7-dep1-p0.01 | agree | 925 | 3.18 | 4.88 | 1.00 | 1,000,000 | 0.1975 | 5.6e-04 |
| unrotated-L3-r3-d65537-dep-p0.01 | agree | 703 | 2.87 | 4.82 | 0.82 | 1,000,000 | 0.1825 | 5.5e-04 |
| unrotated-L3-r3-d65537-biased10-p0.01 | agree | 703 | 3.59 | 4.82 | 0.90 | 1,000,000 | 0.0668 | 3.5e-04 |
| unrotated-L3-r3-d65537-dep1-p0.01 | agree | 703 | 2.74 | 4.82 | 0.90 | 1,000,000 | 0.2221 | 5.9e-04 |
| unrotated-L3-r3-d2147483629-dep-p0.01 | agree | 703 | 3.34 | 4.82 | 1.02 | 1,000,000 | 0.1826 | 5.5e-04 |
| unrotated-L3-r3-d2147483629-biased10-p0.01 | agree | 703 | 3.05 | 4.82 | 0.99 | 1,000,000 | 0.0668 | 3.5e-04 |
| unrotated-L3-r3-d2147483629-dep1-p0.01 | agree | 703 | 2.77 | 4.82 | 0.91 | 1,000,000 | 0.2221 | 5.9e-04 |
