# Check of sdim 2.0.0 on PyPI (steps R1 to R3)

sdim 2.0.0 was published from `main` at `1f34522a` by run 51021273032 of `publish.yml` in events555/sdim.
You only check. Change no code, push nothing, upload nothing, and don't cancel or re-run CI.

1. **R1, files.** Read https://pypi.org/pypi/sdim/2.0.0/json. There should be 21 files. Download each one
   into its own empty folder and compare its sha256 with the artifacts of the run (`gh api`). If the
   artifacts can't be downloaded, take the hashes from the log of the upload step, and say so. Check the
   version, `Requires-Python`, the license and the author order (Sohan Ghosh first) in the metadata of
   each file, and that no wheel holds tests, plans or build leftovers.
2. **R2, installs.** On Python 3.11, 3.12, 3.13 and 3.14, each in a new environment outside any checkout and
   with its own `NUMBA_CACHE_DIR`, run `pip install sdim==2.0.0`. Then do it again with the pure wheel, and
   once from the source archive. In each one:
   build a circuit at q = 2, 3 and 7 with noise and detectors, sample frames and the DEM, decode at q = 2, and
   compare the outputs with fixed seeds. The compiled and the pure install must return the same bytes.
   Say for each install whether the compiled part was in use. Install over 1.4.0 with its caches once too.
3. **R3, name clash.** Take `tests/test_kernel_symbol_names.py` of `main` into a folder without the package
   and run it against the installed 2.0.0, with the compiled part and with the pure wheel. All 3 must pass.
   Then run `sdim.dem` twice in fresh processes on a circuit with more than 32 terms and compare the laws.

Report to the planner session after each step with `send_message`: what you ran, the numbers, and
everything that failed or that you left out. A failure in R2 or R3 is urgent, so send it at once. The
release can't be replaced on PyPI, so the answer would be a 2.0.1, which the owner decides on.

Use q for the qudit dimension and d for the code distance. Write plain short sentences.
