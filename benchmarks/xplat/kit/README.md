# sdim cross-platform validation kit

This kit builds sdim's wheel on **your** Windows or macOS machine with the platform's real
compiler (MSVC on Windows; Apple clang and ld64 on macOS), installs it into a fresh virtual
environment, runs the same tests as the release CI, and prints a short summary for you to paste
back into the chat.

It runs one script, [validate.py](validate.py). The script uses only the Python standard library
and works the same way on Windows, macOS and Linux.

What the kit does and does not do:

- The validation script itself needs no administrator rights or sudo. Installing prerequisites
  can request administrator approval.
- It changes nothing outside its own work directory: no PATH edits, no registry edits, and
  nothing in your global Python.
- It **never** commits, pushes, uploads or phones home.
- The script uses `pip` to download dependencies and build tools from PyPI. It does not download
  source code: the Git commands below obtain it only from `github.com/events555/sdim`.
  The optional `--install-pythons` uses `uv` to download Python.

> **Do not push anything to GitHub from these machines.** Every push to the repository triggers
> the `wheels.yml` workflow, and a push to `main` or `dev` **publishes to PyPI or TestPyPI**.
> If you ever do have to push a commit, its subject line must contain `[skip ci]`. The kit itself
> never changes the checkout; Git writes the candidate archive only inside the work directory.

## Levels and how long they take

| level | what it does | your time (typical laptop) |
|---|---|---|
| `compile` | Builds the wheel for one Python (3.13 by default) with the real compiler, installs it, imports `sdim._native`, prints the backend report, runs `tests/test_native.py`, and lists the native libraries the extension links | **5 to 15 min** (the first run also downloads about 150 MB of packages) |
| `quick` | `compile`, plus the five CI test files and the fingerprint check | 20 to 30 min |
| `standard` | Exactly what the Python 3.13 CI job runs: the fingerprints in all modes and the full test suite except `tests/test_tomography.py` | 1 to 2 h |
| `release` | Builds and tests a wheel for every Python 3.11 to 3.14 it finds, and prints a SHA256 for each. Wheels stay on your disk; nothing is uploaded. | several hours |

**`compile` is the one we need first.**

## 1. Prerequisites (one time)

### Windows 10/11 (x64)

Open **PowerShell** (you do not need "Run as administrator"; winget asks for approval itself if
it needs it) and run:

```powershell
winget install Python.Python.3.13
winget install Git.Git
winget install Microsoft.VisualStudio.2022.BuildTools --override "--wait --passive --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"
```

If Windows or an installer asks for confirmation or a licence agreement, **you must review and
accept it yourself on your Windows machine**. Perlmutter does not accept licences for you.
`--wait` makes winget return only when the Build Tools are fully installed; without it the
installer keeps running in the background after winget says it is done.

You can also install Python from <https://www.python.org/downloads/windows/> (the 64-bit
installer, with the "py launcher" option ticked), and the Build Tools from
<https://visualstudio.microsoft.com/visual-cpp-build-tools/>: tick the
**"Desktop development with C++"** workload.

The Build Tools download is about 2 to 3 GB and takes 10 to 20 min. **Close and reopen
PowerShell afterwards** so that `py` and `git` are found.

Check the installation in the new PowerShell:

```powershell
py -3.13 --version
git --version
```

Expect `Python 3.13...` and `git version ...`. If either command is not found, reopen
PowerShell; if it still fails, reinstall that prerequisite before continuing.

You do *not* need a "Developer PowerShell": the kit finds Visual Studio with `vswhere.exe` and
loads the compiler environment by itself.

### macOS (Apple silicon or Intel)

In **Terminal**:

```bash
xcode-select --install          # Apple's command line tools (clang, ld64); skip if already installed
```

In the installer, **you review and accept Apple's licence on your Mac**. Perlmutter does not
accept it for you. Wait for installation to finish before proceeding. If full Xcode is selected
and asks for its licence, follow its on-screen instructions on your Mac; alternatively select
the installed Command Line Tools with `sudo xcode-select -s /Library/Developer/CommandLineTools`.

For Python 3.13 you have two options:

- Download and run the Python 3.13 macOS installer from
  <https://www.python.org/downloads/macos/> ("universal2"); it provides both architectures.
- Alternatively, if `uv` is already installed, run `uv python install 3.13`. On Apple silicon,
  for the x86_64 run also run `uv python install cpython-3.13-macos-x86_64`.

The stock `/usr/bin/python3` (3.9) is enough to *run* the kit, but the kit needs a Python 3.11+
to build and test with. It finds `python3.13` from python.org, Homebrew or `uv` by itself.
After the tools and Python are installed, check:

```bash
xcode-select -p
python3 --version
git --version
```

Expect a developer-tools path, Python 3.8 or newer, and `git version ...`. If a command fails,
complete the installation above and reopen Terminal; the kit will report if it cannot find
Python 3.13 for the build.

## 2. Get the kit and candidate

Wait for the coordinator to provide a **candidate branch or SHA** and the corresponding full
**40-character candidate SHA**. Do not guess or use an earlier candidate. The candidate must
include this version of the kit; if it does not, stop and tell the coordinator.
If you receive only the full SHA, paste it at both prompts.

The commands prompt you to paste those values. They check out the candidate without creating a
local branch, print its commit, and compare it with the supplied SHA. `--candidate` below also
snapshots that exact commit; the driver itself does not fetch.

Windows PowerShell, from the folder where you want the checkout:

```powershell
git clone https://github.com/events555/sdim.git
if ($LASTEXITCODE -ne 0) { throw 'STOP: clone failed; check the network and try again.' }
Set-Location sdim
$CandidateRef = Read-Host 'Paste the candidate branch name or SHA'
$CandidateSha = Read-Host 'Paste the full 40-character candidate SHA'
git fetch origin $CandidateRef
if ($LASTEXITCODE -ne 0) { throw 'STOP: fetch failed; check the candidate and network.' }
git checkout --detach FETCH_HEAD
if ($LASTEXITCODE -ne 0) { throw 'STOP: checkout failed; send the output back.' }
$ActualSha = (git rev-parse HEAD).Trim()
Write-Host "Checked out: $ActualSha"
if ($ActualSha -ne $CandidateSha) { throw 'STOP: SHA mismatch; contact the coordinator.' }
Write-Host 'PASS: candidate SHA matches'
```

macOS Terminal:

```bash
if git clone https://github.com/events555/sdim.git && cd sdim; then
    read -r -p "Paste the candidate branch name or SHA: " CAND_REF
    read -r -p "Paste the full 40-character candidate SHA: " CAND_SHA
    if git fetch origin "$CAND_REF" && git checkout --detach FETCH_HEAD; then
        ACTUAL_SHA=$(git rev-parse HEAD)
        printf 'Checked out: %s\n' "$ACTUAL_SHA"
        if [ "$ACTUAL_SHA" = "$CAND_SHA" ]; then
            echo 'PASS: candidate SHA matches'
        else
            echo 'STOP: SHA mismatch; contact the coordinator.'
        fi
    else
        echo 'STOP: fetch or checkout failed; send the output back.'
    fi
else
    echo 'STOP: clone failed; check the network and try a new folder.'
fi
```

Expect `Checked out: ...` to show the supplied 40-character SHA, followed by
`PASS: candidate SHA matches`. If you see `STOP`, do not run the kit; send the output back.
If the checkout says the kit file does not exist or rejects `--candidate`, the candidate does
not include this version of the kit: stop and tell the coordinator.

## 3. Run it

From the same terminal and checkout folder (`sdim`), after the commands above:

**Windows** (PowerShell):

```powershell
py -3.13 benchmarks\xplat\kit\validate.py --candidate $CandidateSha --level compile
```

**macOS, native (arm64 on Apple silicon, x86_64 on Intel):**

```bash
python3 benchmarks/xplat/kit/validate.py --candidate "$CAND_SHA" --level compile
```

**macOS, the x86_64 wheel on an Apple-silicon Mac (under Rosetta 2):**

```bash
softwareupdate --install-rosetta --agree-to-license    # only once, if Rosetta is not installed yet
python3 benchmarks/xplat/kit/validate.py --candidate "$CAND_SHA" --level compile --arch x86_64
```

The first command records **your** acceptance of Apple's Rosetta licence on your Mac; it may
ask for an administrator password. Perlmutter does not accept it for you.

With `--arch x86_64`, the kit starts every compiler, Python and test process with
`arch -x86_64`. The compiler then produces an x86_64 wheel (`macosx_10_15_x86_64`), which the
kit tests under Rosetta. Use either python.org's **universal2** Python or an x86_64 Python
installed with `uv python install cpython-3.13-macos-x86_64`. Typing `arch -x86_64 python3 ...` in front of
the command works too.

On one Apple-silicon Mac, please run **both** macOS commands, one after the other. Each
architecture gets its own work directory: `~/sdim-xplat-work-arm64` and
`~/sdim-xplat-work-x86_64`.

The console shows one line per phase, with the elapsed time. Long phases print a heartbeat every
5 minutes. All compiler and test output goes to log files in the work directory, which is
`C:\sx` on Windows (or `%LOCALAPPDATA%\sx` if `C:\sx` cannot be created).
Expect `commit ... candidate (clean)` and `checkout HEAD ... (matches candidate)` in the final
block; their leading characters must match the SHA supplied above. If the checkout differs, stop
and send the block to the coordinator. A `FAIL` line is useful evidence: send the block even if
the run fails.

For the other levels, replace `compile` with `quick`, `standard` or `release`.

For a new candidate, repeat section 2 in a new folder; do not run `git pull` on this detached
checkout. If you open a new terminal, return to the `sdim` folder and set `$CandidateSha`
(PowerShell) or `CAND_SHA` (Terminal) to the supplied SHA again. If a run fails because of the kit itself (a
Python traceback from `validate.py`, not a `FAIL` line), paste the whole console output.

## 4. What to paste back

At the end the kit prints a block of at most 60 lines between these two markers:

```
======================== COPY FROM HERE ========================
...
======================== COPY UNTIL HERE =======================
```

**Paste that block into the chat.** If we ask for more, send the zip file it names, for example
`sdim-xplat-win-amd64-4bdaa2ea.zip`. The zip is in the work directory. It contains the logs,
`report.md`, `report.json`, and the fingerprint dumps of any fingerprint that differs from CI's.
It is usually a few MB.

The exit code is 0 if no phase failed; documented WARNs and SKIPs do not fail it. A failed build
is still useful to us. The build
keeps going after the first error (Ninja `-k0`; on Windows also with `--generator vs`), and the
summary lists the first 40 distinct compile and link errors, with a count per source file. One
run therefore tells us everything that needs fixing. The last line of a failing summary starts
with `SEND BACK:` and names the zip to attach, for example
`C:\sx\sdim-xplat-win-amd64-462192d4.zip`.
If validation cannot start (for example the candidate was not fetched), the block says
`FAIL preflight` and no zip is created; paste that block.

The `probe` lines use the same changed/total fingerprint convention and per-file
passed/failed/errors/skipped counts as the Actions probe. The kit runs the tests together, so
their timing is not directly comparable. A fingerprint mismatch fails the kit and the Actions
run on every platform; a fingerprint command given `--no-fail` would report it as a WARN.

## 5. Stopping and resuming

You can stop a run with Ctrl+C at any time; a laptop going to sleep is also fine. To continue,
run the same command again with `--resume` added:

```bash
python3 benchmarks/xplat/kit/validate.py --candidate "$CAND_SHA" --level compile --resume
```

On Windows, append `--resume` to the PowerShell command in section 3 instead. For Rosetta,
also keep `--arch x86_64`.
Phases that already passed are skipped, and the report shows which run did which phase. Without
`--resume`, the kit starts over. Changing the candidate, level, wheel or build settings starts a
new validation. Local checkout edits do not change a `--candidate` run.

After a passing run, the venvs, build trees and fingerprint dumps (about 1 GB per Python) are
deleted. The wheels, logs, reports and the zip are kept (add `--keep` to keep everything). To
free all of the space, delete the work directory.

## 6. Troubleshooting (top 6)

1. **Windows: "Visual Studio C++ build tools not found"** or "vcvars64.bat failed". The
   "Desktop development with C++" workload is missing. Rerun the third `winget` command in
   section 1. Alternatively, open the "Visual Studio
   Installer", choose *Modify*, tick the workload, and run the kit again with `--resume`. If the
   message says the Ninja generator is not usable, add `--generator vs` to the PowerShell command.
2. **"no usable Python 3.13"**:
   - Windows: check that `py -0` lists 3.13. If it does not, reinstall Python with the py
     launcher option ticked.
   - macOS: check `python3.13 --version`. Without python.org's or Homebrew's 3.13, run
     `uv python install 3.13` (for `--arch x86_64`: `uv python install cpython-3.13-macos-x86_64`),
     or add `--install-pythons` (uv then downloads a Python into the work directory).
3. **pip cannot download** (proxy, firewall, captive portal). The build and install phases need
   access to `pypi.org` and `files.pythonhosted.org`. Fix the network, then run again with
   `--resume`. Your normal `PIP_INDEX_URL` and proxy settings are respected.
4. **macOS: "no usable C++ compiler"**. The kit prints the compiler's first error line and the
   fix:
   - "xcrun: error: invalid active developer path": run `xcode-select --install`.
   - "You have not agreed to the Xcode license agreements": run `sudo xcodebuild -license` on
     your Mac, review the licence yourself and accept it if you agree. Alternatively, without
     sudo, put `DEVELOPER_DIR=/Library/Developer/CommandLineTools` before the kit command.
   - On the x86_64 run, "Bad CPU type in executable" means Rosetta is missing: run
     `softwareupdate --install-rosetta --agree-to-license`.

   Then run the kit again with `--resume`.
5. **Windows: "path too long" / `WinError 206` / "file name too long".** Use a shorter work
   directory, for example `--work-dir C:\s`. The kit already builds in `C:\sx` with TEMP and TMP
   redirected there, because pip's isolated builds otherwise exceed the 260-character limit.
   Antivirus software that locks freshly built files (`PermissionError` while pip copies the
   wheel) usually goes away with `--resume`.
6. **macOS: a link error that mentions `___cpu_model`** (for example
   `Undefined symbols for architecture x86_64: "___cpu_model"`). Paste the failure block and
   wait for a new candidate SHA. Applying a local patch does not change the archived candidate.

If anything else fails, paste the block anyway: it is designed to tell us what broke.

## 7. Privacy

The pasted block, `report.md`, `report.json` and the zip contain:

- the OS version, CPU model, number of cores and RAM;
- the Python and compiler versions;
- the git commit;
- test results and build logs.

The kit attempts to redact the pasted block, reports and zipped logs:

- your user name and home directory (written as `~`);
- the host name;
- IP and MAC addresses;
- serial numbers;
- tokens and passwords;
- every environment variable except a short allowlist of build-related ones.

Redaction is not guaranteed to catch every secret. Raw logs and `state.json` in the work
directory are not redacted, and fingerprint dumps in the zip are included as generated. Review
the block and zip before sharing them. The kit sends nothing anywhere: you decide what to share.

## For developers

- `--dry-run` prints the plan without building or testing. With `--candidate`, it reads that
  commit's configuration using Git. `--fake-platform
  {win-amd64,darwin-arm64,darwin-x86_64,linux-x86_64}` prints the plan as if on that platform,
  using the kit checkout's configuration. Use them to review a machine you do not have.
- The test commands, test requirements, environments and per-platform overrides are read at run
  time from `[tool.cibuildwheel]` in `pyproject.toml`, so the kit cannot drift from CI.
- The pytest command also writes a JUnit file in the work directory so its five CI files can be
  reported separately in the same form as the Actions probe. It does not change test selection.
- `SDIM_REQUIRE_NATIVE=1` is set for the build and the tests, so a failed native compile fails
  the build instead of silently producing a pure-Python wheel. The `inspect` phase also checks
  that the wheel contains `sdim/_native*`.
- After the build, the kit runs CI's repair step and tests the repaired wheel, as cibuildwheel
  does:
  - Windows: pyproject's `repair-wheel-command` (delvewheel).
  - macOS: cibuildwheel's default `delocate-wheel --require-archs <arch>`.
  - Linux: auditwheel is not mirrored, because it needs the manylinux container.
- On Windows, `inspect` reads the import table of the unrepaired `.pyd`. `native/CMakeLists.txt`
  links MSVC's runtime statically (/MT), so the expected result is
  `no VCRUNTIME140*/MSVCP140* imports`. An import of either is a FAIL.
- `--wheel PATH` validates an existing wheel instead of building one. Add `--repair` to also run
  the repair step on it. `--candidate` selects the tests and configuration; it cannot prove an
  externally supplied wheel was built from that commit. Check the wheel's provenance separately.
- `--candidate SHA` takes a full commit SHA already fetched from the official repository and
  snapshots that commit, including its `pyproject.toml`; local checkout edits are not included.
- On Linux the default work directory is `/tmp/sdim-xplat-work-<uid>`, not `$HOME`. On Perlmutter,
  use a private `/tmp` checkout and wheel, set a private temporary `HOME`, use an explicit
  `/tmp` work directory, and remove inherited paths and caches. The default interpreter
  discovery can otherwise find a user-installed Python or `uv` under `$HOME`.
- Other options: `--python 3.12`, `--pythons 3.11 3.12 3.13 3.14`, `--work-dir`, `--keep`,
  `--jobs N`, `--generator {auto,ninja,vs}`.
- Hidden developer options (not for hand runs):
  - `--project DIR` validates another checkout with this validate.py.
  - `--skip-phase NAME` (repeatable) skips each phase whose name is `NAME` or ends in `:NAME`
    or `-NAME`, for example `fingerprints`. Skipped phases show as `SKIP ... skipped by
    --skip-phase`, and a later `--resume` without the option runs them.
- If the summary would exceed 60 lines (for example `release` with four Pythons), each Python
  whose phases all passed is folded into one line. Wheel SHA256 lines, failures and changed
  fingerprint keys are always kept. `report.md` always has the unfolded summary.
- `fingerprints.py --dump` writes about 1.1 GB per Python, most of it in three q=65537
  `to_lines` files. After each fingerprints phase, the kit moves the dump to
  `<work>/fingerprint-dump/cpXY/`. The zip gets only the dumps of changed, missing or new keys,
  plus `fingerprint-dump/SHA256SUMS`, which lists every dump. `--zip-all-dumps` puts all of them
  in the zip (about 60 MB compressed per Python).
- The kit's own tests: `python benchmarks/xplat/kit/test_kit.py`. They use the standard library
  only, finish in under a second and run on Python 3.8 and later on any OS. They cover the
  `--fake-platform` plans of all four platforms, the reading of `pyproject.toml`, the PE and ELF
  readers, error grouping, the MSVC runtime verdicts, `--resume` after a source change, the
  60-line summary, and redaction.
- How the kit was tested without Windows or a Mac:
  - Linux x86_64: every level ran for real.
  - Windows: `--wheel` with an llvm-mingw `win_amd64` wheel (see
    [../windows/README.md](../windows/README.md)), run by Windows CPython under Wine. This
    covers the venv, install, repair, import, test and report phases.
  - Differences under Wine:
    - There is no MSVC, so `env` is a WARN and `build` is a SKIP.
    - Wine's `ucrtbase` lacks the C99 complex functions that NumPy needs. The harness therefore
      drops the repo's UCRT shim into the kit's venv (the shim does nothing on real Windows).
    - Everything runs about 3 times slower.
  - macOS: only `--fake-platform darwin-arm64` and `darwin-x86_64` plans, checked against
    [../macos/README.md](../macos/README.md).
