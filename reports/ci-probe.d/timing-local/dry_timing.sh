set -e
# Timing mode of wp7-probe-timing, linux-x86_64 leg, on login01 (GCC 14, fresh uv venv, Python 3.13.16); short run counts.
export UV_LINK_MODE=copy UV_CACHE_DIR=/tmp/ci-probe4/uvcache PIP_CACHE_DIR=/tmp/ci-probe4/pipcache
export PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_PROGRESS_BAR=off
export CC=/opt/cray/pe/gcc-native/14/bin/gcc CXX=/opt/cray/pe/gcc-native/14/bin/g++
export PROBE_TIMING_RUNS=${PROBE_TIMING_RUNS:-2} PROBE_TIMING_MINUTES=${PROBE_TIMING_MINUTES:-3}
cd /tmp/ci-probe4/repo
rm -rf probe-out census-build wheelhouse summaries step-summary.md table-summary.md github-env.txt
export PATH=/tmp/ci-probe4/venv313/bin:$PATH
python /global/homes/s/sohan100/sdim-wp7-val/reports/ci-probe.d/probe_dryrun4.py /tmp/ci-probe4/repo > /tmp/ci-probe4/dry-timing.log 2>&1 || echo "harness rc=$?"
grep -E "^\[dry\]|^PROBE-(LEG|MINUTES|ESTIMATE|SUITE|CENSUS|SKIP|ERROR|MODE|FINGERPRINTS|TESTS|TIMING)|^TIMING-" /tmp/ci-probe4/dry-timing.log | cut -c1-260
