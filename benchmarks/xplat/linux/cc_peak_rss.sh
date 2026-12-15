#!/bin/bash
# Peak memory of the C++ compiles: every INTERVAL seconds, the high-water RSS (VmHWM) of each running
# cc1plus of this user, kept per (compiler, source file), and per compiler the largest sum of the
# cc1plus RSS seen at one sample (what the compiles need at once). Run it next to a build, e.g. one with
# CMAKE_BUILD_PARALLEL_LEVEL=6 (ninja's default on a 4-vCPU runner), to compare with the runner's RAM.
# It misses at most the growth of a compile's last INTERVAL seconds.
#   cc_peak_rss.sh <output file> [seconds to run (default 7200)] [interval (default 1)]
# The output file is rewritten whenever a maximum grows: "peak_sum_kib N at TIME (K compiles) compiler"
# lines, then "VmHWM_kib compiler source" lines, largest first. Stops early when <output file>.stop exists.
set -u
OUT=$1; DUR=${2:-7200}; INT=${3:-1}
declare -A HWM SUM_MAX SUM_AT SUM_N
end=$(( $(date +%s) + DUR ))
while [ "$(date +%s)" -lt "$end" ] && [ ! -e "$OUT.stop" ]; do
  declare -A sum=() n=()
  changed=0
  for p in $(pgrep -u "$(id -u)" -x cc1plus); do
    st=/proc/$p/status
    rss=$(awk '/^VmRSS:/ {print $2}' "$st" 2>/dev/null); hwm=$(awk '/^VmHWM:/ {print $2}' "$st" 2>/dev/null)
    [ -n "$rss" ] && [ -n "$hwm" ] || continue
    args=$(tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null)
    exe=${args%% *}
    # the source comes before -dumpbase <name> and -dumpbase-ext .cpp
    src=$(printf '%s\n' $args | grep -E '^[^-.][^ ]*\.(cpp|cc|cxx)$' | head -1)
    key="$exe ${src:-?}"
    sum[$exe]=$(( ${sum[$exe]:-0} + rss )); n[$exe]=$(( ${n[$exe]:-0} + 1 ))
    if [ "${HWM[$key]:-0}" -lt "$hwm" ]; then HWM[$key]=$hwm; changed=1; fi
  done
  for exe in "${!sum[@]}"; do
    if [ "${sum[$exe]}" -gt "${SUM_MAX[$exe]:-0}" ]; then
      SUM_MAX[$exe]=${sum[$exe]}; SUM_AT[$exe]=$(date -Is); SUM_N[$exe]=${n[$exe]}; changed=1
    fi
  done
  unset sum n
  if [ "$changed" = 1 ]; then
    { for exe in "${!SUM_MAX[@]}"; do echo "peak_sum_kib ${SUM_MAX[$exe]} at ${SUM_AT[$exe]} (${SUM_N[$exe]} compiles) $exe"; done
      for k in "${!HWM[@]}"; do echo "${HWM[$k]} $k"; done | sort -rn
    } > "$OUT.tmp" && mv "$OUT.tmp" "$OUT"
  fi
  sleep "$INT"
done
