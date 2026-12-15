#!/bin/bash
# Run one non-cibuildwheel job of .github/workflows/wheels.yml (source, pure, no-compiler) on this
# node, with its `run:` steps exactly as written (gha_steps.py extracts them from the snapshot's own
# workflow), each step in the shell GitHub uses, in order, stopping at the first failing step.
#   source, pure:  a copy of the ubuntu-latest stand-in (setup_runner.sh), workspace /home/runner/work/sdim/sdim
#   no-compiler:   a copy of python:3.13-slim (setup_rootfs.sh python-3.13-slim), workspace /__w/sdim/sdim,
#                  HOME=/github/home, as in a GitHub container job
# `uses:` steps are not run (checkout = the extracted snapshot, setup-python = the image's Python,
# upload-artifact: nothing is uploaded). GITHUB_STEP_SUMMARY is a file kept in the job directory.
# JOBS (default 6) caps the C++ build jobs (CMAKE_BUILD_PARALLEL_LEVEL); JOBENV adds variables.
# Per step: rc and wall time in $XBASE/c/<name>/job/steps.log, output in step-NN.log.
#   run_job.sh <job> <repo.tar.gz> <name>
set -uo pipefail
umask 022  # the runner's and docker's
JOB=$1; SRC=$(readlink -f "$2"); NAME=$3
XBASE=${XBASE:-/tmp/sdim-xlinux}
S=$(dirname "$(readlink -f "$0")")
HOSTPY=${HOSTPY:-/opt/cray/pe/python/3.12.12/bin/python3}
case $JOB in
  source|pure) IMG=$XBASE/img/ubuntu-26.04-runner/rootfs; WS=/home/runner/work/sdim/sdim; JHOME=/home/runner ;;
  no-compiler) IMG=$XBASE/img/python-3.13-slim/rootfs; WS=/__w/sdim/sdim; JHOME=/github/home ;;
  *) echo "unknown job $JOB"; exit 2 ;;
esac
C=$XBASE/c/$NAME; R=$C/rootfs; J=$C/job
rm -rf "$C"; mkdir -p "$J"
cp -a "$IMG" "$R"; cp "$IMG.env" "$R.env"
mkdir -p "$R$WS" "$R$JHOME" "$R/tmp/runner-temp"
tar xzf "$SRC" -C "$R$WS"
# actions/checkout gives the modes git stores (644, 755); git archive writes 664/775
chmod -R go-w "$R$WS"
"$HOSTPY" "$S/gha_steps.py" "$R$WS/.github/workflows/wheels.yml" "$JOB" "$J" > /dev/null
: > "$J/summary.md"; : > "$J/steps.log"
ENVS="CI=true GITHUB_ACTIONS=true GITHUB_WORKSPACE=$WS GITHUB_STEP_SUMMARY=/gha/summary.md RUNNER_TEMP=/tmp/runner-temp HOME=$JHOME"
# ninja's default is nproc + 2 jobs (246 on a 244-CPU login node; 6 on the 4-vCPU runner): capped
ENVS+=" CMAKE_BUILD_PARALLEL_LEVEL=${JOBS:-6} ${JOBENV:-}"
# the job's env: (TESTS holds spaces) is sourced by each step's wrapper from /gha/env
echo "job $JOB src $SRC ($(sha256sum "$SRC" | cut -c1-16)) image $IMG start $(date -Is)" >> "$J/steps.log"
while IFS=$'\t' read -r n shell name; do
  nn=$(printf %02d "$n")
  if [ "$shell" = uses ]; then echo "step $nn uses: $name (not run)" >> "$J/steps.log"; continue; fi
  read -r -a sh <<< "${shell% \{0\}}"
  printf '. /gha/env\nexec %s /gha/step-%s.sh\n' "${sh[*]}" "$nn" > "$J/wrap-$nn.sh"
  s=$(date +%s)
  XENV="$ENVS" XBIND="-b $J:/gha" XWD=$WS nice -n 19 "$S/xrun.sh" "$R" bash /gha/wrap-$nn.sh > "$J/step-$nn.log" 2>&1
  rc=$?
  echo "step $nn rc=$rc $(( $(date +%s) - s ))s [$shell] $name" >> "$J/steps.log"
  [ $rc -eq 0 ] || { echo "job $JOB FAILED at step $nn" >> "$J/steps.log"; break; }
done < "$J/steps.tsv"
echo "end $(date -Is)" >> "$J/steps.log"
cat "$J/steps.log"
