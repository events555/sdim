#!/bin/bash
# Host side: one status view of the aarch64 runs on the compute node and the login nodes.
#   [JOBID=<slurm job>] [HOSTS="login13 login27"] [TAILN=4] status.sh
W=/tmp/sdim-arm64/work
show='for f in '$W'/logs/precompile-*.log '$W'/fp-warm/summary.txt '$W'/fp-n/summary.txt '$W'/fp-pure/summary.txt '$W'/t-native/summary.txt '$W'/t-pure/summary.txt '$W'/t-shepherd/summary.txt '$W'/xpy/summary.txt; do [ -s $f ] && { echo "== $f ($(wc -l < $f) lines)"; tail -${TAILN:-4} $f; }; done; echo "qemu procs: $(pgrep -u $USER -fc "^/tmp/sdim-arm64/bin/qemu-aarch64")  load: $(cut -d" " -f1-3 /proc/loadavg)"'
date
[ -e $HOME/sdim-wp7-val/COMPUTE_BUSY ] && echo "COMPUTE_BUSY present"
echo "##### compute"; (cd /tmp && srun --jobid=${JOBID:-63196415} --overlap -n1 -c 1 --chdir=/tmp bash -c "$show")
for h in ${HOSTS:-login13 login27}; do echo "##### $h"; ssh -q -o BatchMode=yes $h "$show"; done
