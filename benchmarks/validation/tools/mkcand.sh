#!/bin/bash
# Integration candidate builder.
#   mkcand.sh merge NAME BASE BRANCH...   branch wp7-merge-NAME from origin/BASE, then merge each origin/BRANCH
#   mkcand.sh build NAME                  build the native and pure wheels from the checked-out wp7-merge-NAME
#                                         and write dist/NAME (COMMIT, repo.tar.gz, wheels, SHA256SUMS)
# merge stops at the first conflict and leaves the merge open for hand resolution.
# Environment: SDIM_VAL_ROOT (artifacts, default ~/sdim-wp7-val), SDIM_VAL_WORK (default /tmp/sdim-wp7),
# SDIM_VAL_REPO (the clone, default $SDIM_VAL_WORK/repo), SDIM_VAL_PYTHON (default python3), UV (default uv),
# SDIM_VAL_TRAILER (a Co-authored-by line for the merge commits, default none).
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=${SDIM_VAL_ROOT:-$HOME/sdim-wp7-val}
WORK=${SDIM_VAL_WORK:-/tmp/sdim-wp7}
REPO=${SDIM_VAL_REPO:-$WORK/repo}
PY=${SDIM_VAL_PYTHON:-python3}
UV=${UV:-uv}
TRAILER=${SDIM_VAL_TRAILER:-}

clean_tree() { [ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "tracked files are modified in $REPO"; exit 2; }; }

cmd=${1:-}; shift || true
case $cmd in
merge)
    name=$1; base=$2; shift 2
    cd $REPO
    clean_tree
    git fetch -q origin
    git checkout -q -B wp7-merge-$name origin/$base
    echo "wp7-merge-$name starts at origin/$base $(git rev-parse --short HEAD)"
    for br in "$@"; do
        tip=$(git rev-parse --short origin/$br)
        if git merge-base --is-ancestor origin/$br HEAD; then echo "skip $br ($tip): already contained"; continue; fi
        if ! git merge --no-ff -q -m "Merge $br ($tip) into wp7-merge-$name [skip ci]" ${TRAILER:+-m "$TRAILER"} origin/$br; then
            echo "CONFLICT merging $br ($tip):"; git diff --name-only --diff-filter=U
            echo "resolve, git commit, then merge the remaining branches by hand"; exit 3
        fi
        echo "merged $br ($tip) -> $(git rev-parse --short HEAD)"
    done
    ;;
build)
    name=$1
    cd $REPO
    [ "$(git rev-parse --abbrev-ref HEAD)" = wp7-merge-$name ] || { echo "check out wp7-merge-$name first"; exit 2; }
    clean_tree
    out=$ROOT/dist/$name
    [ ! -e $out ] || { echo "$out already exists"; exit 2; }
    mkdir -p $out/wheels/native $out/wheels/pure $WORK/logs
    git rev-parse HEAD > $out/COMMIT
    git archive --format=tar.gz -o $out/repo.tar.gz HEAD
    # Fixes the zip timestamps: rebuilding the same commit then gives the same SHA256 (checked for b9, in
    # two directories and at two times; only the timestamps of the b9 wheels shipped differ).
    export SOURCE_DATE_EPOCH=$(git log -1 --format=%ct HEAD)
    # One build at a time, each from its own clean tree: the pure build broke once when run in the background.
    for kind in native pure; do
        src=$WORK/src-$name-$kind
        rm -rf $src; mkdir -p $src; tar xzf $out/repo.tar.gz -C $src
        if [ $kind = pure ]; then flag=SDIM_NO_NATIVE=1; else flag=SDIM_REQUIRE_NATIVE=1; fi
        if ! (cd $src && env $flag UV_LINK_MODE=copy $UV build --wheel -p $PY --build-constraint $HERE/../build-constraints.txt \
                --out-dir $out/wheels/$kind .) > $WORK/logs/build-$name-$kind.log 2>&1; then
            tail -30 $WORK/logs/build-$name-$kind.log; echo "$kind build FAILED"; exit 4
        fi
        echo "$kind wheel: $(ls $out/wheels/$kind)"
    done
    (cd $out && sha256sum repo.tar.gz wheels/native/*.whl wheels/pure/*.whl > SHA256SUMS && sha256sum -c SHA256SUMS)
    echo "dist/$name is ready: commit $(cat $out/COMMIT)"
    ;;
*)
    sed -n '2,8p' "$0"; exit 1 ;;
esac
