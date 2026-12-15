#!/bin/bash
# Runs INSIDE the container (see cibw.sh): the steps of cibuildwheel v4.4.0's platforms/linux.py for
# one identifier, with the settings of /project/pyproject.toml [tool.cibuildwheel] for it.
#   cibw_inner.sh build <id>                 python -m build + auditwheel repair -> /output
#   cibw_inner.sh testvenv <id>              cibuildwheel's test venv: virtualenv, wheel (with deps), test-requires
#   cibw_inner.sh pinnedvenv <id>            like the b12a sweep: requirements-val.txt pins, wheel + shepherd --no-deps
#   cibw_inner.sh test <id> [k...]           test-command (all items joined by " && ", or only items k, 1-based)
#   cibw_inner.sh chunk <id> <k> <i/n> [venv]  item k (a pytest command) restricted to every n-th test (chunkplug)
#   cibw_inner.sh run <id> <venv> <cmd...>   any command in that venv's test environment, cwd = its test_cwd
# venv: ci (default, /tmp/cibw-test-<id>) or pinned (/tmp/cibw-pinned-<id>).
set -euo pipefail
what=$1; id=$2; shift 2
cfg=${id%%-*}
PYBIN=/opt/python/$cfg-$cfg/bin
now() { date +%s; }
conf() { "$PYBIN/python" /xs/cibw_config.py /project/pyproject.toml "$id" "$1"; }

# container.get_environment() + what linux.py adds for the build
export PATH=$PYBIN:$PATH PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_ROOT_USER_ACTION=ignore CIBUILDWHEEL=1
while IFS= read -r kv; do [ -n "$kv" ] && export "$kv"; done < <(conf environment)
export CIBUILDWHEEL_BUILD_IDENTIFIER=$id

wheel() { ls /output/sdim-*-$cfg-$cfg-*.whl; }

testenv() {  # venv kind
  local T=/tmp/cibw-test-$id
  [ "${1:-ci}" = pinned ] && T=/tmp/cibw-pinned-$id
  export PATH=$T/venv/bin:$PATH VIRTUAL_ENV=$T/venv
  while IFS= read -r kv; do [ -n "$kv" ] && export "$kv"; done < <(conf test-environment)
  TDIR=$T
}

mkvenv() {  # dir
  local T=$1
  pip install virtualenv -c /cibw/constraints-python${cfg#cp}.txt
  rm -rf $T; mkdir -p $T/test_cwd
  python -m virtualenv --no-periodic-update --pip=embed --no-setuptools $T/venv
  cp /cibw/testing_temp_dir_file.py $T/test_cwd/test_fail.py
}

prepare() {  # one test-command item: cibuildwheel's prepare_command placeholders
  local c=$1
  c=${c//\{project\}//project}; c=${c//\{package\}//project}; c=${c//\{wheel\}/$(wheel)}
  printf '%s' "$c"
}

case $what in
  build)
    s=$(now)
    [ "$(which python)" = "$PYBIN/python" ] || { echo "python on PATH is not $PYBIN/python"; exit 1; }
    python -V -V
    [ "$(which pip)" = "$PYBIN/pip" ] || { echo "pip on PATH is not $PYBIN/pip"; exit 1; }
    rm -rf /tmp/cibuildwheel/built_wheel; mkdir -p /tmp/cibuildwheel/built_wheel
    # build-frontend "default" = build; build-verbosity 1 adds no flag for build
    python -m build /project --wheel --outdir=/tmp/cibuildwheel/built_wheel
    built=$(ls /tmp/cibuildwheel/built_wheel/*.whl)
    case $built in *none-any.whl) echo "NonPlatformWheelError: $built"; exit 1 ;; esac
    echo "TIME build $id $(( $(now) - s )) s"
    s=$(now)
    rm -rf /tmp/cibuildwheel/repaired_wheel; mkdir -p /tmp/cibuildwheel/repaired_wheel
    repair=$(conf repair-wheel-command)
    # cibuildwheel's default for linux (resources/defaults.toml)
    default_repair='auditwheel repair -w {dest_dir} {wheel}'
    repair=${repair:-$default_repair}
    repair=${repair//\{dest_dir\}//tmp/cibuildwheel/repaired_wheel}; repair=${repair//\{wheel\}/$built}
    echo "+ $repair"
    sh -c "$repair"
    echo "TIME repair $id $(( $(now) - s )) s"
    mkdir -p /output /output/built
    cp $built /output/built/
    mv /tmp/cibuildwheel/repaired_wheel/*.whl /output/
    ls -l /output/*$cfg-$cfg*.whl
    ;;
  testvenv)
    s=$(now)
    mkvenv /tmp/cibw-test-$id
    testenv ci
    pip install "$(wheel)"
    mapfile -t req < <(conf test-requires)
    [ ${#req[@]} -gt 0 ] && pip install "${req[@]}"
    pip list
    echo "TIME testvenv $id $(( $(now) - s )) s"
    ;;
  pinnedvenv)
    s=$(now)
    mkvenv /tmp/cibw-pinned-$id
    testenv pinned
    if ! pip install --only-binary :all: -r /cibw/requirements-val.txt; then
      # Python 3.11: some pins have no cp311 wheel; those resolve unpinned (printed)
      while IFS= read -r r; do
        [ -z "$r" ] && continue
        pip install --only-binary :all: "$r" || { echo "UNPINNED ${r%%==*} (no wheel for $r)"; pip install --only-binary :all: "${r%%==*}"; }
      done < /cibw/requirements-val.txt
    fi
    pip install --no-deps "$(wheel)"
    pip install --no-deps /project/shepherd
    pip list
    echo "TIME pinnedvenv $id $(( $(now) - s )) s"
    ;;
  test)
    testenv ci
    cd $TDIR/test_cwd
    mapfile -t cmds < <(conf test-command)
    if [ $# -eq 0 ]; then
      joined=""
      for c in "${cmds[@]}"; do joined+="${joined:+ && }$(prepare "$c")"; done
      echo "+ sh -c '$joined'"
      s=$(now); sh -c "$joined"; echo "TIME test-command $id $(( $(now) - s )) s"
    else
      for k in "$@"; do
        c=$(prepare "${cmds[$((k-1))]}")
        echo "+ sh -c '$c'"
        s=$(now); sh -c "$c"; echo "TIME test-command[$k] $id $(( $(now) - s )) s"
      done
    fi
    ;;
  chunk)
    k=$1; part=$2; testenv "${3:-ci}"
    cd $TDIR/test_cwd
    mapfile -t cmds < <(conf test-command)
    c="$(prepare "${cmds[$((k-1))]}") -p chunkplug"
    echo "+ SDIM_CHUNK=$part PYTHONPATH=/xs/plug sh -c '$c'"
    SDIM_CHUNK=$part PYTHONPATH=/xs/plug sh -c "$c"
    ;;
  run)
    testenv "$1"; shift
    cd $TDIR/test_cwd
    "$@"
    ;;
  *) echo "unknown step $what"; exit 2 ;;
esac
