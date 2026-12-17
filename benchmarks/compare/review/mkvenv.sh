set -e
mkdir -p /tmp/sdim-bench-review && cd /tmp/sdim-bench-review
export UV_CACHE_DIR=/tmp/sdim-bench-review/uv-cache
$HOME/.local/bin/uv venv -p /opt/cray/pe/python/3.12.12/bin/python3 venv -q
$HOME/.local/bin/uv pip install -q -p venv/bin/python -r $HOME/sdim-wp7-val/dist/requirements-val.txt
$HOME/.local/bin/uv pip install -q -p venv/bin/python --no-deps $HOME/sdim-wp7-val/dist/b12a/wheels/native/*.whl
venv/bin/python -P -c "import sdim,sdim._native;print(sdim.__file__)"
