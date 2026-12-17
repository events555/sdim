# Sourced by aarch64/setup_rootfs.sh and linux/setup_rootfs.sh.
#   apply_layer <layer blob (.tar.gz)> <rootfs dir> [extra tar options...]
# Applies the layer's OCI whiteouts (.wh.<name> deletes <name> of the layers below, .wh..wh..opq
# empties the directory), then extracts the rest of the layer. Without privileges GNU tar cannot
# create the image's device nodes: it reports each one as "Cannot mknod" and exits with status 2
# ("Exiting with failure status due to previous errors"). proot binds the host's /dev instead, so
# those errors are expected. Any other error (an unreadable or corrupt layer, a full disk) makes
# apply_layer print tar's messages and return 1, so the caller never marks the rootfs complete.
apply_layer() {
  local f=$1 root=$2 listing err status=0 other w d b
  shift 2
  # Literal names: with escapes (the C locale escapes every non-ASCII byte) a whiteout would miss its file.
  if ! listing=$(tar --quoting-style=literal -tzf "$f"); then
    echo "apply_layer: cannot list $f" >&2
    return 1
  fi
  while read -r w; do
    [ -n "$w" ] || continue
    d=$(dirname "$w"); b=$(basename "$w")
    if [ "$b" = ".wh..wh..opq" ]; then
      if [ -d "$root/$d" ]; then find "$root/$d" -mindepth 1 -maxdepth 1 -exec rm -rf {} + || return 1; fi
    else
      rm -rf "$root/$d/${b#.wh.}" || return 1
    fi
  done < <(printf '%s\n' "$listing" | grep -E '(^|/)\.wh\.' || true)
  # The C locale for the English messages matched below.
  err=$(LC_ALL=C tar xzf "$f" -C "$root" --no-same-owner "$@" --exclude='.wh.*' --exclude='*/.wh.*' 2>&1 >/dev/null) || status=$?
  if [ "$status" -ne 0 ]; then
    other=$(printf '%s\n' "$err" | grep -v -E 'Cannot mknod|Exiting with failure status due to previous errors' | grep . || true)
    if [ "$status" -ne 2 ] || [ -n "$other" ]; then
      printf '%s\n' "$err" >&2
      echo "apply_layer: extracting $f failed (tar exit status $status)" >&2
      return 1
    fi
  fi
  chmod -R u+rwX "$root" 2>/dev/null || true
}
