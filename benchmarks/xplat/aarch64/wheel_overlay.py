#!/usr/bin/env python3
"""Make a copied venv hold a newer wheel of the same version without reinstalling it.

    wheel_overlay.py <site-packages> <wheel>

Every wheel member whose bytes differ from the venv's file is written to a new file and renamed over it
(never written in place); files under the wheel's top-level package dirs that the wheel no longer has are
removed (not __pycache__). Unchanged files keep their inode and mtime, so numba's cache of the kernels in
them stays valid. Ends by checking every member's sha256 against the venv.
"""
import hashlib, os, sys, zipfile


def sha(b):
    return hashlib.sha256(b).hexdigest()


def main():
    sp, whl = sys.argv[1:3]
    changed, same, removed = [], 0, []
    with zipfile.ZipFile(whl) as z:
        members = [i for i in z.infolist() if not i.filename.endswith("/")]
        tops = {i.filename.split("/", 1)[0] for i in members}
        names = {i.filename for i in members}
        for i in members:
            data = z.read(i)
            dst = os.path.join(sp, i.filename)
            if os.path.exists(dst):
                with open(dst, "rb") as f:
                    if sha(f.read()) == sha(data):
                        same += 1
                        continue
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            tmp = dst + ".overlay-new"
            with open(tmp, "wb") as f:
                f.write(data)
            mode = (i.external_attr >> 16) & 0o777
            os.chmod(tmp, mode or (0o755 if i.filename.endswith(".so") else 0o644))
            os.replace(tmp, dst)
            changed.append(i.filename)
        for top in sorted(tops):
            if top.endswith(".dist-info"):
                continue  # pip's INSTALLER / REQUESTED / direct_url.json are not in the wheel
            for root, dirs, files in os.walk(os.path.join(sp, top)):
                dirs[:] = [d for d in dirs if d != "__pycache__"]
                for fn in files:
                    rel = os.path.relpath(os.path.join(root, fn), sp)
                    if rel not in names:
                        os.remove(os.path.join(root, fn))
                        removed.append(rel)
        bad = []
        for i in members:
            with open(os.path.join(sp, i.filename), "rb") as f:
                if sha(f.read()) != sha(z.read(i)):
                    bad.append(i.filename)
    print(f"{whl}: {len(members)} members, {same} unchanged, {len(changed)} rewritten, {len(removed)} removed, "
          f"{len(bad)} differ after")
    for n in changed:
        print("  rewritten", n)
    for n in removed:
        print("  removed", n)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
