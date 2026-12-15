"""Download an OCI/Docker image from its registry by digest, without a container engine.

    python fetch_image.py <registry>/<repo>@sha256:<digest> <outdir> [--platform linux/amd64]
    python fetch_image.py python:3.13-slim <outdir>      (a tag: prints the digest it resolves to)

Writes <outdir>/manifest.json (and index.json when the digest is a multi-platform index),
<outdir>/config.json, <outdir>/blobs/<hex> (every layer, sha256 verified) and <outdir>/layers.txt
(first line the config digest, then "<digest> <size>" per layer, bottom layer first), which
setup_rootfs.sh applies in order. Already downloaded blobs with the right digest are kept.
"""
import argparse
import concurrent.futures
import hashlib
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request

ACCEPT = ", ".join([
    "application/vnd.oci.image.index.v1+json",
    "application/vnd.docker.distribution.manifest.list.v2+json",
    "application/vnd.oci.image.manifest.v1+json",
    "application/vnd.docker.distribution.manifest.v2+json",
])
INDEX_TYPES = {"application/vnd.oci.image.index.v1+json",
               "application/vnd.docker.distribution.manifest.list.v2+json"}


def parse_ref(ref):
    name, _, digest = ref.partition("@")
    if not digest:  # <name>:<tag>, resolved to its digest by the registry
        name, _, digest = name.rpartition(":")
    first, _, rest = name.partition("/")
    if "." in first and rest:
        return first, rest, digest
    # Docker Hub short form, e.g. python@sha256:... or library/python@sha256:...
    return "registry-1.docker.io", name if "/" in name else "library/" + name, digest


class Registry:
    def __init__(self, registry, repo):
        self.base = f"https://{registry}/v2/{repo}"
        self.repo = repo
        self.token = None

    def _auth(self, header):
        # Bearer realm="...",service="...",scope="..."
        params = dict(p.split("=", 1) for p in header[len("Bearer "):].split(","))
        params = {k: v.strip('"') for k, v in params.items()}
        realm = params.pop("realm")
        params.setdefault("scope", f"repository:{self.repo}:pull")
        with urllib.request.urlopen(realm + "?" + urllib.parse.urlencode(params), timeout=60) as r:
            body = json.load(r)
        self.token = body.get("token") or body.get("access_token")

    def get(self, path, accept=None):
        for _ in range(2):
            req = urllib.request.Request(self.base + path)
            if accept:
                req.add_header("Accept", accept)
            if self.token:
                req.add_header("Authorization", "Bearer " + self.token)
            try:
                return urllib.request.urlopen(req, timeout=300)
            except urllib.error.HTTPError as e:
                if e.code == 401 and self.token is None:
                    self._auth(e.headers["WWW-Authenticate"])
                    continue
                raise
        raise RuntimeError("authentication failed")


def fetch_json(reg, digest, accept):
    with reg.get(f"/manifests/{digest}", accept) as r:
        raw = r.read()
    got = "sha256:" + hashlib.sha256(raw).hexdigest()
    if not digest.startswith("sha256:"):
        print(f"tag {digest} -> {got}")
    elif got != digest:
        sys.exit(f"manifest digest mismatch: {got} != {digest}")
    return raw, json.loads(raw)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return "sha256:" + h.hexdigest()


def fetch_blob(reg, digest, size, out):
    path = os.path.join(out, "blobs", digest.split(":", 1)[1])
    if os.path.exists(path) and os.path.getsize(path) == size and sha256_file(path) == digest:
        return digest, "kept"
    h = hashlib.sha256()
    tmp = path + ".part"
    with reg.get(f"/blobs/{digest}") as r, open(tmp, "wb") as f:
        for chunk in iter(lambda: r.read(1 << 20), b""):
            h.update(chunk)
            f.write(chunk)
    if "sha256:" + h.hexdigest() != digest:
        sys.exit(f"blob digest mismatch for {digest}")
    os.replace(tmp, path)
    return digest, "downloaded"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ref")
    ap.add_argument("out")
    ap.add_argument("--platform", default="linux/amd64")
    args = ap.parse_args()
    registry, repo, digest = parse_ref(args.ref)
    reg = Registry(registry, repo)
    os.makedirs(os.path.join(args.out, "blobs"), exist_ok=True)
    raw, man = fetch_json(reg, digest, ACCEPT)
    if man.get("mediaType") in INDEX_TYPES or "manifests" in man:
        with open(os.path.join(args.out, "index.json"), "wb") as f:
            f.write(raw)
        os_, arch = args.platform.split("/")[:2]
        pick = [m for m in man["manifests"]
                if m.get("platform", {}).get("os") == os_ and m["platform"].get("architecture") == arch
                and not m["platform"].get("variant")]
        if not pick:
            sys.exit(f"no {args.platform} manifest in the index")
        print(f"index {digest} -> {args.platform} manifest {pick[0]['digest']}")
        raw, man = fetch_json(reg, pick[0]["digest"], ACCEPT)
    with open(os.path.join(args.out, "manifest.json"), "wb") as f:
        f.write(raw)
    cfg = man["config"]
    with reg.get(f"/blobs/{cfg['digest']}") as r:
        craw = r.read()
    if "sha256:" + hashlib.sha256(craw).hexdigest() != cfg["digest"]:
        sys.exit("config digest mismatch")
    with open(os.path.join(args.out, "config.json"), "wb") as f:
        f.write(craw)
    layers = man["layers"]
    unique = list({l["digest"]: l for l in layers}.values())  # e.g. the empty layer appears twice
    with concurrent.futures.ThreadPoolExecutor(6) as ex:
        for d, how in ex.map(lambda l: fetch_blob(reg, l["digest"], l["size"], args.out), unique):
            print(how, d)
    with open(os.path.join(args.out, "layers.txt"), "w") as f:
        f.write(cfg["digest"] + "\n")
        for l in layers:
            f.write(f"{l['digest']} {l['size']}\n")
    c = json.loads(craw)
    print(f"{len(layers)} layers, {sum(l['size'] for l in layers)} bytes, arch {c.get('architecture')}, "
          f"created {c.get('created')}")
    for e in c.get("config", {}).get("Env", []):
        print("ENV", e)


if __name__ == "__main__":
    main()
