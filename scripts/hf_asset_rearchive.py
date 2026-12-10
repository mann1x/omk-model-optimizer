#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Re-archive a K-FAC/QAD assets repo on the Hugging Face Hub (owner 2026-12-10).

Owner: keep K-FAC/QAD assets on HF only in archived form; "download what can be compressed, re-upload it, once done a
repo squash it to recover space". Measured (Neuromancer samples): factors .pt 1.08x with zstd but 2.00x with the
lossless upper-triangle repack (omk_qad.asset_pack); QAD cache .pt 2.0x zstd -3; corpus jsonl 23-33x; imatrix gguf 2.0x;
K-FAC rounding-cache .npy 1.00x and byte-identical to the published GGUF tensors -> dropped (owner: "drop the .npy
payloads from HF, if we need we extract from the GGUFs"; their .json metadata + scope.json stay).

Groups (one at a time, each resumable; nothing is deleted from the repo before its replacement is uploaded + verified):
  dropnpy  PREFIX           delete PREFIX/**.npy from the repo (JSON metadata kept)
  kfpack   PREFIX           PREFIX/layer_*.pt -> PREFIX/layer_*.pt.kfpack.zst (+ kfpack.manifest.json); each packed
                            file's original sha256 must equal the Hub LFS sha256 of the file it replaces
  zst      PREFIX [--min-mb N] [--level L]   files >= N MB under PREFIX -> FILE.zst (+ zst.manifest.json, both shas)
  tar      PREFIX [--level L]  the whole PREFIX/ -> PREFIX.tar.zst (+ PREFIX.tar.manifest.json: path/size/sha256)
  squash                    super-squash the repo history (frees the deleted blobs) -- only after every group is done

  python hf_asset_rearchive.py REPO GROUP [PREFIX] --stage /mnt/sdc/ml/asset_rearchive [--repo-type dataset] [--dry-run]
Lines RA_* on stdout; per-group state in STAGE/<repo>/<group>.<prefix>.state.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from huggingface_hub import CommitOperationDelete, HfApi, hf_hub_download, snapshot_download

sys.path.insert(0, os.environ.get("OMK_ROOT", str(Path(__file__).resolve().parents[1])))
from omk_qad import asset_pack


def sha_file(p: Path) -> str:
    """sha256 of a file."""
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 24), b""):
            h.update(blk)
    return h.hexdigest()


def git_blob_id(p: Path) -> str:
    """Git blob sha1 of a file (what the Hub reports as blob_id for non-LFS files)."""
    h = hashlib.sha1()
    h.update(b"blob %d\0" % p.stat().st_size)
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 24), b""):
            h.update(blk)
    return h.hexdigest()


def say(msg: str) -> None:
    """Timestamped log line."""
    print(f"[ra {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}] {msg}", flush=True)


class Repo:
    """One Hub repo plus its local staging dir."""

    def __init__(self, rid: str, rtype: str, stage: Path, dry: bool):
        """Bind the repo id/type and create the staging dir."""
        self.api, self.id, self.type, self.dry = HfApi(), rid, rtype, dry
        self.stage = stage / rid.replace("/", "__")
        self.stage.mkdir(parents=True, exist_ok=True)

    def files(self) -> dict:
        """{path: (size, lfs sha256 or None, git blob id)} of the repo."""
        info = (self.api.dataset_info if self.type == "dataset" else self.api.model_info)(self.id, files_metadata=True)
        return {s.rfilename: (s.size or 0, s.lfs.sha256 if s.lfs else None, s.blob_id) for s in (info.siblings or [])}

    def download(self, path: str) -> Path:
        """Download one repo file into the staging dir."""
        d = self.stage / "dl"
        p = hf_hub_download(self.id, path, repo_type=self.type, local_dir=str(d))
        return Path(p)

    def upload(self, up: Path) -> None:
        """Resumable upload of a staged folder (paths relative to it)."""
        if self.dry:
            say(f"RA_DRY upload {up}")
            return
        self.api.upload_large_folder(repo_id=self.id, repo_type=self.type, folder_path=str(up), num_workers=8,
                                     print_report=False)

    def verify(self, up: Path) -> None:
        """Every staged file must be on the Hub with the same size."""
        remote = self.files()
        bad = []
        for p in up.rglob("*"):
            if p.is_file() and ".cache" not in p.parts:
                rel = p.relative_to(up).as_posix()
                if remote.get(rel, (None,))[0] != p.stat().st_size:
                    bad.append(rel)
        if bad:
            raise SystemExit(f"RA_FAIL verify {len(bad)} uploaded files missing/size-mismatch on the Hub: {bad[:5]}")
        say(f"RA_VERIFIED {sum(1 for p in up.rglob('*') if p.is_file() and '.cache' not in p.parts)} files on the Hub")

    def delete(self, paths: list[str], why: str) -> None:
        """Delete repo files in commits of 500."""
        if self.dry:
            say(f"RA_DRY delete {len(paths)} files ({why})")
            return
        for i in range(0, len(paths), 500):
            ops = [CommitOperationDelete(path_in_repo=p) for p in paths[i:i + 500]]
            self.api.create_commit(self.id, ops, repo_type=self.type,
                                   commit_message=f"re-archive: remove {len(ops)} originals ({why})")
        say(f"RA_DELETED {len(paths)} originals ({why})")


def state_path(r: Repo, group: str, prefix: str) -> Path:
    """Per-group done marker."""
    return r.stage / f"{group}.{prefix.replace('/', '__') or 'root'}.state.json"


def g_dropnpy(r: Repo, prefix: str) -> None:
    """Delete the rounding-cache .npy payloads under PREFIX."""
    remote = r.files()
    fs = [p for p in remote if p.startswith(prefix.rstrip("/") + "/") and p.endswith(".npy")]
    say(f"RA_DROPNPY {len(fs)} .npy under {prefix} ({sum(remote[p][0] for p in fs) / 1e9:.1f} GB)")
    if fs:
        r.delete(fs, f"K-FAC rounding-cache payloads under {prefix}: byte-identical to the published GGUF tensors")


def g_kfpack(r: Repo, prefix: str, level: int, batch: int = 8) -> None:
    """Replace PREFIX/layer_*.pt by lossless .kfpack.zst files, in batches (upload + verify + delete every BATCH files).

    Staging stays bounded (~BATCH packed files); the manifest accumulates and is re-uploaded with every batch.
    """
    pre = prefix.rstrip("/") + "/"
    remote = r.files()
    todo = sorted(p for p in remote if p.startswith(pre) and Path(p).name.startswith("layer_") and p.endswith(".pt"))
    up = r.stage / "up" / f"kfpack.{prefix.replace('/', '__')}"
    out = up / prefix.rstrip("/")
    out.mkdir(parents=True, exist_ok=True)
    mp = out / asset_pack.MANIFEST
    man = json.loads(mp.read_text()) if mp.exists() else {"version": 1, "files": {}}
    if not man["files"] and pre + asset_pack.MANIFEST in remote:  # resume after staged files were cleared
        man = json.loads(Path(r.download(pre + asset_pack.MANIFEST)).read_text())
    gb = sum(remote[p][0] for p in todo) / 1e9
    say(f"RA_KFPACK {len(todo)} factor files under {prefix} ({gb:.1f} GB), batch {batch}")
    pending: list[str] = []

    def flush() -> None:
        if not pending:
            return
        tmp = mp.with_name(mp.name + ".partial")
        tmp.write_text(json.dumps(man, indent=1))
        os.replace(tmp, mp)
        r.upload(up)
        r.verify(up)
        r.delete(list(pending), f"{len(pending)} K-FAC factor files under {prefix} replaced by lossless .kfpack.zst")
        for p in pending:
            (out / man["files"][Path(p).name]["packed"]).unlink(missing_ok=True)
        shutil.rmtree(up / ".cache", ignore_errors=True)
        pending.clear()

    for p in todo:
        name = Path(p).name
        if name in man["files"] and (pre + man["files"][name]["packed"]) in remote:
            pending.append(p)  # packed copy already on the Hub, original not yet deleted
            continue
        src = r.download(p)
        ent = asset_pack.pack_file(src, out, level, 8)
        if ent["orig_sha256"] != remote[p][1]:
            raise SystemExit(f"RA_FAIL {p}: downloaded sha {ent['orig_sha256']} != Hub LFS sha {remote[p][1]}")
        man["files"][name] = ent
        src.unlink()
        say(f"RA_PACKED {p} {ent['orig_size'] / 1e9:.2f} -> {ent['packed_size'] / 1e9:.2f} GB ({ent['sec']}s)")
        pending.append(p)
        if len(pending) >= batch:
            flush()
    flush()
    o, k = sum(e["orig_size"] for e in man["files"].values()), sum(e["packed_size"] for e in man["files"].values())
    say(f"RA_KFPACK_DONE {prefix} {o / 1e9:.1f} -> {k / 1e9:.1f} GB")
    shutil.rmtree(up)


def g_zst(r: Repo, prefix: str, level: int, min_mb: float) -> None:
    """Replace files >= min_mb under PREFIX by .zst files."""
    pre = prefix.rstrip("/") + "/" if prefix else ""
    remote = r.files()
    todo = sorted(p for p, (sz, *_) in remote.items() if p.startswith(pre) and not p.endswith(".zst")
                  and sz >= min_mb * 1e6 and not p.endswith((".md", ".gitattributes")))
    up = r.stage / "up" / f"zst.{prefix.replace('/', '__') or 'root'}"
    up.mkdir(parents=True, exist_ok=True)
    mp = up / (prefix.rstrip("/") + "/zst.manifest.json" if prefix else "zst.manifest.json")
    mp.parent.mkdir(parents=True, exist_ok=True)
    man = json.loads(mp.read_text()) if mp.exists() else {"version": 1, "files": {}}
    gb = sum(remote[p][0] for p in todo) / 1e9
    say(f"RA_ZST {len(todo)} files >= {min_mb} MB under {prefix or '/'} ({gb:.1f} GB)")
    for p in todo:
        if p in man["files"] and (up / (p + ".zst")).exists():
            continue
        src = r.download(p)
        sha = sha_file(src)
        if remote[p][1] and sha != remote[p][1]:
            raise SystemExit(f"RA_FAIL {p}: downloaded sha != Hub LFS sha")
        dst = up / (p + ".zst")
        dst.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["zstd", f"-{level}", "-T8", "-q", "-f", str(src), "-o", str(dst)], check=True)
        back = subprocess.run(["zstd", "-d", "-q", "-c", str(dst)], check=True, capture_output=True).stdout
        if hashlib.sha256(back).hexdigest() != sha:
            raise SystemExit(f"RA_FAIL {p}: zstd round trip differs")
        man["files"][p] = {"orig_size": src.stat().st_size, "orig_sha256": sha, "zst": p + ".zst",
                           "zst_size": dst.stat().st_size, "zst_sha256": sha_file(dst)}
        tmp = mp.with_name(mp.name + ".partial")
        tmp.write_text(json.dumps(man, indent=1))
        os.replace(tmp, mp)
        src.unlink()
        say(f"RA_ZSTD {p} {man['files'][p]['orig_size'] / 1e9:.3f} -> {man['files'][p]['zst_size'] / 1e9:.3f} GB")
    r.upload(up)
    r.verify(up)
    r.delete(todo, f"files under {prefix or '/'} replaced by .zst")
    shutil.rmtree(up)


def g_tar(r: Repo, prefix: str, level: int, local_src: str | None = None) -> None:
    """Replace PREFIX/ by one PREFIX.tar.zst (from a verified local copy if given: no per-file Hub requests)."""
    pre = prefix.rstrip("/") + "/"
    remote = r.files()
    todo = sorted(p for p in remote if p.startswith(pre))
    base = prefix.rstrip("/")
    if local_src:
        src = Path(local_src)
        if src.name != base:
            raise SystemExit(f"RA_FAIL --local-src basename {src.name} != {base}")
        dl = src.parent
        miss = [p for p in todo if not (dl / p).is_file()]
        if miss:
            raise SystemExit(f"RA_FAIL {len(miss)} Hub files missing from the local copy, e.g. {miss[:3]}")
    else:
        dl = r.stage / "dl"
        snapshot_download(r.id, repo_type=r.type, local_dir=str(dl), allow_patterns=[pre + "**"], max_workers=4)
    say(f"RA_TAR {len(todo)} files under {prefix} ({sum(remote[p][0] for p in todo) / 1e9:.2f} GB) from {dl}")
    man = {"version": 1, "prefix": prefix, "files": {}}
    for p in todo:
        f = dl / p
        sha = sha_file(f)
        size, lfs, blob = remote[p]
        ok = f.stat().st_size == size and (sha == lfs if lfs else git_blob_id(f) == blob)
        if not ok:
            raise SystemExit(f"RA_FAIL {p}: local file differs from the Hub (size/sha256/blob id)")
        man["files"][p] = {"size": f.stat().st_size, "sha256": sha}
    say(f"RA_TAR_SRC_VERIFIED {len(todo)} files identical to the Hub")
    up = r.stage / "up" / f"tar.{prefix.replace('/', '__')}"
    up.mkdir(parents=True, exist_ok=True)
    tarp = up / f"{base}.tar.zst"
    tarp.parent.mkdir(parents=True, exist_ok=True)
    lst_in = up / "tar.files"
    lst_in.write_text("".join(p + "\n" for p in todo))  # exactly the Hub's files (a local copy may hold extras)
    subprocess.run(["tar", "-h", "-C", str(dl), "-I", f"zstd -{level} -T8", "-cf", str(tarp),
                    "--files-from", str(lst_in)], check=True)
    lst_in.unlink()
    lst = subprocess.run(["tar", "-I", "zstd -d", "-tf", str(tarp)], check=True, capture_output=True, text=True).stdout
    n_in = sum(1 for x in lst.splitlines() if not x.endswith("/"))
    if n_in != len(todo):
        raise SystemExit(f"RA_FAIL {tarp}: {n_in} files in the archive, {len(todo)} expected")
    man["tar"], man["tar_size"], man["tar_sha256"] = tarp.name, tarp.stat().st_size, sha_file(tarp)
    (up / f"{base}.tar.manifest.json").write_text(json.dumps(man, indent=1))
    gb = sum(v["size"] for v in man["files"].values()) / 1e9
    say(f"RA_TARRED {tarp.name} {gb:.2f} -> {man['tar_size'] / 1e9:.2f} GB")
    r.upload(up)
    r.verify(up)
    r.delete(todo, f"{prefix}/ replaced by {tarp.name}")
    shutil.rmtree(up)
    if not local_src:
        shutil.rmtree(dl / base, ignore_errors=True)


def main(argv=None) -> None:
    """CLI."""
    ap = argparse.ArgumentParser(description="Re-archive a K-FAC/QAD assets repo on the Hub")
    ap.add_argument("repo")
    ap.add_argument("group", choices=("dropnpy", "kfpack", "zst", "tar", "squash"))
    ap.add_argument("prefix", nargs="?", default="")
    ap.add_argument("--repo-type", default="dataset")
    ap.add_argument("--stage", required=True)
    ap.add_argument("--level", type=int, default=None)
    ap.add_argument("--min-mb", type=float, default=1.0)
    ap.add_argument("--batch", type=int, default=8, help="kfpack: upload + verify + delete every N packed files")
    ap.add_argument("--local-src", default=None, help="tar: verified local copy of PREFIX/ (basename == PREFIX)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    r = Repo(a.repo, a.repo_type, Path(a.stage), a.dry_run)
    sp = state_path(r, a.group, a.prefix)
    if sp.exists() and json.loads(sp.read_text()).get("done"):
        say(f"RA_SKIP {a.group} {a.prefix} already done ({sp})")
        return
    t0 = time.time()
    if a.group == "dropnpy":
        g_dropnpy(r, a.prefix)
    elif a.group == "kfpack":
        g_kfpack(r, a.prefix, a.level or 3, a.batch)
    elif a.group == "zst":
        g_zst(r, a.prefix, a.level or 3, a.min_mb)
    elif a.group == "tar":
        g_tar(r, a.prefix, a.level or 19, a.local_src)
    elif a.dry_run:
        say("RA_DRY squash")
    else:
        r.api.super_squash_history(repo_id=r.id, repo_type=r.type,
                                   commit_message="Squash history after re-archiving (frees deleted blobs)")
        say(f"RA_SQUASHED {r.id}")
    if not a.dry_run:
        sp.write_text(json.dumps({"done": True, "sec": round(time.time() - t0)}))
    say(f"RA_DONE {a.group} {a.prefix} {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
