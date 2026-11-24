"""
Download the archived data/ and results/ folders.

Each entry of the config section `downloads` is the URL of a zip archive whose
top-level folder has the same name as the entry (data.zip -> data/, results.zip ->
results/). The archive is streamed to a temporary file and unpacked into the
repository root.

Existing files are never overwritten silently: if the archive contains files that
already exist locally with different content, nothing is unpacked unless --force is
given. Identical files are not a conflict. <folder>/README.md is tracked in git and
always kept from the repository, never taken from the archive.

    python -m llm_featsel.download                 # data + results
    python -m llm_featsel.download data            # only data/
    python -m llm_featsel.download results --force
"""

import argparse
import shutil
import sys
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

from .config import display_path, load_config

CHUNK = 1 << 20


def fetch(url: str, dest: Path) -> None:
    """Stream url to dest, printing progress (the size is often unknown for zipped shares)."""
    req = urllib.request.Request(url, headers={"User-Agent": "llm-featsel-downloader"})
    with urllib.request.urlopen(req) as resp, open(dest, "wb") as out:
        total = int(resp.headers.get("Content-Length") or 0)
        done, t0, last = 0, time.time(), 0.0
        while chunk := resp.read(CHUNK):
            out.write(chunk)
            done += len(chunk)
            if time.time() - last > 1:
                last = time.time()
                rate = done / max(last - t0, 1e-9) / 1e6
                of = f" / {total / 1e6:,.0f}" if total else ""
                print(f"\r  {done / 1e6:,.0f}{of} MB  ({rate:.1f} MB/s)", end="", flush=True)
    print(f"\r  {done / 1e6:,.1f} MB downloaded in {time.time() - t0:.0f} s" + " " * 20)


def _same_content(zf: zipfile.ZipFile, info: zipfile.ZipInfo, path: Path) -> bool:
    if path.stat().st_size != info.file_size:
        return False
    with zf.open(info) as a, open(path, "rb") as b:
        while True:
            x, y = a.read(CHUNK), b.read(CHUNK)
            if x != y:
                return False
            if not x:
                return True


def unpack(archive: Path, name: str, root: Path, force: bool) -> int:
    """Unpack the members under name/ into root. Returns the number of files written."""
    root = root.resolve()
    with zipfile.ZipFile(archive) as zf:
        members, conflicts = [], []
        for info in zf.infolist():
            rel = PurePosixPath(info.filename)
            if rel.is_absolute() or ".." in rel.parts or not rel.parts or rel.parts[0] != name:
                raise ValueError(f"Unexpected entry {info.filename!r}: the archive must contain only {name}/")
            if info.is_dir() or rel == PurePosixPath(name, "README.md"):
                continue
            target = root.joinpath(*rel.parts)
            if target.is_symlink() or (target.exists() and not _same_content(zf, info, target)):
                conflicts.append(rel)
            members.append((info, target))

        if conflicts and not force:
            shown = "\n".join(f"    {c}" for c in conflicts[:10])
            more = f"\n    ... and {len(conflicts) - 10} more" if len(conflicts) > 10 else ""
            raise FileExistsError(
                f"{len(conflicts)} file(s) in {name}/ already exist with different content:\n"
                f"{shown}{more}\n  Nothing was unpacked. Rerun with --force to overwrite them.")

        written = 0
        for info, target in members:
            if target.is_symlink():
                target.unlink()
            elif target.exists() and _same_content(zf, info, target):
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst, CHUNK)
            written += 1
    return written


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folders", nargs="*", help="entries of `downloads` in the config (default: all)")
    ap.add_argument("--config", default=None)
    ap.add_argument("--force", action="store_true", help="overwrite local files that differ")
    ap.add_argument("--root", default=None,
                    help="unpack here (default: $LLMFS_DATA_ROOT, else the repository root)")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    sources = cfg.get("downloads") or {}
    folders = args.folders or list(sources)
    unknown = [f for f in folders if f not in sources]
    if unknown:
        ap.error(f"not in the config's downloads section: {unknown} (known: {list(sources)})")
    root = Path(args.root) if args.root else cfg["data_root"]   # $LLMFS_DATA_ROOT or the repo

    for name in folders:
        print(f"[{name}] {sources[name]}")
        root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root, prefix=f".download_{name}_") as tmp:  # same disk as the target
            archive = Path(tmp) / f"{name}.zip"
            fetch(sources[name], archive)
            try:
                n = unpack(archive, name, root, args.force)
            except (FileExistsError, ValueError, zipfile.BadZipFile) as e:
                print(f"[{name}] {e}", file=sys.stderr)
                return 1
        print(f"[{name}] {n:,} files written to {display_path(root / name)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
