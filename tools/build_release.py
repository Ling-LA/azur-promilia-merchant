"""Build the Windows distribution and the backward-compatible update assets."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from merchant.updater import package_path  # noqa: E402


def build(output, revision="HEAD"):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT)

    commit = git("rev-parse", "--verify", f"{revision}^{{commit}}").decode().strip()
    names = git("ls-tree", "-rz", "--name-only", commit).decode("utf-8").split("\0")
    names = sorted(name for name in names if name and package_path(name))
    source = io.BytesIO(git("archive", "--format=zip", "-0", commit, "--", *names))
    with ZipFile(source) as files:
        version = files.read("VERSION").decode("ascii").strip()
        output.mkdir(parents=True, exist_ok=True)
        archive = output / f"azur-promilia-merchant-{version}.zip"
        hashes = {}
        with ZipFile(archive, "w", ZIP_DEFLATED) as target:
            for name in names:
                data = files.read(name)
                target.writestr(name, data)
                hashes[name] = hashlib.sha256(data).hexdigest()
    manifest = {
        "version": version,
        "archive": archive.name,
        "size": archive.stat().st_size,
        "sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
        "files": hashes,
    }
    path = archive.with_suffix(".json")
    path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    # The 1.0.2 updater validates each path before installing an update.
    # New installations also get a native entry that can run before Python exists.
    windows = output / f"azur-promilia-merchant-{version}-windows.zip"
    with ZipFile(archive) as app, ZipFile(windows, "w", ZIP_DEFLATED) as full:
        for name in app.namelist():
            full.writestr(name, app.read(name))
        for name in ("启动行商.vbs", "tools/install_python.ps1"):
            full.writestr(name, git("show", f"{commit}:{name}"))
    return archive, path, windows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "dist")
    parser.add_argument("--revision", default="HEAD")
    args = parser.parse_args()
    for path in build(args.output, args.revision):
        print(path)
