"""Update the source distribution from the project's public GitHub releases."""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
from contextlib import contextmanager
from dataclasses import dataclass
import tempfile
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener
from uuid import uuid4
from zipfile import ZipFile


REPOSITORY = "Ling-LA/azur-promilia-merchant"
RELEASES = f"https://github.com/{REPOSITORY}/releases"
_API = f"https://api.github.com/repos/{REPOSITORY}/releases/latest"
_VERSION = re.compile(r"(?:0|[1-9]\d{0,8})(?:\.(?:0|[1-9]\d{0,8})){2}", re.ASCII)
_DIGEST = re.compile(r"[a-f0-9]{64}")
_ARCHIVE_LIMIT = 128 * 1024**2
_ROOT_FILES = {
    "VERSION",
    "README.md",
    "requirements.txt",
    "merchant_tool.py",
    "merchant_ui.py",
    "启动行商.pyw",
    "启动行商.cmd",
    "policy.json",
}
_REQUIRED = {
    "VERSION",
    "启动行商.pyw",
    "merchant_ui.py",
    "merchant_tool.py",
    "merchant/updater.py",
}
_DEVICE = re.compile(r"(?:con|prn|aux|nul|com[1-9¹²³]|lpt[1-9¹²³])(?:\..*)?$", re.I)
_INTERNAL = "data/updates"


class UpdateError(RuntimeError):
    pass


class UpdateBusy(UpdateError):
    pass


@dataclass(frozen=True)
class Release:
    version: str
    size: int = 0
    archive_digest: str = ""
    manifest_digest: str = ""

    @property
    def stem(self):
        return f"azur-promilia-merchant-{self.version}"

    def asset_url(self, suffix):
        return f"{RELEASES}/download/v{self.version}/{self.stem}.{suffix}"


def _version(value):
    if not isinstance(value, str) or not _VERSION.fullmatch(value):
        raise UpdateError("版本号须为三段非负整数")
    return tuple(map(int, value.split(".")))


def current_version(root):
    try:
        version = _path(root, "VERSION").read_text(encoding="utf-8-sig").strip()
    except FileNotFoundError:
        return "0.0.0"
    _version(version)
    return version


def package_path(name):
    """Paths eligible for a release, including the first-install policy seed."""
    if (
        not isinstance(name, str)
        or not name
        or re.search(r'[\\:\x00-\x1f<>"|?*]', name)
    ):
        return False
    parts = name.split("/")
    if any(
        not part
        or part.startswith(".")
        or part.endswith((".", " "))
        or _DEVICE.fullmatch(part)
        for part in parts
    ):
        return False
    if len(parts) == 1:
        return name in _ROOT_FILES
    folder, _, filename = name.rpartition("/")
    if folder == "merchant":
        return filename.endswith(".py") or filename == "winocr.ps1"
    if folder == "assets":
        return filename.endswith((".npz", ".png"))
    if folder == "profiles/items":
        return filename.endswith(".png")
    return folder == "docs" and filename.endswith((".md", ".png"))


def _path(root, relative):
    path = Path(root)
    for segment in relative.split("/"):
        if (
            segment in ("", ".", "..")
            or "/" in segment
            or "\\" in segment
            or ":" in segment
        ):
            raise UpdateError("更新文件路径无效")
        path = path / segment
        try:
            info = path.lstat()
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
            raise UpdateError(f"更新路径包含链接或重解析点：{relative}")
    return path


def _atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        with temp.open("x", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def _json(path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        return default


def update_status(root):
    return _json(_path(root, f"{_INTERNAL}/status.json"))


def _status(root, version, status, message):
    _atomic_json(
        _path(root, f"{_INTERNAL}/status.json"),
        dict(version=version, status=status, message=message),
    )


class _GithubRedirect(HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, msg, headers, newurl):
        dest = urlsplit(newurl)
        if (
            dest.scheme != "https"
            or dest.hostname
            not in {
                "github.com",
                "api.github.com",
                "release-assets.githubusercontent.com",
                "objects.githubusercontent.com",
            }
            or dest.username
            or dest.password
            or dest.port not in (None, 443)
        ):
            raise UpdateError("更新下载跳转到了非 GitHub 地址")
        return super().redirect_request(request, fp, code, msg, headers, newurl)


def _open(url):
    request = Request(
        url,
        headers={
            "User-Agent": "Azur-Promilia-Merchant-Updater",
            "Accept": "application/json" if url.startswith(_API) else "*/*",
        },
    )
    return build_opener(_GithubRedirect()).open(request, timeout=12)


def _download_json(url, limit, digest=""):
    with _open(url) as response:
        raw = response.read(limit + 1)
    if len(raw) > limit or digest and hashlib.sha256(raw).hexdigest() != digest:
        raise UpdateError("更新元数据超出大小限制或摘要不符")
    return json.loads(raw.decode("utf-8-sig"))


def _latest_web(local):
    # github.com maintains this redirect independently of the REST API quota.
    try:
        with _open(f"{RELEASES}/latest") as response:
            location = urlsplit(response.geturl())
    except HTTPError as exc:
        if exc.code == 404:
            exc.close()
            return None
        raise
    base = f"/{REPOSITORY}/releases"
    if location.scheme != "https" or location.netloc != "github.com":
        raise UpdateError("无法确认最新发布所在的仓库")
    if location.path.rstrip("/") == base:
        return None
    prefix = f"{base}/tag/v"
    if not location.path.startswith(prefix):
        raise UpdateError("无法从 GitHub 最新发布页确认版本")
    version = location.path[len(prefix) :]
    if _version(version) <= local:
        return None
    release = Release(version)
    manifest = _download_json(release.asset_url("json"), 1024**2)
    _manifest(manifest, version)
    size = manifest.get("size")
    if type(size) is not int or not 0 < size <= _ARCHIVE_LIMIT:
        raise UpdateError("发布清单缺少有效的更新包字节数")
    return Release(version, size, manifest["sha256"])


def check_update(root):
    recover_update(root)
    local = _version(current_version(root))
    try:
        record = _download_json(_API, 1024**2)
    except HTTPError as exc:
        if exc.code == 404:
            exc.close()
            return None
        if exc.code in (403, 429):
            exc.close()
            return _latest_web(local)
        raise
    tag = record.get("tag_name", "")
    if (
        record.get("draft")
        or record.get("prerelease")
        or not isinstance(tag, str)
        or not tag.startswith("v")
    ):
        return None
    version = tag[1:]
    if _version(version) <= local:
        return None
    rel = Release(version)
    assets = {
        a["name"]: a
        for a in record.get("assets", ())
        if isinstance(a, dict) and a.get("state") == "uploaded"
    }
    digests = []
    for ext in ("zip", "json"):
        name = f"{rel.stem}.{ext}"
        asset = assets.get(name, {})
        if asset.get("browser_download_url") != rel.asset_url(ext):
            raise UpdateError(f"发布缺少配套更新附件：{name}")
        digest = asset.get("digest")
        if digest and (
            not isinstance(digest, str)
            or not re.fullmatch(r"sha256:[a-f0-9]{64}", digest)
        ):
            raise UpdateError("GitHub 附件摘要格式不正确")
        digests.append(digest[7:] if digest else "")
    size = assets[f"{rel.stem}.zip"].get("size", 0)
    if type(size) is not int or not 0 < size <= _ARCHIVE_LIMIT:
        raise UpdateError("更新包大小无效")
    return Release(version, size, *digests)


def _manifest(value, version):
    _version(version)
    if (
        not isinstance(value, dict)
        or value.get("version") != version
        or value.get("archive") != f"{Release(version).stem}.zip"
    ):
        raise UpdateError("发布清单与请求的版本不一致")
    files = value.get("files")
    if (
        not isinstance(files, dict)
        or not _REQUIRED <= files.keys()
        or len(files) > 5000
    ):
        raise UpdateError("发布清单缺少必要的应用文件或数量异常")
    if not isinstance(value.get("sha256"), str) or not _DIGEST.fullmatch(
        value["sha256"]
    ):
        raise UpdateError("更新包摘要无效")
    seen = set()
    for name, digest in files.items():
        if (
            not package_path(name)
            or name.casefold() in seen
            or not isinstance(digest, str)
            or not _DIGEST.fullmatch(digest)
        ):
            raise UpdateError(f"发布清单含无效文件：{name}")
        seen.add(name.casefold())
    return files


def _notify(progress, stage, done, total):
    if progress is not None:
        progress(stage, done, total)


def _digest(path):
    with path.open("rb") as stream:
        h = hashlib.sha256()
        for chunk in iter(lambda: stream.read(256 * 1024), b""):
            h.update(chunk)
        return h.hexdigest()


def _unpack(bundle, payload, files, progress):
    with ZipFile(bundle) as archive:
        entries = archive.infolist()
        if len(entries) != len(files) or {i.orig_filename for i in entries} != set(
            files
        ):
            raise UpdateError("压缩包文件与发布清单不一致")
        if sum(i.file_size for i in entries) > 256 * 1024**2:
            raise UpdateError("更新包展开后过大")
        _notify(progress, "校验文件", 0, len(files))
        for i, info in enumerate(entries, 1):
            mode = stat.S_IFMT(info.external_attr >> 16)
            if (
                info.orig_filename != info.filename
                or info.is_dir()
                or mode not in (0, stat.S_IFREG)
                or info.flag_bits & 1
                or info.external_attr & 0x410
            ):
                raise UpdateError(f"更新包包含特殊文件：{info.orig_filename}")
            dest = _path(payload, info.filename)
            dest.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(info) as source, dest.open("xb") as out:
                shutil.copyfileobj(source, out, 256 * 1024)
            if _digest(dest) != files[info.filename]:
                raise UpdateError(f"文件校验失败：{info.filename}")
            _notify(progress, "校验文件", i, len(files))


def _initial_presets(root, files):
    # A manually extracted release has no installer history. Its public manifest
    # identifies original templates without registering a user's training images.
    version = current_version(root)
    if version == "0.0.0":
        return None
    installed = _json(_path(root, f"{_INTERNAL}/installed.json"), {}).get("files", {})
    needed = []
    for name, expected in files.items():
        if name.startswith("profiles/items/") and name not in installed:
            preset = _path(root, name)
            if not preset.is_file() or _digest(preset) != expected:
                needed.append(name)
    if not needed:
        return None
    try:
        metadata = _download_json(Release(version).asset_url("json"), 1024**2)
        previous = _manifest(metadata, version)
    except HTTPError as exc:
        exc.close()
        return None
    except (OSError, ValueError, UpdateError):
        return None
    return dict(
        version=version,
        files={name: previous[name] for name in needed if name in previous},
    )


def prepare_update(root, release, progress=None):
    root = Path(root).resolve()
    _version(release.version)
    if _version(release.version) <= _version(current_version(root)):
        raise UpdateError("此版本已安装或比本地版本更旧")
    manifest = _download_json(
        release.asset_url("json"), 1024**2, release.manifest_digest
    )
    files = _manifest(manifest, release.version)
    if release.archive_digest and release.archive_digest != manifest["sha256"]:
        raise UpdateError("发布清单与 GitHub 附件摘要不一致")
    base = _path(root, _INTERNAL)
    base.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(dir=base, prefix="stage-"))
    try:
        bundle = stage / "package.zip"
        digest, length = hashlib.sha256(), 0
        _notify(progress, "下载更新", 0, release.size)
        with _open(release.asset_url("zip")) as response, bundle.open("xb") as out:
            while chunk := response.read(256 * 1024):
                length += len(chunk)
                if length > (release.size or _ARCHIVE_LIMIT) or length > _ARCHIVE_LIMIT:
                    raise UpdateError("下载的更新包大小异常")
                out.write(chunk)
                digest.update(chunk)
                _notify(progress, "下载更新", length, release.size)
        if (release.size and length != release.size) or digest.hexdigest() != manifest[
            "sha256"
        ]:
            raise UpdateError("更新包下载不完整或摘要不符")
        _unpack(bundle, stage / "files", files, progress)
        if current_version(stage / "files") != release.version:
            raise UpdateError("包内版本与发布清单不一致")
        _atomic_json(stage / "manifest.json", manifest)
        baseline = _initial_presets(root, files)
        if baseline:
            _atomic_json(stage / "previous-presets.json", baseline)
        bundle.unlink()
        return stage
    except BaseException:
        shutil.rmtree(stage)
        raise


@contextmanager
def _session(root, exclusive):
    """Kernel-held locks release automatically when a panel or worker exits."""
    lock = _path(root, f"{_INTERNAL}/application.lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open("a+b") as stream:
        if os.name == "nt":
            import msvcrt

            api = ctypes.WinDLL("kernel32", use_last_error=True).LockFileEx
            api.argtypes = (
                ctypes.c_void_p,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_void_p,
            )
            api.restype = ctypes.c_int
            overlapped = ctypes.create_string_buffer(32)
            if not api(
                msvcrt.get_osfhandle(stream.fileno()),
                1 | (2 if exclusive else 0),
                0,
                1,
                0,
                ctypes.byref(overlapped),
            ):
                code = ctypes.get_last_error()
                if code == 33:
                    raise UpdateBusy("另一个管理窗口、工作任务或更新正在运行")
                raise ctypes.WinError(code)
        else:
            import fcntl

            try:
                fcntl.flock(
                    stream,
                    (fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH) | fcntl.LOCK_NB,
                )
            except BlockingIOError:
                raise UpdateBusy("另一个管理窗口、工作任务或更新正在运行") from None
        yield


def application_session(root):
    """Hold a shared lock for the complete lifetime of a dashboard or worker."""
    return _session(root, False)


def _idle(root):
    # This also recognises older workers started before application_session existed.
    from .ui_activity import find_active_job

    jobs = _path(root, "data/jobs")
    if jobs.is_dir() and find_active_job(jobs) is not None:
        raise UpdateBusy("检测到仍在运行的工作任务，已保留当前版本")


def _stage(root, stage):
    base = _path(root, _INTERNAL)
    stage = Path(stage).absolute()
    if stage.parent != base or not re.fullmatch(r"stage-[a-z0-9_]+", stage.name):
        raise UpdateError("安装暂存目录不属于此应用")
    path = _path(base, stage.name)
    if not path.is_dir():
        raise UpdateError("更新暂存目录不存在")
    return path


def _git_files(root):
    if not os.path.lexists(root / ".git"):
        return None, set()

    def git(*args):
        try:
            result = subprocess.run(
                ["git", "--no-optional-locks", "-c", "core.fsmonitor=false", *args],
                cwd=root,
                capture_output=True,
                check=True,
                timeout=30,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise UpdateError(
                "此目录是 Git 工作副本，无法核实本地源码改动；请检查 Git"
            ) from exc
        return result.stdout.decode("utf-8").split("\0")[:-1]

    tracked = set(git("ls-files", "-z"))
    status = git(
        "status", "--porcelain=v1", "-z", "--untracked-files=no", "--no-renames"
    )
    return tracked, {line[3:] for line in status}


def _plan(root, files, old):
    tracked, dirty = _git_files(root)
    changes, conflicts = [], []
    for name in sorted(set(old) | set(files), key=lambda n: (n == "VERSION", n)):
        if name == "policy.json" or not package_path(name):
            continue
        source_hash = files.get(name)
        dest = _path(root, name)
        exists = dest.exists()
        if exists and not dest.is_file():
            raise UpdateError(f"受管文件被目录或特殊文件占用：{name}")
        present_hash = _digest(dest) if exists else None
        if present_hash == source_hash:
            continue
        previous = old.get(name)
        installed_copy = previous is not None and previous == present_hash
        user_changed = tracked is not None and (
            name in dirty or exists and name not in tracked
        )
        if name.startswith("profiles/items/"):
            # A user's trained template may share the public preset's name.
            if (
                not source_hash
                or (not exists and (previous is not None or name in dirty))
                or (exists and not installed_copy)
            ):
                continue
        if (
            user_changed or previous is not None and tracked is None
        ) and not installed_copy:
            conflicts.append(name)
            continue
        changes.append((name, exists))
    if conflicts:
        raise UpdateError(
            "以下程序文件已有本地改动，已保留原文件：" + "、".join(conflicts)
        )
    return changes


def _copy_atomic(source, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp = dest.with_name(f".merchant-update-{uuid4().hex}.tmp")
    try:
        shutil.copy2(source, temp)
        os.replace(temp, dest)
    finally:
        temp.unlink(missing_ok=True)


def _restore(root, journal):
    stage = _stage(root, _path(root, _INTERNAL) / journal["stage"])
    for name, existed in reversed(journal["changes"]):
        if not package_path(name) or name == "policy.json" or type(existed) is not bool:
            raise UpdateError("恢复清单包含无效文件")
        dest = _path(root, name)
        current = _digest(dest) if dest.is_file() else None
        backup = _path(stage, f"backup/{name}")
        if existed and current == _digest(backup) or not existed and current is None:
            continue
        if current != journal["targets"].get(name):
            raise UpdateError(f"恢复时发现文件被其他程序修改：{name}")
        if existed:
            _copy_atomic(backup, dest)
        else:
            dest.unlink(missing_ok=True)
    installed = _path(root, f"{_INTERNAL}/installed.json")
    if journal["had_manifest"]:
        _copy_atomic(_path(stage, "previous.json"), installed)
    else:
        installed.unlink(missing_ok=True)
    _path(root, f"{_INTERNAL}/transaction.json").unlink()
    return stage


def recover_update(root):
    """Restore an interrupted transaction before checking or opening a dashboard."""
    root = Path(root).resolve()
    path = _path(root, f"{_INTERNAL}/transaction.json")
    if not path.is_file():
        return False
    with _session(root, True):
        journal = _json(path)
        if journal is None:
            return False
        _idle(root)
        stage = _restore(root, journal)
        _status(root, journal["version"], "failed", "上次安装被中断，已恢复原版本")
        shutil.rmtree(stage, ignore_errors=True)
        return True


def apply_update(root, stage, progress=None):
    """Apply or roll back before loading the dashboard. Restart in a fresh interpreter."""
    root = Path(root).resolve()
    stage = _stage(root, stage)
    manifest = _json(_path(stage, "manifest.json"))
    version = manifest.get("version") if isinstance(manifest, dict) else None
    tx_path = _path(root, f"{_INTERNAL}/transaction.json")
    try:
        _path(stage, "applying").touch(exist_ok=False)
    except FileExistsError:
        raise UpdateBusy("该暂存包已交给安装进程") from None
    keep_backup = False
    try:
        files = _manifest(manifest, version)
        with _session(root, True):
            _idle(root)
            if tx_path.exists():
                raise UpdateError("另有未完成的更新，请重新启动以恢复")
            if _version(current_version(root)) >= _version(version):
                return False
            installed = _path(root, f"{_INTERNAL}/installed.json")
            old = _json(installed, {}).get("files", {})
            presets = _json(_path(stage, "previous-presets.json"), {})
            if presets.get("version") == current_version(root):
                for name, digest in presets.get("files", {}).items():
                    if (
                        name in files
                        and name.startswith("profiles/items/")
                        and isinstance(digest, str)
                        and _DIGEST.fullmatch(digest)
                    ):
                        old.setdefault(name, digest)
            changes = _plan(root, files, old)
            payload = _path(stage, "files")
            for name, expected in files.items():
                if _digest(_path(payload, name)) != expected:
                    raise UpdateError(f"安装前文件校验失败：{name}")
            for name, existed in changes:
                if existed:
                    backup = _path(stage, f"backup/{name}")
                    backup.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(_path(root, name), backup)
            if installed.exists():
                shutil.copy2(installed, _path(stage, "previous.json"))
            journal = dict(
                version=version,
                stage=stage.name,
                changes=changes,
                targets={name: files.get(name) for name, _ in changes},
                had_manifest=installed.exists(),
            )
            _atomic_json(tx_path, journal)
            try:
                _notify(progress, "安装文件", 0, len(changes))
                for index, (name, existed) in enumerate(changes, 1):
                    dest = _path(root, name)
                    expected_old = (
                        _digest(_path(stage, f"backup/{name}")) if existed else None
                    )
                    if (_digest(dest) if dest.is_file() else None) != expected_old:
                        raise UpdateError(f"安装时文件已被其他程序修改：{name}")
                    if name in files:
                        _copy_atomic(_path(payload, name), dest)
                    else:
                        dest.unlink()
                    _notify(progress, "安装文件", index, len(changes))
                # Store only the release's fingerprints. A custom image never
                # matches them, and a deliberate removal stays removed later.
                managed = {
                    name: digest
                    for name, digest in files.items()
                    if name != "policy.json"
                }
                _atomic_json(installed, dict(version=version, files=managed))
                _status(root, version, "installed", f"已更新至 {version}")
                tx_path.unlink()
            except BaseException as error:
                try:
                    _restore(root, journal)
                except Exception as restore_error:
                    keep_backup = True
                    raise UpdateError(
                        f"更新中断，备份已保留，请重新启动以恢复：{restore_error}"
                    ) from error
                raise
        return True
    except Exception as exc:
        if not isinstance(exc, UpdateBusy):
            _status(root, version, "failed", str(exc))
        raise
    finally:
        if not keep_backup:
            shutil.rmtree(stage, ignore_errors=True)
