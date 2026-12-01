import hashlib
import io
import json
from pathlib import Path
import shutil
import stat
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from merchant import updater as u
from merchant.ui_activity import worker_presence


def sha(data):
    return hashlib.sha256(data).hexdigest()


class UpdaterTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()

    def release(self, version="1.1.0", *, extra=None, mutate_zip=None):
        bare = u.Release(version)
        contents = {key: (f"# {version} {key}\n").encode() for key in u._REQUIRED}
        contents.update(
            {
                "VERSION": (version + "\n").encode(),
                "policy.json": b'{"seed":true}',
                **(extra or {}),
            }
        )
        buffer = io.BytesIO()
        with ZipFile(buffer, "w", compression=ZIP_DEFLATED) as z:
            for name, data in contents.items():
                z.writestr(name, data)
            if mutate_zip:
                mutate_zip(z)
        archive = buffer.getvalue()
        manifest = json.dumps(
            dict(
                version=version,
                archive=bare.stem + ".zip",
                sha256=sha(archive),
                size=len(archive),
                files={name: sha(data) for name, data in contents.items()},
            )
        ).encode()
        assets = [
            {
                "name": f"{bare.stem}.{ext}",
                "size": len(data),
                "digest": "sha256:" + sha(data),
                "state": "uploaded",
                "browser_download_url": bare.asset_url(ext),
            }
            for ext, data in (("json", manifest), ("zip", archive))
        ]
        bodies = {
            u._API: json.dumps(dict(tag_name="v" + version, assets=assets)).encode(),
            bare.asset_url("json"): manifest,
            bare.asset_url("zip"): archive,
        }
        return u.Release(version, len(archive), sha(archive), sha(manifest)), bodies

    def stage(self, version="1.1.0", *, extra=None, mutate_zip=None, progress=None):
        release, bodies = self.release(version, extra=extra, mutate_zip=mutate_zip)
        with patch.object(u, "_open", side_effect=lambda url: io.BytesIO(bodies[url])):
            self.assertEqual(u.check_update(self.root), release)
            return u.prepare_update(self.root, release, progress)

    def write(self, name, data):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path

    def test_first_and_subsequent_updates_keep_state_and_custom_profiles(self):
        self.assertEqual(u.current_version(self.root), "0.0.0")
        policy = self.write("policy.json", b"my options")
        log = self.write("data/jobs/previous/log.txt", b"player log")
        route = self.write("profiles/routes/local.json", b"my route")
        custom = self.write("profiles/items/custom.png", b"my trained pixels")
        events = []
        stage = self.stage(
            extra={
                "profiles/items/custom.png": b"new preset",
                "profiles/items/builtin.png": b"initial",
                "merchant/obsolete.py": b"old",
            },
            progress=lambda *args: events.append(args),
        )
        self.assertFalse((self.root / "merchant_ui.py").exists())
        self.assertTrue(
            u.apply_update(self.root, stage, lambda *args: events.append(args))
        )
        self.assertEqual(u.current_version(self.root), "1.1.0")
        self.assertFalse(stage.exists())
        self.assertEqual(u.update_status(self.root)["status"], "installed")
        for phase in ("下载更新", "校验文件", "安装文件"):
            progress = [
                (n, total) for stage_name, n, total in events if stage_name == phase
            ]
            self.assertEqual(progress[0][0], 0)
            self.assertEqual(progress[-1][0], progress[-1][1])
        stage = self.stage(
            "1.2.0",
            extra={
                "profiles/items/custom.png": b"changed preset",
                "profiles/items/builtin.png": b"updated",
            },
        )
        u.apply_update(self.root, stage)
        self.assertEqual(
            (self.root / "profiles/items/builtin.png").read_bytes(), b"updated"
        )
        self.assertFalse((self.root / "merchant/obsolete.py").exists())
        self.assertEqual(
            [p.read_bytes() for p in (policy, log, route, custom)],
            [b"my options", b"player log", b"my route", b"my trained pixels"],
        )

    def test_manually_extracted_release_updates_untouched_presets_only(self):
        original = {
            "profiles/items/stock.png": b"older stock",
            "profiles/items/trained.png": b"older original",
            "profiles/items/removed.png": b"older removed",
        }
        old_release, old_assets = self.release("1.0.0", extra=original)
        with ZipFile(io.BytesIO(old_assets[old_release.asset_url("zip")])) as archive:
            archive.extractall(self.root)
        trained = self.write("profiles/items/trained.png", b"local training")
        removed = self.root / "profiles/items/removed.png"
        removed.unlink()
        for version in ("1.1.0", "1.2.0"):
            incoming = {path: (version + " pixels").encode() for path in original}
            incoming["profiles/items/new.png"] = b"new preset"
            release, assets = self.release(version, extra=incoming)
            assets[old_release.asset_url("json")] = old_assets[
                old_release.asset_url("json")
            ]
            with patch.object(
                u, "_open", side_effect=lambda url: io.BytesIO(assets[url])
            ):
                u.apply_update(self.root, u.prepare_update(self.root, release))
            self.assertEqual(
                (self.root / "profiles/items/stock.png").read_bytes(),
                incoming["profiles/items/stock.png"],
            )
            self.assertEqual(
                (self.root / "profiles/items/new.png").read_bytes(), b"new preset"
            )
            self.assertEqual(trained.read_bytes(), b"local training")
            self.assertFalse(removed.exists())

    def test_missing_historical_manifest_retains_user_template_and_allows_upgrade(self):
        self.write("VERSION", b"1.0.0")
        path = self.write("profiles/items/shared.png", b"current image")
        release, assets = self.release(
            "1.1.0", extra={"profiles/items/shared.png": b"new preset"}
        )

        def get(url):
            if url not in assets:
                raise HTTPError(url, 404, "no previous manifest", {}, io.BytesIO())
            return io.BytesIO(assets[url])

        with patch.object(u, "_open", side_effect=get):
            u.apply_update(self.root, u.prepare_update(self.root, release))
        self.assertEqual(u.current_version(self.root), "1.1.0")
        self.assertEqual(path.read_bytes(), b"current image")

    def test_old_or_unpublished_releases_do_not_trigger_install(self):
        self.write("VERSION", b"1.1.0\n")
        release, bodies = self.release("1.1.0")
        with patch.object(u, "_open", side_effect=lambda url: io.BytesIO(bodies[url])):
            self.assertIsNone(u.check_update(self.root))
        self.write("VERSION", b"1.0.12")
        bodies[u._API] = b'{"tag_name":"v1.0.9","assets":[]}'
        with patch.object(u, "_open", side_effect=lambda url: io.BytesIO(bodies[url])):
            self.assertIsNone(u.check_update(self.root))
        for flag in ("draft", "prerelease"):
            bodies[u._API] = json.dumps(
                {"tag_name": "v2.0.0", flag: True, "assets": []}
            ).encode()
            with patch.object(
                u, "_open", side_effect=lambda url: io.BytesIO(bodies[url])
            ):
                self.assertIsNone(u.check_update(self.root))
        bodies[u._API] = b'{"tag_name":"v2.0.0","assets":[]}'
        with (
            patch.object(u, "_open", side_effect=lambda url: io.BytesIO(bodies[url])),
            self.assertRaises(u.UpdateError),
        ):
            u.check_update(self.root)

    def test_paths_duplicate_entries_and_link_records_rejected(self):
        for name in (
            "../app.py",
            "merchant/../secret.py",
            "merchant/CON.py",
            "merchant/evil.py:stream",
            "merchant\\file.py",
            "merchant/.secret.py",
            "profiles/routes/my.png",
            "data/jobs/log.txt",
            ".git/config",
            "assets/x.png.",
        ):
            with self.subTest(name=name):
                self.assertFalse(u.package_path(name))
        with self.assertRaises(u.UpdateError):
            self.stage(extra={"merchant/A.py": b"x", "merchant/a.py": b"y"})
        with self.assertRaises(u.UpdateError):
            self.stage(mutate_zip=lambda z: z.writestr("../unexpected.py", b"content"))
        info = ZipInfo("merchant/link.py")
        info.create_system = 3
        info.external_attr = (stat.S_IFLNK | 0o777) << 16
        with self.assertRaises(u.UpdateError):
            u._unpack(
                self._zip_link(info),
                self.root / "unused",
                {"merchant/link.py": sha(b"other")},
                None,
            )
        self.assertFalse((self.root / "unused").exists())
        self.assertFalse((self.root / "unexpected.py").exists())

    def _zip_link(self, info):
        buf = io.BytesIO()
        with ZipFile(buf, "w") as z:
            z.writestr(info, b"other")
        buf.seek(0)
        return buf

    def test_manifest_download_and_staged_payload_are_independently_verified(self):
        release, bodies = self.release()
        for ext in ("json", "zip"):
            broken = {
                **bodies,
                release.asset_url(ext): bodies[release.asset_url(ext)] + b" ",
            }
            with (
                patch.object(
                    u, "_open", side_effect=lambda url: io.BytesIO(broken[url])
                ),
                self.assertRaises(u.UpdateError),
            ):
                u.prepare_update(self.root, release)
        self.assertFalse(any(self.root.glob("data/updates/stage-*")))
        stage = self.stage()
        (stage / "files/merchant_ui.py").write_bytes(b"later corruption")
        with self.assertRaisesRegex(u.UpdateError, "校验"):
            u.apply_update(self.root, stage)
        self.assertEqual(u.current_version(self.root), "0.0.0")
        self.assertEqual(u.update_status(self.root)["status"], "failed")

    def test_open_panel_blocks_install_and_partial_failure_restores_old_bytes(self):
        original = self.write("merchant_ui.py", b"original application")
        stage = self.stage()
        with (
            u.application_session(self.root),
            u.application_session(self.root),
            self.assertRaises(u.UpdateBusy),
        ):
            u.apply_update(self.root, stage)
        self.assertEqual(original.read_bytes(), b"original application")
        stage = self.stage()

        def fail_after_first(stage, done, total):
            if done == 2:
                raise OSError("simulated file error")

        with self.assertRaisesRegex(OSError, "simulated"):
            u.apply_update(self.root, stage, fail_after_first)
        self.assertEqual(original.read_bytes(), b"original application")
        self.assertEqual(u.current_version(self.root), "0.0.0")
        self.assertFalse((self.root / "merchant_tool.py").exists())
        self.assertFalse((self.root / "data/updates/transaction.json").exists())

    def test_legacy_worker_without_shared_application_lock_blocks_install(self):
        job = self.write("data/jobs/older/args.json", b'["pending"]').parent
        stage = self.stage()
        with worker_presence(job), self.assertRaises(u.UpdateBusy):
            u.apply_update(self.root, stage)
        self.assertEqual(u.current_version(self.root), "0.0.0")
        self.assertFalse(stage.exists())

    def test_interrupted_installer_recovers_before_opening_app(self):
        self.write("merchant_ui.py", b"original ui")
        stage = self.stage()
        script = (
            "import os,sys; from merchant.updater import apply_update; "
            "apply_update(sys.argv[1],sys.argv[2], lambda _,done,total: os._exit(33) if done==2 else None)"
        )
        child = subprocess.run(
            [sys.executable, "-B", "-c", script, str(self.root), str(stage)],
            capture_output=True,
        )
        self.assertEqual(child.returncode, 33, child.stderr)
        self.assertTrue((self.root / "data/updates/transaction.json").is_file())
        self.assertTrue(u.recover_update(self.root))
        self.assertEqual((self.root / "merchant_ui.py").read_bytes(), b"original ui")
        self.assertFalse((self.root / "merchant_tool.py").exists())
        self.assertFalse(stage.exists())
        self.assertFalse(u.recover_update(self.root))

    @unittest.skipUnless(shutil.which("git"), "requires Git")
    def test_git_checkout_accepts_policy_changes_then_stops_on_edited_app_code(self):
        self.write("VERSION", b"1.0.0\n")
        policy = self.write("policy.json", b"defaults")
        app = self.write("merchant_ui.py", b"initial")

        def git(*args):
            result = subprocess.run(
                [
                    "git",
                    "-c",
                    "user.name=Local Test",
                    "-c",
                    "user.email=test@localhost",
                    *args,
                ],
                cwd=self.root,
                capture_output=True,
            )
            self.assertEqual(
                result.returncode, 0, result.stderr.decode("utf-8", "replace")
            )

        git("init", "-q")
        git("add", "VERSION", "policy.json", "merchant_ui.py")
        git("commit", "-qm", "initial")
        policy.write_bytes(b"my policy")
        u.apply_update(self.root, self.stage())
        u.apply_update(self.root, self.stage("1.2.0"))
        self.assertEqual(policy.read_bytes(), b"my policy")
        app.write_bytes(b"my uncommitted work")
        with self.assertRaisesRegex(u.UpdateError, "merchant_ui.py"):
            u.apply_update(self.root, self.stage("1.3.0"))
        self.assertEqual(u.current_version(self.root), "1.2.0")
        self.assertEqual(app.read_bytes(), b"my uncommitted work")

    def test_public_latest_redirect_works_without_api_quota_and_without_releases(self):
        release, bodies = self.release()
        for status in (403, 429):
            for dest, expected in (
                (u.RELEASES, None),
                (u.RELEASES + "/tag/v1.1.0", release.version),
            ):
                with self.subTest(status=status, dest=dest):

                    def get(url):
                        if url == u._API:
                            raise HTTPError(url, status, "rate limit", {}, io.BytesIO())
                        if url == u.RELEASES + "/latest":
                            page = io.BytesIO()
                            page.geturl = lambda: dest
                            return page
                        return io.BytesIO(bodies[url])

                    with patch.object(u, "_open", side_effect=get):
                        result = u.check_update(self.root)
                        self.assertEqual(result.version if result else None, expected)
                        if result:
                            self.assertEqual(
                                (result.archive_digest, result.size),
                                (release.archive_digest, release.size),
                            )
                            stage = u.prepare_update(self.root, result)
                            self.assertTrue((stage / "manifest.json").is_file())


if __name__ == "__main__":
    unittest.main()
