from __future__ import annotations

import json
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Dict, Tuple

from backend.cli.console_server import create_console_server
from backend.cli.main import build_parser

REPO_ROOT = Path(__file__).resolve().parents[1]
FRONTEND_DIR = REPO_ROOT / "frontend"


def _http_request(
    base_url: str,
    path: str,
    *,
    method: str = "GET",
    body: Dict[str, Any] | None = None,
    headers: Dict[str, str] | None = None,
) -> Tuple[int, Dict[str, str], bytes]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req_headers = dict(headers or {})
    if data is not None:
        req_headers.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(f"{base_url}{path}", data=data, headers=req_headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, dict(resp.headers.items()), resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, dict(exc.headers.items()), exc.read()


class TestM33ConsoleAndFrontend(unittest.TestCase):
    def test_01_cli_ui_subcommand_and_loopback_enforcement(self) -> None:
        parser = build_parser()
        ns = parser.parse_args(["ui", "--host", "127.0.0.1", "--port", "8765"])
        self.assertEqual(ns.command, "ui")
        self.assertEqual(ns.host, "127.0.0.1")
        self.assertEqual(ns.port, 8765)

        # Reject non-loopback bind (0.0.0.0 / LAN IP)
        with self.assertRaises(ValueError):
            create_console_server(host="0.0.0.0", port=0)

    def test_02_live_console_api_jobs_manifests_video_range_and_security(self) -> None:
        with TemporaryDirectory() as td:
            root = Path(td)
            jobs_root = root / "jobs"
            refs_root = root / "refs"
            dist_root = root / "dist"
            jobs_root.mkdir()
            refs_root.mkdir()
            dist_root.mkdir()

            # Create a writable sample job with mp4 + qa + compiled script
            job_dir = jobs_root / "demo_job"
            job_dir.mkdir()
            (job_dir / "final.mp4").write_bytes(b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ")
            (job_dir / "qa_report.json").write_text(
                json.dumps({"passed": True, "checks": [{"check_id": 1, "name": "av_sync", "status": "PASS", "summary": "ok"}]}),
                encoding="utf-8",
            )
            (job_dir / "02_script_compiled.json").write_text(
                json.dumps({"chapters": [{"chapter_id": "ch01", "title": "Intro", "beat_count": 2, "est_total_dur_ms": 12000}]}),
                encoding="utf-8",
            )
            # Create a local import manifest
            (refs_root / "import_manifest.json").write_text(
                json.dumps(
                    {
                        "manifest_id": "science_pack",
                        "source_label": "local_dir",
                        "items": [
                            {"item_id": "a", "status": "analyzed"},
                            {"item_id": "b", "status": "pending"},
                        ],
                    }
                ),
                encoding="utf-8",
            )
            # Create minimal static dist
            (dist_root / "index.html").write_text("<html><body>KnowFlow Console</body></html>", encoding="utf-8")

            server, _ = create_console_server(
                host="127.0.0.1",
                port=0,
                jobs_root=jobs_root,
                refs_root=refs_root,
                examples_root=REPO_ROOT / "examples",
                frontend_dist=dist_root,
            )
            port = server.server_address[1]
            base = f"http://127.0.0.1:{port}"
            th = threading.Thread(target=server.serve_forever, daemon=True)
            th.start()
            try:
                # 1. Health & Jobs & Manifests
                st, _, raw = _http_request(base, "/api/health")
                self.assertEqual(st, 200)
                self.assertTrue(json.loads(raw)["ok"])

                st_j, _, raw_j = _http_request(base, "/api/jobs")
                self.assertEqual(st_j, 200)
                job_ids = [j["job_id"] for j in json.loads(raw_j)["jobs"]]
                self.assertIn("demo_job", job_ids)
                self.assertIn("first_3min_video", job_ids)

                st_m, _, raw_m = _http_request(base, "/api/manifests")
                self.assertEqual(st_m, 200)
                mfs = json.loads(raw_m)["manifests"]
                self.assertEqual(len(mfs), 1)
                self.assertEqual(mfs[0]["manifest_id"], "science_pack")
                self.assertEqual(mfs[0]["status_counts"]["analyzed"], 1)

                # 2. Detail & HTTP 206 Video Range seeking
                st_d, _, raw_d = _http_request(base, "/api/jobs/demo_job/detail")
                self.assertEqual(st_d, 200)
                self.assertTrue(json.loads(raw_d)["job"]["qa_report"]["passed"])

                st_r, hdrs_r, raw_r = _http_request(base, "/api/jobs/demo_job/video", headers={"Range": "bytes=0-9"})
                self.assertEqual(st_r, 206)
                self.assertEqual(raw_r, b"0123456789")
                self.assertEqual(hdrs_r.get("Content-Range"), "bytes 0-9/36")

                # 3. CSRF non-loopback Origin rejected on POST
                st_csrf, _, raw_csrf = _http_request(
                    base,
                    "/api/jobs/demo_job/retake",
                    method="POST",
                    body={"chapter": "ch01"},
                    headers={"Origin": "https://evil.example"},
                )
                self.assertEqual(st_csrf, 403)
                self.assertEqual(json.loads(raw_csrf)["error_code"], "FORBIDDEN_ORIGIN")

                # 4. Readonly example rejected cleanly
                st_ro, _, raw_ro = _http_request(
                    base,
                    "/api/jobs/first_3min_video/retake",
                    method="POST",
                    body={"chapter": "ch01"},
                    headers={"Origin": "http://127.0.0.1:5173"},
                )
                self.assertEqual(st_ro, 400)
                self.assertEqual(json.loads(raw_ro)["error_code"], "READONLY_EXAMPLE")

                # 5. Chapter injection rejected
                st_bad, _, raw_bad = _http_request(
                    base,
                    "/api/jobs/demo_job/retake",
                    method="POST",
                    body={"chapter": "--prod"},
                    headers={"Origin": "http://127.0.0.1:5173"},
                )
                self.assertEqual(st_bad, 400)
                self.assertEqual(json.loads(raw_bad)["error_code"], "INVALID_CHAPTER_ID")

                # 6. Static dist serving + path traversal blocked
                st_idx, _, raw_idx = _http_request(base, "/")
                self.assertEqual(st_idx, 200)
                self.assertIn(b"KnowFlow Console", raw_idx)

                st_trav, _, _ = _http_request(base, "/..%2F..%2Fetc%2Fpasswd")
                self.assertEqual(st_trav, 400)

                # 7. Real background retake execution & scrubbed logs
                st_rt, _, raw_rt = _http_request(
                    base,
                    "/api/jobs/demo_job/retake",
                    method="POST",
                    body={"chapter": "ch01", "force": True},
                    headers={"Origin": "http://127.0.0.1:5173"},
                )
                self.assertEqual(st_rt, 202)
                self.assertTrue(json.loads(raw_rt)["ok"])

                # Poll logs until background retake completes (demo_job lacks full storyboard, so CLI returns structured error)
                final_logs: Dict[str, Any] = {}
                for _ in range(40):
                    _, _, raw_l = _http_request(base, "/api/jobs/demo_job/logs")
                    final_logs = json.loads(raw_l)
                    if final_logs["task"]["status"] in ("succeeded", "failed"):
                        break
                    time.sleep(0.15)
                self.assertIn(final_logs["task"]["status"], ("succeeded", "failed"))
                self.assertGreaterEqual(len(final_logs["lines"]), 2)
            finally:
                server.shutdown()
                server.server_close()

    def test_03_frontend_frozen_4_panels_and_project_files(self) -> None:
        for rel in (
            "package.json",
            "tsconfig.json",
            "vite.config.ts",
            "index.html",
            "src/main.tsx",
            "src/App.tsx",
            "src/api.ts",
            "src/types.ts",
            "src/i18n.ts",
            "src/styles.css",
        ):
            self.assertTrue((FRONTEND_DIR / rel).is_file(), f"Missing frontend/{rel}")

        app_tsx = (FRONTEND_DIR / "src" / "App.tsx").read_text(encoding="utf-8")
        # Verify all 4 frozen M3-3 panels exist
        for label in (
            'aria-label="Jobs and Import Manifests"',
            'aria-label="Pipeline Progress and Live Logs"',
            'aria-label="Video and QA Preview"',
            'aria-label="Single-Chapter Retake"',
        ):
            self.assertIn(label, app_tsx)

        pkg = json.loads((FRONTEND_DIR / "package.json").read_text(encoding="utf-8"))
        self.assertIn("react", pkg["dependencies"])
        self.assertIn("vite", pkg["devDependencies"])
        self.assertIn("build", pkg["scripts"])


    def test_04_round1_adversarial_regressions(self) -> None:
        # 1. Strict boolean validation rejects string "false" / "0" (P1-1)
        with TemporaryDirectory() as td:
            root = Path(td)
            jobs_root = root / "jobs"
            dist_root = root / "dist"
            jobs_root.mkdir()
            dist_root.mkdir()
            (jobs_root / "job_a").mkdir()
            (dist_root / "index.html").write_text("<html>ok</html>", encoding="utf-8")
            secret = root / "outside.txt"
            secret.write_text("secret", encoding="utf-8")
            (dist_root / "leak_noext").symlink_to(secret)

            server, _ = create_console_server(
                host="127.0.0.1",
                port=0,
                jobs_root=jobs_root,
                refs_root=root / "refs",
                examples_root=root / "examples",
                frontend_dist=dist_root,
            )
            base = f"http://127.0.0.1:{server.server_address[1]}"
            th = threading.Thread(target=server.serve_forever, daemon=True)
            th.start()
            try:
                st_b, _, raw_b = _http_request(
                    base,
                    "/api/jobs/job_a/retake",
                    method="POST",
                    body={"chapter": "ch01", "sync_storyboard": "false"},
                    headers={"Origin": "http://127.0.0.1:5173"},
                )
                self.assertEqual(st_b, 400)
                self.assertEqual(json.loads(raw_b)["error_code"], "INVALID_FLAG")

                # 2. Userinfo Origin bypass rejected (P2-1)
                st_o, _, raw_o = _http_request(
                    base,
                    "/api/jobs/job_a/retake",
                    method="POST",
                    body={"chapter": "ch01"},
                    headers={"Origin": "http://evil.com@127.0.0.1:5173"},
                )
                self.assertEqual(st_o, 403)
                self.assertEqual(json.loads(raw_o)["error_code"], "FORBIDDEN_ORIGIN")

                # 3. Extensionless symlink inside dist/ returns 403 (P2-4)
                st_sym, _, _ = _http_request(base, "/leak_noext")
                self.assertEqual(st_sym, 403)
            finally:
                server.shutdown()
                server.server_close()

        # 4. IPv6 loopback (::1) server creation uses AF_INET6 cleanly when IPv6 is available (P1-2)
        try:
            srv6, _ = create_console_server(host="::1", port=0)
            try:
                self.assertEqual(srv6.address_family.name, "AF_INET6")
            finally:
                srv6.server_close()
        except OSError:
            pass



    def test_05_zero_build_fallback_console_and_npmrc_pinning(self) -> None:
        # Verify frontend/.npmrc and exact version pinning exist
        npmrc = FRONTEND_DIR / ".npmrc"
        self.assertTrue(npmrc.is_file(), "Missing frontend/.npmrc")
        self.assertIn("legacy-peer-deps=true", npmrc.read_text(encoding="utf-8"))
        pkg = json.loads((FRONTEND_DIR / "package.json").read_text(encoding="utf-8"))
        for ver in list(pkg["dependencies"].values()) + list(pkg["devDependencies"].values()):
            self.assertFalse(ver.startswith("^") or ver.startswith("~"), f"Unpinned version: {ver}")

        # Verify zero-build fallback HTML is served when frontend_dist does not exist
        with TemporaryDirectory() as td:
            root = Path(td)
            missing_dist = root / "dist_not_built"
            server, _ = create_console_server(
                host="127.0.0.1",
                port=0,
                jobs_root=root / "jobs",
                refs_root=root / "refs",
                examples_root=REPO_ROOT / "examples",
                frontend_dist=missing_dist,
            )
            base = f"http://127.0.0.1:{server.server_address[1]}"
            th = threading.Thread(target=server.serve_forever, daemon=True)
            th.start()
            try:
                st, hdrs, raw = _http_request(base, "/")
                self.assertEqual(st, 200)
                self.assertEqual(hdrs.get("X-KnowFlow-UI-Mode"), "builtin-fallback")
                self.assertIn(b"KnowFlow Studio", raw)
                self.assertIn(b"/api/jobs", raw)

                # Path traversal is still blocked with 400 even without dist/
                st_trav, _, _ = _http_request(base, "/..%2F..%2Fetc%2Fpasswd")
                self.assertEqual(st_trav, 400)

                # Missing asset with extension returns 404 cleanly
                st_404, _, _ = _http_request(base, "/assets/missing.js")
                self.assertEqual(st_404, 404)

                # Dotfile subpaths return 404 (never SPA fallback)
                st_dot, _, _ = _http_request(base, "/.git/config")
                self.assertEqual(st_dot, 404)
            finally:
                server.shutdown()
                server.server_close()

        with TemporaryDirectory() as td:
            root = Path(td)
            dangling_dist = root / "dangling_dist"
            dangling_dist.symlink_to(root / "nonexistent_target")
            server, _ = create_console_server(
                host="127.0.0.1",
                port=0,
                jobs_root=root / "jobs",
                refs_root=root / "refs",
                examples_root=REPO_ROOT / "examples",
                frontend_dist=dangling_dist,
            )
            base = f"http://127.0.0.1:{server.server_address[1]}"
            th = threading.Thread(target=server.serve_forever, daemon=True)
            th.start()
            try:
                st_dang, _, _ = _http_request(base, "/")
                self.assertEqual(st_dang, 403)
            finally:
                server.shutdown()
                server.server_close()


    def test_06_beginner_studio_workflow_apis(self) -> None:
        with TemporaryDirectory() as td:
            root = Path(td)
            jobs_root = root / "jobs"
            server, _ = create_console_server(
                host="127.0.0.1",
                port=0,
                jobs_root=jobs_root,
                refs_root=root / "refs",
                examples_root=REPO_ROOT / "examples",
                frontend_dist=root / "no_dist",
            )
            base = f"http://127.0.0.1:{server.server_address[1]}"
            th = threading.Thread(target=server.serve_forever, daemon=True)
            th.start()
            try:
                hdr = {"Origin": "http://127.0.0.1:8765"}
                # 1. Create new project
                st, _, raw = _http_request(base, "/api/jobs", method="POST", body={"job_id": "sky_test_01", "title": "为什么天空是蓝色的", "topic": "瑞利散射"}, headers=hdr)
                self.assertEqual(st, 201)
                self.assertTrue(json.loads(raw)["ok"])

                # 2. Edit script & storyboard
                st_s, _, _ = _http_request(base, "/api/jobs/sky_test_01/script", method="POST", body={"content": "## [ch01] 测试\n[beat:b01] 你好科普世界\n"}, headers=hdr)
                self.assertEqual(st_s, 200)
                st_b, _, _ = _http_request(base, "/api/jobs/sky_test_01/storyboard", method="POST", body={"content": "schema_version: '1.0'\nchapters: []\n"}, headers=hdr)
                self.assertEqual(st_b, 200)

                # 3. Upload drag-and-drop asset & reject unsupported exe
                req_up = urllib.request.Request(
                    f"{base}/api/jobs/sky_test_01/assets",
                    data=b"hello ref note",
                    headers={**hdr, "X-Filename": "ref_note.txt", "Content-Type": "application/octet-stream"},
                    method="POST",
                )
                with urllib.request.urlopen(req_up, timeout=10) as resp:
                    self.assertEqual(resp.status, 201)

                req_bad = urllib.request.Request(
                    f"{base}/api/jobs/sky_test_01/assets",
                    data=b"bad",
                    headers={**hdr, "X-Filename": "malware.sh", "Content-Type": "application/octet-stream"},
                    method="POST",
                )
                try:
                    urllib.request.urlopen(req_bad, timeout=10)
                    self.fail("Expected 400 for .sh upload")
                except urllib.error.HTTPError as exc:
                    self.assertEqual(exc.code, 400)

                # 4. List files & download file & block traversal
                st_fl, _, raw_fl = _http_request(base, "/api/jobs/sky_test_01/files")
                self.assertEqual(st_fl, 200)
                rels = [f["rel_path"] for f in json.loads(raw_fl)["files"]]
                self.assertIn("assets/ref_note.txt", rels)
                self.assertIn("02_script.md", rels)

                st_get, hdrs_get, raw_get = _http_request(base, "/api/jobs/sky_test_01/file/assets/ref_note.txt?download=1")
                self.assertEqual(st_get, 200)
                self.assertEqual(raw_get, b"hello ref note")
                self.assertIn("attachment", hdrs_get.get("Content-Disposition", ""))

                st_tr, _, _ = _http_request(base, "/api/jobs/sky_test_01/file/..%2F..%2Fetc%2Fpasswd")
                self.assertEqual(st_tr, 400)

                # 5. Delete asset & reject readonly example mutations
                st_del, _, _ = _http_request(base, "/api/jobs/sky_test_01/assets/ref_note.txt", method="DELETE", headers=hdr)
                self.assertEqual(st_del, 200)

                st_ro, _, _ = _http_request(base, "/api/jobs/first_3min_video/script", method="POST", body={"content": "x"}, headers=hdr)
                self.assertEqual(st_ro, 400)

                # 6. Regression: traversal filename rejected with 400 & broken symlink assets/ returns 403
                req_tr = urllib.request.Request(
                    f"{base}/api/jobs/sky_test_01/assets",
                    data=b"bad",
                    headers={**hdr, "X-Filename": "../escape.txt", "Content-Type": "application/octet-stream"},
                    method="POST",
                )
                try:
                    urllib.request.urlopen(req_tr, timeout=10)
                    self.fail("Expected 400 for traversal filename")
                except urllib.error.HTTPError as exc:
                    self.assertEqual(exc.code, 400)

                broken_job = jobs_root / "broken_sym_job"
                broken_job.mkdir()
                (broken_job / "assets").symlink_to(root / "nonexistent_assets_target")
                req_bs = urllib.request.Request(
                    f"{base}/api/jobs/broken_sym_job/assets",
                    data=b"bad",
                    headers={**hdr, "X-Filename": "a.txt", "Content-Type": "application/octet-stream"},
                    method="POST",
                )
                try:
                    urllib.request.urlopen(req_bs, timeout=10)
                    self.fail("Expected 403 for broken symlink assets/")
                except urllib.error.HTTPError as exc:
                    self.assertEqual(exc.code, 403)
            finally:
                server.shutdown()
                server.server_close()

if __name__ == "__main__":
    unittest.main()
