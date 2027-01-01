from __future__ import annotations

import re
import unittest
from pathlib import Path
from typing import List

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
README_ZH = REPO_ROOT / "README.md"
README_EN = REPO_ROOT / "README.en.md"
BENCHMARK_REPORT = REPO_ROOT / "examples" / "demo_runs" / "benchmark_v1" / "benchmark_report.md"
CI_WORKFLOW = REPO_ROOT / ".github" / "workflows" / "ci.yml"
THIRD_PARTY_NOTICES = REPO_ROOT / "THIRD_PARTY_NOTICES.md"
LICENSE_FILE = REPO_ROOT / "LICENSE"

_MD_LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
_SECRET_LEAK_RE = re.compile(r"(sk-[A-Za-z0-9]{16,}|AIza[0-9A-Za-z_-]{35}|ghp_[A-Za-z0-9]{36})")
_LOCAL_USER_PATH_RE = re.compile(r"(/Users/[A-Za-z0-9._-]+/|C:\\\\Users\\\\[A-Za-z0-9._-]+\\\\)")


def _extract_relative_links(md_text: str) -> List[str]:
    links: List[str] = []
    for raw in _MD_LINK_RE.findall(md_text):
        target = raw.strip().split()[0]
        if target.startswith(("http://", "https://", "mailto:", "#")):
            continue
        clean = target.split("#", 1)[0]
        if clean:
            links.append(clean)
    return links


class TestM32OssReleaseHygiene(unittest.TestCase):
    def test_01_bilingual_readmes_exist_and_cover_all_required_sections(self) -> None:
        self.assertTrue(README_ZH.is_file(), "README.md missing")
        self.assertTrue(README_EN.is_file(), "README.en.md missing")
        self.assertTrue(LICENSE_FILE.is_file(), "LICENSE missing")
        self.assertTrue(THIRD_PARTY_NOTICES.is_file(), "THIRD_PARTY_NOTICES.md missing")

        zh = README_ZH.read_text(encoding="utf-8")
        en = README_EN.read_text(encoding="utf-8")

        # Cross-links between bilingual READMEs
        self.assertIn("README.en.md", zh)
        self.assertIn("README.md", en)

        # Required 4-step quickstart commands in both READMEs
        for cmd in ("uv sync", "knowflow setup", "knowflow doctor", "knowflow run --demo"):
            self.assertIn(cmd, zh, f"README.md missing quickstart command: {cmd}")
            self.assertIn(cmd, en, f"README.en.md missing quickstart command: {cmd}")

        # Required showcase, compliance, and platform matrix elements
        for required_zh in (
            "examples/first_3min_video/README.md",
            "180.0s",
            "-16.00 LUFS",
            "benchmark_v1",
            "离线静态夹具",
            "单评审",
            "Local Import Manifest",
            "零爬虫",
            "平台支持矩阵",
            "macOS",
            "Linux",
            "Windows",
            "THIRD_PARTY_NOTICES.md",
        ):
            self.assertIn(required_zh, zh, f"README.md missing required token: {required_zh}")

        for required_en in (
            "examples/first_3min_video/README.md",
            "180.0s",
            "-16.00 LUFS",
            "benchmark_v1",
            "Static Offline Fixtures",
            "Single-Rater",
            "Local Import Manifest",
            "Zero Scrapers",
            "Platform Support Matrix",
            "macOS",
            "Linux",
            "Windows",
            "THIRD_PARTY_NOTICES.md",
        ):
            self.assertIn(required_en, en, f"README.en.md missing required token: {required_en}")

    def test_02_zero_broken_relative_links_in_bilingual_readmes(self) -> None:
        for doc in (README_ZH, README_EN):
            text = doc.read_text(encoding="utf-8")
            links = _extract_relative_links(text)
            self.assertGreaterEqual(len(links), 8, f"Too few relative links in {doc.name}")
            for rel in links:
                target = (doc.parent / rel).resolve()
                self.assertTrue(
                    target.exists(),
                    f"Broken relative link in {doc.name}: {rel} -> {target}",
                )

    def test_03_benchmark_numbers_match_checked_in_report(self) -> None:
        self.assertTrue(BENCHMARK_REPORT.is_file(), "benchmark_report.md missing")
        report = BENCHMARK_REPORT.read_text(encoding="utf-8")
        zh = README_ZH.read_text(encoding="utf-8")
        en = README_EN.read_text(encoding="utf-8")

        for metric_token in ("100.0%", "14/14", "2/2", "4.8%", "95.4%", "4.60", "1.93"):
            self.assertIn(metric_token, report, f"benchmark_report.md missing {metric_token}")
            self.assertIn(metric_token, zh, f"README.md benchmark drift for {metric_token}")
            self.assertIn(metric_token, en, f"README.en.md benchmark drift for {metric_token}")

    def test_04_ci_workflow_valid_yaml_and_cross_platform(self) -> None:
        self.assertTrue(CI_WORKFLOW.is_file(), ".github/workflows/ci.yml missing")
        cfg = yaml.safe_load(CI_WORKFLOW.read_text(encoding="utf-8"))
        self.assertIsInstance(cfg, dict)
        jobs = cfg.get("jobs")
        self.assertIsInstance(jobs, dict)
        runners = {str(job.get("runs-on")) for job in jobs.values() if isinstance(job, dict)}
        self.assertIn("ubuntu-latest", runners)
        self.assertIn("macos-latest", runners)
        self.assertIn("windows-latest", runners)

        # Ensure minimal read-only permissions and core quickstart/test commands are covered
        self.assertEqual(cfg.get("permissions"), {"contents": "read"})
        raw_ci = CI_WORKFLOW.read_text(encoding="utf-8")
        for token in ("uv sync", "knowflow setup", "knowflow doctor", "knowflow run --demo", "unittest"):
            self.assertIn(token, raw_ci, f"CI workflow missing step token: {token}")

    def test_05_no_leaked_secrets_or_personal_paths_in_source_and_docs(self) -> None:
        scan_roots = [
            REPO_ROOT / "backend",
            REPO_ROOT / "benchmarks",
            REPO_ROOT / "skills",
            REPO_ROOT / "docs",
        ]
        scan_files: List[Path] = [README_ZH, README_EN, CI_WORKFLOW]
        for root in scan_roots:
            if root.is_dir():
                for p in root.rglob("*"):
                    if p.is_file() and p.suffix in (".py", ".md", ".yaml", ".yml", ".json"):
                        scan_files.append(p)

        for f in scan_files:
            text = f.read_text(encoding="utf-8", errors="replace")
            self.assertIsNone(
                _SECRET_LEAK_RE.search(text),
                f"Potential secret token leaked in {f.relative_to(REPO_ROOT)}",
            )
            # Allow generic docstring placeholder `/Users/<user>/` in security.py, reject real usernames
            if f.name != "security.py":
                self.assertIsNone(
                    _LOCAL_USER_PATH_RE.search(text),
                    f"Hardcoded local user path found in {f.relative_to(REPO_ROOT)}",
                )


    def test_06_documented_cli_commands_parse_docs_links_gitignore_and_benchmark_cli(self) -> None:
        import io
        import json
        import tempfile
        from contextlib import redirect_stdout
        from backend.cli.main import build_parser
        from benchmarks import run_benchmark

        # 1. All core CLI commands documented in READMEs parse cleanly against build_parser()
        parser = build_parser()
        for argv in (
            ["setup", "--skip-render", "--skip-fonts"],
            ["doctor", "--json"],
            ["run", "--demo", "--job-dir", "./jobs/demo_out"],
            ["retake", "--job-dir", "./jobs/my_project", "--chapter", "ch02"],
            ["ref", "import-manifest", "./local_refs", "--manifest", "./refs/import_manifest.json"],
            ["ref", "analyze-account", "./local_refs", "--output-dir", "./refs/style_profile"],
            ["run", "--job-dir", "./jobs/my_project", "--style-profile", "./refs/style_profile"],
        ):
            ns = parser.parse_args(argv)
            self.assertIsNotNone(ns)

        # 2. Ensure phantom subcommand `knowflow align-server` is NOT documented in READMEs
        for doc in (README_ZH, README_EN):
            self.assertNotIn("knowflow align-server", doc.read_text(encoding="utf-8"))

        # 3. All relative links under docs/**/*.md resolve cleanly
        docs_dir = REPO_ROOT / "docs"
        for md in docs_dir.rglob("*.md"):
            for rel in _extract_relative_links(md.read_text(encoding="utf-8")):
                target = (md.parent / rel).resolve()
                self.assertTrue(target.exists(), f"Broken link in {md.relative_to(REPO_ROOT)}: {rel}")

        # 4. Root .gitignore ignores ._* and zero AppleDouble ._* files exist in repo
        gi = REPO_ROOT / ".gitignore"
        self.assertTrue(gi.is_file(), ".gitignore missing")
        self.assertIn("._*", gi.read_text(encoding="utf-8"))
        junk = [p for p in REPO_ROOT.rglob("._*") if ".git" not in p.parts and ".venv" not in p.parts]
        self.assertEqual(junk, [], f"AppleDouble junk files found: {junk[:5]}")

        # 5. Benchmark CLI (`python -m benchmarks.run_benchmark`) actually generates reports
        with tempfile.TemporaryDirectory() as td:
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = run_benchmark.main(["--output-dir", td, "--json"])
            self.assertEqual(rc, 0)
            payload = json.loads(buf.getvalue())
            self.assertTrue(payload["ok"])
            self.assertTrue((Path(td) / "benchmark_report.md").is_file())
            self.assertTrue((Path(td) / "benchmark_report.json").is_file())


if __name__ == "__main__":
    unittest.main()
