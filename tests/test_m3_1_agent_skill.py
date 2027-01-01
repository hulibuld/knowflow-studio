"""M3-1 unit tests: Thin CLI JSON I/O Agent Skill (`skills/knowflow/SKILL.md` & `scripts/run_json.py`)."""

from __future__ import annotations

import argparse
import importlib.util
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import yaml

from backend.cli.main import build_parser

SKILL_DIR = Path(__file__).resolve().parents[1] / "skills" / "knowflow"
SKILL_MD = SKILL_DIR / "SKILL.md"
RUN_JSON_PY = SKILL_DIR / "scripts" / "run_json.py"


def _load_run_json_module():
    spec = importlib.util.spec_from_file_location("knowflow_skill_run_json", RUN_JSON_PY)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _extract_parser_flags(parser: argparse.ArgumentParser) -> set[str]:
    flags: set[str] = set()
    for act in parser._actions:
        for opt in act.option_strings:
            flags.add(opt)
    return flags


class TestM31AgentSkill(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.run_json = _load_run_json_module()

    def test_01_skill_md_frontmatter_and_sections(self) -> None:
        self.assertTrue(SKILL_MD.is_file(), f"Missing {SKILL_MD}")
        raw = SKILL_MD.read_text(encoding="utf-8")
        self.assertTrue(raw.startswith("---\n"))
        parts = raw.split("---", 2)
        self.assertEqual(len(parts), 3)
        fm = yaml.safe_load(parts[1])
        self.assertIsInstance(fm, dict)
        self.assertEqual(fm.get("name"), "knowflow")
        self.assertTrue(isinstance(fm.get("description"), str) and fm["description"].strip())
        self.assertEqual(fm.get("license"), "MIT")

        body = parts[2]
        for token in (
            "run",
            "retake",
            "ref",
            "import-manifest",
            "status",
            "analyze-account",
            "analyze-video",
            "analyze-visual",
            "--json",
            "error_code",
            "scripts/run_json.py",
        ):
            self.assertIn(token, body)

    def test_02_spec_flags_match_real_cli_parser_100_percent(self) -> None:
        parser = build_parser()
        sub_action = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
        choices = sub_action.choices

        run_flags = _extract_parser_flags(choices["run"])
        for key, (flag, _, _) in self.run_json.RUN_SPEC.items():
            if flag is not None:
                self.assertIn(flag, run_flags, f"RUN_SPEC flag {flag} ({key}) missing from CLI parser")

        retake_flags = _extract_parser_flags(choices["retake"])
        for key, (flag, _, _) in self.run_json.RETAKE_SPEC.items():
            if flag is not None:
                self.assertIn(flag, retake_flags, f"RETAKE_SPEC flag {flag} ({key}) missing from CLI parser")

        ref_sub_action = next(a for a in choices["ref"]._actions if isinstance(a, argparse._SubParsersAction))
        for sub_name, spec in self.run_json.REF_SPECS.items():
            self.assertIn(sub_name, ref_sub_action.choices)
            sub_flags = _extract_parser_flags(ref_sub_action.choices[sub_name])
            for key, (flag, _, _) in spec.items():
                if flag is not None:
                    self.assertIn(flag, sub_flags, f"REF_SPECS[{sub_name}] flag {flag} ({key}) missing from CLI")

    def test_03_live_ref_import_status_and_analyze_account_json_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src_dir = root / "refs"
            src_dir.mkdir()
            (src_dir / "ep01.md").write_text(
                "2010年全球光伏度电成本为0.417美元/千瓦时，2023年降至0.044美元/千瓦时，降幅达89%。\n"
                "根据IRENA统计，累计装机突破1419GW，斯旺森定律指出产量翻番降价约20%。\n",
                encoding="utf-8",
            )
            manifest_p = root / "import_manifest.json"
            profile_dir = root / "profile_out"

            # 1. ref import-manifest
            rc1, p1 = self.run_json.dispatch_request(
                {
                    "action": "ref",
                    "subcommand": "import-manifest",
                    "args": {"source_dir": str(src_dir), "manifest": str(manifest_p), "language": "zh"},
                }
            )
            self.assertEqual(rc1, 0, p1)
            self.assertTrue(p1["ok"])
            self.assertEqual(p1["total_items"], 1)

            # 2. ref status
            rc2, p2 = self.run_json.dispatch_request(
                {
                    "action": "ref",
                    "subcommand": "status",
                    "args": {"manifest": str(manifest_p)},
                }
            )
            self.assertEqual(rc2, 0, p2)
            self.assertTrue(p2["ok"])
            self.assertEqual(p2["status_counts"]["pending"], 1)

            # 3. ref analyze-account
            rc3, p3 = self.run_json.dispatch_request(
                {
                    "action": "ref",
                    "subcommand": "analyze-account",
                    "args": {"source_dir": str(src_dir), "output_dir": str(profile_dir), "profile_name": "skill_test"},
                }
            )
            self.assertEqual(rc3, 0, p3)
            self.assertTrue(p3["ok"])
            self.assertTrue((profile_dir / "writing_style.yaml").is_file())

    def test_04_verbatim_error_code_passthrough_run_retake_ref(self) -> None:
        # 1. run without input/demo/job_dir -> PIPELINE_MISSING_ARGS
        rc_r1, p_r1 = self.run_json.dispatch_request({"action": "run", "args": {}})
        self.assertEqual(rc_r1, 1)
        self.assertFalse(p_r1["ok"])
        self.assertEqual(p_r1["error_code"], "PIPELINE_MISSING_ARGS")

        # 2. run with invalid stage -> PIPELINE_INVALID_STAGE
        with tempfile.TemporaryDirectory() as td:
            rc_r2, p_r2 = self.run_json.dispatch_request(
                {"action": "run", "args": {"job_dir": str(Path(td) / "j"), "from_stage": "invalid_stage"}}
            )
            self.assertEqual(rc_r2, 1)
            self.assertFalse(p_r2["ok"])
            self.assertEqual(p_r2["error_code"], "PIPELINE_INVALID_STAGE")

            # 3. retake on nonexistent job_dir -> verbatim PipelineError error_code
            rc_rt, p_rt = self.run_json.dispatch_request(
                {"action": "retake", "args": {"chapter": "ch01", "job_dir": str(Path(td) / "missing_job")}}
            )
            self.assertEqual(rc_rt, 1)
            self.assertFalse(p_rt["ok"])
            self.assertTrue(isinstance(p_rt.get("error_code"), str) and len(p_rt["error_code"]) > 0)

            # 4. ref status on missing manifest -> REF_MANIFEST_NOT_FOUND
            rc_rf, p_rf = self.run_json.dispatch_request(
                {"action": "ref", "subcommand": "status", "args": {"manifest": str(Path(td) / "nope.json")}}
            )
            self.assertEqual(rc_rf, 1)
            self.assertFalse(p_rf["ok"])
            self.assertEqual(p_rf["error_code"], "REF_MANIFEST_NOT_FOUND")

            # 5. ref analyze-visual with --prod + dev_stub -> DEV_VLM_FORBIDDEN_IN_PROD
            dummy_vid = Path(td) / "dummy.mp4"
            dummy_vid.write_bytes(b"0000")
            rc_rv, p_rv = self.run_json.dispatch_request(
                {
                    "action": "ref",
                    "subcommand": "analyze-visual",
                    "args": {
                        "video_path": str(dummy_vid),
                        "output_dir": str(Path(td) / "vis_out"),
                        "vlm_backend": "dev_stub",
                        "prod": True,
                    },
                }
            )
            self.assertEqual(rc_rv, 1)
            self.assertFalse(p_rv["ok"])
            self.assertEqual(p_rv["error_code"], "DEV_VLM_FORBIDDEN_IN_PROD")

    def test_05_validation_security_symlinks_timeout_and_cli_entrypoint(self) -> None:
        # Unknown action
        rc, p = self.run_json.dispatch_request({"action": "doctor", "args": {}})
        self.assertEqual(rc, 2)
        self.assertEqual(p["error_code"], "SKILL_UNKNOWN_ACTION")

        # Unknown argument
        rc, p = self.run_json.dispatch_request({"action": "run", "args": {"evil_flag": True}})
        self.assertEqual(rc, 2)
        self.assertEqual(p["error_code"], "SKILL_INVALID_REQUEST")

        # Bool-as-float & NaN rejected
        for bad_val in (True, float("nan"), float("inf")):
            rc, p = self.run_json.dispatch_request({"action": "run", "args": {"scale": bad_val}})
            self.assertEqual(rc, 2)
            self.assertEqual(p["error_code"], "SKILL_INVALID_REQUEST")

        # Control character / null byte rejected
        rc, p = self.run_json.dispatch_request({"action": "run", "args": {"job_dir": "jobs/a\x00b"}})
        self.assertEqual(rc, 2)
        self.assertEqual(p["error_code"], "SKILL_INVALID_REQUEST")

        # Leading-dash positional argument safely placed after `--`
        argv, _ = self.run_json.build_cli_argv(
            {"action": "ref", "subcommand": "status", "args": {"manifest": "-weird.json"}}
        )
        self.assertEqual(argv[-2:], ["--", "-weird.json"])

        # Timeout -> exit_code 124 + SKILL_TIMEOUT
        with mock.patch.object(
            subprocess, "run", side_effect=subprocess.TimeoutExpired(cmd=["python"], timeout=1.0)
        ):
            rc_to, p_to = self.run_json.dispatch_request({"action": "run", "args": {"demo": True}, "timeout_s": 1.0})
            self.assertEqual(rc_to, 124)
            self.assertEqual(p_to["error_code"], "SKILL_TIMEOUT")

        # Secret scrubbing on fallback stderr errors
        fake_proc = mock.Mock(returncode=1, stdout="", stderr="Error with sk-secret123456789 and Bearer tok_abcdef12345")
        with mock.patch.object(subprocess, "run", return_value=fake_proc):
            rc_sc, p_sc = self.run_json.dispatch_request({"action": "run", "args": {"demo": True}})
            self.assertEqual(rc_sc, 1)
            self.assertNotIn("sk-secret123456789", p_sc["message"])
            self.assertNotIn("tok_abcdef12345", p_sc["message"])
            self.assertIn("[REDACTED]", p_sc["message"])

        # Symlink request_file rejected via CLI main()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            real_req = root / "req.json"
            real_req.write_text('{"action":"run","args":{}}', encoding="utf-8")
            sym_req = root / "sym_req.json"
            sym_req.symlink_to(real_req)
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc_cli = self.run_json.main(["--request-file", str(sym_req)])
            self.assertEqual(rc_cli, 2)
            out_obj = json.loads(buf.getvalue())
            self.assertEqual(out_obj["error_code"], "REF_SYMLINK_FORBIDDEN")


    def test_06_round1_adversarial_regressions(self) -> None:
        # 1. --cwd outside REPO_ROOT still resolves backend.cli.main via PYTHONPATH; symlink cwd rejected
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            real_cwd = root / "work"
            real_cwd.mkdir()
            rc_cwd, p_cwd = self.run_json.dispatch_request({"action": "run", "args": {}}, cwd=real_cwd)
            self.assertEqual(rc_cwd, 1)
            self.assertEqual(p_cwd["error_code"], "PIPELINE_MISSING_ARGS")

            sym_cwd = root / "sym_work"
            sym_cwd.symlink_to(real_cwd)
            rc_sym, p_sym = self.run_json.dispatch_request({"action": "run", "args": {}}, cwd=sym_cwd)
            self.assertEqual(rc_sym, 2)
            self.assertEqual(p_sym["error_code"], "REF_SYMLINK_FORBIDDEN")

        # 2. Secret scrubbing on exit-0 ok=False AND Authorization: Basic headers
        fake_0 = mock.Mock(
            returncode=0,
            stdout=json.dumps({"ok": False, "error_code": "SOME_ERR", "message": "leaked sk-supersecret123456 Authorization: Basic dXNlcjpwYXNz"}),
            stderr="",
        )
        with mock.patch.object(subprocess, "run", return_value=fake_0):
            rc0, p0 = self.run_json.dispatch_request({"action": "run", "args": {"demo": True}})
            self.assertEqual(rc0, 1)
            self.assertNotIn("sk-supersecret123456", p0["message"])
            self.assertNotIn("dXNlcjpwYXNz", p0["message"])

        # 3. DEL, TAB, and C1 CSI control characters rejected
        for bad_s in ("jobs/a\x7fb", "jobs/a\tb", "jobs/a\x9bb"):
            rc_c, p_c = self.run_json.dispatch_request({"action": "run", "args": {"job_dir": bad_s}})
            self.assertEqual(rc_c, 2)
            self.assertEqual(p_c["error_code"], "SKILL_INVALID_REQUEST")

        # 4. Leading warning noise before JSON stdout still recovers structured error_code
        fake_noisy = mock.Mock(
            returncode=1,
            stdout='WARN: noisy startup\n{"ok": false, "error_code": "COST_BUDGET_EXCEEDED", "message": "over budget"}',
            stderr="",
        )
        with mock.patch.object(subprocess, "run", return_value=fake_noisy):
            rc_n, p_n = self.run_json.dispatch_request({"action": "run", "args": {"demo": True}})
            self.assertEqual(rc_n, 1)
            self.assertEqual(p_n["error_code"], "COST_BUDGET_EXCEEDED")

        # 5. Non-standard NaN in CLI stdout rejected safely (no ValueError crash in json.dumps)
        fake_nan = mock.Mock(returncode=0, stdout='{"ok": true, "cost_usd": NaN}', stderr="")
        with mock.patch.object(subprocess, "run", return_value=fake_nan):
            rc_nan, p_nan = self.run_json.dispatch_request({"action": "run", "args": {"demo": True}})
            self.assertEqual(rc_nan, 1)
            self.assertEqual(p_nan["error_code"], "CLI_EXECUTION_ERROR")
            json.dumps(p_nan, allow_nan=False)

        # 6. Non-UTF-8 stdin returns structured SKILL_INVALID_REQUEST without traceback
        proc_bad_utf8 = subprocess.run(
            [sys.executable, str(RUN_JSON_PY)],
            input=b"\xff\xfe\x00",
            capture_output=True,
        )
        self.assertEqual(proc_bad_utf8.returncode, 2)
        out_u = json.loads(proc_bad_utf8.stdout.decode("utf-8"))
        self.assertEqual(out_u["error_code"], "SKILL_INVALID_REQUEST")

    def test_07_round2_adversarial_regressions(self) -> None:
        # 1. Recursive secret scrubbing on ok=True warnings
        fake_ok_warn = mock.Mock(
            returncode=0,
            stdout=json.dumps({
                "ok": True,
                "warnings": ["API error sk-leakwarning123456789 Authorization: Bearer abcdef1234567890"],
            }),
            stderr="",
        )
        with mock.patch.object(subprocess, "run", return_value=fake_ok_warn):
            rc_w, p_w = self.run_json.dispatch_request({"action": "run", "args": {"demo": True}})
            self.assertEqual(rc_w, 0)
            self.assertNotIn("sk-leakwarning123456789", p_w["warnings"][0])
            self.assertNotIn("abcdef1234567890", p_w["warnings"][0])

        # 2. Recursive secret scrubbing on exit-0 ok=False with non-string error_code & nested dict message
        fake_nested = mock.Mock(
            returncode=0,
            stdout=json.dumps({"ok": False, "error_code": None, "message": {"leak": "sk-supersecret123456789"}}),
            stderr="",
        )
        with mock.patch.object(subprocess, "run", return_value=fake_nested):
            rc_n, p_n = self.run_json.dispatch_request({"action": "run", "args": {"demo": True}})
            self.assertEqual(rc_n, 1)
            self.assertNotIn("sk-supersecret123456789", json.dumps(p_n))

        # 3. Empty/whitespace --cwd rejected with exit 2 SKILL_INVALID_REQUEST
        for bad_cwd in ("", "   "):
            rc_c, p_c = self.run_json.dispatch_request({"action": "run", "args": {}}, cwd=bad_cwd)
            self.assertEqual(rc_c, 2)
            self.assertEqual(p_c["error_code"], "SKILL_INVALID_REQUEST")

        # 4. run_json.py own argparse errors emit pure JSON on stdout (exit 2)
        for bad_argv in (["--bad-flag"], ["--request", "{}", "--request-file", "foo.json"]):
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc_ap = self.run_json.main(bad_argv)
            self.assertEqual(rc_ap, 2)
            obj = json.loads(buf.getvalue())
            self.assertFalse(obj["ok"])
            self.assertEqual(obj["error_code"], "CLI_USAGE_ERROR")

    def test_08_macos_system_root_symlink_patch(self) -> None:
        # 1. Raw tempfile.TemporaryDirectory() works for both --request-file and --cwd without .resolve()
        with tempfile.TemporaryDirectory() as td:
            raw_root = Path(td)
            req_file = raw_root / "req.json"
            req_file.write_text(json.dumps({"action": "run", "args": {}}), encoding="utf-8")

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc_f = self.run_json.main(["--request-file", str(req_file)])
            self.assertEqual(rc_f, 1)
            self.assertEqual(json.loads(buf.getvalue())["error_code"], "PIPELINE_MISSING_ARGS")

            rc_c, p_c = self.run_json.dispatch_request({"action": "run", "args": {}}, cwd=raw_root)
            self.assertEqual(rc_c, 1)
            self.assertEqual(p_c["error_code"], "PIPELINE_MISSING_ARGS")

            # User symlink inside TemporaryDirectory (even hidden before `..`) must still be rejected
            real_sub = raw_root / "real_sub"
            real_sub.mkdir()
            sym_sub = raw_root / "sym_sub"
            sym_sub.symlink_to(real_sub)
            tricky_req = sym_sub / ".." / "req.json"
            buf_t = io.StringIO()
            with redirect_stdout(buf_t):
                rc_t = self.run_json.main(["--request-file", str(tricky_req)])
            self.assertEqual(rc_t, 2)
            self.assertEqual(json.loads(buf_t.getvalue())["error_code"], "REF_SYMLINK_FORBIDDEN")

        # 2. System temp dir (/tmp on POSIX, %TEMP% on Windows) works directly for --request-file
        base_tmp = Path("/tmp") if os.name == "posix" else Path(tempfile.gettempdir())
        tmp_req = base_tmp / f"kf_m31_unittest_{os.getpid()}.json"
        try:
            tmp_req.write_text(json.dumps({"action": "run", "args": {}}), encoding="utf-8")
            buf_tmp = io.StringIO()
            with redirect_stdout(buf_tmp):
                rc_tmp = self.run_json.main(["--request-file", str(tmp_req)])
            self.assertEqual(rc_tmp, 1)
            self.assertEqual(json.loads(buf_tmp.getvalue())["error_code"], "PIPELINE_MISSING_ARGS")
        finally:
            tmp_req.unlink(missing_ok=True)

        # 3. Deterministic platform checks for _is_macos_system_root_symlink & _check_no_user_symlink
        orig_is_symlink = Path.is_symlink

        def fake_is_symlink_var_tmp(p: Path) -> bool:
            if str(p) in ("/var", "/tmp", "/etc"):
                return True
            if str(p) == "/tmp/user_link":
                return True
            return False

        def fake_readlink_macos(p: Path) -> str:
            mapping = {
                "/var": "private/var",
                "/tmp": "private/tmp",
                "/etc": "/private/etc",
                "/tmp/user_link": "/etc/passwd",
            }
            if str(p) in mapping:
                return mapping[str(p)]
            raise OSError("not a symlink")

        with mock.patch.object(sys, "platform", "darwin"),              mock.patch.object(Path, "is_symlink", fake_is_symlink_var_tmp),              mock.patch.object(os, "readlink", fake_readlink_macos):
            # Allowed macOS OS root symlinks
            self.run_json._check_no_user_symlink(Path("/var/folders/53/T/tmp123/req.json"), label="request_file")
            self.run_json._check_no_user_symlink(Path("/tmp/kf_m31_probe_req.json"), label="request_file")
            self.run_json._check_no_user_symlink(Path("/etc/hosts"), label="request_file")
            # User symlink inside /tmp still rejected
            with self.assertRaises(self.run_json.SkillDispatchError) as ctx_u:
                self.run_json._check_no_user_symlink(Path("/tmp/user_link/req.json"), label="request_file")
            self.assertEqual(ctx_u.exception.code, "REF_SYMLINK_FORBIDDEN")

        # Mismatched target on darwin (e.g. /tmp -> /private/var) rejected
        with mock.patch.object(sys, "platform", "darwin"),              mock.patch.object(Path, "is_symlink", lambda p: str(p) == "/tmp"),              mock.patch.object(os, "readlink", lambda p: "/private/var"):
            with self.assertRaises(self.run_json.SkillDispatchError) as ctx_m:
                self.run_json._check_no_user_symlink(Path("/tmp/req.json"), label="request_file")
            self.assertEqual(ctx_m.exception.code, "REF_SYMLINK_FORBIDDEN")

        # On non-darwin (linux), /tmp symlink is NOT exempted
        with mock.patch.object(sys, "platform", "linux"),              mock.patch.object(Path, "is_symlink", lambda p: str(p) == "/tmp"),              mock.patch.object(os, "readlink", lambda p: "private/tmp"):
            with self.assertRaises(self.run_json.SkillDispatchError) as ctx_l:
                self.run_json._check_no_user_symlink(Path("/tmp/req.json"), label="request_file")
            self.assertEqual(ctx_l.exception.code, "REF_SYMLINK_FORBIDDEN")

        # 4. Empty / whitespace / NUL-byte --request-file and --cwd return SKILL_INVALID_REQUEST
        for bad_rf in ("", "   ", "/tmp/bad\x00.json"):
            buf_b = io.StringIO()
            with redirect_stdout(buf_b):
                rc_b = self.run_json.main(["--request-file", bad_rf])
            self.assertEqual(rc_b, 2)
            self.assertEqual(json.loads(buf_b.getvalue())["error_code"], "SKILL_INVALID_REQUEST")

        rc_nul, p_nul = self.run_json.dispatch_request({"action": "run", "args": {}}, cwd="/tmp/bad\x00dir")
        self.assertEqual(rc_nul, 2)
        self.assertEqual(p_nul["error_code"], "SKILL_INVALID_REQUEST")


    def test_09_windows_cross_platform_hardening(self) -> None:
        # 1. UTF-8 BOM in --request-file and stdin (Windows PowerShell / Notepad default)
        with tempfile.TemporaryDirectory() as td:
            bom_req = Path(td) / "bom_req.json"
            bom_req.write_bytes(b"\xef\xbb\xbf" + json.dumps({"action": "run", "args": {}}).encode("utf-8"))
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc_bom = self.run_json.main(["--request-file", str(bom_req)])
            self.assertEqual(rc_bom, 1)
            self.assertEqual(json.loads(buf.getvalue())["error_code"], "PIPELINE_MISSING_ARGS")

        proc_bom_stdin = subprocess.run(
            [sys.executable, str(RUN_JSON_PY)],
            input=b"\xef\xbb\xbf" + json.dumps({"action": "run", "args": {}}).encode("utf-8"),
            capture_output=True,
        )
        self.assertEqual(proc_bom_stdin.returncode, 1)
        self.assertEqual(json.loads(proc_bom_stdin.stdout.decode("utf-8"))["error_code"], "PIPELINE_MISSING_ARGS")

        # 2. dispatch_request passes PYTHONUTF8=1, PYTHONIOENCODING=utf-8, and encoding="utf-8" to subprocess.run
        captured_kwargs: dict = {}

        def fake_subproc_run(argv, **kwargs):
            captured_kwargs.update(kwargs)
            return mock.Mock(returncode=0, stdout=json.dumps({"ok": True, "title": "中文科普测试"}), stderr="")

        with mock.patch.object(subprocess, "run", side_effect=fake_subproc_run):
            rc_u, p_u = self.run_json.dispatch_request({"action": "run", "args": {"demo": True}})
        self.assertEqual(rc_u, 0)
        self.assertEqual(p_u["title"], "中文科普测试")
        self.assertEqual(captured_kwargs.get("encoding"), "utf-8")
        self.assertEqual(captured_kwargs.get("errors"), "replace")
        self.assertEqual(captured_kwargs["env"].get("PYTHONUTF8"), "1")
        self.assertEqual(captured_kwargs["env"].get("PYTHONIOENCODING"), "utf-8")

        # 3. Windows NTFS junction detected and rejected with REF_SYMLINK_FORBIDDEN
        with tempfile.TemporaryDirectory() as td:
            junc_dir = Path(td) / "junction_target"
            junc_dir.mkdir()
            with mock.patch.object(os.path, "isjunction", lambda p: Path(p) == junc_dir, create=True):
                with self.assertRaises(self.run_json.SkillDispatchError) as ctx_j:
                    self.run_json._check_no_user_symlink(junc_dir / "req.json", label="request_file")
                self.assertEqual(ctx_j.exception.code, "REF_SYMLINK_FORBIDDEN")

        # 4. _emit_json gracefully falls back to ensure_ascii=True on legacy non-UTF-8 Windows consoles (cp1252)
        class AsciiOnlyStream:
            def __init__(self) -> None:
                self.chunks: list[str] = []

            def write(self, s: str) -> int:
                s.encode("ascii")  # raises UnicodeEncodeError for CJK
                self.chunks.append(s)
                return len(s)

            def flush(self) -> None:
                pass

        stream = AsciiOnlyStream()
        with redirect_stdout(stream):  # type: ignore[arg-type]
            self.run_json._emit_json({"ok": True, "msg": "中文测试"})
        emitted = json.loads("".join(stream.chunks))
        self.assertEqual(emitted, {"ok": True, "msg": "中文测试"})


if __name__ == "__main__":
    unittest.main()
