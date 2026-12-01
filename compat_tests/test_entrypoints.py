"""Subprocess checks of the installed compatibility contract, without extras.

Every child runs Python with -S. A stand-in executable occupies only a temporary
directory; neither a real agent nor an inference service is contacted.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class CompatibilityEntrypoints(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.folder = Path(self.tmp.name)
        self.binary = self.folder / "Rust binary with spaces"
        self.binary.write_text(
            f"#!{sys.executable}\n"
            "import json, os, sys\n"
            "print(json.dumps({'argv': sys.argv[1:], 'pid': os.getpid(), "
            "'data_dir': os.environ.get('LLMCTL_NEXT_DATA_DIR'), "
            "'stdin': sys.stdin.read()}))\n"
            "print('successor stderr', file=sys.stderr)\n"
            "sys.exit(int(os.environ.get('STANDIN_EXIT', '0')))\n"
        )
        self.binary.chmod(0o755)
        self.env = {
            **os.environ,
            "LLMCTL_NEXT_BIN": str(self.binary),
            "LLMCTL_NEXT_DATA_DIR": str(self.folder / "data with spaces"),
            "HOME": str(self.folder),
        }
        self.env.pop("LLMCTL_COMPAT_FORWARDED_PID", None)

    def child(self, arguments, *, module="llmctl", env=None, source=None):
        cmd = [sys.executable, "-S"]
        cmd += ["-c", source] if source else ["-m", module]
        proc = subprocess.Popen(
            [*cmd, *arguments], cwd=ROOT, env=self.env if env is None else env,
            text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        out, err = proc.communicate("input for the successor\n", timeout=10)
        return proc, out, err

    def test_all_cli_launch_paths_exec_the_same_successor(self):
        args = ["--host", "m5", "run", "a model", "--wait", "$(never-run)", "line\nbreak"]
        for module in ("llmctl", "llmctl.main", "llmctl.cli"):
            with self.subTest(module=module):
                proc, out, err = self.child(args, module=module)
                answer = json.loads(out)
                self.assertEqual(proc.returncode, 0, err)
                self.assertEqual(answer["argv"], args)
                self.assertEqual(answer["pid"], proc.pid, "must exec, not spawn another supervisor")
                self.assertEqual(answer["data_dir"], self.env["LLMCTL_NEXT_DATA_DIR"])
                self.assertEqual(answer["stdin"], "input for the successor\n")
                self.assertEqual(err, "successor stderr\n")

    def test_existing_console_script_import_is_compatible(self):
        proc, out, _ = self.child(
            ["status", "--json"], source="from llmctl.cli import app; app()"
        )
        self.assertEqual(proc.returncode, 0)
        self.assertEqual(json.loads(out)["argv"], ["status", "--json"])

    def test_no_arguments_and_version_are_not_handled_by_python(self):
        for args in ([], ["--version"]):
            proc, out, _ = self.child(args)
            self.assertEqual(proc.returncode, 0)
            self.assertEqual(json.loads(out)["argv"], args)

    def test_exit_status_is_the_successors_status(self):
        env = {**self.env, "STANDIN_EXIT": "37"}
        proc, _, _ = self.child(["run", "missing", "--wait"], env=env)
        self.assertEqual(proc.returncode, 37)

    def test_path_lookup_when_no_binary_override_is_set(self):
        (self.folder / "llmctl-next").symlink_to(self.binary)
        env = {**self.env, "PATH": str(self.folder)}
        env.pop("LLMCTL_NEXT_BIN")
        proc, out, _ = self.child(["health"], env=env)
        self.assertEqual(proc.returncode, 0)
        self.assertEqual(json.loads(out)["argv"], ["health"])

    def test_missing_binary_never_falls_back_to_old_runtime(self):
        env = {**self.env, "LLMCTL_NEXT_BIN": str(self.folder / "absent")}
        proc, out, err = self.child(["serve", "--port", "8088"], env=env)
        self.assertEqual(proc.returncode, 3)
        self.assertEqual(out, "")
        self.assertIn("Python controller has been retired", err)
        self.assertFalse((self.folder / ".local").exists())

    def test_binary_setting_is_one_path_not_a_shell_command(self):
        marker = self.folder / "must-not-exist"
        env = {**self.env, "LLMCTL_NEXT_BIN": f"{self.binary}; touch {marker}"}
        proc, _, _ = self.child(["status"], env=env)
        self.assertEqual(proc.returncode, 3)
        self.assertFalse(marker.exists())

    def test_empty_binary_setting_is_an_explicit_refusal(self):
        proc, _, err = self.child(["status"], env={**self.env, "LLMCTL_NEXT_BIN": " "})
        self.assertEqual(proc.returncode, 6)
        self.assertIn("empty", err)

    def test_recursive_wrapper_refuses_instead_of_looping(self):
        self.binary.write_text(
            f"#!{sys.executable}\n"
            f"import sys; sys.path.insert(0, {str(ROOT)!r})\n"
            "from llmctl.compat import main\nmain()\n"
        )
        proc, out, err = self.child(["status"])
        self.assertEqual(proc.returncode, 6)
        self.assertEqual(out, "")
        self.assertIn("recursive", err)

    def test_parent_marker_does_not_block_a_new_child_process(self):
        env = {**self.env, "LLMCTL_COMPAT_FORWARDED_PID": str(os.getpid())}
        proc, _, _ = self.child(["status"], env=env)
        self.assertEqual(proc.returncode, 0)

    def test_old_tui_launch_execs_rust_tui(self):
        source = "from llmctl.tui.app import MissionControlApp; MissionControlApp().run()"
        proc, out, _ = self.child([], source=source)
        self.assertEqual(proc.returncode, 0)
        self.assertEqual(json.loads(out)["argv"], ["tui"])

    def test_retired_apis_refuse_without_third_party_imports_or_database(self):
        source = """
import importlib, sys
from llmctl.api.app import create_app
from llmctl.api.gateway import create_gateway_app
from llmctl.retired import RetiredSurfaceError
for factory in (create_app, create_gateway_app):
    try:
        factory()
    except RetiredSurfaceError:
        pass
    else:
        raise AssertionError('retired factory started a server')
try:
    getattr(importlib.import_module('llmctl.api.app'), 'app')
except RetiredSurfaceError:
    pass
else:
    raise AssertionError('retired ASGI import target remained callable')
assert not any(name in sys.modules for name in ('fastapi', 'sqlmodel', 'llmctl.db', 'textual'))
"""
        proc, _, err = self.child([], source=source)
        self.assertEqual(proc.returncode, 0, err)
        self.assertFalse((self.folder / ".local").exists())


if __name__ == "__main__":
    unittest.main()
