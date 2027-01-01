#!/usr/bin/env python3
"""Unit and Linux SO_REUSEPORT integration tests for tp4_http_guard and TP4 start/stop."""

from __future__ import annotations

import errno
import os
import shutil
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import tp4_http_guard as guard  # noqa: E402


def find_bash() -> str | None:
    candidates = []
    which = shutil.which("bash")
    if which:
        candidates.append(which)
    candidates.extend(["/opt/homebrew/bin/bash", "/usr/local/bin/bash", "/bin/bash"])
    seen = set()
    for candidate in candidates:
        if candidate in seen or not os.path.exists(candidate):
            continue
        seen.add(candidate)
        try:
            proc = subprocess.run(
                [candidate, "-c", 'printf "%s" "${BASH_VERSINFO[0]}"'],
                capture_output=True,
                text=True,
            )
        except OSError:
            continue
        major = proc.stdout.strip()
        if proc.returncode == 0 and major.isdigit() and int(major) >= 4:
            return candidate
    return None


BASH = find_bash()


def write_executable(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def reserve_ephemeral_port(host: str = "127.0.0.1", family: int = socket.AF_INET) -> int:
    with socket.socket(family, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind((host, 0))
        return int(s.getsockname()[1])


def spawn_reuseport_listener(host: str, port: int, tag: str = "orphan-http-listener") -> subprocess.Popen:
    """Spawn a child process listening on (host, port) with SO_REUSEPORT enabled."""
    code = (
        "import signal, socket, sys, time\n"
        "host, port = sys.argv[1], int(sys.argv[2])\n"
        "fam = socket.AF_INET6 if ':' in host else socket.AF_INET\n"
        "s = socket.socket(fam, socket.SOCK_STREAM)\n"
        "s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)\n"
        "if hasattr(socket, 'SO_REUSEPORT'):\n"
        "    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)\n"
        "s.bind((host, port))\n"
        "s.listen(8)\n"
        "print('READY', flush=True)\n"
        "signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))\n"
        "while True:\n"
        "    time.sleep(0.5)\n"
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", code, host, str(port), tag],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert proc.stdout is not None
    line = proc.stdout.readline().strip()
    if line != "READY":
        stderr = proc.stderr.read() if proc.stderr else ""
        proc.kill()
        proc.wait(timeout=5)
        raise RuntimeError(f"listener failed to start on {host}:{port}: {line!r} stderr={stderr!r}")
    return proc


def stop_proc(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
    for stream in (proc.stdout, proc.stderr, proc.stdin):
        if stream is not None:
            try:
                stream.close()
            except OSError:
                pass


class ProbeBindUnitTest(unittest.TestCase):
    def test_free_ipv4_port_succeeds(self):
        port = reserve_ephemeral_port("127.0.0.1", socket.AF_INET)
        ok, err_no, err_msg = guard.probe_bind("127.0.0.1", port)
        self.assertTrue(ok, f"expected free port {port} to pass: {err_no} {err_msg}")
        self.assertIsNone(err_no)

    @unittest.skipUnless(hasattr(socket, "SO_REUSEPORT"), "SO_REUSEPORT not available")
    def test_occupied_reuseport_ipv4_fails_fast_and_reports_pid(self):
        port = reserve_ephemeral_port("127.0.0.1", socket.AF_INET)
        proc = spawn_reuseport_listener("127.0.0.1", port, tag="orphan-ipv4-marker")
        self.addCleanup(stop_proc, proc)

        # Direct bind probe fails with EADDRINUSE even though the listener used SO_REUSEPORT.
        ok, err_no, _ = guard.probe_bind("127.0.0.1", port)
        self.assertFalse(ok)
        self.assertEqual(err_no, errno.EADDRINUSE)

        # Wildcard probe (0.0.0.0) also catches a specific-interface listener on Linux.
        ok_wild, err_wild, _ = guard.probe_bind("0.0.0.0", port)
        self.assertFalse(ok_wild)
        self.assertEqual(err_wild, errno.EADDRINUSE)

        # CLI reports the offending listener PID and command.
        res = subprocess.run(
            [sys.executable, str(SCRIPTS_DIR / "tp4_http_guard.py"), "probe-bind", "--host", "127.0.0.1", "--port", str(port)],
            capture_output=True,
            text=True,
        )
        self.assertEqual(res.returncode, 1)
        self.assertIn("already in use", res.stderr)
        self.assertIn(f"PID {proc.pid}:", res.stderr)
        self.assertIn("orphan-ipv4-marker", res.stderr)

    @unittest.skipUnless(hasattr(socket, "SO_REUSEPORT") and socket.has_ipv6, "IPv6 + SO_REUSEPORT required")
    def test_occupied_reuseport_ipv6_fails_fast(self):
        try:
            port = reserve_ephemeral_port("::1", socket.AF_INET6)
        except OSError as exc:
            self.skipTest(f"IPv6 loopback unavailable: {exc}")

        proc = spawn_reuseport_listener("::1", port, tag="orphan-ipv6-marker")
        self.addCleanup(stop_proc, proc)

        ok, err_no, _ = guard.probe_bind("::1", port)
        self.assertFalse(ok)
        self.assertEqual(err_no, errno.EADDRINUSE)

        # Bracketed IPv6 host is normalized cleanly.
        ok_br, err_br, _ = guard.probe_bind("[::1]", port)
        self.assertFalse(ok_br)
        self.assertEqual(err_br, errno.EADDRINUSE)

        listeners = guard.describe_listeners(port)
        self.assertTrue(any(f"PID {proc.pid}:" in item for item in listeners), listeners)


class VerifyPidUnitTest(unittest.TestCase):
    def _make_mock_proc(self, proc_root: Path, pid: int, uid: int, argv: list[str]) -> None:
        pdir = proc_root / str(pid)
        pdir.mkdir(parents=True, exist_ok=True)
        (pdir / "status").write_text(f"Name:\tpython3\nUid:\t{uid}\t{uid}\t{uid}\t{uid}\n", encoding="utf-8")
        raw = b"\x00".join(a.encode("utf-8") for a in argv) + b"\x00"
        (pdir / "cmdline").write_bytes(raw)

    def test_verify_pid_matches_expected_process(self):
        with tempfile.TemporaryDirectory() as td:
            proc_root = Path(td) / "proc"
            script = "/opt/repo/server/http_server.py"
            sock = "/opt/repo/run-tp4/nemochonk_flash_tp4.sock"
            self._make_mock_proc(
                proc_root,
                4242,
                1000,
                [
                    "/opt/repo/.venv/bin/python",
                    script,
                    "--socket",
                    sock,
                    "--model-dir",
                    "/models/flash",
                    "--host",
                    "0.0.0.0",
                    "--port",
                    "8888",
                    "--workers",
                    "2",
                ],
            )
            ok, reason = guard.verify_http_pid(
                4242, script, sock, "0.0.0.0", 8888, uid=1000, proc_root=proc_root
            )
            self.assertTrue(ok, reason)

    def test_verify_pid_supports_equals_flags_and_defaults(self):
        with tempfile.TemporaryDirectory() as td:
            proc_root = Path(td) / "proc"
            script = "/opt/repo/server/http_server.py"
            sock = "/opt/repo/run-tp4/nemochonk_flash_tp4.sock"
            self._make_mock_proc(
                proc_root,
                4243,
                1000,
                ["python3", script, f"--socket={sock}"],
            )
            ok, reason = guard.verify_http_pid(
                4243, script, sock, "0.0.0.0", 8888, uid=1000, proc_root=proc_root
            )
            self.assertTrue(ok, reason)

    def test_verify_pid_rejects_mismatches(self):
        with tempfile.TemporaryDirectory() as td:
            proc_root = Path(td) / "proc"
            script = "/opt/repo/server/http_server.py"
            sock = "/opt/repo/run-tp4/nemochonk_flash_tp4.sock"

            # Unrelated process (PID reuse)
            self._make_mock_proc(proc_root, 1001, 1000, ["/bin/sleep", "3600"])
            ok, _ = guard.verify_http_pid(1001, script, sock, "0.0.0.0", 8888, uid=1000, proc_root=proc_root)
            self.assertFalse(ok)

            # Wrong UID
            self._make_mock_proc(
                proc_root, 1002, 2000, ["python3", script, "--socket", sock, "--host", "0.0.0.0", "--port", "8888"]
            )
            ok, reason = guard.verify_http_pid(1002, script, sock, "0.0.0.0", 8888, uid=1000, proc_root=proc_root)
            self.assertFalse(ok)
            self.assertIn("UID", reason)

            # Wrong script path
            self._make_mock_proc(
                proc_root, 1003, 1000, ["python3", "/other/server/http_server.py", "--socket", sock, "--host", "0.0.0.0", "--port", "8888"]
            )
            ok, _ = guard.verify_http_pid(1003, script, sock, "0.0.0.0", 8888, uid=1000, proc_root=proc_root)
            self.assertFalse(ok)

            # Wrong socket
            self._make_mock_proc(
                proc_root, 1004, 1000, ["python3", script, "--socket", "/other/sock", "--host", "0.0.0.0", "--port", "8888"]
            )
            ok, _ = guard.verify_http_pid(1004, script, sock, "0.0.0.0", 8888, uid=1000, proc_root=proc_root)
            self.assertFalse(ok)

            # Wrong port
            self._make_mock_proc(
                proc_root, 1005, 1000, ["python3", script, "--socket", sock, "--host", "0.0.0.0", "--port", "9999"]
            )
            ok, _ = guard.verify_http_pid(1005, script, sock, "0.0.0.0", 8888, uid=1000, proc_root=proc_root)
            self.assertFalse(ok)

            # Wrong host
            self._make_mock_proc(
                proc_root, 1006, 1000, ["python3", script, "--socket", sock, "--host", "127.0.0.1", "--port", "8888"]
            )
            ok, _ = guard.verify_http_pid(1006, script, sock, "0.0.0.0", 8888, uid=1000, proc_root=proc_root)
            self.assertFalse(ok)

            # Missing PID
            ok, _ = guard.verify_http_pid(999999, script, sock, "0.0.0.0", 8888, uid=1000, proc_root=proc_root)
            self.assertFalse(ok)


CLUSTER_STUB = """#!/usr/bin/env bash
worker_ids() { active_worker_ids; }
all_worker_ids() { seq 1 3; }
whost() { local t="WORKER$1"; printf '%s' "${!t#*@}"; }
wtarget() { local v="WORKER$1"; printf '%s' "${!v}"; }
wssh_n() { return 1; }
tp4_probe_workers() { echo "called" >> "${PROBE_MARKER}"; }
tp4_detect_links() { :; }
tp4_check_memory() { :; }
tp4_ensure_nfs_export() { :; }
tp4_prepare_worker_weights() { :; }
tp4_prepare_image() { :; }
tp4_sync_engine_bin() { :; }
tp4_rank_env() { RANK_ENV=(); }
tp4_worker_mounts() { WMOUNTS=(); }
tp4_collect_logs() { :; }
tp4_nfs_server() { printf '127.0.0.1'; }
"""

BANNER_STUB = """#!/usr/bin/env bash
print_banner() { :; }
"""


@unittest.skipIf(BASH is None, "Bash 4+ is required for shell integration tests")
class ShellLifecycleIntegrationTest(unittest.TestCase):
    def _make_fixture(self, tmp: Path) -> Path:
        fixture = tmp / "fixture"
        (fixture / "scripts").mkdir(parents=True, exist_ok=True)
        (fixture / "server").mkdir(parents=True, exist_ok=True)
        (fixture / "docker").mkdir(parents=True, exist_ok=True)
        (fixture / "bin").mkdir(parents=True, exist_ok=True)
        (fixture / "build").mkdir(parents=True, exist_ok=True)

        shutil.copyfile(ROOT / "scripts" / "tp4_config.sh", fixture / "scripts" / "tp4_config.sh")
        shutil.copyfile(ROOT / "scripts" / "tp4_http_guard.py", fixture / "scripts" / "tp4_http_guard.py")
        shutil.copyfile(ROOT / "start-flash-tp4.sh", fixture / "start-flash-tp4.sh")
        shutil.copyfile(ROOT / "stop-flash-tp4.sh", fixture / "stop-flash-tp4.sh")
        (fixture / "start-flash-tp4.sh").chmod(0o755)
        (fixture / "stop-flash-tp4.sh").chmod(0o755)

        (fixture / "scripts" / "tp4_cluster.sh").write_text(CLUSTER_STUB, encoding="utf-8")
        (fixture / "scripts" / "banner.sh").write_text(BANNER_STUB, encoding="utf-8")
        (fixture / "docker" / "Dockerfile.tp4").write_text("FROM scratch\n", encoding="utf-8")

        # Fake http_server.py that just sleeps until SIGTERM (and records launches if HTTP_LAUNCH_MARKER is set).
        write_executable(
            fixture / "server" / "http_server.py",
            (
                f"#!{sys.executable}\n"
                "import os, signal, sys, time\n"
                "marker = os.environ.get('HTTP_LAUNCH_MARKER')\n"
                "if marker:\n"
                "    with open(marker, 'a', encoding='utf-8') as fh:\n"
                "        fh.write('launched\\n')\n"
                "signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))\n"
                "while True:\n"
                "    time.sleep(0.5)\n"
            ),
        )

        # Fake nemochonk_engine binary.
        write_executable(fixture / "build" / "nemochonk_engine", "#!/usr/bin/env bash\necho '--tp'\n")

        # Minimal docker stub (returns non-zero for inspect so stop/start don't touch real Docker).
        write_executable(
            fixture / "bin" / "docker",
            (
                "#!/usr/bin/env bash\n"
                'if [[ "$1" == "container" && "$2" == "inspect" ]]; then exit 1; fi\n'
                'if [[ "$1" == "inspect" ]]; then echo "true"; exit 0; fi\n'
                'if [[ "$1" == "run" ]]; then\n'
                '  if [[ -n "${CREATE_SOCK_ON_RUN:-}" ]]; then\n'
                '    python3 -c \'import os, socket, sys; p=sys.argv[1]; os.path.exists(p) and os.unlink(p); s=socket.socket(socket.AF_UNIX, socket.SOCK_STREAM); s.bind(p); s.close()\' "${CREATE_SOCK_ON_RUN}"\n'
                '  fi\n'
                '  exit 0\n'
                'fi\n'
                "exit 0\n"
            ),
        )
        # Stub systemctl so tests never touch real user systemd units.
        write_executable(fixture / "bin" / "systemctl", "#!/usr/bin/env bash\nexit 1\n")

        # Minimal complete model dir.
        model_dir = tmp / "model"
        model_dir.mkdir(parents=True, exist_ok=True)
        (model_dir / "params.json").write_text("{}\n", encoding="utf-8")
        (model_dir / "tekken.json").write_text("{}\n", encoding="utf-8")
        (model_dir / "consolidated.safetensors.index.json").write_text(
            '{"weight_map": {"w": "shard-00001.safetensors"}}\n', encoding="utf-8"
        )
        (model_dir / "shard-00001.safetensors").write_bytes(b"ok")

        return fixture

    def _base_env(self, tmp: Path, fixture: Path, port: int) -> dict[str, str]:
        run_dir = tmp / "run"
        run_dir.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        env.update(
            {
                "HOME": str(tmp / "home"),
                "PATH": f"{fixture / 'bin'}:{os.environ['PATH']}",
                "NC_NO_LOCAL": "1",
                "NO_ANIM": "1",
                "NC_USE_SYSTEMD": "0",
                "PY_BIN": sys.executable,
                "HOST": "127.0.0.1",
                "PORT": str(port),
                "RUN_DIR": str(run_dir),
                "STATE_DIR": str(tmp / "state"),
                "LOG_ARCHIVE_DIR": str(tmp / "logs"),
                "MODEL_DIR": str(tmp / "model"),
                "ENGINE_BIN": str(fixture / "build" / "nemochonk_engine"),
                "AUTO_DOWNLOAD": "0",
                "SKIP_PCA": "1",
                "SKIP_TP_FLAG_CHECK": "1",
                "ENGINE_TIMEOUT": "10",
                "HTTP_TIMEOUT": "5",
                "SMOKE_TEST": "0",
                "ARCHIVE_ON_STOP": "0",
                "PROBE_MARKER": str(tmp / "probe_workers.marker"),
                "HTTP_LAUNCH_MARKER": str(tmp / "http_launch.marker"),
            }
        )
        (tmp / "home").mkdir(parents=True, exist_ok=True)
        return env

    def test_stop_refuses_to_signal_unrelated_pid_from_stale_pidfile(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            fixture = self._make_fixture(tmp)
            port = reserve_ephemeral_port("127.0.0.1", socket.AF_INET)
            env = self._base_env(tmp, fixture, port)

            # Spawn an unrelated process and write its PID into http.pid (simulating PID reuse).
            sleeper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
            self.addCleanup(stop_proc, sleeper)
            pidfile = Path(env["RUN_DIR"]) / "http.pid"
            pidfile.write_text(f"{sleeper.pid}\n", encoding="utf-8")

            res = subprocess.run(
                [BASH, str(fixture / "stop-flash-tp4.sh")],
                env=env,
                cwd=str(fixture),
                capture_output=True,
                text=True,
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("refusing to signal", res.stderr)
            self.assertFalse(pidfile.exists())
            # Unrelated process MUST still be alive!
            self.assertIsNone(sleeper.poll(), "stop-flash-tp4.sh killed an unrelated process!")

    def test_stop_signals_matching_http_server_pid(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            fixture = self._make_fixture(tmp)
            port = reserve_ephemeral_port("127.0.0.1", socket.AF_INET)
            env = self._base_env(tmp, fixture, port)
            sock_path = Path(env["RUN_DIR"]) / "nemochonk_flash_tp4.sock"

            fake_http = subprocess.Popen(
                [
                    sys.executable,
                    str(fixture / "server" / "http_server.py"),
                    "--socket",
                    str(sock_path),
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(port),
                ],
                start_new_session=True,
            )
            self.addCleanup(stop_proc, fake_http)
            reaper = threading.Thread(target=fake_http.wait, daemon=True)
            reaper.start()
            pidfile = Path(env["RUN_DIR"]) / "http.pid"
            pidfile.write_text(f"{fake_http.pid}\n", encoding="utf-8")

            res = subprocess.run(
                [BASH, str(fixture / "stop-flash-tp4.sh")],
                env=env,
                cwd=str(fixture),
                capture_output=True,
                text=True,
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertNotIn("refusing to signal", res.stderr)
            self.assertFalse(pidfile.exists())
            reaper.join(timeout=5)
            self.assertIsNotNone(fake_http.poll())

    @unittest.skipUnless(hasattr(socket, "SO_REUSEPORT"), "SO_REUSEPORT not available")
    def test_start_fails_fast_after_step3_when_orphan_reuseport_listener_holds_port(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            fixture = self._make_fixture(tmp)
            port = reserve_ephemeral_port("127.0.0.1", socket.AF_INET)
            env = self._base_env(tmp, fixture, port)

            orphan = spawn_reuseport_listener("127.0.0.1", port, tag="step3-orphan-http")
            self.addCleanup(stop_proc, orphan)

            res = subprocess.run(
                [BASH, str(fixture / "start-flash-tp4.sh")],
                env=env,
                cwd=str(fixture),
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("already in use", res.stderr)
            self.assertIn(f"PID {orphan.pid}:", res.stderr)
            self.assertIn("step3-orphan-http", res.stderr)
            # Must have failed BEFORE probing workers / launching ranks!
            self.assertFalse(Path(env["PROBE_MARKER"]).exists(), "tp4_probe_workers ran despite occupied port")
            self.assertFalse(Path(env["HTTP_LAUNCH_MARKER"]).exists(), "http_server.py launched despite occupied port")

    @unittest.skipUnless(hasattr(socket, "SO_REUSEPORT"), "SO_REUSEPORT not available")
    def test_start_fails_fast_before_step9_if_port_becomes_occupied_during_rank_launch(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            fixture = self._make_fixture(tmp)
            port = reserve_ephemeral_port("127.0.0.1", socket.AF_INET)
            env = self._base_env(tmp, fixture, port)
            sock_path = Path(env["RUN_DIR"]) / "nemochonk_flash_tp4.sock"
            env["CREATE_SOCK_ON_RUN"] = str(sock_path)
            # Make wssh_n succeed and spawn a SO_REUSEPORT listener right before step 9 via tp4_sync_engine_bin.
            late_pid_file = tmp / "late_listener.pid"
            late_script = tmp / "late_listener.py"
            late_script.write_text(
                (
                    "import os, signal, socket, sys, time\n"
                    "port, pid_path = int(sys.argv[1]), sys.argv[2]\n"
                    "s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)\n"
                    "s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)\n"
                    "s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)\n"
                    "s.bind(('127.0.0.1', port))\n"
                    "s.listen(8)\n"
                    "with open(pid_path, 'w', encoding='utf-8') as fh:\n"
                    "    fh.write(str(os.getpid()))\n"
                    "signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))\n"
                    "while True:\n"
                    "    time.sleep(0.5)\n"
                ),
                encoding="utf-8",
            )
            (fixture / "scripts" / "tp4_cluster.sh").write_text(
                CLUSTER_STUB.replace("wssh_n() { return 1; }", "wssh_n() { return 0; }").replace(
                    "tp4_sync_engine_bin() { :; }",
                    (
                        "tp4_sync_engine_bin() {\n"
                        f'  "{sys.executable}" "{late_script}" "{port}" "{late_pid_file}" >/dev/null 2>&1 </dev/null 9>&- &\n'
                        f'  for _ in $(seq 1 50); do [[ -s "{late_pid_file}" ]] && break; sleep 0.05; done\n'
                        "}\n"
                    ),
                ),
                encoding="utf-8",
            )

            try:
                res = subprocess.run(
                    [BASH, str(fixture / "start-flash-tp4.sh")],
                    env=env,
                    cwd=str(fixture),
                    capture_output=True,
                    text=True,
                    timeout=20,
                )
            finally:
                if late_pid_file.exists():
                    try:
                        os.kill(int(late_pid_file.read_text().strip()), signal.SIGTERM)
                    except (OSError, ValueError):
                        pass

            self.assertNotEqual(res.returncode, 0)
            self.assertTrue(Path(env["PROBE_MARKER"]).exists(), "step 3 should have passed")
            self.assertIn("already in use", res.stderr)
            self.assertFalse(Path(env["HTTP_LAUNCH_MARKER"]).exists(), "http_server.py launched despite occupied port")


if __name__ == "__main__":
    unittest.main()
