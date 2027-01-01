#!/usr/bin/env python3
"""HTTP endpoint bind-probe and PID ownership validation helpers for TP launchers."""

from __future__ import annotations

import argparse
import errno
import ipaddress
import os
import shutil
import socket
import subprocess
import sys
from pathlib import Path


def normalize_host(host: str) -> str:
    h = host.strip()
    if h.startswith("[") and h.endswith("]"):
        h = h[1:-1]
    return h or "0.0.0.0"


def format_endpoint(host: str, port: int) -> str:
    h = normalize_host(host)
    if ":" in h:
        return f"http://[{h}]:{port}"
    return f"http://{h}:{port}"


def _probe_targets(host: str, port: int) -> list[tuple[int, tuple]]:
    h = normalize_host(host)
    if ":" in h:
        try:
            infos = socket.getaddrinfo(h, port, socket.AF_INET6, socket.SOCK_STREAM)
            seen: set[tuple] = set()
            targets: list[tuple[int, tuple]] = []
            for family, _socktype, _proto, _canon, sockaddr in infos:
                key = (family, sockaddr)
                if key not in seen:
                    seen.add(key)
                    targets.append((family, sockaddr))
            if targets:
                return targets
        except socket.gaierror:
            pass
        return [(socket.AF_INET6, (h, port, 0, 0))]

    try:
        ipaddress.IPv4Address(h)
        return [(socket.AF_INET, (h, port))]
    except ValueError:
        pass

    infos = socket.getaddrinfo(h, port, socket.AF_UNSPEC, socket.SOCK_STREAM)
    seen = set()
    targets = []
    for family, _socktype, _proto, _canon, sockaddr in infos:
        if family not in (socket.AF_INET, socket.AF_INET6):
            continue
        key = (family, sockaddr)
        if key not in seen:
            seen.add(key)
            targets.append((family, sockaddr))
    if not targets:
        return [(socket.AF_INET, (h, port))]
    return targets


def probe_bind(host: str, port: int) -> tuple[bool, int | None, str]:
    """Probe (host, port) with SO_REUSEADDR=1 and WITHOUT SO_REUSEPORT.

    Returns (ok, err_no, err_msg).
    """
    try:
        targets = _probe_targets(host, port)
    except OSError as exc:
        return False, exc.errno, str(exc)

    for family, sockaddr in targets:
        try:
            with socket.socket(family, socket.SOCK_STREAM) as sock:
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                sock.bind(sockaddr)
        except OSError as exc:
            return False, exc.errno, str(exc)
    return True, None, ""


def _read_cmdline(proc_dir: Path) -> list[str]:
    try:
        raw = (proc_dir / "cmdline").read_bytes()
    except OSError:
        return []
    if not raw:
        return []
    parts = raw.split(b"\x00")
    while parts and parts[-1] == b"":
        parts.pop()
    return [p.decode("utf-8", errors="replace") for p in parts]


def _listening_socket_inodes(port: int, proc_root: Path) -> set[str]:
    inodes: set[str] = set()
    for table in ("net/tcp", "net/tcp6"):
        path = proc_root / table
        try:
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        for line in lines[1:]:
            fields = line.split()
            if len(fields) < 10:
                continue
            local_addr = fields[1]
            state = fields[3]
            inode = fields[9]
            if state != "0A" or inode == "0":
                continue
            if ":" not in local_addr:
                continue
            try:
                local_port = int(local_addr.rsplit(":", 1)[1], 16)
            except ValueError:
                continue
            if local_port == port:
                inodes.add(inode)
    return inodes


def find_listening_processes(port: int, proc_root: str | Path = "/proc") -> list[tuple[int, str]]:
    """Return sorted (pid, cmdline) tuples for Linux processes listening on TCP `port`."""
    root = Path(proc_root)
    inodes = _listening_socket_inodes(port, root)
    if not inodes:
        return []

    wanted_targets = {f"socket:[{inode}]" for inode in inodes}
    found: list[tuple[int, str]] = []
    try:
        entries = list(root.iterdir())
    except OSError:
        return []

    for entry in entries:
        if not entry.name.isdigit():
            continue
        fd_dir = entry / "fd"
        try:
            fds = list(fd_dir.iterdir())
        except OSError:
            continue
        matched = False
        for fd in fds:
            try:
                target = os.readlink(fd)
            except OSError:
                continue
            if target in wanted_targets:
                matched = True
                break
        if matched:
            pid = int(entry.name)
            argv = _read_cmdline(entry)
            if argv:
                cmd = " ".join(argv)
            else:
                try:
                    cmd = (entry / "comm").read_text(encoding="utf-8", errors="replace").strip()
                except OSError:
                    cmd = "<unknown>"
            found.append((pid, cmd))

    found.sort(key=lambda item: item[0])
    return found


def describe_listeners(port: int, proc_root: str | Path = "/proc") -> list[str]:
    procs = find_listening_processes(port, proc_root=proc_root)
    if procs:
        return [f"PID {pid}: {cmd}" for pid, cmd in procs]

    ss_bin = shutil.which("ss")
    if ss_bin:
        try:
            res = subprocess.run(
                [ss_bin, "-H", "-ltnp", f"sport = :{port}"],
                capture_output=True,
                text=True,
                timeout=2,
            )
            lines = [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]
            if lines:
                return lines
        except (OSError, subprocess.SubprocessError):
            pass
    return []


def _read_proc_uid(proc_dir: Path) -> int | None:
    status_path = proc_dir / "status"
    try:
        for line in status_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("Uid:"):
                parts = line.split()
                if len(parts) >= 3:
                    return int(parts[2])  # effective UID
                if len(parts) >= 2:
                    return int(parts[1])  # real UID
    except (OSError, ValueError):
        pass
    try:
        return proc_dir.stat().st_uid
    except OSError:
        return None


def _paths_match(candidate: str, expected: str, cwd: str | None = None) -> bool:
    if candidate == expected:
        return True
    exp_real = os.path.realpath(expected)
    cand_path = candidate
    if cwd and not os.path.isabs(cand_path):
        cand_path = os.path.join(cwd, cand_path)
    if os.path.normpath(cand_path) == os.path.normpath(expected):
        return True
    return os.path.realpath(cand_path) == exp_real


def _extract_flag(argv: list[str], flag: str) -> str | None:
    val: str | None = None
    prefix = flag + "="
    i = 0
    n = len(argv)
    while i < n:
        arg = argv[i]
        if arg == flag and i + 1 < n:
            val = argv[i + 1]
            i += 2
            continue
        if arg.startswith(prefix):
            val = arg[len(prefix):]
        i += 1
    return val


def verify_http_pid(
    pid: int,
    script_path: str,
    sock_path: str,
    host: str,
    port: int,
    *,
    uid: int | None = None,
    proc_root: str | Path = "/proc",
) -> tuple[bool, str]:
    """Validate that `pid` is owned by `uid` and runs `script_path` with matching args."""
    if pid <= 0:
        return False, f"invalid PID {pid}"

    proc_dir = Path(proc_root) / str(pid)
    if not proc_dir.is_dir():
        return False, f"PID {pid} is not running"

    expected_uid = os.geteuid() if uid is None else uid
    proc_uid = _read_proc_uid(proc_dir)
    if proc_uid is None:
        return False, f"cannot determine UID for PID {pid}"
    if proc_uid != expected_uid:
        return False, f"PID {pid} is owned by UID {proc_uid}, expected UID {expected_uid}"

    argv = _read_cmdline(proc_dir)
    if len(argv) < 2:
        return False, f"PID {pid} cmdline is empty or not a Python script"

    try:
        cwd = os.readlink(proc_dir / "cwd")
    except OSError:
        cwd = None

    script_idx = -1
    for idx, arg in enumerate(argv[1:], start=1):
        if _paths_match(arg, script_path, cwd=cwd):
            script_idx = idx
            break
    if script_idx < 0:
        return False, f"PID {pid} cmdline does not run {script_path}"

    script_args = argv[script_idx + 1 :]
    actual_sock = _extract_flag(script_args, "--socket")
    if actual_sock is None or not _paths_match(actual_sock, sock_path, cwd=cwd):
        return False, f"PID {pid} --socket={actual_sock!r} does not match {sock_path!r}"

    actual_host = _extract_flag(script_args, "--host")
    if actual_host is None:
        actual_host = "0.0.0.0"
    if normalize_host(actual_host) != normalize_host(host):
        return False, f"PID {pid} --host={actual_host!r} does not match {host!r}"

    actual_port = _extract_flag(script_args, "--port")
    if actual_port is None:
        actual_port = "8888"
    if str(actual_port) != str(port):
        return False, f"PID {pid} --port={actual_port!r} does not match {port!r}"

    return True, "ok"


def _cmd_probe_bind(args: argparse.Namespace) -> int:
    ok, err_no, err_msg = probe_bind(args.host, args.port)
    if ok:
        return 0

    endpoint = format_endpoint(args.host, args.port)
    if err_no == errno.EADDRINUSE:
        listeners = describe_listeners(args.port, proc_root=args.proc_root)
        lines = [
            f"HTTP endpoint {endpoint} is already in use (non-SO_REUSEPORT bind probe failed: {err_msg}).",
            "Refusing to launch because SO_REUSEPORT workers would silently share traffic with existing listener(s):",
        ]
        if listeners:
            for item in listeners:
                lines.append(f"  {item}")
        else:
            lines.append("  (unable to inspect listener PIDs; process may be owned by another user)")
        lines.append("Stop the existing listener(s) and retry.")
        print("\n".join(lines), file=sys.stderr)
        return 1

    print(f"HTTP endpoint {endpoint} bind probe failed: {err_msg}", file=sys.stderr)
    return 2


def _cmd_verify_pid(args: argparse.Namespace) -> int:
    ok, reason = verify_http_pid(
        args.pid,
        args.script,
        args.socket,
        args.host,
        args.port,
        uid=args.uid,
        proc_root=args.proc_root,
    )
    if ok:
        return 0
    if not args.quiet:
        print(reason, file=sys.stderr)
    return 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="HTTP endpoint bind probe and PID verifier for TP launchers.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_probe = sub.add_parser("probe-bind", help="Verify (host, port) is free without SO_REUSEPORT.")
    p_probe.add_argument("--host", required=True)
    p_probe.add_argument("--port", type=int, required=True)
    p_probe.add_argument("--proc-root", default="/proc")
    p_probe.set_defaults(func=_cmd_probe_bind)

    p_verify = sub.add_parser("verify-pid", help="Verify a pidfile PID owns the expected http_server.py.")
    p_verify.add_argument("--pid", type=int, required=True)
    p_verify.add_argument("--script", required=True)
    p_verify.add_argument("--socket", required=True)
    p_verify.add_argument("--host", required=True)
    p_verify.add_argument("--port", type=int, required=True)
    p_verify.add_argument("--uid", type=int, default=None)
    p_verify.add_argument("--proc-root", default="/proc")
    p_verify.add_argument("--quiet", action="store_true")
    p_verify.set_defaults(func=_cmd_verify_pid)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
