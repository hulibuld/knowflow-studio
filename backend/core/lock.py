"""Cross-platform job file locking (filelock / flock / msvcrt) and process-tree cleanup."""

from __future__ import annotations

import math
import os
import signal
import subprocess
import time
from pathlib import Path
from typing import Any, List, Optional, Sequence

try:
    from filelock import FileLock as _ExternalFileLock
    from filelock import Timeout as _ExternalLockTimeout
except ImportError:  # pragma: no cover - fallback when running in bare stdlib environments
    _ExternalFileLock = None  # type: ignore[assignment]
    _ExternalLockTimeout = None  # type: ignore[assignment]


class JobLockTimeoutError(TimeoutError):
    """Raised when acquiring a job lock exceeds the configured timeout."""


class JobLock:
    """Cross-platform advisory file lock for `jobs/<job_id>/.knowflow.lock`.

    Uses `filelock.FileLock` when installed (POSIX `fcntl.flock` / Windows `msvcrt.locking`),
    with a native stdlib `fcntl.flock` / `msvcrt.locking` fallback so the contract holds even
    in bare stdlib test environments. Kernel releases the lock automatically on process crash.
    """

    def __init__(self, lock_path: Path | str, *, timeout: float = 10.0) -> None:
        if isinstance(timeout, bool) or not math.isfinite(float(timeout)) or float(timeout) < 0.0:
            raise ValueError(f"JobLock timeout must be finite and >= 0, got {timeout!r}")
        self.lock_path = Path(lock_path)
        self.timeout = float(timeout)
        self._ext_lock: Any = None
        self._native_fd: Optional[int] = None

    @property
    def backend_name(self) -> str:
        return "filelock" if _ExternalFileLock is not None else f"stdlib_{os.name}"

    def acquire(self) -> None:
        if self._ext_lock is not None or self._native_fd is not None:
            raise RuntimeError(f"JobLock already held by this instance: {self.lock_path}")
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        if _ExternalFileLock is not None:
            self._ext_lock = _ExternalFileLock(str(self.lock_path), timeout=self.timeout)
            try:
                self._ext_lock.acquire(timeout=self.timeout)
            except _ExternalLockTimeout as exc:  # type: ignore[misc]
                raise JobLockTimeoutError(
                    f"Timed out after {self.timeout}s waiting for lock {self.lock_path}"
                ) from exc
            return

        # Native stdlib fallback (POSIX fcntl.flock / Windows msvcrt.locking)
        fd = os.open(str(self.lock_path), os.O_CREAT | os.O_RDWR, 0o644)
        deadline = time.monotonic() + max(0.0, self.timeout)
        try:
            if os.name == "posix":
                import fcntl

                while True:
                    try:
                        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        self._native_fd = fd
                        return
                    except BlockingIOError:
                        if time.monotonic() >= deadline:
                            raise JobLockTimeoutError(
                                f"Timed out after {self.timeout}s waiting for lock {self.lock_path}"
                            )
                        time.sleep(0.05)
            elif os.name == "nt":  # pragma: no cover - Windows-only path
                import msvcrt

                while True:
                    try:
                        os.lseek(fd, 0, os.SEEK_SET)
                        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                        self._native_fd = fd
                        return
                    except OSError:
                        if time.monotonic() >= deadline:
                            raise JobLockTimeoutError(
                                f"Timed out after {self.timeout}s waiting for lock {self.lock_path}"
                            )
                        time.sleep(0.05)
            else:  # pragma: no cover
                self._native_fd = fd
        except BaseException:
            os.close(fd)
            raise

    def release(self) -> None:
        if self._ext_lock is not None:
            try:
                self._ext_lock.release()
            finally:
                self._ext_lock = None
            return

        if self._native_fd is not None:
            fd = self._native_fd
            self._native_fd = None
            try:
                if os.name == "posix":
                    import fcntl

                    fcntl.flock(fd, fcntl.LOCK_UN)
                elif os.name == "nt":  # pragma: no cover
                    import msvcrt

                    os.lseek(fd, 0, os.SEEK_SET)
                    msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
            finally:
                os.close(fd)

    def __enter__(self) -> "JobLock":
        self.acquire()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.release()


def _close_proc_pipes(proc: subprocess.Popen[Any]) -> None:
    for pipe in (proc.stdin, proc.stdout, proc.stderr):
        if pipe is not None:
            try:
                pipe.close()
            except OSError:
                pass


def _pgid_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def terminate_process_tree(proc: subprocess.Popen[Any], *, grace_seconds: float = 2.0) -> None:
    """Terminate a child process and its entire process tree (including grandchildren) cleanly."""
    try:
        if os.name == "posix":
            # Since spawned with start_new_session=True, pgid == proc.pid even after leader exits
            pgid = proc.pid
            if proc.poll() is None:
                try:
                    pgid = os.getpgid(proc.pid)
                except ProcessLookupError:
                    pgid = proc.pid
            if not _pgid_alive(pgid) and proc.poll() is not None:
                return
            try:
                os.killpg(pgid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            deadline = time.monotonic() + max(0.05, grace_seconds)
            while time.monotonic() < deadline:
                proc.poll()
                if proc.poll() is not None and not _pgid_alive(pgid):
                    return
                time.sleep(0.05)
            try:
                os.killpg(pgid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                pass
        else:  # pragma: no cover - Windows-only path
            try:
                subprocess.run(
                    ["taskkill", "/T", "/F", "/PID", str(proc.pid)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    check=False,
                    timeout=5,
                )
            except Exception:
                proc.kill()
            try:
                proc.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                pass
    finally:
        _close_proc_pipes(proc)


class ProcessTreeGuard:
    """Context manager tracking spawned subprocesses and cleaning their process trees on exit/signal."""

    def __init__(self, *, install_signal_handlers: bool = False, grace_seconds: float = 2.0) -> None:
        self.install_signal_handlers = install_signal_handlers
        self.grace_seconds = grace_seconds
        self._procs: List[subprocess.Popen[Any]] = []
        self._prev_sigint: Any = None
        self._prev_sigterm: Any = None

    def track(self, proc: subprocess.Popen[Any]) -> subprocess.Popen[Any]:
        self._procs.append(proc)
        return proc

    def spawn(
        self,
        args: Sequence[str],
        *,
        cwd: Optional[Path | str] = None,
        env: Optional[dict[str, str]] = None,
        stdin: Any = None,
        stdout: Any = subprocess.PIPE,
        stderr: Any = subprocess.PIPE,
        text: bool = False,
    ) -> subprocess.Popen[Any]:
        kwargs: dict[str, Any] = {
            "cwd": str(cwd) if cwd is not None else None,
            "env": env,
            "stdout": stdout,
            "stderr": stderr,
            "text": text,
        }
        if stdin is not None:
            kwargs["stdin"] = stdin
        if os.name == "posix":
            kwargs["start_new_session"] = True
        elif os.name == "nt":  # pragma: no cover
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        proc = subprocess.Popen(list(args), **kwargs)
        self._procs.append(proc)
        return proc

    def cleanup_all(self) -> None:
        for proc in reversed(self._procs):
            terminate_process_tree(proc, grace_seconds=self.grace_seconds)
        self._procs.clear()

    def _handle_signal(self, signum: int, _frame: Any) -> None:
        self.cleanup_all()
        raise KeyboardInterrupt(f"Received signal {signum}; terminated child process trees.")

    def __enter__(self) -> "ProcessTreeGuard":
        if self.install_signal_handlers and os.name == "posix":
            self._prev_sigint = signal.getsignal(signal.SIGINT)
            self._prev_sigterm = signal.getsignal(signal.SIGTERM)
            signal.signal(signal.SIGINT, self._handle_signal)
            signal.signal(signal.SIGTERM, self._handle_signal)
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        try:
            self.cleanup_all()
        finally:
            if self.install_signal_handlers and os.name == "posix":
                if self._prev_sigint is not None:
                    signal.signal(signal.SIGINT, self._prev_sigint)
                if self._prev_sigterm is not None:
                    signal.signal(signal.SIGTERM, self._prev_sigterm)
