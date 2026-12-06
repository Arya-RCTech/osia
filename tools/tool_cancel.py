"""
tool_cancel.py — Cooperative cancellation and subprocess tree termination for OSIA tools.

When the user clicks Stop Generation (or shuts down the backend), request_cancel()
sets a shared threading.Event and immediately terminates all active tool subprocesses
(e.g. ripgrep, plocate, run_shell), allowing asyncio.to_thread() workers to exit
immediately and release _chat_lock.
"""

import os
import signal
import subprocess
import threading
import time
from typing import Any, List, Optional, Tuple, Union


_cancel_event = threading.Event()
_proc_lock = threading.Lock()
_active_procs: set[subprocess.Popen] = set()


def reset_cancel() -> None:
    """Clear cancellation state at the start of a new turn."""
    _cancel_event.clear()


def is_cancelled() -> bool:
    """Return True if the active generation/tool turn has been cancelled."""
    return _cancel_event.is_set()


def _terminate_proc(proc: subprocess.Popen) -> None:
    """Best-effort termination of a subprocess (and its process tree on POSIX & Windows)."""
    try:
        if proc.poll() is not None:
            return
        if os.name == "posix":
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            except Exception:
                proc.terminate()
        elif os.name == "nt":
            try:
                subprocess.run(
                    ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000),
                    timeout=3.0,
                )
            except Exception:
                proc.terminate()
        else:
            proc.terminate()
        try:
            proc.wait(timeout=0.3)
        except subprocess.TimeoutExpired:
            if os.name == "posix":
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except Exception:
                    proc.kill()
            else:
                proc.kill()
    except Exception:
        pass


def request_cancel() -> None:
    """Signal all running tools to stop immediately and kill active tool subprocesses."""
    _cancel_event.set()
    with _proc_lock:
        procs = list(_active_procs)
    for proc in procs:
        _terminate_proc(proc)


def run_cancellable_subprocess(
    cmd: Union[List[str], str],
    *,
    shell: bool = False,
    timeout: float = 15.0,
) -> Tuple[int, str, str, bool, bool]:
    """
    Run a subprocess while polling for cooperative cancellation and timeout.

    Returns:
        (returncode, stdout, stderr, timed_out, cancelled)
    """
    if is_cancelled():
        return -1, "", "", False, True

    kwargs: dict[str, Any] = {
        "shell": shell,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "text": True,
        "errors": "replace",
    }
    if os.name == "posix":
        kwargs["start_new_session"] = True
    elif os.name == "nt":
        kwargs["creationflags"] = (
            getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
            | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)
        )

    proc = subprocess.Popen(cmd, **kwargs)
    with _proc_lock:
        _active_procs.add(proc)

    deadline = time.monotonic() + max(0.1, float(timeout))
    try:
        while True:
            if is_cancelled():
                _terminate_proc(proc)
                try:
                    out, err = proc.communicate(timeout=0.2)
                except Exception:
                    out, err = "", ""
                return -1, out or "", err or "", False, True

            remaining = deadline - time.monotonic()
            if remaining <= 0:
                _terminate_proc(proc)
                try:
                    out, err = proc.communicate(timeout=0.2)
                except Exception:
                    out, err = "", ""
                return -1, out or "", err or "", True, False

            try:
                out, err = proc.communicate(timeout=min(0.1, remaining))
                if is_cancelled():
                    return -1, out or "", err or "", False, True
                return proc.returncode or 0, out or "", err or "", False, False
            except subprocess.TimeoutExpired:
                continue
    finally:
        with _proc_lock:
            _active_procs.discard(proc)
