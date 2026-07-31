"""Utilities for executing model-generated Python code.

This module is adapted from nanochat's ``nanochat/execution.py``, which in turn
is adapted from OpenAI HumanEval.  Each candidate runs in a separate process,
inside a temporary directory, with a timeout and memory limit.

Important: this is a reliability guard, not a kernel-level security sandbox.
It protects the host from common accidental failures (infinite loops, fork
bombs, file deletion, etc.), but deliberately malicious Python can still bypass
these protections.  Run evaluation jobs as a non-privileged user.
"""

from __future__ import annotations

import contextlib
import faulthandler
import io
import multiprocessing
import os
import platform
import signal
import tempfile
import traceback
from dataclasses import asdict, dataclass
from typing import Optional


@dataclass
class ExecutionResult:
    """Structured result returned by :func:`execute_code`."""

    success: bool
    stdout: str = ""
    stderr: str = ""
    error: Optional[str] = None
    timeout: bool = False
    memory_exceeded: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


class TimeoutException(Exception):
    """Raised inside the child process when its wall-clock limit expires."""


class WriteOnlyStringIO(io.StringIO):
    """A fake stdin that rejects attempts by generated code to read input."""

    def read(self, *args, **kwargs):
        raise OSError("stdin is disabled during code evaluation")

    def readline(self, *args, **kwargs):
        raise OSError("stdin is disabled during code evaluation")

    def readlines(self, *args, **kwargs):
        raise OSError("stdin is disabled during code evaluation")

    def readable(self) -> bool:
        return False


class RedirectStdin(contextlib._RedirectStream):  # type: ignore[attr-defined]
    _stream = "stdin"


@contextlib.contextmanager
def time_limit(seconds: float):
    """Interrupt code in the child process after ``seconds`` wall-clock time."""

    def signal_handler(_signum, _frame):
        raise TimeoutException(f"execution exceeded {seconds} seconds")

    previous_handler = signal.signal(signal.SIGALRM, signal_handler)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous_handler)


@contextlib.contextmanager
def capture_io():
    """Capture stdout/stderr and replace stdin with a non-readable object."""

    stdout_capture = io.StringIO()
    stderr_capture = io.StringIO()
    with contextlib.redirect_stdout(stdout_capture):
        with contextlib.redirect_stderr(stderr_capture):
            with RedirectStdin(WriteOnlyStringIO()):
                yield stdout_capture, stderr_capture


@contextlib.contextmanager
def temporary_working_directory():
    """Run code in a temporary directory and restore the original cwd."""

    original_cwd = os.getcwd()
    with tempfile.TemporaryDirectory() as dirname:
        os.chdir(dirname)
        try:
            yield
        finally:
            os.chdir(original_cwd)


def reliability_guard(maximum_memory_bytes: Optional[int]) -> None:
    """Disable common destructive operations in the child process.

    This follows HumanEval/nanochat's guard.  Imports and normal computation are
    left available because HumanEval+ tests import NumPy in most test cases.
    """

    if maximum_memory_bytes is not None and platform.system() != "Darwin":
        import resource

        for limit in (resource.RLIMIT_AS, resource.RLIMIT_DATA, resource.RLIMIT_STACK):
            resource.setrlimit(limit, (maximum_memory_bytes, maximum_memory_bytes))

    faulthandler.disable()

    import builtins
    import shutil
    import subprocess
    import sys

    builtins.exit = None
    builtins.quit = None
    builtins.help = None

    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

    # Disable operations that can modify the host or create more processes.
    for name in (
        "kill",
        "killpg",
        "system",
        "remove",
        "removedirs",
        "rmdir",
        "fchdir",
        "setuid",
        "fork",
        "forkpty",
        "rename",
        "renames",
        "truncate",
        "replace",
        "unlink",
        "chmod",
        "fchmod",
        "chown",
        "fchown",
        "chroot",
        "lchflags",
        "lchmod",
        "lchown",
    ):
        if hasattr(os, name):
            setattr(os, name, None)

    shutil.rmtree = None
    shutil.move = None
    shutil.chown = None
    subprocess.Popen = None  # type: ignore[assignment]

    # Prevent common debugging/parallel libraries from being imported.
    for module_name in ("ipdb", "joblib", "psutil", "tkinter", "resource"):
        sys.modules[module_name] = None


def _unsafe_execute(
    code: str,
    timeout: float,
    maximum_memory_bytes: Optional[int],
    result_connection,
) -> None:
    """Child-process target. One small result dictionary is sent via a pipe."""

    with temporary_working_directory():
        # Save cleanup functions before reliability_guard disables them.
        import shutil

        saved_rmtree = shutil.rmtree
        saved_rmdir = os.rmdir
        saved_chdir = os.chdir
        saved_unlink = os.unlink

        result = ExecutionResult(success=False).to_dict()
        try:
            reliability_guard(maximum_memory_bytes)
            with capture_io() as (stdout_capture, stderr_capture):
                with time_limit(timeout):
                    exec(code, {})
            result = ExecutionResult(
                success=True,
                stdout=stdout_capture.getvalue(),
                stderr=stderr_capture.getvalue(),
            ).to_dict()
        except TimeoutException as exc:
            result = ExecutionResult(
                success=False, error=str(exc), timeout=True
            ).to_dict()
        except MemoryError as exc:
            result = ExecutionResult(
                success=False,
                error=f"MemoryError: {exc}",
                memory_exceeded=True,
            ).to_dict()
        except BaseException:
            result = ExecutionResult(
                success=False,
                error=traceback.format_exc(limit=20),
            ).to_dict()
        finally:
            shutil.rmtree = saved_rmtree
            os.rmdir = saved_rmdir
            os.chdir = saved_chdir
            os.unlink = saved_unlink
            try:
                result_connection.send(result)
            finally:
                result_connection.close()



def execute_code(
    code: str,
    timeout: float = 10.0,
    maximum_memory_bytes: Optional[int] = 1024 * 1024 * 1024,
) -> ExecutionResult:
    """Execute Python code in a killable child process.

    HumanEval+ imports NumPy in almost every task, so the default memory limit is
    1 GiB instead of nanochat's 256 MiB.
    """

    receive_connection, send_connection = multiprocessing.Pipe(duplex=False)
    process = multiprocessing.Process(
        target=_unsafe_execute,
        args=(code, timeout, maximum_memory_bytes, send_connection),
    )
    process.start()
    send_connection.close()
    process.join(timeout=timeout + 2)

    if process.is_alive():
        process.kill()
        process.join(timeout=1)
        receive_connection.close()
        return ExecutionResult(
            success=False,
            error="execution timed out (process killed)",
            timeout=True,
        )

    if not receive_connection.poll(0.1):
        receive_connection.close()
        return ExecutionResult(
            success=False,
            error=f"execution process exited without a result (exitcode={process.exitcode})",
        )

    result = receive_connection.recv()
    receive_connection.close()
    return ExecutionResult(**result)
