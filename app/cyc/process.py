"""Run a child process while watching for output, cancellation and silence."""

import contextlib
import os
import queue
import signal
import subprocess
import threading
import time
from collections import deque
from collections.abc import Callable

LOG_LINES = 8

# Children get only what they need, so no token or other secret reaches build scripts.
_PASSED_ON = (
    "PATH", "HOME", "TMPDIR", "LANG", "LC_ALL", "LC_CTYPE", "LD_LIBRARY_PATH",
    "SSL_CERT_FILE", "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE",
    "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "http_proxy", "https_proxy", "no_proxy",
)  # fmt: skip


def clean_env(*names: str, prefixes: tuple[str, ...] = ()) -> dict[str, str]:
    keep = {*_PASSED_ON, *names}
    return {k: v for k, v in os.environ.items() if k in keep or k.startswith(prefixes)}


class Stopped(Exception):
    """The process was stopped on request."""


class Silent(Exception):
    """The process gave no output for too long."""


def run(
    command: list[str],
    env: dict[str, str],
    should_stop: Callable[[], bool],
    on_line: Callable[[str, bool], None],
    idle_timeout: float,
) -> int:
    """Run `command` in its own process group and feed each line to `on_line(line, is_stdout)`."""
    process = subprocess.Popen(
        command,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )
    chunks: queue.Queue = queue.Queue()

    def read(pipe, is_stdout: bool) -> None:
        with pipe:
            while chunk := os.read(pipe.fileno(), 65536):
                chunks.put((is_stdout, chunk))
        chunks.put((is_stdout, None))

    for pipe, is_stdout in ((process.stdout, True), (process.stderr, False)):
        threading.Thread(target=read, args=(pipe, is_stdout), daemon=True).start()

    buffers = {True: b"", False: b""}
    open_pipes = 2
    last_output = time.monotonic()
    try:
        while open_pipes:
            if should_stop():
                raise Stopped
            try:
                is_stdout, chunk = chunks.get(timeout=0.2)
            except queue.Empty:
                silence = time.monotonic() - last_output
                if process.poll() is not None and silence > 5:
                    break  # a grandchild is holding the pipes open
                if silence > idle_timeout:
                    raise Silent from None
                continue
            last_output = time.monotonic()
            if chunk is None:
                open_pipes -= 1
                data, buffers[is_stdout] = buffers[is_stdout] + b"\n", b""
            else:
                data = buffers[is_stdout] + chunk
            # Progress bars redraw with \r; treat it as a line break.
            *lines, buffers[is_stdout] = data.replace(b"\r", b"\n").split(b"\n")
            for line in lines:
                if line.strip():
                    on_line(line.decode("utf-8", "replace"), is_stdout)
        return process.wait(timeout=idle_timeout)
    finally:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(process.pid, signal.SIGKILL)
        process.wait()


def tail() -> deque[str]:
    return deque(maxlen=LOG_LINES)
