from __future__ import annotations

import fcntl
import itertools
import json
import os
import signal
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path


class Cancelled(RuntimeError):
    pass


@contextmanager
def exclusive_file(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield fd
    finally:
        os.close(fd)


def terminate_group(proc):
    # Also kill descendants after the group leader has exited.
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=3)
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    proc.wait()


def run_process(
    argv,
    cwd,
    log,
    timeout,
    stop,
    env=None,
    pass_fds=(),
    wrap_up_path=None,
    wrap_up_before=0.0,
):
    with Path(log).open("w") as stream:
        proc = subprocess.Popen(
            argv,
            cwd=cwd,
            stdout=stream,
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=True,
            pass_fds=pass_fds,
        )
        record = Path(log).with_suffix(".process.json")
        record.write_text(json.dumps({"pid": proc.pid, "start_ticks": process_ticks(proc.pid)}))
        start = time.monotonic()
        wall_deadline = time.time() + float(timeout)
        wrap_signaled = False
        wrap_target = Path(wrap_up_path) if wrap_up_path else None
        wrap_margin = max(0.0, float(wrap_up_before or 0.0))
        if wrap_target is not None:
            wrap_target.unlink(missing_ok=True)
        try:
            while proc.poll() is None:
                if stop.is_set():
                    raise Cancelled("run cancelled")
                elapsed = time.monotonic() - start
                remaining = float(timeout) - elapsed
                if (
                    wrap_target is not None
                    and not wrap_signaled
                    and wrap_margin > 0.0
                    and remaining <= wrap_margin
                    and remaining > 0.0
                ):
                    tmp = wrap_target.with_suffix(wrap_target.suffix + ".tmp")
                    tmp.write_text(
                        json.dumps(
                            {
                                "signal": "wrap_up",
                                "deadline": wall_deadline,
                                "remaining_s": round(remaining, 2),
                            }
                        )
                        + "\n"
                    )
                    tmp.replace(wrap_target)
                    wrap_signaled = True
                if elapsed > timeout:
                    raise TimeoutError(f"command exceeded {timeout:.1f}s; see {log}")
                stop.wait(0.2)
            if proc.returncode:
                raise RuntimeError(f"command exited {proc.returncode}; see {log}")
        finally:
            terminate_group(proc)
            record.unlink(missing_ok=True)


def process_ticks(pid):
    # /proc stat comm can contain whitespace and parentheses.
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19]
    except FileNotFoundError:
        return None


def recover_process(record):
    record = Path(record)
    data = json.loads(record.read_text())
    pid = data["pid"]
    if data["start_ticks"] is not None and process_ticks(pid) == data["start_ticks"]:
        if os.getpgid(pid) != pid:
            raise RuntimeError("recovery target is no longer the owned process group")
        os.killpg(pid, signal.SIGTERM)
        time.sleep(0.2)
        if process_ticks(pid) == data["start_ticks"]:
            os.killpg(pid, signal.SIGKILL)
    record.unlink(missing_ok=True)


def idle_gpus(hardware):
    return {str(d["id"]) for d in hardware.inventory() if d["available"] and not d["busy_pids"]}


class GpuPool:
    def __init__(self, config, stop, hardware, simulate=False):
        self.config, self.stop, self.simulate = config, stop, simulate
        self.hardware = hardware

    @contextmanager
    def lease(self, count, managed, timeout):
        if count == 0:
            yield [], []
            return
        candidates = sorted(
            {
                tuple(sorted(c, key=str))
                for g in self.config["groups"]
                for c in itertools.combinations(g, count)
            },
            key=lambda c: tuple(map(str, c)),
        )
        if not candidates:
            raise ValueError(f"no topology group provides {count} cards")
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.stop.is_set():
                raise Cancelled("cancelled while waiting for GPUs")
            idle = set(map(str, self.config["ids"])) if self.simulate else idle_gpus(self.hardware)
            for cards in candidates:
                if not set(map(str, cards)) <= idle:
                    continue
                descriptors = []
                acquired = False
                try:
                    # Reservation locks are owned by this scheduler. A managed optimizer's
                    # own locks belong to its broker/judge; holding both would deadlock.
                    directories = [self.config["reservation_dir"]]
                    if not managed and not self.simulate:
                        directories += self.config["lock_dirs"]
                    for folder in directories:
                        Path(folder).mkdir(parents=True, exist_ok=True)
                        for gpu in cards:
                            fd = os.open(
                                Path(folder) / f"gpu-{gpu}.lock",
                                os.O_CREAT | os.O_RDWR,
                                0o666,
                            )
                            descriptors.append(fd)
                            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    # Recheck after taking all locks, avoiding check-then-lock races.
                    if not self.simulate and not set(map(str, cards)) <= idle_gpus(self.hardware):
                        continue
                    acquired = True
                except BlockingIOError:
                    pass
                finally:
                    if not acquired:
                        for fd in descriptors:
                            os.close(fd)
                if acquired:
                    try:
                        yield list(cards), descriptors
                        return
                    finally:
                        for fd in descriptors:
                            os.close(fd)
            self.stop.wait(0.5)
        raise TimeoutError("GPU queue timeout: no complete idle group available")
