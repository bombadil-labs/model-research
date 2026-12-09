"""Multi-slot flock pool for concurrent Google Colab GPU jobs.

Slot 1 maps to `/tmp/model-research-colab.lock` for backward compatibility with
existing single-lock `flock` callers; slots 2 and 3 map to
`/tmp/model-research-colab-slot2.lock` and `/tmp/model-research-colab-slot3.lock`.

Default concurrency is 2 parallel Colab VMs (`--max-slots 2`), with `--max-slots 3`
available when justified. Acquires a short stagger lock (`/tmp/model-research-colab-assign.lock`)
before launching so two newly started slots do not collide on `/tun/m/assign`.

Usage:
  python scripts/colab_slot.py --max-slots 2 -- python scripts/shame_axis/conscription_taxonomy_bridge_colab.py ...
"""
from __future__ import annotations

import argparse
import fcntl
import os
import pathlib
import subprocess
import sys
import time
from typing import Sequence

SLOT_PATHS: tuple[pathlib.Path, ...] = (
    pathlib.Path("/tmp/model-research-colab.lock"),
    pathlib.Path("/tmp/model-research-colab-slot2.lock"),
    pathlib.Path("/tmp/model-research-colab-slot3.lock"),
)
ASSIGN_STAGGER_LOCK = pathlib.Path("/tmp/model-research-colab-assign.lock")


def acquire_slot(
    max_slots: int = 2,
    *,
    slot_paths: Sequence[pathlib.Path] = SLOT_PATHS,
    poll_s: float = 2.0,
) -> tuple[int, int, pathlib.Path]:
    """Block until one of the first `max_slots` lock files is acquired exclusively.

    Returns `(slot_number_1based, file_descriptor, lock_path)`.
    """
    if not (1 <= max_slots <= len(slot_paths)):
        raise ValueError(f"max_slots must be in 1..{len(slot_paths)}, got {max_slots}")
    candidates = list(slot_paths[:max_slots])
    while True:
        for idx, path in enumerate(candidates, start=1):
            fd = os.open(str(path), os.O_CREAT | os.O_RDWR, 0o666)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return idx, fd, path
            except BlockingIOError:
                os.close(fd)
        time.sleep(poll_s)


def stagger_assign(
    stagger_s: float = 12.0,
    *,
    stagger_lock: pathlib.Path = ASSIGN_STAGGER_LOCK,
) -> None:
    """Serialize initial launch by `stagger_s` so two slots don't race `/tun/m/assign`."""
    if stagger_s <= 0:
        return
    fd = os.open(str(stagger_lock), os.O_CREAT | os.O_RDWR, 0o666)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        now = time.time()
        try:
            raw = os.pread(fd, 64, 0).decode("ascii", errors="ignore").strip()
            last_ts = float(raw) if raw else 0.0
        except ValueError:
            last_ts = 0.0
        wait = (last_ts + stagger_s) - now
        if wait > 0:
            time.sleep(wait)
        stamp = f"{time.time():.3f}\n".encode("ascii")
        os.ftruncate(fd, 0)
        os.pwrite(fd, stamp, 0)
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run a command under a multi-slot Colab GPU lock pool.")
    ap.add_argument("--max-slots", type=int, default=2, choices=[1, 2, 3])
    ap.add_argument("--stagger-s", type=float, default=12.0)
    ap.add_argument("--poll-s", type=float, default=2.0)
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    args = ap.parse_args(argv)

    cmd = list(args.cmd)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        ap.error("Provide a command after `--`.")

    slot_num, fd, lock_path = acquire_slot(args.max_slots, poll_s=args.poll_s)
    print(f"[colab-slot] acquired slot {slot_num}/{args.max_slots} ({lock_path})", flush=True)
    try:
        stagger_assign(args.stagger_s)
        proc = subprocess.run(cmd)
        return proc.returncode
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


if __name__ == "__main__":
    raise SystemExit(main())
