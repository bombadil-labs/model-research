"""Unit tests for multi-slot Colab lock pool (`scripts/colab_slot.py`)."""
from __future__ import annotations

import fcntl
import os
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from colab_slot import acquire_slot, stagger_assign


def test_acquire_slot_falls_through_to_slot2(tmp_path: pathlib.Path):
    s1 = tmp_path / "slot1.lock"
    s2 = tmp_path / "slot2.lock"
    s3 = tmp_path / "slot3.lock"

    # Hold slot 1 exclusively
    fd1 = os.open(str(s1), os.O_CREAT | os.O_RDWR)
    fcntl.flock(fd1, fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        slot_num, fd2, path2 = acquire_slot(2, slot_paths=(s1, s2, s3), poll_s=0.05)
        try:
            assert slot_num == 2
            assert path2 == s2
        finally:
            fcntl.flock(fd2, fcntl.LOCK_UN)
            os.close(fd2)
    finally:
        fcntl.flock(fd1, fcntl.LOCK_UN)
        os.close(fd1)


def test_stagger_assign_writes_timestamp(tmp_path: pathlib.Path):
    lk = tmp_path / "assign.lock"
    stagger_assign(0.05, stagger_lock=lk)
    assert lk.exists()
    ts = float(lk.read_text().strip())
    assert ts > 0.0
