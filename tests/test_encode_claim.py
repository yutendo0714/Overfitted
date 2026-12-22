"""Claim files that let several batch drivers share one job list (coolchic.encode)."""

import os
import socket
import subprocess
import sys

from overfitted.coolchic.encode import CLAIM, claim, release


def test_claim_and_release(tmp_path):
    wd = tmp_path / "job"
    assert claim(wd)
    assert (wd / CLAIM).read_text().split() == [socket.gethostname(), str(os.getpid())]
    # held by this (live) process: a second claim fails, also from this process
    assert not claim(wd)
    release(wd)
    assert not (wd / CLAIM).exists()
    assert claim(wd)
    release(wd)


def test_claim_of_other_live_process_is_kept(tmp_path):
    wd = tmp_path / "job"
    wd.mkdir()
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        (wd / CLAIM).write_text(f"{socket.gethostname()} {proc.pid}")
        assert not claim(wd)
        release(wd)  # not ours: left alone
        assert (wd / CLAIM).exists()
    finally:
        proc.kill()
        proc.wait()
    # its process is gone: the stale claim is taken over
    assert claim(wd)
    assert (wd / CLAIM).read_text().split()[1] == str(os.getpid())
    release(wd)


def test_claim_of_other_host_is_kept(tmp_path):
    wd = tmp_path / "job"
    wd.mkdir()
    (wd / CLAIM).write_text("some-other-host 1")
    assert not claim(wd)
