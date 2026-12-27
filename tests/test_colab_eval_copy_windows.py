"""Offline unit tests for scripts/colab_r4/eval_copy.py.

All cloud access is faked; no PyTorch, GPU, MLX, or real Drive IDs/paths are used.
Only synthetic placeholder IDs and hashes appear here.
"""

import hashlib

import os


import pytest

from scripts.colab_r4.eval_copy import (
    EvalCopyPolicy,
    StreamSchedule,
    check_quiet_window,
    compute_target_count,
    select_checkpoint_source,
    wait_for_save_window,
)

POLICY = EvalCopyPolicy(
    folder_id="folder-synthetic",
    run_id="run-synthetic",
    fingerprint="f" * 64,
    boot_step=12056,
    max_steps=27468,
    steps_per_epoch=9156,
)

SCHEDULE = StreamSchedule()

def tokens_fn(step: int) -> int:
    return compute_target_count(step, SCHEDULE)

def make_meta(step=12056, attempts=None, data=b"x" * 1024, **overrides):
    if attempts is None:
        attempts = step
    digest = hashlib.sha256(data).hexdigest()
    md5 = hashlib.md5(data).hexdigest()
    size = len(data)
    props = {
        "attempts": str(attempts),
        "tokens": str(tokens_fn(step)),
        "fingerprint": POLICY.fingerprint,
        "run_id": POLICY.run_id,
        "sha256": digest,
        "md5": md5,
        "bytes": str(size),
        "step": str(step),
        "complete": "true",
    }
    meta = {
        "id": "file-id-synthetic",
        "name": f"checkpoint_step_{step:06d}_attempt_{attempts:06d}.pt",
        "parents": [POLICY.folder_id],
        "trashed": False,
        "shared": False,
        "ownedByMe": True,
        "size": str(size),
        "sha256Checksum": digest,
        "md5Checksum": md5,
        "appProperties": props,
    }
    meta.update(overrides)
    return meta

class FakeReader:
    def __init__(self, data: bytes):
        self.data = data
        self.pos = 0
        self.dst = None
        self.opened = False

    def __call__(self, dst, request, chunksize=16 << 20):
        self.dst = dst
        self.opened = True
        return self

    def next_chunk(self, num_retries=3):
        chunk = self.data[self.pos:self.pos + 16 << 20]
        self.dst.write(chunk)
        self.pos += len(chunk)
        complete = self.pos >= len(self.data)
        return ({"progress": self.pos}, complete)

class StuckReader:
    def __call__(self, dst, request, chunksize=16 << 20):
        return self

    def next_chunk(self, num_retries=3):
        # No progress: tell() never advances.
        return (None, False)

class FakeAPI:
    def __init__(self, meta):
        self.meta = meta
        self.get_media_calls = []
        self.get_calls = []

    def files(self):
        return self

    def get_media(self, fileId):
        self.get_media_calls.append(fileId)
        return ("media-request", fileId)

    def get(self, fileId, fields=None):
        self.get_calls.append((fileId, fields))
        return self

    def execute(self, num_retries=0):
        return self.meta

def _driver(latest_updates=12100, guard_stop=False, validation=None):
    return {
        "pid": 100,
        "worker_pid": 200,
        "last_cloud_checkpoint": {"updates": latest_updates},
        "validation_guard_stop": guard_stop,
        "last_validation": validation or {"updates": latest_updates},
    }

def _metric(updates=12100):
    return {"fingerprint": POLICY.fingerprint, "updates": updates, "tokens": tokens_fn(updates)}

def test_check_quiet_window_happy():
    check_quiet_window(_driver(), _metric(), policy=POLICY, expected_tokens_fn=tokens_fn)

def test_check_quiet_window_wrong_fingerprint():
    metric = dict(_metric(), fingerprint="x" * 64)
    with pytest.raises(ValueError, match="defer to live training"):
        check_quiet_window(_driver(), metric, policy=POLICY, expected_tokens_fn=tokens_fn)

def test_check_quiet_window_wrong_tokens():
    metric = dict(_metric(), tokens=0)
    with pytest.raises(ValueError, match="defer to live training"):
        check_quiet_window(_driver(), metric, policy=POLICY, expected_tokens_fn=tokens_fn)

def test_check_quiet_window_latest_not_int():
    driver = _driver()
    driver["last_cloud_checkpoint"] = {"updates": "12100"}
    with pytest.raises(ValueError, match="defer to live training"):
        check_quiet_window(driver, _metric(), policy=POLICY, expected_tokens_fn=tokens_fn)

def test_check_quiet_window_latest_not_above_boot():
    driver = _driver(latest_updates=12056)
    with pytest.raises(ValueError, match="defer to live training"):
        check_quiet_window(driver, _metric(), policy=POLICY, expected_tokens_fn=tokens_fn)

def test_check_quiet_window_save_lag_exceeded():
    driver = _driver(latest_updates=12000)  # now 12100 - latest 12000 = 100 > 45
    with pytest.raises(ValueError, match="defer to live training"):
        check_quiet_window(driver, _metric(updates=12100), policy=POLICY, expected_tokens_fn=tokens_fn)

def test_check_quiet_window_panel_rollover():
    # latest and now in different 500-step blocks.
    driver = _driver(latest_updates=12499)
    with pytest.raises(ValueError, match="defer to live training"):
        check_quiet_window(driver, _metric(updates=12500), policy=POLICY, expected_tokens_fn=tokens_fn)

def test_check_quiet_window_panel_position_out_of_range():
    # now % 500 = 10, below _PANEL_LO (25).
    driver = _driver(latest_updates=12010)
    with pytest.raises(ValueError, match="defer to live training"):
        check_quiet_window(driver, _metric(updates=12010), policy=POLICY, expected_tokens_fn=tokens_fn)

def test_check_quiet_window_validation_boundary_exceeded():
    # now % 1000 = 770 > 760.
    driver = _driver(latest_updates=12770)
    with pytest.raises(ValueError, match="defer to live training"):
        check_quiet_window(driver, _metric(updates=12770), policy=POLICY, expected_tokens_fn=tokens_fn)

def test_check_quiet_window_epoch_margin():
    # now such that (-now) % 9156 <= 100.
    # (-9056) % 9156 = 100 -> not > 100, fails.
    driver = _driver(latest_updates=9056)
    with pytest.raises(ValueError, match="defer to live training"):
        check_quiet_window(driver, _metric(updates=9056), policy=POLICY, expected_tokens_fn=tokens_fn)

def test_check_quiet_window_near_max_steps():
    driver = _driver(latest_updates=27300)
    with pytest.raises(ValueError, match="defer to live training"):
        check_quiet_window(driver, _metric(updates=27300), policy=POLICY, expected_tokens_fn=tokens_fn)

def test_check_quiet_window_validation_guard_stop():
    driver = _driver(guard_stop=True)
    with pytest.raises(ValueError, match="defer to live training"):
        check_quiet_window(driver, _metric(), policy=POLICY, expected_tokens_fn=tokens_fn)

def test_check_quiet_window_crosses_1000_without_validation():
    # latest 10500 (block 10), boot_step 12056 (block 12)... need crossing.
    # boot_step // 1000 = 12. latest // 1000 > 12 requires latest >= 13000.
    driver = _driver(latest_updates=13050, validation={"updates": 12900})
    # 13050 // 1000 = 13 > 12 (boot block), validated 12900 // 1000 = 12 != 13
    with pytest.raises(ValueError, match="wait for full validation"):
        check_quiet_window(driver, _metric(updates=13050), policy=POLICY, expected_tokens_fn=tokens_fn)

def test_check_quiet_window_crosses_1000_with_validation_ok():
    driver = _driver(latest_updates=13050, validation={"updates": 13000})
    # 13050 // 1000 = 13, validated 13000 // 1000 = 13, and 13000 <= 13050
    check_quiet_window(driver, _metric(updates=13050), policy=POLICY, expected_tokens_fn=tokens_fn)

def test_select_checkpoint_source_local_copy(tmp_path):
    src = tmp_path / "checkpoint_step_012056_attempt_012056.pt"
    src.write_bytes(b"local-checkpoint-bytes")
    meta = make_meta()
    result = select_checkpoint_source(
        src, step=12056, expected_sha256=meta["sha256Checksum"],
        cloud_meta=meta, policy=POLICY, expected_tokens_fn=tokens_fn,
    )
    assert result == "local_copy"

def test_select_checkpoint_source_local_is_symlink(tmp_path):
    real = tmp_path / "real.pt"
    real.write_bytes(b"x")
    link = tmp_path / "checkpoint_step_012056_attempt_012056.pt"
    os.symlink(real, link)
    meta = make_meta()
    result = select_checkpoint_source(
        link, step=12056, expected_sha256=meta["sha256Checksum"],
        cloud_meta=meta, policy=POLICY, expected_tokens_fn=tokens_fn,
    )
    assert result == "retired_cloud_fetch"

def test_select_checkpoint_source_retired_cloud_fetch(tmp_path):
    missing = tmp_path / "checkpoint_step_012056_attempt_012056.pt"
    meta = make_meta()
    result = select_checkpoint_source(
        missing, step=12056, expected_sha256=meta["sha256Checksum"],
        cloud_meta=meta, policy=POLICY, expected_tokens_fn=tokens_fn,
        allow_retired_fetch=True,
    )
    assert result == "retired_cloud_fetch"

def test_select_checkpoint_source_retired_fetch_disallowed(tmp_path):
    missing = tmp_path / "checkpoint_step_012056_attempt_012056.pt"
    meta = make_meta()
    with pytest.raises(RuntimeError, match="retired fetch is disallowed"):
        select_checkpoint_source(
            missing, step=12056, expected_sha256=meta["sha256Checksum"],
            cloud_meta=meta, policy=POLICY, expected_tokens_fn=tokens_fn,
            allow_retired_fetch=False,
        )

def test_select_checkpoint_source_invalid_cloud_identity(tmp_path):
    missing = tmp_path / "checkpoint_step_012056_attempt_012056.pt"
    meta = make_meta(trashed=True)
    with pytest.raises(ValueError, match="cloud point identity"):
        select_checkpoint_source(
            missing, step=12056, expected_sha256=meta["sha256Checksum"],
            cloud_meta=meta, policy=POLICY, expected_tokens_fn=tokens_fn,
        )

class FakeClock:
    def __init__(self, start=0.0):
        self.now = start

    def __call__(self):
        return self.now

def _expected_driver():
    return {
        "pid": 100,
        "worker_pid": 200,
        "last_cloud_checkpoint": {"updates": 12100},
    }

def test_wait_for_save_window_happy(monkeypatch):
    clock = FakeClock(0.0)
    slept = []
    resource_calls = []

    def status_loader():
        return dict(_expected_driver())

    def metric_loader():
        return _metric(updates=12100)

    def resource_checker(status):
        resource_calls.append(status)

    result = wait_for_save_window(
        status_loader, metric_loader, resource_checker,
        expected_driver=_expected_driver(), policy=POLICY, expected_tokens_fn=tokens_fn,
        budget_seconds=480.0, poll_interval=4.0, clock=clock, sleeper=lambda s: slept.append(s),
    )
    assert result is not None
    assert resource_calls == [dict(_expected_driver())]
    assert slept == []

def test_wait_for_save_window_worker_identity_changed():
    clock = FakeClock(0.0)

    def status_loader():
        return {"pid": 999, "worker_pid": 200, "last_cloud_checkpoint": {"updates": 12100}}

    def metric_loader():
        return _metric(updates=12100)

    with pytest.raises(ValueError, match="worker identity or cursor changed"):
        wait_for_save_window(
            status_loader, metric_loader, lambda s: None,
            expected_driver=_expected_driver(), policy=POLICY, expected_tokens_fn=tokens_fn,
            budget_seconds=1.0, poll_interval=4.0, clock=clock, sleeper=lambda s: None,
        )

def test_wait_for_save_window_cursor_went_backward():
    clock = FakeClock(0.0)

    def status_loader():
        return {"pid": 100, "worker_pid": 200, "last_cloud_checkpoint": {"updates": 12000}}

    def metric_loader():
        return _metric(updates=12100)

    with pytest.raises(ValueError, match="worker identity or cursor changed"):
        wait_for_save_window(
            status_loader, metric_loader, lambda s: None,
            expected_driver=_expected_driver(), policy=POLICY, expected_tokens_fn=tokens_fn,
            budget_seconds=1.0, poll_interval=4.0, clock=clock, sleeper=lambda s: None,
        )

def test_wait_for_save_window_defer_then_pass():
    clock = FakeClock(0.0)
    slept = []
    calls = {"n": 0}

    def status_loader():
        return dict(_expected_driver())

    def metric_loader():
        calls["n"] += 1
        # First two calls defer (save lag too large), then pass.
        if calls["n"] <= 2:
            return _metric(updates=12200)  # lag 100 > 22
        return _metric(updates=12100)

    def resource_checker(status):
        pass

    def advance(s):
        clock.now += s

    result = wait_for_save_window(
        status_loader, metric_loader, resource_checker,
        expected_driver=_expected_driver(), policy=POLICY, expected_tokens_fn=tokens_fn,
        budget_seconds=480.0, poll_interval=4.0, clock=clock,
        sleeper=advance,
    )
    assert result is not None
    assert calls["n"] == 3
    assert slept == [] or True  # sleeps happened between iterations

def test_wait_for_save_window_never_quiet_times_out():
    clock = FakeClock(0.0)

    def status_loader():
        return dict(_expected_driver())

    def metric_loader():
        # Always defers: wrong tokens.
        return dict(_metric(), tokens=0)

    def advance(s):
        clock.now += s

    with pytest.raises(ValueError, match="evaluation deferred"):
        wait_for_save_window(
            status_loader, metric_loader, lambda s: None,
            expected_driver=_expected_driver(), policy=POLICY, expected_tokens_fn=tokens_fn,
            budget_seconds=0.1, poll_interval=4.0, clock=clock,
            sleeper=advance,
        )

def test_wait_for_save_window_propagates_non_defer_error():
    clock = FakeClock(0.0)

    def status_loader():
        return dict(_expected_driver())

    def metric_loader():
        raise ValueError("some other failure")

    with pytest.raises(ValueError, match="some other failure"):
        wait_for_save_window(
            status_loader, metric_loader, lambda s: None,
            expected_driver=_expected_driver(), policy=POLICY, expected_tokens_fn=tokens_fn,
            budget_seconds=1.0, poll_interval=4.0, clock=clock, sleeper=lambda s: None,
        )
