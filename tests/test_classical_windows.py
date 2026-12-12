"""Only generated integers and short packed streams. No trainer or model imports."""
from __future__ import annotations

from copy import deepcopy
import hashlib

import numpy as np
import pytest

from scripts.audit_classical_windows import audit
from src.corpus.sampling import TokenWindowSampler, validate_window_shifts, window_slack


def test_window_boundaries_change_but_order_and_coverage_do_not():
    for width in (1, 2, 5, 8):
        for n in range(2, 4 * width + 2):
            x = np.arange(n)
            original = TokenWindowSampler(n, width, 2)
            baseline = original.state_dict()
            assert "window_shift" not in baseline
            for shift in range(window_slack(n, width) + 1):
                sampler = TokenWindowSampler(n, width, 2, window_shift=shift)
                state = sampler.state_dict()
                assert state.get("window_shift", 0) == shift
                assert state["permutation"] == baseline["permutation"]
                labels = []
                while sampler.remaining:
                    inputs, targets, valid = sampler.next_batch(x)
                    for row, truth, count in zip(inputs, targets, valid):
                        assert 1 <= count <= width
                        assert np.array_equal(row[:count] + 1, truth[:count])
                        assert np.all(truth[count:] == -100)
                        if truth[0] == 1 and shift:
                            assert count == width - shift
                            assert not row[count:].any()
                        labels.extend(truth[:count].tolist())
                assert sorted(labels) == list(range(1, n))
            with pytest.raises(ValueError):
                TokenWindowSampler(n, width, 2, window_shift=window_slack(n, width) + 1)


def test_require_an_exact_shift_plan():
    assert window_slack(3, 8) == window_slack(17, 8) == 0
    assert window_slack(18, 8) == 7
    for bad in (None, False, (0, 7), [], [0], [False, 0], [0, 0.0], [0, 8], [-1, 0]):
        with pytest.raises(ValueError):
            validate_window_shifts(18, 8, 2, bad)
    with pytest.raises(ValueError):
        validate_window_shifts(3, 8, 1, [1])
    with pytest.raises(ValueError):
        TokenWindowSampler.for_epoch(18, {"epochs": 3}, True)
    plan = dict(context=8, batch=2, seed=77, epochs=1)
    for bad in ({"seed": True}, {"epochs": True}, {"epochs": 1.0}):
        with pytest.raises(ValueError):
            TokenWindowSampler.for_epoch(18, {**plan, **bad}, 0)


def test_consistent_resume_for_every_update_including_first_and_last_short_windows():
    data = np.arange(50)
    plan = dict(context=8, batch=2, seed=77, epochs=3, epoch_window_shifts=[0, 3, 7])
    updates = tokens = 0
    for epoch in range(3):
        sampler = TokenWindowSampler.for_epoch(len(data), plan, epoch)
        if not epoch:
            sampler.restore_progress(sampler.state_dict(), epoch=0, updates=0, attempts=0,
                                     tokens=0, accumulation=2)
        while sampler.remaining:
            for _ in range(2):
                if sampler.remaining:
                    _, _, valid = sampler.next_batch(data)
                    tokens += int(valid.sum())
            updates += 1
            state = sampler.state_dict()
            args = dict(epoch=epoch, updates=updates, attempts=updates + 1,
                        tokens=tokens, accumulation=2)
            resumed = TokenWindowSampler.for_epoch(len(data), plan, epoch)
            before = resumed.state_dict()
            changes = [
                {"cursor": state["cursor"] - 1},
                {"window_shift": (sampler.window_shift + 1) % 8},
                {"permutation": state["permutation"][1:] + state["permutation"][:1]},
                {"rng_state": TokenWindowSampler(len(data), 8, 2, 44).state_dict()["rng_state"]},
            ]
            for patch in changes:
                with pytest.raises(ValueError):
                    resumed.restore_progress({**state, **patch}, **args)
                assert resumed.state_dict() == before
            for patch in ({"tokens": tokens + 1}, {"attempts": updates - 1},
                          {"tokens": False}, {"updates": updates - 1}, {"accumulation": 0}):
                with pytest.raises(ValueError):
                    resumed.restore_progress(state, **{**args, **patch})
                assert resumed.state_dict() == before
            resumed.restore_progress(state, **args)
            assert resumed.state_dict() == state
            assert resumed.remaining == sampler.remaining
            if resumed.remaining:
                for a, b in zip(resumed.next_batch(data), deepcopy(sampler).next_batch(data)):
                    assert np.array_equal(a, b)
        assert tokens == (epoch + 1) * (len(data) - 1)


def test_prefix_histogram_matches_actual_slices(tmp_path):
    rng = np.random.default_rng(9283)
    for width in (1, 2, 5, 8):
        for count in range(1, 14):
            size = 2 * count
            data = rng.integers(4, 32, size=size, dtype="<u2")
            data[-1] = 3
            if size > 4:
                data[2:-2:4] = 3
            path = tmp_path / "train.bin"
            path.write_bytes(data.tobytes())
            slack = window_slack(size, width)
            shifts = [0, slack // 2, slack]
            lengths = list(range(1, width + 1))
            result = audit(path, hashlib.sha256(path.read_bytes()).hexdigest(),
                           width, shifts, lengths)
            # Enumerate labels from actual sampler rows, not modulo arithmetic.
            age = []
            since_eos = 0
            for t in data:
                age.append(since_eos if t != 3 else -1)
                since_eos = since_eos + 1 if t != 3 else 0
            prefix = []
            for shift in shifts:
                s = TokenWindowSampler(size, width, 3, window_shift=shift)
                covered = {}
                while s.remaining:
                    _, y, valid = s.next_batch(np.arange(size))
                    for row, n in zip(y, valid):
                        covered.update({int(t): j for j, t in enumerate(row[:n], 1)})
                prefix.append(covered)
            for k in lengths:
                eligible = [i for i, history in enumerate(age) if history >= k]
                seen = [sum(e[i] >= k for e in prefix) for i in eligible]
                expected = [sum(e[i] < k for i in eligible) for e in prefix]
                got = result["metrics"][str(k)]
                assert got["eligible"] == len(eligible)
                assert got["fixed_never"] == expected[0]
                assert got["per_epoch_missed"] == expected
                assert got["trial_never"] == seen.count(0)
                assert got["trial_seen_epochs"] == [seen.count(i) for i in range(4)]
            assert not result["quality_passed"]


def test_no_report_on_bad_input(tmp_path):
    path = tmp_path / "train.bin"
    for ids in ([5, 1], [3, 3], [5, 3, 3], [0, 3], [2, 3], []):
        path.write_bytes(np.asarray(ids, dtype="<u2").tobytes())
        with pytest.raises(ValueError):
            audit(path, hashlib.sha256(path.read_bytes()).hexdigest(), 4, [0], [1])
    path.write_bytes(np.array([4, 3], dtype="<u2").tobytes())
    h = hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="SHA"):
        audit(path, "0" * 64, 4, [0], [1])
    for history in ([], [1, 1], [0], [5]):
        with pytest.raises(ValueError):
            audit(path, h, 4, [0], history)


def test_fixed_reference_does_not_follow_trial_order(tmp_path):
    path = tmp_path / "train.bin"
    path.write_bytes(np.asarray([4, 5, 6, 7, 8, 3], dtype="<u2").tobytes())
    h = hashlib.sha256(path.read_bytes()).hexdigest()
    first = audit(path, h, 4, [0, 2], [2])["metrics"]["2"]
    reverse = audit(path, h, 4, [2, 0], [2])["metrics"]["2"]
    assert first["fixed_never"] == reverse["fixed_never"] == 0
    assert first["per_epoch_missed"] == [0, 1]
    assert reverse["per_epoch_missed"] == [1, 0]
