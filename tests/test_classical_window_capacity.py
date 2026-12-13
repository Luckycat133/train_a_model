"""A legal stride change must not silently add an update or repeat a label."""
import hashlib
import math

import numpy as np
import pytest

from scripts.audit_classical_windows import audit
from src.corpus.sampling import TokenWindowSampler, validate_window_shifts


def test_extra_edge_uses_only_an_existing_underfilled_batch():
    # 27 targets in four rows at width 8. Shift 7 needs a fifth row.
    with pytest.raises(ValueError):
        TokenWindowSampler(28, 8, 3, window_shift=7)
    with pytest.raises(ValueError):
        TokenWindowSampler(28, 8, 2, window_shift=7, allow_extra_window=True)
    with pytest.raises(ValueError):
        TokenWindowSampler(9, 8, 3, window_shift=1, allow_extra_window=True)
    with pytest.raises(ValueError):
        validate_window_shifts(28, 8, 1, [7], allow_extra_window=True)
    with pytest.raises(ValueError):
        validate_window_shifts(28, 8, 1, [8], batch=3, allow_extra_window=True)
    with pytest.raises(ValueError):
        validate_window_shifts(28, 8, 1, [7], batch=True, allow_extra_window=True)
    sampler = TokenWindowSampler(28, 8, 3, window_shift=7, allow_extra_window=True)
    assert sampler.n_windows == 5
    assert sampler.state_dict()["allow_extra_window"] is True


@pytest.mark.parametrize("flag", ["true", 1, 0, None, []])
def test_plan_requires_boolean_permission_and_explicit_offsets(flag):
    plan = dict(context=8, epochs=2, seed=1, batch=3)
    for kwargs in (dict(allow_extra_window=flag, epoch_window_shifts=[0, 7]),
                   dict(allow_extra_window=True)):
        with pytest.raises(ValueError):
            TokenWindowSampler.for_epoch(28, {**plan, **kwargs}, 0)
    # Validate all offsets before the first step, even if the first one fits.
    with pytest.raises(ValueError):
        TokenWindowSampler.for_epoch(28, dict(plan, batch=2, allow_extra_window=True,
                                             epoch_window_shifts=[0, 7]), 0)


def test_each_target_once_with_and_without_one_extra_row():
    for width in (2, 3, 5, 8, 11):
        for n in range(width + 2, 6 * width + 2):
            data = np.arange(n)
            baseline = math.ceil((n - 1) / width)
            for batch in (1, 2, 3, 5):
                for shift in range(width):
                    count = math.ceil((n - 1 + shift) / width)
                    if math.ceil(count / batch) > math.ceil(baseline / batch):
                        with pytest.raises(ValueError):
                            TokenWindowSampler(n, width, batch, window_shift=shift,
                                               allow_extra_window=True)
                        continue
                    s = TokenWindowSampler(n, width, batch, window_shift=shift,
                                           allow_extra_window=True)
                    assert s.n_windows == count
                    targets = []
                    batches = 0
                    while s.remaining:
                        x, y, valid = s.next_batch(data)
                        batches += 1
                        for row, truth, length in zip(x, y, valid):
                            assert 1 <= length <= width
                            assert np.array_equal(row[:length] + 1, truth[:length])
                            assert np.all(truth[length:] == -100)
                            targets.extend(truth[:length])
                    assert sorted(targets) == list(range(1, n))
                    assert batches == math.ceil(baseline / batch)


def test_two_short_edges_must_not_form_a_two_target_batch():
    # Seed 42 shuffles the two short edges together without the repair.
    sampler = TokenWindowSampler(1027, 512, 2, 42, window_shift=511, allow_extra_window=True)
    order = sampler.state_dict()["permutation"]
    targets = [int(sampler.next_batch(np.arange(1027))[-1].sum()) for _ in range(2)]
    assert targets == [513, 513]
    sampler.next_epoch()
    assert sampler.state_dict()["permutation"] == order
    # The original sampler state remains byte-for-byte compatible when disabled.
    ordinary = TokenWindowSampler(1027, 512, 2, 42)
    assert "allow_extra_window" not in ordinary.state_dict()
    assert ordinary.state_dict() == TokenWindowSampler(1027, 512, 2, 42, allow_extra_window=False).state_dict()


def test_progress_restore_when_the_number_of_rows_changes():
    data = np.arange(69)
    # Base 9 rows with four padding slots, then 10, then 9.
    plan = dict(context=8, epochs=3, batch=4, seed=192, allow_extra_window=True,
                epoch_window_shifts=[0, 7, 4])
    updates = tokens = 0
    for epoch in range(3):
        sampler = TokenWindowSampler.for_epoch(len(data), plan, epoch)
        assert sampler.n_windows == [9, 10, 9][epoch]
        while sampler.remaining:
            for _ in range(2):
                if sampler.remaining:
                    tokens += int(sampler.next_batch(data)[-1].sum())
            updates += 1
            state = sampler.state_dict()
            kwargs = dict(epoch=epoch, updates=updates, tokens=tokens,
                          attempts=updates + 1, accumulation=2)
            fresh = TokenWindowSampler.for_epoch(len(data), plan, epoch)
            baseline = fresh.state_dict()
            for patch in ({"allow_extra_window": False}, {"allow_extra_window": 1},
                          {"permutation": state["permutation"][:-1]}, {"window_shift": 1}):
                with pytest.raises(ValueError):
                    fresh.restore_progress({**state, **patch}, **kwargs)
                assert fresh.state_dict() == baseline
            with pytest.raises(ValueError):
                fresh.restore_progress(state, **dict(kwargs, tokens=tokens - 1))
            assert fresh.state_dict() == baseline
            fresh.restore_progress(state, **kwargs)
            assert fresh.state_dict() == state
            sampler = fresh
        assert tokens == (epoch + 1) * 68
        assert updates == (epoch + 1) * 2


def test_coverage_audit_and_integer_targets_agree(tmp_path):
    stream = np.array([5] * 10 + [3] + [7] * 16 + [3], dtype="<u2")
    path = tmp_path / "train.bin"
    path.write_bytes(stream.tobytes())
    h = hashlib.sha256(path.read_bytes()).hexdigest()
    shifts, history = [0, 7, 4], [1, 4, 8]
    with pytest.raises(ValueError):
        audit(path, h, 8, shifts, history)
    observed = audit(path, h, 8, shifts, history, batch=3, allow_extra_window=True)
    assert observed["windows_per_epoch"] == [4, 5, 4]
    assert observed["batches_per_epoch"] == 2
    assert observed["allow_extra_window"] is True
    for k in history:
        eligible = list(range(k, 10)) + list(range(11 + k, 27))
        visible = []
        for shift in shifts:
            sampler = TokenWindowSampler(len(stream), 8, 3, window_shift=shift,
                                         allow_extra_window=True)
            targets = set()
            while sampler.remaining:
                _, y, valid = sampler.next_batch(np.arange(len(stream)))
                for row, length in zip(y, valid):
                    targets.update(row[k - 1:length].tolist())
            visible.append(targets)
        metrics = observed["metrics"][str(k)]
        assert metrics["per_epoch_missed"] == [len(set(eligible) - v) for v in visible]
        assert metrics["trial_never"] == len(set(eligible) - set.union(*visible))
