"""回归测试：src/corpus/sampling.TokenWindowSampler（可精确恢复的整遍token窗口采样器）。

覆盖：完整覆盖/无重复、末尾masked、末批不足batch不补伪样本、耗尽StopIteration、
跨epoch限制、随机性与稳定种子、状态中途恢复完全一致、非法状态原子拒绝、
非法构造参数、非法data长度、np.memmap。
"""

import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.corpus.sampling import TokenWindowSampler  # noqa: E402


class TokenWindowSamplerTests(unittest.TestCase):
    def setUp(self):
        self.n_tokens = 17
        self.context = 5
        self.batch = 3
        self.seed = 1729

    def _collect_full_epoch(self, s, data):
        batches = []
        seen = []
        while True:
            try:
                x, y, valid = s.next_batch(data)
            except StopIteration:
                break
            batches.append((x.copy(), y.copy(), valid.copy()))
            for j in range(x.shape[0]):
                v = int(valid[j])
                seen.extend(int(y[j, k]) for k in range(v))
        return batches, seen

    def test_constructor_rejects_invalid(self):
        with self.assertRaises(ValueError):
            TokenWindowSampler(1, 5, 3)          # n_tokens < 2
        with self.assertRaises(ValueError):
            TokenWindowSampler(10, 0, 3)         # context < 1
        with self.assertRaises(ValueError):
            TokenWindowSampler(10, 5, 0)         # batch < 1

    def test_shapes_and_dtype(self):
        s = TokenWindowSampler(self.n_tokens, self.context, self.batch, seed=self.seed)
        data = np.arange(self.n_tokens, dtype=np.int64)
        x, y, valid = s.next_batch(data)
        self.assertEqual(x.shape, (self.batch, self.context))
        self.assertEqual(y.shape, (self.batch, self.context))
        self.assertEqual(valid.shape, (self.batch,))
        self.assertEqual(x.dtype, np.int64)
        self.assertEqual(y.dtype, np.int64)
        self.assertEqual(valid.dtype, np.int64)

    def test_full_coverage_no_repeat(self):
        s = TokenWindowSampler(self.n_tokens, self.context, self.batch, seed=self.seed)
        data = np.arange(self.n_tokens, dtype=np.int64)
        batches, seen = self._collect_full_epoch(s, data)
        # n_windows = ceil(16/5) = 4，batch=3 -> 两批（3 + 1）
        n_windows = (self.n_tokens - 1 + self.context - 1) // self.context
        self.assertEqual(len(batches), -(-n_windows // self.batch))
        # 每个目标位置 1..n_tokens-1 恰好出现一次，无重复、不掉尾
        self.assertEqual(sorted(seen), list(range(1, self.n_tokens)))
        self.assertEqual(len(seen), len(set(seen)))

    def test_last_batch_partial_no_pseudo_samples(self):
        s = TokenWindowSampler(self.n_tokens, self.context, self.batch, seed=self.seed)
        data = np.arange(self.n_tokens, dtype=np.int64)
        x, _, _ = s.next_batch(data)
        self.assertEqual(x.shape[0], self.batch)
        x2, _, _ = s.next_batch(data)
        self.assertEqual(x2.shape[0], s.n_windows - self.batch)  # 1
        self.assertLess(x2.shape[0], self.batch)  # 不补伪样本

    def test_tail_masked(self):
        # n_tokens=10, context=4 -> n_windows=3，窗口start=8的x尾部补0、y尾部补-100
        s = TokenWindowSampler(10, 4, 2, seed=self.seed)
        data = np.arange(10, dtype=np.int64)
        found = False
        while True:
            try:
                x, y, valid = s.next_batch(data)
            except StopIteration:
                break
            for j in range(x.shape[0]):
                if int(x[j, 0]) == 8 and int(x[j, 1]) == 9:
                    self.assertEqual(int(valid[j]), 1)
                    self.assertEqual(int(y[j, 0]), 9)
                    self.assertTrue(np.all(y[j, 1:] == -100))
                    self.assertTrue(np.all(x[j, 2:] == 0))
                    found = True
        self.assertTrue(found)

    def test_exhaustion_raises_stopiteration(self):
        s = TokenWindowSampler(self.n_tokens, self.context, self.batch, seed=self.seed)
        data = np.arange(self.n_tokens, dtype=np.int64)
        self._collect_full_epoch(s, data)
        with self.assertRaises(StopIteration):
            s.next_batch(data)

    def test_next_epoch_only_after_exhaustion(self):
        s = TokenWindowSampler(self.n_tokens, self.context, self.batch, seed=self.seed)
        data = np.arange(self.n_tokens, dtype=np.int64)
        s.next_batch(data)  # 尚未耗尽
        with self.assertRaises(RuntimeError):
            s.next_epoch()
        # 耗尽后可显式重置，固定seed重建相同顺序
        self._collect_full_epoch(s, data)
        s.next_epoch()
        batches2, _ = self._collect_full_epoch(s, data)
        batches1, _ = self._collect_full_epoch(
            TokenWindowSampler(self.n_tokens, self.context, self.batch, seed=self.seed), data
        )
        self.assertEqual(len(batches2), len(batches1))
        for (x1, y1, v1), (x2, y2, v2) in zip(batches1, batches2):
            self.assertTrue(np.array_equal(x1, x2))
            self.assertTrue(np.array_equal(y1, y2))
            self.assertTrue(np.array_equal(v1, v2))

    def test_different_seed_different_order(self):
        s1 = TokenWindowSampler(self.n_tokens, self.context, self.batch, seed=1729)
        s2 = TokenWindowSampler(self.n_tokens, self.context, self.batch, seed=999)
        self.assertNotEqual(s1.state_dict()["permutation"], s2.state_dict()["permutation"])

    def test_state_dict_plain_python_objects(self):
        s = TokenWindowSampler(self.n_tokens, self.context, self.batch, seed=self.seed)
        state = s.state_dict()
        self.assertEqual(set(state.keys()), {"n_tokens", "context", "batch", "seed",
                                             "permutation", "cursor", "rng_state"})
        self.assertIsInstance(state["permutation"], list)
        self.assertTrue(all(isinstance(v, int) for v in state["permutation"]))
        self.assertIsInstance(state["cursor"], int)
        self.assertIsInstance(state["rng_state"], tuple)

    def test_state_dict_roundtrip_midstream(self):
        data = np.arange(self.n_tokens, dtype=np.int64)
        s = TokenWindowSampler(self.n_tokens, self.context, self.batch, seed=self.seed)
        # 跑两个 batch
        for _ in range(2):
            s.next_batch(data)
        state = s.state_dict()

        s2 = TokenWindowSampler(self.n_tokens, self.context, self.batch, seed=self.seed)
        s2.load_state_dict(state)
        got_continuation = []
        while True:
            try:
                got_continuation.append(s2.next_batch(data))
            except StopIteration:
                break

        got_rest = []
        while True:
            try:
                got_rest.append(s.next_batch(data))
            except StopIteration:
                break

        self.assertEqual(len(got_continuation), len(got_rest))
        for (x1, y1, v1), (x2, y2, v2) in zip(got_continuation, got_rest):
            self.assertTrue(np.array_equal(x1, x2))
            self.assertTrue(np.array_equal(y1, y2))
            self.assertTrue(np.array_equal(v1, v2))

    def test_load_state_invalid_atomic(self):
        s = TokenWindowSampler(self.n_tokens, self.context, self.batch, seed=self.seed)
        data = np.arange(self.n_tokens, dtype=np.int64)
        s.next_batch(data)
        cursor_before = s._cursor
        perm_before = list(s._permutation)

        state = s.state_dict()
        bad_states = []
        b1 = dict(state); b1["cursor"] = 999                      # cursor 超范围
        bad_states.append(b1)
        b2 = dict(state); b2["permutation"] = [0, 1, 2, 2]       # 非完整排列
        bad_states.append(b2)
        b3 = dict(state); b3["n_tokens"] = 999                   # config 不匹配
        bad_states.append(b3)
        b4 = dict(state); b4["rng_state"] = ("not", "valid")     # 非法 rng 状态
        bad_states.append(b4)

        for bad in bad_states:
            with self.assertRaises((ValueError, TypeError)):
                s.load_state_dict(bad)
            # 失败不部分修改实例
            self.assertEqual(s._cursor, cursor_before)
            self.assertEqual(list(s._permutation), perm_before)

    def test_invalid_data_length(self):
        s = TokenWindowSampler(self.n_tokens, self.context, self.batch, seed=self.seed)
        with self.assertRaises(ValueError):
            s.next_batch(np.arange(self.n_tokens + 1, dtype=np.int64))

    def test_memmap(self):
        n_tokens = 21
        context = 6
        batch = 4
        s = TokenWindowSampler(n_tokens, context, batch, seed=self.seed)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "tokens.memmap")
            mm = np.memmap(path, dtype="int64", mode="w+", shape=(n_tokens,))
            mm[:] = np.arange(n_tokens, dtype=np.int64)
            mm.flush()
            mm = np.memmap(path, dtype="int64", mode="r", shape=(n_tokens,))
            batches, seen = self._collect_full_epoch(s, mm)
            self.assertEqual(sorted(seen), list(range(1, n_tokens)))
            self.assertEqual(len(seen), len(set(seen)))
            x, y, valid = batches[0]
            self.assertEqual(x.dtype, np.int64)
            self.assertEqual(y.dtype, np.int64)

    def test_no_silent_repeat_after_exhaustion(self):
        s = TokenWindowSampler(self.n_tokens, self.context, self.batch, seed=self.seed)
        data = np.arange(self.n_tokens, dtype=np.int64)
        self._collect_full_epoch(s, data)
        with self.assertRaises(StopIteration):
            s.next_batch(data)  # 不静默重复
        s.next_epoch()
        batches, seen = self._collect_full_epoch(s, data)
        self.assertEqual(sorted(seen), list(range(1, self.n_tokens)))


if __name__ == "__main__":
    unittest.main()


def test_invalid_array_does_not_consume_sampler():
    from src.corpus.sampling import TokenWindowSampler
    import numpy as np
    import pytest
    sampler=TokenWindowSampler(6,2,2)
    before=sampler.state_dict()
    for data in (np.zeros((6,2),dtype=np.int64),np.arange(6,dtype=float)):
        with pytest.raises(ValueError):sampler.next_batch(data)
        assert sampler.state_dict()==before
