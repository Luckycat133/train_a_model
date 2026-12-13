"""可精确恢复的整遍token窗口采样器（NumPy，CPU纯逻辑，不训练）。

API:
    TokenWindowSampler(n_tokens, context, batch, seed=1729, *, window_shift=0, allow_extra_window=False)
    next_batch(data: np.ndarray) -> (x, y, valid_tokens)

设计:
- 默认 n_windows = ceil((n_tokens - 1) / context)。默认窗口 i 起点 start = i * context，
  x = data[start:start+context]（尾部补 0），
  y = data[start+1:start+context+1]（与 x 一次 shift，尾部补 -100）。
- 每个预测目标位置 1..n_tokens-1 在整遍恰好消费一次，无放回。
- 可选 window_shift 将尾窗空位的一部分移至首窗，所有内部切口等量左移。
  首尾不相接，短窗仅在右侧补齐。默认保持原窗口数与洗牌顺序。
- 显式允许额外一行时，原有末批必须容得下这行。批数与目标总量不变，
  每遍实际行数、打乱后的顺序和每次更新的有效目标数可能改变。
- 耗尽后 next_batch 抛 StopIteration，不静默重复、不掉尾。
- state_dict() / load_state_dict() 全为 plain Python 对象（np array 转 list），
  load 失败原子拒绝，不部分修改实例；恢复后继续得到完全一样的余下 batches。
- next_epoch() 仅在耗尽后可调用，以固定 seed 显式重置并重建相同顺序。
- 原始 data 不拷全表，仅按 batch 切片；可接 np.memmap。
"""

from __future__ import annotations

import random
from typing import Any, Dict, Tuple

import numpy as np


def window_slack(n_tokens: int, context: int) -> int:
    """Number of movable unused slots across two distinct edge windows."""
    if type(n_tokens) is not int or n_tokens < 2 or type(context) is not int or context < 1:
        raise ValueError("n_tokens must be >= 2 and context must be positive")
    return (1 - n_tokens) % context if n_tokens - 1 > context else 0


def _shift_limit(n_tokens: int, context: int, batch: int | None, allow_extra_window: bool) -> int:
    slack = window_slack(n_tokens, context)
    if type(allow_extra_window) is not bool:
        raise ValueError("allow_extra_window must be a boolean")
    if (allow_extra_window or batch is not None) and (type(batch) is not int or batch < 1):
        raise ValueError("a positive integer batch is required")
    rows = (n_tokens - 2) // context + 1
    if allow_extra_window and rows >= 2 and rows % batch:
        return context - 1
    return slack


def validate_window_shifts(n_tokens: int, context: int, epochs: int, shifts: list, *,
                           batch: int | None = None, allow_extra_window: bool = False) -> None:
    """Require an explicit plan without more batches, wrapping or overlap."""
    slack = _shift_limit(n_tokens, context, batch, allow_extra_window)
    if (type(epochs) is not int or epochs < 1 or not isinstance(shifts, list)
            or len(shifts) != epochs
            or any(type(x) is not int or not 0 <= x <= slack for x in shifts)):
        raise ValueError(f"epoch_window_shifts must give one integer in [0, {slack}] per epoch")


class TokenWindowSampler:
    def __init__(self, n_tokens: int, context: int, batch: int, seed: int = 1729,
                 *, window_shift: int = 0, allow_extra_window: bool = False) -> None:
        if not isinstance(n_tokens, int) or isinstance(n_tokens, bool) or n_tokens < 2:
            raise ValueError("n_tokens must be an int >= 2")
        if not isinstance(context, int) or isinstance(context, bool) or context < 1:
            raise ValueError("context must be an int >= 1")
        if not isinstance(batch, int) or isinstance(batch, bool) or batch < 1:
            raise ValueError("batch must be an int >= 1")
        if not isinstance(seed, int) or isinstance(seed, bool):
            raise ValueError("seed must be an int")

        self.n_tokens = int(n_tokens)
        self.context = int(context)
        self.batch = int(batch)
        self.seed = int(seed)
        limit = _shift_limit(n_tokens, context, self.batch, allow_extra_window)
        if type(window_shift) is not int or not 0 <= window_shift <= limit:
            raise ValueError("window_shift outside movable edge padding")
        self.window_shift = window_shift
        self.allow_extra_window = allow_extra_window
        self.n_windows = (self.n_tokens - 2 + self.window_shift) // self.context + 1
        self._reset_order()

    def _reset_order(self) -> None:
        self._cursor = 0
        self._rng = random.Random(self.seed)
        order = list(range(self.n_windows))
        self._rng.shuffle(order)
        if self.window_shift > window_slack(self.n_tokens, self.context):
            # With an extra row both short edges together can contain only two
            # targets. Never let them constitute an entire batch on their own.
            first = order.index(0) // self.batch * self.batch
            stop = min(first + self.batch, self.n_windows)
            if stop - first == 2 and self.n_windows - 1 in order[first:stop]:
                other = stop % self.n_windows
                order[first], order[other] = order[other], order[first]
        self._permutation = order

    @classmethod
    def for_epoch(cls, n_tokens: int, plan: Dict[str, Any], epoch: int) -> TokenWindowSampler:
        """Derive both shuffle and cut positions from the same stage plan."""
        if (not isinstance(plan, dict) or type(plan.get("epochs")) is not int
                or type(plan.get("seed")) is not int or type(epoch) is not int
                or not 0 <= epoch < plan["epochs"]):
            raise ValueError("invalid sampler epoch")
        extra = plan.get("allow_extra_window", False)
        if type(extra) is not bool or (extra and "epoch_window_shifts" not in plan):
            raise ValueError("allow_extra_window requires a boolean and an explicit shift plan")
        shift = 0
        if "epoch_window_shifts" in plan:
            shifts = plan["epoch_window_shifts"]
            validate_window_shifts(n_tokens, plan["context"], plan["epochs"], shifts,
                                   batch=plan["batch"], allow_extra_window=extra)
            shift = shifts[epoch]
        return cls(n_tokens, plan["context"], plan["batch"], plan["seed"] + epoch,
                   window_shift=shift, allow_extra_window=extra)

    @property
    def remaining(self) -> int:
        return self.n_windows - self._cursor

    def state_dict(self) -> Dict[str, Any]:
        """全部为 plain Python 对象，可 weights_only 安全序列化。"""
        return {
            **({"window_shift": self.window_shift} if self.window_shift else {}),
            **({"allow_extra_window": True} if self.allow_extra_window else {}),
            "n_tokens": self.n_tokens,
            "context": self.context,
            "batch": self.batch,
            "seed": self.seed,
            "permutation": [int(v) for v in self._permutation],
            "cursor": int(self._cursor),
            "rng_state": self._rng.getstate(),
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        """严格校验配置、完整排列与游标；失败不部分修改实例。"""
        if not isinstance(state, dict):
            raise ValueError("state_dict must be a dict")
        required = ("n_tokens", "context", "batch", "seed", "permutation", "cursor", "rng_state")
        missing = [k for k in required if k not in state]
        if missing:
            raise ValueError(f"state_dict missing keys: {missing}")

        n_tokens = state["n_tokens"]
        context = state["context"]
        batch = state["batch"]
        seed = state["seed"]
        shift = state.get("window_shift", 0)
        permutation = state["permutation"]
        cursor = state["cursor"]
        rng_state = state["rng_state"]

        def _is_int(v: Any) -> bool:
            return isinstance(v, int) and not isinstance(v, bool)

        if not all(_is_int(v) for v in (n_tokens, context, batch, seed, shift)):
            raise ValueError("config fields must be ints")
        if (state.get("allow_extra_window", False) is not self.allow_extra_window
                or n_tokens != self.n_tokens or context != self.context
                or batch != self.batch or seed != self.seed or shift != self.window_shift):
            raise ValueError("state_dict config does not match sampler config")

        n_windows = self.n_windows
        if not isinstance(permutation, list) or len(permutation) != n_windows:
            raise ValueError("permutation must be a list of length n_windows")
        if not all(_is_int(v) for v in permutation):
            raise ValueError("permutation entries must be ints")
        if sorted(permutation) != list(range(n_windows)):
            raise ValueError("permutation must be a complete permutation of 0..n_windows-1")

        if not _is_int(cursor) or not (0 <= cursor <= n_windows):
            raise ValueError("cursor must be an int in [0, n_windows]")

        # 在临时 RNG 上先验证 rng_state 可恢复，避免部分修改实例
        probe = random.Random()
        probe.setstate(rng_state)

        # 全部校验通过后再赋值（原子）
        self._permutation = [int(v) for v in permutation]
        self._cursor = int(cursor)
        self._rng.setstate(rng_state)

    def restore_progress(self, state: Dict[str, Any], *, epoch: int, updates: int,
                         attempts: int, tokens: int, accumulation: int) -> None:
        """Require the planned order and successful update boundary before loading.

        An epoch-end checkpoint belongs to the exhausted epoch. A retried
        optimizer attempt never consumes another window.
        """
        if (not isinstance(state, dict)
                or any(type(n) is not int or n < 0 for n in
                       (epoch, updates, attempts, tokens, accumulation))
                or attempts < updates or (not updates and attempts) or not accumulation):
            raise ValueError("invalid sampler progress counters")
        stride = self.batch * accumulation
        steps = (self.n_windows + stride - 1) // stride
        within = updates - epoch * steps
        if not 0 <= within <= steps or (epoch > 0 and within == 0):
            raise ValueError("restored epoch and updates disagree")
        cursor = min(within * stride, self.n_windows)
        if (state.get("cursor") != cursor or state.get("permutation") != self._permutation
                or state.get("rng_state") != self._rng.getstate()):
            raise ValueError("restored sampler cursor, seed or order mismatch")
        # Only the first and last physical windows can be shorter than context.
        missing = self.n_windows * self.context - (self.n_tokens - 1)
        expected = epoch * (self.n_tokens - 1) + cursor * self.context
        if self._permutation.index(0) < cursor:
            expected -= self.window_shift
        if self._permutation.index(self.n_windows - 1) < cursor:
            expected -= missing - self.window_shift
        if tokens != expected:
            raise ValueError("restored target count disagrees with sampler coverage")
        self.load_state_dict(state)

    def next_batch(self, data: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if not isinstance(data, np.ndarray):
            raise TypeError("data must be a numpy ndarray (np.memmap accepted)")
        if data.ndim != 1 or not np.issubdtype(data.dtype, np.integer):
            raise ValueError("data must be a one-dimensional integer token array")
        if len(data) != self.n_tokens:
            raise ValueError(f"data length {len(data)} != n_tokens {self.n_tokens}")
        if self._cursor >= self.n_windows:
            raise StopIteration("all token windows exhausted; call next_epoch() to start a new epoch")

        b = min(self.batch, self.n_windows - self._cursor)
        window_ids = self._permutation[self._cursor:self._cursor + b]
        self._cursor += b

        x = np.zeros((b, self.context), dtype=np.int64)
        y = np.full((b, self.context), -100, dtype=np.int64)
        valid = np.zeros(b, dtype=np.int64)

        for j, w in enumerate(window_ids):
            start = max(0, int(w) * self.context - self.window_shift)
            width = self.context - self.window_shift if w == 0 else self.context
            x_len = min(width, self.n_tokens - start)
            if x_len > 0:
                x[j, :x_len] = data[start:start + x_len]
            y_len = min(width, self.n_tokens - 1 - start)
            if y_len > 0:
                y[j, :y_len] = data[start + 1:start + 1 + y_len]
            valid[j] = y_len

        return x, y, valid

    def next_epoch(self) -> None:
        """仅在耗尽后可调用；固定 seed 重建相同顺序。"""
        if self._cursor < self.n_windows:
            raise RuntimeError("next_epoch() may only be called after the sampler is exhausted")
        self._reset_order()
