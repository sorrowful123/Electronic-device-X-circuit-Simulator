"""Generate strictly increasing 1D coordinates. Keep every supplied interface."""
from math import floor, isfinite, log, log1p, ulp
from numbers import Integral

import numpy as np


def _positive_int(n):
    return isinstance(n, Integral) and not isinstance(n, bool) and n > 0


def _budget(n, limit):
    if not _positive_int(limit) or n > limit:
        raise ValueError(f"候選網格需要 {n} 段，超過上限 {limit}。請提高上限或調整細分條件。")


def _checked(x):
    if not np.isfinite(x).all() or not np.all(x[1:] > x[:-1]):
        raise ValueError("座標精度不足或間距無效。請減少段數或調整公比。")
    return x


def graded(a, b, *, count=None, ratio=1., h1=None, h2=None, limit=16384):
    """Geometric steps from left to right, normalized to the exact interval.

    For target end steps, L-h1 = r*(L-h2). Retain that ratio after
    rounding the estimated count, then report the actual steps to the caller.
    """
    width = float(b) - float(a)
    if not isfinite(width) or width <= 0:
        raise ValueError("區間寬度必須為有限正數。")
    if count is not None:
        if not _positive_int(count) or h1 is not None or h2 is not None:
            raise ValueError("請指定正整數 N.SPACES，或改用 H1、H2。")
        if not isfinite(ratio) or ratio <= 0:
            raise ValueError("RATIO 必須為有限正數。")
        step = log(ratio)
    else:
        if h1 is None or ratio != 1:
            raise ValueError("首尾間距模式需要 H1，不能另指定公比。")
        h2 = h1 if h2 is None else h2
        # Subtracting two scaled endpoints can round an exact one-step width down.
        if h1 == h2 and width < h1 <= width + ulp(a) + ulp(b):
            h1 = h2 = width
        if not (0 < h1 <= width and 0 < h2 <= width):
            raise ValueError("H1、H2 必須為正且不大於區寬。")
        if h1 == h2:
            step, estimate = 0., width / h1
        else:
            if max(h1, h2) >= width:
                raise ValueError("不同的首尾間距都必須小於區寬。")
            small, large = sorted((h1, h2))
            step = log1p((large-small) / (width-large))
            if not step or not isfinite(step):
                raise ValueError("首尾間距超出可表示的精度。")
            estimate = 1 + log1p((large-small) / small) / step
            if h1 > h2:
                step = -step
        if not isfinite(estimate):
            raise ValueError("首尾間距過小，段數超出上限。")
        count = max(1, floor(estimate + .5))
    _budget(count, limit)
    if step == 0. or count == 1:
        return _checked(np.linspace(a, b, count+1))
    # Shift before exponentiation so even a large positive ratio cannot overflow.
    # Accumulate from the short end to avoid losing the last small increments.
    powers = np.arange(count) * abs(step)
    weights = np.exp(powers - powers.max())
    sums = weights.cumsum()
    offsets = width*(sums[:-1] / sums[-1])
    x = np.r_[a, a+offsets if step > 0 else b-offsets[::-1], b]
    return _checked(x)


def allocate(widths, target, minimum, power):
    """Apportion the target with a per-interval floor and stable largest remainders."""
    w = np.asarray(widths, dtype=float)
    if (w.ndim != 1 or not w.size or not np.isfinite(w).all() or np.any(w <= 0)
            or not _positive_int(target) or not _positive_int(minimum) or not 0 <= power <= 1):
        raise ValueError("區寬與段數須為正，密度指數須在 0 到 1 之間。")
    if len(w)*minimum > target:
        raise ValueError(f"每區至少 {minimum} 段，共需 {len(w)*minimum} 段。請提高目標段數。")
    weights = (w/w.max())**(1-power)
    remaining = np.arange(len(w))
    n = np.full(len(w), minimum)
    free = target
    while remaining.size:
        active = weights[remaining]
        quota = free * active / active.sum()
        below = quota < minimum
        if not below.any():
            counts = np.floor(quota).astype(int)
            order = np.argsort(counts-quota, kind="stable")
            counts[order[:free-counts.sum()]] += 1
            n[remaining] = counts
            break
        free -= minimum * int(below.sum())
        remaining = remaining[~below]
    return n


def refine(x, parts, limit):
    """Split each edge into the given number of parts, retaining endpoint bits."""
    x = np.asarray(x, dtype=float)
    parts = np.asarray(parts)
    if (parts.shape != (len(x)-1,) or not np.issubdtype(parts.dtype, np.integer)
            or np.any(parts < 1)):
        raise ValueError("每段須指定正整數細分數。")
    _budget(sum(map(int, parts)), limit)
    offsets = np.r_[0, np.cumsum(parts, dtype=int)]
    result = np.empty(offsets[-1]+1)
    result[offsets] = x
    for i in np.flatnonzero(parts > 1):
        result[offsets[i]+1:offsets[i+1]] = np.linspace(x[i], x[i+1], parts[i]+1)[1:-1]
    return _checked(result)


def smooth(x, growth, limit):
    """Split long neighbours only. Budget exhaustion does not prove infeasibility."""
    if not isfinite(growth) or growth <= 1:
        raise ValueError("相鄰倍率上限必須大於 1。")
    x = np.asarray(x, dtype=float)
    for _ in range(64):
        h = np.diff(x)
        cap = np.minimum(np.r_[np.inf, h[:-1]], np.r_[h[1:], np.inf])
        with np.errstate(over="ignore"):
            required = h / cap / growth
        if np.max(required) <= 1+1e-12:
            return x
        if not np.isfinite(required).all():
            raise ValueError(f"相鄰倍率需要的細分超過上限 {limit} 段。請放寬倍率或提高上限。")
        parts = np.maximum(1, np.ceil(required-1e-12))
        # Count before casting to machine integers, even for extreme adjacent sizes.
        needed = sum(map(int, parts))
        if needed > limit:
            raise ValueError(f"相鄰倍率調整的候選網格需要 {needed} 段，超過上限 {limit} 段。"
                             "請放寬倍率或提高上限。")
        x = refine(x, parts.astype(int), limit)
    raise ValueError("相鄰倍率調整已達 64 輪，尚未找到符合的配置。請放寬倍率。")
