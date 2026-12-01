"""Percentile bootstrap confidence intervals over sample indices."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import numpy.typing as npt

_MAX_SKIPPED_FRACTION = 0.05

IndexStatistic = Callable[[npt.NDArray[np.int64]], float]


def bootstrap_ci(
    statistic: IndexStatistic,
    n: int,
    *,
    resamples: int = 1000,
    seed: int = 0,
    level: float = 0.95,
) -> tuple[float, float, float]:
    """Return ``(point, low, high)`` for ``statistic`` over ``n`` samples.

    ``statistic`` receives an index array of length ``n``. The point estimate uses ``arange(n)``.
    Each resample draws ``n`` indices with replacement from ``default_rng(seed)``. A resample
    whose statistic raises ``ValueError`` (for example, no hazard tiles) is skipped. If more than
    5% of resamples are skipped, ``RuntimeError`` is raised.
    """
    if n < 1:
        raise ValueError("n must be >= 1")
    if resamples < 1:
        raise ValueError("resamples must be >= 1")
    if not (0.0 < level < 1.0):
        raise ValueError("level must lie in (0, 1)")

    point = float(statistic(np.arange(n, dtype=np.int64)))
    rng = np.random.default_rng(seed)
    values: list[float] = []
    skipped = 0
    for _ in range(resamples):
        idx = rng.integers(0, n, size=n, dtype=np.int64)
        try:
            values.append(float(statistic(idx)))
        except ValueError:
            skipped += 1
    if skipped > _MAX_SKIPPED_FRACTION * resamples:
        raise RuntimeError(
            f"{skipped} of {resamples} bootstrap resamples were degenerate "
            f"(limit {_MAX_SKIPPED_FRACTION:.0%})"
        )

    alpha = (1.0 - level) / 2.0
    low, high = np.percentile(
        np.asarray(values, dtype=np.float64), [100.0 * alpha, 100.0 * (1.0 - alpha)]
    )
    return point, float(low), float(high)


def paired_bootstrap_delta(
    stat_a: IndexStatistic,
    stat_b: IndexStatistic,
    n: int,
    *,
    resamples: int = 1000,
    seed: int = 0,
    level: float = 0.95,
) -> tuple[float, float, float]:
    """Return ``(point, low, high)`` for ``stat_a - stat_b`` under the same index resamples.

    A resample is skipped when either statistic raises ``ValueError``.
    """

    def delta(idx: npt.NDArray[np.int64]) -> float:
        return stat_a(idx) - stat_b(idx)

    return bootstrap_ci(delta, n, resamples=resamples, seed=seed, level=level)
