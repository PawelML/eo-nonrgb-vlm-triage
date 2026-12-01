"""Percentile bootstrap confidence intervals over sample indices.

With `clusters` (one label per sample, e.g. the flood event), whole clusters are resampled with
replacement and their samples concatenated: the cluster (block) bootstrap, which does not assume
that tiles of the same event are independent.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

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
    clusters: Sequence[str] | None = None,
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

    members: list[npt.NDArray[np.int64]] = []
    if clusters is not None:
        if len(clusters) != n:
            raise ValueError("clusters must give one label per sample")
        by_label: dict[str, list[int]] = {}
        for i, label in enumerate(clusters):
            by_label.setdefault(str(label), []).append(i)
        members = [np.asarray(by_label[k], dtype=np.int64) for k in sorted(by_label)]

    point = float(statistic(np.arange(n, dtype=np.int64)))
    rng = np.random.default_rng(seed)
    values: list[float] = []
    skipped = 0
    for _ in range(resamples):
        if members:
            picks = rng.integers(0, len(members), size=len(members))
            idx = np.concatenate([members[k] for k in picks])
        else:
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
    clusters: Sequence[str] | None = None,
) -> tuple[float, float, float]:
    """Return ``(point, low, high)`` for ``stat_a - stat_b`` under the same index resamples.

    A resample is skipped when either statistic raises ``ValueError``.
    """

    def delta(idx: npt.NDArray[np.int64]) -> float:
        return stat_a(idx) - stat_b(idx)

    return bootstrap_ci(delta, n, resamples=resamples, seed=seed, level=level, clusters=clusters)
