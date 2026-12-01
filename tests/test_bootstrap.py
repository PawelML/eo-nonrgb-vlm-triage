from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pytest

from eo_triage.eval.bootstrap import bootstrap_ci, paired_bootstrap_delta


def _values() -> npt.NDArray[np.float64]:
    return np.random.default_rng(0).normal(loc=1.0, scale=2.0, size=50)


def test_ci_contains_point_estimate_for_mean() -> None:
    values = _values()

    def mean_stat(idx: npt.NDArray[np.int64]) -> float:
        return float(values[idx].mean())

    point, low, high = bootstrap_ci(mean_stat, values.size)
    assert point == pytest.approx(float(values.mean()))
    assert low <= point <= high
    assert low < high


def test_ci_is_deterministic_for_fixed_seed() -> None:
    values = _values()

    def mean_stat(idx: npt.NDArray[np.int64]) -> float:
        return float(values[idx].mean())

    first = bootstrap_ci(mean_stat, values.size, seed=7)
    second = bootstrap_ci(mean_stat, values.size, seed=7)
    assert first == second


def test_paired_delta_of_identical_statistics_is_exactly_zero() -> None:
    values = _values()

    def mean_stat(idx: npt.NDArray[np.int64]) -> float:
        return float(values[idx].mean())

    assert paired_bootstrap_delta(mean_stat, mean_stat, values.size) == (0.0, 0.0, 0.0)


def test_paired_delta_of_constant_offset() -> None:
    values = _values()

    def stat_a(idx: npt.NDArray[np.int64]) -> float:
        return float(values[idx].mean())

    def stat_b(idx: npt.NDArray[np.int64]) -> float:
        return float(values[idx].mean()) + 1.0

    point, low, high = paired_bootstrap_delta(stat_a, stat_b, values.size)
    assert point == pytest.approx(-1.0)
    assert low == pytest.approx(-1.0)
    assert high == pytest.approx(-1.0)


def test_too_many_degenerate_resamples_raise() -> None:
    n = 10
    identity = np.arange(n, dtype=np.int64)

    def degenerate_unless_identity(idx: npt.NDArray[np.int64]) -> float:
        if not np.array_equal(idx, identity):
            raise ValueError("no positives in resample")
        return 0.0

    with pytest.raises(RuntimeError):
        bootstrap_ci(degenerate_unless_identity, n, resamples=200)


def test_few_degenerate_resamples_are_skipped() -> None:
    values = _values()

    identity = np.arange(values.size, dtype=np.int64)

    def stat(idx: npt.NDArray[np.int64]) -> float:
        # About 1% of resamples start with index 0 and are treated as degenerate.
        if idx[0] == 0 and not np.array_equal(idx, identity):
            raise ValueError("degenerate")
        return float(values[idx].mean())

    point, low, high = bootstrap_ci(stat, values.size, resamples=1000)
    assert np.isfinite([point, low, high]).all()
    assert low <= high


def test_cluster_bootstrap_is_wider_for_correlated_clusters() -> None:
    # 10 clusters of 50 identical values each: tile-level resampling sees 500 "independent"
    # samples, the cluster bootstrap sees only 10.
    values = np.repeat(np.arange(10, dtype=np.float64), 50)
    clusters = [f"e{i}" for i in np.repeat(np.arange(10), 50)]

    def mean(idx: np.ndarray) -> float:
        return float(values[idx].mean())

    _, lo_t, hi_t = bootstrap_ci(mean, len(values), resamples=500, seed=0)
    point, lo_c, hi_c = bootstrap_ci(mean, len(values), resamples=500, seed=0, clusters=clusters)
    assert point == 4.5
    assert (hi_c - lo_c) > 2.5 * (hi_t - lo_t)


def test_cluster_bootstrap_rejects_bad_labels() -> None:
    with pytest.raises(ValueError):
        bootstrap_ci(lambda idx: 0.0, 3, clusters=["a", "b"])
