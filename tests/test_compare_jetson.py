"""Parity metrics of the Jetson comparison on a tiny synthetic example (CPU only)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

from eo_triage.provenance import sha256_file

SCRIPTS = Path(__file__).resolve().parents[1] / "benchmarks" / "scripts"


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("compare_jetson", SCRIPTS / "compare_jetson.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


compare = _load()

REFERENCE = np.array(
    [
        [-0.2, -1.5, -2.0],  # argmax 0
        [-1.0, -0.3, -2.5],  # argmax 1
        [-0.9, -1.1, -0.4],  # argmax 2
        [-1.8, -0.6, -1.2],  # argmax 1
    ]
)


def test_identical_scores_have_no_flips_and_no_divergence() -> None:
    result = compare.compare_scores(REFERENCE, REFERENCE)
    assert result["decisions"] == 4
    assert result["top1_flips"] == 0 and result["top1_flip_rate"] == 0.0
    assert result["kl_mean"] == pytest.approx(0.0, abs=1e-12)
    assert result["kl_p99"] == pytest.approx(0.0, abs=1e-12)
    assert result["largest_centred_difference"] == pytest.approx(0.0, abs=1e-12)


def test_per_tile_constant_shift_changes_nothing() -> None:
    shift = np.array([[5.0], [-3.0], [0.0], [100.0]])
    result = compare.compare_scores(REFERENCE, REFERENCE + shift)
    assert result["top1_flips"] == 0
    assert result["kl_mean"] == pytest.approx(0.0, abs=1e-12)
    assert result["largest_centred_difference"] == pytest.approx(0.0, abs=1e-12)


def test_a_changed_top_option_is_a_flip() -> None:
    candidate = REFERENCE.copy()
    candidate[0] = [-2.0, -0.1, -2.5]  # argmax moves from 0 to 1
    result = compare.compare_scores(REFERENCE, candidate)
    assert result["top1_flips"] == 1
    assert result["top1_flip_rate"] == pytest.approx(0.25)
    assert result["kl_mean"] > 0.0
    assert result["largest_centred_difference"] > 0.0


def test_compare_refuses_val_eval_before_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        compare, "require_workstation", lambda: pytest.fail("reached workstation check")
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "compare_jetson.py",
            "--split",
            "val_eval",
            "--collection",
            str(tmp_path / "missing.json"),
            "--output",
            str(tmp_path / "parity.json"),
        ],
    )
    with pytest.raises(SystemExit, match=r"score_s3\.py --parity"):
        compare.main()


@pytest.fixture
def comparison(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    def archive(path: Path, ids: list[str]) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, sample_ids=ids, logits=REFERENCE[: len(ids)])
        return path

    lock = tmp_path / "lock.json"
    ids = list("abcd")
    lock.write_text(
        json.dumps({"splits": {"cal_fit": {"samples": [[i, 0, 0, "e", 0] for i in ids]}}})
    )
    lock_record = tmp_path / "collection.json"
    jetson = archive(tmp_path / "jetson.npz", ids)
    lock_record.write_text(
        json.dumps(
            {
                "split": "cal_fit",
                "platform": "synthetic",
                "git_commit": "synthetic",
                "power": {},
                "option_logprobs": {"path": str(jetson), "sha256": sha256_file(jetson)},
            }
        )
    )
    paths = {
        "vllm": archive(tmp_path / "s2" / "vllm_w4a16" / "cal_fit_logits.npz", ids),
        "adapted": archive(tmp_path / "s1" / "vlm" / "cal_fit_logits.npz", ids),
        "jetson": jetson,
        "collection": lock_record,
        "report": tmp_path / "parity.json",
    }
    monkeypatch.setattr(compare, "LOCK", lock)
    monkeypatch.setattr(compare, "require_workstation", lambda: None)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "compare_jetson.py",
            "--split",
            "cal_fit",
            "--collection",
            str(lock_record),
            "--build",
            str(tmp_path),
            "--output",
            str(paths["report"]),
        ],
    )
    return paths


def _overwrite_jetson(paths: dict[str, Path], ids: str) -> None:
    np.savez(paths["jetson"], sample_ids=list(ids), logits=REFERENCE[: len(ids)])
    record = json.loads(paths["collection"].read_text())
    record["option_logprobs"]["sha256"] = sha256_file(paths["jetson"])
    paths["collection"].write_text(json.dumps(record))


@pytest.mark.parametrize("ids", ["ab", "abcd"])
def test_smoke_requires_exact_row_count(comparison: dict[str, Path], ids: str) -> None:
    _overwrite_jetson(comparison, ids)
    sys.argv.extend(["--limit", "3"])
    with pytest.raises(ValueError, match="expected exactly 3 Jetson rows"):
        compare.main()


def test_smoke_accepts_requested_count_other_than_twenty(comparison: dict[str, Path]) -> None:
    _overwrite_jetson(comparison, "abc")
    sys.argv.extend(["--limit", "3"])
    compare.main()
    result = json.loads(comparison["report"].read_text())
    assert result["decisions"] == 3 and result["passed"]


@pytest.mark.parametrize("ids", ["abc", "abdc"])
def test_full_cal_fit_checks_locked_jetson_ids(comparison: dict[str, Path], ids: str) -> None:
    _overwrite_jetson(comparison, ids)
    with pytest.raises(ValueError, match="locked cal_fit order and count"):
        compare.main()


@pytest.mark.parametrize("reference", ["vllm", "adapted"])
def test_full_cal_fit_rejects_reference_with_extra_id(
    comparison: dict[str, Path], reference: str
) -> None:
    np.savez(comparison[reference], sample_ids=list("abcde"), logits=np.zeros((5, 3)))
    with pytest.raises(ValueError, match="sample IDs do not match the Jetson scores"):
        compare.main()


def test_full_cal_fit_accepts_locked_ids_and_matching_references(
    comparison: dict[str, Path],
) -> None:
    compare.main()
    result = json.loads(comparison["report"].read_text())
    assert result["decisions"] == 4 and result["passed"]
    assert result["checks"]["cal_fit_top1_flip_rate_vs_vllm_w4a16_le_5_percent"]
