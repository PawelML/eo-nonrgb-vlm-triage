"""CPU-only checks of the held-out pass and frozen-record guards."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest

from eo_triage import provenance
from eo_triage.eval import calibration, scoring
from eo_triage.eval.parity import compare_scores

SCRIPTS = Path(__file__).resolve().parents[1] / "benchmarks" / "scripts"
JETSON = "jetson_w4a16"
VLLM = "vllm_w4a16"
ADAPTED = "adapted_bf16"


def _script(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


score = _script("score_s3")
fit = _script("fit_s3")


@pytest.fixture
def score_case(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[dict[str, Any], dict[str, Any]]:
    lock = tmp_path / "lock.json"
    score_out, probs_out = tmp_path / "score.json", tmp_path / "probs.npz"
    s3_out, s3_probs = tmp_path / "s3.json", tmp_path / "s3.npz"
    monkeypatch.setattr(score, "OUT", s3_out)
    monkeypatch.setattr(score, "PROBS_OUT", s3_probs)
    monkeypatch.setattr(scoring, "RESAMPLES", 20)
    monkeypatch.setattr(scoring, "git_commit", lambda _: "synthetic")
    lock.write_text(
        json.dumps(
            {
                "splits": {
                    "val_eval": {
                        "samples": [[str(i), "", "", f"event-{i // 4}", i % 3] for i in range(20)]
                    }
                }
            }
        )
    )
    lock_sha = provenance.sha256_file(lock)
    frozen_rows, two_rows = {}, {}
    caps, rule = (0.05, 0.02), "clopper_pearson"
    logits = np.eye(3)[np.arange(20) % 3]
    for row in (ADAPTED, VLLM, JETSON):
        path = tmp_path / f"{row}.npz"
        np.savez(path, sample_ids=np.arange(20).astype(str), logits=logits)
        frozen_rows[row] = {
            "platform": "synthetic",
            "source": {
                "files": {"val_eval": {"path": str(path), "sha256": provenance.sha256_file(path)}}
            },
            "recalibration": {"method": "temperature", "temperature": 1.0},
            "thresholds": {
                variant: {f"{cap}/{rule}": {"cap": cap, "rule": rule, "tau": 0.5} for cap in caps}
                for variant in calibration.VARIANTS
            },
        }
        two_rows[row] = {
            "fits": {
                f"{variant}/{cap}": {"tau_discard": 0.6, "tau_alert": 0.5}
                for variant in calibration.VARIANTS
                for cap in caps
            }
        }
    frozen: dict[str, Any] = {
        "dataset_lock_sha256": lock_sha,
        "pre_registration": {
            "caps": caps,
            "rules": [rule],
            "primary_rule": rule,
            "primary_cap": caps[0],
            "ece_recovery_margin": 0.015,
            "downlink_target": 0.60,
        },
        "rows": frozen_rows,
    }
    two: dict[str, Any] = {
        "dataset_lock_sha256": lock_sha,
        "pre_registration": {},
        "rows": two_rows,
    }
    paths = (tmp_path / "frozen.json", tmp_path / "frozen_two.json")

    def verified_bytes(requested: tuple[Path, ...]) -> tuple[bytes, bytes]:
        assert requested == paths
        payload = json.dumps(frozen).encode()
        two["frozen_fit"] = {"sha256": hashlib.sha256(payload).hexdigest()}
        return payload, json.dumps(two).encode()

    monkeypatch.setattr(score, "require_committed", verified_bytes)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "score_s3.py",
            "--gate",
            "S4",
            "--frozen",
            str(paths[0]),
            "--frozen-two",
            str(paths[1]),
            "--lock",
            str(lock),
            "--out",
            str(score_out),
            "--probs-out",
            str(probs_out),
            "--variant",
            "raw",
            "--quantized",
            VLLM,
            JETSON,
            "--headline",
            ADAPTED,
            JETSON,
            "--f1-drop-rows",
            JETSON,
            "--parity",
            JETSON,
            VLLM,
            ADAPTED,
        ],
    )
    return frozen, two


@pytest.mark.parametrize("flips", [1, 2])
def test_score_uses_verified_bytes_and_loads_each_row_once_for_parity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    score_case: tuple[dict[str, Any], dict[str, Any]],
    flips: int,
) -> None:
    frozen, _ = score_case
    jetson_path = tmp_path / f"{JETSON}.npz"
    reference = np.eye(3)[np.arange(20) % 3]
    adapted = np.roll(reference, 2, axis=1)
    candidate = reference.copy()
    candidate[:flips] = np.roll(candidate[:flips], 1, axis=1)
    ids = np.arange(20).astype(str)
    np.savez(jetson_path, sample_ids=ids[::-1], logits=candidate[::-1])
    frozen["rows"][JETSON]["source"]["files"]["val_eval"]["sha256"] = provenance.sha256_file(
        jetson_path
    )
    adapted_path = tmp_path / f"{ADAPTED}.npz"
    np.savez(adapted_path, sample_ids=ids, logits=adapted)
    frozen["rows"][ADAPTED]["source"]["files"]["val_eval"]["sha256"] = provenance.sha256_file(
        adapted_path
    )
    load = np.load
    loaded = []

    def load_once(path: Path, **options: Any) -> Any:
        assert path.parent == tmp_path and path not in loaded
        loaded.append(path)
        return load(path, **options)

    monkeypatch.setattr(np, "load", load_once)
    score.main()
    assert len(loaded) == 3
    artifact = json.loads((tmp_path / "score.json").read_text())
    assert artifact["parity_val_eval"] == {
        "row": JETSON,
        "references": {
            VLLM: compare_scores(reference, candidate),
            ADAPTED: compare_scores(adapted, candidate),
        },
        "flip_rate_vs_vllm_w4a16_within_cal_fit_limit": flips == 1,
        "note": "reported only; the pre-declared parity limits apply to cal_fit",
    }
    assert artifact["parity_val_eval"]["references"][VLLM]["top1_flip_rate"] == flips / 20
    with pytest.raises(SystemExit) as exc:
        score.main()
    assert exc.value.code == 2
    assert len(loaded) == 3


@pytest.mark.parametrize(
    ("record", "keys"),
    [
        ("two", ("rows", JETSON)),
        ("frozen", ("rows", JETSON, "recalibration", "temperature")),
        ("frozen", ("rows", JETSON, "source", "files", "val_eval", "sha256")),
        ("frozen", ("rows", JETSON, "thresholds", "raw")),
        ("frozen", ("rows", JETSON, "thresholds", "recalibrated", "0.02/clopper_pearson")),
        ("frozen", ("rows", JETSON, "thresholds", "raw", "0.05/clopper_pearson", "tau")),
        ("two", ("rows", JETSON, "fits", "raw/0.02")),
        ("two", ("rows", JETSON, "fits", "recalibrated/0.05", "tau_alert")),
    ],
)
def test_score_preflights_every_frozen_row_before_archives(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    score_case: tuple[dict[str, Any], dict[str, Any]],
    record: str,
    keys: tuple[str, ...],
) -> None:
    target = score_case[0 if record == "frozen" else 1]
    for key in keys[:-1]:
        target = target[key]
    del target[keys[-1]]
    monkeypatch.setattr(score, "load_split", lambda *_: pytest.fail("opened a score archive"))
    with pytest.raises(ValueError, match="frozen"):
        score.main()
    assert not (tmp_path / "score.json").exists()
    assert not (tmp_path / "probs.npz").exists()


@pytest.mark.parametrize("option", ["--quantized", "--headline", "--f1-drop-rows", "--parity"])
def test_score_preflights_every_cli_row(
    monkeypatch: pytest.MonkeyPatch,
    score_case: tuple[dict[str, Any], dict[str, Any]],
    option: str,
) -> None:
    monkeypatch.setattr(score, "load_split", lambda *_: pytest.fail("opened a score archive"))
    sys.argv.extend([option, JETSON, "unknown_row"])
    with pytest.raises(ValueError, match="rows missing.*unknown_row"):
        score.main()


@pytest.mark.parametrize("option", ["--out", "--probs-out"])
@pytest.mark.parametrize("case", ["omitted", "s3-default", "existing", "dangling-link"])
def test_score_rejects_invalid_s4_outputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    score_case: tuple[dict[str, Any], dict[str, Any]],
    option: str,
    case: str,
) -> None:
    index = sys.argv.index(option)
    target = Path(sys.argv[index + 1])
    if case == "omitted":
        del sys.argv[index : index + 2]
    elif case == "s3-default":
        sys.argv[index + 1] = str(score.OUT if option == "--out" else score.PROBS_OUT)
    elif case == "dangling-link":
        target.symlink_to(tmp_path / "missing")
    else:
        target.write_text("existing")
    monkeypatch.setattr(score, "require_committed", lambda *_: pytest.fail("opened fit records"))
    with pytest.raises(SystemExit) as exc:
        score.main()
    assert exc.value.code == 2
    if case == "existing":
        assert target.read_text() == "existing"


@pytest.mark.parametrize("mode", [[], ["--two-threshold"]])
@pytest.mark.parametrize("case", ["omitted", "s3-fit", "s3-two", "existing"])
def test_fit_rejects_invalid_s4_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: list[str], case: str
) -> None:
    existing = tmp_path / "existing.json"
    existing.write_text("existing")
    monkeypatch.setattr(fit, "OUT", tmp_path / "s3-fit.json")
    monkeypatch.setattr(fit, "OUT_TWO_THRESHOLD", tmp_path / "s3-two.json")
    paths = {"s3-fit": fit.OUT, "s3-two": fit.OUT_TWO_THRESHOLD, "existing": existing}
    output = [] if case == "omitted" else ["--out", str(paths[case])]
    monkeypatch.setattr(sys, "argv", ["fit_s3.py", "--gate", "S4", *mode, *output])
    monkeypatch.setattr(scoring, "LOCK", tmp_path / "missing-lock.json")
    with pytest.raises(SystemExit) as exc:
        fit.main()
    assert exc.value.code == 2
    assert existing.read_text() == "existing"


def test_require_committed_uses_literal_path_and_verifies_head_blob(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    run = subprocess.run
    run(["git", "init", "-q"], check=True)
    record = tmp_path / "frozen[fit].json"
    record.write_bytes(b'{"verified": true}')
    run(["git", "add", "--", record.name], check=True)
    head_blob = subprocess.check_output(["git", "hash-object", record.name])

    # Supply the committed blob without making a commit. Pathspec and hashing calls use real Git.
    def git(*args: Any, **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        command = args[0]
        if command[3:5] == ["rev-parse", "--verify"]:
            assert command[5] == f"HEAD:{record.name}"
            return subprocess.CompletedProcess(command, 0, stdout=head_blob)
        return run(*args, **kwargs)

    monkeypatch.setattr(subprocess, "run", git)
    with monkeypatch.context() as record_read:
        read_bytes = Path.read_bytes
        reads: list[Path] = []

        def read_once(path: Path) -> bytes:
            assert path == record and not reads
            reads.append(path)
            return read_bytes(path)

        record_read.setattr(Path, "read_bytes", read_once)
        assert score.require_committed((record,)) == (b'{"verified": true}',)
        assert reads == [record]
    wildcard = tmp_path / "*.json"
    wildcard.write_bytes(record.read_bytes())
    with pytest.raises(SystemExit, match="committed and unmodified"):
        score.require_committed((wildcard,))
    record.write_bytes(b'{"verified": false}')
    run(["git", "add", "--", record.name], check=True)
    run(["git", "update-index", "--assume-unchanged", record.name], check=True)
    with pytest.raises(SystemExit, match="committed and unmodified"):
        score.require_committed((record,))
