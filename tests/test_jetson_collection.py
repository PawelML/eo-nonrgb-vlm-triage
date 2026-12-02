"""CPU checks for collection provenance and the board's option readout."""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "benchmarks" / "scripts"


def _script(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


collect = _script("collect_jetson_row")
runner = _script("run_jetson")


@pytest.fixture
def collections(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, dict[str, Any]]:
    inputs = tmp_path / "inputs.json"
    engines = tmp_path / "engines.json"
    hashes = {"llm/llm.engine": "a" * 64, "visual/config.json": "b" * 64}
    files = {path: {"sha256": digest, "bytes": 123} for path, digest in hashes.items()}
    inputs.write_text(
        json.dumps(
            {
                "splits": {
                    split: {"decisions": 4, "manifest_sha256": f"{split}-manifest"}
                    for split in collect.SPLITS
                }
            }
        )
    )
    monkeypatch.setattr(collect, "INPUTS", inputs)
    monkeypatch.setattr(collect, "ENGINES", engines)
    engines.write_text(json.dumps({"files": files}))

    def committed(path: Path) -> bytes:
        assert path == engines
        return path.read_bytes()

    monkeypatch.setattr(collect, "read_committed", committed)
    return {
        split: {
            "split": split,
            "platform": "jetson_edge_verified",
            "smoke_limit": None,
            "samples": 4,
            "input_manifest_sha256": f"{split}-manifest",
            "engine_row": "jetson_w4a16",
            "engines": hashes.copy(),
            "batch_size": 4,
            "power": {},
            "dataset": {},
            "software": {"runtime_binaries_sha256": {}},
        }
        for split in collect.SPLITS
    }


def test_collections_match_committed_file_hashes(collections: dict[str, dict[str, Any]]) -> None:
    collect.same_run(collections)


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        ("engine_row", "other_row", "engine_row must be jetson_w4a16"),
        ("engines", {"llm/llm.engine": "a" * 64}, "engine hashes differ"),
        (
            "engines",
            {"llm/llm.engine": "c" * 64, "visual/config.json": "b" * 64},
            "engine hashes differ",
        ),
    ],
)
def test_collections_reject_matching_but_wrong_engines(
    collections: dict[str, dict[str, Any]], key: str, value: Any, message: str
) -> None:
    for record in collections.values():
        record[key] = value
    with pytest.raises(ValueError, match=message):
        collect.same_run(collections)


def test_collections_require_equal_batch_size(collections: dict[str, dict[str, Any]]) -> None:
    collections["val_eval"]["batch_size"] = 1
    with pytest.raises(ValueError, match="differ in batch_size"):
        collect.same_run(collections)


def _response(values: list[float]) -> dict[str, Any]:
    return {
        "formatted_complete_request": "before<|image|>after",
        "logprobs": [[{"token_id": i, "logprob": value} for i, value in enumerate(values)]],
    }


RECORD: dict[str, Any] = {
    "sample_id": "tile",
    "text_before_image": "before",
    "text_after_image": "after",
    "option_token_ids": [0, 1, 2],
}


@pytest.mark.parametrize(
    ("values", "message"),
    [
        ([0, -1, -2, math.nan], "log-sum-exp must be finite"),
        ([math.inf, -1, -2, -3], "log-sum-exp must be finite"),
        ([-math.inf] * 4, "log-sum-exp must be finite"),
        ([math.log(0.5), math.log(0.5), -math.inf, -math.inf], "option scores must be finite"),
    ],
)
def test_option_scores_reject_nonfinite_readout(values: list[float], message: str) -> None:
    with pytest.raises(RuntimeError, match=message):
        runner.option_scores(_response(values), RECORD, [0, 1, 2, 3])


def test_option_scores_accept_finite_options_and_normalizer() -> None:
    values = [math.log(0.5), math.log(0.25), math.log(0.25), -math.inf]
    selected, total = runner.option_scores(_response(values), RECORD, [0, 1, 2, 3])
    assert selected == values[:3]
    assert total == pytest.approx(0.0)
