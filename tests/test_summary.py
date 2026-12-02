"""Gate S5 evidence provenance and report generation (CPU only)."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest

from eo_triage.eval.summary import Evidence, json_pointer, resolve_pointer
from eo_triage.provenance import sha256_file

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "benchmarks/scripts"
SCRIPT = SCRIPTS / "build_summary.py"


def load_script(name: str = "build_summary") -> ModuleType:
    if name == "build_summary":
        pytest.importorskip("matplotlib")
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def assert_provenance(root: Path, summary: object) -> int:
    records: dict[str, tuple[object, str]] = {}

    def visit(node: object) -> int:
        if isinstance(node, dict):
            if "value" not in node:
                return sum(visit(value) for value in node.values())
            value = node["value"]
            if value is None:
                assert node.keys() == {"value", "reason"}
                assert isinstance(node["reason"], str) and node["reason"]
                return 0
            assert node.keys() == {"value", "source"}
            assert type(value) in (int, float, bool)
            source = node["source"]
            assert source.keys() == {"file", "key", "sha256"}
            file = source["file"]
            assert Path(file).parts[:2] in {("artifacts", f"s{i}") for i in range(6)}
            assert ".." not in Path(file).parts and Path(file).suffix == ".json"
            if file not in records:
                content = (root / file).read_bytes()
                records[file] = json.loads(content), hashlib.sha256(content).hexdigest()
            document, digest = records[file]
            resolved = resolve_pointer(document, source["key"])
            assert type(resolved) is type(value)
            assert resolved == value
            assert source["sha256"] == digest
            return 1
        if isinstance(node, list):
            return sum(map(visit, node))
        assert not isinstance(node, (int, float)), f"unprovenanced number: {node}"
        return 0

    return visit(summary)


def write_record(root: Path, file: str, record: object) -> None:
    path = root / file
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record), encoding="utf-8")


def disk_evidence(root: Path) -> Evidence:
    def read(file: str) -> bytes | None:
        try:
            return (root / file).read_bytes()
        except FileNotFoundError:
            return None

    return Evidence(read)


def test_pointer_escaping_and_array_indices(tmp_path: Path) -> None:
    file = "artifacts/s3/test.json"
    document = {"a/b": {"~": [{"": 0.125}], "~1": 8}}
    write_record(tmp_path, file, document)
    evidence = disk_evidence(tmp_path)
    cell = evidence.number(file, "a/b", "~", "0", "")
    assert cell["value"] == 0.125
    assert "source" in cell and cell["source"]["key"] == "/a~1b/~0/0/"
    assert assert_provenance(tmp_path, cell) == 1
    assert resolve_pointer(document, "") is document
    assert resolve_pointer(document, json_pointer("a/b", "~1")) == 8
    for invalid in ("a/b", "/a~2b", "/a~"):
        with pytest.raises(ValueError):
            resolve_pointer(document, invalid)
    with pytest.raises(KeyError):
        resolve_pointer(document, "/a~1b/~0/00")
    with pytest.raises(ValueError):
        evidence.number("artifacts/s3/../../other.json", "metric")
    with pytest.raises(ValueError):
        evidence.number("artifacts/s3/scores.npz", "metric")


def test_optional_records_and_gate_spend(tmp_path: Path) -> None:
    script = load_script()
    evidence = disk_evidence(tmp_path)
    absent = {"value": None, "reason": "not yet measured"}
    summary = script.build_summary(evidence, [], "synthetic")
    assert summary["rows"][-2]["cells"]["p50_ms"] == absent
    assert summary["rows"][-2]["cells"]["peak_memory"] == absent
    assert summary["rows"][-1]["platform"] is None
    assert summary["rows"][-1]["cells"]["p50_ms"] == {
        "value": None,
        "reason": "no A100 record committed",
    }
    assert summary["jetson_batch_4"]["p95_ms"] == absent
    assert summary["jetson_soak"]["tiles_per_s"] == absent
    assert summary["jetson_memory"]["model_footprint_gb"] == absent
    assert summary["spot_checks"] == []

    records = {
        "artifacts/s5/a100_spot.json": {
            "platform": "colab_a100_sm80",
            "timing": {"p50_ms": 190.25, "p95_ms": 195.55, "p99_ms": 198.2, "tiles_per_s": 5.2},
            "peak_vram_gib": 15.5,
            "parity": {
                "top1_flip_rate": 0.03,
                "kl_mean": 0.00002,
                "largest_centred_difference": 0.001,
            },
            "checks": {"top1_flip_rate_le_2_percent": False},
            "colab_compute_units": 2.8,
            "val_eval": {"macro_f1": 0.7},
        },
        "artifacts/s2/colab_usage.json": {"colab_compute_units": 4.86},
    }
    for file, record in records.items():
        write_record(tmp_path, file, record)
    summary = script.build_summary(disk_evidence(tmp_path), records, "synthetic")
    a100 = summary["rows"][-1]
    assert a100["platform"] == "colab_a100_sm80"
    assert a100["cells"]["p95_ms"]["value"] == 195.55
    assert a100["cells"]["p95_ms"]["source"]["key"] == "/timing/p95_ms"
    assert a100["cells"]["tiles_per_s"]["value"] == 5.2
    assert a100["cells"]["peak_memory"]["value"] == 15.5
    assert a100["cells"]["macro_f1"] == {
        "value": None,
        "reason": "not measured: a second val_eval read is outside S5",
    }
    assert summary["colab_compute_units"]["S5"]["value"] == 2.8
    assert summary["colab_compute_units"]["S2"]["value"] == 4.86
    assert "colab_compute_units" not in a100["cells"]
    (spot,) = summary["spot_checks"]
    assert spot["cells"]["top1_flip_rate"]["value"] == 0.03
    assert spot["cells"]["largest_centred_difference"]["value"] == 0.001
    assert spot["check_pass"]["value"] is False
    assert spot["check_pass"]["source"]["key"] == "/checks/top1_flip_rate_le_2_percent"
    assert "| colab_a100_sm80 | 190.25 | 195.55 | 5.20 | 15.50 | 3.00% | 0.001 | Fail |" in (
        script.report(summary)
    )
    assert assert_provenance(tmp_path, summary) > 0


def test_jetson_producer_pointers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    script = load_script()
    bench = load_script("bench_jetson")
    memory = load_script("summarize_jetson_memory")
    b1 = "artifacts/s4/jetson_bench_b1.json"
    b4 = "artifacts/s4/jetson_bench_b4.json"
    soak = "artifacts/s4/jetson_soak.json"
    memory_file = "artifacts/s4/jetson_memory.json"
    for file, batch, mode, rate, ram in (
        (b1, 1, "latency", 9.5, 7800),
        (b4, 4, "latency", 13, 8192),
        (soak, 1, "soak", 1, 8000),
    ):
        log = tmp_path / f"{Path(file).stem}.log"
        log.write_text(
            "12-02-2026 22:00:00 RAM 5000/15655MB GR3D_FREQ 0%\n"
            f"12-02-2026 22:00:01 RAM {ram}/15655MB GR3D_FREQ 97%\n",
            encoding="utf-8",
        )
        # Relevant fields copied from bench_jetson.main's record and energy literals.
        write_record(
            tmp_path,
            file,
            {
                "platform": "jetson_edge_verified",
                "git_commit": "synthetic",
                "power": {"id": 4},
                "inputs": {"pinned_image_bytes": 1000},
                "mode": mode,
                "image_path": "device_copy",
                "batch_size": batch,
                "latency_ms_per_request": bench.percentiles([95.0 * batch, 105.0 * batch]),
                "decisions_per_second": rate,
                "energy": {"joules_per_tile": 3.78, "net_joules_per_tile_above_idle": 2.4},
                "memory_kb": {
                    "idle_before_load": {"MemAvailable": 9000000},
                    "min_available": 5000000,
                    "peak_used_vs_idle_available": 4000000,
                },
                "tegrastats_log": {"path": str(log), "sha256": sha256_file(log)},
                "tegrastats_start_offset_s": -5.0,
            },
        )
    monkeypatch.setattr(memory, "require_jetson", lambda: None)
    monkeypatch.setattr(memory, "run", lambda args: "synthetic" if "rev-parse" in args else "")
    monkeypatch.setattr(
        "sys.argv",
        [
            "summarize_jetson_memory.py",
            "--bench",
            str(tmp_path / b4),
            str(tmp_path / b1),
            "--artifact",
            str(tmp_path / memory_file),
        ],
    )
    memory.main()

    summary = script.build_summary(
        disk_evidence(tmp_path), [b1, b4, soak, memory_file], "synthetic"
    )
    jetson = summary["rows"][-2]["cells"]
    bench_pointers = {
        "p50_ms": "/latency_ms_per_request/p50",
        "p95_ms": "/latency_ms_per_request/p95",
        "tiles_per_s": "/decisions_per_second",
        "joules_per_tile": "/energy/joules_per_tile",
    }
    for file, cells in (
        (b1, jetson),
        (b4, summary["jetson_batch_4"]),
        (soak, summary["jetson_soak"]),
    ):
        for key, pointer in bench_pointers.items():
            assert cells[key]["source"]["file"] == file
            assert cells[key]["source"]["key"] == pointer
    assert jetson["peak_memory"]["source"]["file"] == memory_file
    assert jetson["peak_memory"]["source"]["key"] == "/runs/1/tegrastats/ram_used_peak_mb"
    assert jetson["peak_memory"]["value"] == 7800
    assert summary["jetson_memory"]["model_footprint_gb"]["source"]["key"] == "/model_footprint_gb"
    assert summary["jetson_memory"]["tegrastats_ram_rise_gb_max"]["source"]["key"] == (
        "/tegrastats_ram_rise_gb_max"
    )
    assert assert_provenance(tmp_path, summary) == 15


def test_committed_summary(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def reject_load(*args: object, **kwargs: object) -> None:
        pytest.fail("the summary must not call numpy.load")

    open_path = Path.open

    def guarded_open(path: Path, *args: Any, **kwargs: Any) -> Any:
        assert path.suffix != ".npz" and not path.is_relative_to("/data"), path
        return open_path(path, *args, **kwargs)

    monkeypatch.chdir(ROOT)
    monkeypatch.setattr(np, "load", reject_load)
    monkeypatch.setattr(Path, "open", guarded_open)
    script = load_script()
    output = tmp_path / "summary"
    monkeypatch.setattr("sys.argv", [str(SCRIPT), "--out-dir", str(output)])
    script.main()

    summary = json.loads((output / "summary.json").read_bytes())
    assert assert_provenance(ROOT, summary) > 0
    rows = {row["id"]: row for row in summary["rows"]}
    assert list(rows) == [
        "spectral",
        "cnn",
        "unadapted_bf16",
        "adapted_bf16",
        "vllm_bf16",
        "vllm_w4a16",
        "vllm_w4a16_fused",
        "l4_eager_bf16",
        "l4_vllm_bf16",
        "l4_vllm_fp8",
        "adapted_bf16_calibrated",
        "vllm_w4a16_calibrated",
        "adapted_bf16_s4_raw",
        "vllm_w4a16_s4_raw",
        "jetson_w4a16",
        "a100_adapted_bf16",
    ]
    assert {rows[name]["platform"] for name in rows if name.startswith("l4_")} == {"colab_l4_sm89"}
    jetson = rows["jetson_w4a16"]
    assert jetson["platform"] == "jetson_edge_verified"
    assert jetson["scores_platform"] == "jetson_edge_verified"
    assert summary["jetson_cal_fit_parity_platforms"]["platform"] == "rtx3090_server"
    assert jetson["cells"]["macro_f1"]["source"]["key"].endswith("/raw/metrics/macro_f1")
    assert jetson["cells"]["s0_saved"]["source"]["key"].endswith(
        "/0.05~1clopper_pearson/val_eval/downlink_saved"
    )
    assert rows["adapted_bf16_calibrated"]["cells"]["macro_f1"]["source"]["key"].endswith(
        "/recalibrated/metrics/macro_f1"
    )
    assert rows["adapted_bf16_calibrated"]["cells"]["p50_ms"]["value"] is None
    assert rows["adapted_bf16_calibrated"]["label"].endswith("(S3, recalibrated)")
    for model, label in (("adapted_bf16", "adapted BF16"), ("vllm_w4a16", "vLLM W4A16")):
        raw = rows[f"{model}_s4_raw"]
        assert raw["platform"] == "rtx3090_server"
        assert raw["label"] == f"Raw-score triage, {label} (S4 fit)"
        source = raw["cells"]["macro_f1"]["source"]
        assert source["file"] == "artifacts/s4/s4_eval.json"
        assert source["key"] == f"/rows/{model}/variants/raw/metrics/macro_f1"
        assert raw["cells"]["two_threshold_saved"]["source"]["key"] == (
            f"/rows/{model}/variants/raw/two_threshold_policy/0.05/val_eval/downlink_saved"
        )
    assert all(
        {"missed_hazard_rate", "colab_compute_units"}.isdisjoint(row["cells"])
        for row in rows.values()
    )
    spend = summary["colab_compute_units"]
    assert list(spend) == ["S0", "S1", "S2", "S3", "S4", "S5"]
    assert spend["S2"] == {
        "value": None,
        "reason": "spend recorded in docs/specs/s2-quantization.md decision log only",
    }
    spot = summary["spot_checks"][0]
    assert spot["file"] == "artifacts/s5/rtx3090_spot.json"
    assert spot["platform"] == "rtx3090_server"
    assert spot["cells"]["top1_flip_rate"]["value"] == 0
    assert spot["cells"]["largest_centred_difference"]["value"] == 0
    assert spot["check_pass"]["value"] is True
    markdown = (output / "report.md").read_text(encoding="utf-8")
    main_table, appendix = markdown.split("## Appendix", 1)
    assert "## Reproducibility spot checks" in main_table
    assert "| rtx3090_server | 195.55 | 197.36 | 5.11 | 15.53 | 0.00% | 0 | Pass |" in main_table
    assert "Colab compute units" not in main_table and "Classifier missed hazards" not in markdown
    assert "### Colab compute units by gate" in appendix and "## Missing" in appendix
    assert markdown.count("Cell pointers and SHA-256 digests") == 7
    figures = sorted((output / "figures").glob("*.png"))
    assert [file.name for file in figures] == [
        "downlink_vs_missed_floods.png",
        "jetson_latency_energy.png",
        "macro_f1_vs_latency.png",
    ]
    assert all(file.read_bytes().startswith(b"\x89PNG\r\n\x1a\n") for file in figures)


def test_board_check_compares_archive_hashes() -> None:
    module: Any = load_script()

    def records(fresh: str | None) -> Evidence:
        docs = {
            module.S4_SMOKE: {"option_logprobs": {"sha256": "a" * 64}},
            module.BOARD_SPOT: {
                "platform": "jetson_edge_verified",
                "git_commit": "0123456789",
                "option_logprobs": {"sha256": fresh},
            },
        }
        return Evidence(
            lambda file: (
                json.dumps(docs[file]).encode()
                if file in docs and (file != module.BOARD_SPOT or fresh is not None)
                else None
            )
        )

    same = module.board_check(records("a" * 64))
    assert "byte-identical" in module.board_text(same)
    other = module.board_check(records("b" * 64))
    assert "different from" in module.board_text(other)
    absent = module.board_check(records(None))
    assert absent["fresh_sha256"] is None and "not recorded" in module.board_text(absent)
