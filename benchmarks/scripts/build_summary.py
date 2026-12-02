"""Build the Gate S5 tables and figures from JSON evidence committed at HEAD."""

from __future__ import annotations

import argparse
import json
import subprocess
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path, PurePosixPath
from typing import TypedDict

from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from eo_triage.eval.summary import (
    GATE_DIRS,
    NOT_MEASURED,
    Cell,
    CheckCell,
    Evidence,
    Missing,
    Tokens,
    evidence_path,
)
from eo_triage.provenance import read_committed

OUTPUT = Path("artifacts/summary")
S0_BASELINES = "artifacts/s0/non_vlm_baseline_eval.json"
S1_EAGER = "artifacts/s1/adapted_bf16_eval.json"
S2_W4A16 = "artifacts/s2/vllm_w4a16_eval.json"
S3_EVAL = "artifacts/s3/s3_eval.json"
S4_EVAL = "artifacts/s4/s4_eval.json"
S4_PARITY = "artifacts/s4/parity_cal_fit.json"
JETSON_B1 = "artifacts/s4/jetson_bench_b1.json"
JETSON_B4 = "artifacts/s4/jetson_bench_b4.json"
JETSON_MEMORY = "artifacts/s4/jetson_memory.json"
JETSON_SOAK = "artifacts/s4/jetson_soak.json"
JETSON_SOAK_ANALYSIS = "artifacts/s4/jetson_soak_analysis.json"
SOAK_VERDICTS = {
    "p99 drift, last vs first 300 s": "latency",
    "memory slope and growth": "memory",
    "over-current events and clock cap": "clock",
}
RTX_SPOT = "artifacts/s5/rtx3090_spot.json"
A100 = "artifacts/s5/a100_spot.json"
BOARD_SPOT = "artifacts/s5/jetson_fresh_smoke20_cal_fit.json"
S4_SMOKE = "artifacts/s4/jetson_smoke20_cal_fit.json"
A100_ABSENT = "no A100 record committed"
A100_VAL_EVAL = "not measured: a second val_eval read is outside S5"
CAP = "0.05"
CI = "ci95_event_cluster"
DPI = 150
COLOURS = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#56B4E9", "#E69F00", "#333333")

CCU_PROSE = {
    "S0": "spend recorded in docs/specs/s0-dataset-and-baseline.md decision log only",
    "S1": "spend recorded in docs/specs/s1-adaptation.md decision log only",
    "S2": "spend recorded in docs/specs/s2-quantization.md decision log only",
    "S3": "spend recorded in artifacts/s3/README.md only",
    "S4": "Colab spend not recorded in JSON",
    "S5": "Colab spend not recorded in JSON",
}
CCU_KEYS = ("colab_compute_units", "colab_ccu", "ccu_spent", "compute_units_spent", "compute_units")

CLASSIFICATION = {
    "macro_f1": "macro_f1",
    "hazard_recall": "hazard_recall_any_class",
    "ece_uniform": "ece_uniform",
}
POLICY_COLUMNS = ("s0_saved", "s0_missed", "two_threshold_saved", "two_threshold_missed")
TIMING_COLUMNS = ("p50_ms", "p95_ms", "tiles_per_s")
GPU_TIMING_COLUMNS = (*TIMING_COLUMNS, "peak_memory")
SPOT_COLUMNS = {
    "p50_ms": "p50 (ms)",
    "p95_ms": "p95 (ms)",
    "tiles_per_s": "Tiles/s",
    "peak_memory": "Peak VRAM (GiB)",
    "top1_flip_rate": "Top-1 flip rate",
    "largest_centred_difference": "Largest centred difference",
}
MAIN_COLUMNS = {
    "macro_f1": "Macro-F1",
    "macro_f1_ci": "Macro-F1 95% CI",
    "hazard_recall": "Hazard recall",
    "ece_uniform": "Uniform ECE",
    "s0_saved": "S0 saved",
    "s0_missed": "S0 missed floods",
    "two_threshold_saved": "Two-threshold saved",
    "two_threshold_missed": "Two-threshold missed floods",
    "p50_ms": "B1 p50 (ms)",
    "p95_ms": "B1 p95 (ms)",
    "tiles_per_s": "B1 tiles/s",
    "peak_memory": "Peak memory",
    "joules_per_tile": "B1 J/tile",
}
CI_COLUMNS = (
    "macro_f1",
    "hazard_recall",
    "ece_uniform",
    *POLICY_COLUMNS,
)
PERCENT_COLUMNS = {"hazard_recall", *POLICY_COLUMNS}


class Bounds(TypedDict):
    low: Cell
    high: Cell


class Row(TypedDict):
    id: str
    label: str
    gate: str
    platform: str | None
    scores_platform: str | None
    cells: dict[str, Cell]
    intervals: dict[str, Bounds]


class SpotCheck(TypedDict):
    file: str
    platform: str | None
    cells: dict[str, Cell]
    check_pass: CheckCell


class BoardCheck(TypedDict):
    fresh_record: str
    reference_record: str
    platform: str | None
    fresh_git_commit: str | None
    fresh_sha256: str | None
    reference_sha256: str | None


class Summary(TypedDict):
    git_commit: str
    reproduction_command: str
    rows: list[Row]
    jetson_cal_fit_parity_platforms: dict[str, str | None]
    jetson_batch_4: dict[str, Cell]
    jetson_soak: dict[str, Cell]
    jetson_soak_verdicts: dict[str, CheckCell]
    jetson_memory: dict[str, Cell]
    spot_checks: list[SpotCheck]
    board_reproduction: BoardCheck
    colab_compute_units: dict[str, Cell]


def missing(reason: str) -> Missing:
    return {"value": None, "reason": reason}


def bounds(evidence: Evidence, file: str, tokens: Tokens) -> Bounds:
    # The source intervals store [point estimate, lower bound, upper bound].
    return {"low": evidence.number(file, *tokens, "1"), "high": evidence.number(file, *tokens, "2")}


def new_row(
    evidence: Evidence, name: str, label: str, gate: str, file: str, prefix: Tokens = ()
) -> Row:
    return {
        "id": name,
        "label": label,
        "gate": gate,
        "platform": evidence.text(file, *prefix, "platform"),
        "scores_platform": evidence.text(file, *prefix, "scores_platform"),
        "cells": {"joules_per_tile": missing("Jetson-only measurement")},
        "intervals": {},
    }


def classify(evidence: Evidence, row: Row, file: str, metrics: Tokens, ci: Tokens) -> None:
    for name, key in CLASSIFICATION.items():
        row["cells"][name] = evidence.number(file, *metrics, key)
    for name in ("macro_f1", "hazard_recall", "ece_uniform"):
        prefix = (*metrics, CI, name) if not ci else (*ci, name, CI)
        row["intervals"][name] = bounds(evidence, file, prefix)


def policy(
    evidence: Evidence, row: Row, file: str, names: tuple[str, str], point: Tokens, calibrated: bool
) -> None:
    for name, key in zip(names, ("downlink_saved", "missed_hazard_rate"), strict=True):
        row["cells"][name] = evidence.number(file, *point, "val_eval", key)
        ci = ("val_eval_cis", key, CI) if calibrated else ("val_eval_ci95_event_cluster", key)
        row["intervals"][name] = bounds(evidence, file, (*point, *ci))


def gpu_timing(
    evidence: Evidence, file: str, prefix: Tokens = ("timing_rule1",)
) -> dict[str, Cell]:
    cells = {key: evidence.number(file, *prefix, key) for key in TIMING_COLUMNS}
    cells["peak_memory"] = evidence.number(file, "peak_vram_gib")
    return cells


def spot_check(evidence: Evidence, file: str) -> SpotCheck:
    cells = gpu_timing(evidence, file, ("timing",))
    for key in ("top1_flip_rate", "largest_centred_difference"):
        cells[key] = evidence.number(file, "parity", key)
    return {
        "file": file,
        "platform": evidence.text(file, "platform"),
        "cells": cells,
        "check_pass": evidence.flag(file, "checks", "top1_flip_rate_le_2_percent"),
    }


def board_check(evidence: Evidence) -> BoardCheck:
    """Fresh-clone board rerun of the S4 20-tile smoke: compares the two archives' SHA-256."""
    fresh = evidence.text(BOARD_SPOT, "option_logprobs", "sha256")
    reference = evidence.text(S4_SMOKE, "option_logprobs", "sha256")
    return {
        "fresh_record": BOARD_SPOT,
        "reference_record": S4_SMOKE,
        "platform": evidence.text(BOARD_SPOT, "platform"),
        "fresh_git_commit": evidence.text(BOARD_SPOT, "git_commit"),
        "fresh_sha256": fresh,
        "reference_sha256": reference,
    }


def uncalibrated_row(
    evidence: Evidence, name: str, label: str, gate: str, file: str, prefix: Tokens
) -> Row:
    row = new_row(evidence, name, label, gate, file)
    classify(evidence, row, file, (*prefix, "val_eval"), ())
    policy(
        evidence,
        row,
        file,
        ("s0_saved", "s0_missed"),
        (*prefix, "cal_fit_tau_operating_points", CAP),
        calibrated=False,
    )
    reason = "two-threshold policy not evaluated in this gate"
    for key in ("two_threshold_saved", "two_threshold_missed"):
        row["cells"][key] = missing(reason)
        row["intervals"][key] = {"low": missing(reason), "high": missing(reason)}
    return row


def calibrated_row(
    evidence: Evidence, name: str, label: str, gate: str, file: str, source_row: str, variant: str
) -> Row:
    prefix = ("rows", source_row)
    row = new_row(evidence, name, label, gate, file, prefix)
    variant_path = (*prefix, "variants", variant)
    classify(evidence, row, file, (*variant_path, "metrics"), (*variant_path, "cis"))
    policy(
        evidence,
        row,
        file,
        ("s0_saved", "s0_missed"),
        (*variant_path, "primary_policy", f"{CAP}/clopper_pearson"),
        calibrated=True,
    )
    policy(
        evidence,
        row,
        file,
        ("two_threshold_saved", "two_threshold_missed"),
        (*variant_path, "two_threshold_policy", CAP),
        calibrated=True,
    )
    return row


def jetson_bench(evidence: Evidence, file: str) -> dict[str, Cell]:
    return {
        "p50_ms": evidence.number(file, "latency_ms_per_request", "p50"),
        "p95_ms": evidence.number(file, "latency_ms_per_request", "p95"),
        "tiles_per_s": evidence.number(file, "decisions_per_second"),
        "joules_per_tile": evidence.number(file, "energy", "joules_per_tile"),
    }


def jetson_ram(evidence: Evidence) -> Cell:
    runs = evidence.lookup(JETSON_MEMORY, "runs")
    if runs is None:
        return evidence.number(JETSON_MEMORY, "runs")
    if not isinstance(runs, list):
        raise ValueError(f"{JETSON_MEMORY}#/runs is not an array")
    b1 = [
        str(index)
        for index in range(len(runs))
        if evidence.lookup(JETSON_MEMORY, "runs", str(index), "batch_size") == 1
    ]
    named = [
        index
        for index in b1
        if PurePosixPath(evidence.text(JETSON_MEMORY, "runs", index, "record", "path") or "").name
        == PurePosixPath(JETSON_B1).name
    ]
    candidates = named or b1
    if len(candidates) != 1:
        return missing(f"no unique batch-1 run recorded in {JETSON_MEMORY}")
    return evidence.number(JETSON_MEMORY, "runs", candidates[0], "tegrastats", "ram_used_peak_mb")


def colab_spend(evidence: Evidence, files: Iterable[str], gate: str) -> Cell:
    recorded: Cell = missing(CCU_PROSE[gate])
    for file in files:
        if PurePosixPath(file).parts[1] != gate.lower():
            continue
        for key in CCU_KEYS:
            if evidence.lookup(file, key) is None:
                continue
            cell = evidence.number(file, key)
            if recorded["value"] is None:
                recorded = cell
            elif cell["value"] != recorded["value"]:
                raise ValueError(f"conflicting {gate} Colab spend in {file}")
    return recorded


def build_summary(evidence: Evidence, files: Iterable[str], commit: str) -> Summary:
    rows = []
    for name, label in (("spectral", "Spectral logistic"), ("cnn", "ResNet-18")):
        row = uncalibrated_row(evidence, name, label, "S0", S0_BASELINES, ("rows", name))
        row["cells"].update(
            gpu_timing(evidence, S0_BASELINES, ("train_log", f"{name}_timing", "end_to_end"))
        )
        rows.append(row)

    for name, label, gate, file, prefix in (
        (
            "unadapted_bf16",
            "Unadapted BF16 (zero-shot)",
            "S0",
            "artifacts/s0/unadapted_bf16_eval.json",
            ("variants", "raw_logits_T1"),
        ),
        ("adapted_bf16", "Adapted BF16, eager", "S1", S1_EAGER, ("metrics",)),
        ("vllm_bf16", "vLLM BF16", "S2", "artifacts/s2/vllm_bf16_eval.json", ("metrics",)),
        ("vllm_w4a16", "vLLM W4A16", "S2", S2_W4A16, ("metrics",)),
        (
            "vllm_w4a16_fused",
            "W4A16 + Triton tile prep",
            "S2",
            "artifacts/s2/vllm_w4a16_fused_eval.json",
            ("metrics",),
        ),
        (
            "l4_eager_bf16",
            "Eager BF16",
            "S2",
            "artifacts/s2/l4_eager_bf16_eval.json",
            ("metrics",),
        ),
        (
            "l4_vllm_bf16",
            "vLLM BF16",
            "S2",
            "artifacts/s2/l4_vllm_bf16_eval.json",
            ("metrics",),
        ),
        ("l4_vllm_fp8", "vLLM FP8", "S2", "artifacts/s2/l4_vllm_fp8_eval.json", ("metrics",)),
    ):
        row = uncalibrated_row(evidence, name, label, gate, file, prefix)
        row["cells"].update(gpu_timing(evidence, file))
        rows.append(row)

    for gate, file, variant, label_template, suffix in (
        ("S3", S3_EVAL, "recalibrated", "Triage, {} (S3, recalibrated)", "calibrated"),
        ("S4", S4_EVAL, "raw", "Raw-score triage, {} (S4 fit)", "s4_raw"),
    ):
        for name, model in (("adapted_bf16", "adapted BF16"), ("vllm_w4a16", "vLLM W4A16")):
            row = calibrated_row(
                evidence,
                f"{name}_{suffix}",
                label_template.format(model),
                gate,
                file,
                name,
                variant,
            )
            reason = f"server triage runtime not benchmarked in {gate}"
            row["cells"].update({key: missing(reason) for key in GPU_TIMING_COLUMNS})
            rows.append(row)

    jetson = calibrated_row(
        evidence,
        "jetson_w4a16",
        "Jetson W4A16 (TensorRT-Edge-LLM)",
        "S4",
        S4_EVAL,
        "jetson_w4a16",
        "raw",
    )
    parity_platforms = {
        key: evidence.text(S4_PARITY, key) for key in ("platform", "scores_platform")
    }
    if jetson["scores_platform"] is None:
        jetson["scores_platform"] = parity_platforms["scores_platform"]
    jetson["cells"].update(jetson_bench(evidence, JETSON_B1))
    jetson["cells"]["peak_memory"] = jetson_ram(evidence)
    rows.append(jetson)

    spots = {
        file: spot_check(evidence, file)
        for file in (RTX_SPOT, A100)
        if evidence.lookup(file) is not None
    }
    a100 = new_row(
        evidence, "a100_adapted_bf16", "Adapted BF16, eager (A100 spot check)", "S5", A100
    )
    a100["cells"].update(
        {key: missing(A100_VAL_EVAL) for key in (*CLASSIFICATION, *POLICY_COLUMNS)}
    )
    a100["intervals"] = {
        key: {"low": missing(A100_VAL_EVAL), "high": missing(A100_VAL_EVAL)} for key in CI_COLUMNS
    }
    a100["cells"].update(
        {
            key: spots[A100]["cells"][key] if A100 in spots else missing(A100_ABSENT)
            for key in GPU_TIMING_COLUMNS
        }
    )
    rows.append(a100)

    sources = tuple(files)
    return {
        "git_commit": commit,
        "reproduction_command": "uv run --extra plots python benchmarks/scripts/build_summary.py",
        "rows": rows,
        "jetson_cal_fit_parity_platforms": parity_platforms,
        "jetson_batch_4": jetson_bench(evidence, JETSON_B4),
        "jetson_soak": jetson_bench(evidence, JETSON_SOAK),
        "jetson_soak_verdicts": {
            name: evidence.flag(JETSON_SOAK_ANALYSIS, section, "passed")
            for name, section in SOAK_VERDICTS.items()
        },
        "jetson_memory": {
            "model_footprint_gb": evidence.number(JETSON_MEMORY, "model_footprint_gb"),
            "tegrastats_ram_rise_gb_max": evidence.number(
                JETSON_MEMORY, "tegrastats_ram_rise_gb_max"
            ),
        },
        "spot_checks": list(spots.values()),
        "board_reproduction": board_check(evidence),
        "colab_compute_units": {
            gate.upper(): colab_spend(evidence, sources, gate.upper()) for gate in GATE_DIRS
        },
    }


def display(cell: Cell, key: str) -> str:
    value = cell["value"]
    if value is None:
        return ""
    if key in PERCENT_COLUMNS or key == "top1_flip_rate":
        return f"{value:.2%}"
    if key in ("macro_f1", "ece_uniform"):
        return f"{value:.3f}"
    if key == "largest_centred_difference":
        return f"{value:.6g}"
    return f"{value:.2f}"


def interval_display(interval: Bounds, key: str) -> str:
    low = display(interval["low"], key)
    high = display(interval["high"], key)
    return f"[{low}, {high}]" if low and high else ""


def row_values(row: Row) -> list[str]:
    values = []
    for key in MAIN_COLUMNS:
        if key == "macro_f1_ci":
            values.append(interval_display(row["intervals"]["macro_f1"], "macro_f1"))
            continue
        cell = row["cells"][key]
        value = display(cell, key)
        if value and key == "peak_memory":
            unit = "MiB board RAM" if row["id"] == "jetson_w4a16" else "GiB VRAM"
            value = f"{value} {unit}"
        values.append(value)
    return values


def markdown_table(headers: Iterable[str], rows: Iterable[Iterable[str]]) -> str:
    labels = list(headers)
    lines = [labels, ["---"] * len(labels), *rows]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def provenance(cells: Iterable[Cell | CheckCell], *, metadata: Iterable[str] = ()) -> str:
    files = sorted(
        {cell["source"]["file"] for cell in cells if cell["value"] is not None} | set(metadata)
    )
    links = ", ".join(f"[`{file}`](../../{file})" for file in files)
    evidence = f" Evidence files are {links}." if links else " The requested evidence is pending."
    return "Cell pointers and SHA-256 digests are in [summary.json](summary.json)." + evidence


def board_text(board: BoardCheck) -> str:
    fresh, reference = board["fresh_sha256"], board["reference_sha256"]
    if fresh is None or reference is None:
        return (
            "Board fresh-clone check: not recorded (no committed "
            f"`{board['fresh_record']}` with a reference archive hash)."
        )
    verdict = "byte-identical to" if fresh == reference else "different from"
    commit = (board["fresh_git_commit"] or "unrecorded")[:7]
    return (
        f"Board fresh-clone check ({board['platform']}): a fresh clone at `{commit}` reran "
        "the first 20 `cal_fit` tiles with the S4 engines. Its option log-probability archive "
        f"is {verdict} "
        f"the S4 smoke archive (SHA-256 `{fresh[:12]}…` vs `{reference[:12]}…`). "
        "Evidence files are "
        f"[`{board['fresh_record']}`](../../{board['fresh_record']}) and "
        f"[`{board['reference_record']}`](../../{board['reference_record']})."
    )


def blank_cells(cells: Iterable[tuple[str, Cell | CheckCell]]) -> list[str]:
    reasons: dict[str, list[str]] = defaultdict(list)
    for label, cell in cells:
        if cell["value"] is None:
            reasons[cell["reason"]].append(label)
    return [f"{', '.join(labels)} ({reason})" for reason, labels in reasons.items()]


def report(summary: Summary) -> str:
    rows = summary["rows"]
    main = markdown_table(
        ("Row", "Gate", "Platform", "Scores platform", *MAIN_COLUMNS.values()),
        (
            (
                row["label"],
                row["gate"],
                row["platform"] or "",
                row["scores_platform"] or "",
                *row_values(row),
            )
            for row in rows
        ),
    )
    cis = markdown_table(
        ("Row", "Gate", *(MAIN_COLUMNS[key] for key in CI_COLUMNS)),
        (
            (
                row["label"],
                row["gate"],
                *(interval_display(row["intervals"][key], key) for key in CI_COLUMNS),
            )
            for row in rows
        ),
    )
    operational = markdown_table(
        ("Jetson run", "p50 (ms/request)", "p95 (ms/request)", "Tiles/s", "J/tile"),
        (
            (name, *(display(cells[key], key) for key in (*TIMING_COLUMNS, "joules_per_tile")))
            for name, cells in (
                ("Batch 4", summary["jetson_batch_4"]),
                ("Paced soak", summary["jetson_soak"]),
            )
        ),
    )
    spots = summary["spot_checks"]
    spot_table = markdown_table(
        ("Platform", *SPOT_COLUMNS.values(), "Parity check"),
        (
            (
                spot["platform"] or "",
                *(display(spot["cells"][key], key) for key in SPOT_COLUMNS),
                {True: "Pass", False: "Fail", None: ""}[spot["check_pass"]["value"]],
            )
            for spot in spots
        ),
    )
    spend = summary["colab_compute_units"]
    memory = summary["jetson_memory"]
    interval_cells = [
        cell
        for row in rows
        for interval in row["intervals"].values()
        for cell in (interval["low"], interval["high"])
    ]
    platform_pair = summary["jetson_cal_fit_parity_platforms"]
    main_metadata = (S4_PARITY,) if platform_pair["scores_platform"] is not None else ()
    lines = [
        "# Gate S5 cross-platform summary",
        "",
        f"Evidence revision `{summary['git_commit']}`. Regenerate with "
        f"`{summary['reproduction_command']}`.",
        "",
        "Classification and policy results use the frozen `val_eval` split. The downlink columns "
        "use operating points fitted on `cal_fit` at the 5% missed-flood cap. S0–S2 use the "
        "empirical point. Both S3 triage rows use recalibrated scores. The S4 adapted BF16, "
        "vLLM W4A16 and Jetson W4A16 triage rows all use raw scores with thresholds from the S4 "
        "fit. Both gates use Clopper–Pearson for the single-threshold policy.",
        "",
        "The S3 and S4 server triage evaluations scored saved logits. Jetson request timings "
        "start with decoded images. GPU memory is peak VRAM. Jetson peak board RAM is the "
        "batch-1 peak reported by tegrastats. A100 timing and memory come from the "
        "`cal_fit` spot check.",
        "",
        main,
        "",
        provenance(
            (
                cell
                for row in rows
                for cell in (
                    *row["cells"].values(),
                    row["intervals"]["macro_f1"]["low"],
                    row["intervals"]["macro_f1"]["high"],
                )
            ),
            metadata=main_metadata,
        ),
        "",
    ]
    if platform_pair["platform"] is not None and platform_pair["scores_platform"] is not None:
        lines.extend(
            (
                f"The Jetson `cal_fit` parity analysis ran on `{platform_pair['platform']}`. "
                f"The scores came from `{platform_pair['scores_platform']}`.",
                "",
            )
        )
    lines.extend(
        (
            "## Reproducibility spot checks",
            "",
            "The spot records compare adapted BF16 eager logits on the first 100 `cal_fit` tiles "
            "with the S1 RTX 3090 reference. The recorded parity check uses a 2% top-1 flip limit.",
            "",
            spot_table,
            "",
            provenance(
                cell for spot in spots for cell in (*spot["cells"].values(), spot["check_pass"])
            ),
            "",
            board_text(summary["board_reproduction"]),
            "",
            "## Appendix",
            "",
            "The 95% confidence intervals resample complete flood events. Classifier metrics are "
            "shown as fractions except hazard recall. Policy metrics are percentages.",
            "",
            cis,
            "",
            provenance(interval_cells),
            "",
            "### Jetson batch-4 and soak evidence",
            "",
            operational,
            "",
            provenance((*summary["jetson_batch_4"].values(), *summary["jetson_soak"].values())),
            "",
            markdown_table(
                ("Soak threshold group (pre-declared in the S4 spec)", "Verdict"),
                (
                    (name, {True: "met", False: "missed", None: "not recorded"}[cell["value"]])
                    for name, cell in summary["jetson_soak_verdicts"].items()
                ),
            ),
            "",
            provenance(summary["jetson_soak_verdicts"].values()),
            "",
            markdown_table(
                ("Jetson model footprint (GB)", "Maximum tegrastats RAM rise (GB)"),
                (tuple(display(cell, "memory") for cell in memory.values()),),
            ),
            "",
            provenance(memory.values()),
            "",
            "### Colab compute units by gate",
            "",
            markdown_table(
                ("Gate", "Colab compute units", "Reason when blank"),
                (
                    (
                        gate,
                        display(cell, "colab_compute_units"),
                        cell["reason"] if cell["value"] is None else "",
                    )
                    for gate, cell in spend.items()
                ),
            ),
            "",
            provenance(spend.values()),
            "",
            "## Missing",
            "",
        )
    )
    for row in rows:
        cells = [(MAIN_COLUMNS[key], cell) for key, cell in row["cells"].items()]
        cells.extend(
            (f"{MAIN_COLUMNS[key]} CI {bound}", cell)
            for key, interval in row["intervals"].items()
            for bound, cell in (("low", interval["low"]), ("high", interval["high"]))
        )
        blanks = blank_cells(cells)
        if row["platform"] is None:
            reason = A100_ABSENT if row["id"] == "a100_adapted_bf16" else NOT_MEASURED
            blanks.append(f"Platform ({reason})")
        if row["scores_platform"] is None:
            blanks.append("Scores platform (no separate platform recorded)")
        if blanks:
            platform = f", {row['platform']}" if row["platform"] else ""
            lines.append(
                f"- **{row['label']} ({row['gate']}{platform})**. " + ". ".join(blanks) + "."
            )
    for label, section in (
        ("Jetson batch 4", summary["jetson_batch_4"]),
        ("Jetson paced soak", summary["jetson_soak"]),
        ("Jetson memory summary", memory),
    ):
        metric_labels = {
            "p50_ms": "p50",
            "p95_ms": "p95",
            "tiles_per_s": "tiles/s",
            "joules_per_tile": "J/tile",
            "model_footprint_gb": "model footprint",
            "tegrastats_ram_rise_gb_max": "maximum tegrastats RAM rise",
        }
        blanks = blank_cells((metric_labels.get(key, key), cell) for key, cell in section.items())
        if blanks:
            lines.append(f"- **{label}**. " + ". ".join(blanks) + ".")
    for spot in spots:
        blanks = blank_cells(
            (
                *((label, spot["cells"][key]) for key, label in SPOT_COLUMNS.items()),
                ("Parity check", spot["check_pass"]),
            )
        )
        if spot["platform"] is None:
            blanks.append(f"Platform (not recorded in {spot['file']})")
        if blanks:
            lines.append(f"- **{spot['file']}**. " + ". ".join(blanks) + ".")
    lines.extend(
        (
            "",
            "## Figures",
            "",
            "- [Macro-F1 versus latency by platform](figures/macro_f1_vs_latency.png)",
            "- [Downlink saved versus missed floods](figures/downlink_vs_missed_floods.png)",
            "- [Jetson latency and energy](figures/jetson_latency_energy.png)",
            "",
        )
    )
    return "\n".join(lines)


def style(ax: Axes) -> None:
    ax.grid(True, color="0.9", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=9)


def f1_latency(rows: Iterable[Row]) -> Figure:
    platforms: dict[str, list[Row]] = defaultdict(list)
    for row in rows:
        if row["platform"] is not None:
            platforms[row["platform"]].append(row)
    width = max(len(platforms), 1)
    fig = Figure(figsize=(4.8 * width, 5.2))
    FigureCanvasAgg(fig)
    fig.suptitle("Macro-F1 on val_eval vs batch-1 p50 latency", fontsize=12)
    if not platforms:
        fig.add_subplot().text(0.5, 0.5, "No paired measurements", ha="center")
    for index, (platform, group) in enumerate(platforms.items(), start=1):
        ax = fig.add_subplot(1, width, index)
        ax.set_title(platform, fontsize=11)
        ax.set_xlabel("p50 latency (ms, log scale)", fontsize=10)
        ax.set_ylabel("Macro-F1", fontsize=10)
        ax.set_ylim(0, 1)
        ax.set_xscale("log")
        style(ax)
        for i, row in enumerate(group):
            x = row["cells"]["p50_ms"]["value"]
            y = row["cells"]["macro_f1"]["value"]
            if x is not None and y is not None:
                ax.scatter(
                    x,
                    y,
                    color=COLOURS[i % len(COLOURS)],
                    marker="D" if row["gate"] == "S3" else "o",
                    edgecolor="black",
                    linewidth=0.6,
                    s=52,
                    label=row["label"].removeprefix("Calibrated triage, ")
                    + (" (calibrated)" if row["gate"] == "S3" else ""),
                )
        if ax.collections:
            ax.legend(loc="upper left", fontsize=8)
        else:
            ax.set_axis_off()
            ax.text(0.5, 0.5, "No paired measurements", transform=ax.transAxes, ha="center")
    fig.tight_layout()
    return fig


def downlink_plot(rows: list[Row]) -> Figure:
    fig = Figure(figsize=(9.5, 5.1))
    FigureCanvasAgg(fig)
    s3, s4 = fig.subplots(1, 2, sharex=True, sharey=True)
    fig.suptitle("Frozen 5% operating points on val_eval", fontsize=12)
    s3.set_ylabel("Downlink saved (%)", fontsize=11)
    policies = (("s0", "S0 policy", "o"), ("two_threshold", "Two thresholds", "s"))
    for ax, gate, title in ((s3, "S3", "S3 recalibrated scores"), (s4, "S4", "S4 raw scores")):
        models = []
        for colour, row in zip(COLOURS, (row for row in rows if row["gate"] == gate), strict=False):
            plotted = False
            for policy_name, _, marker in policies:
                x = row["cells"][f"{policy_name}_missed"]["value"]
                y = row["cells"][f"{policy_name}_saved"]["value"]
                if x is not None and y is not None:
                    ax.scatter(
                        100 * x,
                        100 * y,
                        marker=marker,
                        color=colour,
                        edgecolor="black",
                        linewidth=0.7,
                        s=48,
                    )
                    plotted = True
            if plotted:
                label = row["label"].removeprefix("Raw-score triage, ").removeprefix("Triage, ")
                models.append(
                    Line2D(
                        [],
                        [],
                        color=colour,
                        linewidth=4,
                        label=label.removesuffix(" (S4 fit)").removesuffix(" (S3, recalibrated)"),
                    )
                )
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Missed floods (%)", fontsize=11)
        style(ax)
        if models:
            ax.legend(handles=models, loc="center", fontsize=8)
        else:
            ax.text(0.5, 0.5, "No paired measurements", transform=ax.transAxes, ha="center")
    fig.legend(
        handles=[
            Line2D([], [], marker=marker, color="black", linestyle="", label=label)
            for _, label, marker in policies
        ],
        loc="lower center",
        ncol=len(policies),
        frameon=False,
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    return fig


def jetson_plot(summary: Summary) -> Figure:
    fig = Figure(figsize=(8.5, 4))
    FigureCanvasAgg(fig)
    latency, energy = fig.subplots(1, 2)
    fig.suptitle("Jetson W4A16 latency and energy", fontsize=12)
    b1 = next(row["cells"] for row in summary["rows"] if row["id"] == "jetson_w4a16")
    for ax, title, metrics in (
        (latency, "Latency (ms/request)", (("p50_ms", "p50"), ("p95_ms", "p95"))),
        (energy, "Energy (J/tile)", (("joules_per_tile", "VDD_IN"),)),
    ):
        labels: list[str] = []
        for batch, cells in (("B1", b1), ("B4", summary["jetson_batch_4"])):
            for i, (key, label) in enumerate(metrics):
                x = len(labels)
                labels.append(f"{batch} {label}")
                value = cells[key]["value"]
                if value is not None:
                    ax.bar(x, value, color=COLOURS[i], width=0.64)
                else:
                    ax.text(
                        x,
                        0.03,
                        "pending",
                        transform=ax.get_xaxis_transform(),
                        ha="center",
                        color="0.4",
                        fontsize=8,
                    )
        ax.set_xticks(range(len(labels)), labels)
        ax.set_xlim(-0.5, len(labels) - 0.5)
        ax.set_ylim(bottom=0)
        ax.set_ylabel(title, fontsize=10)
        style(ax)
        if not ax.containers:
            for label in ax.texts:
                label.remove()
            ax.set_yticks([])
            ax.text(0.5, 0.5, "Not yet measured", transform=ax.transAxes, ha="center")
    fig.tight_layout()
    return fig


def committed_evidence() -> tuple[str, list[str], Evidence]:
    root = Path.cwd()
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    listing = subprocess.check_output(
        [
            "git",
            "ls-tree",
            "-r",
            "--name-only",
            "-z",
            commit,
            "--",
            *(f"artifacts/{gate}" for gate in GATE_DIRS),
        ],
        text=True,
    )
    files = sorted(file for file in listing.split("\0") if evidence_path(file))
    tracked = frozenset(files)

    def read(file: str) -> bytes | None:
        if file not in tracked:
            return None
        path = root / file
        if path.resolve() != path:
            raise ValueError(f"symlink in committed evidence path: {file}")
        return read_committed(path)

    return commit, files, Evidence(read)


def write_summary(summary: Summary, output: Path) -> None:
    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    (output / "report.md").write_text(report(summary), encoding="utf-8")
    for name, figure in (
        ("macro_f1_vs_latency", f1_latency(summary["rows"])),
        ("downlink_vs_missed_floods", downlink_plot(summary["rows"])),
        ("jetson_latency_energy", jetson_plot(summary)),
    ):
        figure.savefig(figures / f"{name}.png", dpi=DPI, metadata={"Software": None})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default=OUTPUT, type=Path)
    args = parser.parse_args()
    commit, files, evidence = committed_evidence()
    summary = build_summary(evidence, files, commit)
    write_summary(summary, args.out_dir)
    print(f"Wrote {args.out_dir / 'summary.json'}, report.md and three figures.")
    print("Main-table measurement cells per row")
    for row in summary["rows"]:
        values = row_values(row)
        filled = sum(bool(value) for value in values)
        print(
            f"{row['gate']} {row['label']} [{row['platform'] or '—'}]  "
            f"{filled} filled, {len(values) - filled} blank"
        )


if __name__ == "__main__":
    main()
