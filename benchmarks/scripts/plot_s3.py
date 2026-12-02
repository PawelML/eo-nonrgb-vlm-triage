"""Gate S3 figures from the frozen `val_eval` probabilities. Nothing is fitted or re-scored here.

Reads `artifacts/s3/s3_eval.json` and the probability file it names, refuses to run if that file's
SHA-256 differs from the recorded one, and recomputes every plotted operating point and ECE from the
probabilities. Any mismatch with the scored artifact stops the run. Writes to `artifacts/s3/plots/`:

- `pareto_val_eval.png`: downlink saved vs missed floods, recalibrated variant, frozen 5% points.
- `reliability_val_eval.png`: reliability diagrams (15 uniform bins), raw vs recalibrated.
- `escalation_val_eval.png`: discard / alert / raw tile counts per true class at the 5% points.
- `plots.json`: gate, provenance and input digests.

    uv run --no-sync python benchmarks/scripts/plot_s3.py
"""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import numpy.typing as npt
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from eo_triage.data import taxonomy
from eo_triage.eval import downlink, scoring, two_threshold
from eo_triage.provenance import command_line, git_commit, portable, sha256_file

S3_EVAL = Path("artifacts/s3/s3_eval.json")
DEFAULT_OUT_DIR = Path("artifacts/s3/plots")
DATA_ROOT = Path("/data/eo-nonrgb-vlm-triage")
VARIANT = "recalibrated"
PRIMARY_KEY = "0.05/clopper_pearson"
TWO_THRESHOLD_KEY = "0.05"
DPI = 150
TOLERANCE = 1e-9
N_BINS = 15

CURVE_ROWS = ("adapted_bf16", "vllm_w4a16", "l4_vllm_fp8", "cnn", "spectral", "unadapted_bf16")
PANEL_ROWS = ("adapted_bf16", "vllm_w4a16", "l4_vllm_fp8")
DISPLAY = {
    "adapted_bf16": "adapted BF16 (LoRA)",
    "vllm_w4a16": "vLLM W4A16",
    "l4_vllm_fp8": "L4 vLLM FP8",
    "cnn": "CNN (ResNet-18)",
    "spectral": "spectral logistic",
    "unadapted_bf16": "unadapted BF16 zero-shot",
}
COLOURS = {
    "adapted_bf16": "#0072B2",
    "vllm_w4a16": "#009E73",
    "l4_vllm_fp8": "#D55E00",
    "cnn": "#CC79A7",
    "spectral": "#E69F00",
    "unadapted_bf16": "#555555",
}

DISCARD, ALERT, RAW = 0, 1, 2
ACTIONS = ("discard", "alert", "raw")
ACTION_COLOURS = {"discard": "#B0B0B0", "alert": "#D55E00", "raw": "#0072B2"}
POINT_KEYS = ("downlink_saved", "missed_hazard_rate", "false_alert_rate", "escalation_rate")

Array = npt.NDArray[np.float64]
Policy = Literal["primary", "two_threshold"]


@dataclass(frozen=True)
class Bin:
    confidence: float
    accuracy: float
    count: int


def action_codes(probs: Array, policy: Policy, taus: Sequence[float]) -> npt.NDArray[np.int64]:
    """Per-tile action codes (0 discard, 1 alert, 2 raw), following the frozen policy rules.

    ``primary``: raw when the top confidence is below ``tau``; otherwise alert when the argmax is a
    hazard class, else discard. ``two_threshold``: discard when ``P(clear) >= tau_discard``;
    otherwise alert when ``P(hazard) >= tau_alert``; otherwise raw. A threshold equal to
    ``nextafter(1.0, 2.0)`` never fires, because no probability reaches it.
    """
    hazard = np.asarray(taxonomy.HAZARD, dtype=np.int64)
    if policy == "primary":
        if len(taus) != 1:
            raise ValueError("the primary policy takes exactly one tau")
        escalate = np.max(probs, axis=1) < taus[0]
        alert = np.isin(np.argmax(probs, axis=1), hazard)
        codes = np.where(alert, ALERT, DISCARD)
        return np.where(escalate, RAW, codes).astype(np.int64)
    if policy == "two_threshold":
        if len(taus) != 2:
            raise ValueError("the two-threshold policy takes (tau_discard, tau_alert)")
        tau_discard, tau_alert = taus
        clear = np.setdiff1d(np.arange(probs.shape[1], dtype=np.int64), hazard)
        discard = np.sum(probs[:, clear], axis=1) >= tau_discard
        alert = ~discard & (np.sum(probs[:, hazard], axis=1) >= tau_alert)
        return np.where(discard, DISCARD, np.where(alert, ALERT, RAW)).astype(np.int64)
    raise ValueError(f"unknown policy {policy!r}")


def action_counts(
    probs: Array, labels: npt.ArrayLike, policy: Policy, taus: Sequence[float]
) -> dict[int, dict[str, int]]:
    """Tile counts per true class (outer key) and action (inner key)."""
    y = np.asarray(labels, dtype=np.int64)
    if probs.ndim != 2 or probs.shape[1] != len(taxonomy.CLASSES) or y.shape != (probs.shape[0],):
        raise ValueError("probs must be (N, 3) and labels (N,)")
    codes = action_codes(probs, policy, taus)
    return {
        cls: {
            action: int(np.count_nonzero((y == cls) & (codes == code)))
            for code, action in enumerate(ACTIONS)
        }
        for cls in range(len(taxonomy.CLASSES))
    }


def saved_from_counts(counts: Mapping[int, Mapping[str, int]], n: int) -> float:
    """Downlink saved from action counts, with the byte model of ``eo_triage.eval.downlink``."""
    totals = {a: sum(row[a] for row in counts.values()) for a in ACTIONS}
    transmitted = (
        downlink.DISCARD_BYTES * totals["discard"]
        + downlink.ALERT_BYTES * totals["alert"]
        + taxonomy.RAW_TILE_BYTES * totals["raw"]
    )
    return 1.0 - transmitted / (n * taxonomy.RAW_TILE_BYTES)


def reliability_bins(probs: Array, labels: npt.ArrayLike, n_bins: int = N_BINS) -> list[Bin]:
    """Non-empty uniform-width bins on the max probability, binned as in ``metrics.ece``."""
    y = np.asarray(labels, dtype=np.int64)
    confidence = np.max(probs, axis=1)
    correct = (np.argmax(probs, axis=1) == y).astype(np.float64)
    edges = np.arange(1, n_bins + 1, dtype=np.float64) / n_bins
    ids = np.searchsorted(edges, confidence, side="left")
    bins: list[Bin] = []
    for k in range(n_bins):
        mask = ids == k
        if np.any(mask):
            bins.append(
                Bin(
                    confidence=float(np.mean(confidence[mask])),
                    accuracy=float(np.mean(correct[mask])),
                    count=int(np.count_nonzero(mask)),
                )
            )
    return bins


def uniform_ece(bins: Sequence[Bin], n: int) -> float:
    return sum(b.count * abs(b.accuracy - b.confidence) for b in bins) / n


def resolve_probs_path(recorded: str) -> Path:
    path = Path(os.path.expanduser(recorded))
    return path if path.is_absolute() else DATA_ROOT / path


def load_probs(path: Path) -> tuple[npt.NDArray[np.int64], dict[str, Array]]:
    with np.load(path) as archive:
        labels = np.asarray(archive["labels"], dtype=np.int64)
        probs = {
            key: np.asarray(archive[key], dtype=np.float64)
            for key in archive.files
            if key not in ("labels", "events")
        }
    return labels, probs


def _same(name: str, recomputed: Mapping[str, float], recorded: Mapping[str, Any]) -> None:
    for key in POINT_KEYS:
        got, want = float(recomputed[key]), float(recorded[key])
        if abs(got - want) > TOLERANCE:
            raise ValueError(f"{name}: {key} recomputed {got} != recorded {want}")


def check_against_artifact(
    artifact: Mapping[str, Any],
    labels: npt.NDArray[np.int64],
    probs: Mapping[str, Array],
) -> None:
    """Recompute every plotted number from the probabilities and compare with the artifact."""
    n = len(labels)
    for row in sorted(set(CURVE_ROWS) | set(PANEL_ROWS)):
        p = probs[f"{row}__{VARIANT}"]
        variant = artifact["rows"][row]["variants"][VARIANT]
        primary = variant["primary_policy"][PRIMARY_KEY]
        tau = float(primary["tau"])
        point = downlink.operating_point(p, labels, scoring.raw_bytes(n), taxonomy.HAZARD, tau)
        _same(f"{row} primary", vars(point), primary["val_eval"])
        two = variant["two_threshold_policy"][TWO_THRESHOLD_KEY]
        pair = (float(two["tau_discard"]), float(two["tau_alert"]))
        two_point = two_threshold.two_threshold_point(
            p, labels, scoring.raw_bytes(n), taxonomy.HAZARD, *pair
        )
        _same(f"{row} two-threshold", vars(two_point), two["val_eval"])
        if row in PANEL_ROWS:
            ece = uniform_ece(reliability_bins(p, labels), n)
            recorded_ece = float(variant["metrics"]["ece_uniform"])
            if abs(ece - recorded_ece) > TOLERANCE:
                raise ValueError(f"{row}: ECE recomputed {ece} != recorded {recorded_ece}")
            raw_p = probs[f"{row}__raw"]
            raw_ece = uniform_ece(reliability_bins(raw_p, labels), n)
            recorded_raw = float(artifact["rows"][row]["variants"]["raw"]["metrics"]["ece_uniform"])
            if abs(raw_ece - recorded_raw) > TOLERANCE:
                raise ValueError(f"{row}: raw ECE recomputed {raw_ece} != recorded {recorded_raw}")


def plot_pareto(
    artifact: Mapping[str, Any], labels: npt.NDArray[np.int64], probs: Mapping[str, Array]
) -> Figure:
    n = len(labels)
    cap = float(artifact["pre_registration"]["primary_cap"])
    target = float(artifact["pre_registration"]["downlink_target"])
    false_cap = float(artifact["two_threshold_pre_registration"]["false_alert_cap"])
    fig = Figure(figsize=(9.5, 7.0))
    FigureCanvasAgg(fig)
    ax = fig.add_subplot()
    for row in CURVE_ROWS:
        colour = COLOURS[row]
        curve = downlink.pareto_sweep(
            probs[f"{row}__{VARIANT}"], labels, scoring.raw_bytes(n), taxonomy.HAZARD
        )
        ax.plot(
            [100 * pt.missed_hazard_rate for pt in curve],
            [100 * pt.downlink_saved for pt in curve],
            color=colour,
            linewidth=2.0,
            zorder=2,
        )
        variant = artifact["rows"][row]["variants"][VARIANT]
        primary = variant["primary_policy"][PRIMARY_KEY]["val_eval"]
        two = variant["two_threshold_policy"][TWO_THRESHOLD_KEY]["val_eval"]
        ax.scatter(
            100 * primary["missed_hazard_rate"],
            100 * primary["downlink_saved"],
            marker="o",
            s=80,
            color=colour,
            edgecolor="black",
            linewidth=0.8,
            zorder=4,
        )
        ax.scatter(
            100 * two["missed_hazard_rate"],
            100 * two["downlink_saved"],
            marker="s",
            s=80,
            color=colour,
            edgecolor="black",
            linewidth=0.8,
            zorder=4,
        )
    ax.axvline(100 * cap, linestyle="--", color="0.25", linewidth=1.2)
    ax.axhline(100 * target, linestyle="--", color="0.25", linewidth=1.2)
    ax.text(
        100 * cap + 0.15,
        98,
        f"{100 * cap:.0f}% missed-flood cap",
        fontsize=10,
        rotation=90,
        va="top",
    )
    ax.annotate(
        "squares of adapted BF16, vLLM W4A16 and L4 vLLM FP8 overlap",
        xy=(1.8, 54),
        xytext=(5.4, 72),
        fontsize=9,
        arrowprops={"arrowstyle": "-", "color": "0.3", "linewidth": 0.8},
    )
    ax.annotate(
        "circles of the same three rows overlap",
        xy=(1.7, 22.5),
        xytext=(2.6, 2.5),
        fontsize=9,
        arrowprops={"arrowstyle": "-", "color": "0.3", "linewidth": 0.8},
    )
    ax.text(19.8, 100 * target + 1.0, f"{100 * target:.0f}% target", ha="right", fontsize=10)
    ax.set_xlim(0, 20)
    ax.set_ylim(0, 100)
    ax.set_xlabel("missed-hazard rate (%)  (lower is safer)", fontsize=11)
    ax.set_ylabel("downlink saved (%)  (higher is better)", fontsize=11)
    ax.tick_params(labelsize=10)
    ax.grid(True, color="0.9", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_title(
        "Downlink saved vs missed floods (val_eval, frozen thresholds from cal_fit)", fontsize=12
    )
    handles: list[Any] = [
        Line2D([], [], color=COLOURS[r], linewidth=2.0, label=DISPLAY[r]) for r in CURVE_ROWS
    ]
    handles += [
        Line2D(
            [],
            [],
            marker="o",
            linestyle="",
            markersize=8,
            markerfacecolor="white",
            markeredgecolor="black",
            label="circle: primary S0 policy, 5% (Clopper-Pearson)",
        ),
        Line2D(
            [],
            [],
            marker="s",
            linestyle="",
            markersize=8,
            markerfacecolor="white",
            markeredgecolor="black",
            label=f"square: two-threshold policy, 5% cap, {100 * false_cap:.0f}% false-alarm cap",
        ),
    ]
    ax.legend(handles=handles, loc="lower right", fontsize=9, framealpha=0.95)
    fig.tight_layout()
    return fig


def plot_reliability(
    artifact: Mapping[str, Any], labels: npt.NDArray[np.int64], probs: Mapping[str, Array]
) -> Figure:
    n = len(labels)
    fig = Figure(figsize=(15.0, 5.4))
    FigureCanvasAgg(fig)
    for col, row in enumerate(PANEL_ROWS):
        ax = fig.add_subplot(1, len(PANEL_ROWS), col + 1)
        ax.plot([0, 1], [0, 1], linestyle=":", color="0.3", linewidth=1.2, label="perfect")
        eces: list[str] = []
        for variant, style in (("raw", "o"), (VARIANT, "s")):
            bins = reliability_bins(probs[f"{row}__{variant}"], labels)
            ece = uniform_ece(bins, n)
            eces.append(f"{variant} {ece:.3f}")
            ax.plot(
                [b.confidence for b in bins],
                [b.accuracy for b in bins],
                marker=style,
                markersize=7,
                linewidth=1.5,
                linestyle="-" if variant == VARIANT else "--",
                color=COLOURS[row] if variant == VARIANT else "0.45",
                markerfacecolor=COLOURS[row] if variant == VARIANT else "white",
                label=f"{variant} (ECE {ece:.3f})",
            )
            recorded = float(artifact["rows"][row]["variants"][variant]["metrics"]["ece_uniform"])
            if abs(recorded - ece) > TOLERANCE:
                raise ValueError(f"{row} {variant}: ECE mismatch")
        ax.set_title(f"{DISPLAY[row]}\nECE uniform: {eces[0]}, {eces[1]}", fontsize=11)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("mean confidence (max probability)", fontsize=10)
        ax.set_ylabel("accuracy", fontsize=10)
        ax.tick_params(labelsize=9)
        ax.grid(True, color="0.92", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.legend(fontsize=9, loc="upper left")
    fig.suptitle("Reliability on val_eval (15 uniform bins, non-empty bins only)", fontsize=12)
    fig.tight_layout()
    return fig


def plot_escalation(
    artifact: Mapping[str, Any], labels: npt.NDArray[np.int64], probs: Mapping[str, Array]
) -> Figure:
    n = len(labels)
    fig = Figure(figsize=(15.0, 8.6))
    FigureCanvasAgg(fig)
    axes = fig.subplots(2, len(PANEL_ROWS))
    names = taxonomy.CLASSES
    for col, row in enumerate(PANEL_ROWS):
        variant = artifact["rows"][row]["variants"][VARIANT]
        primary_tau = float(variant["primary_policy"][PRIMARY_KEY]["tau"])
        two = variant["two_threshold_policy"][TWO_THRESHOLD_KEY]
        pair = (float(two["tau_discard"]), float(two["tau_alert"]))
        settings: tuple[tuple[Policy, tuple[float, ...], str, str], ...] = (
            ("primary", (primary_tau,), PRIMARY_KEY, f"primary S0, tau={primary_tau:.3f}"),
            (
                "two_threshold",
                pair,
                TWO_THRESHOLD_KEY,
                f"two-threshold, tau_d={pair[0]:.3f}, tau_a={pair[1]:.3f}",
            ),
        )
        for r, (policy, taus, key, title) in enumerate(settings):
            counts = action_counts(probs[f"{row}__{VARIANT}"], labels, policy, taus)
            saved = saved_from_counts(counts, n)
            section = "primary_policy" if policy == "primary" else "two_threshold_policy"
            recorded = float(variant[section][key]["val_eval"]["downlink_saved"])
            if abs(saved - recorded) > TOLERANCE:
                raise ValueError(f"{row} {policy}: saved from counts {saved} != {recorded}")
            ax = axes[r][col]
            y_pos = np.arange(len(names))[::-1]
            totals = [sum(counts[c].values()) for c in range(len(names))]
            left = np.zeros(len(names))
            for action in ACTIONS:
                values = np.array([counts[c][action] for c in range(len(names))], dtype=float)
                ax.barh(
                    y_pos,
                    values,
                    left=left,
                    color=ACTION_COLOURS[action],
                    edgecolor="white",
                    linewidth=0.8,
                    height=0.62,
                )
                for yp, lft, val in zip(y_pos, left, values, strict=True):
                    if val >= 0.04 * n:
                        ax.text(
                            lft + val / 2,
                            yp,
                            f"{int(val)}",
                            ha="center",
                            va="center",
                            fontsize=9,
                            color="black" if action == "discard" else "white",
                        )
                left = left + values
            ax.set_yticks(
                y_pos,
                [f"{names[c]}\n(n={totals[c]})" for c in range(len(names))],
                fontsize=9,
            )
            ax.set_xlim(0, 1.05 * max(totals))
            ax.tick_params(axis="x", labelsize=9)
            ax.set_title(f"{DISPLAY[row]}\n{title}\ndownlink saved {100 * saved:.1f}%", fontsize=10)
            if r == len(settings) - 1:
                ax.set_xlabel(f"tiles (val_eval, n={n})", fontsize=10)
    handles = [Patch(color=ACTION_COLOURS[a], label=a) for a in ACTIONS]
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=3,
        fontsize=10,
        title="triage action (recalibrated variant, frozen 5% operating points)",
        title_fontsize=10,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    return fig


def save(fig: Figure, path: Path) -> None:
    fig.savefig(path, dpi=DPI, metadata={"Software": None})


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()
    commit = git_commit(Path("."))  # before any figure is written, which would mark the tree dirty

    artifact: dict[str, Any] = json.loads(S3_EVAL.read_text(encoding="utf-8"))
    recorded = artifact["val_eval_probs"]
    probs_path = resolve_probs_path(str(recorded["path"]))
    if not probs_path.is_file():
        raise SystemExit(f"missing val_eval probabilities: {probs_path}")
    digest = sha256_file(probs_path)
    if digest != recorded["sha256"]:
        raise SystemExit(f"{probs_path} sha256 {digest} != recorded {recorded['sha256']}")
    labels, probs = load_probs(probs_path)
    check_against_artifact(artifact, labels, probs)

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    figures = {
        "pareto_val_eval.png": plot_pareto(artifact, labels, probs),
        "reliability_val_eval.png": plot_reliability(artifact, labels, probs),
        "escalation_val_eval.png": plot_escalation(artifact, labels, probs),
    }
    for name, fig in figures.items():
        save(fig, out_dir / name)

    summary = {
        "gate": "S3",
        "git_commit": commit,
        "command": command_line(),
        "inputs": {
            str(S3_EVAL): sha256_file(S3_EVAL),
            portable(str(probs_path)): digest,
        },
        "figures": list(figures),
    }
    (out_dir / "plots.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    for name in figures:
        print(out_dir / name)
    print(out_dir / "plots.json")


if __name__ == "__main__":
    main()
