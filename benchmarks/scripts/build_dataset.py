"""Build the frozen eo-triage-v1 benchmark from MMFlood (Zenodo 6534637, CC-BY-4.0).

Steps, all deterministic and re-runnable:

1. download `mmflood.zip` anonymously from Zenodo and check its published MD5;
2. extract only `activations.json`, `s1_raw/` (Sentinel-1 VV/VH) and `mask/` (Copernicus EMS flood
   masks). `hydro/` (OpenStreetMap, ODbL) and `DEM/` are never extracted or read;
3. cut every image into non-overlapping 256 x 256 tiles and label each with the pre-registered rule
   in `eo_triage.data.taxonomy`;
4. assign whole countries to `train_adapt` / `cal_fit` / `val_eval` (`eo_triage.data.splits`),
   keep at most `PER_IMAGE_CAP` tiles per image and `SPLIT_CAPS` tiles per split, both by salted
   hash order (uniform, prevalence-preserving);
5. write the tiles (linear float32 VV/VH `.npy`) and per-split JSONL records under `--root`, and the
   lockfile `benchmarks/frozen/eo-triage-v1.lock.json` in the repository.

Usage (workstation):

    uv run --extra data python benchmarks/scripts/build_dataset.py \
        --root /data/eo-nonrgb-vlm-triage/datasets/mmflood
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import subprocess
import sys
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import rasterio

from eo_triage.data import taxonomy
from eo_triage.data.sar import valid_mask
from eo_triage.data.splits import (
    SALT,
    SPLITS,
    assert_no_leakage,
    assign_groups,
    country_groups,
    hash_rank,
)
from eo_triage.provenance import command_line, git_commit, sha256_file

ZENODO_RECORD = 6534637
ZIP_URL = f"https://zenodo.org/api/records/{ZENODO_RECORD}/files/mmflood.zip/content"
ZIP_MD5 = "2817eb94107f1c96ef68d843010bdf97"
ZIP_SIZE = 11256598941
LAYERS = ("s1_raw", "mask")

VAL_FRACTION = 0.20
CAL_FRACTION = 0.15
PER_IMAGE_CAP = 24
SPLIT_CAPS = {"train_adapt": 8000, "cal_fit": 1000, "val_eval": 1500}
VERSION = "eo-triage-v1"
LOCK = Path("benchmarks/frozen") / f"{VERSION}.lock.json"


def md5_file(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def download(root: Path) -> Path:
    target = root / "download" / "mmflood.zip"
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists() or target.stat().st_size != ZIP_SIZE:
        partial = target.with_suffix(".zip.part")
        print(f"downloading {ZIP_URL}", file=sys.stderr)
        with urllib.request.urlopen(ZIP_URL, timeout=120) as response, partial.open("wb") as out:
            while block := response.read(1 << 22):
                out.write(block)
        partial.rename(target)
    if md5_file(target) != ZIP_MD5:
        raise ValueError(f"{target} does not match the published MD5 {ZIP_MD5}")
    return target


def extract(archive: Path, root: Path) -> tuple[Path, Path]:
    """Extract activations.json and the two allowed layers; return (activations.json, scenes dir).

    The archive is Deflate64-compressed (zip method 9), which Python's `zipfile` cannot read, so
    Info-ZIP `unzip` (built with Deflate64 support) extracts it, restricted to the allowed layers.
    """
    out = root / "raw"
    marker = out / ".extracted"
    patterns = ["activations.json", *(f"mmflood/*/{layer}/*.tif" for layer in LAYERS)]
    if not marker.exists():
        out.mkdir(parents=True, exist_ok=True)
        subprocess.run(["unzip", "-q", "-o", str(archive), *patterns, "-d", str(out)], check=True)
        if any(out.rglob("hydro")) or any(out.rglob("DEM")):
            raise RuntimeError("excluded layers were extracted")
        members = sorted(str(p.relative_to(out)) for p in out.rglob("*") if p.is_file())
        marker.write_text("\n".join(m for m in members if m != ".extracted") + "\n")
    return out / "activations.json", out / "mmflood"


def read_raster(path: Path) -> tuple[np.ndarray[Any, Any], dict[str, str]]:
    with rasterio.open(path) as src:
        return src.read(), dict(src.tags())


def tile_candidates(
    scenes_dir: Path, meta: dict[str, Any]
) -> tuple[list[dict[str, Any]], Counter[str]]:
    """Every labelled 256 x 256 tile, without pixel data; and counts of left-out tiles by reason."""
    tile = taxonomy.TILE
    rows: list[dict[str, Any]] = []
    excluded: Counter[str] = Counter()
    groups = country_groups(str(v["country"]) for v in meta.values())
    for scene in sorted(p for p in scenes_dir.iterdir() if p.is_dir()):
        event = scene.name.split("-")[0]
        country = str(meta[event]["country"])
        group = groups[country]
        for sar_path in sorted((scene / "s1_raw").glob("*.tif")):
            mask_path = scene / "mask" / sar_path.name
            sar, tags = read_raster(sar_path)
            mask, _ = read_raster(mask_path)
            if sar.shape[0] != 2 or mask.shape[1:] != sar.shape[1:]:
                raise ValueError(f"unexpected shapes {sar.shape} / {mask.shape} for {sar_path}")
            valid = valid_mask(sar)
            flood = mask[0] == 1
            height, width = valid.shape
            for r in range(height // tile):
                for c in range(width // tile):
                    window = (slice(r * tile, (r + 1) * tile), slice(c * tile, (c + 1) * tile))
                    v = valid[window]
                    n_valid = int(v.sum())
                    valid_fraction = n_valid / float(tile * tile)
                    flood_fraction = float((flood[window] & v).sum()) / n_valid if n_valid else 0.0
                    decision = taxonomy.label_tile(valid_fraction, flood_fraction)
                    if decision.label is None:
                        excluded[decision.reason] += 1
                        continue
                    rows.append(
                        {
                            "sample_id": f"{sar_path.stem}_r{r:02d}_c{c:02d}",
                            "image_id": sar_path.stem,
                            "scene_id": scene.name,
                            "event_id": event,
                            "scene_group_id": group,
                            "country": country,
                            "row": r,
                            "col": c,
                            "valid_fraction": round(valid_fraction, 6),
                            "flood_fraction": round(flood_fraction, 6),
                            "label": decision.label,
                            "label_name": taxonomy.CLASSES[decision.label],
                            "acquisition_date": tags.get("acquisition_date"),
                            "event_date": tags.get("event_date"),
                        }
                    )
    return rows, excluded


def select(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, str]]:
    by_image: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_image[row["image_id"]].append(row)
    capped = [
        row
        for image_rows in by_image.values()
        for row in sorted(image_rows, key=lambda x: hash_rank(x["sample_id"]))[:PER_IMAGE_CAP]
    ]
    per_group = Counter(row["scene_group_id"] for row in capped)
    assignment = assign_groups(per_group, val_fraction=VAL_FRACTION, cal_fraction=CAL_FRACTION)
    chosen: list[dict[str, Any]] = []
    for split in SPLITS:
        pool = [row for row in capped if assignment[row["scene_group_id"]] == split]
        pool.sort(key=lambda x: hash_rank(x["sample_id"]))
        for row in pool[: SPLIT_CAPS[split]]:
            chosen.append({**row, "split": split})
    return chosen, assignment


def write_tiles(scenes_dir: Path, rows: list[dict[str, Any]], root: Path) -> None:
    tile = taxonomy.TILE
    tiles = root / VERSION / "tiles"
    tiles.mkdir(parents=True, exist_ok=True)
    by_image: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_image[row["scene_id"], row["image_id"]].append(row)
    for (scene, image), image_rows in sorted(by_image.items()):
        sar, _ = read_raster(scenes_dir / scene / "s1_raw" / f"{image}.tif")
        for row in image_rows:
            r, c = row["row"], row["col"]
            data = np.ascontiguousarray(
                sar[:, r * tile : (r + 1) * tile, c * tile : (c + 1) * tile], dtype=np.float32
            )
            buffer = io.BytesIO()
            np.save(buffer, data, allow_pickle=False)
            path = tiles / f"{row['sample_id']}.npy"
            path.write_bytes(buffer.getvalue())
            row["tile_relpath"] = f"tiles/{path.name}"
            row["file_sha256"] = hashlib.sha256(buffer.getvalue()).hexdigest()
            row["raw_bytes"] = taxonomy.RAW_TILE_BYTES


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--lock", type=Path, default=LOCK)
    args = parser.parse_args()

    archive = download(args.root)
    meta_path, scenes_dir = extract(archive, args.root)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    rows, excluded = tile_candidates(scenes_dir, meta)
    chosen, assignment = select(rows)
    write_tiles(scenes_dir, chosen, args.root)

    # Exact duplicate tiles may occur where scenes overlap; drop all copies of a duplicated hash.
    counts = Counter(row["file_sha256"] for row in chosen)
    duplicates = {sha for sha, n in counts.items() if n > 1}
    chosen = [row for row in chosen if row["file_sha256"] not in duplicates]
    assert_no_leakage(chosen)

    out = args.root / VERSION
    splits: dict[str, Any] = {}
    for split in SPLITS:
        records = sorted((r for r in chosen if r["split"] == split), key=lambda r: r["sample_id"])
        path = out / f"{split}.jsonl"
        path.write_text(
            "".join(json.dumps(r, sort_keys=True) + "\n" for r in records), encoding="utf-8"
        )
        labels = Counter(r["label_name"] for r in records)
        splits[split] = {
            "count": len(records),
            "records_sha256": sha256_file(path),
            "class_counts": {name: labels.get(name, 0) for name in taxonomy.CLASSES},
            "hazard_count": sum(1 for r in records if r["label"] in taxonomy.HAZARD),
            "groups": sorted({r["scene_group_id"] for r in records}),
            "events": sorted({r["event_id"] for r in records}),
            "samples": [
                [r["sample_id"], r["file_sha256"], r["scene_group_id"], r["event_id"], r["label"]]
                for r in records
            ],
        }
    lock = {
        "version": VERSION,
        "source": {
            "name": "MMFlood",
            "zenodo_record": ZENODO_RECORD,
            "url": ZIP_URL,
            "md5": ZIP_MD5,
            "size_bytes": ZIP_SIZE,
            "licence": "CC-BY-4.0",
            "layers_used": list(LAYERS),
            "layers_not_used": ["hydro (OpenStreetMap, ODbL)", "DEM"],
        },
        "rule": {
            "tile": taxonomy.TILE,
            "bands": list(taxonomy.BANDS),
            "classes": list(taxonomy.CLASSES),
            "hazard_classes": list(taxonomy.HAZARD),
            "min_valid_fraction": taxonomy.MIN_VALID_FRACTION,
            "no_flood_below": taxonomy.NO_FLOOD_BELOW,
            "minor_from": taxonomy.MINOR_FROM,
            "major_from": taxonomy.MAJOR_FROM,
            "raw_tile_bytes": taxonomy.RAW_TILE_BYTES,
            "salt": SALT,
            "val_fraction": VAL_FRACTION,
            "cal_fraction": CAL_FRACTION,
            "per_image_cap": PER_IMAGE_CAP,
            "split_caps": SPLIT_CAPS,
            "group_key": (
                "connected components of countries co-occurring in one event (activations.json)"
            ),
        },
        "candidates": {
            "labelled_tiles": len(rows),
            "excluded_by_reason": dict(sorted(excluded.items())),
            "duplicate_hashes_dropped": len(duplicates),
            "group_assignment": dict(sorted(assignment.items())),
        },
        "splits": splits,
        "provenance": {"git_commit": git_commit(Path(".")), "command": command_line()},
    }
    args.lock.parent.mkdir(parents=True, exist_ok=True)
    args.lock.write_text(json.dumps(lock, indent=1, sort_keys=False) + "\n", encoding="utf-8")
    for split in SPLITS:
        s = splits[split]
        print(split, s["count"], s["class_counts"], "groups", len(s["groups"]), file=sys.stderr)


if __name__ == "__main__":
    main()
