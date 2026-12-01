"""Triage taxonomy, tile labelling rule and raw-tile byte model (pre-registered in ADR-0001).

These constants are fixed before any model reads `cal_fit` or `val_eval`. Changing one changes the
benchmark: it needs a new lockfile version and an ADR, never a silent edit.
"""

from __future__ import annotations

from dataclasses import dataclass

TILE = 256
"""Tile edge in pixels. MMFlood rasters are 20 m, so a tile covers 5.12 km x 5.12 km."""

BANDS = ("VV", "VH")

RAW_BYTES_PER_SAMPLE = 2
"""Bytes per band sample in the simulated on-board payload (16-bit, as Sentinel-1 GRD DNs)."""

RAW_TILE_BYTES = TILE * TILE * len(BANDS) * RAW_BYTES_PER_SAMPLE
"""Raw payload of one tile: 256 x 256 x 2 bands x 2 bytes = 262,144 bytes (same for every tile)."""

CLASSES = ("no_flood", "minor_flood", "major_flood")
"""Ground-truth classes, in option order. Index 0 is nominal; indices 1 and 2 are hazards."""

HAZARD = (1, 2)
NOMINAL = (0,)

MIN_VALID_FRACTION = 0.90
"""Tiles with less valid SAR coverage (swath edge, no-data) are not part of the benchmark."""

NO_FLOOD_BELOW = 0.005
"""Flood fraction below 0.5% of valid pixels: `no_flood`."""

MINOR_FROM = 0.02
"""Flood fraction from 2% (inclusive): `minor_flood`; fractions in [0.5%, 2%) are left out."""

MAJOR_FROM = 0.20
"""Flood fraction from 20% (inclusive): `major_flood`."""


@dataclass(frozen=True)
class TileLabel:
    label: int | None
    """Class index, or None when the tile is left out."""
    reason: str
    """`ok`, `low_valid_fraction` or `ambiguous_flood_fraction`."""


def label_tile(valid_fraction: float, flood_fraction: float) -> TileLabel:
    """Apply the pre-registered rule to one tile's valid and flooded fractions (both in [0, 1])."""
    if not (0.0 <= valid_fraction <= 1.0 and 0.0 <= flood_fraction <= 1.0):
        raise ValueError("fractions must be in [0, 1]")
    if valid_fraction < MIN_VALID_FRACTION:
        return TileLabel(None, "low_valid_fraction")
    if flood_fraction < NO_FLOOD_BELOW:
        return TileLabel(0, "ok")
    if flood_fraction < MINOR_FROM:
        return TileLabel(None, "ambiguous_flood_fraction")
    if flood_fraction < MAJOR_FROM:
        return TileLabel(1, "ok")
    return TileLabel(2, "ok")
