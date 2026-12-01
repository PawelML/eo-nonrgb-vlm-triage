"""The zero-shot triage prompt, fixed in ADR-0001 before any model output on `cal_fit` or `val_eval`
was seen. Options are in `taxonomy.CLASSES` order. Changing this text changes the benchmark row: it
needs a new row name and an ADR entry, never a silent edit.
"""

from __future__ import annotations

from eo_triage.data import sar, taxonomy

PROMPT_VERSION = "triage-prompt-v1"

STATE = (
    "On-board triage of one Sentinel-1 C-band synthetic aperture radar (SAR) tile, "
    "5.12 km x 5.12 km at 20 m resolution, shown as a false-colour composite: "
    f"red = VV backscatter ({sar.VV_DB_RANGE[0]:g} to {sar.VV_DB_RANGE[1]:g} dB), "
    f"green = VH backscatter ({sar.VH_DB_RANGE[0]:g} to {sar.VH_DB_RANGE[1]:g} dB), "
    f"blue = VV/VH ratio ({sar.RATIO_DB_RANGE[0]:g} to {sar.RATIO_DB_RANGE[1]:g} dB). "
    "Smooth open water reflects the radar pulse away from the satellite and appears very dark; "
    "black pixels have no data."
)

INSTRUCTIONS = (
    "How much of this tile is covered by flood water (water outside the usual rivers, lakes "
    "and sea)?"
)

OPTIONS = (
    "no flood water (less than 0.5% of the tile)",
    "minor flooding (2% to 20% of the tile)",
    "major flooding (20% of the tile or more)",
)

assert len(OPTIONS) == len(taxonomy.CLASSES)
