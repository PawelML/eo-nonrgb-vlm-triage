# Copied from basal-omni-inference-opt benchmarks/scripts/build_vocab_map.py (commit e292235), Apache-2.0; adapted for S4.  # noqa: E501
"""Build the reduced output vocabulary for the Jetson engine: basal's 255 option codes.

basal reads one score per option code at the answer position. The code token IDs depend
only on the tokenizer, the prompt format and the answer prefill, not on the decision, so
they are computed from a neutral probe prompt (``basal.prompt.letter_ids``). The engine's
LM head is cut to exactly these rows (TensorRT-Edge-LLM ``--reduced-vocab-dir``), entry
``k`` being code ``k``. A softmax over a decision's first ``n`` entries equals the softmax
over its options in the full vocabulary, so the option probabilities are unchanged.

Every frozen tile's option token IDs (captured from the eager server by
``prepare_jetson_inputs.py``) must equal the first three codes; the board runner checks it again.
Run in the main environment with the ``server`` extra.
"""

from __future__ import annotations

import argparse
import importlib
import json
from datetime import datetime, timezone
from pathlib import Path

import torch

from eo_triage.platform import require_platform
from eo_triage.provenance import command_line, git_commit
from eo_triage.provenance import sha256_file as sha256
from eo_triage.vlm.prompt import OPTIONS

PROBE = ("Probe state.", "Probe question?", ["first", "second"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="directory for vocab_map")
    parser.add_argument("--artifact", type=Path, help="record JSON to write")
    args = parser.parse_args()
    require_platform("rtx3090_server")
    prompt = importlib.import_module("basal.prompt")
    save_file = importlib.import_module("safetensors.torch").save_file
    tok = importlib.import_module("transformers").AutoTokenizer.from_pretrained(args.model)

    text = prompt.render(tok, *PROBE, lang="en", fmt=2)
    codes = prompt.FORMATS[2]["codes"]
    ids = prompt.letter_ids(tok, text, len(codes), 2)
    if ids is None or len(set(ids)) != len(codes):
        raise RuntimeError("an option code is not a single distinct token at the answer position")
    if len(OPTIONS) > len(ids):
        raise RuntimeError("the triage prompt has more options than codes")

    args.output.mkdir(parents=True, exist_ok=True)
    vocab_map = torch.tensor(ids, dtype=torch.int32)
    save_file({"vocab_map": vocab_map}, str(args.output / "vocab_map.safetensors"))
    info = {"vocab_size": len(tok), "reduced_vocab_size": len(ids), "method": "basal_codes"}
    (args.output / "vocab_info.json").write_text(json.dumps(info, indent=2) + "\n")
    record = {
        "schema_version": "1.0",
        "gate": "S4",
        "platform": "rtx3090_server",
        "git_commit": git_commit(Path(".")),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "command": command_line(),
        "tokenizer_sha256": sha256(args.model / "tokenizer.json"),
        "format": 2,
        "codes": len(codes),
        "code_token_ids": ids,
        "triage_options": len(OPTIONS),
        "checked_against": "per-tile eager option IDs in prepare_jetson_inputs.py",
        "vocab_map_sha256": sha256(args.output / "vocab_map.safetensors"),
    }
    print(json.dumps({k: v for k, v in record.items() if k != "code_token_ids"}, indent=1))
    if args.artifact is not None:
        args.artifact.parent.mkdir(parents=True, exist_ok=True)
        args.artifact.write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    main()
