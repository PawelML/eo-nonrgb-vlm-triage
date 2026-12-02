"""Read scalar evidence with RFC 6901 pointers and file-level provenance."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable
from pathlib import PurePosixPath
from typing import TypedDict

GATE_DIRS = ("s0", "s1", "s2", "s3", "s4", "s5")
NOT_MEASURED = "not yet measured"


class Source(TypedDict):
    file: str
    key: str
    sha256: str


class Measurement(TypedDict):
    value: int | float
    source: Source


class CheckResult(TypedDict):
    value: bool
    source: Source


class Missing(TypedDict):
    value: None
    reason: str


Cell = Measurement | Missing
CheckCell = CheckResult | Missing
Tokens = tuple[str, ...]


def json_pointer(*tokens: str) -> str:
    return "".join("/" + token.replace("~", "~0").replace("/", "~1") for token in tokens)


def resolve_pointer(document: object, pointer: str) -> object:
    if not pointer:
        return document
    if not pointer.startswith("/") or re.search(r"~(?![01])", pointer):
        raise ValueError(f"invalid JSON pointer: {pointer!r}")
    node = document
    for escaped in pointer[1:].split("/"):
        token = escaped.replace("~1", "/").replace("~0", "~")
        if isinstance(node, dict):
            node = node[token]
        elif isinstance(node, list) and re.fullmatch(r"0|[1-9][0-9]*", token):
            node = node[int(token)]
        else:
            raise KeyError(pointer)
    return node


def evidence_path(file: str) -> bool:
    path = PurePosixPath(file)
    return (
        file == path.as_posix()
        and len(path.parts) >= 3
        and path.parts[0] == "artifacts"
        and path.parts[1] in GATE_DIRS
        and ".." not in path.parts
        and path.suffix == ".json"
    )


class Evidence:
    def __init__(self, read: Callable[[str], bytes | None]) -> None:
        self._read = read
        self._records: dict[str, tuple[object, str] | None] = {}

    def _record(self, file: str) -> tuple[object, str] | None:
        if not evidence_path(file):
            raise ValueError(f"not a gate JSON evidence path: {file}")
        if file not in self._records:
            contents = self._read(file)
            self._records[file] = (
                None
                if contents is None
                else (json.loads(contents), hashlib.sha256(contents).hexdigest())
            )
        return self._records[file]

    def lookup(self, file: str, *tokens: str) -> object:
        record = self._record(file)
        if record is None:
            return None
        try:
            return resolve_pointer(record[0], json_pointer(*tokens))
        except (KeyError, IndexError):
            return None

    def text(self, file: str, *tokens: str) -> str | None:
        value = self.lookup(file, *tokens)
        if value is not None and not isinstance(value, str):
            raise ValueError(f"{file}#{json_pointer(*tokens)} is not text")
        return value

    def _scalar(self, file: str, tokens: Tokens) -> tuple[object, Source] | Missing:
        record = self._record(file)
        if record is None:
            return {"value": None, "reason": NOT_MEASURED}
        value = self.lookup(file, *tokens)
        key = json_pointer(*tokens)
        if value is None:
            return {"value": None, "reason": f"not recorded at {file}#{key}"}
        return value, {"file": file, "key": key, "sha256": record[1]}

    def number(self, file: str, *tokens: str) -> Cell:
        scalar = self._scalar(file, tokens)
        if isinstance(scalar, dict):
            return scalar
        value, source = scalar
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{file}#{source['key']} is not numeric")
        return {"value": value, "source": source}

    def flag(self, file: str, *tokens: str) -> CheckCell:
        scalar = self._scalar(file, tokens)
        if isinstance(scalar, dict):
            return scalar
        value, source = scalar
        if not isinstance(value, bool):
            raise ValueError(f"{file}#{source['key']} is not boolean")
        return {"value": value, "source": source}
