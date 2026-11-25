"""TensorBoard event files (RSL-RL training telemetry).

Parses the recordio framing and the protobuf subset TB scalars use, offline
and without any SDK import: this module imports only the standard library.
Tags are kept verbatim; the axis is the recorded trainer step.
"""

from __future__ import annotations

import math
import struct
from pathlib import Path
from typing import Any

from ..errors import AnalysisError
from ..hashing import file_identity
from ..metrics import AdapterResult
from ..selector import RunRecord, SourceRef

# ---------------------------------------------------------------------------
# TensorBoard event files (RSL-RL training telemetry)
# ---------------------------------------------------------------------------


def _crc32c(data: bytes) -> int:
    """CRC-32C (Castagnoli), table-driven; the TB recordio checksum."""
    table = _crc32c_table()
    crc = 0xFFFFFFFF
    for byte in data:
        crc = table[(crc ^ byte) & 0xFF] ^ (crc >> 8)
    return crc ^ 0xFFFFFFFF


_CRC32C_TABLE_CACHE: list[int] | None = None


def _crc32c_table() -> list[int]:
    global _CRC32C_TABLE_CACHE
    if _CRC32C_TABLE_CACHE is None:
        table: list[int] = []
        for index in range(256):
            value = index
            for _ in range(8):
                value = (value >> 1) ^ (0x82F63B78 if value & 1 else 0)
            table.append(value)
        _CRC32C_TABLE_CACHE = table
    return _CRC32C_TABLE_CACHE


def _masked_crc(data: bytes) -> int:
    crc = _crc32c(data)
    return ((crc >> 15) | (crc << 17)) + 0xA282EAD8 & 0xFFFFFFFF


def _tb_records(path: Path) -> list[bytes]:
    """The recordio frames of one TB event file. A trailing incomplete
    record (crashed writer) ends the stream; a checksum mismatch mid-file
    is a corrupt input and raises."""
    records: list[bytes] = []
    with path.open("rb") as stream:
        while True:
            start = stream.tell()
            header = stream.read(12)
            if len(header) < 12:
                return records  # truncated trailing record: stop cleanly
            length = int.from_bytes(header[:8], "little")
            if _masked_crc(header[:8]) != int.from_bytes(header[8:12], "little"):
                raise AnalysisError(
                    f"corrupt TensorBoard record length in {path} at byte {start}"
                )
            data = stream.read(length + 4)
            if len(data) < length + 4:
                return records  # truncated trailing record
            if _masked_crc(data[:length]) != int.from_bytes(data[length:], "little"):
                raise AnalysisError(
                    f"corrupt TensorBoard record body in {path} at byte {start}"
                )
            records.append(data[:length])


def _pb_varint(buf: bytes, pos: int) -> tuple[int, int]:
    result = 0
    shift = 0
    while True:
        if pos >= len(buf):
            raise AnalysisError("truncated protobuf varint")
        byte = buf[pos]
        pos += 1
        result |= (byte & 0x7F) << shift
        if not byte & 0x80:
            return result, pos
        shift += 7


def _pb_fields(buf: bytes) -> list[tuple[int, int, Any]]:
    """The (field number, wire type, value) triples of one protobuf message.
    Values: varint ints for wire 0, bytes for wires 1/2/5."""
    fields: list[tuple[int, int, Any]] = []
    pos = 0
    end = len(buf)
    while pos < end:
        tag, pos = _pb_varint(buf, pos)
        field, wire = tag >> 3, tag & 7
        if wire == 0:
            value, pos = _pb_varint(buf, pos)
        elif wire == 1:
            value, pos = bytes(buf[pos : pos + 8]), pos + 8
        elif wire == 2:
            length, pos = _pb_varint(buf, pos)
            value, pos = bytes(buf[pos : pos + length]), pos + length
        elif wire == 5:
            value, pos = bytes(buf[pos : pos + 4]), pos + 4
        else:
            raise AnalysisError(f"unsupported protobuf wire type {wire} in event file")
        fields.append((field, wire, value))
    return fields


def _tensor_proto_float(buf: bytes) -> float | None:
    """First float of a TensorProto scalar: tensor_content, else float_val."""
    content: bytes | None = None
    floats: list[float] = []
    for field, wire, value in _pb_fields(buf):
        if field == 16 and wire == 2:
            content = value
        elif field == 5 and wire == 2 and len(value) % 4 == 0:
            floats.extend(struct.unpack(f"<{len(value) // 4}f", value))
        elif field == 5 and wire == 5:
            floats.append(struct.unpack("<f", value)[0])
    if content is not None and len(content) >= 4:
        return struct.unpack("<f", content[:4])[0]
    if floats:
        return float(floats[0])
    return None


def _parse_tb_event(blob: bytes) -> tuple[int | None, dict[str, float], int]:
    """One Event protobuf -> (step, {tag: scalar}, unparsed value count).

    Standard TensorFlow/Torch writers carry the Summary in field 3; the
    RSL-RL/mjlab writer on the Go2 jobs writes it in field 5. Both carry the
    standard Summary/Value layout, so both are accepted — never guessed at
    beyond these two observed slots.
    """
    step: int | None = None
    values: dict[str, float] = {}
    unparsed = 0
    summary: bytes | None = None
    for field, wire, value in _pb_fields(blob):
        if field == 2 and wire == 0:
            step = value
        elif wire == 2 and field in (3, 5) and summary is None:
            summary = value
    if summary is not None:
        for summary_field, summary_wire, summary_value in _pb_fields(summary):
            if summary_field != 1 or summary_wire != 2:
                continue
            tag: str | None = None
            scalar: float | None = None
            for value_field, value_wire, value_raw in _pb_fields(summary_value):
                if value_field == 1 and value_wire == 2:
                    tag = value_raw.decode("utf-8", errors="replace")
                elif value_field == 2 and value_wire == 5:
                    scalar = struct.unpack("<f", value_raw)[0]
                elif value_field == 4 and value_wire == 2 and scalar is None:
                    scalar = _tensor_proto_float(value_raw)
            if tag is None or scalar is None or not math.isfinite(scalar):
                unparsed += 1
            else:
                values[tag] = scalar
    return step, values, unparsed


def read_tfevents_source(source: SourceRef, run: RunRecord) -> AdapterResult:
    """RSL-RL TensorBoard event file reader (Train/*, Metrics/*, Curriculum/*).

    Parses the recordio framing and the protobuf subset TB scalars use
    (Summary.Value simple_value, float tensors as fallback), offline and
    without any SDK import. Tags are kept verbatim; the axis is the recorded
    trainer step and is never relabelled as transitions. At one step a later
    event's tag value overwrites the earlier one (append-only writer).
    """
    path = source.resolved_path
    if path is None:
        raise AnalysisError(f"source {source.source_id!r}: path was not resolved")
    blobs = _tb_records(path)
    rows: dict[int, dict[str, float]] = {}
    kept: dict[int, int] = {}
    unparsed = 0
    without_step = 0
    for record_index, blob in enumerate(blobs):
        step, values, skipped = _parse_tb_event(blob)
        unparsed += skipped
        if step is None:
            without_step += 1
            continue
        rows.setdefault(step, {}).update(values)
        kept[step] = record_index
    axis = sorted(rows)
    keys = sorted({key for row in rows.values() for key in row})
    series = {key: [rows[step].get(key) for step in axis] for key in keys}
    segments = (
        [{"segment_id": path.stem, "first_index": 0, "last_index": len(axis) - 1}]
        if axis
        else []
    )
    result = AdapterResult(source_id=source.source_id)
    result.inputs = [file_identity(path, declared_path=source.declared_path)]
    result.producer = {
        "name": "ppo_tfevents",
        "parser": "tb_recordio_v1",
        "records": len(blobs),
    }
    result.raw_row_refs = [
        {"path": source.declared_path, "line": kept[step]} for step in axis
    ]
    if not axis:
        result.warnings.append(
            f"tfevents file {source.declared_path} yielded no step-tagged scalar events"
        )
    if unparsed:
        result.warnings.append(
            f"tfevents file {source.declared_path}: {unparsed} scalar value(s) were not "
            "finite floats and were dropped (never zero-filled)"
        )
    if without_step:
        result.warnings.append(
            f"tfevents file {source.declared_path}: {without_step} event(s) carry no step "
            "and were dropped"
        )
    # The axis kind is the recorded trainer step, not transitions.
    result.typed_assets["series"] = {
        "axis": {"kind": "step", "values": axis},
        "series": series,
        "row_refs": [{"path": source.declared_path, "line": None}],
        "conditions": {str(step): source.condition for step in axis},
        "segments": segments,
    }
    return result
