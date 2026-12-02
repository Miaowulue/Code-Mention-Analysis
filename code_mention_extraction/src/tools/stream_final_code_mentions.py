from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any


SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from tools.export_final_code_mentions import clean_stage4_record


STATE_SCHEMA = "rq1-final-stream-checkpoint-v2"
LEGACY_STATE_SCHEMAS = {"rq1-final-stream-checkpoint-v1"}
CHECKPOINT_BATCH_SIZE = 256


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with temporary.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def count_nonblank_lines(path: Path) -> int:
    if not path.is_file():
        return 0
    with path.open(encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def load_state(state_path: Path, output_path: Path) -> dict[str, Any]:
    if state_path.is_file():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if state.get("schema_version") not in {STATE_SCHEMA, *LEGACY_STATE_SCHEMAS}:
            raise ValueError(f"unsupported stream checkpoint: {state_path}")
        if Path(str(state.get("output") or "")).resolve() != output_path.resolve():
            raise ValueError(f"stream checkpoint output mismatch: {state_path}")
        committed = int(state.get("completed_records") or 0)
        committed_bytes = int(state.get("output_bytes") or 0)
        observed_bytes = output_path.stat().st_size
        if observed_bytes < committed_bytes:
            raise ValueError(f"stream output is shorter than its checkpoint: {output_path}")
        if observed_bytes > committed_bytes:
            # Only the exporter writes this file, and RQ2 is invoked after the
            # exporter returns.  A longer tail therefore belongs to a batch
            # interrupted before its checkpoint commit and is replayable.
            with output_path.open("r+b") as handle:
                handle.truncate(committed_bytes)
        if count_nonblank_lines(output_path) != committed:
            raise ValueError(f"stream output/checkpoint count mismatch: {output_path}")
        state["schema_version"] = STATE_SCHEMA
        return state
    if output_path.exists() and output_path.stat().st_size:
        raise ValueError(
            f"non-empty stream output has no checkpoint: {output_path}"
        )
    return {
        "schema_version": STATE_SCHEMA,
        "output": str(output_path.resolve()),
        "completed_records": 0,
        "output_bytes": 0,
        "last_instance_id": None,
    }


def load_output_records(output_path: Path) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    if not output_path.is_file():
        return records
    with output_path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                raise ValueError(f"blank final-schema line: {output_path}:{line_number}")
            record = json.loads(line)
            instance_id = record.get("instance_id") if isinstance(record, dict) else None
            if not isinstance(instance_id, str) or not instance_id:
                raise ValueError(
                    f"invalid final-schema instance_id: {output_path}:{line_number}"
                )
            if instance_id in records:
                raise ValueError(
                    f"duplicate final-schema instance_id {instance_id!r}: "
                    f"{output_path}:{line_number}"
                )
            records[instance_id] = record
    return records


def append_new_records(
    input_path: Path,
    output_path: Path,
    state_path: Path,
    *,
    expected_records: int | None = None,
) -> dict[str, Any]:
    state = load_state(state_path, output_path)
    output_records = load_output_records(output_path)
    completed = len(output_records)
    if completed != int(state["completed_records"]):
        raise ValueError(f"stream output/checkpoint count mismatch: {output_path}")
    observed = appended = 0
    input_instance_ids: set[str] = set()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with input_path.open(encoding="utf-8") as source, output_path.open(
        "a", encoding="utf-8"
    ) as destination:
        uncommitted = 0

        def commit() -> None:
            nonlocal uncommitted
            if not uncommitted:
                return
            destination.flush()
            os.fsync(destination.fileno())
            state.update({
                "completed_records": completed,
                "output_bytes": destination.tell(),
                "last_instance_id": last_instance_id,
            })
            atomic_write_json(state_path, state)
            uncommitted = 0

        last_instance_id = state.get("last_instance_id")
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                raise ValueError(f"blank Stage 4 line: {input_path}:{line_number}")
            observed += 1
            record = clean_stage4_record(
                json.loads(line), record_number=line_number
            )
            instance_id = record["instance_id"]
            if instance_id in input_instance_ids:
                raise ValueError(
                    f"duplicate Stage 4 instance_id {instance_id!r}: "
                    f"{input_path}:{line_number}"
                )
            input_instance_ids.add(instance_id)
            existing = output_records.get(instance_id)
            if existing is not None:
                if existing != record:
                    raise ValueError(
                        f"Stage 4 record changed after export for {instance_id!r}"
                    )
                continue
            destination.write(
                json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
            )
            destination.flush()
            os.fsync(destination.fileno())
            completed += 1
            appended += 1
            uncommitted += 1
            last_instance_id = instance_id
            output_records[instance_id] = record
            if uncommitted >= CHECKPOINT_BATCH_SIZE:
                commit()
        commit()
    if expected_records is not None and observed > expected_records:
        raise ValueError(
            f"Stage 4 input exceeds expected record count: {observed}/{expected_records}"
        )
    if expected_records is not None and observed == expected_records:
        stale_instance_ids = output_records.keys() - input_instance_ids
        if stale_instance_ids:
            example = min(stale_instance_ids)
            raise ValueError(
                f"completed Stage 4 input omits exported instance_id {example!r}"
            )
        if completed != expected_records:
            raise ValueError(
                f"final-schema record count mismatch: {completed}/{expected_records}"
            )
    if not state_path.exists() or state.get("schema_version") != STATE_SCHEMA:
        atomic_write_json(state_path, state)
    return {
        "schema_version": STATE_SCHEMA,
        "input": str(input_path.resolve()),
        "output": str(output_path.resolve()),
        "completed_records": completed,
        "appended_records": appended,
        "observed_input_records": observed,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Append unseen Stage 4 records to a final-schema shard.')
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--expected-records", type=int)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = append_new_records(
        args.input,
        args.output,
        args.state,
        expected_records=args.expected_records,
    )
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
