"""Single-writer shard journals. A durable newline commits one fingerprinted record."""

import json
import os
from contextlib import contextmanager
from pathlib import Path

from ..assets import read_json
from ..phase4_utils import fingerprint, freeze, lock


def read_rows(path):
    with Path(path).open("rb") as stream:
        for line in stream:
            if line.endswith(b"\n"):
                yield json.loads(line)


@contextmanager
def journal(directory, stem, identity, keys, *, shard=0, shards=1):
    if not 0 <= shard < shards:
        raise ValueError("Invalid shard index")
    # All workers share one tiny immutable descriptor. Only writers to the
    # same shard serialize for the duration of the run.
    freeze(directory / (stem + ".identity.json"), identity)
    suffix = f"_shard{shard}of{shards}" if shards != 1 else ""
    path = directory / (stem + suffix + ".jsonl")
    digest = fingerprint(identity)
    with lock(path.with_suffix(".writer.lock")), path.open("a+b") as stream:
        stream.seek(0)
        seen = set()
        for line in iter(stream.readline, b""):
            if not line.endswith(b"\n"):
                stream.truncate(stream.tell() - len(line))
                break
            row = json.loads(line)
            if row["fingerprint"] != digest:
                raise ValueError(f"Stale record in {path}")
            key = tuple(row[k] for k in keys)
            if key in seen:
                raise ValueError(f"Duplicate {key} in {path}")
            seen.add(key)

        # A new layout can resume cases previously committed by other shards.
        others = [directory / (stem + ".jsonl"), *directory.glob(stem + "_shard*of*.jsonl")]
        for other in others:
            if other == path or not other.exists():
                continue
            for row in read_rows(other):
                if row["fingerprint"] != digest:
                    raise ValueError(f"Stale record in {other}")
                seen.add(tuple(row[k] for k in keys))

        def append(row):
            key = tuple(row[k] for k in keys)
            if key in seen:
                raise ValueError(f"Duplicate {key} in {path}")
            data = json.dumps(dict(**row, fingerprint=digest), allow_nan=False).encode() + b"\n"
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
            seen.add(key)

        yield seen, append


def merged(directory, stem, keys):
    identity = read_json(directory / (stem + ".identity.json"))
    digest = fingerprint(identity)
    result = {}
    paths = [directory / (stem + ".jsonl"), *sorted(directory.glob(stem + "_shard*of*.jsonl"))]
    for path in paths:
        if path.exists():
            for row in read_rows(path):
                key = tuple(row[k] for k in keys)
                if row["fingerprint"] != digest:
                    raise ValueError(f"Stale record {key} in {path}")
                if key in result and result[key] != row:
                    raise ValueError(f"Conflicting records for {key} in {path}")
                result[key] = row
    return result
