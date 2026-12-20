"""Inference v2 framing shared by the pod and the model-free importer.

Writer takes a text stream. Reader takes a binary stream (readline/read).
Reader.record() is a single Full/crop pair, never a collection of crops.
Only PodRecords restores complete rows, with a cumulative memory gate.
"""
import base64
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import stat
from typing import Callable, TYPE_CHECKING

from .contract import digest, is_hex, require

if TYPE_CHECKING:
    from .inference import Inference

V1 = "pod-inference-jsonl-v1"
V2 = "pod-inference-jsonl-v2"
LIMIT = 64 * 1024
SECTION = 64 << 20
BATCH = 128
GEOMETRY = frozenset(("region_id", "bbox", "confidence", "class_id", "view"))
# Producer contract: Scripts.inference_plan PersistentCalculator counters.
COUNTERS = frozenset(("wd_load", "wd_inference", "yolo_load", "yolo_inference", "sam_inference"))


def _unique(items):
    value = dict(items)
    require(len(value) == len(items))
    return value


def exact(left, right):
    """Type-exact deep equality. bool/int/float never compare equal, so the
    skeleton section and a scores section cannot drift in JSON value types."""
    require(type(left) is type(right))
    if type(left) is dict:
        require(set(left) == set(right))
        for key, value in left.items():
            exact(value, right[key])
    elif type(left) is list:
        require(len(left) == len(right))
        for value, other in zip(left, right, strict=True):
            exact(value, other)
    else:
        require(left == right)
    return True


def counters_report(counters, tallies):
    """Bind the tail counters to the computed stages seen in the rows.

    Producer: ``PersistentCalculator.counters`` counts one image per computed
    WD stage and one call per computed YOLO geometry; loads happen only on the
    direct (non-hook) forward path, so load counters are bounded, not exact.
    """
    require(type(counters) is list and len(counters) == len(tallies))
    for values, tally in zip(counters, tallies, strict=True):
        require(type(values) is dict and set(values) == COUNTERS
                and all(type(n) is int and n >= 0 for n in values.values()))
        require(values["sam_inference"] == 0
                and values["wd_inference"] == tally["wd"]
                and values["yolo_inference"] == tally["yolo"])
        require(values["wd_load"] in (0, 1)
                and (values["wd_load"] == 0 or tally["wd"] > 0))
        require(values["yolo_load"] <= values["yolo_inference"])


def _finite(text):
    value = float(text)
    require(math.isfinite(value))
    return value


def _loads(data):
    return json.loads(data.decode("utf-8"), object_pairs_hook=_unique,
                      parse_float=_finite, parse_constant=_finite)


def _geometry(record):
    return {k: v for k, v in record.items() if k in GEOMETRY}


def _skeleton(frame):
    return dict(frame, full_image={}, detectors={
        name: [_geometry(record) for record in rows] for name, rows in frame["detectors"].items()})


def locations(row):
    yield "full", None
    for name, rows in row["result"]["detectors"].items():
        for i in range(len(rows)):
            yield name, i


def _at(frame, name, i):
    return frame["full_image"] if i is None else frame["detectors"][name][i]


class Writer:
    def __init__(self, stream, *, limit=LIMIT):
        require(192 <= limit <= LIMIT)
        self.stream, self.limit, self.seq = stream, limit, 0

    def section(self, kind, value):
        # Leave space for sequence, part, section hash and JSON framing.
        capacity = (self.limit - 160) // 4 * 3
        sha = hashlib.sha256()
        part = total = 0
        buf = bytearray()

        def emit(last):
            nonlocal part
            encoded = base64.b64encode(buf).decode("ascii")
            checksum = base64.b64encode(hashlib.sha256(buf).digest()).decode("ascii")
            line = json.dumps([self.seq, kind, part, checksum, sha.hexdigest() if last else None, encoded],
                              separators=(",", ":")) + "\n"
            require(len(line) <= self.limit)
            self.stream.write(line)
            buf.clear()
            part += 1

        for text in json.JSONEncoder(ensure_ascii=False, allow_nan=False, separators=(",", ":")).iterencode(value):
            data = text.encode("utf-8")
            total += len(data)
            require(total <= SECTION)
            pos = 0
            while pos < len(data):
                if len(buf) == capacity:
                    emit(False)
                chunk = data[pos:pos + capacity - len(buf)]
                buf.extend(chunk)
                sha.update(chunk)
                pos += len(chunk)
        emit(True)
        self.seq += 1

    def row(self, row):
        raw, result = row["raw"], row["result"]
        frame, = raw["frames"]
        require(list(frame["detectors"]) == list(result["detectors"]))
        require(all(len(rows) == len(result["detectors"][name]) for name, rows in frame["detectors"].items()))
        meta = dict(row, raw=dict(raw, frames=[_skeleton(frame)]), result=dict(_skeleton(result), decisions=[]))
        self.section("frame", meta)
        for name, i in locations(row):
            source, filtered = _at(frame, name, i), _at(result, name, i)
            self.section("scores", [name, i, source, {k: v for k, v in filtered.items() if k != "decisions"}])
            self.section("local", filtered["decisions"])
        decisions = result["decisions"]
        for start in range(0, len(decisions), BATCH):
            self.section("decisions", decisions[start:start+BATCH])
        self.section("decisions", [])


class Reader:
    def __init__(self, stream, memory, *, limit=LIMIT):
        require(192 <= limit <= LIMIT and callable(memory))
        self.stream, self.memory, self.limit, self.seq = stream, memory, limit, 0
        self.retained = 0
        self.restoring = False
        self.file_hash = hashlib.sha256()

    def section(self, kind):
        data = bytearray()
        part = 0
        sha = hashlib.sha256()
        while True:
            line = self.stream.readline(self.limit + 1)
            require(len(line) <= self.limit and line.endswith(b"\n"))
            self.file_hash.update(line)
            fields = _loads(line)
            require(type(fields) is list and len(fields) == 6)
            seq, label, n, checksum, end, encoded = fields
            require(type(seq) is type(n) is int and (seq, label, n) == (self.seq, kind, part))
            chunk = base64.b64decode(encoded, validate=True)
            require(chunk and len(data) + len(chunk) <= SECTION)
            require(base64.b64decode(checksum, validate=True) == hashlib.sha256(chunk).digest())
            if not part or len(data) // (1 << 20) != (len(data) + len(chunk)) // (1 << 20):
                self.memory(self.retained + 2 * (len(data) + self.limit))
            sha.update(chunk)
            data.extend(chunk)
            part += 1
            if end is not None:
                require(end == sha.hexdigest())
                break
        self.seq += 1
        self.last_size = len(data)
        self.memory(self.retained + 24 * self.last_size)
        if self.restoring:
            self.retained += 24 * self.last_size
        return _loads(data)

    def frame(self, index, profile):
        row = self.section("frame")
        require(type(row["index"]) is type(row["profile"]) is int
                and (row["index"], row["profile"]) == (index, profile))
        frame, = row["raw"]["frames"]
        result = row["result"]
        require(result["decisions"] == [] and list(frame["detectors"]) == list(result["detectors"]))
        for obj in (frame, result):
            require(obj["full_image"] == {})
            for name, rows in obj["detectors"].items():
                require(type(rows) is list and len(rows) == len(frame["detectors"][name]))
                require(all(set(r) == GEOMETRY for r in rows))
        return row

    def record(self, name, i, source, filtered):
        pair = self.section("scores")
        require(type(pair) is list and len(pair) == 4 and pair[0] == name
                and type(pair[1]) is type(i) and pair[1] == i)
        raw, result = pair[2:]
        # The scores section must reproduce the skeleton section exactly,
        # including JSON value types (bool/int/float never compare equal).
        exact(_geometry(raw), source)
        exact(_geometry(result), filtered)
        require("decisions" not in result)
        require(not any(k in obj for obj in (raw, result) for k in ("mask_blob", "mask_png", "mask_asset", "image_png")))
        result["decisions"] = self.section("local")
        return raw, result

    def decisions(self):
        short = False
        while True:
            batch = self.section("decisions")
            require(type(batch) is list and len(batch) <= BATCH)
            if not batch:
                return
            require(not short)
            short = len(batch) < BATCH
            yield from batch


@dataclass(frozen=True)
class PodRecords:
    """Pod replay adapter. Pins belong to the approved link, never the input file."""
    path: Path
    spec: "Inference"
    expected_sha256: str
    expected_size: int
    admit: Callable[[int], None]
    limit: int = LIMIT
    schema = V2

    def __post_init__(self):
        require(is_hex(self.expected_sha256, 64) and type(self.expected_size) is int
                and self.expected_size > 0 and callable(self.admit))
        self.spec.__post_init__()

    def records(self):
        # A first bounded pass verifies every block before even the header is
        # exposed. Re-read from the same descriptor, never trust cached rows.
        self.spec.__post_init__()
        named = self.path.lstat()
        require(stat.S_ISREG(named.st_mode) and named.st_size == self.expected_size)
        with self.path.open("rb") as stream:
            initial = os.fstat(stream.fileno())
            require(stat.S_ISREG(initial.st_mode) and initial.st_size == self.expected_size)
            if os.name == "posix":
                require(os.path.samestat(named, initial))

            def unchanged():
                # Windows CRT fstat and path stat can use different file IDs
                # and timestamp resolutions. Compare like probes across time.
                for before, observed in ((initial, os.fstat(stream.fileno())), (named, self.path.lstat())):
                    require(os.path.samestat(before, observed) and
                            (observed.st_size, observed.st_mtime_ns, observed.st_ctime_ns) ==
                            (before.st_size, before.st_mtime_ns, before.st_ctime_ns))

            for restore in (False, True):
                unchanged()
                stream.seek(0)
                reader = Reader(stream, self.admit, limit=self.limit)
                header = reader.section("header")
                require(digest(header) == digest(dict(schema=V2, **asdict(self.spec))))
                if restore:
                    yield header
                del header
                tallies = [dict(wd=0, yolo=0) for _ in self.spec.profiles]
                for index in range(len(self.spec.entries)):
                    reader.retained = 0
                    reader.restoring = restore
                    for j in range(len(self.spec.profiles)):
                        row = reader.frame(index, j)
                        frame, = row["raw"]["frames"]
                        result = row["result"]
                        for stage in row["stages"]:
                            if stage.get("status") != "computed":
                                continue
                            kind = stage.get("stage")
                            if kind in ("wd_full", "wd_crop"):
                                tallies[j]["wd"] += 1
                            elif kind == "yolo_geometry":
                                tallies[j]["yolo"] += 1
                        for name, i in locations(row):
                            raw, filtered = _at(frame, name, i), _at(result, name, i)
                            pair = reader.record(name, i, raw, filtered)
                            if restore:
                                raw.update(pair[0])
                                filtered.update(pair[1])
                            del pair, raw, filtered
                        if restore:
                            result["decisions"].extend(reader.decisions())
                            unchanged()
                            yield row
                        else:
                            for _ in reader.decisions():
                                pass
                        del row, result, frame
                tail = reader.section("end")
                require(set(tail) == {"end", "counters"} and tail["end"] == self.spec.plan.sha256)
                counters_report(tail["counters"], tallies)
                require(stream.tell() == self.expected_size and not stream.read(1)
                        and reader.file_hash.hexdigest() == self.expected_sha256)
                unchanged()
                if restore:
                    yield tail
                    unchanged()
