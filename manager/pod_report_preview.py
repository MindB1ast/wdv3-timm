"""Private operator handoff for selected search previews.

Keep Approval, the dedicated MAC key and the digest returned by save() in
independent trusted storage. Never take them from the package. reload() is
offline and does not re-open the live authorization or any original. Use
for_source_pins(), not the bare reload projection, for the visual handoff.
"""
from dataclasses import asdict, dataclass
from hashlib import sha256
import hmac
from io import BytesIO
import os
from pathlib import Path
import stat
import tempfile
import zlib

from wdv3_server import report_preview as wire
from wdv3_server.contract import is_hex, require

from . import optimizer_data as data, pod_preparation
from .optimizer_contract import digest


@dataclass(frozen=True)
class Approval:
    selection: wire.Selection | wire.BeforeReplay
    frame_ids: tuple[str, ...]  # local only, in selection order
    originals: frozenset[str]
    split_id: str | None = None  # local only; required for the SourcePins handoff

    def header(self):
        require(type(self.selection) in (wire.Selection, wire.BeforeReplay))
        header = self.selection.header()
        require(type(self.frame_ids) is tuple and len(self.frame_ids) == len(self.selection.frames)
                and type(self.originals) is frozenset and all(wire.is_pin(x) for x in self.originals))
        for name, frame in zip(self.frame_ids, self.selection.frames):
            require(type(name) is str and name and digest(name) == frame.frame_sha256
                    and frame.image_sha256 in self.originals)
        return header


def approve(db, access, campaign, keys, *, plan, grant, node_sha256, search_environment,
            selected, split_sha256, search_sha256, manifest_sha256, run_sha256):
    """Freeze under the catalog lock before export.

    selected is an operator-approved {search ref: tuple[wire.Region,...]}
    from verified geometry, not an agent request. The last two pins come
    from the independent cohort scorer manifest and replay run records.
    """
    require(wire.is_pin(manifest_sha256) and wire.is_pin(run_sha256))
    return _approve(db, access, campaign, keys, plan, grant, node_sha256, search_environment,
                    selected, split_sha256, search_sha256, (manifest_sha256, run_sha256))


def approve_before_replay(db, access, campaign, keys, *, plan, grant, node_sha256, search_environment,
                          selected, split_sha256, search_sha256):
    """Freeze the authorized pod search scope before replay results exist."""
    return _approve(db, access, campaign, keys, plan, grant, node_sha256, search_environment,
                    selected, split_sha256, search_sha256, None)


def _approve(db, access, campaign, keys, plan, grant, node_sha256, search_environment,
             selected, split_sha256, search_sha256, replay):
    from audit.remote_package import split_pin

    require(db.in_transaction and type(selected) is dict and 0 < len(selected) <= wire.MAX_COUNT)
    entries = pod_preparation.authorize_search(
        db, access, campaign, keys, plan=plan, grant=grant, node_sha256=node_sha256,
        search_environment=search_environment)
    run = data._bound_run(db, access, ("queue",))
    require(split_pin(db, access.split_id) == split_sha256 and run["snapshot_digest"] == search_sha256
            and plan.role == plan.partition == "search"
            and plan.split_sha256 == data._split(db, access.split_id)["manifest_digest"])
    rows = {ref: f for f, ref in data._eligible_frames(db, access.split_id, "search")}
    require(len(rows) == len(entries) and selected.keys() <= rows.keys())
    for entry in entries:
        require(entry.ref in rows and entry.image_sha256 == rows[entry.ref]["image_sha256"])
    frames, names = [], []
    for ref, regions in selected.items():
        f = rows[ref]
        names.append(f["id"])
        frames.append(wire.Frame(ref, digest(f["id"]), f["image_sha256"], f["pixel_sha256"],
                                 f["width"], f["height"], regions))
    scope = (plan.sha256, plan.split_sha256, digest(access.run_id), split_sha256, search_sha256)
    selection = (wire.BeforeReplay(*scope, tuple(frames)) if replay is None else
                 wire.Selection(*scope, *replay, tuple(frames)))
    approved = Approval(selection, tuple(names), frozenset(e.image_sha256 for e in entries),
                        access.split_id)
    approved.header()
    return approved


def _jpeg(payload, frame):
    """Consume exactly one complete member and encode only its small RGB raster."""
    from PIL import Image

    size = frame.size(payload[0])
    expected = 3 * size[0] * size[1]
    decoder = zlib.decompressobj()
    try:
        pixels = decoder.decompress(payload[1:], expected + 1)
    except zlib.error:
        raise ValueError("invalid preview stream") from None
    require(len(pixels) == expected and decoder.eof
            and not decoder.unconsumed_tail and not decoder.unused_data)
    out = BytesIO()
    with Image.frombytes("RGB", size, pixels) as preview:
        preview.save(out, "JPEG", quality=70, subsampling=2)
    return out.getvalue()


def _verify(packet, approved, key):
    require(type(packet) is bytes and 32 < len(packet) <= wire.MAX_PACKAGE
            and type(approved) is Approval)
    header = approved.header()
    body = memoryview(packet)[:-32]
    signer = wire.authenticator(key)
    signer.update(body)
    require(hmac.compare_digest(signer.digest(), packet[-32:]) and packet.startswith(header))
    offset, total, jpeg_total = len(header), 0, 0
    records, previews, regions = {}, {}, {}
    for name, frame in zip(approved.frame_ids, approved.selection.frames):
        length = int.from_bytes(body[offset:offset + 4], "big")
        offset += 4
        total += length
        require(0 < length <= wire.MAX_JPEG and total <= wire.MAX_TOTAL and offset + length <= len(body))
        payload = packet[offset:offset + length]
        offset += length
        require(sha256(payload).hexdigest() not in approved.originals)
        raw = _jpeg(payload, frame)
        jpeg_total += len(raw)
        require(0 < len(raw) <= wire.MAX_JPEG and jpeg_total <= wire.MAX_TOTAL)
        pin = sha256(raw).hexdigest()
        require(pin not in approved.originals)
        records[name] = dict(part="search", image_sha256=frame.image_sha256,
                             pixel_sha256=frame.pixel_sha256, preview_sha256=pin)
        previews[name] = raw
        regions[name] = frame.regions
    require(offset == len(body))
    return dict(preview_records=records, previews=previews, regions=regions,
                previews_sha256=digest(records), package_sha256=sha256(packet).hexdigest())


def save(path: Path, packet: bytes, *, approved: Approval, key: bytes) -> str:
    """Atomic replacement in an operator-owned directory, after full verification."""
    pin = _verify(packet, approved, key)["package_sha256"]
    out = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    temporary = Path(out.name)
    try:
        with out:
            require(out.write(packet) == len(packet))
            out.flush()
            os.fsync(out.fileno())
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return pin


def reload(path: Path, *, approved: Approval, key: bytes, package_sha256: str):
    """After Stop, check the exact journaled bytes and every binding again."""
    require(wire.is_pin(package_sha256) and stat.S_ISREG(path.lstat().st_mode))
    with path.open("rb") as source:
        require(os.fstat(source.fileno()).st_size <= wire.MAX_PACKAGE)
        packet = source.read(wire.MAX_PACKAGE + 1)
    require(sha256(packet).hexdigest() == package_sha256)
    return _verify(packet, approved, key)


def journal_pin(*, approved: Approval, package_sha256: str, other_journal_sha256=None):
    """Commit at acceptance using save()'s full-file digest, not a received receipt.

    For BeforeReplay persist this as the initial preview journal only;
    bind_replay must append a second record before preparing the report.
    For Selection this is already SourcePins.journal_sha256. The canonical
    header covers the approved scope, ordered frames and original geometry.
    For combined reports the operator must first verify the separate trace
    and measurement logs and supply their independent journal commitment.
    """
    require(type(approved) is Approval and is_hex(approved.split_id)
            and wire.is_pin(package_sha256)
            and (other_journal_sha256 is None or
                 (type(approved.selection) is wire.Selection and wire.is_pin(other_journal_sha256))))
    return digest(dict(schema="pod-report-preview-journal-v2", split=approved.split_id,
                       selection_sha256=sha256(approved.header()).hexdigest(),
                       package_sha256=package_sha256, other_journal_sha256=other_journal_sha256))


@dataclass(frozen=True)
class ReplayPins:
    """From the independently verified replay journal, never from the spool."""
    split: str
    run_id: str
    split_sha256: str
    search_sha256: str
    manifest_sha256: str
    run_sha256: str


@dataclass(frozen=True)
class ReplayBinding:
    preview_journal_sha256: str
    previews_sha256: str
    replay: ReplayPins
    other_journal_sha256: str | None = None

    @property
    def sha256(self):
        return digest(dict(schema="pod-report-replay-binding-v1", **asdict(self)))

    def check(self, approved, package_sha256):
        require(type(approved) is Approval and type(approved.selection) is wire.BeforeReplay
                and type(self.replay) is ReplayPins)
        pins, scope = self.replay, approved.selection
        require(self.preview_journal_sha256 == journal_pin(approved=approved, package_sha256=package_sha256)
                and wire.is_pin(self.previews_sha256)
                and (self.other_journal_sha256 is None or wire.is_pin(self.other_journal_sha256))
                and pins.split == approved.split_id and type(pins.run_id) is str and pins.run_id.strip()
                and digest(pins.run_id) == scope.run_id_sha256
                and pins.split_sha256 == scope.split_sha256 and pins.search_sha256 == scope.search_sha256
                and wire.is_pin(pins.manifest_sha256) and wire.is_pin(pins.run_sha256))


def bind_replay(*, approved, package_sha256, preview_journal_sha256, previews_sha256,
                replay: ReplayPins, manifest, run, record_bound, other_journal_sha256=None):
    """Operator write step after verified replay and before pin_final.

    Supply the three digests from the confirmed preview receipt, and ReplayPins
    from separate trusted records. record_bound(binding) must durably append
    the binding and return True. Pin binding.sha256 in independent SourcePins.
    Scoring and final candidate verification remain with prepare_package.
    """
    binding = ReplayBinding(preview_journal_sha256, previews_sha256, replay, other_journal_sha256)
    binding.check(approved, package_sha256)
    require(type(manifest) is dict and type(run) is dict
            and digest(manifest) == replay.manifest_sha256 and digest(run) == replay.run_sha256
            and manifest.get("part") == run.get("part") == "search"
            and manifest.get("search_sha256") == replay.search_sha256
            and run.get("manifest_sha256") == replay.manifest_sha256 and run.get("complete") is True
            and type(manifest.get("frames")) is dict)
    for name, frame in zip(approved.frame_ids, approved.selection.frames):
        row = manifest["frames"].get(name)
        require(type(row) is dict and row.get("part", "search") == "search"
                and row.get("image_sha256") == frame.image_sha256)
    require(record_bound(binding) is True)
    return binding


def for_source_pins(path: Path, *, approved: Approval, key: bytes, package_sha256: str,
                    sources, other_journal_sha256=None, replay_binding=None):
    """Verify independently stored SourcePins and return only prepare_package kwargs.

    Never mint or replace a journal or projection pin during this read.
    """
    from audit.cohort_visual_package import SourcePins

    require(type(sources) is SourcePins and type(approved) is Approval)
    combined = sources.evidence_sha256 is not None or sources.measurements_sha256 is not None
    require(combined == (other_journal_sha256 is not None))
    selection = approved.selection
    if type(selection) is wire.BeforeReplay:
        require(type(replay_binding) is ReplayBinding)
        replay_binding.check(approved, package_sha256)
        require(replay_binding.other_journal_sha256 == other_journal_sha256
                and replay_binding.previews_sha256 == sources.previews_sha256)
        expected = replay_binding.sha256
        replay = replay_binding.replay
    else:
        require(replay_binding is None)
        expected = journal_pin(approved=approved, package_sha256=package_sha256,
                               other_journal_sha256=other_journal_sha256)
        replay = selection
    require(sources.journal_sha256 == expected and sources.split == approved.split_id
            and digest(sources.run_id) == selection.run_id_sha256
            and sources.split_sha256 == selection.split_sha256
            and sources.search_sha256 == selection.search_sha256
            and sources.manifest_sha256 == replay.manifest_sha256
            and sources.run_sha256 == replay.run_sha256)
    result = reload(path, approved=approved, key=key, package_sha256=package_sha256)
    require(result["previews_sha256"] == sources.previews_sha256)
    return dict(preview_records=result["preview_records"], previews=result["previews"])
