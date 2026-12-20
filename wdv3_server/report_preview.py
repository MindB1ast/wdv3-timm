"""Detached search-only preview export. No HTTP, session or archive changes.

The operator supplies the original search authorization and a separately
approved selection, never reconstructed from a request or result. The MAC
attests the trusted producer's whole-frame reduction; a verifier without
the original cannot independently establish pixel provenance.
"""
from dataclasses import asdict, dataclass
from hashlib import sha256
import hmac
from io import BytesIO
import json
import zlib

from .contract import Plan, authorize, is_hex, require
from .manifest import Original, check_manifest


MAX_COUNT = 100
MAX_SIDE = 640
MAX_JPEG = 256 << 10
MAX_TOTAL = 16 << 20
MAX_REGIONS = 32
MAX_HEADER = 512 << 10
MAX_PACKAGE = MAX_HEADER + MAX_TOTAL + 4 * MAX_COUNT + 32
DOMAIN = b"wdv3-search-report-preview-rgb-v2\0"


def is_pin(value):
    return is_hex(value, 64) and value != "0" * 64


@dataclass(frozen=True)
class Region:
    region_sha256: str  # commitment to the operator's verified region identity
    bbox: tuple[int, int, int, int]  # oriented original, exclusive right/bottom


@dataclass(frozen=True)
class Frame:
    ref: str
    frame_sha256: str  # opaque commitment to local frame id
    image_sha256: str
    pixel_sha256: str
    width: int
    height: int
    regions: tuple[Region, ...] = ()

    def size(self, level=0):
        long = max(self.width, self.height)
        require(long > 1 and type(level) is int and 0 <= level <= 2)
        side = min(MAX_SIDE >> level, long // 2)
        return tuple(max(1, (n * side + long // 2) // long) for n in (self.width, self.height))

    def check(self):
        require(is_hex(self.ref) and all(is_pin(x) for x in
                                        (self.frame_sha256, self.image_sha256, self.pixel_sha256)))
        require(all(type(n) is int and n > 0 for n in (self.width, self.height))
                and self.width * self.height <= 50_000_000)
        self.size()
        require(type(self.regions) is tuple and len(self.regions) <= MAX_REGIONS)
        seen = set()
        for region in self.regions:
            require(type(region) is Region and is_pin(region.region_sha256)
                    and region.region_sha256 not in seen)
            seen.add(region.region_sha256)
            require(type(region.bbox) is tuple and len(region.bbox) == 4
                    and all(type(n) is int for n in region.bbox))
            x, y, right, bottom = region.bbox
            require(0 <= x < right <= self.width and 0 <= y < bottom <= self.height)


@dataclass(frozen=True)
class _Scope:
    plan_sha256: str
    sealed_manifest_sha256: str
    run_id_sha256: str
    split_sha256: str
    search_sha256: str

    def _header(self, **domain):
        require(all(is_pin(x) for x in (
            self.plan_sha256, self.sealed_manifest_sha256, self.run_id_sha256,
            self.split_sha256, self.search_sha256)))
        require(type(self.frames) is tuple and 0 < len(self.frames) <= MAX_COUNT)
        for frame in self.frames:
            require(type(frame) is Frame)
            frame.check()
        for field in ("ref", "frame_sha256", "image_sha256", "pixel_sha256"):
            require(len({getattr(f, field) for f in self.frames}) == len(self.frames))
        raw = json.dumps(dict(part="search", encoding="rgb-zlib-v2", **domain, **asdict(self)), sort_keys=True,
                         separators=(",", ":")).encode("ascii") + b"\n"
        require(len(raw) <= MAX_HEADER)
        return raw


@dataclass(frozen=True)
class Selection(_Scope):
    """Existing wire header for a replay already pinned at export."""
    manifest_sha256: str
    run_sha256: str
    frames: tuple[Frame, ...]

    def header(self):
        require(is_pin(self.manifest_sha256) and is_pin(self.run_sha256))
        return self._header()


@dataclass(frozen=True)
class BeforeReplay(_Scope):
    """Distinct MAC domain inside the header; no pretend replay hashes."""
    frames: tuple[Frame, ...]

    def header(self):
        return self._header(scope="pod-report-before-replay-v1")


def authenticator(key):
    require(type(key) is bytes and len(key) == 32)
    return hmac.new(key, DOMAIN, "sha256")


def _reduce(entry, frame, source, available, budget):
    from PIL import Image, ImageOps
    from .delivery import transfer
    from .prepare import identity

    # One private bounded copy: both decodes see exactly the bytes checked
    # by transfer, even if the input handle is mutable or non-seekable.
    with BytesIO() as raw:
        transfer(source, raw, entry)
        raw.seek(0)
        facts = identity(raw, entry, available)
        require((facts["pixel_sha256"], facts["width"], facts["height"])
                == (frame.pixel_sha256, frame.width, frame.height))
        raw.seek(0)
        with Image.open(raw, formats=[facts["format"]]) as image, ImageOps.exif_transpose(image) as oriented:
            # A single bounded zlib member, never a container with metadata.
            # Noisy frames can exceed the wire budget even at 320 square.
            with oriented.convert("RGB") as rgb:
                for level in range(3):
                    with rgb.resize(frame.size(level), Image.Resampling.LANCZOS) as small:
                        payload = bytes([level]) + zlib.compress(small.tobytes())
                        if len(payload) <= budget:
                            return payload
    raise ValueError("preview exceeds limit")


def produce(selection: Selection | BeforeReplay, *, plan: Plan, grant, entries: tuple[Original, ...],
            key: bytes, open_original, available) -> bytes:
    """open_original(ref) opens an already staged search input; no fetching."""
    require(type(selection) in (Selection, BeforeReplay) and type(plan) is Plan)
    plan.__post_init__()
    require(plan.role == plan.partition == "search" and plan.sha256 == selection.plan_sha256
            and plan.split_sha256 == selection.sealed_manifest_sha256)
    authorize((plan,), grant)
    check_manifest(plan, entries)
    by_ref = {entry.ref: entry for entry in entries}
    packet = BytesIO()
    packet.write(selection.header())
    signer = authenticator(key)
    for frame in selection.frames:
        entry = by_ref.get(frame.ref)
        require(entry is not None and frame.image_sha256 == entry.image_sha256
                and sorted((frame.width, frame.height)) == sorted((entry.width, entry.height)))
    originals = {entry.image_sha256 for entry in entries}
    total = 0
    for index, frame in enumerate(selection.frames):
        # Reserve an equal share for each remaining frame. Unused bytes
        # roll forward; even at MAX_COUNT the share covers noisy 160² RGB.
        remaining = len(selection.frames) - index
        budget = min(MAX_JPEG, (MAX_TOTAL - total) // remaining)
        require(budget > 0)
        with open_original(frame.ref) as source:
            raw = _reduce(by_ref[frame.ref], frame, source, available, budget)
        total += len(raw)
        require(0 < len(raw) <= MAX_JPEG and total <= MAX_TOTAL
                and sha256(raw).hexdigest() not in originals)
        packet.write(len(raw).to_bytes(4, "big"))
        packet.write(raw)
    signer.update(packet.getbuffer())
    packet.write(signer.digest())
    return packet.getvalue()
