"""Isolated pod-side executor. No Manager imports or simulation fallback."""
import hashlib
import struct
import warnings
from contextlib import closing, nullcontext
from typing import BinaryIO, Callable, ContextManager

from .contract import Cancelled, Plan, require
from .delivery import receive
from .manifest import FORMATS, MIB, Memory, Original, estimate
from .receipts import Challenge, Preparation, mac, verify
from .runtime import same_storage


# Pillow retains APP/COM objects and lists even for tiny payloads. Bound
# object overhead separately from compressed bytes, within fixed scratch.
_MAX_JPEG_METADATA = 128
_MAX_JPEG_SEGMENTS = 512


def _preflight(entry):
    if FORMATS[entry.ext] != "JPEG":
        return estimate(entry)
    require(max(entry.width, entry.height) <= 65535)
    # Keep the compressed copies, fixed scratch and long-axis allowance even
    # before opening the header. No pixel allocation is allowed at this stage.
    return Memory(16 * MIB + 3 * entry.size + 128 * max(entry.width, entry.height), 0)


def _baseline_cost(entry):
    # Single sequential scan: libjpeg needs MCU rows, not a coefficient
    # image. Pillow's RGB storage is four bytes/pixel; charge that even for L.
    # Crop, conversion and bytes staging each use <= 1 MiB within fixed scratch.
    return Memory(_preflight(entry).ram + 4 * entry.pixels, 0)


def _single_scan(stream, entry, components, scan):
    count = len(components)
    if (len(scan) != 4 + 2 * count or scan[0] != count or scan[1:-3:2] != components
            or scan[-3:] != b"\x00\x3f\x00"
            or any(t not in (0, 1, 16, 17) for t in scan[2:-3:2])):
        return False
    # EOI was checked separately. Only stuffed FF bytes are allowed in
    # entropy data: another SOS, early EOI, restart or other marker opts out.
    remaining = entry.size - 2 - stream.tell()
    if remaining <= 0:
        return False
    carry = b""
    while remaining:
        chunk = stream.read(min(remaining, 64 * 1024))
        require(chunk)
        remaining -= len(chunk)
        data = carry + chunk
        carry = b"\xff" if data.endswith(b"\xff") else b""
        if b"\xff" in data[:len(data) - len(carry)].replace(b"\xff\x00", b""):
            return False
    return not carry


def _simple_metadata(marker, payload):
    if marker == b"\xe0":
        return len(payload) == 14 and payload.startswith(b"JFIF\0") and payload.endswith(b"\0\0")
    if marker == b"\xe1":
        # A single SHORT orientation=1 IFD, no thumbnail or additional IFDs.
        return any(payload == b"Exif\0\0" + order + struct.pack(
            endian + "HIHHHIHHI", 42, 8, 1, 274, 3, 1, 1, 0, 0)
            for order, endian in ((b"MM", ">"), (b"II", "<")))
    return False


def _jpeg_header(stream, entry, *, allow_strips):
    stream.seek(-2, 2)
    require(stream.read(2) == b"\xff\xd9" and stream.tell() == entry.size)
    stream.seek(0)
    require(stream.read(2) == b"\xff\xd8")
    frame_marker = components = None
    metadata = set()
    metadata_count = 0
    # Include the first SOS. Even the full-cost path must walk the complete
    # header: APP/COM and tables may follow the frame declaration.
    for _ in range(_MAX_JPEG_SEGMENTS):
        require(stream.read(1) == b"\xff")
        marker = stream.read(1)
        while marker == b"\xff":
            marker = stream.read(1)
        # Never interpret a standalone marker (TEM, RST, SOI, EOI) as a
        # length-bearing segment: that could hide subsequent metadata.
        require(marker and marker[0] >= 0xc0 and not 0xd0 <= marker[0] <= 0xd9)
        if 0xe0 <= marker[0] <= 0xef or marker == b"\xfe":
            metadata_count += 1
            require(metadata_count <= _MAX_JPEG_METADATA)
        length = int.from_bytes(stream.read(2), "big")
        require(2 <= length <= entry.size - stream.tell() + 2)
        if marker in (b"\xc0", b"\xc1", b"\xc2"):
            require(frame_marker is None)
            frame_marker = marker
            require(length >= 8 and stream.read(1) == b"\x08")
            require(stream.read(4) == struct.pack(">HH", entry.height, entry.width))
            if not allow_strips or marker != b"\xc0":
                allow_strips = False
                stream.seek(length - 7, 1)
                continue
            frame = stream.read(length - 7)
            count = frame[0]
            components = frame[1::3]
            if (count not in (1, 3) or len(frame) != 1 + 3 * count or len(set(components)) != count
                    or frame[2] not in (0x11, 0x21, 0x22) or frame[5::3] != b"\x11" * (count - 1)
                    or any(q > 3 for q in frame[3::3])):
                allow_strips = False
        elif marker == b"\xda":
            require(frame_marker is not None)
            if not allow_strips or not _single_scan(stream, entry, components, stream.read(length - 2)):
                return frame_marker == b"\xc2", None
            return False, "L" if len(components) == 1 else "RGB"
        elif marker in (b"\xdb", b"\xc4"):  # quantization and Huffman tables
            stream.seek(length - 2, 1)
        else:
            if not allow_strips:
                stream.seek(length - 2, 1)
                continue
            allow_strips = _simple_metadata(marker, stream.read(length - 2)) and marker not in metadata
            metadata.add(marker)
    raise ValueError("too many JPEG header segments")


def _webp_header(stream, entry):
    head = stream.read(30)
    require(len(head) == 30 and head[:4] == b"RIFF" and head[8:12] == b"WEBP")
    require(int.from_bytes(head[4:8], "little") + 8 == entry.size)
    kind = head[12:16]
    if kind == b"VP8X":
        require(not head[20] & 2)  # animation
        width = 1 + int.from_bytes(head[24:27], "little")
        height = 1 + int.from_bytes(head[27:30], "little")
    elif kind == b"VP8L":
        require(head[20] == 0x2F)
        bits = int.from_bytes(head[21:25], "little")
        width, height = 1 + (bits & 16383), 1 + ((bits >> 14) & 16383)
    else:
        require(kind == b"VP8 " and head[23:26] == b"\x9d\x01\x2a")
        width, height = (n & 16383 for n in struct.unpack("<HH", head[26:30]))
    require((width, height) == (entry.width, entry.height))
    stream.seek(0)


def _pixel_hash(raster, available=None):
    width, height = raster.size
    pixels = hashlib.sha256(b"optimizer-rgba-v1\0" + struct.pack(">II", width, height))
    rows = max(1, MIB // (4 * width))
    for y in range(0, height, rows):
        if available is not None:
            # The source raster is already reflected in live free RAM.
            available().admit(Memory(16 * MIB, 0))
        with closing(raster.crop((0, y, width, min(y + rows, height)))) as strip:
            if strip.mode == "RGBA":
                pixels.update(strip.tobytes())
            else:
                with closing(strip.convert("RGBA")) as rgba:
                    pixels.update(rgba.tobytes())
    return pixels.hexdigest()


def identity(stream, entry: Original, available: Callable[[], Memory], *, prepare=False):
    from PIL import Image, ImageFile, ImageOps

    require(not ImageFile.LOAD_TRUNCATED_IMAGES)
    available().admit(_preflight(entry) if prepare else estimate(entry))
    fmt = FORMATS[entry.ext]
    progressive = False
    mode = None
    if fmt == "WEBP":
        _webp_header(stream, entry)
    elif fmt == "JPEG":
        require(max(entry.width, entry.height) <= 65535)
        progressive, mode = _jpeg_header(stream, entry, allow_strips=prepare)
        stream.seek(0)
    else:
        require(stream.read(16) == b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR")
        require(stream.read(8) == struct.pack(">II", entry.width, entry.height))
        stream.seek(0)
    available().admit(_baseline_cost(entry) if mode else estimate(entry, progressive=progressive))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with Image.open(stream, formats=[fmt]) as header:
            require(header.format == fmt and header.size == (entry.width, entry.height))
            require(getattr(header, "n_frames", 1) == 1)
            progressive = progressive or bool(header.info.get("progressive") or header.info.get("progression"))
            if mode and (progressive or header.mode != mode or header.getexif().get(274, 1) != 1):
                mode = None
            cost = _baseline_cost(entry) if mode else estimate(entry, progressive=progressive)
            available().admit(cost)
            header.verify()
        stream.seek(0)
        with Image.open(stream, formats=[fmt]) as image:
            available().admit(cost)
            if mode:
                image.load()
                require(image.mode == mode and image.getexif().get(274, 1) == 1)
                width, height = image.size
                pixel_sha256 = _pixel_hash(image, available)
                available().admit(Memory(0, 0))
            else:
                with ImageOps.exif_transpose(image) as oriented, oriented.convert("RGBA") as raster:
                    width, height = oriented.size
                    pixel_sha256 = _pixel_hash(raster)
    return dict(ref=entry.ref, image_sha256=entry.image_sha256, pixel_sha256=pixel_sha256,
                size=entry.size, width=width, height=height, format=fmt, status="verified")


def prepare_adapter(spec: Preparation, *, key: bytes, runtime: Challenge, available: Callable[[], Memory],
                    upload: Callable[[str], ContextManager[BinaryIO]], cdn_pins=None, directory=None):
    """Return (Executor, Acceptance) bound to one operator-approved prepare plan."""
    require(type(key) is bytes and len(key) == 32)
    require(runtime == spec.challenge)
    pins = {} if cdn_pins is None else dict(cdn_pins)
    require(pins == {e.ref: e.commitment for e in spec.entries if e.cdn_md5 is not None})
    storage = same_storage(directory.parent, directory) if directory is not None else None

    def execute(plan: Plan, progress, cancelled):
        require(plan == spec.plan)
        frames = []
        start = 0
        for end in plan.ends:
            for entry in spec.entries[start:end]:
                if cancelled():
                    raise Cancelled
                available().admit(_preflight(entry))
                if directory is not None:
                    require(same_storage(directory.parent, directory) == storage)
                source = upload(entry.ref) if entry.cdn_md5 is None else nullcontext()
                with source as stream, receive(entry, stream, cdn_pin=pins.get(entry.ref), directory=directory) as verified:
                    frames.append(identity(verified, entry, available, prepare=True))
                progress(len(frames))
            start = end
        if cancelled():
            raise Cancelled
        payload = dict(spec.header(), frames=frames)
        return dict(payload, mac=mac(key, payload))

    def accept(plan: Plan, result: dict):
        require(plan == spec.plan)
        return verify(spec, result, key)

    return execute, accept


def create_prepare_app(*, spec: Preparation, key: bytes, runtime: Challenge, available,
                       path, token, journal_id, grants, cdn_pins=None):
    from .app import create_app
    from .uploads import Uploads

    store = Uploads(path.parent / f"{spec.plan.sha256}.inputs", spec, available)
    execute, acceptance = prepare_adapter(spec, key=key, runtime=runtime, available=available,
                                         upload=store.open, cdn_pins=cdn_pins, directory=store.path)

    app = create_app(path=path, token=token, journal_id=journal_id, plans=(spec.plan,),
                     grants=grants, executor=execute, acceptance=acceptance, staging=store)
    store.install(app)
    return app
