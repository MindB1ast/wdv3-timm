"""Operator-side commitments and resource checks; no image libraries."""
from dataclasses import asdict, dataclass

from .contract import Plan, digest, is_hex, require

MIB = 1 << 20
RESERVE = 768 * MIB
FORMATS = {"jpg": "JPEG", "jpeg": "JPEG", "png": "PNG", "webp": "WEBP"}
LIMITS = digest(dict(schema="pod-ranges-v1", count=16, pixels=80_000_000, size=128 * MIB,
                     file_size=32 * MIB, jpeg=50_000_000, other=16_000_000, reserve=RESERVE))


@dataclass(frozen=True)
class Original:
    ref: str
    image_sha256: str
    size: int
    ext: str
    width: int  # encoded axes, before EXIF
    height: int
    cdn_md5: str | None = None  # absent for upload

    def __post_init__(self):
        require(is_hex(self.ref) and is_hex(self.image_sha256, 64))
        require(type(self.ext) is str and self.ext in FORMATS)
        require(self.cdn_md5 is None or is_hex(self.cdn_md5))
        require(type(self.size) is int and 0 < self.size <= 32 * MIB)
        require(all(type(n) is int and n > 0 for n in (self.width, self.height)))
        require(self.pixels <= (50_000_000 if FORMATS[self.ext] == "JPEG" else 16_000_000))

    @property
    def pixels(self):
        return self.width * self.height

    @property
    def commitment(self):
        return digest(asdict(self))


def schedule(entries: tuple[Original, ...]) -> tuple[int, ...]:
    require(type(entries) is tuple and 1 <= len(entries) <= 10000)
    require(all(type(e) is Original for e in entries))
    require(len({e.ref for e in entries}) == len(entries))
    ends = []
    start = pixels = size = 0
    for i, entry in enumerate(entries):
        if i - start == 16 or pixels + entry.pixels > 80_000_000 or size + entry.size > 128 * MIB:
            ends.append(i)
            start = i
            pixels = size = 0
        pixels += entry.pixels
        size += entry.size
    return (*ends, len(entries))


def check_manifest(plan: Plan, entries: tuple[Original, ...]):
    require(plan.limits_sha256 == LIMITS and plan.ends == schedule(entries))
    require(plan.inputs == tuple(e.commitment for e in entries))


@dataclass(frozen=True)
class Memory:
    ram: int
    vram: int

    def __post_init__(self):
        require(all(type(n) is int and n >= 0 for n in (self.ram, self.vram)))

    def admit(self, cost: "Memory"):
        if self.ram < RESERVE + cost.ram or self.vram < cost.vram:
            raise MemoryError("insufficient pod memory")


def estimate(entry: Original, *, progressive=False, crops=(), workspace=Memory(0, 0)) -> Memory:
    """Conservative per-input admission, not a model-specific peak measurement.

    Crops are oriented (width, height) pairs; charge each, including overlaps.
    The inference adapter supplies additional model-specific workspace.
    """
    require(type(progressive) is bool)
    # source, oriented copy, RGBA, codec buffers, possible progressive coefficients,
    # compressed copies (WebP), row pointers and scratch for very long axes.
    ram = 16 * MIB + 3 * entry.size + entry.pixels * (32 if progressive else 20)
    ram += 128 * max(entry.width, entry.height)
    vram = 0
    for width, height in crops:
        require(all(type(x) is int and x > 0 for x in (width, height)))
        require(width * height <= entry.pixels and max(width, height) <= max(entry.width, entry.height))
        ram += width * height * 16 + 32 * max(width, height)
        vram += width * height * 12
    return Memory(ram + workspace.ram, vram + workspace.vram)
