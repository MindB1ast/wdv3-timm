"""Offline experiment only. Does not feed the collection journal or Manager."""
from __future__ import annotations

import hashlib
import struct
import warnings
import zlib
from pathlib import Path

import psutil
from PIL import Image, ImageFile

from audit.dot_research_selection import MAX_FILE_BYTES

MIB = 1 << 20
RESERVE = 768 * MIB
MAX_BAND_PIXELS = 65536
# Crop, transformed crop, RGBA, encoder buffer and assembled bytes may coexist.
BAND_BUFFERS = 5 * 4 * MAX_BAND_PIXELS + 4 * MIB
METHODS = {
    2: Image.Transpose.FLIP_LEFT_RIGHT, 3: Image.Transpose.ROTATE_180,
    4: Image.Transpose.FLIP_TOP_BOTTOM, 5: Image.Transpose.TRANSPOSE,
    6: Image.Transpose.ROTATE_270, 7: Image.Transpose.TRANSVERSE,
    8: Image.Transpose.ROTATE_90,
}


class InsufficientMemory(Exception):
    pass


def guard(extra):
    if psutil.virtual_memory().available < RESERVE + extra:
        raise InsufficientMemory


def estimate(kind, width, height, size):
    # Not a decoder guarantee: allow for MCU coefficient arrays, WebP canvases
    # and compressed input copies, PNG scanlines/ancillary chunks and strip scratch.
    bpp = {"JPEG": 4, "progressive": 14, "PNG": 6, "WEBP": 32}[kind]
    return (24*MIB + BAND_BUFFERS + bpp*width*height + 64*max(width, height)
            + (4 if kind == "WEBP" else 2)*size)


def verify_png(stream):
    """Include the terminal chunk, which Pillow.verify() can stop before."""
    if stream.read(8) != b"\x89PNG\r\n\x1a\n":
        raise ValueError("PNG signature")
    while True:
        header = stream.read(8)
        if len(header) != 8:
            raise ValueError("missing IEND or truncated PNG")
        length, kind = struct.unpack(">I4s", header)
        if kind == b"IEND" and length:
            raise ValueError("invalid IEND length")
        crc = zlib.crc32(kind)
        while length:
            block = stream.read(min(length, 65536))
            if not block:
                raise ValueError("truncated PNG data")
            length -= len(block)
            crc = zlib.crc32(block, crc)
        if stream.read(4) != struct.pack(">I", crc):
            raise ValueError("PNG CRC")
        if kind == b"IEND":
            if stream.read(1):
                raise ValueError("data after IEND")
            return


def webp_size(header):
    chunk = header[12:16]
    if header[:4] != b"RIFF" or header[8:12] != b"WEBP" or len(header) < 30:
        raise ValueError
    if chunk == b"VP8X":
        return tuple(1 + int.from_bytes(header[i:i+3], "little") for i in (24, 27))
    if chunk == b"VP8 " and header[23:26] == b"\x9d\x01\x2a":
        return tuple(n & 16383 for n in struct.unpack_from("<HH", header, 26))
    if chunk == b"VP8L" and header[20] == 47:
        bits = int.from_bytes(header[21:25], "little")
        return 1 + (bits & 16383), 1 + ((bits >> 14) & 16383)
    raise ValueError


def stripe_digest(image, stripe_rows, check):
    orientation = image.getexif().get(274, 1)
    operation = METHODS.get(orientation)
    swapped = orientation in (5, 6, 7, 8)
    reverse = orientation in (3, 4, 7, 8)
    width, height = image.size[::-1] if swapped else image.size
    if width > MAX_BAND_PIXELS or stripe_rows < 1:
        raise ValueError("invalid oriented stripe geometry")
    pixels = hashlib.sha256(b"optimizer-rgba-v1\0" + struct.pack(">II", width, height))
    step = min(stripe_rows, 64, MAX_BAND_PIXELS // width)
    for top in range(0, height, step):
        check(BAND_BUFFERS)
        end = min(top + step, height)
        a, b = (height-end, height-top) if reverse else (top, end)
        box = (a, 0, b, width) if swapped else (0, a, width, b)
        with image.crop(box) as band:
            oriented = band.transpose(operation) if operation is not None else band
            try:
                with oriented.convert("RGBA") as raster:
                    pixels.update(raster.tobytes())
            finally:
                if oriented is not band:
                    oriented.close()
    return dict(pixel_sha256=pixels.hexdigest(), width=width, height=height)


def identity(path: Path, md5: str, file_sha256: str, *, stripe_rows=64):
    if ImageFile.LOAD_TRUNCATED_IMAGES or stripe_rows < 1:
        raise ValueError
    size = path.stat().st_size
    if not 0 < size <= MAX_FILE_BYTES:
        raise ValueError
    guard(4*MIB)
    fmt = {".png": "PNG", ".jpg": "JPEG", ".jpeg": "JPEG", ".webp": "WEBP"}[path.suffix]
    with path.open("rb") as stream, warnings.catch_warnings():
        warnings.simplefilter("error", Image.DecompressionBombWarning)
        for algo, expected in (("md5", md5), ("sha256", file_sha256)):
            stream.seek(0)
            if hashlib.file_digest(stream, algo).hexdigest() != expected:
                raise ValueError("file digest mismatch")
        stream.seek(0)
        if fmt == "WEBP":
            # Pillow constructs WebPAnimDecoder at open, not load.
            dimensions = webp_size(stream.read(30))
            guard(estimate(fmt, *dimensions, size))
        elif fmt == "PNG":
            verify_png(stream)
            stream.seek(0)
            guard(24*MIB + 2*size)
            with Image.open(stream, formats=[fmt]) as png:
                png.verify()
        else:
            guard(24*MIB + 2*size)
        stream.seek(0)
        with Image.open(stream, formats=[fmt]) as image:
            if getattr(image, "n_frames", 1) != 1:
                raise ValueError("not static")
            if fmt == "WEBP":
                if image.size != dimensions:
                    raise ValueError
                guard(12*image.width*image.height + 8*MIB + BAND_BUFFERS)
            else:
                kind = "progressive" if image.info.get("progressive") else fmt
                guard(estimate(kind, *image.size, size))
            image.load()
            return dict(image_sha256=file_sha256, **stripe_digest(image, stripe_rows, guard))
