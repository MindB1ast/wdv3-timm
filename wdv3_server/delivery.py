"""One bounded binary stream per pinned entry. No paths or metadata on the wire."""
import hashlib
import http.client
import socket
import tempfile
import threading
import time
from contextlib import contextmanager
from tempfile import TemporaryFile
from typing import BinaryIO

from .contract import require
from .manifest import Original
from .runtime import check_file, check_space

CHUNK = 64 * 1024
HOST = "cdn.donmai.us"


def fingerprint(source: BinaryIO) -> tuple[str, int]:
    """Local preflight without image parsing. Reopen for the actual upload."""
    sha = hashlib.sha256()
    size = 0
    while True:
        block = source.read(CHUNK)
        require(type(block) is bytes and len(block) <= CHUNK)
        if not block:
            require(size > 0)
            return sha.hexdigest(), size
        size += len(block)
        require(size <= 32 << 20)
        sha.update(block)


def transfer(source: BinaryIO, sink: BinaryIO, entry: Original):
    """Caller must discard the whole destination if this operation fails."""
    sha = hashlib.sha256()
    md5 = hashlib.md5(usedforsecurity=False) if entry.cdn_md5 else None
    left = entry.size
    while left:
        limit = min(left, CHUNK)
        block = source.read(limit)
        require(type(block) is bytes and 0 < len(block) <= limit)
        sha.update(block)
        if md5:
            md5.update(block)
        require(sink.write(block) == len(block))
        left -= len(block)
    require(source.read(1) == b"" and sha.hexdigest() == entry.image_sha256)
    if md5:
        require(md5.hexdigest() == entry.cdn_md5)


def _download(entry, sink, timeout):
    # Direct TLS: no proxy environment, cookie jar, redirect handler or credentials.
    key = entry.cdn_md5
    target = f"/original/{key[:2]}/{key[2:4]}/{key}.{entry.ext}"
    require(0 < timeout <= 120)
    end = time.monotonic() + timeout
    conn = http.client.HTTPSConnection(HOST, timeout=min(20, timeout))
    timer = None
    try:
        conn.request("GET", target, headers={"Accept-Encoding": "identity"})
        sock = conn.sock

        def interrupt():
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

        left = end - time.monotonic()
        require(left > 0)
        timer = threading.Timer(left, interrupt)
        timer.daemon = True
        timer.start()
        with conn.getresponse() as response:
            require(response.status == 200 and response.getheader("Content-Encoding", "identity") == "identity")
            length = response.getheader("Content-Length")
            require(length is None or length == str(entry.size))
            require(not (length and response.getheader("Transfer-Encoding")))
            transfer(response, sink, entry)
            require(time.monotonic() <= end)
    finally:
        if timer is not None:
            timer.cancel()
        conn.close()


@contextmanager
def receive(entry: Original, uploaded: BinaryIO | None = None, *, cdn_pin=None, directory=None, timeout=60):
    """Only verified bytes reach the decoder; temporary storage is pod-local."""
    require(type(entry) is Original and (uploaded is None) == (entry.cdn_md5 is not None))
    if uploaded is None:
        require(cdn_pin == entry.commitment)
    check_space(directory or tempfile.gettempdir(), entry.size)
    with TemporaryFile("w+b", dir=directory) as spool:
        try:
            if directory is not None:
                check_file(directory, spool)
            if uploaded is None:
                _download(entry, spool, timeout)
            else:
                transfer(uploaded, spool, entry)
            spool.seek(0)
        except Exception:
            raise ValueError("original delivery rejected") from None
        yield spool
