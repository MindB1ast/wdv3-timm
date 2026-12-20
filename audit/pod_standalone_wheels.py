"""Check or fetch the locked Linux cp311/cu126 wheels from Windows or Linux."""

import argparse
from contextlib import contextmanager
import hashlib
from html.parser import HTMLParser
import http.client
import json
import os
from pathlib import Path
import re
import socket
import ssl
import sys
import tempfile
import time
from urllib.parse import unquote, urldefrag, urljoin, urlsplit

from audit import pod_standalone_bundle as bundle
from audit.pod_cuda_bundles import _rename_noreplace
from audit.remote_package import _checked_path, regular


TORCH = {"download.pytorch.org", "download-r2.pytorch.org"}
FILES = {"files.pythonhosted.org"}
BLOCK = 256 * 1024
INDEX_LIMIT = 8 * 1024 * 1024
METADATA_ERRORS = (ssl.SSLEOFError, TimeoutError, ConnectionResetError, ConnectionAbortedError,
                   BrokenPipeError, http.client.IncompleteRead, http.client.RemoteDisconnected,
                   socket.gaierror)


class Refusal(ValueError):
    """Only fixed, non-sensitive diagnostics may be printed."""


class PublishedUnconfirmed(Exception):
    """The rename committed; the destination must be reconciled, not retried."""

    def __init__(self, scope, wheel=None):
        super().__init__("published_durability_unconfirmed")
        self.scope = scope
        self.wheel = wheel


def require(condition, reason):
    if not condition:
        raise Refusal(reason)


def diagnostic(exc):
    # HTTP exceptions can include arbitrary server text, URLs or local paths.
    return str(exc) if isinstance(exc, Refusal) else type(exc).__name__


@contextmanager
def wheel_errors(dist):
    try:
        yield
    except PublishedUnconfirmed:
        raise
    except Exception as exc:
        raise Refusal(f"{dist}: {diagnostic(exc)}") from None


def checked(url, hosts, filename=None):
    require(url.isascii() and not re.search(r"[\x00-\x20\\?#\x7f]", url), "unsafe URL")
    parts = urlsplit(url)
    require(parts.scheme == "https" and parts.netloc in hosts, "untrusted endpoint")
    path = unquote(parts.path, errors="strict")
    require(re.fullmatch(r"/[a-zA-Z0-9_+./-]+", path) and "//" not in path
            and not {".", ".."}.intersection(path.split("/")), "unsafe path")
    if filename:
        require(path.rsplit("/", 1)[-1] == filename, "wrong filename")
        if hosts == TORCH:
            require(path == "/whl/cu126/" + filename, "wrong CUDA channel")
        else:
            require(path.startswith("/packages/"), "wrong PyPI path")
    return parts


class Client:
    """Direct verified HTTPS only. No proxy, redirects, cookies or credentials."""

    def __init__(self, seconds):
        self.deadline = time.monotonic() + seconds
        self.context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        self.context.load_default_certs()

    def remaining(self):
        left = self.deadline - time.monotonic()
        require(left > 0, "time budget exhausted")
        return min(60, left)

    @contextmanager
    def request(self, method, url, hosts):
        parts = checked(url, hosts)
        conn = http.client.HTTPSConnection(parts.netloc, context=self.context,
                                           timeout=self.remaining())
        try:
            conn.request(method, parts.path, headers={"Accept-Encoding": "identity",
                                                      "User-Agent": "wdv3-wheelhouse/1"})
            with conn.getresponse() as response:
                self.remaining()
                require(response.status == 200, f"HTTP {response.status}")
                require(response.getheader("Content-Encoding", "identity") == "identity",
                        "encoded response")
                yield response
        finally:
            conn.close()

    def blocks(self, stream, limit):
        while True:
            self.remaining()
            block = stream.read1(min(BLOCK, limit + 1))
            self.remaining()
            if not block:
                return
            limit -= len(block)
            require(limit >= 0, "oversized response")
            yield block

    def metadata(self, method, url, hosts):
        # Restart only this metadata request, never a wheel body or a policy check.
        for attempt in range(3):
            self.remaining()
            try:
                with self.request(method, url, hosts) as response:
                    length = response.getheader("Content-Length")
                    if method == "HEAD":
                        return int(length or "0")
                    body = b"".join(self.blocks(response, INDEX_LIMIT))
                    if length is not None and len(body) < int(length):
                        raise http.client.IncompleteRead(b"", int(length) - len(body))
                    require(length is None or len(body) == int(length), "wrong index size")
                    return body.decode("utf-8")
            except METADATA_ERRORS as exc:
                if isinstance(exc, socket.gaierror) and exc.errno != socket.EAI_AGAIN:
                    raise
                if attempt == 2:
                    raise
                delay = 1 << attempt
                require(self.remaining() > delay, "time budget exhausted")
                time.sleep(delay)

    def index(self, url, hosts):
        return self.metadata("GET", url, hosts)


class Links(HTMLParser):
    def __init__(self, filename):
        super().__init__()
        self.filename = filename
        self.matches = []

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            href = dict(attrs).get("href") or ""
            if unquote(urlsplit(href).path.rsplit("/", 1)[-1]) == self.filename:
                self.matches.append(href)


def resolve(client, dist, pin):
    filename = pin["file"]
    if dist in ("torch", "torchvision"):
        index = f"https://download.pytorch.org/whl/cu126/{dist}/"
        links = Links(filename)
        links.feed(client.index(index, TORCH))
        links.close()
        require(len(links.matches) == 1, "missing or ambiguous PyTorch wheel")
        url, fragment = urldefrag(urljoin(index, links.matches[0]))
        checked(url, TORCH, filename)
        require(fragment == "sha256=" + pin["sha256"], "PyTorch hash mismatch")
        size = client.metadata("HEAD", url, TORCH)
        hosts = TORCH
    else:
        index = f"https://pypi.org/pypi/{dist}/{pin['version']}/json"
        rows = json.loads(client.index(index, {"pypi.org"}))["urls"]
        matches = [row for row in rows if row["filename"] == filename]
        require(len(matches) == 1, "missing or ambiguous PyPI wheel")
        row = matches[0]
        require(row["packagetype"] == "bdist_wheel" and not row.get("yanked")
                and row["digests"]["sha256"] == pin["sha256"], "PyPI pin mismatch")
        url, size, hosts = row["url"], row["size"], FILES
        checked(url, hosts, filename)
    require(type(size) is int and size > 0, "unknown wheel size")
    return url, hosts, size


def transfer(client, stream, target, size, digest):
    sha = hashlib.sha256()
    count = 0
    with target.open("xb") as out:
        for block in client.blocks(stream, size):
            sha.update(block)
            count += out.write(block)
        require(count == size and sha.hexdigest() == digest, "wheel size or hash mismatch")
        out.flush()
        os.fsync(out.fileno())
        client.remaining()


def sync_directory(path):
    if sys.platform == "linux":
        fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def publish(stage, final):
    if sys.platform == "win32":
        stage.rename(final)  # Windows refuses even an existing empty directory.
    else:
        _rename_noreplace(stage, final)


def commit(stage, final, scope):
    publish(stage, final)
    try:
        sync_directory(final.parent)
    except OSError as exc:
        raise PublishedUnconfirmed(scope, final.name if scope == "cache" else None) from exc


def fetch(client, url, hosts, target, size, digest):
    with client.request("GET", url, hosts) as response:
        require(int(response.getheader("Content-Length", str(size))) == size,
                "unexpected content length")
        transfer(client, response, target, size, digest)


def fill_cache(client, url, hosts, path, size, digest):
    # Separate temporary directory on the same filesystem; no partial cache entries.
    _checked_path(path.parent)
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".wdv3-fetch-") as tmp:
        pending = Path(tmp) / path.name
        fetch(client, url, hosts, pending, size, digest)
        client.remaining()
        _checked_path(path.parent)
        commit(pending, path, "cache")


def prepare(client, max_bytes, final=None, reuse=None, cache=None):
    pins, _ = bundle._policy()
    require(len(pins) == len({p["file"].lower() for p in pins.values()}) == 72,
            "expected 72 distinct wheels")
    require(cache is None or (final is not None and reuse is None), "invalid cache mode")
    if final is not None:
        final = Path(final).absolute()
        _checked_path(final.parent)
        require(not os.path.lexists(final), "destination exists")
        if reuse is not None:
            reuse, _ = _checked_path(reuse)
            require(reuse.is_dir() and not final.is_relative_to(reuse), "invalid reuse directory")
        if cache is not None:
            cache = Path(cache).absolute()
            _checked_path(cache.parent)
            require(not final.is_relative_to(cache) and not cache.is_relative_to(final),
                    "cache and destination overlap")

    plan = {}
    total = 0
    for dist, pin in sorted(pins.items()):
        with wheel_errors(dist):
            plan[dist] = resolve(client, dist, pin)
        total += plan[dist][2]
    client.remaining()
    result = dict(ok=True, wheels=len(plan), total_bytes=total)
    if final is None:
        return result
    require(total <= max_bytes, "wheelhouse exceeds byte budget")
    if cache is not None:
        if not os.path.lexists(cache):
            cache.mkdir(mode=0o700)
            sync_directory(cache.parent)
        _checked_path(cache)
        require(cache.is_dir(), "invalid cache directory")

    reused = 0
    with tempfile.TemporaryDirectory(dir=final.parent, prefix=".wdv3-wheels-") as tmp:
        stage = Path(tmp) / "wheels"
        stage.mkdir(mode=0o700)
        for dist, (url, hosts, size) in plan.items():
            pin = pins[dist]
            target = stage / pin["file"]
            source = (cache or reuse) / target.name if cache or reuse else None
            with wheel_errors(dist):
                client.remaining()
                hit = source is not None and os.path.lexists(source)
                if cache is not None and not hit:
                    fill_cache(client, url, hosts, source, size, pin["sha256"])
                if hit or cache is not None:
                    with regular(source).open("rb") as stream:
                        transfer(client, stream, target, size, pin["sha256"])
                    reused += int(hit)
                else:
                    fetch(client, url, hosts, target, size, pin["sha256"])
        bundle._exact_tree(stage, [p["file"] for p in pins.values()])
        client.remaining()
        bundle.cuda._select_wheels(stage, "3.11", pins)
        sync_directory(stage)
        client.remaining()
        commit(stage, final, "final")
    return dict(result, reused=reused, downloaded=len(plan) - reused)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check-index", action="store_true")
    mode.add_argument("--download", type=Path, metavar="NEW_WHEELHOUSE")
    storage = parser.add_mutually_exclusive_group()
    storage.add_argument("--reuse", type=Path, metavar="EXISTING_DIRECTORY")
    storage.add_argument("--cache", type=Path, metavar="PRIVATE_DIRECTORY")
    parser.add_argument("--max-bytes", type=int, default=8 * 1024**3)
    parser.add_argument("--seconds", type=int, default=7200)
    args = parser.parse_args(argv)
    if args.check_index and (args.reuse or args.cache):
        parser.error("--reuse and --cache require --download")
    if args.max_bytes <= 0 or args.seconds <= 0:
        parser.error("budgets must be positive")
    try:
        result = prepare(Client(args.seconds), args.max_bytes, args.download, args.reuse, args.cache)
    except PublishedUnconfirmed as exc:
        print(json.dumps(dict(ok=False, error=str(exc), published=True, scope=exc.scope,
                              wheel=exc.wheel, durability_confirmed=False, retryable=False)))
        return 2
    except Exception as exc:
        print(json.dumps(dict(ok=False, error=diagnostic(exc))))
        return 1
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
