"""Verify the public GHCR CUDA image by its CI-published digest."""

import argparse
from contextlib import contextmanager
import hashlib
import http.client
import json
import re
import ssl
from urllib.parse import urlencode, urlsplit


HOST = "ghcr.io"
REPOSITORY = "mindb1ast/wdv3-cuda"
IMAGE = f"{HOST}/{REPOSITORY}"
CDN = "pkg-containers.githubusercontent.com"
SCOPE = f"repository:{REPOSITORY}:pull"
DIGEST = re.compile(r"sha256:[0-9a-f]{64}")
INDEX_TYPES = {
    "application/vnd.oci.image.index.v1+json",
    "application/vnd.docker.distribution.manifest.list.v2+json",
}
MANIFEST_TYPES = {
    "application/vnd.oci.image.manifest.v1+json",
    "application/vnd.docker.distribution.manifest.v2+json",
}
CONFIG_TYPES = {
    "application/vnd.oci.image.config.v1+json",
    "application/vnd.docker.container.image.v1+json",
}
ACCEPT = ", ".join(sorted(INDEX_TYPES | MANIFEST_TYPES))
METADATA_LIMIT = 1024 * 1024
RUNTIME_UID = 10001


class Refusal(ValueError):
    """Fixed diagnostic suitable for the public JSON report."""


def _unique_fields(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise Refusal("invalid_metadata")
    return result


def _object(body):
    try:
        value = json.loads(body.decode("utf-8"), object_pairs_hook=_unique_fields)
    except (UnicodeError, ValueError, RecursionError):
        raise Refusal("invalid_metadata") from None
    if not isinstance(value, dict):
        raise Refusal("invalid_metadata")
    return value


def _pull_challenge(value):
    scheme = re.match(r"Bearer +", value or "", re.IGNORECASE)
    if not scheme:
        raise Refusal("invalid_pull_challenge")
    fields = {}
    tail = value[scheme.end():]
    while tail:
        item = re.match(r'([a-z]+) *= *"([^"\\]*)" *(, *|$)', tail)
        if not item or item[1] in fields or ("," in item[3] and item.end() == len(tail)):
            raise Refusal("invalid_pull_challenge")
        fields[item[1]] = item[2]
        tail = tail[item.end():]
    if fields != {"realm": f"https://{HOST}/token", "service": HOST, "scope": SCOPE}:
        raise Refusal("invalid_pull_challenge")


def _cdn_target(location):
    if not location or re.search(r"[^!-~]|[\\#]", location):
        raise Refusal("unsafe_blob_redirect")
    try:
        url = urlsplit(location)
    except ValueError:
        raise Refusal("unsafe_blob_redirect") from None
    if (url.scheme != "https" or url.netloc != CDN
            or not url.path.startswith("/") or url.path.startswith("//")):
        raise Refusal("unsafe_blob_redirect")
    return url.path + ("?" + url.query if url.query else "")


@contextmanager
def _get(host, path, headers):
    # Direct TLS: no proxy, cookie jar, credential helpers or automatic redirects.
    # Construct the context explicitly so SSLKEYLOGFILE is not enabled.
    tls = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    tls.load_default_certs()
    conn = http.client.HTTPSConnection(host, timeout=15, context=tls)
    try:
        conn.request("GET", path, headers={"Accept-Encoding": "identity", **headers})
        with conn.getresponse() as response:
            yield response
    finally:
        conn.close()


def _body(response, limit):
    if response.status in (401, 403, 404):
        raise Refusal("not_public_or_missing")
    if response.status != 200:
        raise Refusal("unexpected_http_status")
    if response.getheader("Content-Encoding", "identity").lower() != "identity":
        raise Refusal("unexpected_content_encoding")
    body = response.read(limit + 1)
    if len(body) > limit:
        raise Refusal("metadata_too_large")
    return body


class Registry:
    def __init__(self):
        self.bearer = None

    def _authorize(self, challenge):
        _pull_challenge(challenge)
        query = urlencode({"service": HOST, "scope": SCOPE})
        with _get(HOST, "/token?" + query, {"Accept": "application/json"}) as response:
            token = _object(_body(response, 16 * 1024)).get("token")
        if not isinstance(token, str) or not re.fullmatch(r"[a-zA-Z0-9._~+/-]+=*", token):
            raise Refusal("invalid_anonymous_token")
        self.bearer = token

    @contextmanager
    def get(self, path, accept):
        headers = {"Accept": accept}
        if self.bearer is None:
            with _get(HOST, path, headers) as response:
                if response.status != 401:
                    yield response
                    return
                challenge = response.getheader("WWW-Authenticate")
            self._authorize(challenge)
        with _get(HOST, path, {**headers, "Authorization": "Bearer " + self.bearer}) as response:
            yield response

    def manifest(self, digest, size=None):
        with self.get(f"/v2/{REPOSITORY}/manifests/{digest}", ACCEPT) as response:
            body = _body(response, METADATA_LIMIT)
            content_type = response.getheader("Content-Type", "").split(";", 1)[0].strip()
        document = _verified(body, digest, size, "manifest")
        media_type = document.get("mediaType", content_type)
        if (not isinstance(media_type, str) or media_type not in INDEX_TYPES | MANIFEST_TYPES
                or content_type not in ("", media_type) or document.get("schemaVersion") != 2):
            raise Refusal("invalid_manifest_type")
        return document, media_type

    def config(self, digest, size):
        accept = "application/octet-stream"
        with self.get(f"/v2/{REPOSITORY}/blobs/{digest}", accept) as response:
            if response.status not in (301, 302, 303, 307, 308):
                return _verified(_body(response, size), digest, size, "config")
            target = _cdn_target(response.getheader("Location"))
        with _get(CDN, target, {"Accept": accept}) as response:
            return _verified(_body(response, size), digest, size, "config")


def _verified(body, digest, size, kind):
    if "sha256:" + hashlib.sha256(body).hexdigest() != digest:
        raise Refusal(f"{kind}_digest_mismatch")
    if size is not None and len(body) != size:
        raise Refusal(f"{kind}_size_mismatch")
    return _object(body)


def _descriptor(value, media_types):
    if not isinstance(value, dict):
        raise Refusal("invalid_descriptor")
    digest, size, media = value.get("digest"), value.get("size"), value.get("mediaType")
    if (not isinstance(digest, str) or not DIGEST.fullmatch(digest)
            or type(size) is not int or not 0 < size <= METADATA_LIMIT
            or not isinstance(media, str) or media not in media_types):
        raise Refusal("invalid_descriptor")
    return digest, size, media


def _linux_amd64(value):
    return (isinstance(value, dict) and value.get("os") == "linux"
            and value.get("architecture") == "amd64")


def verify(reference):
    prefix = IMAGE + "@"
    digest = reference.removeprefix(prefix)
    if not reference.startswith(prefix) or not DIGEST.fullmatch(digest):
        raise Refusal("invalid_image_reference")
    registry = Registry()
    manifest_digest = digest
    manifest, media_type = registry.manifest(digest)
    if media_type in INDEX_TYPES:
        entries = manifest.get("manifests")
        if not isinstance(entries, list):
            raise Refusal("invalid_index")
        matching = [entry for entry in entries if isinstance(entry, dict)
                    and _linux_amd64(entry.get("platform"))]
        if len(matching) != 1:
            raise Refusal("expected_one_linux_amd64_manifest")
        manifest_digest, size, expected_media = _descriptor(matching[0], MANIFEST_TYPES)
        manifest, media_type = registry.manifest(manifest_digest, size)
        if media_type != expected_media:
            raise Refusal("invalid_manifest_type")
    config_digest, size, _ = _descriptor(manifest.get("config"), CONFIG_TYPES)
    config = registry.config(config_digest, size)
    if not _linux_amd64(config):
        raise Refusal("invalid_config_platform")
    runtime = config.get("config")
    user = runtime.get("User") if isinstance(runtime, dict) else None
    if not isinstance(user, str) or not re.fullmatch(rf"{RUNTIME_UID}(?::[0-9]+)?", user):
        raise Refusal("invalid_runtime_uid")
    return {"ok": True, "image": reference, "manifest_digest": manifest_digest,
            "config_digest": config_digest, "os": "linux", "architecture": "amd64",
            "runtime_uid": RUNTIME_UID}


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        raise Refusal("invalid_arguments")


def main(argv=None):
    parser = _Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("reference", metavar=f"{IMAGE}@sha256:…")
    try:
        result = verify(parser.parse_args(argv).reference)
    except Refusal as error:
        result = {"ok": False, "error": str(error)}
    except (OSError, http.client.HTTPException):
        result = {"ok": False, "error": "registry_request_failed"}
    print(json.dumps(result, sort_keys=True))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
