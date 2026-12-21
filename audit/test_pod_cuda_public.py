"""Offline GHCR request/response fixtures for the public-image auditor."""

from contextlib import redirect_stdout
import hashlib
import io
import json
import unittest
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

from audit import pod_cuda_public as public


INDEX = "application/vnd.oci.image.index.v1+json"
MANIFEST = "application/vnd.oci.image.manifest.v1+json"
CONFIG = "application/vnd.oci.image.config.v1+json"
CHALLENGE = ('Bearer service="ghcr.io", realm="https://ghcr.io/token", '
             'scope="repository:mindb1ast/wdv3-cuda:pull"')
FIXTURE_BEARER = "fixture-anonymous-pull"


def _document(**fields):
    # Whitespace is part of the digest; a reserialized document won't match.
    return (json.dumps(fields, indent=2) + "\n").encode()


def _descriptor(media, body, **fields):
    return {"mediaType": media, "digest": "sha256:" + hashlib.sha256(body).hexdigest(),
            "size": len(body), **fields}


class Response(io.BytesIO):
    def __init__(self, status=200, body=b"", **headers):
        super().__init__(body)
        self.status = status
        self.headers = headers

    def getheader(self, name, default=None):
        return self.headers.get(name, default)


class PublicImageTests(unittest.TestCase):
    def setUp(self):
        self.platform = {"os": "linux", "architecture": "amd64"}
        self.fixture()
        transport = patch.object(public.http.client, "HTTPSConnection", autospec=True)
        self.connect = transport.start()
        self.addCleanup(transport.stop)
        self.connection = self.connect.return_value
        self.connection.request.side_effect = self.request
        self.requests = []
        self.responses = []

    def fixture(self, *, os="linux", architecture="amd64", user="10001:10001"):
        self.config = _document(os=os, architecture=architecture, config={"User": user})
        self.config_desc = _descriptor(CONFIG, self.config)
        self.manifest = _document(schemaVersion=2, mediaType=MANIFEST, config=self.config_desc,
                                  layers=[{"digest": "sha256:" + "f" * 64, "size": 6 << 30}])
        self.manifest_desc = _descriptor(MANIFEST, self.manifest, platform=self.platform)
        self.index = _document(schemaVersion=2, mediaType=INDEX, manifests=[
            {**self.manifest_desc, "platform": {"os": "unknown", "architecture": "unknown"}},
            self.manifest_desc,
        ])

    def request(self, method, target, *, headers):
        self.assertEqual(method, "GET")
        host = self.connect.call_args.args[0]
        self.requests.append((host, target, headers))
        self.assertTrue(self.responses, "unexpected request")
        self.connection.getresponse.return_value = self.responses.pop(0)

    def run_cli(self, reference):
        out = io.StringIO()
        with redirect_stdout(out):
            status = public.main([reference])
        self.assertFalse(self.responses, "unused fixture responses")
        return status, json.loads(out.getvalue())

    def reference(self, body):
        return public.IMAGE + "@" + _descriptor(MANIFEST, body)["digest"]

    def test_index_anonymous_pull_and_config_cdn(self):
        location = "https://pkg-containers.githubusercontent.com/blob?sig=fixture-signed-query"
        self.responses = [
            Response(401, **{"WWW-Authenticate": CHALLENGE}),
            Response(body=_document(token=FIXTURE_BEARER)),
            Response(body=self.index),
            Response(body=self.manifest),
            Response(307, Location=location),
            Response(body=self.config),
        ]
        reference = self.reference(self.index)
        status, result = self.run_cli(reference)
        self.assertEqual((status, result), (0, {
            "ok": True, "image": reference, "manifest_digest": self.manifest_desc["digest"],
            "config_digest": self.config_desc["digest"], **self.platform, "runtime_uid": 10001,
        }))
        initial, token, retry, child, config, cdn = self.requests
        registry_path = f"/v2/{public.REPOSITORY}"
        self.assertEqual(initial[1], f"{registry_path}/manifests/{reference.split('@')[1]}")
        self.assertEqual(retry[1], initial[1])
        self.assertEqual(child[1], f"{registry_path}/manifests/{self.manifest_desc['digest']}")
        self.assertEqual(config[1], f"{registry_path}/blobs/{self.config_desc['digest']}")
        self.assertEqual(token[0], "ghcr.io")
        self.assertEqual(urlsplit(token[1]).path, "/token")
        self.assertEqual(parse_qs(urlsplit(token[1]).query),
                         {"service": ["ghcr.io"], "scope": [public.SCOPE]})
        self.assertEqual(cdn[:2], (public.CDN, "/blob?sig=fixture-signed-query"))
        for request in (initial, token, cdn):
            self.assertNotIn("Authorization", request[2])
            self.assertNotIn("Cookie", request[2])
        for request in (retry, child, config):
            self.assertEqual(request[0], "ghcr.io")
            self.assertEqual(request[2]["Authorization"], "Bearer " + FIXTURE_BEARER)

    def test_direct_manifest_no_challenge(self):
        self.responses = [Response(body=self.manifest), Response(body=self.config)]
        status, result = self.run_cli(self.reference(self.manifest))
        self.assertEqual(status, 0)
        self.assertEqual(result["manifest_digest"], self.manifest_desc["digest"])
        self.assertTrue(all("Authorization" not in request[2] for request in self.requests))

    def test_manifest_digest_including_selected_child(self):
        for root, responses in (
            (self.manifest, [Response(body=self.manifest + b" ")]),
            (self.index, [Response(body=self.index), Response(body=self.manifest + b" ")]),
        ):
            with self.subTest(root_is_index=root == self.index):
                self.responses = responses
                self.assertEqual(self.run_cli(self.reference(root)),
                                 (1, {"ok": False, "error": "manifest_digest_mismatch"}))

    def test_config_digest_before_metadata(self):
        self.responses = [Response(body=self.manifest), Response(body=b" " + self.config[1:])]
        self.assertEqual(self.run_cli(self.reference(self.manifest)),
                         (1, {"ok": False, "error": "config_digest_mismatch"}))

    def test_config_platform_and_uid(self):
        for fields, error in (
            ({"architecture": "arm64"}, "invalid_config_platform"),
            ({"os": "windows"}, "invalid_config_platform"),
            ({"user": "0:0"}, "invalid_runtime_uid"),
        ):
            with self.subTest(fields=fields):
                self.fixture(**fields)
                self.responses = [Response(body=self.manifest), Response(body=self.config)]
                self.assertEqual(self.run_cli(self.reference(self.manifest)),
                                 (1, {"ok": False, "error": error}))

    def test_rejects_non_unique_platform(self):
        for entries in ([], [self.manifest_desc, self.manifest_desc]):
            index = _document(schemaVersion=2, mediaType=INDEX, manifests=entries)
            self.responses = [Response(body=index)]
            self.assertEqual(self.run_cli(self.reference(index)),
                             (1, {"ok": False, "error": "expected_one_linux_amd64_manifest"}))

    def test_rejects_untrusted_challenge(self):
        for challenge in (
            CHALLENGE.replace("https://ghcr.io/token", "https://other.invalid/token?fake=secret"),
            CHALLENGE.replace(":pull", ":pull,push"),
            CHALLENGE + ', service="ghcr.io"',
        ):
            with self.subTest(challenge=challenge):
                self.responses = [Response(401, **{"WWW-Authenticate": challenge})]
                self.assertEqual(self.run_cli(self.reference(self.manifest)),
                                 (1, {"ok": False, "error": "invalid_pull_challenge"}))

    def test_rejects_untrusted_redirect_and_does_not_follow_manifest_redirects(self):
        for location in (
            "http://pkg-containers.githubusercontent.com/blob",
            "https://pkg-containers.githubusercontent.com.other.invalid/blob",
            "https://user@pkg-containers.githubusercontent.com/blob",
            "https://pkg-containers.githubusercontent.com:443/blob",
            "https://ghcr.io/blob?private=fixture",
        ):
            with self.subTest(location=location):
                self.responses = [Response(body=self.manifest), Response(307, Location=location)]
                self.assertEqual(self.run_cli(self.reference(self.manifest)),
                                 (1, {"ok": False, "error": "unsafe_blob_redirect"}))
        self.responses = [Response(307, Location="https://pkg-containers.githubusercontent.com/x")]
        self.assertEqual(self.run_cli(self.reference(self.manifest)),
                         (1, {"ok": False, "error": "unexpected_http_status"}))

    def test_private_or_missing_and_invalid_reference(self):
        self.responses = [Response(401, **{"WWW-Authenticate": CHALLENGE}), Response(403)]
        self.assertEqual(self.run_cli(self.reference(self.manifest)),
                         (1, {"ok": False, "error": "not_public_or_missing"}))
        count = len(self.requests)
        for reference in (public.IMAGE + ":latest", self.reference(self.manifest) + "?fake=secret"):
            self.assertEqual(self.run_cli(reference),
                             (1, {"ok": False, "error": "invalid_image_reference"}))
        self.assertEqual(len(self.requests), count)

    def test_caps_metadata(self):
        self.responses = [Response(body=b"x" * (public.METADATA_LIMIT + 10))]
        self.assertEqual(self.run_cli(self.reference(self.manifest)),
                         (1, {"ok": False, "error": "metadata_too_large"}))


if __name__ == "__main__":
    unittest.main()
