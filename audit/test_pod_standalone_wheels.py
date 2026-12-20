"""Offline index and download fixtures using all real Linux wheel filenames."""

from contextlib import contextmanager, redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import socket
import ssl
import tempfile
import unittest
from unittest.mock import patch
from urllib.parse import quote, unquote, urlsplit

from audit import pod_standalone_wheels as wheels


class Response(io.BytesIO):
    status = 200

    def getheader(self, name, default=None):
        if name == "Content-Length":
            return str(len(self.getvalue()))
        return default


class FakeIndex(wheels.Client):
    def __init__(self, pins):
        self.deadline = float("inf")
        self.pins = pins
        self.calls = []
        self.corrupt = None
        self.interrupt = None

    @contextmanager
    def request(self, method, url, hosts):
        parts = wheels.checked(url, hosts)
        self.calls.append((method, url))
        if parts.path.endswith(".whl"):
            name = unquote(parts.path.split("/")[-1])
            data = name.encode()
            if name == self.corrupt:
                data = b"x" * len(data)
        elif parts.netloc == "pypi.org":
            _, _, dist, version, _ = parts.path.split("/")
            pin = self.pins[dist]
            assert version == pin["version"]
            name = pin["file"]
            row = dict(filename=name, size=len(name), packagetype="bdist_wheel",
                       digests={"sha256": pin["sha256"]},
                       url="https://files.pythonhosted.org/packages/aa/bb/" + name)
            data = json.dumps({"urls": [dict(filename="other.whl"), row]}).encode()
        else:
            pin = self.pins[parts.path.split("/")[-2]]
            host = "https://download-r2.pytorch.org" if "vision" in url else ""
            link = f"{host}/whl/cu126/{quote(pin['file'])}#sha256={pin['sha256']}"
            data = f'<a href="{link}">wheel</a>'.encode()
        with Response(data) as response:
            if method == "GET" and parts.path.endswith(".whl") and name == self.interrupt:
                response.read1 = unittest.mock.Mock(side_effect=[data[:3], ssl.SSLEOFError()])
            yield response


class WheelTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        self.final = self.root / "wheelhouse"
        self.pins, _ = wheels.bundle._policy()
        self.total = sum(len(p["file"]) for p in self.pins.values())
        self.client = FakeIndex(self.pins)

    def fixtures(self):
        for pin in self.pins.values():
            pin["sha256"] = hashlib.sha256(pin["file"].encode()).hexdigest()
        self.enterContext(patch.object(wheels.bundle, "_policy", return_value=(self.pins, b"")))

    def test_check_real_policy_metadata_only(self):
        result = wheels.prepare(self.client, 1)
        self.assertEqual(result, dict(ok=True, wheels=72, total_bytes=self.total))
        self.assertEqual(len(self.client.calls), 74)
        self.assertEqual([m for m, u in self.client.calls if u.endswith(".whl")],
                         ["HEAD", "HEAD"])
        self.assertEqual(list(self.root.iterdir()), [])

    def test_download_reuse_and_verify(self):
        self.fixtures()
        cache = self.root / "cache"
        cache.mkdir()
        name = self.pins["torch"]["file"]
        (cache / name).write_bytes(name.encode())
        result = wheels.prepare(self.client, self.total, self.final, cache)
        self.assertEqual((result["reused"], result["downloaded"]), (1, 71))
        self.assertNotIn(("GET", "https://download.pytorch.org/whl/cu126/" + quote(name)),
                         self.client.calls)
        self.assertEqual({p.name for p in self.final.iterdir()},
                         {p["file"] for p in self.pins.values()})
        self.assertEqual((self.final / name).read_bytes(), name.encode())
        self.assertEqual((cache / name).read_bytes(), name.encode())

    @patch.object(wheels.time, "sleep")
    def test_metadata_retries_only_transient_request(self, sleep):
        url = "https://pypi.org/pypi/nvidia-cufft-cu12/11.3.0.4/json"
        truncated = Response(b"{")
        truncated.getheader = lambda name: "2"
        with patch.object(self.client, "request",
                          side_effect=[ssl.SSLEOFError(), truncated, Response(b"{}")]) as request:
            self.assertEqual(self.client.index(url, {"pypi.org"}), "{}")
            self.assertEqual(request.call_count, 3)
            self.assertEqual([c.args for c in sleep.call_args_list], [(1,), (2,)])
        with patch.object(self.client, "request",
                          side_effect=[ConnectionResetError(), Response(b"abc")]) as request:
            self.assertEqual(self.client.metadata("HEAD", url, {"pypi.org"}), 3)
            self.assertEqual(request.call_count, 2)

    @patch.object(wheels.time, "sleep")
    def test_only_temporary_dns_on_metadata_retries(self, sleep):
        index = "https://download.pytorch.org/whl/cu126/torch/"
        url = "https://download.pytorch.org/whl/cu126/test.whl"
        temporary = socket.gaierror(socket.EAI_AGAIN, "temporary")
        for method, endpoint, expected in (("GET", index, "abc"), ("HEAD", url, 3)):
            with patch.object(self.client, "request",
                              side_effect=[temporary, Response(b"abc")]) as request:
                self.assertEqual(self.client.metadata(method, endpoint, wheels.TORCH), expected)
                self.assertEqual(request.call_count, 2)
        with patch.object(self.client, "request", side_effect=socket.gaierror(
                socket.EAI_NONAME, "permanent")) as request, self.assertRaises(socket.gaierror):
            self.client.index(index, wheels.TORCH)
        request.assert_called_once()
        with patch.object(self.client, "request", side_effect=temporary) as request:
            with self.assertRaises(socket.gaierror):
                wheels.fetch(self.client, url, wheels.TORCH, self.root / "test.whl", 3, "unused")
            request.assert_called_once()
        self.assertEqual(sleep.call_count, 2)

    @patch.object(wheels.time, "sleep")
    def test_retry_ceiling_and_validation_exclusions(self, sleep):
        for error, attempts in ((TimeoutError(), 3), (ssl.SSLCertVerificationError(), 1),
                                (ssl.SSLError(), 1), (wheels.Refusal("HTTP 503"), 1)):
            with self.subTest(error=type(error)), patch.object(
                    self.client, "request", side_effect=error) as request:
                with self.assertRaises(type(error)):
                    self.client.index("https://pypi.org/test", {"pypi.org"})
                self.assertEqual(request.call_count, attempts)
        with self.assertRaisesRegex(wheels.Refusal, "hash mismatch"):
            wheels.resolve(self.client, "torch", dict(self.pins["torch"], sha256="0" * 64))
        self.assertEqual(len(self.client.calls), 1)
        self.assertEqual(sleep.call_count, 2)

    @patch.object(wheels.time, "sleep")
    def test_backoff_shares_deadline(self, sleep):
        self.client.deadline = 10
        with patch.object(wheels.time, "monotonic", return_value=9.5), patch.object(
                self.client, "request", side_effect=ssl.SSLEOFError()) as request:
            with self.assertRaisesRegex(wheels.Refusal, "time budget"):
                self.client.index("https://pypi.org/test", {"pypi.org"})
            self.assertEqual(request.call_count, 1)
            sleep.assert_not_called()

    def test_interrupted_download_resumes_only_complete_wheels(self):
        self.fixtures()
        cache = self.root / "cache"
        first = self.pins["annotated-doc"]["file"]
        second = self.pins["annotated-types"]["file"]
        self.client.interrupt = second
        with self.assertRaisesRegex(wheels.Refusal, "SSLEOFError"):
            wheels.prepare(self.client, self.total, self.final, cache=cache)
        self.assertFalse(self.final.exists())
        self.assertEqual(list(cache.iterdir()), [cache / first])
        self.assertEqual((cache / first).read_bytes(), first.encode())
        self.assertEqual(sum(m == "GET" and u.endswith(second) for m, u in self.client.calls), 1)
        self.client.calls.clear()
        self.client.interrupt = None
        result = wheels.prepare(self.client, self.total, self.final, cache=cache)
        self.assertEqual((result["reused"], result["downloaded"]), (1, 71))
        self.assertFalse(any(u.endswith(first) for _, u in self.client.calls))
        self.assertEqual(len(list(cache.iterdir())), 72)
        (cache / first).write_bytes(b"changed")
        self.assertEqual((self.final / first).read_bytes(), first.encode())

    def test_corruption_and_cache_publication_race(self):
        self.fixtures()
        cache = self.root / "cache"
        first = self.pins["annotated-doc"]["file"]
        self.client.corrupt = first
        with self.assertRaisesRegex(wheels.Refusal, "hash mismatch"):
            wheels.prepare(self.client, self.total, self.final, cache=cache)
        self.assertEqual(list(cache.iterdir()), [])
        self.client.corrupt = None
        publish = wheels.publish

        def race(stage, dest):
            dest.write_bytes(b"foreign")
            publish(stage, dest)

        with patch.object(wheels, "publish", race), self.assertRaises(wheels.Refusal):
            wheels.prepare(self.client, self.total, self.final, cache=cache)
        with self.assertRaisesRegex(wheels.Refusal, "hash mismatch"):
            wheels.prepare(self.client, self.total, self.final, cache=cache)
        self.assertEqual((cache / first).read_bytes(), b"foreign")
        self.assertFalse(self.final.exists())

    def test_deadline_after_file_sync_prevents_cache_publication(self):
        self.fixtures()
        cache = self.root / "cache"
        cache.mkdir()

        def expire(fd):
            self.client.deadline = 0

        with patch.object(wheels.os, "fsync", side_effect=expire):
            with self.assertRaisesRegex(wheels.Refusal, "time budget"):
                wheels.prepare(self.client, self.total, self.final, cache=cache)
        self.assertEqual(list(cache.iterdir()), [])
        self.assertFalse(self.final.exists())

    def test_cache_staging_is_below_mount_root(self):
        cache = self.root / "mount"
        cache.mkdir()
        target = cache / self.pins["torch"]["file"]
        data = target.name.encode()
        url = "https://download.pytorch.org/whl/cu126/" + quote(target.name)
        with patch.object(wheels, "publish", wraps=wheels.publish) as publish:
            wheels.fill_cache(self.client, url, wheels.TORCH, target, len(data),
                              hashlib.sha256(data).hexdigest())
        pending, dest = publish.call_args.args
        self.assertEqual(pending.parent.parent, cache)
        self.assertEqual(dest, target)
        self.assertEqual(list(cache.iterdir()), [target])

    def test_post_rename_sync_failure_reports_committed_scope_without_retry(self):
        self.fixtures()
        cache = self.root / "cache"
        cache.mkdir()
        first = self.pins["annotated-doc"]["file"]
        for scope, parent, extra in (("cache", cache, ["--cache", str(cache)]),
                                     ("final", self.root, [])):
            def sync(path):
                if path == parent:
                    raise OSError("private filesystem detail")

            with self.subTest(scope=scope), patch.object(wheels, "Client", return_value=self.client), \
                    patch.object(wheels, "sync_directory", side_effect=sync), \
                    patch.object(wheels, "publish", wraps=wheels.publish) as publish, \
                    redirect_stdout(io.StringIO()) as output:
                self.assertEqual(wheels.main(["--download", str(self.final), *extra]), 2)
                publish.assert_called_once()
                self.assertEqual(json.loads(output.getvalue()), dict(
                    ok=False, error="published_durability_unconfirmed", scope=scope,
                    published=True, durability_confirmed=False, retryable=False,
                    wheel=first if scope == "cache" else None))
                if scope == "cache":
                    self.assertEqual((cache / first).read_bytes(), first.encode())
                    self.assertFalse(self.final.exists())
                else:
                    self.assertEqual(len(list(self.final.iterdir())), 72)

    def test_pre_rename_sync_failure_is_not_published(self):
        self.fixtures()
        with patch.object(wheels, "sync_directory", side_effect=OSError()), \
                patch.object(wheels, "publish") as publish, self.assertRaises(OSError):
            wheels.prepare(self.client, self.total, self.final)
        publish.assert_not_called()
        self.assertFalse(self.final.exists())

    def test_bad_cache_or_body_never_published(self):
        self.fixtures()
        name = self.pins["annotated-doc"]["file"]
        self.client.corrupt = name
        with self.assertRaisesRegex(wheels.Refusal, "hash mismatch"):
            wheels.prepare(self.client, self.total, self.final)
        self.assertEqual(list(self.root.iterdir()), [])
        self.client.corrupt = None
        cache = self.root / "cache"
        cache.mkdir()
        (cache / name).write_bytes(b"bad")
        with self.assertRaisesRegex(wheels.Refusal, "hash mismatch"):
            wheels.prepare(self.client, self.total, self.final, cache)
        self.assertEqual((cache / name).read_bytes(), b"bad")
        self.assertFalse(self.final.exists())

    def test_no_overwrite_even_if_empty_destination_appears_at_publish(self):
        self.fixtures()
        publish = wheels.publish

        def race(stage, final):
            final.mkdir()
            publish(stage, final)

        with patch.object(wheels, "publish", race), self.assertRaises(OSError):
            wheels.prepare(self.client, self.total, self.final)
        self.assertEqual(list(self.final.iterdir()), [])
        self.client.calls.clear()
        with self.assertRaises(wheels.Refusal):
            wheels.prepare(self.client, self.total, self.final)
        self.assertFalse(self.client.calls)

    def test_final_verification_failure_discards_stage(self):
        self.fixtures()
        with patch.object(wheels.bundle.cuda, "_select_wheels",
                          side_effect=ValueError("changed stage")) as verify:
            with self.assertRaisesRegex(ValueError, "changed stage"):
                wheels.prepare(self.client, self.total, self.final)
            verify.assert_called_once()
            self.assertEqual(verify.call_args.args[1:], ("3.11", self.pins))
        self.assertEqual(list(self.root.iterdir()), [])

    def test_index_hash_failures(self):
        for dist in ("torch", "pillow"):
            pin = dict(self.pins[dist], sha256="0" * 64)
            with self.assertRaises(wheels.Refusal):
                wheels.resolve(self.client, dist, pin)
            pin = dict(self.pins[dist], file="other-version.whl")
            with self.assertRaises(wheels.Refusal):
                wheels.resolve(self.client, dist, pin)

    def test_budget_and_stream_limit(self):
        with self.assertRaisesRegex(wheels.Refusal, "byte budget"):
            wheels.prepare(self.client, self.total - 1, self.final)
        self.assertFalse(any(m == "GET" and u.endswith(".whl") for m, u in self.client.calls))
        with self.assertRaisesRegex(wheels.Refusal, "oversized"):
            list(self.client.blocks(io.BytesIO(b"abc"), 2))
        self.client.deadline = 0
        with self.assertRaisesRegex(wheels.Refusal, "time budget"):
            wheels.prepare(self.client, self.total, self.final)
        self.assertFalse(self.final.exists())

    def test_url_policy(self):
        for url in ("http://download.pytorch.org/whl/cu126/a.whl",
                    "https://download.pytorch.org.evil/whl/cu126/a.whl",
                    "https://user@download.pytorch.org/whl/cu126/a.whl",
                    "https://download.pytorch.org/whl/cu126/a.whl?key=secret",
                    "https://download.pytorch.org/whl/cu128/a.whl",
                    "https://download.pytorch.org/whl/cu126/%2e%2e/a.whl"):
            with self.subTest(url=url), self.assertRaises(wheels.Refusal):
                wheels.checked(url, wheels.TORCH, "a.whl")

    def test_direct_tls_redirect_and_sanitized_errors(self):
        with patch.object(wheels.http.client, "HTTPSConnection") as connect:
            response = Response()
            response.status = 302
            connect.return_value.getresponse.return_value = response
            client = wheels.Client(30)
            with self.assertRaisesRegex(wheels.Refusal, "302"):
                client.index("https://pypi.org/pypi/test/1/json", {"pypi.org"})
            self.assertEqual(connect.call_count, 1)
            context = connect.call_args.kwargs["context"]
            self.assertTrue(context.check_hostname)
            self.assertEqual(context.verify_mode, ssl.CERT_REQUIRED)
            connect.side_effect = OSError("private error text")
            with redirect_stdout(io.StringIO()) as output:
                self.assertEqual(wheels.main(["--check-index"]), 1)
            self.assertNotIn("private", output.getvalue())


if __name__ == "__main__":
    unittest.main()
