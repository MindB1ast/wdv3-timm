import contextlib
from email.message import Message
import hashlib
import io
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from audit import cuda_autotest as test


def success(device):
    return {"ok": True, "device": device, "model": "wd-vit-v3", "classes": 10861,
            "scores_sha256": "a" * 64, "ms": 14, "torch": "2.7.1+cu126", "cuda": "12.6"}


class Reply(io.BytesIO):
    def __init__(self, status, body=b"", headers=()):
        super().__init__(body)
        self.status = status
        self.headers = Message()
        for field, value in headers:
            self.headers[field] = value


class DownloadTests(unittest.TestCase):
    pin = (3, hashlib.sha256(b"abc").hexdigest())

    def test_pins_match_published_files(self):
        self.assertEqual(test.PINS, {
            "config.json": (684, "038b25b517e0511475195bd1a45a19710929a3f2afa8f96d002ee28e1115dc1f"),
            "selected_tags.csv": (308468, "298633d94d0031d2081c0893f29c82eab7f0df00b08483ba8f29d1e979441217"),
            "model.safetensors": (378417260, "ee78db0cd9f1c7e01578cc89661a10c73675d60c30e235e505c391f57ea4d4e5"),
        })

    def test_hub_cache_and_cdn_redirects_preserve_only_fixed_get_headers(self):
        name = "model.safetensors"
        cache = f"/api/resolve-cache/models/{test.REPO}/{test.REVISION}/{name}?etag=example"
        cdn = "cas-bridge.xethub.hf.co"
        body = Reply(206, b"abc", [("Content-Length", "3"), ("Content-Range", "bytes 0-2/3")])
        responses = [
            Reply(307, headers=[("Location", cache)]),
            Reply(302, headers=[("Location", f"https://{cdn}/blob/abc?Signature=example")]),
            body,
        ]
        connections = [Mock(getresponse=Mock(return_value=response)) for response in responses]
        out = io.BytesIO()
        with patch.object(test.http.client, "HTTPSConnection", side_effect=connections) as open_conn:
            test.download(name, out, self.pin, tls=None)
        self.assertEqual(out.getvalue(), b"abc")
        self.assertEqual([call.args[0] for call in open_conn.call_args_list],
                         [test.HUB, test.HUB, cdn])
        expected_paths = [f"/{test.REPO}/resolve/{test.REVISION}/{name}", cache,
                          "/blob/abc?Signature=example"]
        for conn, path in zip(connections, expected_paths):
            conn.request.assert_called_once_with("GET", path, headers={"Accept-Encoding": "identity",
                                                                      "Range": "bytes=0-2"})
            conn.close.assert_called_once()

    def test_unsafe_redirects_never_open_second_connection(self):
        for location in ("http://cdn-lfs.hf.co/file", "//cdn-lfs.hf.co/file",
                         "https://cdn-lfs.hf.co.evil.example/file", "https://cdn-lfs.hf.co:443/file",
                         "https://user@cdn-lfs.hf.co/file", "https://cdn-lfs.hf.co/a/../b",
                         "https://huggingface.co/somewhere-else"):
            with self.subTest(location=location):
                conn = Mock(getresponse=Mock(return_value=Reply(302, headers=[("Location", location)])))
                with patch.object(test.http.client, "HTTPSConnection", return_value=conn) as open_conn:
                    with self.assertRaisesRegex(test.Refused, "^redirect$"):
                        test.download("config.json", io.BytesIO(), self.pin, tls=None)
                open_conn.assert_called_once()

    def test_refuses_bad_lengths_hash_encoding_and_auth(self):
        for status, body, extra, stage in (
            (200, b"ab", [], "size"),
            (200, b"abcd", [], "size"),
            (200, b"xyz", [], "sha256"),
            (200, b"abc", [("Content-Encoding", "gzip")], "size"),
            (200, b"abc", [("Content-Length", "3")], "size"),
            (206, b"abc", [("Content-Range", "bytes 1-3/4")], "size"),
            (401, b"not public", [], "download"),
        ):
            with self.subTest(status=status, body=body, extra=extra):
                reply = Reply(status, body, [("Content-Length", "3"), *extra])
                with patch.object(test.http.client, "HTTPSConnection",
                                  return_value=Mock(getresponse=Mock(return_value=reply))):
                    with self.assertRaisesRegex(test.Refused, f"^{stage}$"):
                        test.download("config.json", io.BytesIO(), self.pin, tls=None)


class ResourceTests(unittest.TestCase):
    def test_visible_parent_cgroup_limits_host_availability(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            proc, cg = root / "proc", root / "cgroup data"
            proc.mkdir()
            parent = cg / "parent"
            leaf = parent / "leaf"
            leaf.mkdir(parents=True)
            meminfo = root / "meminfo"
            meminfo.write_text("MemAvailable: 8388608 kB\n", "ascii")
            (proc / "cgroup").write_text("0::/parent/leaf\n", "ascii")
            mount = cg.as_posix().replace(" ", r"\040")
            (proc / "mountinfo").write_text(f"20 10 0:24 / {mount} ro - cgroup2 cgroup rw\n",
                                           "ascii")
            (cg / "cgroup.controllers").write_text("memory", "ascii")
            (leaf / "memory.max").write_text("max", "ascii")
            (leaf / "memory.current").write_text("1", "ascii")
            (parent / "memory.max").write_text("1000", "ascii")
            (parent / "memory.current").write_text("600", "ascii")
            self.assertEqual(test.available_ram(proc, meminfo), 400)

    def test_memory_reserve_boundary(self):
        with patch.object(test, "available_ram", return_value=768 * test.MIB + 100):
            test.admit_ram(100)
            with self.assertRaisesRegex(test.Refused, "^memory$"):
                test.admit_ram(101)

    def test_disk_reserve_refuses_before_downloading(self):
        size = sum(size for size, _ in test.PINS.values()) + 64 * test.MIB
        with patch.object(test.shutil, "disk_usage", return_value=SimpleNamespace(free=size - 1)), \
                patch.object(test, "download") as download:
            with self.assertRaisesRegex(test.Refused, "^disk$"):
                test.download_model(Path("unopened"))
        download.assert_not_called()


class InferenceTests(unittest.TestCase):
    def test_no_gpu_device_node_refuses_even_without_torch_or_network(self):
        with patch.object(test, "CUDA_CONTROL", Mock(is_char_device=Mock(return_value=False))), \
                patch.dict(sys.modules, torch=None), patch.object(test, "admit_ram") as ram, \
                patch.object(test, "download_model") as download:
            self.assertEqual(test.infer(Path("unused"), cpu=False), {"ok": False, "stage": "device"})
        ram.assert_not_called()
        download.assert_not_called()

    def test_no_cuda_fails_before_download_without_fallback(self):
        cuda = Mock(is_available=Mock(return_value=False))
        torch = SimpleNamespace(__version__=test.TORCH, version=SimpleNamespace(cuda=test.CUDA),
                                cuda=cuda, device=Mock())
        with patch.dict(sys.modules, torch=torch), patch.object(test, "admit_ram"), \
                patch.object(test, "CUDA_CONTROL", Mock(is_char_device=Mock(return_value=True))), \
                patch.object(test, "download_model") as download:
            self.assertEqual(test.infer(Path("unused"), cpu=False), {"ok": False, "stage": "device"})
        torch.device.assert_called_once_with("cuda:0")
        cuda.mem_get_info.assert_not_called()
        download.assert_not_called()

    def test_explicit_cpu_runs_the_same_pinned_loading_and_forward_path(self):
        device = SimpleNamespace(type="cpu")
        cuda = Mock()
        torch = SimpleNamespace(__version__=test.TORCH, version=SimpleNamespace(cuda=test.CUDA),
                                cuda=cuda, device=Mock(return_value=device), set_num_threads=Mock())
        network = Mock(parameters=Mock(return_value=iter([SimpleNamespace(device=device)])),
                       buffers=Mock(return_value=iter([])))
        timm = SimpleNamespace(create_model=Mock(return_value=Mock(eval=Mock(return_value=network))))
        state = object()
        safetensors = SimpleNamespace(load_file=Mock(return_value=state))
        batch = object()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "config.json").write_text('{"num_classes":10861}', "utf-8")
            (path / "selected_tags.csv").write_text(
                "name\n" + "".join(f"tag_{n}\n" for n in range(10861)), "utf-8")
            with patch.dict(sys.modules, {"torch": torch, "timm": timm, "safetensors.torch": safetensors}), \
                    patch.object(test, "CUDA_CONTROL") as control, patch.object(test, "admit_ram"), \
                    patch.object(test, "download_model") as download, \
                    patch.object(test, "model_input", return_value=batch), \
                    patch.object(test, "scores_digest", return_value=("a" * 64, 14)) as forward:
                self.assertEqual(test.infer(path, cpu=True), success("cpu"))
            download.assert_called_once_with(path)
            timm.create_model.assert_called_once_with(f"local-dir:{path}", pretrained=False)
            safetensors.load_file.assert_called_once_with(path / "model.safetensors", device="cpu")
        control.is_char_device.assert_not_called()
        cuda.is_available.assert_not_called()
        network.load_state_dict.assert_called_once_with(state, strict=True)
        network.to.assert_called_once_with(device)
        forward.assert_called_once_with(torch, network, batch, device)

    def test_scores_hash_is_from_one_forward_and_synchronized_cuda(self):
        device = SimpleNamespace(type="cuda")
        torch = SimpleNamespace(float32=object(), cuda=Mock(), isfinite=Mock(),
                                inference_mode=contextlib.nullcontext)
        network = Mock()
        batch = SimpleNamespace(device=device, shape=(1, 3, 448, 448), dtype=torch.float32)
        logits = network.return_value
        logits.device, logits.shape, logits.dtype = device, (1, 10861), torch.float32
        as_array = logits.sigmoid.return_value.cpu.return_value.numpy.return_value
        as_array.astype.return_value.tobytes.return_value = b"float32 scores"
        torch.isfinite.return_value.all.return_value.item.return_value = True
        with patch.object(test.time, "monotonic", side_effect=[10.0, 10.125]):
            digest, elapsed = test.scores_digest(torch, network, batch, device)
        self.assertEqual(digest, hashlib.sha256(b"float32 scores").hexdigest())
        self.assertEqual(elapsed, 125)
        network.assert_called_once_with(batch)
        logits.sigmoid.assert_called_once()
        as_array.astype.assert_called_once_with("<f4", copy=False)
        self.assertEqual([call.args for call in torch.cuda.synchronize.call_args_list], [(device,), (device,)])
        logits.device = SimpleNamespace(type="cpu")
        with self.assertRaisesRegex(test.Refused, "^forward$"):
            test.scores_digest(torch, network, batch, device)


class EntryTests(unittest.TestCase):
    def run_main(self, args, result):
        stdout, stderr = io.StringIO(), io.StringIO()
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(test, "TMP", Path(directory)), patch.object(test.sys, "platform", "linux"), \
                patch.object(test.sys, "version_info", (3, 11)), \
                patch.object(test.os, "geteuid", create=True, return_value=10001), \
                patch.object(test, "run_worker", side_effect=result if isinstance(result, Exception) else None,
                             return_value=result) as worker, \
                patch.object(test.signal, "pause", create=True, side_effect=test.Stopped) as idle, \
                contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = test.main(args)
            claim = (Path(directory) / test.CLAIM).exists()
        self.assertEqual(stderr.getvalue(), "")
        self.assertEqual(len(stdout.getvalue().splitlines()), 1)
        return code, stdout.getvalue(), worker, idle, claim

    def test_live_success_claims_runs_once_and_idles(self):
        code, line, worker, idle, claim = self.run_main([], success("cuda"))
        self.assertEqual(code, 0)
        self.assertEqual(line, 'WDV3_AUTOTEST_V1 {"ok":true,"device":"cuda","model":"wd-vit-v3",'
                               '"classes":10861,"scores_sha256":"' + "a" * 64 +
                               '","ms":14,"torch":"2.7.1+cu126","cuda":"12.6"}\n')
        self.assertTrue(claim)
        self.assertEqual(worker.call_args.args[1], False)
        worker.assert_called_once()
        idle.assert_called_once()

    def test_live_refusal_exits_one_with_exact_ci_record(self):
        code, line, worker, idle, claim = self.run_main([], {"ok": False, "stage": "device"})
        self.assertEqual(code, 1)
        self.assertEqual(line, 'WDV3_AUTOTEST_V1 {"ok":false,"stage":"device"}\n')
        self.assertTrue(claim)
        worker.assert_called_once()
        idle.assert_not_called()

    def test_unexpected_error_never_leaks_exception_details(self):
        code, line, worker, idle, claim = self.run_main([], ValueError("private URL or error"))
        self.assertNotEqual(code, 0)
        self.assertEqual(line, 'WDV3_AUTOTEST_V1 {"ok":false,"stage":"worker"}\n')
        self.assertTrue(claim)
        worker.assert_called_once()
        idle.assert_not_called()

    def test_ci_is_cpu_without_claim_or_idle(self):
        code, line, worker, idle, claim = self.run_main(["--ci-check"], success("cpu"))
        self.assertEqual(code, 0)
        self.assertIn('"device":"cpu"', line)
        self.assertEqual(worker.call_args.args[1], True)
        self.assertFalse(claim)
        idle.assert_not_called()

    def test_restart_claim_survives_failure_and_rejects_reuse(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(test, "TMP", Path(directory)):
            test.claim_attempt()
            with self.assertRaisesRegex(test.Refused, "^already_attempted$"):
                test.claim_attempt()

    def test_protocol_rejects_cpu_success_for_live_and_unknown_failure_details(self):
        with self.assertRaisesRegex(test.Refused, "^worker$"):
            test.worker_result(test.compact(success("cpu")).encode("ascii"), 0, cpu=False)
        self.assertEqual(test.worker_result(b'{"ok":false,"stage":"private URL"}', 1, cpu=False),
                         {"ok": False, "stage": "worker"})
        self.assertEqual(test.worker_result(b'{"ok":false,"stage":"device"}', 1, cpu=False),
                         {"ok": False, "stage": "device"})

    def test_timeout_kills_worker_once_without_retry(self):
        child = Mock(communicate=Mock(side_effect=subprocess.TimeoutExpired("worker", 240)),
                     poll=Mock(return_value=None))
        with patch.object(test.subprocess, "Popen", return_value=child) as start, \
                patch.object(test.signal, "pthread_sigmask", create=True), \
                patch.object(test.signal, "SIG_BLOCK", create=True), \
                patch.object(test.signal, "SIG_SETMASK", create=True):
            with self.assertRaisesRegex(test.Refused, "^timeout$"):
                test.run_worker(Path("unused"), cpu=False)
        start.assert_called_once()
        child.communicate.assert_called_once_with(timeout=test.CUDA_TIMEOUT)
        child.kill.assert_called_once()
        child.wait.assert_called_once()


if __name__ == "__main__":
    unittest.main()
