"""Synthetic SSH stdin only. No package installation, network or GPU."""

import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from audit.pod_python_receiver import RAM_ACK, _memory_gate, command, model_summary, summary


SCRIPT = b"""
import json, os, sys
from pathlib import Path
root = Path.cwd()
assert root.stat().st_mode & 0o777 == 0o700
assert root.stat().st_uid == os.getuid() != 0
assert os.getenv('HOME') == os.getenv('TMPDIR') == str(root)
assert not os.getenv('SSH_TEST_SECRET') and not os.access('/root', os.X_OK)
assert sys.flags.isolated and sys.flags.no_site and sys.flags.dont_write_bytecode
assert sys.argv[3:] == ['--output', str(root / 'runtime'), '--cuda-smoke']
assert sys.stdin.read() == ''
print('pip output')
print(json.dumps(dict(imports='passed', cuda_smoke='passed', release_sha256='a'*64)))
"""


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def bundle(script=SCRIPT):
    files = {f"wheels/{i}.whl": str(i).encode() for i in range(72)}
    files.update({"install.py": script, "requirements-cuda.lock": b"lock", "python.tar.gz": b"x"})
    files["manifest.json"] = json.dumps({
        "schema": "wdv3-python-cu126-v1", "release_sha256": "a" * 64,
        "files": {k: digest(v) for k, v in files.items()},
    }).encode()
    return (digest(files["manifest.json"]), digest(script), {k: len(v) for k, v in files.items()},
            b"".join(files[k] for k in sorted(files)))


PROBE = b"""
from pathlib import Path
import json, os, sys
root = Path.cwd()
assert sys.argv == [str(root/'probe.py'), '--app', str(root/'app'),
                    '--models', str(root/'models'), '--work', str(root/'work')]
assert sys.flags.isolated and sys.flags.dont_write_bytecode
assert not (root/'work').exists() and os.getuid() == root.stat().st_uid != 0
assert (root/'models/w.bin').read_bytes() == b'weights'
assert (root/'app/pkg/__init__.py').read_bytes() == b''
print(json.dumps(dict(success=True, stage='passed')))
"""


def models(probe=PROBE):
    files = {"probe.py": probe, "models/w.bin": b"weights", "app/pkg/__init__.py": b""}
    return ({k: (len(v), digest(v)) for k, v in files.items()},
            b"".join(files[k] for k in sorted(files)))


class ProtocolTests(unittest.TestCase):
    def test_closed_cgroup_errors(self):
        for args, expected in ((("cgroup_unbounded",), "unbounded"),
                               (("cgroup_invalid",), "invalid"),
                               (("cgroup_invalid: secret",), "cgroup"),
                               (("cgroup_unbounded", "secret"), "cgroup")):
            with (
                self.subTest(args=args),
                patch.object(Path, "read_text", side_effect=["MemAvailable: 4096 kB\n", "0::/\n"]),
                patch.object(Path, "is_file", return_value=False),
            ):
                output = Mock()
                raw = _memory_gate(Mock(side_effect=ValueError(*args)), output).encode("ascii")
                output.write.assert_not_called()
                self.assertNotIn(b"secret", raw)
                result = model_summary(raw)
                self.assertEqual(result["stage"], "memory_unknown")
                self.assertEqual(result["memory"]["error"], expected)
                result["memory"]["error"] = "cgroup_invalid"
                with self.assertRaises(ValueError):
                    model_summary((json.dumps(result) + "\n").encode("ascii"))

    def test_embedded_ram_gate(self):
        args = (*bundle()[:3], 10)
        self.assertNotIn("cgroup_available", command(*args))
        source = shlex.split(command(*args, extra=models()[0]))[-1]
        self.assertNotIn("psutil", source)
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        base = Path(temp.name).resolve()
        root, membership = base / "controllers", base / "cgroup"
        root.mkdir()
        membership.write_text("0::/\n", encoding="ascii")
        # Inject real temporary counters through the runtime's fixture arguments.
        source = source.rsplit("\n_receive(", 1)[0].replace(
            "return _memory_gate(cgroup_available, output)",
            f"return _memory_gate(lambda host: cgroup_available(host, Path({str(root)!r}), "
            f"Path({str(membership)!r})), output)")
        source = source.replace('Path("/proc/meminfo")', f"Path({str(base / 'meminfo')!r})")
        source = source.replace('Path("/proc/self/cgroup").read_text', f"Path({str(membership)!r}).read_text")
        source = source.replace('root = Path("/sys/fs/cgroup")', f"root = Path({str(root)!r})")
        namespace = {}
        exec(source, namespace)
        threshold = 2816 * 1024**2
        (base / "meminfo").write_text(f"MemAvailable:   {threshold // 1024} kB\n", encoding="ascii")
        (root / "memory.max").write_text(str(threshold + 1), encoding="ascii")
        usage = root / "memory.current"
        usage.write_text("1", encoding="ascii")

        def gate(expected):
            output = Mock()
            refusal = namespace["_ram"](output)
            if not expected:
                output.write.assert_not_called()
                output.flush.assert_not_called()
                return refusal.encode("ascii")
            self.assertIsNone(refusal)
            output.flush.assert_called_once_with()
            output.write.assert_called_once()
            return output.write.call_args.args[0]

        self.assertEqual(gate(True), b"WDV3-RAM-OK-v1\n")
        usage.write_text("2", encoding="ascii")
        low = gate(False)
        self.assertEqual(model_summary(low)["stage"], "memory_low")
        self.assertNotIn(base.name.encode(), low)
        usage.unlink()
        unknown = gate(False)
        self.assertNotIn(base.name.encode(), unknown)
        self.assertEqual(model_summary(unknown)["stage"], "memory_unknown")
        self.assertFalse(model_summary(unknown)["memory"]["usage"])
        membership.write_text("5:memory:/\n", encoding="ascii")
        (root / "memory").mkdir()
        (root / "memory/memory.limit_in_bytes").write_text(str(2 * threshold), encoding="ascii")
        (root / "memory/memory.usage_in_bytes").write_text("0", encoding="ascii")
        (base / "meminfo").write_text(f"MemAvailable: {threshold // 1024 - 1} kB\n", encoding="ascii")
        host_low = model_summary(gate(False))
        self.assertEqual(host_low["stage"], "memory_low")
        self.assertEqual(host_low["memory"]["cgroup"], "v1")
        (base / "meminfo").write_text("MemAvailable: 999999999 MB\n", encoding="ascii")
        self.assertEqual(model_summary(gate(False))["memory"]["error"], "meminfo")
        for bad in (low.replace(b'"low"', b'"private"'), low.replace(b'"v2"', b'"v3"'),
                    low.replace(b'"memory_low"', b'"memory_unknown"'),
                    low.replace(b'"membership": true', b'"membership": 1'),
                    low.replace(b'"memory": {', b'"memory": {"path":"secret",'), RAM_ACK + low):
            with self.assertRaises(ValueError):
                model_summary(bad)
        with self.assertRaises(ValueError):
            summary(low)

    def test_extra_bounds(self):
        args = (*bundle()[:3], 10)
        extra, _ = models()
        cmd = command(*args, extra=extra)
        self.assertLess(len(cmd.encode()), 100 * 1024)
        compile(shlex.split(cmd)[-1], "<receiver>", "exec")
        pin = extra["probe.py"]
        for key in ("app/../x", "app//x", "app/x/.", "/app/x", "app/a\\x", "models/$a",
                    "app/pkg", "probe.py/x", "pack/install.py", "models/.hidden"):
            with self.assertRaises(ValueError):
                command(*args, extra={**extra, key: pin})
        for bad in ({}, {"probe.py": pin}, {**extra, "probe.py": (True, pin[1])},
                    {**extra, "probe.py": (1, "x")}, {**extra, "models/x": (9 << 30, pin[1])},
                    {**extra, **{f"app/{i}{'x'*180}": pin for i in range(400)}}):
            with self.assertRaises(ValueError):
                command(*args, extra=bad)

    def test_model_reply(self):
        ok = b'{"success":true,"stage":"passed"}\n'
        good = b'{"success":true,"stage":"passed","probe":' + ok.rstrip() + b'}\n'
        fail = b'{"success":false,"stage":"probe","probe":{"success":false,"stage":"cuda"}}\n'
        validator = Mock(side_effect=json.loads)
        with patch.dict(sys.modules, {"audit.pod_model_probe": Mock(summary=validator)}):
            self.assertTrue(model_summary(good)["success"])
            validator.assert_called_once_with(ok)
            self.assertFalse(model_summary(fail)["success"])
            validator.side_effect = ValueError("private error")
            with self.assertRaisesRegex(ValueError, "^invalid model response$"):
                model_summary(good)
        self.assertFalse(model_summary(b'{"success":false,"stage":"cuda"}\n')["success"])
        for raw in (ok, good + good, b" " * 8192 + good, good.replace(b"true", b"false", 1),
                    good.replace(b'"probe":', b'"other":'),
                    good.replace(b'"probe":{', b'"probe":{"success":false,'),
                    good.replace(b'"probe":{', b'"probe":{"pad":"' + b"x"*4096 + b'",'),
                    good.replace(ok.rstrip(), b'{"success":false,"stage":"cuda"}')):
            with self.assertRaises(ValueError):
                model_summary(raw)
        with self.assertRaises(ValueError):
            summary(good)

    def test_bad_parameters(self):
        manifest, script, sizes, _ = bundle()
        for key in ("wheels/../x.whl", "wheels/$x.whl", "/tmp/b.whl", "wheels/a.whl\n"):
            altered = sizes.copy()
            altered[key] = altered.pop("wheels/0.whl")
            with self.assertRaises(ValueError):
                command(manifest, script, altered, 5)
        for args in [(manifest, script, {}, 5), ("x", script, sizes, 5),
                     (manifest, script, sizes, True), (manifest, script, sizes, 0),
                     (manifest, script, dict(sizes, **{"install.py": -1}), 5)]:
            with self.assertRaises(ValueError):
                command(*args)

    def test_closed_reply(self):
        good = b'{"success":true,"stage":"passed"}\n'
        self.assertTrue(summary(good)["success"])
        for raw in (good + good, good.rstrip(), b" " * 4096 + good, good.replace(b"true", b"1"),
                    good.replace(b"true", b"false"), good.replace(b"passed", b"cuda"),
                    b'{"success":false,"stage":"secret"}\n',
                    b'{"success":false,"success":true,"stage":"passed"}\n',
                    b'{"success":true,"stage":"passed","extra":0}\n', b"\xff\n"):
            with self.assertRaisesRegex(ValueError, "^invalid smoke response$"):
                summary(raw)


@unittest.skipUnless(sys.platform == "linux", "Linux receiver")
class ReceiverTests(unittest.TestCase):
    def test_refusal_before_ack_and_body(self):
        source = shlex.split(command(*bundle()[:3], 10, extra=models()[0]))[-1]
        # Force each refusal without depending on the machine's free RAM/disk.
        storage = source.replace("fs.f_bavail * fs.f_frsize < required", "True")
        low = source.replace("free = available(host)", "free = 0").replace(
            "fs.f_bavail * fs.f_frsize < required", "False")
        for program, expected in ((storage, "storage"), (low, "memory_low")):
            with self.subTest(stage=expected):
                def roots():
                    return {p for parent in ("/tmp", "/var/tmp")
                            for p in Path(parent).glob("wdv3-smoke-*")}

                before = roots()
                with subprocess.Popen(["/usr/bin/python3", "-ISB", "-c", program],
                                      stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                      stderr=subprocess.PIPE) as proc:
                    # Keep stdin open: attempting to read even one byte would block.
                    try:
                        self.assertEqual(proc.wait(timeout=5), 0)
                    finally:
                        if proc.poll() is None:
                            proc.kill()
                    self.assertEqual(proc.stderr.read(), b"")
                    self.assertEqual(model_summary(proc.stdout.read())["stage"], expected)
                self.assertEqual(roots() - before, set())

    def invoke(self, script=SCRIPT, mutate=lambda b: b, seconds=6, wrong_pin=False, probe=None):
        manifest, pin, sizes, raw = bundle(script)
        extra, suffix = models(probe) if probe else (None, b"")
        raw += suffix
        cmd = command(manifest, "0" * 64 if wrong_pin else pin, sizes, seconds, extra=extra)
        result = subprocess.run(["/bin/sh", "-c", cmd], input=mutate(raw),
                                capture_output=True, timeout=12, check=True,
                                env={"SSH_TEST_SECRET": "hidden"})
        self.assertEqual(result.stderr, b"")
        if probe:
            if not result.stdout.startswith(RAM_ACK):
                refusal = model_summary(result.stdout)
                if refusal["stage"] in ("memory_low", "memory_unknown"):
                    self.skipTest("model receiver requires verified available RAM")
                self.fail(refusal["stage"])
            with patch.dict(sys.modules, {"audit.pod_model_probe": Mock(summary=json.loads)}):
                return model_summary(result.stdout[len(RAM_ACK):])["stage"]
        return summary(result.stdout)["stage"]

    def test_model_stream(self):
        script = SCRIPT + b"""
exe = root/'runtime/venv/bin/python'
exe.parent.mkdir(parents=True)
exe.symlink_to(sys.executable)
"""
        self.assertEqual(self.invoke(script, probe=PROBE), "passed")
        self.assertEqual(self.invoke(script, probe=PROBE, mutate=lambda b: b[:-1]), "stream")
        self.assertEqual(self.invoke(script, probe=PROBE, mutate=lambda b: b[:-1]+b"x"), "integrity")
        self.assertEqual(self.invoke(script, probe=PROBE+b"raise SystemExit(1)"), "probe")
        self.assertEqual(self.invoke(script, probe=PROBE+b"print('secret')"), "probe")
        self.assertEqual(self.invoke(script, probe=PROBE+b"import time; time.sleep(20)", seconds=1),
                         "timeout")

    def test_private_install_and_cleanup(self):
        if os.getuid() == 0:
            script = b"import os\nassert not os.getgroups() and os.getresuid() == (65534,)*3\n" + SCRIPT
        else:
            script = SCRIPT
        def roots():
            return {p for parent in ("/tmp", "/var/tmp") for p in Path(parent).glob("wdv3-smoke-*")}
        before = roots()
        self.assertEqual(self.invoke(script), "passed")
        self.assertEqual(roots() - before, set())

    def test_exact_stream_and_pins(self):
        self.assertEqual(self.invoke(mutate=lambda b: b[:-1]), "stream")
        self.assertEqual(self.invoke(mutate=lambda b: b + b"x"), "stream")
        self.assertEqual(self.invoke(mutate=lambda b: b[:-1] + b"x"), "integrity")
        self.assertEqual(self.invoke(wrong_pin=True), "integrity")

    def test_no_false_success(self):
        self.assertEqual(self.invoke(SCRIPT + b"raise RuntimeError('CUDA unavailable')"), "cuda")
        self.assertEqual(self.invoke(SCRIPT + b"raise SystemExit('secret')"), "install")
        self.assertEqual(self.invoke(SCRIPT.replace(b"cuda_smoke='passed'", b"cuda_smoke='unverified'")),
                         "receipt")
        self.assertEqual(self.invoke(SCRIPT + b"import time; time.sleep(20)", seconds=1), "timeout")
