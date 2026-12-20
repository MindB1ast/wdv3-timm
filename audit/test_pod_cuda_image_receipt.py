"""Tiny admitted context and fake Docker runner only."""
from contextlib import redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from Scripts.low_ram_monitor import LowRamMonitor, LowRamRefusal
from . import pod_cuda_image as build, pod_cuda_image_receipt as receipt
from .test_pod_cuda_image import _fake_debs, _fake_root, _fake_wheelhouse, _small_expected, _sums_sha


IMAGE = "a"*64
REF = "sha256:" + IMAGE


class ImageReceipt(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            LowRamMonitor().preflight()
        except LowRamRefusal as exc:
            raise unittest.SkipTest("768 MiB reserve unavailable") from exc

    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.ctx, self.out = root / "context", root / "stage"
        self.out.mkdir()
        self.target = self.out / "cuda-image.json"
        wheels = root / "wheels"
        fake = _small_expected({"torch": None, "pillow": None})
        pins = _small_expected(_fake_wheelhouse(wheels, fake))
        debs = _fake_debs(root / "debs")
        sums = _sums_sha(debs)
        info = build.assemble(self.ctx, wheels, debs, root=_fake_root(root / "src"),
                              expected_wheels=pins, expected_deb_sums_sha256=sums)
        self.args = dict(context=self.ctx, wheelhouse=wheels, debs_dir=debs,
                         expected_manifest_sha256=info["manifest_sha256"],
                         expected_deb_sums_sha256=sums, approved_image=IMAGE, output_dir=self.out)
        self.files = {name: hashlib.sha256((self.ctx / "app" / name).read_bytes()).hexdigest()
                      for name in build.ALLOWLIST}
        self.inspect = (REF + " null\n").encode()
        self.output = "".join(v + "\n" for v in self.files.values()).encode()
        self.run = self.enterContext(patch.object(receipt.subprocess, "run", side_effect=self.runner))

    def runner(self, argv, **kwargs):
        self.assertEqual(argv[:2], ["/usr/bin/docker", "--host=unix:///var/run/docker.sock"])
        self.assertEqual(kwargs, dict(stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                     stderr=subprocess.DEVNULL, check=True, timeout=30,
                                     env={"PATH": "/usr/bin:/bin", "HOME": "/nonexistent"}))
        if argv[2] == "image":
            self.assertEqual(argv[3:], ["inspect", "--format", "{{.Id}} {{json .Config.Volumes}}", REF])
            return subprocess.CompletedProcess(argv, 0, self.inspect)
        self.assertRegex(argv[4], r"^--name=wdv3-probe-[a-f0-9]{32}$")
        self.assertRegex(argv[5], r"^--label=wdv3\.cuda-image-probe=[a-f0-9]{64}$")
        self.assertEqual(argv[2:], [
            "run", "--rm", argv[4], argv[5], "--pull=never", "--network=none", "--read-only", "--user=10001:10001",
            "--runtime=runc", "--cap-drop=ALL", "--security-opt=no-new-privileges",
            "--no-healthcheck", "--pids-limit=16", "--entrypoint=/usr/local/bin/python3",
            REF, "-I", "-S", "-B", "-c", receipt._PROBE, *build.ALLOWLIST])
        return subprocess.CompletedProcess(argv, 0, self.output)

    def run_probe(self):
        root = str(self.ctx / "app")
        code = receipt._PROBE.replace('root = "/app"', f"root = {root!r}")
        out = io.StringIO()
        with patch.object(sys, "argv", ["-c", *build.ALLOWLIST]), redirect_stdout(out):
            exec(compile(code, "<image probe>", "exec"), {})
        return out.getvalue().encode("ascii")

    def test_real_probe_checks_tree_and_returns_only_hashes(self):
        self.assertEqual(self.run_probe(), self.output)
        extra = self.ctx / "app/extra"
        extra.write_bytes(b"other")
        with self.assertRaises(SystemExit):
            self.run_probe()
        extra.unlink()
        (self.ctx / "app/wdv3_server/cuda_service.py").unlink()
        with self.assertRaises(SystemExit):
            self.run_probe()
        self.run.assert_not_called()

    def test_real_probe_rejects_walk_failure(self):
        scan = os.scandir

        def denied(path):
            # Even an unreadable empty subdirectory must not be silently skipped.
            if Path(path).name == "unreadable":
                raise PermissionError
            return scan(path)

        (self.ctx / "app/unreadable").mkdir()
        with patch.object(os, "scandir", denied), self.assertRaises(SystemExit):
            self.run_probe()

    def test_real_probe_rejects_symlink_even_with_matching_bytes(self):
        path = self.ctx / "app/wdv3_server/lifecycle.py"
        original = path.rename(self.out / "lifecycle.py")
        try:
            path.symlink_to(original)
        except (OSError, NotImplementedError):
            self.skipTest("symlinks unavailable")
        with self.assertRaises(SystemExit):
            self.run_probe()

    def interrupted(self, failure, fault=None):
        cid = "c"*64
        state = dict(operations=[], alive=False)

        def run(argv, **kwargs):
            if argv[2] == "image":
                return self.runner(argv, **kwargs)
            if argv[2] == "run":
                self.runner(argv, **kwargs)
                state.update(alive=True, name=argv[4].split("=")[1], owner=argv[5].split("=")[2])
                raise failure
            self.assertEqual(argv[:3], [*receipt._DOCKER, "container"])
            self.assertTrue(0 < kwargs["timeout"] <= 6)
            self.assertTrue(kwargs["check"])
            op = argv[3]
            state["operations"].append(op)
            if op == "inspect":
                self.assertEqual(argv[4:], ["--format", receipt._OWNER_FORMAT, state["name"]])
                fields = dict(cid=cid, name="/" + state["name"], image=REF,
                              label=state["owner"], path="/usr/local/bin/python3")
                if fault in fields:
                    fields[fault] = "foreign"
                output = (" ".join(fields.values()) + "\n").encode()
            elif op == "rm":
                self.assertEqual(argv[4:], ["--force", cid])
                if fault == "rm":
                    raise subprocess.TimeoutExpired("cleanup", 6)
                state["alive"] = fault == "still_running"
                output = (cid + "\n").encode()
            else:
                self.assertEqual(argv[3:], ["ls", "--all", "--no-trunc", "--filter", "id=" + cid,
                                            "--format", "{{.ID}}"])
                output = (cid + "\n").encode() if state["alive"] else b""
            return subprocess.CompletedProcess(argv, 0, output)

        self.run.side_effect = run
        with self.assertRaises(type(failure)) as caught:
            receipt.prepare(**self.args)
        self.assertIs(caught.exception, failure)
        self.assertFalse(self.target.exists())
        self.assertEqual(failure.probe_status, dict(probe=state["name"], outcome="unknown",
                                                   cleanup="unknown" if fault else "removed"))
        return state

    def test_running_probe_timeout_and_interrupt_remove_only_its_full_id(self):
        first = self.interrupted(subprocess.TimeoutExpired("run", 30))
        second = self.interrupted(KeyboardInterrupt())
        for state in (first, second):
            self.assertFalse(state["alive"])
            self.assertEqual(state["operations"], ["inspect", "rm", "ls"])
        self.assertNotEqual(first["name"], second["name"])
        self.assertNotEqual(first["owner"], second["owner"])

    def test_unverified_owner_or_failed_cleanup_is_unknown(self):
        for fault in ("cid", "name", "image", "label", "path", "rm", "still_running"):
            state = self.interrupted(subprocess.TimeoutExpired("run", 30), fault)
            self.assertTrue(state["alive"])
            self.assertEqual(state["operations"], {"rm": ["inspect", "rm"],
                                                   "still_running": ["inspect", "rm", "ls"]}.get(fault, ["inspect"]))

    def test_exact_record_and_separate_operator_report(self):
        args = self.args
        out = io.StringIO()
        with redirect_stdout(out):
            status = receipt.main(["--context", str(self.ctx), "--wheels", str(args["wheelhouse"]),
                                   "--debs", str(args["debs_dir"]), "--output-dir", str(self.out),
                                   "--approved-image", IMAGE,
                                   "--expected-manifest-sha256", args["expected_manifest_sha256"],
                                   "--expected-deb-sums-sha256", args["expected_deb_sums_sha256"]])
        self.assertEqual(status, 0)
        body = self.target.read_bytes()
        code = {name: self.files[f"wdv3_server/{name}.py"]
                for name in ("lifecycle", "lifecycle_cuda", "cuda_service")}
        self.assertEqual(json.loads(body), {"image": IMAGE, "code": code})
        self.assertEqual(json.loads(out.getvalue()), dict(
            ok=True, image=IMAGE, manifest_sha256=args["expected_manifest_sha256"],
            deb_sums_sha256=args["expected_deb_sums_sha256"], files_checked=len(self.files),
            record_sha256=hashlib.sha256(body).hexdigest()))
        self.assertEqual(self.run.call_count, 2)
        with self.assertRaises(build.BuildRefusal):
            receipt.prepare(**args)
        self.assertEqual(self.run.call_count, 2)
        self.assertEqual(self.target.read_bytes(), body)

    def test_requires_full_admission_before_docker(self):
        for change in (dict(approved_image="latest"), dict(approved_image=REF), dict(approved_image="a"*12),
                       dict(wheelhouse=None), dict(debs_dir=None), dict(expected_manifest_sha256=None),
                       dict(expected_manifest_sha256="b"*64), dict(expected_deb_sums_sha256="b"*64),
                       dict(output_dir=self.ctx)):
            with self.assertRaises(build.BuildRefusal):
                receipt.prepare(**dict(self.args, **change))
        with patch.object(build, "verify_context", return_value={"ok": True, "admission": False}):
            with self.assertRaises(build.BuildRefusal):
                receipt.prepare(**self.args)
        for path in (next(self.args["wheelhouse"].glob("*.whl")), next(self.args["debs_dir"].glob("*.deb")),
                     self.ctx / "app/wdv3_server/lifecycle.py"):
            body = path.read_bytes()
            path.write_bytes(b"changed")
            with self.assertRaises(build.BuildRefusal):
                receipt.prepare(**self.args)
            path.write_bytes(body)
        self.run.assert_not_called()
        self.assertFalse(self.target.exists())

    def test_unapproved_or_volume_image_never_runs(self):
        for data in ("sha256:" + "b"*64 + " null\n", REF + ' {"/app":{}}\n', REF + " null\nextra\n"):
            self.inspect = data.encode()
            with self.assertRaises(build.BuildRefusal):
                receipt.prepare(**self.args)
        self.assertEqual([c.args[0][2] for c in self.run.call_args_list], ["image"]*3)
        self.assertFalse(self.target.exists())

    def test_strict_probe_and_non_runtime_drift(self):
        original = self.output
        for changed in (original[:-1], original + b"\n", original.upper(),
                        original.replace(self.files["wdv3_server/lifecycle_cuda.py"].encode(), b"b"*64),
                        original.replace(self.files["manager/optimizer_contract.py"].encode(), b"b"*64)):
            self.output = changed
            with self.assertRaises(build.BuildRefusal):
                receipt.prepare(**self.args)
        self.assertFalse(self.target.exists())

    def test_changed_context_and_timeout_do_not_publish(self):
        self.run.side_effect = subprocess.TimeoutExpired("fake", 30)
        with self.assertRaises(subprocess.TimeoutExpired):
            receipt.prepare(**self.args)

        def mutate(argv, **kwargs):
            if argv[2] == "run":
                (self.ctx / "app/wdv3_server/cuda_service.py").write_bytes(b"other")
            return self.runner(argv, **kwargs)

        self.run.side_effect = mutate
        with self.assertRaises(build.BuildRefusal):
            receipt.prepare(**self.args)
        self.assertEqual(list(self.out.iterdir()), [])

    def test_concurrent_publication_does_not_replace_winner(self):
        link = receipt.os.link

        def race(tmp, target):
            self.target.write_bytes(b"winner")
            link(tmp, target)

        with patch.object(receipt.os, "link", side_effect=race), self.assertRaises(FileExistsError):
            receipt.prepare(**self.args)
        self.assertEqual(list(self.out.iterdir()), [self.target])
        self.assertEqual(self.target.read_bytes(), b"winner")
