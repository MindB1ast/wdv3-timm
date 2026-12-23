"""Light context tests on a fake tree: no Docker, network, GPU or weights.

The gated class needs the usual 768 MiB reserve; the error class is pure
logic on tiny fake files (missing modules, substituted wheels, bad
Python, incomplete cp312 lock) and never publishes a context.
"""
import hashlib
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from Scripts.low_ram_monitor import LowRamMonitor, LowRamRefusal
from audit.pod_cuda_image import (
    ALLOWLIST, _load_lock, _pins, _select_debs, _select_wheels, assemble,
    verify_context)


PREVIEW_MODULES = ("cuda_preview", "report_preview", "report_preview_route")


def _fake_root(base, omit=()):
    for rel in ALLOWLIST:
        if rel in omit:
            continue
        target = base / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(f"# fake {rel}\n".encode())
    dockerfile = base / "wdv3_server" / "Dockerfile.cuda"
    dockerfile.parent.mkdir(parents=True, exist_ok=True)
    # Real template, copied verbatim: assemble->verify must pass against
    # the actual wdv3_server/Dockerfile.cuda, not a regenerated FROM.
    dockerfile.write_bytes(
        (Path(__file__).resolve().parents[1] / "wdv3_server"
         / "Dockerfile.cuda").read_bytes())
    # Non-allowlisted source neighbours must never be copied.
    (base / "manager").mkdir(parents=True, exist_ok=True)
    (base / "manager" / "api.py").write_text("# manager server\n", encoding="utf-8")
    (base / ".env").write_text("SECRET=1\n", encoding="utf-8")
    return base


def _fake_wheelhouse(base, expected):
    """Create one dummy wheel per expected pin; return its sha256 map."""
    base.mkdir(parents=True, exist_ok=True)
    shas = {}
    for dist, pin in expected.items():
        filename = pin.get("file") or (
            f"{dist.replace('-', '_')}-{pin['version']}-cp311-cp311-"
            "manylinux_2_28_x86_64.whl")
        body = f"fake wheel {dist}\n".encode()
        (base / filename).write_bytes(body)
        shas[dist] = hashlib.sha256(body).hexdigest()
    return shas


def _sums_sha(debs):
    return hashlib.sha256((Path(debs) / "SHA256SUMS").read_bytes()).hexdigest()


def _small_expected(shas):
    return {
        "torch": {"version": "2.7.1+cu126", "sha256": shas["torch"],
                  "file": None},
        "pillow": {"version": "11.3.0", "sha256": shas["pillow"], "file": None},
    }


def _fake_debs(base, omit=(), glib="libglib2.0-0"):
    base.mkdir(parents=True, exist_ok=True)
    entries = {}
    for name in ("libgl1_1.0_amd64.deb", "libglvnd0_1.0_amd64.deb",
                 "libglx-mesa0_1.0_amd64.deb", f"{glib}_1.0_amd64.deb",
                 "libgomp1_1.0_amd64.deb"):
        if any(name.startswith(prefix) for prefix in omit):
            continue
        body = f"fake deb {name}\n".encode()
        (base / name).write_bytes(body)
        entries[name] = hashlib.sha256(body).hexdigest()
    (base / "SHA256SUMS").write_bytes(
        "".join(f"{sha}  {name}\n" for name, sha in sorted(entries.items()))
        .encode("ascii"))
    return base


class PodCudaImageErrors(unittest.TestCase):
    """Pure refusal paths on tiny fake trees; nothing is published."""

    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))

    def test_missing_module_refuses_and_publishes_nothing(self):
        wheelhouse = self.root / "wheels"
        probe = {"torch": {"version": "2.7.1+cu126", "sha256": None, "file": None},
                 "pillow": {"version": "11.3.0", "sha256": None, "file": None}}
        expected = _small_expected(_fake_wheelhouse(wheelhouse, probe))
        debs = _fake_debs(self.root / "debs")
        for rel in ("Scripts/artifact_store.py",
                    *(f"wdv3_server/{name}.py" for name in PREVIEW_MODULES)):
            with self.subTest(module=rel):
                source = _fake_root(self.root / Path(rel).stem, omit=(rel,))
                with self.assertRaisesRegex(ValueError, "missing allowlisted module") as error:
                    assemble(self.root / "ctx", wheelhouse, debs, root=source,
                             expected_wheels=expected,
                             expected_deb_sums_sha256=_sums_sha(debs))
                self.assertIn(rel, str(error.exception))
                self.assertFalse((self.root / "ctx").exists())

    def test_substituted_wheel_refused(self):
        # Every pin in the 3.11 lock carries an independent expected
        # SHA-256; dummy wheel bytes mismatch it.
        pins = _pins("3.11")
        wheelhouse = self.root / "wheels"
        _fake_wheelhouse(wheelhouse, pins)
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            _select_wheels(wheelhouse, "3.11")

    def test_unsupported_python_refused(self):
        with self.assertRaisesRegex(ValueError, "unsupported python"):
            assemble(self.root / "ctx", self.root, self.root, python_version="3.10")
        self.assertFalse((self.root / "ctx").exists())

    def test_cp312_blocked_outright(self):
        # No silent re-pin to another torch family: 3.12 refuses outright.
        with self.assertRaisesRegex(ValueError, "CPython 3.11"):
            _pins("3.12")
        with self.assertRaisesRegex(ValueError, "unsupported python"):
            _select_wheels(self.root / "empty-wheels", "3.12")

    def test_locked_311_recipe_is_complete(self):
        lock, pins = _load_lock()
        self.assertEqual(lock["python"], "3.11")
        self.assertEqual(lock["cuda"], "12.6")
        self.assertRegex(lock["base"], r"^python:3\.11-slim@sha256:[0-9a-f]{64}$")
        self.assertIn("libglib2.0-0|libglib2.0-0t64", lock["native_libs"]["packages"])
        self.assertGreaterEqual(len(pins), 70)
        self.assertEqual(pins["torch"]["version"], "2.7.1+cu126")
        self.assertEqual(pins["torchvision"]["version"], "0.22.1+cu126")
        self.assertIn("fastapi", pins)
        self.assertIn("pillow", pins)
        self.assertIn("uvicorn", pins)
        for dist, pin in pins.items():
            self.assertTrue(pin["file"] and pin["sha256"], dist)

    def test_assemble_then_verify_fake_happy_path(self):
        # Smallest successful regression: tiny fake tree + wheelhouse,
        # no heavy imports, no Docker. Assemble must verify the staging
        # tree before publishing, and an externally pinned manifest
        # digest must catch coordinated file+manifest substitution.
        import json

        source = _fake_root(self.root / "src")
        wheelhouse = self.root / "wheels"
        probe = {"torch": {"version": "2.7.1+cu126", "sha256": None, "file": None},
                 "pillow": {"version": "11.3.0", "sha256": None, "file": None}}
        expected = _small_expected(_fake_wheelhouse(wheelhouse, probe))
        debs = _fake_debs(self.root / "debs")
        sums_pin = _sums_sha(debs)
        context = self.root / "ctx"
        result = assemble(context, wheelhouse, debs, root=source,
                          expected_wheels=expected,
                          expected_deb_sums_sha256=sums_pin)
        checked = verify_context(context, wheelhouse=wheelhouse, debs_dir=debs,
                                 expected_manifest_sha256=result["manifest_sha256"],
                                 expected_deb_sums_sha256=sums_pin)
        self.assertTrue(checked["ok"] and checked["debs_checked"])
        self.assertEqual(result["manifest_sha256"], checked["manifest_sha256"])
        self.assertFalse((context / "wheels").exists())
        self.assertTrue(checked["admission"])

        for name in PREVIEW_MODULES:
            with self.subTest(module=name):
                rel = f"wdv3_server/{name}.py"
                path = context / "app" / rel
                path.unlink()
                try:
                    with self.assertRaisesRegex(ValueError, "context mismatch") as error:
                        verify_context(context, wheelhouse=wheelhouse, debs_dir=debs,
                                       expected_manifest_sha256=result["manifest_sha256"],
                                       expected_deb_sums_sha256=sums_pin)
                    self.assertIn(rel, str(error.exception))
                finally:
                    path.write_bytes((source / rel).read_bytes())

        # The pin file is exact ASCII bytes with LF on every platform.
        pin_path = context / "deb-sums.sha256"
        self.assertEqual(pin_path.read_bytes(),
                         (sums_pin + "\n").encode("ascii"))
        pin_path.write_bytes((sums_pin + "\r\n").encode("ascii"))
        with self.assertRaisesRegex(ValueError, "deb-sums.sha256 pin"):
            verify_context(context, wheelhouse=wheelhouse, debs_dir=debs,
                           expected_manifest_sha256=result["manifest_sha256"],
                           expected_deb_sums_sha256=sums_pin)
        pin_path.write_bytes((sums_pin + "\n").encode("ascii"))

        # Deb tamper: content no longer matches the bundle SHA256SUMS.
        deb = debs / "libgl1_1.0_amd64.deb"
        deb_body = deb.read_bytes()
        deb.write_bytes(b"tampered\n")
        with self.assertRaisesRegex(ValueError, "deb SHA-256 mismatch"):
            verify_context(context, wheelhouse=wheelhouse, debs_dir=debs,
                               expected_manifest_sha256=result["manifest_sha256"],
                               expected_deb_sums_sha256=sums_pin)
        deb.write_bytes(deb_body)

        # Pair substitution: deb + SHA256SUMS rewritten consistently is
        # still refused -- per-file records and the pinned sums digest
        # in the manifest no longer match the bundle.
        sums_path = debs / "SHA256SUMS"
        sums_original = sums_path.read_text("ascii")
        deb.write_bytes(b"swapped\n")
        sums_path.write_bytes(sums_original.replace(
            hashlib.sha256(deb_body).hexdigest(),
            hashlib.sha256(b"swapped\n").hexdigest()).encode("ascii"))
        with self.assertRaisesRegex(ValueError, "deb bundle"):
            verify_context(context, wheelhouse=wheelhouse, debs_dir=debs,
                               expected_manifest_sha256=result["manifest_sha256"],
                               expected_deb_sums_sha256=sums_pin)
        deb.write_bytes(deb_body)
        sums_path.write_bytes(sums_original.encode("ascii"))

        # Unconfirmed addition to the deb bundle (not in SHA256SUMS).
        extra_deb = debs / "libextra_1.0_amd64.deb"
        extra_deb.write_bytes(b"extra\n")
        with self.assertRaisesRegex(ValueError, "SHA256SUMS set"):
            verify_context(context, wheelhouse=wheelhouse, debs_dir=debs,
                               expected_manifest_sha256=result["manifest_sha256"],
                               expected_deb_sums_sha256=sums_pin)
        extra_deb.unlink()

        # Repeat verify is strict about the external wheelhouse too:
        # entries added after assembly refuse verification.
        extra_wheel = wheelhouse / "zzz-9.9-py3-none-any.whl"
        extra_wheel.write_bytes(b"extra\n")
        with self.assertRaisesRegex(ValueError, "not exactly the manifest wheels"):
            verify_context(context, wheelhouse=wheelhouse, debs_dir=debs,
                               expected_manifest_sha256=result["manifest_sha256"],
                               expected_deb_sums_sha256=sums_pin)
        extra_wheel.unlink()
        wheel_subdir = wheelhouse / "subdir"
        wheel_subdir.mkdir()
        with self.assertRaisesRegex(ValueError, "non-file entry"):
            verify_context(context, wheelhouse=wheelhouse, debs_dir=debs,
                               expected_manifest_sha256=result["manifest_sha256"],
                               expected_deb_sums_sha256=sums_pin)
        wheel_subdir.rmdir()
        expected_sums = hashlib.sha256(sums_path.read_bytes()).hexdigest()
        self.assertTrue(verify_context(
            context, wheelhouse=wheelhouse, debs_dir=debs,
            expected_manifest_sha256=result["manifest_sha256"],
            expected_deb_sums_sha256=expected_sums)["ok"])

        # Coordinated substitution: tamper a file and rewrite its manifest
        # SHA consistently. Self-consistent verify passes, but the
        # externally pinned digest from assembly must refuse it.
        target = context / "app" / "wdv3_server" / "inference.py"
        target.write_bytes(b"# substituted\n")
        manifest_path = context / "pod-cuda-manifest.json"
        manifest = json.loads(manifest_path.read_text("utf-8"))
        manifest["files"]["wdv3_server/inference.py"]["sha256"] = (
            hashlib.sha256(target.read_bytes()).hexdigest())
        manifest_path.write_text(
            json.dumps(manifest, sort_keys=True, indent=1) + "\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "manifest digest mismatch"):
            verify_context(context, wheelhouse=wheelhouse, debs_dir=debs,
                           expected_manifest_sha256=result["manifest_sha256"],
                           expected_deb_sums_sha256=sums_pin)

        # Base substitution: FROM digest rewritten (manifest updated along
        # with it) still refuses -- the pin lives in the Dockerfile text.
        dockerfile = context / "Dockerfile.cuda"
        dockerfile.write_text(
            dockerfile.read_text("utf-8").replace(
                _load_lock()[0]["base"], "python@sha256:" + "0" * 64),
            encoding="utf-8")
        manifest["dockerfile"]["sha256"] = hashlib.sha256(
            dockerfile.read_bytes()).hexdigest()
        manifest_path.write_text(
            json.dumps(manifest, sort_keys=True, indent=1) + "\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "approved base digest"):
            verify_context(context, wheelhouse=wheelhouse, debs_dir=debs,
                               expected_manifest_sha256=result["manifest_sha256"],
                               expected_deb_sums_sha256=sums_pin)

        # Strict ALLOWLIST: even a self-consistent extra manifest entry
        # (Manager server file) is refused.
        extra = context / "app" / "manager" / "api.py"
        extra.parent.mkdir(parents=True, exist_ok=True)
        extra.write_bytes(b"# manager server\n")
        manifest["files"]["manager/api.py"] = {
            "sha256": hashlib.sha256(extra.read_bytes()).hexdigest(),
            "bytes": extra.stat().st_size}
        manifest_path.write_text(
            json.dumps(manifest, sort_keys=True, indent=1) + "\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "ALLOWLIST"):
            verify_context(context, wheelhouse=wheelhouse, debs_dir=debs,
                               expected_manifest_sha256=result["manifest_sha256"],
                               expected_deb_sums_sha256=sums_pin)


    def test_extra_wheelhouse_entries_refused(self):
        source = _fake_root(self.root / "src")
        probe = {"torch": {"version": "2.7.1+cu126", "sha256": None, "file": None},
                 "pillow": {"version": "11.3.0", "sha256": None, "file": None}}
        debs = _fake_debs(self.root / "debs")

        wheelhouse = self.root / "wheels-extra"
        expected = _small_expected(_fake_wheelhouse(wheelhouse, probe))
        (wheelhouse / "zzz-1.0-py3-none-any.whl").write_bytes(b"extra\n")
        with self.assertRaisesRegex(ValueError, "not exactly the locked wheels"):
            assemble(self.root / "ctx-extra", wheelhouse, debs, root=source,
                     expected_wheels=expected,
                     expected_deb_sums_sha256=_sums_sha(debs))
        self.assertFalse((self.root / "ctx-extra").exists())

        wheelhouse2 = self.root / "wheels-dir"
        expected2 = _small_expected(_fake_wheelhouse(wheelhouse2, probe))
        (wheelhouse2 / "subdir").mkdir()
        with self.assertRaisesRegex(ValueError, "non-file entry"):
            assemble(self.root / "ctx-dir", wheelhouse2, debs, root=source,
                     expected_wheels=expected2,
                     expected_deb_sums_sha256=_sums_sha(debs))
        self.assertFalse((self.root / "ctx-dir").exists())


    def test_transitive_deb_required_and_t64_accepted(self):
        source = _fake_root(self.root / "src")
        wheelhouse = self.root / "wheels"
        probe = {"torch": {"version": "2.7.1+cu126", "sha256": None, "file": None},
                 "pillow": {"version": "11.3.0", "sha256": None, "file": None}}
        expected = _small_expected(_fake_wheelhouse(wheelhouse, probe))

        debs_missing = _fake_debs(self.root / "debs-missing", omit=("libglvnd0_",))
        with self.assertRaisesRegex(ValueError, "libglvnd0_"):
            assemble(self.root / "ctx-missing", wheelhouse, debs_missing,
                     root=source, expected_wheels=expected,
                     expected_deb_sums_sha256=_sums_sha(debs_missing))
        self.assertFalse((self.root / "ctx-missing").exists())

        debs_t64 = _fake_debs(self.root / "debs-t64", glib="libglib2.0-0t64")
        context = self.root / "ctx-t64"
        result = assemble(context, wheelhouse, debs_t64, root=source,
                          expected_wheels=expected,
                          expected_deb_sums_sha256=_sums_sha(debs_t64))
        self.assertTrue(verify_context(
            context, wheelhouse=wheelhouse, debs_dir=debs_t64,
            expected_manifest_sha256=result["manifest_sha256"],
            expected_deb_sums_sha256=_sums_sha(debs_t64))["ok"])

    def test_dockerfile_closed_install_shape(self):
        text = (Path(__file__).resolve().parents[1] / "wdv3_server"
                / "Dockerfile.cuda").read_text("utf-8")
        self.assertIn(f"FROM {_load_lock()[0]['base']} AS prepared-base", text)
        native_stage, stages = text.split("\nFROM prepared-base AS cuda-deps\n", 1)
        native_stage = native_stage.replace("\\\n", "")
        runtime, server = stages.split("\nFROM cuda-deps\n", 1)
        self.assertIn("FROM cuda-deps AS wdv3-runtime", runtime)
        self.assertIn("/usr/local/share/wdv3/requirements-cuda.lock", runtime)
        self.assertIn("USER 10001:10001", runtime)
        self.assertNotIn("COPY app/", runtime)
        self.assertIn("COPY app/", server)
        self.assertIn(
            "RUN --network=none --mount=type=bind,from=debs,target=/debs,readonly",
            native_stage,
        )
        self.assertIn(
            'test "$(sha256sum /debs/SHA256SUMS | cut -d\' \' -f1)" = '
            '"$(cat /tmp/deb-sums.sha256)" && cd /debs && sha256sum --strict -c SHA256SUMS && '
            'packages="$(awk \'{print "/debs/" $2}\' /debs/SHA256SUMS)" && '
            'dpkg --unpack $packages && dpkg --configure -a && '
            'audit_output="$(dpkg --audit)" && if [ -n "$audit_output" ]; then '
            """printf '%s\\n' "$audit_output" >&2; exit 1; fi && apt-get check""",
            " ".join(native_stage.split()),
        )
        self.assertNotIn("apt-get install", native_stage)
        self.assertNotIn("apt-get update", text)
        self.assertNotIn("PYTHON_BASE", text)
        self.assertIn('RUN --network=none python3 -c "import torch', text)
        self.assertIn("import wdv3_server.resident_models", text)
        self.assertIn("from wdv3_server.lifecycle_cuda import", text)
        self.assertIn("from wdv3_server.lifecycle import", text)
        self.assertIn("from wdv3_server.archive_semantics import caption, weights_identity", text)
        self.assertIn("from wdv3_server.replay import replay, verify", text)
        self.assertIn("wdv3_server.replay_projection", text)
        # Permissions: normalize after COPY (root, offline), then prove
        # readability as USER 10001 with an unusable HOME.
        copy_at = text.index("COPY app/ /app/")
        norm_at = text.index("find /app -type d -exec chmod 0755")
        user_at = text.index("USER 10001:10001", copy_at)
        self.assertLess(copy_at, norm_at)
        self.assertLess(norm_at, user_at)
        self.assertIn("find /app -type f -exec chmod 0644", text)
        self.assertIn("chown -R root:root /app", text)
        under_user = text[user_at:]
        self.assertIn("HOME=/nonexistent-home", under_user)
        self.assertIn("os.walk", under_user)  # strict traversal, errors raise
        self.assertIn("onerror=_err", under_user)
        self.assertIn("hashlib.file_digest", under_user)  # read to EOF
        self.assertNotIn(".rglob(", text)  # recursive glob silently skips dirs
        self.assertIn("import wdv3_server.lifecycle_cuda", under_user)
        self.assertIn("wdv3_server.archive_semantics", under_user)
        self.assertIn("wdv3_server.replay", under_user)
        self.assertIn("wdv3_server.replay_projection", under_user)
        # Runtime TMPDIR is set only after every build smoke (incl. the
        # under-USER one) and immediately before ENTRYPOINT.
        tmpdir_at = text.index("ENV TMPDIR=/state")
        smoke_at = text.index("hashlib.file_digest")
        entry_at = text.index("ENTRYPOINT")
        self.assertLess(smoke_at, tmpdir_at)
        self.assertLess(tmpdir_at, entry_at)
        self.assertEqual(text.count("ENV TMPDIR=/state"), 1)

    def test_cuda_entrypoint_waits_without_args_and_passes_explicit_args(self):
        import json
        import os
        import signal
        import sys
        from unittest.mock import patch

        text = (Path(__file__).resolve().parents[1] / "wdv3_server"
                / "Dockerfile.cuda").read_text("utf-8")
        instructions = dict(line.split(" ", 1) for line in text.splitlines()
                            if line.startswith(("ENTRYPOINT ", "CMD ")))
        *launcher, code = json.loads(instructions["ENTRYPOINT"])
        self.assertEqual(launcher, ["python", "-I", "-S", "-c"])
        self.assertEqual(json.loads(instructions["CMD"]), [])
        entrypoint = compile(code, "<cuda-entrypoint>", "exec")

        for stop_signal in (signal.SIGTERM, signal.SIGINT):
            with self.subTest(stop_signal=stop_signal), \
                    patch.object(sys, "argv", ["-c"]), \
                    patch.object(os, "execv") as launch, \
                    patch.object(signal, "signal") as register, \
                    patch.object(signal, "pause", create=True) as wait:
                def stop_while_waiting():
                    handlers = dict(call.args for call in register.call_args_list)
                    self.assertEqual(set(handlers), {signal.SIGTERM, signal.SIGINT})
                    handlers[stop_signal](stop_signal, None)

                wait.side_effect = stop_while_waiting
                with self.assertRaises(SystemExit) as stopped:
                    exec(entrypoint, {})
                self.assertEqual(stopped.exception.code, 0)
                wait.assert_called_once_with()
                launch.assert_not_called()

        for args in (["--help"], ["init", "/state/init config.json", "/state/jobs.sqlite"],
                     ["serve", "/state/serve;$(echo ignored).json", "/state/jobs.sqlite"],
                     ["invalid-action"]):
            with self.subTest(args=args), patch.object(sys, "argv", ["-c", *args]), \
                    patch.object(os, "execv", side_effect=SystemExit(23)) as launch, \
                    patch.object(signal, "signal") as register:
                with self.assertRaises(SystemExit) as replaced:
                    exec(entrypoint, {})
                self.assertEqual(replaced.exception.code, 23)
                launch.assert_called_once_with(
                    sys.executable, [sys.executable, "-m", "wdv3_server.cuda_service", *args])
                register.assert_not_called()

    def test_cuda_smoke_body_executes_and_enumeration_error_raises(self):
        # Execute the exact smoke body from Dockerfile.cuda (root token
        # substituted) on a temp fixture; inject a scandir failure for
        # one subdir instead of chmod-ing the host tree.
        import ast
        import json
        import os
        import re
        from unittest.mock import patch

        text = (Path(__file__).resolve().parents[1] / "wdv3_server"
                / "Dockerfile.cuda").read_text(encoding="utf-8")
        match = re.search(r"exec\(chr\(10\)\.join\(\[(.*?)\]\)\)", text, re.S)
        self.assertIsNotNone(match)
        lines = ast.literal_eval("[" + match.group(1) + "]")
        fixture = Path(self.enterContext(TemporaryDirectory())) / "app"
        (fixture / "sub").mkdir(parents=True)
        (fixture / "top.py").write_bytes(b"x = 1\n")
        (fixture / "sub" / "mod.py").write_bytes(b"y = 2\n")
        for path in fixture.rglob("*"):
            os.chmod(path, 0o444 if path.is_file() else 0o555)
        code = "\n".join(lines).replace('"/app"', json.dumps(str(fixture)))
        real_access = os.access

        def fake_access(path, mode):
            return False if mode == os.W_OK else real_access(path, mode)

        with patch.object(os, "access", fake_access):
            exec(compile(code, "<cuda-smoke>", "exec"), {"__name__": "smoke"})
        real_scandir = os.scandir

        def broken(path):
            if Path(path).name == "sub":
                raise PermissionError("injected enumeration failure")
            return real_scandir(path)

        (fixture / "blocked").mkdir(exist_ok=True)
        with patch.object(os, "scandir", broken), \
                patch.object(os, "access", fake_access):
            with self.assertRaises(PermissionError):
                exec(compile(code, "<cuda-smoke>", "exec"), {"__name__": "smoke"})
        for line in text.splitlines():
            if line.startswith("RUN "):
                self.assertIn("--network=none", line)

    def test_replay_path_import_closure_allowlisted(self):
        # The 3.3 reuse path (archive_semantics + replay +
        # replay_projection) must close over the image allowlist:
        # relative wdv3_server modules, Scripts/* from the verified
        # list, and manager optimizer_* only -- never Manager control
        # (api/catalog/grants), the client/transport stack, or
        # manager.pod_archive_check (replay switched to the local
        # archive_semantics; any drift back fails this test).
        import ast

        root = Path(__file__).resolve().parents[1]

        def imports_of(name):
            # Static forms only: ImportFrom (relative + absolute,
            # incl. `from manager import pod_client`) and ast.Import
            # (`import manager.pod_client`). Dynamic importlib calls
            # are a runtime matter and are not claimed proven here.
            tree = ast.parse((root / "wdv3_server" / f"{name}.py")
                             .read_text(encoding="utf-8"))
            relative, scripts, manager = set(), set(), set()

            def classify(dotted):
                parts = dotted.split(".")
                if parts[0] == "wdv3_server" and len(parts) > 1:
                    relative.add(parts[1])
                elif parts[0] == "Scripts" and len(parts) > 1:
                    scripts.add(parts[1])
                elif parts[0] == "manager" and len(parts) > 1:
                    manager.add(".".join(parts[:2]))

            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        classify(alias.name)
                elif isinstance(node, ast.ImportFrom):
                    if node.level == 1:
                        if node.module:
                            relative.add(node.module.split(".")[0])
                        else:
                            relative.update(a.name.split(".")[0]
                                            for a in node.names)
                    elif node.module:
                        if node.module == "manager":
                            manager.update(f"manager.{a.name.split('.')[0]}"
                                           for a in node.names)
                        elif node.module == "wdv3_server":
                            relative.update(a.name.split(".")[0]
                                            for a in node.names)
                        else:
                            classify(node.module)
                # ast.ImportFrom with module="manager.pod_client" etc.
                # is covered by classify() via the branch above.
            return relative, scripts, manager

        for name in ("archive_semantics", "replay_projection", "cuda_service",
                     *PREVIEW_MODULES):
            self.assertIn(f"wdv3_server/{name}.py", ALLOWLIST)
            relative, scripts, manager = imports_of(name)
            for mod in relative:
                self.assertIn(f"wdv3_server/{mod}.py", ALLOWLIST, (name, mod))
            for mod in scripts:
                self.assertIn(f"Scripts/{mod}.py", ALLOWLIST, (name, mod))
            self.assertLessEqual(manager,
                                 {"manager.optimizer_contract",
                                  "manager.optimizer_planner",
                                  "manager.optimizer_evaluation"}, name)
        relative, scripts, manager = imports_of("replay")
        for mod in relative:
            self.assertIn(f"wdv3_server/{mod}.py", ALLOWLIST, ("replay", mod))
        for mod in scripts:
            self.assertIn(f"Scripts/{mod}.py", ALLOWLIST, ("replay", mod))
        self.assertLessEqual(manager,
                             {"manager.optimizer_contract",
                              "manager.optimizer_planner",
                              "manager.optimizer_evaluation"})
        self.assertIn("archive_semantics", relative)  # switch completed
        self.assertNotIn("manager/pod_archive_check.py", ALLOWLIST)
        self.assertNotIn("manager.pod_archive_check", manager)
        self.assertNotIn("manager/api.py", ALLOWLIST)
        # The semantics module exports the two moved functions.
        tree = ast.parse((root / "wdv3_server" / "archive_semantics.py")
                         .read_text(encoding="utf-8"))
        defs = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
        self.assertTrue({"caption", "weights_identity"} <= defs)

    def test_lifecycle_cuda_local_imports_are_allowlisted(self):
        # lifecycle/lifecycle_cuda import each other lazily at runtime;
        # every relative module lifecycle_cuda touches must be in the
        # image allowlist or the built image fails only at serve time.
        import ast

        source = (Path(__file__).resolve().parents[1] / "wdv3_server"
                  / "lifecycle_cuda.py")
        tree = ast.parse(source.read_text(encoding="utf-8"))
        modules = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.level == 1:
                if node.module:
                    modules.add(node.module.split(".")[0])
                else:
                    modules.update(a.name.split(".")[0] for a in node.names)
        self.assertTrue(modules)
        for name in modules:
            with self.subTest(module=name):
                self.assertIn(f"wdv3_server/{name}.py", ALLOWLIST)
        self.assertIn("wdv3_server/lifecycle_cuda.py", ALLOWLIST)
        self.assertIn("wdv3_server/lifecycle.py", ALLOWLIST)


    def test_pins_are_required(self):
        # No pin-less trust: assemble needs the independent deb pin,
        # admission verify needs both external pins.
        source = _fake_root(self.root / "src")
        wheelhouse = self.root / "wheels"
        probe = {"torch": {"version": "2.7.1+cu126", "sha256": None, "file": None},
                 "pillow": {"version": "11.3.0", "sha256": None, "file": None}}
        expected = _small_expected(_fake_wheelhouse(wheelhouse, probe))
        debs = _fake_debs(self.root / "debs")
        context = self.root / "ctx"
        with self.assertRaisesRegex(ValueError, "independent deb sums pin is required"):
            assemble(context, wheelhouse, debs, root=source,
                     expected_wheels=expected)
        self.assertFalse(context.exists())
        result = assemble(context, wheelhouse, debs, root=source,
                          expected_wheels=expected,
                          expected_deb_sums_sha256=_sums_sha(debs))
        with self.assertRaisesRegex(ValueError, "manifest_sha256 pin is required"):
            verify_context(context, wheelhouse=wheelhouse, debs_dir=debs)
        with self.assertRaisesRegex(ValueError, "deb sums pin is required"):
            verify_context(context, wheelhouse=wheelhouse, debs_dir=debs,
                           expected_manifest_sha256=result["manifest_sha256"])
        # Admission verify also requires both external directories;
        # tree-only explicitly grants no build admission.
        with self.assertRaisesRegex(ValueError, "required for admission"):
            verify_context(context,
                           expected_manifest_sha256=result["manifest_sha256"],
                           expected_deb_sums_sha256=_sums_sha(debs))
        tree = verify_context(context, tree_only=True,
                              expected_manifest_sha256=result["manifest_sha256"],
                              expected_deb_sums_sha256=_sums_sha(debs))
        self.assertTrue(tree["ok"])
        self.assertFalse(tree["admission"])
        with self.assertRaisesRegex(ValueError, "deb sums digest mismatch"):
            verify_context(context, wheelhouse=wheelhouse, debs_dir=debs,
                           expected_manifest_sha256=result["manifest_sha256"],
                           expected_deb_sums_sha256="0" * 64)

    def test_sums_format_strict_refusals(self):
        # One strict subset in both phases: hex64 + exactly two spaces +
        # safe .deb basename, LF only, no blank lines or duplicates.
        def variant(name, transform):
            debs = _fake_debs(self.root / name)
            sums = debs / "SHA256SUMS"
            sums.write_text(transform(sums.read_text("ascii")),
                            encoding="ascii", newline="")
            return debs

        cases = {
            "space-in-name": lambda t: t.replace(
                "libgl1_1.0_amd64.deb", "lib gl1_1.0_amd64.deb"),
            "one-space": lambda t: t.replace("  ", " ", 1),
            "binary-marker": lambda t: t.replace("  ", " *", 1),
            "glob": lambda t: t.replace(
                "libgl1_1.0_amd64.deb", "libgl1_*.deb"),
            "path": lambda t: t.replace(
                "libgl1_1.0_amd64.deb", "sub/libgl1_1.0_amd64.deb"),
            "empty-line": lambda t: t.replace(
                "libgomp1_1.0_amd64.deb", "\nlibgomp1_1.0_amd64.deb"),
            "crlf": lambda t: t.replace("\n", "\r\n"),
            "uppercase-hex": lambda t: t[:64].upper() + t[64:],
            "duplicate": lambda t: t + t.splitlines()[0] + "\n",
            "no-final-lf": lambda t: t.rstrip("\n"),
            "trailing-blank": lambda t: t + "\n",
        }
        for name, transform in cases.items():
            with self.subTest(variant=name):
                debs = variant(f"debs-{name}", transform)
                with self.assertRaisesRegex(ValueError, "SHA256SUMS"):
                    _select_debs(debs, _sums_sha(debs))

    def test_sums_debian_version_chars_accepted(self):
        debs = _fake_debs(self.root / "debs-ver")
        old = debs / "libgomp1_1.0_amd64.deb"
        new = debs / "libgomp1_12.2.0+1~deb12u1_amd64.deb"
        old.rename(new)
        sums = debs / "SHA256SUMS"
        sums.write_bytes(sums.read_text("ascii").replace(
            old.name, new.name).encode("ascii"))
        records = _select_debs(debs, _sums_sha(debs))
        self.assertIn(new.name, records)


class PodCudaImage(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            LowRamMonitor().preflight()  # the real 768 MiB reserve, once
        except LowRamRefusal as error:
            raise unittest.SkipTest(
                f"768 MiB reserve unavailable on this machine: {error.reason}"
            ) from None

    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.debs = _fake_debs(self.root / "debs")

    def _expected(self, wheelhouse):
        probe = {"torch": {"version": "2.7.1+cu126", "sha256": None, "file": None},
                 "pillow": {"version": "11.3.0", "sha256": None, "file": None}}
        shas = _fake_wheelhouse(wheelhouse, probe)
        return _small_expected(shas)

    def test_assemble_and_verify_fake_root(self):
        source = _fake_root(self.root / "src")
        wheelhouse = self.root / "wheels"
        expected = self._expected(wheelhouse)
        context = self.root / "ctx"
        result = assemble(context, wheelhouse, self.debs, root=source,
                          expected_wheels=expected,
                          expected_deb_sums_sha256=_sums_sha(self.debs))
        self.assertEqual(result["files"], len(ALLOWLIST))
        checked = verify_context(context, wheelhouse=wheelhouse, debs_dir=self.debs,
                                 expected_manifest_sha256=result["manifest_sha256"],
                                 expected_deb_sums_sha256=_sums_sha(self.debs))
        self.assertTrue(checked["ok"] and checked["wheels_checked"] and checked["admission"])
        self.assertFalse((context / "wheels").exists())
        self.assertFalse((context / "app" / "manager" / "api.py").exists())
        self.assertFalse((context / "app" / ".env").exists())
        self.assertTrue((context / "Dockerfile.cuda").is_file())
        self.assertTrue((context / "requirements-cuda.lock").is_file())

    def test_verify_refuses_tampered_extra_and_missing(self):
        source = _fake_root(self.root / "src")
        wheelhouse = self.root / "wheels"
        context = self.root / "ctx"
        result = assemble(context, wheelhouse, self.debs, root=source,
                          expected_wheels=self._expected(wheelhouse),
                          expected_deb_sums_sha256=_sums_sha(self.debs))
        pins = {"expected_manifest_sha256": result["manifest_sha256"],
                "expected_deb_sums_sha256": _sums_sha(self.debs)}

        tampered = context / "app" / "wdv3_server" / "inference.py"
        original = tampered.read_bytes()
        tampered.write_bytes(b"# substituted\n")
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            verify_context(context, wheelhouse=wheelhouse, debs_dir=self.debs, **pins)
        tampered.write_bytes(original)
        self.assertTrue(verify_context(context, wheelhouse=wheelhouse, debs_dir=self.debs, **pins)["ok"])

        (context / "app" / "weights.pt").write_bytes(b"weights")
        with self.assertRaisesRegex(ValueError, "forbidden file"):
            verify_context(context, wheelhouse=wheelhouse, debs_dir=self.debs, **pins)
        (context / "app" / "weights.pt").unlink()

        (context / "app" / "Scripts" / "artifact_store.py").unlink()
        with self.assertRaisesRegex(ValueError, "missing="):
            verify_context(context, wheelhouse=wheelhouse, debs_dir=self.debs, **pins)

    def test_real_allowlist_sources_exist(self):
        for rel in ALLOWLIST:
            self.assertTrue((Path(__file__).resolve().parents[1] / rel).is_file(), rel)
        self.assertIn("wdv3_server/cuda_service.py", ALLOWLIST)
        self.assertIn("wdv3_server/archive_semantics.py", ALLOWLIST)
        self.assertIn("wdv3_server/replay.py", ALLOWLIST)
        self.assertIn("wdv3_server/replay_projection.py", ALLOWLIST)
        self.assertIn("wdv3_server/lifecycle_cuda.py", ALLOWLIST)
        self.assertIn("wdv3_server/lifecycle.py", ALLOWLIST)
        self.assertIn("wdv3_server/resident_models.py", ALLOWLIST)
        self.assertIn("manager/optimizer_contract.py", ALLOWLIST)
        self.assertNotIn("manager/api.py", ALLOWLIST)


if __name__ == "__main__":
    unittest.main()
