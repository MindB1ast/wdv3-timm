"""Isolated peak-RAM measurement for the Manager pod client (task 4.1).

The parent process uses :class:`Scripts.low_ram_monitor.LowRamMonitor` to
sample exactly one spawned client process tree.  A pod/PC server is never part
of that tree: it is measured nowhere here, and an explicitly supplied
``server_pid`` observed inside the client tree at any poll rejects the run.

Every measured child is launched through this same module in ``__child__``
mode.  The child installs a one-shot Python-level guard before the target
client code runs:

* imports of torch and other local model runtimes are blocked;
* Pillow pixel decoding (``Image.load``) is blocked;
* opening model-weight files is blocked (site-package config excluded).

This is a *cooperative* Python-level guard, not a sandbox: target code runs
in the same process (or in same-interpreter descendants) and can in principle
tamper with the guard, its environment or its evidence file.  The parent
therefore validates the guard evidence itself (recorder kinship to the
monitored root -- itself, or a descendant interpreter confirmed by a
pre-target handshake because a venv launcher trampoline has a different
pid -- per-run token, sequence numbers, exactly one consistent root
final event) and polls the
observed process tree, but that validation only *accounted for the observed
tree*: a short-lived descendant between polls, a descendant launched with a
cleared environment or disabled ``sitecustomize``, and any native process
are outside what this guard can prove absent.  Unaccounted observed Python
descendants reject the measurement; unobserved/native coverage is reported
as such and is never labelled verified.

Measurement success and end-to-end acceptance are separate verdicts:

* ``accepted`` / ``measurement_accepted`` mean only that *this measurement*
  (fresh process tree, clean guard accounting, samples and a peak) is
  usable as a client-RAM measurement of its declared kind.
* ``end_to_end_verified`` is **always False in this module**.  There is no
  trusted external verifier here, and a client-written receipt -- even a
  fresh, run-bound one whose refs echo the manifest exactly -- is a claim
  by the measured process itself, never proof that a server processed
  anything.  Import/control runs are likewise never end-to-end.  The facts
  a future trusted, out-of-band verifier would have to establish are listed
  in :data:`END_TO_END_VERIFICATION_REQUIRED_FACTS` and echoed in every
  report under ``end_to_end``.

Each run is fresh and unique: a new ``run_id`` and guard token, a receipt
path that must not exist before launch and must carry this run's ``run_id``
when the client writes it, and a per-run evidence file.  Pre-existing or
foreign receipt files are refused, never reused or silently overwritten.

Only the standard library and the existing low-RAM monitor are used.  This
module imports no torch, no Pillow and no project model code in the parent.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import re
import runpy
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import threading
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path

from Scripts.low_ram_monitor import (
    LowRamLimits,
    LowRamMonitor,
    LowRamRefusal,
)

SCHEMA = "pod-client-memory-v1"
REPO_ROOT = Path(__file__).resolve().parents[1]
MIB = 1024 * 1024

DEFAULT_RESERVE_MIB = 768
DEFAULT_TREE_LIMIT_MIB = 4608
DEFAULT_POLL_SECONDS = 0.1

KINDS = frozenset({"import", "control", "end_to_end"})

GUARD_ENV = "WDV3_POD_CLIENT_GUARD"
EVIDENCE_ENV = "WDV3_POD_CLIENT_GUARD_EVIDENCE"
GUARD_TOKEN_ENV = "WDV3_POD_CLIENT_GUARD_TOKEN"
GUARD_ACK_ENV = "WDV3_POD_CLIENT_GUARD_ACK"
GUARD_HANDSHAKE_TIMEOUT_SECONDS = 30.0
BLOCKED_EXIT_CODE = 86

# Facts a trusted external verifier (operator / Manager, independent of the
# measured client process) would have to establish out-of-band before any
# run could be called end-to-end verified.  This module has no such
# verifier, so ``end_to_end_verified`` stays False; see the docstring.
END_TO_END_VERIFICATION_REQUIRED_FACTS = (
    "trusted_verifier_identity_independent_of_measured_client",
    "server_session_or_job_id_bound_to_run_id",
    "server_confirmed_processed_refs_obtained_out_of_band_from_server",
    "server_exclusion_observed_by_repeated_polls_during_run",
    "guard_accounting_for_all_observed_python_descendants",
    "operator_confirmation_recorded_outside_the_measured_process",
)

# Local model runtimes have no place in the thin Manager client.  The campaign
# policy is a named constant so a report/audit can see exactly what was
# banned; torch is the load-bearing entry, the rest are the usual loaders.
FORBIDDEN_IMPORT_ROOTS = frozenset({
    "torch", "torchvision", "torchaudio",
    "tensorflow", "jax", "onnxruntime",
    "transformers", "timm", "ultralytics", "safetensors",
    "cv2",
})
# Deliberately specific suffixes: a generic ".bin" also names ordinary data
# files (including synthetic campaign inputs), so it is not treated as weights.
WEIGHT_SUFFIXES = frozenset({
    ".safetensors", ".onnx", ".pt", ".pth", ".ckpt", ".gguf",
})

MAX_INPUT_BYTES = 32 * MIB
JPEG_MAX_PIXELS = 50_000_000
OTHER_MAX_PIXELS = 16_000_000
# "50 MP" in the design context: the largest observed synthetic/JPEG target
# is 49,995,000 px.  A synthetic entry at exactly 50,000,000 also qualifies.
FIFTY_MP_MIN_PIXELS = 49_995_000
CHUNK = 64 * 1024
MAX_RECEIPT_BYTES = 1024 * 1024

_FORMATS = {
    "jpg": "JPEG", "jpeg": "JPEG", "png": "PNG", "webp": "WEBP",
    "JPEG": "JPEG", "PNG": "PNG", "WEBP": "WEBP",
}

_SITECUSTOMIZE = (
    "import os\n"
    "if os.environ.get('WDV3_POD_CLIENT_GUARD') == '1':\n"
    "    from audit.pod_client_memory import install_guard_from_env\n"
    "    install_guard_from_env()\n"
)


# --------------------------------------------------------------------------
# Inputs (manifest entries; validated from metadata, never by decoding)
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class InputEntry:
    ref: str
    size: int
    width: int
    height: int
    format: str
    path: Path | None = None
    sha256: str | None = None

    @property
    def pixels(self):
        return self.width * self.height

    def as_manifest(self):
        data = asdict(self)
        data["path"] = str(self.path) if self.path is not None else None
        return data


def _field(entry, *names):
    for name in names:
        if isinstance(entry, dict):
            if name in entry:
                return entry[name]
        elif hasattr(entry, name):
            return getattr(entry, name)
    return None


def _is_hex(value, size):
    return type(value) is str and bool(re.fullmatch(r"[a-f0-9]{%d}" % size, value.lower()))


def _positive_int(value, name):
    if type(value) is not int or value <= 0:
        raise ValueError(f"input {name} must be a positive integer")
    return value


def validate_inputs(entries, *, allow_empty=False):
    """Normalize manifest-like entries without decoding any image.

    Accepts mappings or objects with ``ref/size/width/height`` plus
    ``format`` or ``ext`` (e.g. ``wdv3_server.manifest.Original``), and an
    optional ``path``/``source_path`` and ``sha256``.
    """
    if entries is None:
        raise ValueError("inputs must be a sequence, not None")
    entries = list(entries)
    if not entries and not allow_empty:
        raise ValueError("at least one input is required")
    normalized = []
    seen = set()
    for entry in entries:
        ref = _field(entry, "ref")
        if not _is_hex(ref, 32):
            raise ValueError(f"input ref must be 32 hex chars, got {ref!r}")
        ref = ref.lower()
        if ref in seen:
            raise ValueError(f"duplicate input ref {ref}")
        seen.add(ref)
        size = _positive_int(_field(entry, "size"), "size")
        if size > MAX_INPUT_BYTES:
            raise ValueError(f"input {ref} exceeds 32 MiB file limit")
        width = _positive_int(_field(entry, "width"), "width")
        height = _positive_int(_field(entry, "height"), "height")
        raw_format = _field(entry, "format", "ext")
        if type(raw_format) is not str or raw_format.lower() not in _FORMATS \
                and raw_format not in _FORMATS:
            raise ValueError(f"input {ref} has unsupported format {raw_format!r}")
        fmt = _FORMATS.get(raw_format, _FORMATS.get(raw_format.lower()))
        limit = JPEG_MAX_PIXELS if fmt == "JPEG" else OTHER_MAX_PIXELS
        if width * height > limit:
            raise ValueError(
                f"input {ref} has {width * height} pixels, over the {limit} limit for {fmt}")
        raw_path = _field(entry, "path", "source_path")
        path = Path(raw_path) if raw_path else None
        sha = _field(entry, "sha256")
        if sha is not None:
            if not _is_hex(sha, 64):
                raise ValueError(f"input {ref} sha256 must be 64 hex chars")
            sha = sha.lower()
        normalized.append(InputEntry(ref, size, width, height, fmt, path, sha))
    return tuple(normalized)


def summarize_inputs(entries):
    entries = validate_inputs(entries, allow_empty=True)
    jpeg_pixels = [e.pixels for e in entries if e.format == "JPEG"]
    return {
        "count": len(entries),
        "total_bytes": sum(e.size for e in entries),
        "total_pixels": sum(e.pixels for e in entries),
        "max_pixels": max((e.pixels for e in entries), default=0),
        "max_jpeg_pixels": max(jpeg_pixels, default=0),
        "has_50mp_jpeg": any(p >= FIFTY_MP_MIN_PIXELS for p in jpeg_pixels),
    }


def has_50mp_jpeg(entries):
    entries = validate_inputs(entries, allow_empty=True)
    return any(e.format == "JPEG" and e.pixels >= FIFTY_MP_MIN_PIXELS for e in entries)


def verify_input_files(entries, *, chunk=CHUNK):
    """Stream-check sizes (and hashes when pinned) without decoding."""
    for entry in entries:
        if entry.path is None:
            continue
        size = 0
        digest = hashlib.sha256() if entry.sha256 else None
        with entry.path.open("rb") as stream:
            while True:
                block = stream.read(chunk)
                if not block:
                    break
                size += len(block)
                if digest is not None:
                    digest.update(block)
        if size != entry.size:
            raise ValueError(f"input {entry.ref} file size {size} != pinned {entry.size}")
        if digest is not None and digest.hexdigest() != entry.sha256:
            raise ValueError(f"input {entry.ref} file sha256 mismatch")


def validate_campaign_entries(entries, *, counts=(1, 100), require_50mp=True):
    """Return precondition reasons (empty = ready) for a campaign manifest."""
    entries = validate_inputs(entries, allow_empty=True)
    reasons = []
    counts = tuple(counts)
    if not counts or any(type(c) is not int or c <= 0 for c in counts) \
            or len(set(counts)) != len(counts):
        return ["campaign counts must be unique positive integers"]
    if len(entries) != max(counts):
        reasons.append(
            f"campaign manifest must contain exactly {max(counts)} entries, "
            f"got {len(entries)}")
    if any(c > len(entries) for c in counts):
        reasons.append("campaign count exceeds manifest size")
    if require_50mp and not has_50mp_jpeg(entries):
        reasons.append(
            f"campaign requires a JPEG of at least {FIFTY_MP_MIN_PIXELS} pixels")
    return reasons


def campaign_scenarios(entries, *, counts=(1, 100), require_50mp=True):
    """Deterministic subsets: count 1 is the largest entry (the 50 MP one)."""
    entries = validate_inputs(entries)
    reasons = validate_campaign_entries(entries, counts=counts, require_50mp=require_50mp)
    if reasons:
        raise ValueError("; ".join(reasons))
    scenarios = {}
    for count in counts:
        if count == 1:
            scenarios[str(count)] = (max(entries, key=lambda e: e.pixels),)
        else:
            scenarios[str(count)] = entries[:count]
    return scenarios


def load_inputs_json(path):
    """Load a manifest JSON file (list, or ``{"inputs": [...]}``)."""
    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        data = data.get("inputs")
    if type(data) is not list:
        raise ValueError("inputs manifest must be a JSON list")
    entries = []
    for item in data:
        if type(item) is not dict:
            raise ValueError("inputs manifest items must be objects")
        item = dict(item)
        raw_path = item.get("path") or item.get("source_path")
        if raw_path and not Path(raw_path).is_absolute():
            item["path"] = str((path.parent / raw_path).resolve())
        entries.append(item)
    return validate_inputs(entries)


def dump_inputs_json(entries, path):
    Path(path).write_text(
        json.dumps([e.as_manifest() for e in entries], indent=1, sort_keys=True) + "\n",
        encoding="utf-8")


# --------------------------------------------------------------------------
# Receipt validation (the child writes it; the parent only checks coverage)
# --------------------------------------------------------------------------

def validate_receipt_file(receipt_path, entries, *, expected_run_id=None):
    """Return rejection reasons; an exact ref-set match returns [].

    With ``expected_run_id`` (always supplied by :func:`measure_client`)
    the receipt must additionally carry that fresh run's id: a receipt
    written for an earlier run, or an echo without any run binding, is
    rejected however exact its refs are.  A run-bound receipt is still only
    a claim by the measured client -- it never proves server processing.
    """
    path = Path(receipt_path)
    if not path.is_file():
        return [f"receipt_missing:{path.name}"]
    if path.stat().st_size > MAX_RECEIPT_BYTES:
        return ["receipt_too_large"]
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ["receipt_unreadable"]
    if type(data) is not dict or type(data.get("processed_refs")) is not list:
        return ["receipt_schema:processed_refs list required"]
    refs = data["processed_refs"]
    if any(type(r) is not str for r in refs):
        return ["receipt_schema:processed_refs must be strings"]
    reasons = []
    if expected_run_id is not None:
        bound_run = data.get("run_id")
        if type(bound_run) is not str or not bound_run:
            reasons.append("receipt_run_id_missing")
        elif bound_run != expected_run_id:
            reasons.append("receipt_run_id_mismatch")
    if len(set(refs)) != len(refs):
        reasons.append("receipt_duplicate_refs")
    expected = {e.ref for e in entries}
    if set(refs) - expected:
        reasons.append("receipt_unknown_refs")
    if expected - set(refs):
        reasons.append("receipt_missing_refs")
    return reasons


# --------------------------------------------------------------------------
# Guard (runs inside the measured client process only)
# --------------------------------------------------------------------------

class BlockedClientOperation(RuntimeError):
    def __init__(self, category, detail):
        super().__init__(f"{category}: {detail}")
        self.category = category
        self.detail = detail


class GuardRecorder:
    """Append-only recorder for one guarded process.

    Every event carries this recorder's ``pid``, a per-recorder monotonic
    ``seq`` (starting at 1) and the per-run ``guard_token`` handed in by the
    parent, so the parent can check *which* process wrote an event, whether
    its root sequence is contiguous, and whether it belongs to this run at
    all.  Token/seq are run binding, not secrecy: the measured target runs
    in-process and can read them from its own environment (see the module
    docstring on cooperative-guard limits).
    """

    def __init__(self, path, token=None):
        self.path = Path(path)
        self.token = token or uuid.uuid4().hex
        self.violations = []
        self._seq = 0
        self._lock = threading.Lock()

    def record(self, event, **fields):
        with self._lock:
            self._seq += 1
            payload = {
                "event": event,
                "pid": os.getpid(),
                "seq": self._seq,
                "guard_token": self.token,
                **fields,
            }
            line = json.dumps(payload, sort_keys=True) + "\n"
            with self.path.open("a", encoding="utf-8") as stream:
                stream.write(line)

    def violation(self, category, detail, *, raise_error=True):
        detail = str(detail)[:300]
        self.violations.append({"category": category, "detail": detail})
        self.record("violation", category=category, detail=detail)
        if raise_error:
            raise BlockedClientOperation(category, detail)


class _ForbiddenImportFinder:
    def __init__(self, recorder):
        self.recorder = recorder

    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in FORBIDDEN_IMPORT_ROOTS:
            self.recorder.violation("forbidden_import", fullname)
        return None


def _loaded_forbidden():
    return sorted({name for name in sys.modules
                   if name.split(".")[0] in FORBIDDEN_IMPORT_ROOTS})


def _is_weight_path(name):
    return Path(str(name)).suffix.lower() in WEIGHT_SUFFIXES


def _site_dirs():
    dirs = set()
    try:
        for value in sysconfig.get_paths().values():
            if value:
                dirs.add(Path(value))
    except Exception:
        pass
    return dirs


def _is_site_package_path(name):
    try:
        candidate = Path(os.fspath(name)).resolve()
    except (TypeError, ValueError, OSError):
        return False
    return any(candidate.is_relative_to(d) for d in _site_dirs())


def _weight_open_exempt(name):
    return _is_site_package_path(name)


_guard_recorder = None


def _patch_pillow(recorder):
    """Block actual pixel decoding; lazy header parsing stays available."""
    def blocked_load(self, *args, **kwargs):
        recorder.violation(
            "local_decode",
            f"PIL {type(self).__module__}.{type(self).__name__}.load "
            f"size={getattr(self, 'size', None)}")

    try:
        from PIL import Image, ImageFile
        image, image_file = Image.Image, ImageFile.ImageFile
        if not callable(image.load) or not callable(image_file.load):
            return False
        image.load = blocked_load
        if image_file.load is not blocked_load:
            image_file.load = blocked_load
        return image.load is blocked_load and image_file.load is blocked_load
    except Exception:
        return False


def _install_weight_audit_hook(recorder):
    def hook(event, args):
        if event != "open" or not args:
            return
        raw = args[0]
        if isinstance(raw, int):
            return
        try:
            name = os.fspath(raw)
        except TypeError:
            return
        if isinstance(name, bytes):
            name = name.decode("utf-8", "replace")
        if _is_weight_path(name) and not _weight_open_exempt(name):
            recorder.violation("model_weight_open", Path(name).name)

    sys.addaudithook(hook)


def install_guard(evidence_path, token=None):
    """Install the one-shot in-process ban guard. Child processes only."""
    global _guard_recorder
    if _guard_recorder is not None:
        return _guard_recorder
    recorder = GuardRecorder(evidence_path, token=token)
    _guard_recorder = recorder
    loaded = _loaded_forbidden()
    if loaded:
        recorder.violation("forbidden_import", f"already loaded: {loaded[0]}")
    sys.meta_path.insert(0, _ForbiddenImportFinder(recorder))
    pillow_installed = _patch_pillow(recorder)
    _install_weight_audit_hook(recorder)
    recorder.record(
        "guard_installed", pid=os.getpid(),
        pillow_guard_installed=pillow_installed,
        forbidden_imports=sorted(FORBIDDEN_IMPORT_ROOTS))
    return recorder


def install_guard_from_env():
    evidence = os.environ.get(EVIDENCE_ENV)
    if os.environ.get(GUARD_ENV) == "1" and evidence:
        return install_guard(evidence, token=os.environ.get(GUARD_TOKEN_ENV))
    return None


def _prepend_pythonpath(directory):
    existing = os.environ.get("PYTHONPATH", "")
    parts = [p for p in existing.split(os.pathsep) if p]
    if directory not in parts:
        os.environ["PYTHONPATH"] = os.pathsep.join([directory, *parts])


def _same_interpreter(candidate):
    try:
        return os.path.samefile(candidate, sys.executable)
    except (OSError, TypeError, ValueError):
        return os.path.abspath(str(candidate)).lower() == \
            os.path.abspath(sys.executable).lower()


def _split_python_target(target):
    """Return (mode, payload, args) for same-interpreter targets, else None."""
    if not target or not _same_interpreter(target[0]):
        return None
    args = list(target[1:])
    index = 0
    while index < len(args) and args[index] in ("-B", "-I", "-s", "-E", "-q", "-u"):
        index += 1
    if index >= len(args):
        return None
    if args[index] == "-c" and index + 1 < len(args):
        return ("code", args[index + 1], args[index + 2:])
    if args[index] == "-m" and index + 1 < len(args):
        return ("module", args[index + 1], args[index + 2:])
    if not args[index].startswith("-"):
        return ("script", args[index], args[index + 1:])
    return None


def _execute_target(target):
    split = _split_python_target(target)
    if split is None:
        completed = subprocess.run(target, env=dict(os.environ))
        return completed.returncode
    mode, payload, args = split
    if mode == "code":
        sys.argv = ["-c", *args]
        code = compile(payload, "<string>", "exec")
        exec(code, {"__name__": "__main__", "__file__": "<string>"})
        return 0
    if mode == "module":
        sys.argv = [payload, *args]
        runpy.run_module(payload, run_name="__main__", alter_sys=True)
        return 0
    sys.argv = [payload, *args]
    runpy.run_path(payload, run_name="__main__")
    return 0


def _wait_for_guard_ack(recorder):
    """Wait until the parent confirms this recorder's tree kinship.

    The parent only creates the ack file after it has seen this process's
    token-valid ``guard_installed`` pid inside the monitored tree (the
    root itself, or -- for a venv launcher trampoline -- its observed
    interpreter child).  The target does not run before the ack, so a
    very short target cannot finish before the kinship check; without an
    ack within the timeout the run is blocked, never silently verified.
    Loops launched by hand without the ack env skip the wait.
    """
    ack_path = os.environ.get(GUARD_ACK_ENV)
    if not ack_path:
        return
    deadline = time.monotonic() + GUARD_HANDSHAKE_TIMEOUT_SECONDS
    while not Path(ack_path).exists():
        if time.monotonic() >= deadline:
            recorder.violation(
                "guard_handshake_unconfirmed", "parent ack timeout")
        time.sleep(0.01)


def _child_main(argv):
    """Guarded launcher executed inside the measured client process."""
    if len(argv) < 4 or argv[0] != "--evidence" or argv[2] != "--":
        print("invalid guarded-child arguments", file=sys.stderr)
        return 2
    evidence_path = argv[1]
    target = argv[3:]
    if not target:
        print("no client command after --", file=sys.stderr)
        return 2
    recorder = None
    guard_dir = None
    outcome = {"outcome": "failed", "returncode": 1}
    try:
        recorder = install_guard(
            evidence_path, token=os.environ.get(GUARD_TOKEN_ENV))
        # Same-interpreter descendants inherit this recorder's run token via
        # the environment (sitecustomize path).  A descendant launched with
        # a cleared environment gets no token and no guard; the parent's
        # tree watcher accounts for such pids as unaccounted instead.
        os.environ[GUARD_TOKEN_ENV] = recorder.token
        guard_dir = tempfile.mkdtemp(prefix="pod-client-guard-")
        Path(guard_dir, "sitecustomize.py").write_text(_SITECUSTOMIZE, encoding="utf-8")
        _prepend_pythonpath(guard_dir)
        _wait_for_guard_ack(recorder)
        try:
            code = _execute_target(target)
        except BlockedClientOperation:
            outcome = {"outcome": "blocked", "returncode": BLOCKED_EXIT_CODE}
            return BLOCKED_EXIT_CODE
        except SystemExit as exc:
            if exc.code is None:
                code = 0
            elif type(exc.code) is int:
                code = exc.code
            else:
                print(exc.code, file=sys.stderr)
                code = 1
        except Exception as exc:  # target failure type only; client stays opaque
            recorder.record("target_error", error_type=type(exc).__name__)
            code = 1
        loaded = _loaded_forbidden()
        if loaded:
            try:
                recorder.violation("forbidden_import", f"already loaded: {loaded[0]}")
            except BlockedClientOperation:
                outcome = {"outcome": "blocked", "returncode": BLOCKED_EXIT_CODE}
                return BLOCKED_EXIT_CODE
        outcome = {"outcome": "completed" if code == 0 else "failed",
                   "returncode": int(code)}
        return int(code)
    except BlockedClientOperation:
        outcome = {"outcome": "blocked", "returncode": BLOCKED_EXIT_CODE}
        return BLOCKED_EXIT_CODE
    finally:
        # install_guard may itself raise (forbidden module already loaded);
        # its recorder is then only reachable via the module global.
        active_recorder = recorder if recorder is not None else _guard_recorder
        if active_recorder is not None:
            active_recorder.record("child_exit", **outcome)
        if guard_dir is not None:
            shutil.rmtree(guard_dir, ignore_errors=True)
    return BLOCKED_EXIT_CODE  # unreachable; keeps linters honest


# --------------------------------------------------------------------------
# Parent-side measurement
# --------------------------------------------------------------------------

def _substitute_argv(argv, placeholders):
    result = []
    for token in argv:
        text = str(token)
        for key in sorted(placeholders, key=len, reverse=True):
            text = text.replace("{" + key + "}", str(placeholders[key]))
        result.append(text)
    unknown = sorted(set(re.findall(r"\{[a-z_]+\}", " ".join(result))))
    if unknown:
        raise ValueError(f"unknown argv placeholders: {unknown}")
    return result


def pid_in_tree(root_pid, target_pid, descendant_pids):
    return target_pid == root_pid or target_pid in set(descendant_pids)


def _pid_exists(pid):
    try:
        import psutil
    except ImportError:
        return False
    try:
        return bool(psutil.pid_exists(pid))
    except Exception:
        return False


def _descendant_processes(root_pid):
    """Live descendant Process objects of ``root_pid`` (psutil required)."""
    import psutil
    root = psutil.Process(root_pid)
    return list(root.children(recursive=True))


def _classify_descendant(process):
    """Best-effort kind for one observed descendant: python/other/unknown/gone.

    An inspection failure other than the process having vanished (e.g.
    ``AccessDenied`` from ``process.name()``) is ``unknown``, not ``gone``:
    the pid *was* observed in the tree, and the watcher must keep it
    accounted as unconfirmed rather than silently losing it.
    """
    try:
        name = process.name()
    except Exception as error:
        if type(error).__name__ in ("NoSuchProcess", "ZombieProcess"):
            return "gone"
        return "unknown"
    if "python" in name.lower():
        return "python"
    try:
        cmdline = process.cmdline()
    except Exception:
        return "unknown"
    if cmdline:
        if "python" in Path(cmdline[0]).name.lower():
            return "python"
        if _same_interpreter(cmdline[0]):
            return "python"
    return "other"


def _merge_descendant_kind(existing, new):
    """Merge one poll's kind into the watcher's per-pid record.

    An observed pid is never dropped: ``gone`` (vanished between listing
    and inspection) keeps the previous kind, or becomes ``unknown`` when
    nothing better was ever learned.  ``python`` is sticky (a later
    transient failure must not downgrade an interpreter to other/unknown);
    ``unknown`` may be upgraded by a later concrete classification, and a
    concrete ``other`` is not overwritten by a later ``unknown``.
    """
    if existing is None:
        return "unknown" if new == "gone" else new
    if existing == "python" or new == "python":
        return "python"
    if new == "gone":
        return existing
    if existing == "unknown":
        return new
    if new == "unknown":
        return existing
    return existing


def _new_server_observation():
    return {"checks": 0, "outside_seen": 0, "inside_seen": False}


def _record_server_observation(state, *, root_pid, descendant_pids, server_pid,
                               server_exists):
    """Fold one tree snapshot into the server-exclusion observation."""
    if server_pid is None:
        return state
    state["checks"] += 1
    if pid_in_tree(root_pid, server_pid, descendant_pids):
        state["inside_seen"] = True
    elif server_exists:
        state["outside_seen"] += 1
    return state


def _server_status(server_pid, observation):
    """Server inclusion status from polled observations -- never a guess.

    ``unknown_no_server_pid`` when no pid was supplied (absence of evidence
    is reported as unknown, not as excluded), ``inside_client_tree`` when
    the pid was ever observed in the tree (including a late-appearing
    process), ``outside_observed`` only after at least one poll saw the
    live server process outside the tree and none saw it inside, and
    ``unverified`` otherwise (no psutil, pid never existed, no checks).
    """
    if server_pid is None:
        return "unknown_no_server_pid"
    if observation["inside_seen"]:
        return "inside_client_tree"
    if observation["outside_seen"] > 0:
        return "outside_observed"
    return "unverified"


def _observe_run_tree(root_pid, server_pid, stop_event, interval, state):
    """Poll the client tree until told to stop; fill ``state`` in place.

    Records every observed descendant pid with a best-effort kind and folds
    each snapshot into the server observation, so a server process that
    enters the tree late is caught too.  This is polling, not proof: a
    descendant that lives entirely between two polls is not observed (the
    report says "observed", never "proven absent").
    """
    state.setdefault("kinds", {})
    state.setdefault("enumeration_errors", 0)
    state.setdefault("psutil_available", True)
    try:
        import psutil  # noqa: F401
    except ImportError:
        state["psutil_available"] = False
        return
    while not stop_event.is_set():
        try:
            processes = _descendant_processes(root_pid)
        except Exception as error:
            if type(error).__name__ == "NoSuchProcess":
                break
            state["enumeration_errors"] += 1
            stop_event.wait(interval)
            continue
        descendant_pids = set()
        for process in processes:
            descendant_pids.add(process.pid)
            kind = _classify_descendant(process)
            state["kinds"][process.pid] = _merge_descendant_kind(
                state["kinds"].get(process.pid), kind)
        if server_pid is not None:
            _record_server_observation(
                state["server"], root_pid=root_pid,
                descendant_pids=descendant_pids, server_pid=server_pid,
                server_exists=_pid_exists(server_pid))
        stop_event.wait(interval)


def _validate_guard_evidence(path, *, root_pid=None, expected_token=None,
                             returncode=None, observed_descendant_pids=(),
                             confirmed_recorder_pid=None):
    """Parent-side validation of the (client-writable) guard evidence file.

    The measured process could append to this file, so nothing in it is
    trusted at face value: the root recorder's events must carry the
    expected per-run token, form a contiguous ``seq`` sequence for the
    recorder pid, contain exactly one ``guard_installed`` and exactly one
    ``child_exit`` whose outcome/returncode agree with the exit code the
    parent itself observed, and the recorder pid must be *kin* to the
    monitored root: either the root itself, the pid the parent confirmed
    in the pre-target handshake, or a descendant the parent actually
    observed that also wrote a token-valid ``guard_installed`` (the venv
    trampoline case).  A token-valid final from an arbitrary unrelated
    pid is refused -- the token alone proves nothing about tree kinship.
    Any violation event from any pid/token still counts (forging one can
    only reject the run).  Returns a dict with violations, installed
    pids, the root final event (or None), the event count, a corruption
    flag and rejection reasons.
    """
    result = {
        "violations": [],
        "events": 0,
        "corrupt": False,
        "installed_pids": [],
        "pillow_guard_pids": [],
        "root_final": None,
        "recorder_pid": None,
        "recorder_kinship_confirmed": False,
        "reasons": [],
        "token_verified": False,
    }
    if not Path(path).is_file():
        result["corrupt"] = True
        result["reasons"].append("guard_evidence_missing")
        return result
    items = []
    for line in Path(path).read_text(
            encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except ValueError:
            result["corrupt"] = True
            continue
        if type(item) is not dict or type(item.get("event")) is not str:
            result["corrupt"] = True
            continue
        items.append(item)
    result["events"] = len(items)
    if result["corrupt"]:
        result["reasons"].append("guard_evidence_corrupt")

    def token_ok(item):
        return expected_token is None or item.get("guard_token") == expected_token

    if expected_token is not None and any(
            not token_ok(item) for item in items):
        result["reasons"].append("guard_token_mismatch")
    installs = {}
    for item in items:
        if item["event"] == "guard_installed" and token_ok(item):
            pid = item.get("pid")
            if type(pid) is int and pid > 0:
                installs.setdefault(pid, []).append(item)
            else:
                result["reasons"].append("guard_evidence_corrupt")
                result["corrupt"] = True
    installed = sorted(installs)
    result["installed_pids"] = installed
    result["pillow_guard_pids"] = [
        pid for pid, events in sorted(installs.items())
        if len(events) == 1 and _pillow_install_confirmed(events[0])]
    for item in items:
        if item.get("event") == "violation":
            result["violations"].append({
                "category": str(item.get("category", "unknown")),
                "detail": str(item.get("detail", ""))[:300],
                "pid": item.get("pid") if type(item.get("pid")) is int else None,
            })
    # Recorder kinship: the pid that wrote the guarded launcher's
    # child_exit must belong to the monitored tree -- proven by the
    # parent, not merely claimed in the (client-writable) file.  Accept
    # only: (a) the handshake-confirmed pid, (b) the monitored root pid,
    # or (c) a pid the parent actually observed as a descendant that also
    # token-validly installed the guard (venv trampoline interpreter).
    # Anything else -- however valid its token -- is refused.
    final_pids = sorted({
        item["pid"] for item in items
        if item.get("event") == "child_exit" and token_ok(item)
        and type(item.get("pid")) is int})
    if len(final_pids) > 1:
        result["reasons"].append("guard_final_duplicate_root")
    observed_set = set(observed_descendant_pids or ())
    installed_set = set(installed)
    kinship_confirmed = False
    if confirmed_recorder_pid is not None:
        recorder_pid = confirmed_recorder_pid
        if confirmed_recorder_pid in final_pids:
            kinship_confirmed = True
        else:
            result["reasons"].append("guard_recorder_not_in_tree")
    elif root_pid is not None and root_pid in final_pids:
        recorder_pid = root_pid
        kinship_confirmed = True
    elif len(final_pids) == 1 and final_pids[0] in observed_set \
            and final_pids[0] in installed_set:
        recorder_pid = final_pids[0]
        kinship_confirmed = True
    else:
        recorder_pid = final_pids[0] if len(final_pids) == 1 else root_pid
        result["reasons"].append("guard_recorder_not_in_tree")
    result["recorder_pid"] = recorder_pid
    result["recorder_kinship_confirmed"] = kinship_confirmed
    if recorder_pid is None:
        result["reasons"].append("guard_evidence_missing_final")
        return result
    root_items = [
        item for item in items
        if item.get("pid") == recorder_pid and token_ok(item)]
    root_installed = [
        item for item in root_items if item.get("event") == "guard_installed"]
    if len(root_installed) != 1:
        result["reasons"].append("guard_installed_missing_root")
    seqs = [item.get("seq") for item in root_items]
    if any(type(s) is not int for s in seqs) or \
            seqs != list(range(1, len(seqs) + 1)):
        result["reasons"].append("guard_evidence_sequence_gap")
    finals = [item for item in root_items if item.get("event") == "child_exit"]
    if not finals:
        result["reasons"].append("guard_evidence_missing_final")
        return result
    if len(finals) > 1:
        result["reasons"].append("guard_final_duplicate_root")
        return result
    final = finals[0]
    result["root_final"] = final
    result["token_verified"] = (
        bool(root_installed) and token_ok(final) and kinship_confirmed)
    outcome = final.get("outcome")
    final_rc = final.get("returncode")
    # Strict outcome/exit table, additionally cross-checked against the
    # returncode the parent itself observed: completed only with 0,
    # blocked only with the guard's BLOCKED_EXIT_CODE, failed only with a
    # nonzero code.  blocked/0, blocked/1 and completed/86 are all lies.
    consistent = (
        type(final_rc) is int
        and ((outcome == "completed" and final_rc == 0)
             or (outcome == "blocked" and final_rc == BLOCKED_EXIT_CODE)
             or (outcome == "failed" and final_rc != 0))
        and (returncode is None or final_rc == returncode))
    if root_items and root_items[-1] is not final:
        consistent = False
    if not consistent:
        result["reasons"].append("guard_final_mismatch")
    return result


def _pillow_install_confirmed(event):
    return (type(event.get("seq")) is int and event["seq"] == 1
            and event.get("pillow_guard_installed") is True)


def _install_events_from_evidence(path, token):
    """Token-valid guard_installed events currently in the evidence file."""
    try:
        lines = Path(path).read_text(
            encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []
    events = []
    for line in lines:
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except ValueError:
            continue
        if type(item) is dict and item.get("event") == "guard_installed" \
                and type(item.get("pid")) is int \
                and (token is None or item.get("guard_token") == token):
            events.append(item)
    return events


def _await_guard_handshake(root_pid, evidence_path, ack_path, token,
                           is_running):
    """Confirm the recorder's pid in the monitored tree; then ack it.

    Polls the evidence file for a token-valid ``guard_installed`` and, for
    each candidate pid, takes a fresh descendant snapshot of the root.
    The recorder waits for the ack before running any target code, so it
    is alive for the snapshot even on very short runs -- kinship is
    established by the parent *before* the measured work starts, not
    reconstructed after exit.  Pin the Pillow result before the target
    can rewrite the evidence. Return (None, False) on timeout or early exit.
    """
    deadline = time.monotonic() + GUARD_HANDSHAKE_TIMEOUT_SECONDS
    while time.monotonic() < deadline:
        candidates = _install_events_from_evidence(evidence_path, token)
        if candidates:
            try:
                descendants = {root_pid} | {
                    p.pid for p in _descendant_processes(root_pid)}
            except Exception:
                descendants = {root_pid}
            for event in candidates:
                if event["pid"] not in descendants:
                    continue
                try:
                    Path(ack_path).write_text("ok\n", encoding="utf-8")
                except OSError:
                    pass
                return event["pid"], _pillow_install_confirmed(event)
        if not is_running():
            break
        time.sleep(0.025)
    return None, False


def measure_client(argv, *, kind, inputs=(), receipt_path=None, inputs_path=None,
                   server_pid=None, reserve_mib=DEFAULT_RESERVE_MIB,
                   tree_limit_mib=DEFAULT_TREE_LIMIT_MIB,
                   poll_seconds=DEFAULT_POLL_SECONDS, timeout=1800,
                   cwd=None, env=None, evidence_dir=None, verify_files=True):
    """Measure one guarded client process; return the full report dict.

    ``argv`` is the client command (placeholders ``{inputs}``, ``{receipt}``,
    ``{count}``, ``{kind}`` and ``{run_id}`` are substituted).  Configuration
    errors raise ``ValueError`` before anything is launched; runtime
    outcomes (refusal, guard block, receipt mismatch ...) are reported,
    never hidden.

    ``accepted`` (alias ``measurement_accepted``) judges only this fresh
    measurement.  ``end_to_end_verified`` is always False here: kind
    ``end_to_end`` is an *attempt* whose client-written receipt must be
    fresh, run-bound and ref-exact for the measurement to be accepted, but
    server processing can only be confirmed by a trusted verifier outside
    this module (see :data:`END_TO_END_VERIFICATION_REQUIRED_FACTS`).
    """
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {sorted(KINDS)}, got {kind!r}")
    if isinstance(argv, (str, bytes)) or not argv:
        raise ValueError("argv must be a non-empty sequence of arguments")
    argv = [str(a) for a in argv]
    if "__child__" in argv:
        raise ValueError("argv must not recursively use the guarded launcher")
    entries = validate_inputs(
        inputs, allow_empty=(kind in ("import", "control")))
    if kind == "end_to_end":
        if not entries:
            raise ValueError("end_to_end requires at least one input")
        if receipt_path is None:
            raise ValueError("end_to_end requires a receipt path")
    if server_pid is not None and (type(server_pid) is not int or server_pid <= 0):
        raise ValueError("server_pid must be a positive integer or None")
    if verify_files:
        verify_input_files(entries)
    limits = LowRamLimits(reserve_mib=reserve_mib, tree_limit_mib=tree_limit_mib,
                          poll_seconds=poll_seconds)

    run_id = uuid.uuid4().hex
    guard_token = uuid.uuid4().hex
    started_at = time.time()
    work_cwd = Path(cwd) if cwd else REPO_ROOT
    receipt_abs = None
    if receipt_path is not None:
        receipt_abs = Path(receipt_path)
        if not receipt_abs.is_absolute():
            receipt_abs = (work_cwd / receipt_abs).resolve()
        if receipt_abs.exists():
            # A stale/foreign receipt must never be reused, adopted or
            # silently overwritten: refuse before launching anything.
            raise ValueError(
                f"receipt path already exists, refusing stale receipt: {receipt_abs}")

    rejection_reasons = []
    violations = []
    guard_events = 0
    guard_final = None
    guard_corrupt = False
    guard_reasons = []
    installed_pids = []
    guard_recorder_pid = None
    guard_kinship_confirmed = False
    handshake_recorder_pid = None
    handshake_pillow = False
    guard_token_verified = False
    root_pid = None
    low_report = None
    returncode = None
    server_observation = _new_server_observation()
    tree_state = {
        "kinds": {},
        "enumeration_errors": 0,
        "psutil_available": True,
        "server": server_observation,
    }
    watcher_stop = None
    watcher_thread = None

    with tempfile.TemporaryDirectory(prefix="pod-client-memory-") as temp:
        temp_dir = Path(temp)
        if evidence_dir is not None:
            evidence_dir = Path(evidence_dir)
            evidence_dir.mkdir(parents=True, exist_ok=True)
            evidence_path = evidence_dir / f"{run_id}.guard.jsonl"
            if evidence_path.exists():
                raise ValueError(
                    f"guard evidence path already exists: {evidence_path}")
        else:
            evidence_path = temp_dir / "guard.jsonl"
        ack_path = evidence_path.with_name(evidence_path.name + ".ack")
        if inputs_path is not None:
            manifest_path = Path(inputs_path)
            if not manifest_path.is_absolute():
                manifest_path = (work_cwd / manifest_path).resolve()
        else:
            manifest_path = temp_dir / "inputs.json"
            dump_inputs_json(entries, manifest_path)

        substituted = _substitute_argv(argv, {
            "inputs": str(manifest_path),
            "receipt": str(receipt_abs) if receipt_abs else "",
            "count": str(len(entries)),
            "kind": kind,
            "run_id": run_id,
        })
        guarded_argv = [
            sys.executable, "-B", "-m", "audit.pod_client_memory",
            "__child__", "--evidence", str(evidence_path), "--", *substituted,
        ]
        child_env = dict(os.environ)
        child_env[GUARD_ENV] = "1"
        child_env[EVIDENCE_ENV] = str(evidence_path)
        child_env[GUARD_TOKEN_ENV] = guard_token
        child_env[GUARD_ACK_ENV] = str(ack_path)
        child_env["PYTHONDONTWRITEBYTECODE"] = "1"
        pythonpath = [str(REPO_ROOT)]
        if child_env.get("PYTHONPATH"):
            pythonpath.append(child_env["PYTHONPATH"])
        child_env["PYTHONPATH"] = os.pathsep.join(pythonpath)
        if env:
            child_env.update({str(k): str(v) for k, v in env.items()})
        # Caller env must not be able to strip/retarget the guard wiring.
        child_env[GUARD_ENV] = "1"
        child_env[EVIDENCE_ENV] = str(evidence_path)
        child_env[GUARD_TOKEN_ENV] = guard_token
        child_env[GUARD_ACK_ENV] = str(ack_path)

        monitor = LowRamMonitor(limits)
        try:
            handle = monitor.start(
                guarded_argv, phase=kind, cwd=str(work_cwd), env=child_env)
            root_pid = handle.pid
            watcher_stop = threading.Event()
            watcher_thread = threading.Thread(
                target=_observe_run_tree,
                args=(root_pid, server_pid, watcher_stop,
                      min(max(float(poll_seconds), 0.005), 0.05), tree_state),
                name="pod-client-tree-watcher", daemon=True)
            watcher_thread.start()
            if server_pid is not None:
                try:
                    initial_descendants = {
                        p.pid for p in _descendant_processes(root_pid)}
                except Exception:
                    initial_descendants = None
                if initial_descendants is not None:
                    _record_server_observation(
                        server_observation, root_pid=root_pid,
                        descendant_pids=initial_descendants,
                        server_pid=server_pid,
                        server_exists=_pid_exists(server_pid))
                    if server_observation["inside_seen"]:
                        handle.stop(
                            "server_inside_client_tree",
                            "server pid is inside the measured client tree")
            # Handshake before the target runs: the recorder waits for our
            # ack, so even a very short target cannot finish before its
            # pid is confirmed inside the monitored tree.
            handshake_recorder_pid, handshake_pillow = _await_guard_handshake(
                root_pid, evidence_path, ack_path, guard_token,
                lambda: handle.poll() is None)
            returncode = handle.wait(timeout=timeout)
        except LowRamRefusal as error:
            rejection_reasons.append(f"refused:{error.reason}")
        finally:
            if watcher_stop is not None:
                watcher_stop.set()
            if watcher_thread is not None:
                watcher_thread.join(timeout=2)
            try:
                monitor.close()
            except Exception:
                pass
            low_report = monitor.report()

        guard_info = _validate_guard_evidence(
            evidence_path, root_pid=root_pid, expected_token=guard_token,
            returncode=returncode,
            observed_descendant_pids=sorted(tree_state["kinds"]),
            confirmed_recorder_pid=handshake_recorder_pid)
        violations = guard_info["violations"]
        guard_events = guard_info["events"]
        guard_final = guard_info["root_final"]
        guard_corrupt = guard_info["corrupt"]
        guard_reasons = guard_info["reasons"]
        installed_pids = guard_info["installed_pids"]
        guard_recorder_pid = guard_info["recorder_pid"]
        guard_kinship_confirmed = guard_info["recorder_kinship_confirmed"]
        guard_token_verified = guard_info["token_verified"]
        try:
            ack_path.unlink()
        except OSError:
            pass

    if low_report is None:
        low_report = monitor.report()
    overall = low_report.get("overall", {})
    peak_value = overall.get(
        "peak_private_bytes"
        if low_report.get("limits", {}).get("tree_metric") == "private"
        else "peak_rss_bytes")
    if low_report.get("status") != "completed":
        rejection_reasons.append(
            f"monitor_status:{low_report.get('status')}"
            + (f":{low_report.get('stop_reason')}" if low_report.get("stop_reason") else ""))
    if returncode != 0:
        rejection_reasons.append(f"client_returncode:{returncode}")
    if violations:
        rejection_reasons.append(f"guard_violations:{len(violations)}")
    for reason in guard_reasons:
        if reason not in rejection_reasons:
            rejection_reasons.append(reason)
    # Observed-tree accounting: every observed Python (or unclassifiable)
    # descendant must have a token-valid guard_installed event for its pid.
    # A descendant spawned with a cleared environment, -I/-S/-s flags or a
    # native binary never installs the guard; the first two are rejected
    # here, native descendants are outside the cooperative Python guard
    # and are reported without any verified claim.
    kinds_by_pid = tree_state["kinds"]
    installed_set = set(installed_pids)
    unaccounted_pids = sorted(
        pid for pid, kind in kinds_by_pid.items()
        if kind in ("python", "unknown") and pid not in installed_set)
    non_python_pids = sorted(
        pid for pid, kind in kinds_by_pid.items() if kind == "other")
    if root_pid is None:
        coverage_status = "not_started"
    elif not tree_state["psutil_available"] or tree_state["enumeration_errors"]:
        coverage_status = "unverified"
        rejection_reasons.append("guard_tree_coverage_unverified")
    elif unaccounted_pids:
        coverage_status = "unaccounted_descendants"
        rejection_reasons.append("guard_unaccounted_descendants")
    else:
        coverage_status = "observed_accounted"
    # Include even short-lived interpreters that recorded an install between
    # polls. Missing Pillow is allowed for controls, but never proves coverage.
    pillow_pids = [
        pid for pid in guard_info["pillow_guard_pids"]
        if pid != guard_recorder_pid or handshake_pillow]
    pillow_guard_verified = (
        guard_token_verified and not guard_reasons
        and coverage_status == "observed_accounted"
        and guard_recorder_pid in pillow_pids and pillow_pids == installed_pids)
    if low_report.get("samples", 0) == 0:
        rejection_reasons.append("no_memory_samples")
    if peak_value is None:
        rejection_reasons.append("peak_metric_unavailable")
    server_status = _server_status(server_pid, server_observation)
    server_excluded_verified = server_status == "outside_observed"
    if server_status == "inside_client_tree":
        rejection_reasons.append("server_inside_client_tree")
    elif not server_excluded_verified and (
            server_pid is not None or kind == "end_to_end"):
        # An explicitly claimed server that could not be observed outside,
        # and any end-to-end attempt without an identified server: the
        # exclusion is unknown/unverified, never silently verified.  Pure
        # import/control measurements make no server claim and are not
        # rejected for an unidentified server.
        rejection_reasons.append("server_exclusion_unverified")
    receipt_reasons = []
    if kind == "end_to_end":
        receipt_reasons = validate_receipt_file(
            receipt_abs, entries, expected_run_id=run_id)
        rejection_reasons.extend(receipt_reasons)

    accepted = not rejection_reasons
    server_included = (
        True if server_status == "inside_client_tree"
        else False if server_status == "outside_observed"
        else None)
    return {
        "schema": SCHEMA,
        "run_id": run_id,
        "kind": kind,
        "accepted": accepted,
        "measurement_accepted": accepted,
        "end_to_end_verified": False,
        "end_to_end": {
            "status": "not_verified",
            "reason": "no_trusted_external_verifier",
            "attempted_kind": kind,
            "client_receipt_valid_for_this_run": bool(
                kind == "end_to_end" and not receipt_reasons),
            "required_facts": list(END_TO_END_VERIFICATION_REQUIRED_FACTS),
        },
        "rejection_reasons": rejection_reasons,
        "scope": "client_process_tree_only",
        "server_included": server_included,
        "server_inclusion_status": server_status,
        "server_pid": server_pid,
        "server_excluded_verified": server_excluded_verified,
        "server_checks": server_observation["checks"],
        "server_outside_seen": server_observation["outside_seen"],
        "started_at_unix": started_at,
        "client_argv_sha256": hashlib.sha256(
            json.dumps(argv, ensure_ascii=False).encode("utf-8")).hexdigest(),
        "python": sys.version.split()[0],
        "platform": sys.platform,
        "limits": {
            "reserve_mib": reserve_mib,
            "tree_limit_mib": tree_limit_mib,
            "poll_seconds": poll_seconds,
        },
        "inputs": summarize_inputs(entries),
        "guard": {
            "events": guard_events,
            "violations": violations,
            "final": guard_final,
            "blocked_exit_code": BLOCKED_EXIT_CODE,
            "forbidden_imports": sorted(FORBIDDEN_IMPORT_ROOTS),
            "root_pid": root_pid,
            "recorder_pid": guard_recorder_pid,
            "handshake_recorder_pid": handshake_recorder_pid,
            "recorder_kinship_confirmed": guard_kinship_confirmed,
            "installed_pids": installed_pids,
            "pillow_guard_pids": pillow_pids,
            "pillow_guard_verified": pillow_guard_verified,
            "token_verified": guard_token_verified,
            "coverage_status": coverage_status,
            "observed_tree_accounted": coverage_status == "observed_accounted",
            "observed_descendant_pids": sorted(kinds_by_pid),
            "unaccounted_descendant_pids": unaccounted_pids,
            "non_python_descendant_pids": non_python_pids,
            "enumeration_errors": tree_state["enumeration_errors"],
        },
        "returncode": returncode,
        "samples": low_report.get("samples"),
        "peak_rss_bytes": overall.get("peak_rss_bytes"),
        "peak_private_bytes": overall.get("peak_private_bytes"),
        "min_available_bytes": overall.get("min_available_bytes"),
        "elapsed_seconds": overall.get("elapsed_seconds"),
        "low_ram": low_report,
    }


def run_campaign(argv_template, entries, *, counts=(1, 100), require_50mp=True,
                 out_dir=None, timeout=1800, **measure_kwargs):
    """Run every campaign scenario in a fresh guarded client process.

    ``accepted_all`` / ``measurement_accepted_all`` mean every scenario's
    *measurement* was accepted.  ``end_to_end_verified_all`` is always
    False: no scenario here calls a server through a trusted verifier (a
    client receipt echoing refs is not server confirmation).
    """
    entries = validate_inputs(entries)
    reasons = validate_campaign_entries(
        entries, counts=counts, require_50mp=require_50mp)
    if reasons:
        raise ValueError("; ".join(reasons))
    verify_input_files(entries)
    scenarios = campaign_scenarios(entries, counts=counts, require_50mp=require_50mp)
    own_temp = None
    if out_dir is None:
        own_temp = tempfile.TemporaryDirectory(prefix="pod-client-campaign-")
        root = Path(own_temp.name)
    else:
        root = Path(out_dir)
        root.mkdir(parents=True, exist_ok=True)
    # Freshness for the whole campaign is checked before anything runs:
    # a receipt left by an earlier campaign must never be adopted or
    # silently deleted and replaced.
    for name in scenarios:
        stale_receipt = root / f"count_{name}.receipt.json"
        if stale_receipt.exists():
            raise ValueError(
                f"campaign receipt already exists, refusing stale file: {stale_receipt}")
    reports = {}
    try:
        for name, subset in scenarios.items():
            manifest_path = root / f"count_{name}.inputs.json"
            receipt_path = root / f"count_{name}.receipt.json"
            dump_inputs_json(subset, manifest_path)
            kwargs = dict(measure_kwargs)
            kwargs.setdefault("evidence_dir", root)
            report = measure_client(
                argv_template, kind="end_to_end", inputs=subset,
                receipt_path=receipt_path, inputs_path=manifest_path,
                timeout=timeout, verify_files=False, **kwargs)
            reports[name] = report
            (root / f"count_{name}.report.json").write_text(
                json.dumps(report, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    finally:
        if own_temp is not None:
            own_temp.cleanup()
    return {
        "schema": SCHEMA,
        "campaign": True,
        "counts": [int(c) for c in counts],
        "require_50mp": bool(require_50mp),
        "inputs": summarize_inputs(entries),
        "scenarios": reports,
        "accepted_all": all(
            r["measurement_accepted"] for r in reports.values()),
        "measurement_accepted_all": all(
            r["measurement_accepted"] for r in reports.values()),
        "end_to_end_verified_all": all(
            r["end_to_end_verified"] for r in reports.values()),
    }


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def _build_parser():
    parser = argparse.ArgumentParser(
        prog="python -m audit.pod_client_memory",
        description="Isolated Manager-client peak-RAM measurement (pod task 4.1).")
    sub = parser.add_subparsers(dest="command", required=True)

    measure = sub.add_parser(
        "measure", help="measure one guarded client run")
    measure.add_argument("--kind", required=True, choices=sorted(KINDS))
    measure.add_argument("--inputs", help="manifest JSON (list or {inputs: [...]})")
    measure.add_argument("--receipt", help="fresh receipt path the attempted end-to-end client must write (must not exist yet)")
    measure.add_argument("--out", help="write the JSON report here (default: stdout)")
    measure.add_argument("--reserve-mib", type=int, default=DEFAULT_RESERVE_MIB)
    measure.add_argument("--tree-limit-mib", type=int, default=DEFAULT_TREE_LIMIT_MIB)
    measure.add_argument("--poll-seconds", type=float, default=DEFAULT_POLL_SECONDS)
    measure.add_argument("--timeout", type=float, default=1800)
    measure.add_argument("--server-pid", type=int, default=None)
    measure.add_argument("--evidence-dir", default=None)

    campaign = sub.add_parser(
        "campaign", help="run count scenarios (default 1 and 100) in fresh processes")
    campaign.add_argument("--inputs", required=True, help="manifest JSON")
    campaign.add_argument("--out-dir", required=True)
    campaign.add_argument("--counts", default="1,100")
    campaign.add_argument("--no-require-50mp", action="store_true")
    campaign.add_argument("--reserve-mib", type=int, default=DEFAULT_RESERVE_MIB)
    campaign.add_argument("--tree-limit-mib", type=int, default=DEFAULT_TREE_LIMIT_MIB)
    campaign.add_argument("--poll-seconds", type=float, default=DEFAULT_POLL_SECONDS)
    campaign.add_argument("--timeout", type=float, default=1800)
    campaign.add_argument("--server-pid", type=int, default=None)
    return parser


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["__child__"]:
        return _child_main(argv[1:])
    if "--" not in argv:
        print("client command is required after --", file=sys.stderr)
        return 2
    separator = argv.index("--")
    head, client_argv = argv[:separator], argv[separator + 1:]
    if not client_argv:
        print("client command is required after --", file=sys.stderr)
        return 2
    args = _build_parser().parse_args(head)
    try:
        if args.command == "measure":
            entries = load_inputs_json(args.inputs) if args.inputs else ()
            report = measure_client(
                client_argv, kind=args.kind, inputs=entries,
                receipt_path=args.receipt, server_pid=args.server_pid,
                reserve_mib=args.reserve_mib, tree_limit_mib=args.tree_limit_mib,
                poll_seconds=args.poll_seconds, timeout=args.timeout,
                evidence_dir=args.evidence_dir)
            text = json.dumps(report, indent=1, sort_keys=True) + "\n"
            if args.out:
                Path(args.out).write_text(text, encoding="utf-8")
            else:
                sys.stdout.write(text)
            return 0 if report["accepted"] else 3
        counts = tuple(int(p) for p in args.counts.split(",") if p.strip())
        entries = load_inputs_json(args.inputs)
        summary = run_campaign(
            client_argv, entries, counts=counts,
            require_50mp=not args.no_require_50mp, out_dir=args.out_dir,
            timeout=args.timeout, server_pid=args.server_pid,
            reserve_mib=args.reserve_mib, tree_limit_mib=args.tree_limit_mib,
            poll_seconds=args.poll_seconds)
        Path(args.out_dir, "summary.json").write_text(
            json.dumps(summary, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        print(f"campaign measurement_accepted_all={summary['accepted_all']} "
              f"end_to_end_verified_all={summary['end_to_end_verified_all']} "
              f"out={args.out_dir}")
        return 0 if summary["accepted_all"] else 3
    except (ValueError, OSError) as error:
        print(f"pod_client_memory: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
