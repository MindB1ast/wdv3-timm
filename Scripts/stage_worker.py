"""One-group worker process, phase progress, and subprocess launcher.

The request carries only store/frame references and model specifications, never
pixels. Production groups are launched through `Scripts.low_ram_runner` and
`Scripts.low_ram_monitor`; the lightweight launcher here remains usable by
standalone callers and tests.
"""

import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import types

from .artifact_store import canonical_bytes


ROOT = Path(__file__).resolve().parents[1]


def runtime_module():
    """Load the backend without importing the full workflow API/UI stack."""
    assert __package__ is not None
    package = __package__.rsplit('.Scripts', 1)[0] if '.Scripts' in __package__ else '_wdv3_backend'
    if package not in sys.modules:
        module = types.ModuleType(package)
        module.__path__ = [str(ROOT)]
        sys.modules[package] = module
        scripts = sys.modules[__package__]
        sys.modules[package + '.Scripts'] = scripts
        prefix = __package__ + '.'
        for name, loaded in list(sys.modules.items()):
            if name.startswith(prefix):
                sys.modules[package + '.Scripts.' + name[len(prefix):]] = loaded
    return importlib.import_module(package + '.comfy_persistent_runtime')


def _atomic_bytes(path, data, *, durable=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    try:
        with open(temp, 'wb') as stream:
            stream.write(data)
            stream.flush()
            if durable:
                os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        try:
            temp.unlink()
        except OSError:
            pass


def _is_disk_full(exc):
    seen, current = set(), exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, OSError):
            if getattr(current, 'errno', None) in (28, 122) or getattr(current, 'winerror', None) == 112:
                return True
            text = str(current).lower()
            if any(marker in text for marker in (
                    'no space left', 'disk full', 'not enough space', 'not enough disk')):
                return True
        current = current.__cause__ or current.__context__
    return False


def write_group_request(request, path):
    path = Path(path)
    _atomic_bytes(path, canonical_bytes(request), durable=True)
    return path


def group_command(request_path, *, python=None, worker_module='Scripts.stage_worker'):
    return [python or sys.executable, '-B', '-m', worker_module,
            str(Path(request_path))]


def _progress_writer(path):
    state = {'schema_version': 1, 'pid': os.getpid(), 'phase': 'prepare', 'models': {}}

    def write(phase, model=None):
        try:
            if phase not in ('prepare', 'load', 'inference'):
                return
            state['phase'] = phase
            if model is not None and phase in ('load', 'inference'):
                if not isinstance(model, str) or not model:
                    return
                entry = state['models'].setdefault(model, {'loads': 0, 'calls': 0})
                entry['loads' if phase == 'load' else 'calls'] += 1
            payload = json.dumps(state, separators=(',', ':')).encode('utf-8')
            # On Windows the parent may be reading progress.json while we replace
            # it; a transient sharing violation must not lose a phase marker.
            for attempt in range(5):
                try:
                    _atomic_bytes(path, payload)
                    break
                except OSError:
                    if attempt == 4:
                        raise
                    time.sleep(0.005)
        except OSError:
            pass  # progress is best-effort, never a reason to abort computation

    return write


def run_request(request, *, hooks=None):
    """Execute one request and persist its JSON report if `result_path` is set."""
    result_path = request.get('result_path') if isinstance(request, dict) else None
    progress_path = request.get('progress_path') if isinstance(request, dict) else None
    progress = _progress_writer(progress_path) if progress_path else None
    try:
        backend = runtime_module()
        report = backend.run_group_request(request, hooks=hooks, progress=progress)
        if 'ok' not in report:
            report['ok'] = bool(report.get('complete') and not report.get('failure'))
    except Exception as exc:  # structured worker boundary
        failure = 'disk_full' if _is_disk_full(exc) else None
        group = request.get('group') if isinstance(request, dict) else None
        report = {
            'schema_version': 1, 'ok': False, 'complete': False,
            'group_id': group.get('group_id') if isinstance(group, dict) else None,
            'pid': os.getpid(), 'actions': [], 'counters': {},
            'geometry_attempts': {}, 'failure': failure,
            'error': {'code': failure or type(exc).__name__, 'message': str(exc)},
        }
    if result_path:
        _atomic_bytes(result_path, canonical_bytes(report), durable=True)
    return report


def launch_group_process(request, *, python=None, timeout=None, cwd=None, env=None,
                         worker_module='Scripts.stage_worker'):
    """Run exactly one prepared group in a separate process and parse its JSON."""
    with TemporaryDirectory(prefix='wdv3-stage-group-') as directory:
        request_path = write_group_request(request, Path(directory) / 'request.json')
        command = group_command(request_path, python=python, worker_module=worker_module)
        child_env = dict(os.environ if env is None else env)
        child_env.setdefault('PYTHONIOENCODING', 'utf-8')
        completed = subprocess.run(
            command, capture_output=True, text=True, encoding='utf-8',
            cwd=str(cwd or ROOT), env=child_env, timeout=timeout)
    try:
        report = json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError('Stage worker returned invalid JSON: ' + completed.stderr[:400]) from exc
    if completed.returncode not in (0, 2, 3):
        raise RuntimeError('Stage worker failed: ' + completed.stderr[:400])
    return report


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) > 1:
        raise SystemExit('Usage: python -m Scripts.stage_worker [request.json]')
    try:
        if args:
            request = json.loads(Path(args[0]).read_text(encoding='utf-8'))
        else:
            request = json.load(sys.stdin)
        report = run_request(request)
    except Exception as exc:  # CLI boundary: structured JSON only.
        sys.stderr.write(canonical_bytes(dict(ok=False, error=dict(
            code=type(exc).__name__, message=str(exc)))).decode('utf-8') + '\n')
        return 1
    sys.stdout.write(canonical_bytes(report).decode('utf-8') + '\n')
    if report.get('complete') and report.get('ok', True) and not report.get('failure'):
        return 0
    return 3 if report.get('failure') == 'disk_full' else 2


if __name__ == '__main__':
    raise SystemExit(main())
