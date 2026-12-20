"""Launch one prepared stage group as a real monitored child process."""

from copy import deepcopy
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import threading
import uuid

from .artifact_store import StoreError, canonical_bytes
from .low_ram_monitor import LowRamLimits, LowRamMonitor, LowRamRefusal


ROOT = Path(__file__).resolve().parents[1]


def _atomic_write(path, data, *, durable=False):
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


def _read_json(path):
    try:
        value = json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) else None


class ProcessGroupRunner:
    """Run each group in its own LowRamMonitor-wrapped process tree.

    The parent holds no model and only references. A progress watcher switches
    monitor phases and records model load/call events emitted by the child.
    After wait/stop the whole child tree is finalized before the next group.
    """

    def __init__(self, store, *, limits=None, python=None,
                 worker_module='Scripts.stage_worker', cwd=None, env=None,
                 timeout=None, cancel=None, monitor_factory=None, temp_root=None):
        self.store = store
        if limits is None:
            limits = LowRamLimits()
        elif isinstance(limits, dict):
            limits = LowRamLimits(**limits)
        elif not isinstance(limits, LowRamLimits):
            try:
                limits = LowRamLimits(
                    reserve_mib=limits.reserve_mib, tree_limit_mib=limits.tree_limit_mib,
                    poll_seconds=limits.poll_seconds,
                    tree_metric=getattr(limits, 'tree_metric', None))
            except AttributeError as exc:
                raise TypeError('limits must be LowRamLimits, mapping or None') from exc
        self.limits = limits
        self.python = python
        self.worker_module = worker_module
        self.cwd = cwd or ROOT
        self.env = env
        self.timeout = timeout
        self.cancel = cancel
        self.monitor_factory = monitor_factory or LowRamMonitor
        self.temp_root = temp_root

    def _monitor(self):
        return self.monitor_factory(self.limits)

    def run(self, request):
        group = request.get('group') if isinstance(request, dict) else None
        group_id = group.get('group_id') if isinstance(group, dict) else None
        keys = list(group.get('keys') or []) if isinstance(group, dict) else []
        claim_owner = uuid.uuid4().hex
        with TemporaryDirectory(prefix='wdv3-stage-group-', dir=self.temp_root) as directory:
            work = Path(directory)
            progress_path = work / 'progress.json'
            result_path = work / 'result.json'
            request = deepcopy(request)
            request['claim_owner'] = claim_owner
            request['progress_path'] = str(progress_path)
            request['result_path'] = str(result_path)
            request_path = work / 'request.json'
            _atomic_write(request_path, canonical_bytes(request), durable=True)
            command = [self.python or sys.executable, '-B', '-m', self.worker_module,
                       str(request_path)]
            child_env = dict(os.environ if self.env is None else self.env)
            child_env.setdefault('PYTHONIOENCODING', 'utf-8')
            monitor = self._monitor()
            last_phase = 'prepare'
            last_models = {}
            stop_watch = threading.Event()

            def watch_progress():
                nonlocal last_phase
                while not stop_watch.wait(0.01):
                    state = _read_json(progress_path)
                    if state is None:
                        continue
                    phase = state.get('phase')
                    if isinstance(phase, str) and phase and phase != last_phase:
                        try:
                            monitor.set_phase(phase)
                            last_phase = phase
                        except RuntimeError:
                            pass
                    models = state.get('models')
                    if not isinstance(models, dict):
                        continue
                    for name, counts in models.items():
                        if not isinstance(counts, dict):
                            continue
                        previous = last_models.get(name, {'loads': 0, 'calls': 0})
                        loads = int(counts.get('loads', 0))
                        calls = int(counts.get('calls', 0))
                        try:
                            for _ in range(max(0, loads - previous['loads'])):
                                monitor.record_load(name)
                            if calls > previous['calls']:
                                monitor.record_call(name, count=calls - previous['calls'])
                        except RuntimeError:
                            pass
                        last_models[name] = {'loads': loads, 'calls': calls}

            stdout_path, stderr_path = work / 'stdout.log', work / 'stderr.log'
            stdout_file = open(stdout_path, 'wb')
            stderr_file = open(stderr_path, 'wb')
            handle = None
            startup_error = None
            watcher = None
            try:
                try:
                    handle = monitor.start(
                        command, phase='prepare', cwd=str(self.cwd), env=child_env,
                        stdout=stdout_file, stderr=stderr_file)
                except (LowRamRefusal, OSError) as exc:
                    startup_error = exc
                if handle is not None:
                    watcher = threading.Thread(target=watch_progress,
                                               name='low-ram-progress', daemon=True)
                    watcher.start()
                    handle.wait(timeout=self.timeout, cancel=self.cancel)
            finally:
                stop_watch.set()
                if watcher is not None:
                    watcher.join(timeout=1)
                try:
                    stdout_file.close()
                finally:
                    stderr_file.close()
                try:
                    self.store.release_owned(claim_owner, keys)
                except (StoreError, OSError):
                    pass
                monitor.close()
            monitor_report = monitor.report()
            last_progress = _read_json(progress_path) or {}
            if startup_error is not None:
                if isinstance(startup_error, LowRamRefusal):
                    return dict(
                        schema_version=1, ok=False, complete=False, status='refused',
                        group_id=group_id, pid=None, actions=[], counters={},
                        geometry_attempts={}, failure=None,
                        stop_reason=startup_error.reason, diagnosis=startup_error.diagnosis,
                        monitor=monitor_report, returncode=None)
                return dict(
                    schema_version=1, ok=False, complete=False, status='failed',
                    group_id=group_id, pid=None, actions=[], counters={},
                    geometry_attempts={}, failure='launch_failed',
                    stop_reason='launch_failed', diagnosis=str(startup_error),
                    monitor=monitor_report, returncode=None)
            result = _read_json(result_path)
            worker_pid = None
            if result is not None:
                candidate = result.get('pid')
                if (type(candidate) is not int or candidate <= 0
                        or (result.get('group_id') is not None
                            and result.get('group_id') != group_id)):
                    result = None
                else:
                    worker_pid = candidate
            if worker_pid is None:
                candidate = last_progress.get('pid')
                if type(candidate) is int and candidate > 0:
                    worker_pid = candidate
            reported_pid = worker_pid if worker_pid is not None else handle.pid
            if monitor_report.get('status') == 'stopped' or monitor_report.get('stop_reason'):
                reason = monitor_report.get('stop_reason') or 'stopped'
                base = result if isinstance(result, dict) else {}
                return dict(
                    schema_version=1, ok=False, complete=False, status='stopped',
                    group_id=group_id, pid=reported_pid, root_pid=handle.pid,
                    actions=base.get('actions', []), counters=base.get('counters', {}),
                    geometry_attempts=base.get('geometry_attempts', {}),
                    failure=None, stop_reason=reason,
                    diagnosis=monitor_report.get('diagnosis') or reason,
                    monitor=monitor_report, returncode=handle.returncode)
            if result is None:
                diagnosis = 'worker result missing'
                try:
                    tail = stderr_path.read_text(encoding='utf-8', errors='replace')[-400:]
                    if tail:
                        diagnosis += ': ' + tail
                except OSError:
                    pass
                return dict(
                    schema_version=1, ok=False, complete=False, status='failed',
                    group_id=group_id, pid=reported_pid, root_pid=handle.pid,
                    actions=[], counters={}, geometry_attempts={},
                    failure='worker_result_missing', stop_reason=None,
                    diagnosis=diagnosis, monitor=monitor_report,
                    returncode=handle.returncode)
            failure = result.get('failure')
            if not result.get('complete') and not failure:
                failure = (result.get('error') or {}).get('code') or 'worker_failed'
            if result.get('complete') and not result.get('ok', True):
                failure = failure or 'worker_failed'
            if result.get('complete') and handle.returncode not in (0, None) and not failure:
                failure = 'worker_failed'
            report = dict(result)
            report.update(
                schema_version=1, group_id=result.get('group_id', group_id),
                pid=reported_pid, root_pid=handle.pid, monitor=monitor_report,
                returncode=handle.returncode,
                failure=failure,
                ok=bool(result.get('complete') and not failure),
                complete=bool(result.get('complete') and not failure),
                status='completed' if result.get('complete') and not failure else 'failed',
                stop_reason=None)
            if not report['ok']:
                report['diagnosis'] = (
                    result.get('diagnosis') or (result.get('error') or {}).get('message')
                    or failure or 'worker failed')
            return report
