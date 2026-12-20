"""Lightweight test worker for real monitored low-RAM group processes.

No real weights are loaded: hooks are controlled fixtures. It exercises the
same stage_worker protocol, progress file, result file, claim ownership and
monitor/tree cleanup as production groups.
"""

import errno
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from Scripts import artifact_store, stage_worker
from Scripts.artifact_store import canonical_bytes


def _events(path, name, **data):
    if not path:
        return
    with open(path, 'a', encoding='utf-8') as stream:
        stream.write(json.dumps(dict(event=name, **data), sort_keys=True) + '\n')
        stream.flush()


def _install_disk_failure(request):
    raw = os.environ.get('WDV3_TEST_DISK_FAIL_AFTER')
    if raw is None:
        return
    fail_after = int(raw)
    root = Path(request.get('store_path') or
                Path(request['dataset_root']) / '.wdv3').resolve()
    original = artifact_store.atomic_write
    state = {'writes': 0}

    def wrapper(path, data, **kwargs):
        target = Path(path).resolve()
        try:
            inside = target.is_relative_to(root)
        except ValueError:
            inside = False
        if inside:
            state['writes'] += 1
            if state['writes'] > fail_after:
                raise OSError(errno.ENOSPC, 'simulated disk full')
        return original(path, data, **kwargs)

    artifact_store.atomic_write = wrapper


def _hooks(request, log_path):
    state = {'calls': 0, 'grandchild': None}
    sleep_mode = os.environ.get('WDV3_TEST_SLEEP_MODE', '')
    sleep_seconds = float(os.environ.get('WDV3_TEST_SLEEP_SECONDS', '0'))
    spawn_grandchild = os.environ.get('WDV3_TEST_GRANDCHILD') == '1'
    loader = (request.get('group') or {}).get('loader')

    def before(kind):
        state['calls'] += 1
        _events(log_path, 'hook', pid=os.getpid(), kind=kind, loader=loader,
                index=state['calls'])
        if spawn_grandchild and state['grandchild'] is None:
            child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'])
            state['grandchild'] = child
            _events(log_path, 'grandchild', pid=os.getpid(), child_pid=child.pid)
        do_sleep = (sleep_mode == 'all' or
                    (sleep_mode == 'first' and state['calls'] == 1) or
                    (sleep_mode == 'second' and state['calls'] == 2))
        if do_sleep and sleep_seconds > 0:
            time.sleep(sleep_seconds)

    def wd(images):
        before('wd')
        rows = []
        for image in images:
            value = int(hashlib.sha256(image.tobytes()).hexdigest()[:6], 16)
            rows.append({'general': {'bow': round(.5 + (value % 20) / 100, 4),
                                     'ribbon': round(.2 + (value % 15) / 100, 4)},
                         'character': {}, 'ratings': {'safe': .9}})
        return rows

    def yolo(image, source):
        before('yolo')
        width, height = image.size
        return {'regions': [{'bbox': [1, 1, width - 1, height - 1],
                             'class_id': 0, 'confidence': .9}]}

    def sam(image, source):
        before('sam')
        width, height = image.size
        return {'regions': [{'bbox': [2, 2, width - 2, height - 2],
                             'segmentation_score': .9}]}

    return {'wd': wd, 'yolo': yolo, 'sam': sam,
            'interrupt': lambda: None}, state


def main():
    if len(sys.argv) != 2:
        raise SystemExit('Usage: python -m audit.low_ram_process_worker request.json')
    request_path = Path(sys.argv[1])
    request = json.loads(request_path.read_text(encoding='utf-8'))
    log_path = os.environ.get('WDV3_TEST_EVENT_LOG')
    _install_disk_failure(request)
    load_pause = float(os.environ.get('WDV3_TEST_LOAD_PAUSE', '0'))
    if load_pause > 0:
        from Scripts.workflow_api import runtime_module
        calculator = runtime_module().PersistentCalculator
        original_emit = calculator._emit_phase

        def paused_emit(self, phase, model=None):
            original_emit(self, phase, model)
            if phase == 'load':
                time.sleep(load_pause)

        calculator._emit_phase = paused_emit
    hooks, _ = _hooks(request, log_path)
    group = request.get('group') or {}
    _events(log_path, 'start', pid=os.getpid(), group_id=group.get('group_id'),
            loader=group.get('loader'), keys=len(group.get('keys') or []))
    report = stage_worker.run_request(request, hooks=hooks)
    _events(log_path, 'end', pid=os.getpid(), group_id=group.get('group_id'),
            complete=bool(report.get('complete')), failure=report.get('failure'))
    sys.stdout.write(canonical_bytes(report).decode('utf-8') + '\n')
    sys.stdout.flush()
    if report.get('complete') and report.get('ok', True) and not report.get('failure'):
        return 0
    return 3 if report.get('failure') == 'disk_full' else 2


if __name__ == '__main__':
    raise SystemExit(main())
