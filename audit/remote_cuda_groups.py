"""Sequential, single-model groups through the stock stage publisher."""

import time

from audit.remote_cuda import Blocked, check_action, record, require
from Scripts.workflow_api import runtime_module


def memory_mib():
    import psutil
    import torch

    process = psutil.Process()
    rss = sum(p.memory_info().rss for p in [process, *process.children(recursive=True)])
    free, total = torch.cuda.mem_get_info()
    return rss / 2**20, max(total - free, torch.cuda.max_memory_reserved()) / 2**20


def cuda_device(value):
    require(str(value) in ("cuda", "cuda:0"), "cpu_substitution")


class Meter:
    """A forward pre-hook debits the next authorized operation before execution."""

    def __init__(self, loader, check, totals):
        self.loader, self.check, self.totals = loader, check, totals
        self.pending = []
        self.counts = dict(wd_load=0, wd_inference=0, yolo_load=0, yolo_warmup=0,
                           yolo_inference=0, sam_inference=0)

    def begin(self, first):
        require(not self.pending, "missing_pass")
        if first:
            self.pending.append(self.loader + "_load")
            if self.loader == "yolo":
                self.pending.append("yolo_warmup")
        self.pending.append(self.loader + "_inference")

    def debit(self, operation):
        require(self.pending and self.pending[0] == operation, "unexpected_pass")
        self.check()
        self.pending.pop(0)
        self.counts[operation] += 1
        self.totals[operation] = self.totals.get(operation, 0) + 1

    def finish(self):
        require(not self.pending, "missing_pass")


class Guard:
    def __init__(self, permit, stream, store):
        self.permit, self.stream, self.store = permit, stream, store
        self.limits = permit["limits"]
        self.started = time.monotonic()
        self.compute = 0
        self.active = None
        self.spent = set()
        self.crops = self.loads = self.warmups = 0
        self.actual = {}

    def check(self):
        now = time.monotonic()
        elapsed = self.compute + (0 if self.active is None else now - self.active)
        require(time.time() < self.permit["expires"]
                and now - self.started < self.limits["max_wall_seconds"], "deadline")
        require(elapsed < self.limits["max_compute_seconds"], "compute_limit")
        ram, vram = memory_mib()
        require(ram < self.limits["ram_mib"], "ram_limit")
        require(vram < self.limits["vram_mib"], "vram_limit")

    def reserve(self, request):
        group, actions = request["group"], request["actions"]
        keys = [a["computation_key"] for a in actions]
        require(keys and keys == group["keys"] and len(set(keys)) == len(keys)
                and self.spent.isdisjoint(keys), "repeated_or_invalid_keys")
        initial = self.permit["initial_keys"]
        for action in actions:
            require(action["status"] == "missing" and not action.get("force")
                    and check_action(action, self.permit["environment"]) == group["loader"]
                    and action["model_key"] == group["model_key"], "group_identity")
            if action["stage"] == "wd_crop":
                require(action["dispatch"]["geometry_key"] in self.spent
                        and action["model_key"] in initial.values(), "unknown_crop")
            else:
                require(initial.get(action["computation_key"]) == action["model_key"],
                        "unauthorized_key")
        loads = self.loads + 1
        warmups = self.warmups + int(group["loader"] == "yolo")
        calls = loads + warmups + len(self.spent) + len(keys)
        crops = self.crops + sum(a["stage"] == "wd_crop" for a in actions)
        require(loads <= self.limits["max_model_loads"], "load_limit")
        require(calls <= self.limits["max_model_calls"], "call_limit")
        require(crops <= self.limits["max_crops"], "crop_limit")
        self.check()
        record(self.stream, event="reserved", keys=keys, calls=calls, loads=loads,
               warmups=warmups, crops=crops)
        self.spent.update(keys)
        self.loads, self.crops, self.warmups = loads, crops, warmups

    def __call__(self, request):
        from audit.remote_cuda_models import Model

        self.reserve(request)
        self.active = time.monotonic()
        try:
            self.check()
            meter = Meter(request["group"]["loader"], self.check, self.actual)
            with Model(request["actions"][0]["model"], self.check, meter) as model:
                return self.execute(request, model, meter)
        finally:
            self.compute += time.monotonic() - self.active
            self.active = None

    def execute(self, request, model, meter):
        # A stock group treats most failures as recoverable. Submit one action
        # at a time with the same lazy model, stopping before the next claim.
        rows, attempts = [], {}
        loader = request["group"]["loader"]

        def metered(*args):
            output = model(*args)
            meter.finish()  # before the persistent calculator can publish
            return output

        for action in request["actions"]:
            self.check()
            meter.begin(first=not rows)
            key = action["computation_key"]
            single = dict(request, actions=[action], group=dict(request["group"], keys=[key]))
            report = runtime_module().run_group_request(
                single, store=self.store, hooks={loader: metered, "interrupt": self.check})
            if not report["complete"]:
                row = report["actions"][0]
                reason = row["reason"]
                if reason in ("OutOfMemoryError", "MemoryError") or "out of memory" in row.get("detail", "").lower():
                    raise Blocked("oom")
                if reason == "Blocked":
                    raise Blocked(row["detail"])
                raise Blocked("stage_failed:" + reason)
            row = report["actions"][0]
            require(row["status"] == "computed" and row["computation_key"] == key,
                    "unexpected_stage")
            counters = report["counters"]
            require(counters.get(loader + "_inference") == 1
                    and all(type(value) is int and value == (name == loader + "_inference")
                            for name, value in counters.items()), "unexpected_counters")
            record(self.stream, event="published", key=key, artifact_id=row["artifact_id"],
                   actual=self.actual)
            rows.append(row)
            for name, count in report["geometry_attempts"].items():
                attempts[name] = attempts.get(name, 0) + count
        self.check()
        return dict(report, actions=rows, counters=meter.counts, geometry_attempts=attempts)
