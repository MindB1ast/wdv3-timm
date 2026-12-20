"""Local controller for a delivered, still supervised CUDA job."""

import argparse
import asyncio
from contextlib import asynccontextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import time

from .remote_package import canonical, regular, verify_before_delivery, campaign, operation
from .remote_rental import GPU, Rental, digest, execution_lock, STOP_MARGIN
from .remote_ssh import (CODE_GUARD, PROBE, PROBE_SCRIPT, COHORT_SANDBOX, check_runtime, cohort_terms, command, interpreter,
                         pinned_connection, probe_input, query)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def previous_digest(path, previous_plan):
    raw = regular(path).read_bytes()
    events = [json.loads(line) for line in raw.splitlines() if line.strip()]
    if (not re.fullmatch("[0-9a-f]{64}", previous_plan) or not events
            or any(row.get("plan_digest") != previous_plan for row in events)
            or events[0]["event"] != "warmup_started"
            or events[-1]["event"] != "warmup_interrupted"
            or any(row["event"] == "warmup_completed" for row in events)):
        raise ValueError("not the interrupted warmup journal")
    return sha(raw)


def binding_for(rental, directory, job, receipt, approval, previous_journal, previous_plan, expires):
    terms = {k: v for k, v in receipt.items() if k not in ("sent", "approval_sha256")}
    if (receipt["approval_sha256"] != approval or digest(terms) != approval
            or receipt["phase"] not in ("pilot", "cohort") or not isinstance(receipt["sent"], list)
            or receipt["root"] != "wdv3-" + receipt["plan_sha256"]
            or not re.fullmatch("[a-f0-9]{64}", receipt["plan_sha256"])):
        raise ValueError("unapproved SSH receipt")
    interpreter(receipt)  # Also checked for read-only recovery, bound by transfer_sha256.
    pin = receipt["plan_sha256"]
    verify_before_delivery(directory, pin, job)
    plan = json.loads(regular(directory / "plan.json").read_bytes())
    runtime = receipt["runtime"]
    check_runtime(plan, runtime, directory / "code/audit/remote_package_linux.lock")
    if receipt["phase"] != plan["kind"] or sha(canonical(plan)) != pin:
        raise ValueError("wrong delivery phase")
    if plan["kind"] == "cohort":
        if (previous_journal is not None or previous_plan is not None
                or receipt.get("installation", {}).get("reused") is not True
                or any(canonical(receipt.get(k)) != canonical(v) for k,v in cohort_terms(plan).items())):
            raise ValueError("invalid cohort receipt or pilot lineage")
        lineage = dict(campaign_sha256=campaign(plan))
    else:
        if previous_journal is None or previous_plan is None:
            raise ValueError("missing interrupted warmup journal")
        lineage = dict(previous_journal_sha256=previous_digest(previous_journal, previous_plan))
    target = rental.destination(receipt["host"], receipt["port"], receipt["user"])
    fields = ("instance_id", "session", "generation", "deadline")
    if (target != {k: receipt[k] for k in fields}
            or type(expires) is not int or not time.time() < expires <= target["deadline"]):
        raise ValueError("rental or deadline changed")
    if plan["kind"] == "cohort":
        from .cohort_registry import delivery
        if receipt.get("registry_sha256") != delivery(job, plan, pin, target):
            raise ValueError("unregistered campaign")
        with rental.locked() as state:
            quote = state["quote"]
            budget = quote["plan"]
            needed = receipt["capacity"]
            if (any(state[k] != target[k] for k in ("generation", "session", "deadline"))
                    or state["id"] != target["instance_id"] or quote["within_budget"] is not True
                    or quote["total_kop"] > budget["budget_kop"]
                    or needed["payload"] > budget["upload_bytes"] or needed["download"] > budget["download_bytes"]
                    or needed["disk"] > min(budget["disk_bytes"], receipt["free_bytes"])
                    or expires > state["deadline"] - budget["stop_s"] - STOP_MARGIN - budget["export_s"]
                    or expires > time.time() + budget["work_s"]):
                raise ValueError("cohort budget or stop reserve")
    runtime_fields = ("python", "cuda", "versions", "gpu", "ram_mib", "vram_mib")
    return dict(node=target["instance_id"], session=target["session"], generation=target["generation"],
                package_sha256=pin, transfer_sha256=approval, **lineage,
                runtime_sha256=sha(canonical({k: runtime[k] for k in runtime_fields})), expires=expires)


async def _journal(sftp, root):
    limit = 2 << 20
    if not stat.S_ISDIR((await sftp.lstat(root)).permissions):
        raise ValueError("linked job root")
    path = root + "/cuda.jsonl"
    try:
        attrs = await sftp.lstat(path)
    except Exception as exc:
        if isinstance(exc, FileNotFoundError) or getattr(exc, "code", None) == 2:  # SSH_FX_NO_SUCH_FILE
            return b""
        raise
    if not stat.S_ISREG(attrs.permissions) or attrs.size > limit:
        raise ValueError("unsafe journal")
    async with sftp.open(path, "rb") as stream:
        raw = await stream.read(limit + 1)
    if len(raw) > limit:
        raise ValueError("oversized journal")
    return raw


class ReadOnlySFTP:
    """Only the operations used by ImportSession.pull, each independently timed."""

    def __init__(self, client, timeout=30):
        self._client, self._timeout = client, timeout

    async def lstat(self, path):
        return await asyncio.wait_for(self._client.lstat(path), self._timeout)

    @asynccontextmanager
    async def open(self, path, mode):
        if mode != "rb":
            raise ValueError("read-only SFTP")
        context = self._client.open(path, mode)
        stream = await asyncio.wait_for(context.__aenter__(), self._timeout)
        try:
            yield ReadOnlySFTP(stream, self._timeout)
        finally:
            await asyncio.wait_for(context.__aexit__(None, None, None), self._timeout)

    async def read(self, size):
        return await asyncio.wait_for(self._client.read(size), self._timeout)


async def _with_progress(conn, worker, payload, permit, pin, callback, *, interval=0.75, timeout=30):
    root = "wdv3-" + permit["package_sha256"]

    def available():
        remaining = permit["expires"] - time.time()
        if remaining <= 0:
            raise TimeoutError("CUDA deadline expired")
        return remaining

    async with conn.start_sftp_client() as client:
        sftp = ReadOnlySFTP(client, timeout)
        prefix = b""

        async def pull(final=False):
            nonlocal prefix
            raw = await asyncio.wait_for(_journal(sftp, root), available())
            if not raw.startswith(prefix):
                raise ValueError("journal rewritten")
            complete = raw[:raw.rfind(b"\n") + 1]
            if not complete:
                if final:
                    raise ValueError("missing CUDA journal")
                return False
            records = [json.loads(line) for line in complete.splitlines()]
            head = records[0]
            if head.get("event") != "consumed" or head.get("digest") != pin or head.get("permit") != permit:
                raise ValueError("wrong CUDA journal")
            fresh = records[prefix.count(b"\n"):]
            prefix = complete
            if final or any(row["event"] == "published" for row in fresh):
                await asyncio.wait_for(callback(sftp, json.loads(canonical(permit)), pin), available())
            return raw == complete and records[-1]["event"] == "complete"

        task = asyncio.create_task(conn.run(worker, input=payload, check=True, timeout=available()))
        try:
            from .remote_ssh import MAX_POLLS
            polls = 0
            while not task.done():
                if "campaign_sha256" in permit and polls >= MAX_POLLS:
                    await asyncio.wait({task}, timeout=available())
                    continue
                await asyncio.wait({task}, timeout=min(interval, available()))
                if not task.done():
                    polls += 1
                    await pull()
            try:
                result = task.result()
            except Exception as failure:
                try:
                    await pull(final=True)
                except Exception as error:
                    raise failure from error
                raise
            if not await pull(final=True):
                raise ValueError("unfinished CUDA journal")
            return result
        finally:
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)


def worker_script(root):
    # Reserve the original SSH stdout before any bundle import. Even native
    # writes and late flushes at interpreter shutdown go to stderr.
    return CODE_GUARD + f"""
import os, sys
protocol = os.fdopen(os.dup(1), 'w', encoding='utf-8')
os.dup2(2, 1)
use_verified_code({root!r})
from audit.remote_cuda import main
main(protocol)
"""


async def control(conn, *, rental, directory, job, receipt_file, approval, previous_journal,
                  previous_plan, expires, confirmation=None, on_progress=None):
    def verified():
        receipt = json.loads(regular(receipt_file).read_bytes())
        binding = binding_for(rental, directory, job, receipt, approval, previous_journal,
                              previous_plan, expires)
        if conn.get_server_host_key().get_fingerprint("sha256") != receipt["fingerprint"]:
            raise ValueError("host key changed")
        return receipt, binding

    receipt, binding = verified()
    python = interpreter(receipt)
    raw = regular(directory / "plan.json").read_bytes()
    if sha(raw) != receipt["plan_sha256"]:
        raise ValueError("local plan changed")
    plan = json.loads(raw)
    probe = probe_input(receipt["root"], plan["files"])
    sandbox = COHORT_SANDBOX if plan["kind"] == "cohort" else ""
    if await query(conn, command(sandbox + PROBE_SCRIPT, python), probe) != receipt["runtime"]:
        raise ValueError("SSH runtime changed")
    worker = command(sandbox + worker_script(receipt["root"]), python)
    preview = await query(conn, worker, dict(binding=binding, confirmation=None))
    permit = preview["permit"]
    pin = sha(canonical(permit))
    environment = permit["environment"]
    transformers = environment.get("transformers", False)
    if transformers is not None and not (isinstance(transformers, str)
                                         and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.+_-]{0,127}", transformers)):
        raise ValueError("invalid transformers version")
    actual = dict(python=".".join(environment["python"].split(".")[:2]),
                  versions=environment["packages"], cuda=environment["cuda"], gpu=environment["gpu"],
                  ram_mib=environment["ram_mib"], vram_mib=environment["vram_mib"])
    if (pin != preview["confirm_sha256"] or any(permit[k] != v for k, v in binding.items())
            or permit["operation"] != operation(plan) or permit["device"] != "cuda"
            or sha(canonical(actual)) != binding["runtime_sha256"]
            or canonical(permit["limits"]) != canonical(plan["limits"])
            or regular(directory / "plan.json").read_bytes() != raw
            or type(permit["initial_keys"]) is not dict
            or len(permit["initial_keys"]) != 3 * len(plan["frames"])
            or len(set(permit["initial_keys"].values())) != 3):
        raise ValueError("invalid CUDA preview")
    if confirmation is None:
        return preview
    if confirmation != pin or verified() != (receipt, binding):
        raise ValueError("CUDA approval changed")
    if plan["kind"] == "cohort":
        if not callable(getattr(on_progress, "prepare", None)):
            raise ValueError("use remote_import_cli for cohort execution")
        # Reconstruct the exact keys from local pixels and producer versions before claim.
        on_progress.prepare(json.loads(canonical(permit)), pin)
        if verified() != (receipt, binding):
            raise ValueError("changed batch during preflight")
    # One local claim per supervised generation, committed before sending a command.
    state = rental.path.parent / "cuda-claims"
    state.mkdir(exist_ok=True, mode=0o700)
    claim = sha(canonical([binding[k] for k in ("node", "session", "generation")]))
    with (state / (claim + ".json")).open("xb") as out:
        out.write(canonical(preview))
        out.flush()
        os.fsync(out.fileno())
    remaining = expires - time.time()
    if remaining <= 0:
        raise ValueError("deadline expired")
    payload = json.dumps(dict(binding=binding, confirmation=pin))
    if on_progress is None:
        result = await conn.run(worker, input=payload, check=True, timeout=remaining)
    else:
        async with asyncio.timeout(remaining):
            result = await _with_progress(conn, worker, payload, permit, pin, on_progress)
    if json.loads(result.stdout) != {"complete": True}:
        raise ValueError("incomplete CUDA run")
    return dict(complete=True, approval=pin)


async def connect(key, *, on_progress=None, encrypted_key=False, **kwargs):
    receipt = json.loads(regular(kwargs["receipt_file"]).read_bytes())
    if digest({k: v for k, v in receipt.items() if k not in ("sent", "approval_sha256")}) != kwargs["approval"]:
        raise ValueError("receipt changed")

    rental = Rental(GPU())
    with execution_lock(rental):
        binding_for(rental, kwargs["directory"], kwargs["job"], receipt, kwargs["approval"],
                    kwargs["previous_journal"], kwargs["previous_plan"], kwargs["expires"])
        async with pinned_connection(receipt, str(regular(key)), encrypted_key) as conn:
            return await control(conn, rental=rental, on_progress=on_progress, **kwargs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("directory", "job", "key", "receipt-file"):
        parser.add_argument("--" + arg, required=True, type=Path)
    parser.add_argument("--previous-journal", type=Path)
    parser.add_argument("--previous-plan")
    parser.add_argument("--approval", required=True)
    parser.add_argument("--expires", required=True, type=int)
    parser.add_argument("--confirmation")
    parser.add_argument("--encrypted-key", action="store_true")
    args = parser.parse_args()
    args.job = json.loads(regular(args.job).read_bytes())
    print(json.dumps(asyncio.run(connect(**vars(args))), indent=2))


if __name__ == "__main__":
    main()
