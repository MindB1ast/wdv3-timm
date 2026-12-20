"""Supervised CUDA controller with incremental local import."""
import argparse
import asyncio
from contextlib import nullcontext
import json
from pathlib import Path
import time

from audit.remote_cuda_control import ReadOnlySFTP, connect, binding_for, sha
from audit.remote_import import ImportSession
from audit.remote_package import canonical, regular
from audit.remote_rental import GPU, Rental, execution_lock
from audit.remote_ssh import pinned_connection, MAX_RECOVERIES
from Scripts.artifact_store import ArtifactStore
from manager.locking import locked


class Progress:
    def __init__(self, store, directory, confirmation):
        self.store, self.directory, self.confirmation = store, directory, confirmation
        self.session = self.ref = None

    def prepare(self, permit, confirm_sha256):
        if self.confirmation != confirm_sha256:
            raise ValueError("unexpected import approval")
        if self.session is None:
            self.session = ImportSession(self.store, self.directory, permit, confirm_sha256)

    async def __call__(self, sftp, permit, confirm_sha256):
        self.prepare(permit, confirm_sha256)
        if not isinstance(sftp, ReadOnlySFTP):
            sftp = ReadOnlySFTP(sftp)
        try:
            self.ref = await self.session.pull(sftp)
        except BaseException:
            if not self.session.cohort and self.session.pins:
                self.ref = self.session.snapshot()
            raise
        if self.ref and self.session.pins:
            print(json.dumps(dict(remote_snapshot=self.ref, stages=len(self.session.pins),
                                  approval=confirm_sha256)), flush=True)


def _reserve_pull(directory, claim, confirmation):
    for i in range(MAX_RECOVERIES):
        slot = directory / f"{claim}.pull-{i}"
        try:
            with slot.open("xb") as out:
                out.write(canonical(dict(confirmation=confirmation)))
            return
        except FileExistsError:
            continue
    raise ValueError("pull limit")


async def recover(progress, *, rental=None, **options):
    """Read only, while the same supervised rental and approval are still valid."""
    if rental is None:
        rental = Rental(GPU())
    with execution_lock(rental):
        return await _recover(progress, rental=rental, **options)


async def _recover(progress, *, rental, directory, job, key, receipt_file, approval,
                   previous_journal, previous_plan, expires, confirmation, encrypted_key=False):
    receipt = json.loads(regular(receipt_file).read_bytes())
    binding = binding_for(rental, directory, job, receipt, approval, previous_journal, previous_plan, expires)
    claim = sha(canonical([binding[k] for k in ("node", "session", "generation")]))
    claims = rental.path.parent / "cuda-claims"
    saved = json.loads(regular(claims / (claim + ".json")).read_bytes())
    permit = saved["permit"]
    if (not confirmation or saved["confirm_sha256"] != confirmation or sha(canonical(permit)) != confirmation
            or any(permit[k] != value for k, value in binding.items())):
        raise ValueError("unapproved recovery")
    recovery_lock = nullcontext()
    if "batch" in job:
        from .cohort_registry import load, read
        _, header, _ = load(job, read(directory / "plan.json"))
        if str(progress.store.root) != header["store"]:
            raise PermissionError("wrong campaign store")
        recovery_lock = locked(claims / (claim + ".pull.lock"))
    with recovery_lock:
        if "batch" in job:
            _reserve_pull(claims, claim, confirmation)
        async with pinned_connection(receipt, str(regular(key)), encrypted_key) as conn:
            if conn.get_server_host_key().get_fingerprint("sha256") != receipt["fingerprint"]:
                raise ValueError("changed host key")
            if binding_for(rental, directory, job, receipt, approval, previous_journal,
                           previous_plan, expires) != binding:
                raise ValueError("changed recovery binding")
            async with asyncio.timeout(expires - time.time()), conn.start_sftp_client() as sftp:
                await progress(sftp, permit, confirmation)
    result = dict(remote_snapshot=progress.ref, read_only=True)
    if "batch" in job:
        result["complete"] = bool(progress.session and progress.session.repeat)
        result["ready"] = False  # Local parity and campaign acceptance are separate.
    return result


async def run(store_path, *, pull_only=False, **options):
    if ("batch" in options["job"] or
            json.loads(regular(Path(options["directory"]) / "plan.json").read_bytes())["kind"] != "pilot"):
        raise PermissionError("cohort execution and recovery require run_batch")
    store = ArtifactStore(options["job"]["settings"]["dataset_root"], store_path)
    progress = Progress(store, options["directory"], options["confirmation"])
    if pull_only:
        return await recover(progress, **options)
    result = await connect(on_progress=progress, **options)
    if options["confirmation"] and (not progress.ref or
                                    progress.session.pins.keys() != progress.session.expected.keys()):
        raise ValueError("incomplete import")
    return dict(result, remote_snapshot=progress.ref)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("directory", "job", "key", "receipt-file", "store-path"):
        parser.add_argument("--" + arg, required=True, type=Path)
    parser.add_argument("--previous-journal", type=Path)
    parser.add_argument("--previous-plan")
    for arg in ("approval", "expires"):
        parser.add_argument("--" + arg, required=True, type=int if arg == "expires" else str)
    parser.add_argument("--confirmation")
    parser.add_argument("--pull-only", action="store_true")
    parser.add_argument("--encrypted-key", action="store_true")
    args = parser.parse_args()
    args.job = json.loads(regular(args.job).read_bytes())
    print(json.dumps(asyncio.run(run(**vars(args))), indent=2))


if __name__ == "__main__":
    main()
