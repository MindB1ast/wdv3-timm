"""Operator-side search batches. No provider, SSH or warmup entry point."""
import argparse
import json
from pathlib import Path
import sys

from .remote_package import (LIMITS, batch_range, build_package, campaign, canonical, operation,
                             regular, verify_before_delivery, COHORT_OPERATION)


def jobs(base, *, total, width, limits, attempt=1):
    """Partition a pinned search. The builder checks total against the entire live split."""
    if "batch" in base or "limits" in base:
        raise ValueError("expected an unsliced local search job")
    batch = dict(total=total, width=width, attempt=attempt, index=0)
    batch_range(batch)
    for index in range((total + width - 1) // width):
        yield dict(base, batch=dict(batch, index=index), limits=limits.copy())


def replay(directory, store_path, job, pin, approval, ref):
    """Require independent local pins. Never accept a latest pointer or the worker DB."""
    from .remote_import import ImportSession, bounded, MAX_LOG
    from Scripts.artifact_store import ArtifactStore, check_id

    check_id(approval)
    check_id(ref)
    verify_before_delivery(directory, pin, job)
    plan = json.loads(regular(directory/"plan.json").read_bytes())
    if operation(plan) != COHORT_OPERATION:
        raise ValueError("not a cohort batch")
    log = bounded(store_path/"quarantine"/approval/"cuda.jsonl", MAX_LOG)
    permit = json.loads(log.splitlines()[0])["permit"]
    regular(store_path/"index.sqlite3")
    store = ArtifactStore(job["settings"]["dataset_root"], store_path)
    session = ImportSession(store, directory, permit, approval)
    session.restore(ref)
    repeat = session.verify_repeat(ref)
    return dict(plan_sha256=pin, remote_snapshot=ref, campaign_sha256=campaign(plan),
                batch=plan["batch"], stages=len(session.pins), **repeat)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    build = commands.add_parser("build")
    build.add_argument("base", type=Path)
    for field in ("total", "width", "index"):
        build.add_argument("--"+field, type=int, required=True)
    build.add_argument("--attempt", type=int, default=1)
    build.add_argument("--limits", type=Path)
    verify = commands.add_parser("replay")
    verify.add_argument("--store-path", type=Path, required=True)
    for field in ("pin", "approval", "ref"):
        verify.add_argument("--"+field, required=True)
    for command in (build, verify):
        command.add_argument("directory", type=Path)
        command.add_argument("--job", type=Path, required=True)
    args = parser.parse_args()

    def offline(event, _):
        if event.startswith("socket.") and event != "socket.gethostname":
            raise RuntimeError("offline only")

    sys.addaudithook(offline)
    if args.action == "build":
        base = json.loads(regular(args.base).read_bytes())
        limits = json.loads(regular(args.limits).read_bytes()) if args.limits else LIMITS
        batch_range(dict(total=args.total, width=args.width, index=args.index, attempt=args.attempt))
        job = next(j for j in jobs(base, total=args.total, width=args.width, limits=limits,
                                    attempt=args.attempt) if j["batch"]["index"] == args.index)
        # A local job contains private paths; it may never be placed in the delivery tree.
        if args.job.resolve().is_relative_to(args.directory.resolve()) or args.job.exists():
            raise ValueError("choose a new local job path outside the bundle")
        result = build_package(args.directory, cohort=job)
        with args.job.open("xb") as stream:
            stream.write(canonical(job))
        plan = json.loads(regular(args.directory/"plan.json").read_bytes())
        result.update(batch=plan["batch"], frames=len(plan["frames"]), campaign_sha256=campaign(plan))
    else:
        job = json.loads(regular(args.job).read_bytes())
        result = replay(args.directory, args.store_path, job, args.pin, args.approval, args.ref)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
