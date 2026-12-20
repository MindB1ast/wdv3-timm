"""Separate operator entry point for add-remote-comfy-review."""
import argparse
import asyncio
import hashlib
import json
from pathlib import Path
import sys
import uuid

from manager.locking import locked
from manager.comfy_evidence import local_export

from .comfy_lease import ComfyLease, limits, quote
from .comfy_pair import approve, fingerprint, plan, graph_pins, BRANCH_SHA
from .comfy_queue import HELPER, connect, read, save, seal
from .remote_rental import Blocked, GPU


def show(value):
    print(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), flush=True)


def inputs(config):
    pair = plan(config["directs"], config["size"], config["seed"])
    policy = limits(config)
    policy.update(pair_sha256=fingerprint(pair), helper=hashlib.sha256(HELPER.read_bytes()).hexdigest(),
                  graphs=graph_pins(pair), branch=BRANCH_SHA)
    return pair, policy


def run(lease, pair, policy, target, key, output, manager):
    folder = output / uuid.uuid4().hex
    with locked(lease.root / "executor.lock"):
        initial = lease.binding(policy)
        try:
            with lease.guard(expected=lease._binding(initial)):
                state = lease.binding(policy)
                folder.mkdir(parents=True)
                print("Pair:", folder, flush=True)
                journal = dict(session=state["session"], jobs=[], clean=False, phase="setup")
                save(folder/"state.json", journal)
                asyncio.run(connect(lease, policy, pair, target, key, folder, journal, state, manager))
        finally:
            if (lease.root/"pending"/folder.name).exists():
                show(seal(lease, folder))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for action in ("watch", "cancel", "status"):
        sub.add_parser(action)
    sub.add_parser("seal").add_argument("folder", type=Path)
    sub.add_parser("destroy").add_argument("disposition", choices=("copy-verified", "accept-loss"))
    for action in ("quote", "create", "start", "run"):
        item = sub.add_parser(action)
        item.add_argument("config", type=Path)
        if action != "quote":
            item.add_argument("--manager", type=Path, required=True)
        if action == "quote":
            item.add_argument("offer", type=Path)
        if action == "run":
            item.add_argument("target", type=Path)
            item.add_argument("key", type=Path)
            item.add_argument("output", type=Path)
    args = parser.parse_args(argv)
    action = args.action
    policy = None
    if hasattr(args, "config"):
        config = read(args.config)
        pair, policy = inputs(config)
        show(pair)
        if action == "quote":
            show(dict(quote(config, read(args.offer)), policy=policy))
            return
        policy["direct_export"] = local_export(args.manager, pair)
        if action != "run":
            import asyncssh  # fail before rental if local transport is absent
            approve(pair, input("Confirm both exact texts: SFW "+fingerprint(pair)+"\n"))
    lease = ComfyLease(GPU())
    if action == "watch":
        return lease.watch()
    if action == "status":
        return show(lease.reconcile())
    if action == "cancel":
        lease.finish("cancel")
        return show(lease.reconcile())
    if action == "seal":
        return show(seal(lease, args.folder))
    if action == "run":
        return run(lease, pair, policy, read(args.target), args.key, args.output, args.manager)
    request = lease.terms_for(action, policy, getattr(args, "disposition", None))
    show(request)
    answer = input(f"Confirm licenses, budget and action: comfy-{action} {fingerprint(request)}\n")
    if policy and (policy["direct_export"] != local_export(args.manager, pair)
                   or graph_pins(pair) != policy["graphs"]):
        raise Blocked("Direct or graph changed during approval")
    show(lease.commit(request, answer))


if __name__ == "__main__":
    try:
        main()
    except Blocked as exc:
        sys.exit(str(exc))
    except Exception as exc:
        sys.exit(f"{type(exc).__name__}: check inputs, status and billing; do not retry blindly")
