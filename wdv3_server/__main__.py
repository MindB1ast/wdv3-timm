"""Loopback-only preparation and simulation. Provisioning is a separate command."""
import argparse
import json
from functools import partial
from pathlib import Path

from .app import create_app, unique_fields
from .contract import Plan
from .journal import initialize
from .simulation import accept, execute


def _prepare(config, path, plans, runtime, init):
    from .contract import is_hex, require
    from .manifest import Original
    from .prepare import create_prepare_app
    from .receipts import Challenge, Preparation
    from .runtime import available, private_directory, same_storage

    require(len(plans) == 1 and config["isolated"] is True)
    require(is_hex(config["isolation_sha256"], 64))
    require(set(config) == ({"plans", "grants", "entries", "challenge", "ssh_user", "host_pin", "isolated",
                             "isolation_sha256", "cdn_pins"} | (set() if init else {"token", "journal_id", "mac_key"})))
    spec = Preparation(plans[0], tuple(Original(**e) for e in config["entries"]), Challenge(**config["challenge"]))
    require(spec.challenge == runtime and config["isolation_sha256"] == runtime.isolation_sha256)
    require(config["cdn_pins"] == {e.ref: e.commitment for e in spec.entries if e.cdn_md5 is not None})
    private_directory(path.parent)
    parent = same_storage(path.parent.parent, path.parent)
    evidence = path.parent / "prepare.binding"
    staging = path.parent / f"{spec.plan.sha256}.inputs"
    if init:
        require(not any(path.parent.iterdir()))
        private_directory(staging)
    stage = same_storage(path.parent, staging)
    # Mount IDs are local to the container namespace; device and inode
    # survive the handoff from init-prepare to prepare on the same host.
    binding = [spec.plan.sha256, config["isolation_sha256"], list(parent[:2]), list(stage[:2])]
    if init:
        with evidence.open("x", encoding="ascii") as out:
            json.dump(binding, out)
        print(initialize(path, plans, config["grants"]))
        return None
    require(json.loads(evidence.read_text("ascii")) == binding)
    require(is_hex(config["mac_key"], 64) and config["mac_key"] != config["token"])
    return create_prepare_app(spec=spec, key=bytes.fromhex(config["mac_key"]), runtime=runtime,
                              path=path, token=config["token"], journal_id=config["journal_id"],
                              available=available, grants=config["grants"], cdn_pins=config["cdn_pins"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("init", "simulate", "probe", "init-prepare", "prepare"))
    parser.add_argument("config", type=Path)
    parser.add_argument("journal", type=Path, nargs="?")
    args = parser.parse_args()
    config = json.loads(args.config.read_text("utf-8"), object_pairs_hook=unique_fields)
    if args.action in ("probe", "init-prepare", "prepare"):
        from dataclasses import asdict
        from .runtime import observe_environment, runtime_challenge

        if args.journal is None:
            parser.error("absolute journal path required to identify the mounted volume")
        environment = observe_environment(config["ssh_user"], config["host_pin"], args.journal.parent.parent)
        if args.action == "probe":
            probe = runtime_challenge("0" * 32, environment, "0" * 64)
            print(json.dumps(dict(environment=asdict(environment), code_sha256=probe.code_sha256,
                                  versions_sha256=probe.versions_sha256)))
            return
        runtime = runtime_challenge(config["challenge"]["nonce"], environment, config["isolation_sha256"])
    if args.journal is None:
        parser.error("journal required")
    plans = []
    for item in config["plans"]:
        item["inputs"] = tuple(item["inputs"])
        item["ends"] = tuple(item["ends"])
        plans.append(Plan(**item))
    if args.action in ("prepare", "init-prepare"):
        app = _prepare(config, args.journal, tuple(plans), runtime, args.action == "init-prepare")
        if app is None:
            return
    else:
        probe = None
        if "ssh_user" in config and "host_pin" in config and plans[0].role == "search":
            from .runtime import observe_environment, same_storage

            user, pin = config.pop("ssh_user"), config.pop("host_pin")

            def probe():
                volume = args.journal.parent.parent
                same_storage(volume, args.journal.parent)
                return observe_environment(user, pin, volume)

            probe()
        if set(config) - {"plans", "grants", "token", "journal_id"} or (args.journal.parent / "prepare.binding").exists():
            raise ValueError("invalid simulation configuration")
        if args.action == "init":
            print(initialize(args.journal, tuple(plans), config["grants"]))
            return
        app = create_app(path=args.journal, plans=tuple(plans), grants=config["grants"],
                         journal_id=config["journal_id"], token=config["token"],
                         executor=partial(execute, delay=0.1), acceptance=accept, environment_probe=probe)
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8189, workers=1, access_log=False, proxy_headers=False)


if __name__ == "__main__":
    main()
