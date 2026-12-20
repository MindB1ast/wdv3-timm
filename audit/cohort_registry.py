"""Local, single-writer campaign register. Import is not acceptance."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path

from manager.locking import locked
from Scripts.artifact_store import ArtifactStore, canonical_bytes, check_id, atomic_write
from Scripts.remote_snapshot import snapshot, require
from . import remote_package as pkg


def digest(value):
    return sha256(pkg.canonical(value)).hexdigest()


def read(path):
    return json.loads(pkg.regular(path).read_bytes())


def append(path, value):
    with path.open("xb") as stream:
        stream.write(pkg.canonical(value))
        stream.flush()
        os.fsync(stream.fileno())


def root(job):
    return Path(job["catalog"]) / ("campaign-" + digest(job["split"]))


def anchored(job, plan, store):
    return dict(schema="registry-v1", campaign=pkg.campaign(plan), split=plan["split_sha256"],
                search=plan["snapshot_sha256"], store=str(store.root),
                marker=digest(read(store.root / "store.json")),
                code=digest({k: v for k, v in plan["files"].items() if k.startswith("code/")}),
                total=plan["batch"]["total"], width=plan["batch"]["width"])


def init(job, directory, pin, store_path):
    pkg.verify_before_delivery(directory, pin, job)
    plan = read(directory / "plan.json")
    require(plan["batch"]["index"] == 0, "start at zero")
    store = ArtifactStore(job["settings"]["dataset_root"], store_path)
    header = anchored(job, plan, store)
    path = root(job)
    path.mkdir(mode=0o700, exist_ok=False)
    append(path / "seal", header)
    return header["campaign"]


def load(job, plan):
    path = root(job)
    header = read(path / "seal")
    store_path = Path(header["store"])
    pkg.regular(store_path / "index.sqlite3")
    store = ArtifactStore(job["settings"]["dataset_root"], store_path)
    require(anchored(job, plan, store) == header, "different campaign")
    return path, header, store


def position(path, index, head):
    """Each immutable reservation owns the slot until a pinned pre-CUDA failure."""
    prefix = f"position-{index:05}-"
    records = sorted(path.glob(prefix + "*"))
    last = None
    for serial, record in enumerate(records):
        require(record.name == prefix + f"{serial:05}", "reservation gap")
        claim = read(record)
        require(claim["previous"] == head and claim["index"] == index, "wrong position")
        if last is not None:
            require(claim["attempt"] > last["attempt"] and claim["retry_of"] == digest(last),
                    "invalid retry order")
        last = claim
        release = path / ("resolved-" + check_id(claim["plan"]))
        if not release.exists():
            require(serial == len(records)-1, "unresolved attempt")
            return claim, None
        proof = read(release)
        report = read(Path(proof["summary"]))
        require(digest(report) == proof["summary_sha256"], "changed failure receipt")
        check_failure(claim, report)
    return last, path / (prefix + f"{len(records):05}")


def check_failure(claim, report):
    require(report.get("success") is False and report.get("cuda_requested") is False
            and report.get("stopped") is True and report.get("billing_verified") is True
            and report.get("plan_sha256") == claim["plan"]
            and report.get("registry_sha256") == digest(claim)
            and report.get("rental_binding") == claim["binding"], "unresolved outcome")


def resolve(job, directory, pin, summary_path, summary_sha256):
    """Operator-only, after confirmed Stop; never infer failure from a timeout."""
    pkg.verify_before_delivery(directory, pin, job)
    plan = read(directory / "plan.json")
    path, header, store = load(job, plan)
    with locked(path / "lock"):
        entries, head = chain(path, header, store)
        index = plan["batch"]["index"]
        require(len(entries) == index, "not next")
        claim, free = position(path, index, head)
        require(free is None and claim["plan"] == pin, "not active")
        report = read(summary_path)
        require(digest(report) == summary_sha256, "wrong failure receipt")
        check_failure(claim, report)
        append(path / ("resolved-" + check_id(pin)),
               dict(summary=str(summary_path.absolute()), summary_sha256=summary_sha256))
        return digest(claim)


def chain(path, header, store):
    """Revalidate all previous evidence and stop receipts, including on restart."""
    head = digest(header)
    entries = []
    archive = store.root / "local-verification"
    prefix = header["campaign"] + "-"
    for i, file in enumerate(sorted(path.glob("accepted-*"))):
        require(file.name == f"accepted-{i:05}", "campaign gap")
        entry = read(file)
        require(read(archive / (prefix + str(i))) == digest(entry), "changed registry head")
        item = entry["portion"]
        summary = read(Path(entry["summary"]))
        proof = read(store.root / "local-verification" / check_id(item["ref"]))
        require(proof == attestation(header, entry), "missing local proof")
        previous, free = position(path, i, head)
        require(free is None and previous["plan"] == item["plan_sha256"]
                and digest(previous) == summary["registry_sha256"],
                "changed delivery")
        require(digest(read(Path(item["directory"]) / "plan.json")) == item["plan_sha256"],
                "prior plan changed")
        require(head == entry["previous"] and digest(summary) == entry["summary_sha256"]
                and summary["success"] is True and summary["stopped"] is True
                and summary["billing_verified"] is True and summary["remote_snapshot"] == item["ref"]
                and summary["approval"] == item["approval"] and summary["plan_sha256"] == item["plan_sha256"]
                and item["store"] == header["store"], "changed acceptance")
        data = snapshot(store, item["ref"], verify=True)
        require(data["batch"]["index"] == i and data["campaign"] == header["campaign"]
                and data["search"] == header["search"] and data["package"] == item["plan_sha256"]
                and data["approval"] == item["approval"] and data["repeat"] == entry["verified"]
                and data["repeat"] == summary["repeat"] and data["journal"] == summary["journal_sha256"]
                and data["journal"] == sha256(pkg.regular(store.root / "quarantine" /
                    item["approval"] / "cuda.jsonl").read_bytes()).hexdigest(), "changed batch")
        require(not entries or entry["versions"] == entries[0]["versions"], "changed versions")
        entries.append(entry)
        head = digest(entry)
    require(len(list(archive.glob(prefix + "*"))) == len(entries), "truncated registry")
    return entries, head


def attestation(header, entry):
    return dict(acceptance=digest(entry), split=header["split"], campaign=header["campaign"],
                total=header["total"], width=header["width"], versions=entry["versions"],
                verified=entry["verified"], ref=entry["portion"]["ref"])


def delivery(job, plan, pin, binding, *, reserve=False):
    path, header, store = load(job, plan)
    with locked(path / "lock"):
        entries, head = chain(path, header, store)
        batch = plan["batch"]
        require(len(entries) == batch["index"], "out of order or already accepted")
        require(check_id(pin) == digest(plan), "wrong plan pin")
        current, free = position(path, batch["index"], head)
        if reserve:
            require(free is not None, "position already reserved")
            require(not any(path.glob("delivery-*")), "legacy reservations require review")
            if current is not None:
                old = current["binding"]
                require(batch["attempt"] > current["attempt"] and binding["session"] != old["session"]
                        and (binding["instance_id"] != old["instance_id"]
                             or binding["generation"] > old["generation"]), "new attempt and rental required")
            if entries:
                from .cohort_search_replay import version
                previous = entries[-1]
                require(version(Path(previous["portion"]["directory"])) == previous["versions"][1],
                        "changed local replay versions")
            current = dict(previous=head, plan=pin, binding=binding, index=batch["index"],
                           attempt=batch["attempt"], retry_of=digest(current) if current else None)
            append(free, current)
        else:
            require(free is None and current["plan"] == pin and current["binding"] == binding,
                    "unregistered delivery")
        return digest(current)


def accept(job, directory, pin, summary_path, summary_sha256):
    from .cohort_search_replay import version, restore
    pkg.verify_before_delivery(directory, pin, job)
    plan = read(directory / "plan.json")
    path, header, store = load(job, plan)
    with locked(path / "lock"):
        entries, head = chain(path, header, store)
        index = plan["batch"]["index"]
        require(index == len(entries), "not next")
        summary = read(summary_path)
        claim, free = position(path, index, head)
        require(free is None and claim["plan"] == pin, "not the active delivery")
        require(digest(summary) == summary_sha256 and summary["success"] is True
                and summary["billing_verified"] is True and summary["stopped"] is True
                and summary["plan_sha256"] == pin and claim["previous"] == head
                and summary["registry_sha256"] == digest(claim), "unconfirmed batch")
        item = dict(directory=str(directory.absolute()), store=header["store"], plan_sha256=pin,
                    approval=check_id(summary["approval"]), ref=check_id(summary["remote_snapshot"]))
        from .remote_import import bounded, MAX_LOG
        permit = json.loads(bounded(store.root / "quarantine" / item["approval"] /
                                    "cuda.jsonl", MAX_LOG).splitlines()[0])["permit"]
        binding = claim["binding"]
        require(permit["node"] == binding["instance_id"] and permit["session"] == binding["session"]
                and permit["generation"] == binding["generation"] and permit["expires"] <= binding["deadline"],
                "different rental generation")
        _, producer, env, session = restore(job, item, directory, plan)
        versions = [env, version(directory)]
        require(not entries or entries[0]["versions"] == versions, "changed versions")
        verified = session.verify_repeat(item["ref"])
        require(verified == summary["repeat"] and summary["journal_sha256"] == producer["journal"]
                and len(producer["stages"]) == summary["stages"], "wrong local repeat")
        entry = dict(portion=item, previous=head, summary=str(summary_path.absolute()),
                     summary_sha256=summary_sha256, versions=versions, verified=verified)
        pkg.verify_before_delivery(directory, pin, job)
        proofs = store.root / "local-verification"
        proofs.mkdir(exist_ok=True, mode=0o700)
        proof = proofs / item["ref"]
        if not proof.exists():
            append(proof, attestation(header, entry))
        require(read(proof) == attestation(header, entry), "changed verification")
        append(path / f"accepted-{index:05}", entry)
        append(proofs / (header["campaign"] + "-" + str(index)), digest(entry))
        return digest(entry)


def complete(base, plan, portions, expected):
    path, header, store = load(base, plan)
    with locked(path / "lock"):
        entries, head = chain(path, header, store)
        count = (header["total"] + header["width"] - 1) // header["width"]
        require(head == expected and len(entries) == count
                and [e["portion"] for e in entries] == portions, "not the complete campaign")
        return store, entries


def publish(store, plan, entries):
    body = dict(schema="verified-search-v1", campaign=pkg.campaign(plan),
                split=plan["split_sha256"], search=plan["snapshot_sha256"],
                total=plan["batch"]["total"], width=plan["batch"]["width"],
                portions=[dict(ref=e["portion"]["ref"], verified=e["verified"],
                               acceptance=digest(e)) for e in entries])
    raw = canonical_bytes(body)
    ref = store.put_blob(raw)
    atomic_write(store.root / "import-receipts" / ref, raw)
    snapshot(store, ref, verify=True)
    return ref


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("init", "accept", "resolve"))
    parser.add_argument("job", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("pin")
    parser.add_argument("path", type=Path)
    parser.add_argument("--summary-sha256")
    args = parser.parse_args()
    options = read(args.job), args.directory, args.pin, args.path
    if args.action == "init":
        print(init(*options))
    else:
        action = accept if args.action == "accept" else resolve
        print(action(*options, args.summary_sha256))
