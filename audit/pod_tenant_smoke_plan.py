"""Offline R3 forecast only. No timing, transition, close or runtime readiness proof."""
from dataclasses import asdict, dataclass
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time

from manager.optimizer_contract import validate_profile
from manager.pod_client import Session, canonical
from Scripts import optimizer_executor
from wdv3_server import cuda_service, inference, inference_core, manifest, resident_models, standalone
from wdv3_server.archive_stream import V2
from wdv3_server.contract import PROTOCOL, Plan, digest, require
from wdv3_server.cuda_service import _check_profiles
from wdv3_server.inference import Inference
from wdv3_server.inference_core import admission
from wdv3_server.manifest import LIMITS, MIB, RESERVE, Memory, Original, estimate, schedule
from wdv3_server.receipts import Environment
from . import pod_standalone_models as models, pod_tenant_version as version
from . import pod_tenant_attestation as attestation, pod_tenant_delivery as delivery
from . import pod_tenant_journals as journals
from .pod_campaign_fixture import _jpeg
from .pod_deploy_tenant import launch_manifest
from .pod_session import Portion, Series
from .pod_session_limits import exchange, paid_inputs, portion_budget
from .pod_tenant_ssh import _validate
from .remote_package import regular
from .remote_rental import Plan as Quote, STOP_MARGIN


WORKSPACE = Memory(1 << 30, 2 << 30)
ARCHIVE = 8 * MIB
DOWNLOAD = 100_000_000
# Recorded delivery.plan, not a new verification of the check bundle.
R3_WIRE = 3_826_841_217
VOLUME = "/offline"
ROOT = VOLUME + "/synthetic-r3/root"
LOGIC = (inference_core, manifest, cuda_service, inference, optimizer_executor,
         resident_models, standalone)


def _check_checkout(root, pin):
    """Compare loaded source locations with verified R3 bytes, ignoring CRLF only."""
    try:
        raw = regular(root / version.bundle.MANIFEST).read_bytes()
        require(sha256(raw).hexdigest() == pin)
        sources = json.loads(raw)["sources"]
        for module in LOGIC:
            name = module.__name__.replace(".", "/") + ".py"
            local = regular(module.__file__)
            require(local == version.CHECKOUT / name)
            staged = regular(root / "app" / name).read_bytes()
            require(sha256(staged).hexdigest() == sources[name]["sha256"])
            require(local.read_bytes().replace(b"\r\n", b"\n") == staged.replace(b"\r\n", b"\n"))
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise version.CheckoutDrift("R3 smoke logic mismatch") from exc


@dataclass(frozen=True)
class ModelSizes:
    resident: int
    snapshot: int

    def check_limit(self, maximum):
        require(maximum > 0)  # zero disables the byte cap in ResidentModels
        owner = resident_models.ResidentModels(role="tag", max_entries=1, max_bytes=maximum)
        owner._fit({"wd": self.resident})


def _original(width, height):
    with BytesIO() as data:
        _jpeg(data, width, height)
        pin = sha256(data.getbuffer()).hexdigest()
        return Original(pin[:32], pin, data.tell(), "jpg", width, height)


def _profile(inventory):
    ca = inventory["taggers"][models.CA]
    prefix = f"wd/{models.CA}/"
    files = {path.removeprefix(prefix): info for path, info in inventory["files"].items()
             if path.startswith(prefix)}
    require(all(files[name]["sha256"] == pin for name, pin in models.CA_PINS.items()))
    require(ca["weights"] in models.WEIGHTS
            and files[ca["weights"]]["sha256"] == ca["weights_sha256"]
            and files["selected_tags.csv"]["sha256"] == ca["labels_sha256"])
    preprocess = {} if ca["revision"] is None else dict(revision=ca["revision"])
    profile = validate_profile(dict(
        schema_version=1, name="Full", detectors=[],
        tagger=dict(model=models.CA, weights_sha256=ca["weights_sha256"],
                    labels_sha256=ca["labels_sha256"], preprocess=preprocess),
        full=dict(gen_threshold=.15, char_threshold=.75)))
    # R3 optimizer_executor._preflight_wd selects one weights file and these
    # four metadata files. Only standalone._settings copies the revision cache.
    weight = next(name for name in cuda_service._WD_WEIGHTS if name in files)
    require(weight == ca["weights"] and (models.CACHE in files) == (ca["revision"] is not None))
    selected = (weight, "config.json", "selected_tags.csv", "preprocess.json", "tagger-source.json")
    resident = sum(files[name]["bytes"] for name in selected)
    snapshot = sum(files[name]["bytes"] for name in standalone._WD_FILES if name in files)
    require(0 < resident <= snapshot)
    return profile, ModelSizes(resident, snapshot)


def _pair(profile, pin):
    for width, height in ((10000, 5000), (1000, 1000)):
        entry = _original(width, height)
        plan = Plan(PROTOCOL, digest(["offline-session", entry.ref])[:32], 1,
                    "tag", "ordinary", None, (entry.commitment,), schedule((entry,)),
                    digest([profile]), LIMITS, pin, profile["tagger"]["labels_sha256"])
        yield Inference(plan, (entry,), (profile,))


def _resources(entries, labels, sizes, ram, disk):
    require(type(labels) is int and labels > 0)
    available = Memory(ram, WORKSPACE.vram)
    base = max(estimate(e, progressive=True, workspace=WORKSPACE).ram for e in entries)
    costs = [admission(e, (), labels, WORKSPACE) for e in entries]
    for cost in costs:
        available.admit(cost)
    # Post-install lower bound: snapshot, uploads + receive copies, archives,
    # journal pairs and runtime.check_space reserve. No filesystem observation.
    minimum = (sizes.snapshot + 2 * sum(e.size for e in entries)
               + len(entries) * (ARCHIVE + 2 * MIB) + 64 * MIB)
    require(minimum <= disk)
    return dict(estimate_ram_bytes=base, disk_floor_bytes=minimum,
                resident_max_bytes=sizes.resident, snapshot_bytes=sizes.snapshot,
                admission_ram_with_reserve_bytes=max(c.ram for c in costs) + RESERVE,
                assumed_free_ram_bytes=ram, assumed_free_disk_bytes=disk)


def _setup(config, node):
    bound = attestation.sealed_request_bound(root=ROOT, volume=VOLUME,
                                             state=config["directory"], node=node)
    up, down = attestation.budget(config)  # includes the entire sealed request allowance
    bootstrap = len(canonical(config)) + 1
    # Same upper bounds as docs/verification/pod-standalone-r3.md.
    payloads = (R3_WIRE + delivery.BLOCK, 1, len(config["slots"]) * (88 + 2 * MIB))
    reserved = down + 16 * MIB
    for size in payloads:
        send, receive = exchange(65536 + size)
        up += send
        down += receive
    require(down <= reserved)
    return bound, up - bootstrap + 4 * MIB, reserved


def _rehearse(specs, labels, sizes):
    plans = tuple(s.plan for s in specs)
    entries = tuple(s.entries[0] for s in specs)
    require(len(plans) == 2 and [(e.width, e.height) for e in entries] ==
            [(10000, 5000), (1000, 1000)])
    env = Environment("synthetic", "offline.invalid ssh-ed25519 AAAA", 8189,
                      "0" * 32, digest("offline-volume"))
    quote = Quote("offline", "python", "synthetic", 50_000_000_000, 7_000_000_000,
                  DOWNLOAD, 3000, 300, 180, 120, 3600, 2000)
    ram, disk = 16 << 30, 10_000_000_000
    resources = _resources(entries, labels, sizes, ram, disk)
    require(R3_WIRE + delivery.RESERVE_BYTES + disk <= quote.disk_bytes)
    with TemporaryDirectory(prefix="offline-r3-") as tmp:
        directory = Path(tmp).resolve() / "journals"
        prepared = journals.prepare(directory, plans)
        verified = journals.verify(directory, plans, expected_manifest_sha256=prepared.manifest_sha256)
        require(verified == prepared)

    start = int(time.time())
    setup_s, start_delay = 2700, 120
    ready = start + start_delay + setup_s
    end = start + quote.duration - quote.stop_s - STOP_MARGIN
    work_end = min(ready + quote.work_s, end - quote.export_s)
    # Ordering only. First export shares 150 s with input, work and the next
    # activation; its 180 s cap cannot be guaranteed. Close shares final export.
    untils = (ready + quote.work_s // 2, work_end + quote.export_s)
    require(ready < start + quote.prepare_s and ready < untils[0] < work_end < untils[1] < end)
    config = dict(directory=ROOT + "/sessions/" + "0" * 32, wd_models=ROOT + "/models/wd",
                  yolo_models=ROOT + "/models/yolo", device="cuda", workspace=asdict(WORKSPACE),
                  profile=specs[0].profiles[0], max_entries=1, max_bytes=sizes.resident,
                  deadline=untils[-1], slots=[])
    parts = []
    for plan, entry, jid, until in zip(plans, entries, verified.journal_ids, untils, strict=True):
        grants = dict(protocol=PROTOCOL, role=plan.role, session_id=plan.session_id,
                      generation=plan.generation, plans=[plan.sha256])
        config["slots"].append(dict(plan=asdict(plan), entries=[asdict(entry)], grants=grants,
                                    journal_id=jid, token=digest(["NOT-A-SECRET", entry.ref]), until=until))
        session = Session(PROTOCOL, env.node, plan.session_id, plan.generation, jid,
                          plan.role, 10, 1, until)
        parts.append(Portion(session, plan, digest(["offline-part", entry.ref])[:32],
                             archive_bytes=ARCHIVE))
    config = json.loads(canonical(config))
    sizes.check_limit(config["max_bytes"])
    require(tuple(_validate(config, ROOT)) == plans)
    bound, install, setup_down = _setup(config, env.node)
    launch = launch_manifest(ROOT, version.R3[0], env, config, parts, ram, disk)
    series = Series(digest("offline-r3"), tuple(parts), version.R3[0], digest(config),
                    4_500_000_000, setup_down, setup_s, 15, disk, ram,
                    launch_sha256=digest(launch))
    series.validate(quote, end)
    require(install <= series.install_bytes)
    upload, download = series.install_bytes, series.setup_download
    paid = set()
    for part, spec in zip(series.portions, specs, strict=True):
        keys = paid_inputs(part, spec, cuda=True)
        require(paid.isdisjoint(keys))
        paid.update(keys)
        up, down = portion_budget(part, spec.entries)
        upload += up
        download += down
    require(upload <= quote.upload_bytes and download <= quote.download_bytes)
    return dict(forecast_only=True, runtime_verified=False, authorized=False,
                synthetic_environment=True, tcp_ack_and_billing_verified=False,
                download_limit_bytes=quote.download_bytes, slots=len(parts),
                journals_verified=len(verified.journal_ids),
                projected_setup_end_s=ready - start, first_until_s=untils[0] - start,
                idle_s=series.idle_s, max_polls_per_slot=parts[0].max_polls,
                export_cap_s=quote.export_s, first_window_s=untils[0] - ready,
                full_export_fits_first_window=quote.export_s <= untils[0] - ready,
                deadlines_guaranteed=False, transition_verified=False, close_verified=False,
                work_end_s=work_end - start, last_until_s=untils[1] - start,
                stop_reserve_start_s=end - start,
                workspace_ram_bytes=WORKSPACE.ram, workspace_vram_bytes=WORKSPACE.vram,
                jpeg_bytes=sum(e.size for e in entries), archive_bytes_per_slot=ARCHIVE,
                sealed_request_bound_bytes=bound, setup_upload_bound_bytes=install,
                setup_download_reserved_bytes=series.setup_download, upload_bytes=upload,
                download_bytes=download, download_margin_bytes=quote.download_bytes - download,
                **resources)


def check(standalone, models_dir, *, standalone_sha256, models_sha256):
    result = version.expected_versions(standalone, models_dir, standalone_sha256=standalone_sha256,
                                       models_sha256=models_sha256, **asdict(WORKSPACE))
    require(result["ok"] is True and result["release"] == "R3" and result["schema"] == V2
            and result["model"] == models.CA and result["device"] == "cuda"
            and result["workspace"] == asdict(WORKSPACE))
    _check_checkout(models._absolute(standalone), standalone_sha256)
    root = models._absolute(models_dir)
    raw = regular(root / models.MANIFEST).read_bytes()
    require(sha256(raw).hexdigest() == models_sha256)
    profile, sizes = _profile(json.loads(raw))
    specs = tuple(_pair(profile, result["expected_versions_sha256"]["Full"]))
    folder = root / "wd" / models.CA
    plan = specs[0].plan
    _check_profiles([profile], {models.CA: folder}, {}, plan, plan.vocabulary_sha256)
    labels = json.loads(regular(folder / "config.json").read_bytes())["num_classes"]
    return _rehearse(specs, labels, sizes)


def main(argv=None):
    parser = version._Parser(allow_abbrev=False)
    parser.add_argument("--check-only", action="store_true", required=True)
    parser.add_argument("--standalone", required=True)
    parser.add_argument("--models", dest="models_dir", required=True)
    for name in ("standalone", "models"):
        parser.add_argument(f"--{name}-sha256", required=True)
    report = dict(ok=False, forecast_only=True, runtime_verified=False,
                  authorized=False, synthetic_environment=True,
                  download_limit_bytes=DOWNLOAD, tcp_ack_and_billing_verified=False)
    try:
        args = vars(parser.parse_args(argv))
        del args["check_only"]
        report.update(check(**args), ok=True)
    except version.CheckoutDrift:
        report["reason"] = "checkout_drift"
    except Exception:
        # Never print argv, local paths, bootstrap, pins or exception text.
        report["reason"] = "offline_check_failed"
    print(json.dumps(report, sort_keys=True))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
