"""Synthetic, in-memory operator snapshots; no provider or Manager journal."""
from dataclasses import asdict, replace
import unittest
from unittest.mock import patch

from manager.optimizer_contract import validate_profile
from manager.pod_client import Session, canonical
from wdv3_server.contract import PROTOCOL, Plan as Job, digest
from wdv3_server.manifest import LIMITS, Original
from wdv3_server.receipts import Environment
from .pod_deploy import WIRE
from .pod_deploy_tenant import TenantPython, launch_manifest, setup_budget
from .pod_restart_budget import Consent, assess
from .pod_session import Portion, Series
from .pod_session_limits import exchange
from . import pod_tenant_attestation as attestation, pod_tenant_delivery as delivery
from .remote_rental import Blocked, Plan, Rental, STOP_MARGIN, estimate


def example():
    consent = Consent("fixture-rental", 1944, 10000, 986, 78, 44, 50)
    plan = Plan("offer", "python", "alias", 50 * 10**9, 100_000_000, 100_000_000,
                60, 300, 60, 120, 3600, 500)
    hardware = dict(country="DE", gpu=dict(slug="fixture", count=1, vram_gb=24))
    binding = dict(id=consent.instance_id, name="alias", account="operator", status="stopped")
    previous = dict(**binding, pending=None, billing_verified=True, cost_kop=1950,
                    quote=dict(**hardware, plan=plan.terms(), disk_gb=50, total_kop=399))
    instance = dict(**binding, **hardware, desired_state="stopped", currency="RUB",
                    template=dict(slug="python"), type="on_demand", disk_gb=50,
                    cost_so_far_kop=2022,
                    price=dict(running_kop_h=986, stopped_kop_h=78, traffic_kop_gb=44))
    offer = dict(**hardware, id="offer", available=True, ram_gb=32,
                 disk=dict(max_gb=100), max_duration_days=5,
                 price=dict(currency="RUB", on_demand_kop_h=950,
                            storage_kop_gb_month=10, traffic_kop_gb=44))
    pin = "a" * 64
    ref = "b" * 32
    entry = Original(ref, pin, 20_000_000, "jpg", 10000, 5000)
    session = Session(PROTOCOL, pin, ref, 1, ref, "prepare", 10, 1, 7500)
    job = Job(PROTOCOL, ref, 1, "prepare", "unassigned", None, (entry.commitment,),
              (1,), pin, LIMITS, pin, pin)
    series = Series(pin, (Portion(session, job, ref),), pin, pin, 1024, 1024, 5, 15, 4096, 2**30)
    return dict(consent=consent, previous=previous, instance=instance, offer=offer, plan=plan,
                series=series, manifests={ref: (entry,)}, billed_at=3600, now=7200,
                available_kop=2000, start_to_setup_s=15)


def tenant_smoke(count):
    data = example()
    old = replace(data["plan"], prepare_s=3000, export_s=180,
                  upload_bytes=15_000_000_000, budget_kop=2000)
    data["previous"]["quote"] = estimate(old, data["offer"], data["instance"])
    root = "/home/fixture"
    env = Environment("fixture", "fixture ssh-ed25519 AAAA", 8189, "a"*32, digest("volume"))
    labels = digest("labels")
    profile = validate_profile(dict(schema_version=1, name="fixture", detectors=[],
        tagger=dict(model="vit", weights_sha256=digest("weights"), labels_sha256=labels),
        full=dict(gen_threshold=.4, char_threshold=.7)))
    config = dict(directory=root + "/sessions/" + "f"*32, wd_models=root + "/models/wd",
                  yolo_models=root + "/models/yolo", device="cuda", profile=profile,
                  workspace=dict(ram=1 << 30, vram=2 << 30), max_bytes=count * (32 << 20),
                  max_entries=count, deadline=data["now"] + 3300, slots=[])
    parts, manifests = [], {}
    for i in range(count):
        entry = Original(f"{i:032x}", digest(["jpeg", i]), 32 << 20, "jpg", 10000, 5000)
        job = Job(PROTOCOL, f"{i+1:032x}", 1, "tag", "ordinary", None, (entry.commitment,),
                  (1,), digest([profile]), LIMITS, digest("versions"), labels)
        until = config["deadline"] - 150 * (count - i - 1)
        session = Session(PROTOCOL, env.node, job.session_id, 1, f"{i+10:032x}", "tag", 10, 1, until)
        ref = f"{i+20:032x}"
        parts.append(Portion(session, job, ref, archive_bytes=8 << 20))
        manifests[ref] = (entry,)
        grants = dict(protocol=PROTOCOL, role="tag", session_id=job.session_id,
                      generation=1, plans=[job.sha256])
        config["slots"].append(dict(plan=asdict(job), entries=[asdict(entry)], grants=grants,
                                    journal_id=session.journal_id, token=digest(["fixture", i]), until=until))
    install = digest("synthetic delivery")
    ram, disk = 4 << 30, 10_000_000_000
    manifest = launch_manifest(root, install, env, config, parts, ram, disk)
    up, down = setup_budget(config)
    series = Series(digest("tenant"), tuple(parts), install, digest(config),
                    4_500_000_000, down + (16 << 20), 2700, 15, disk, ram,
                    launch_sha256=digest(manifest))
    data.update(plan=replace(old, upload_bytes=7_000_000_000), series=series,
                manifests=manifests, start_to_setup_s=120)
    tenant = TenantPython(root=root, installation_sha256=install, environment=env,
                          config=config, manifest=manifest)
    return data, tenant, config, up, down


class RestartBudgetTest(unittest.TestCase):
    def blocked(self, data, reason):
        result = assess(**data)
        self.assertFalse(result["ok"], result)
        self.assertIn(reason, result["reason"])
        return result

    def test_separate_caps_and_storage(self):
        data = example()
        result = assess(**data)
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["spent_kop"], 156)
        self.assertEqual(result["remaining_kop"], 9844)
        self.assertEqual(result["disk_only_safe_s"], 7571 * 60)
        self.assertEqual(result["estimate_kop"], 148 + 88 + 78)
        self.assertEqual(result["session_cap_kop"], 500)
        data["billed_at"] = 7199
        self.assertEqual(assess(**data)["unbilled_storage_kop"], 2)
        data["billed_at"] = 7200
        self.assertEqual(assess(**data)["spent_kop"], 78)

    def test_setup_reserve_and_strict_deadlines(self):
        data = example()
        for reserve in (0, True, 55, 56):
            self.blocked(dict(data, start_to_setup_s=reserve), "series:")
        self.assertTrue(assess(**dict(data, start_to_setup_s=54))["ok"])
        part, = data["series"].portions
        for deadline in (7220, 7610):
            changed = replace(part, session=replace(part.session, deadline=deadline))
            self.blocked(dict(data, series=replace(data["series"], portions=(changed,))),
                         "portion deadline")

    def test_guard_with_billed_traffic_matches_live_rule(self):
        data = example()
        for cap in (402, 403, 404):
            plan = data["plan"] = replace(data["plan"], budget_kop=cap)
            result = assess(**data)
            self.assertEqual(result["estimate_kop"], 314)
            self.assertEqual(result["guard_projected_kop"], 403)
            self.assertEqual(result["ok"], cap > 403)
            # Last live second: seven started minutes (116 kop) plus both transfers.
            quote = estimate(plan, data["offer"], data["instance"])
            state = dict(status="running", observed="running", compatible=True, quote=quote,
                         since=0, deadline=plan.duration, price=data["instance"]["price"],
                         initial_cost=2100, cost_kop=2100 + 116 + 88)
            reason = Rental._stop_reason(state, plan.duration - plan.stop_s - STOP_MARGIN - 1)
            self.assertEqual(result["early_stop_risk"], reason == "budget")
            if cap <= 403:
                self.assertIn("early Stop", result["reason"])

    def test_first_tag_upload_only_restart(self):
        data = example()
        old = replace(data["plan"], prepare_s=3000, work_s=300, export_s=180,
                      stop_s=120, retain_s=3600, upload_bytes=15_000_000_000,
                      download_bytes=100_000_000, budget_kop=2000)
        reduced = replace(old, upload_bytes=7_000_000_000)
        data["previous"]["quote"] = estimate(old, data["offer"], data["instance"])
        install = 4_500_000_000
        self.assertEqual(install - 3_210_410_015 - 615_277_784, 674_312_201)
        base = data["series"]
        part, = base.portions
        session = replace(part.session, role="tag", deadline=data["now"] + 3300)
        for count, upload, download in ((1, 4_536_481_024, 73_203_754),
                                        (2, 4_570_168_576, 73_465_900)):
            entries = tuple(Original(f"{i:032x}", f"{i:064x}", 32 << 20, "jpg", 5000, 5000)
                            for i in range(1, count + 1))
            job = replace(part.plan, role="tag", partition="ordinary", ends=(count,),
                          inputs=tuple(e.commitment for e in entries))
            tag = replace(part, session=session, plan=job, archive_bytes=16 << 20)
            data.update(series=replace(base, portions=(tag,), install_bytes=install,
                                       launch_sha256="c" * 64, setup_download=4 * WIRE,
                                       setup_s=2700, disk_bytes=10_000_000_000),
                        manifests={tag.ref: entries}, start_to_setup_s=120)
            # Use the reduced plan so the guard cannot mask CUDA admission.
            short = replace(data["series"], setup_download=4 * WIRE - 1)
            self.blocked(dict(data, plan=reduced, series=short), "series: CUDA lifecycle traffic budget")
            for plan, transfer, total, forecast in ((old, 704, 1768, 2473),
                                                    (reduced, 352, 1416, 1769)):
                with self.subTest(count=count, upload=plan.upload_bytes):
                    result = assess(**dict(data, plan=plan))
                    self.assertEqual(result["estimate_kop"], total)
                    self.assertEqual(result["transfer_kop"], transfer)
                    self.assertEqual(result["session_cap_kop"], 2000)
                    self.assertEqual(result["guard_projected_kop"], forecast)
                    self.assertEqual(result["early_stop_risk"], plan == old)
                    quote = estimate(plan, data["offer"], data["instance"])
                    state = dict(status="running", observed="running", compatible=True,
                                 quote=quote, since=0, deadline=3600, price=data["instance"]["price"],
                                 initial_cost=2100, cost_kop=2100 + 954 + transfer)
                    self.assertEqual(Rental._stop_reason(state, 3469),
                                     "budget" if plan == old else None)
                    if plan == old:
                        self.assertFalse(result["ok"])
                        self.assertIn("early Stop", result["reason"])
                    else:
                        self.assertTrue(result["ok"], result)
                        self.assertEqual(result["upload_bytes"], upload)
                        self.assertEqual(result["download_bytes"], download)

        # Once the smaller quote is the previous plan, even one extra byte is forbidden.
        data["previous"]["quote"] = estimate(reduced, data["offer"], data["instance"])
        data["plan"] = replace(reduced, upload_bytes=7_000_000_001)
        self.blocked(data, "Start cannot increase upload_bytes")

    def test_tenant_setup_and_separate_tag_portions(self):
        for count, minimum, upload, download in ((1, 458_753, 4_536_481_024, 56_557_611),
                                                 (2, 671_746, 4_572_962_048, 96_092_246)):
            with self.subTest(portions=count):
                data, tenant, config, up, down = tenant_smoke(count)
                series = data["series"]
                self.assertEqual(up, (count + 3) * WIRE + len(canonical(config)) + 1 + count * 65536)
                self.assertEqual(down, minimum)
                self.assertLess(3_826_686_719 + up, series.install_bytes)
                with patch("audit.pod_tenant_ssh.time") as clock:
                    clock.time.return_value = data["now"]
                    with self.assertRaisesRegex(Blocked, "tenant lifecycle traffic budget"):
                        tenant.check_launch(replace(series, setup_download=down - 1))
                    with self.assertRaisesRegex(
                            Blocked, "^tenant delivery, environment and installation not verified$"):
                        tenant.check_launch(series)
                result = assess(**data)
                self.assertTrue(result["ok"], result)
                self.assertEqual(result["upload_bytes"], upload)
                self.assertEqual(result["download_bytes"], download)
                self.assertEqual(result["guard_projected_kop"], 1769)
                if count == 2:
                    self.assertEqual(data["plan"].download_bytes - download, 3_907_754)
                    larger = tuple(replace(p, archive_bytes=16 << 20) for p in series.portions)
                    self.blocked(dict(data, series=replace(series, portions=larger)),
                                 "traffic budget preflight")

    def test_r2_two_slot_tenant_budget(self):
        # Recorded delivery.plan, 172 files (docs/verification/pod-standalone-r2.md):
        # e5cc65f7cfba1502b92c3c7dc4a44ca79012373d816760bd6322aca464004de4
        self.check_two_slot_budget(3_826_832_316, 3_836_314_733, 663_685_267)

    def test_r3_two_slot_tenant_budget(self):
        # Recorded delivery.plan, 172 files (docs/verification/pod-standalone-r3.md):
        # b73e54d80eda478419c2d2ff0957e29634ff43dc058300bb21e8aed74c3bd5ff
        self.check_two_slot_budget(3_826_841_217, 3_836_323_634, 663_676_366)

    def check_two_slot_budget(self, wire, expected_install, expected_margin):
        data, _, config, up, down = tenant_smoke(2)
        series = data["series"]
        setup_up, setup_down = attestation.budget(config)
        # Collector source is part of the attestation command.
        self.assertEqual((setup_up - up, setup_down - down), exchange(24_576 + 4096))
        self.assertEqual(setup_down, 802_819)
        bootstrap = len(canonical(config)) + 1
        self.assertLessEqual(bootstrap, 4 << 20)
        journals = len(config["slots"]) * (88 + 2 * (1 << 20))
        self.assertEqual(journals, 4_194_480)
        # Assume 64 KiB per exec request, separately from the exchange allowance.
        # Delivery also sends the receiver source outside delivery.plan.
        install_stdin = b"1"
        transfers = [exchange((64 << 10) + payload)
                     for payload in (wire + delivery.BLOCK, len(install_stdin), journals)]
        install = setup_up + sum(sent for sent, _ in transfers)
        worst = install - bootstrap + (4 << 20)
        self.assertEqual(worst, expected_install)
        self.assertEqual(series.install_bytes - worst, expected_margin)
        replies = sum(received for _, received in transfers)
        self.assertEqual(replies, 393_219)
        self.assertLessEqual(replies, 16 << 20)
        data["series"] = replace(series, setup_download=setup_down + (16 << 20))
        result = assess(**data)
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["upload_bytes"], 4_572_962_048)
        self.assertEqual(result["download_bytes"], 96_223_319)
        self.assertEqual(data["plan"].download_bytes - result["download_bytes"], 3_776_681)

    def test_aggregate_guard(self):
        data = example()
        data["instance"]["cost_so_far_kop"] = 1944 + 10000 - 78 - 499
        self.blocked(data, "session cap")
        data["instance"]["cost_so_far_kop"] += 499
        self.assertEqual(self.blocked(data, "exhausted")["disk_only_safe_s"], 0)

    def test_restart_cannot_expand_prior_plan(self):
        for field, value in dict(budget_kop=10000, stop_s=119, work_s=301, template="other",
                                 download_bytes=100_000_001).items():
            with self.subTest(field=field):
                data = example()
                data["plan"] = replace(data["plan"], **{field: value})
                self.blocked(data, field)

    def test_observation(self):
        for field, value, reason in [
                ("id", "other", "identity"), ("account", "other", "identity"),
                ("name", "other", "identity"), ("desired_state", "running", "Stop"),
                ("disk_gb", 51, "incompatible"), ("replaced_by", "other", "incompatible"),
                ("cost_so_far_kop", 1949, "regressed"), ("cost_so_far_kop", True, "billing")]:
            with self.subTest(field=field):
                data = example()
                data["instance"][field] = value
                self.blocked(data, reason)
        data = example()
        data["previous"]["billing_verified"] = False
        self.blocked(data, "unverified")
        data = example()
        data["billed_at"] = 7201
        self.blocked(data, "future")

    def test_prices_and_estimate(self):
        for field in example()["instance"]["price"]:
            data = example()
            data["instance"]["price"][field] += 1
            self.blocked(data, field)
        data = example()
        data["offer"]["available"] = False
        self.blocked(data, "Offer unavailable")
        data = example()
        data["available_kop"] = 1971
        self.blocked(data, "balance")
        for cap, reason in [(313, "estimate exceeds"), (314, "headroom")]:
            data = example()
            data["plan"] = replace(data["plan"], budget_kop=cap)
            self.blocked(data, reason)

    def test_series_and_actual_manifest(self):
        data = example()
        data["series"] = replace(data["series"], portions=())
        self.blocked(data, "empty series")
        data = example()
        data["series"] = replace(data["series"], setup_s=60)
        self.blocked(data, "setup")
        data = example()
        data["plan"] = replace(data["plan"], upload_bytes=20_000_000)
        self.blocked(data, "manifest traffic")
        data = example()
        data["plan"] = replace(data["plan"], download_bytes=2048)
        self.blocked(data, "traffic budget preflight")
        data = example()
        ref, = data["manifests"]
        data["manifests"][ref] = (replace(data["manifests"][ref][0], size=1),)
        self.blocked(data, "traffic: missing or invalid")
        data = example()
        data["plan"] = replace(data["plan"], work_s=189)
        self.blocked(data, "series: mixed")
