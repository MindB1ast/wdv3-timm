from contextlib import redirect_stdout
from copy import deepcopy
from dataclasses import asdict, replace
from threading import Barrier, BoundedSemaphore, Event, get_ident
from contextvars import ContextVar
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO, StringIO
import json
import sqlite3
import ssl
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch
from urllib.error import HTTPError, URLError

from manager.locking import locked

from .remote_rental import Blocked, GPU, Plan, PriceChanged, Rental, digest, estimate, main, rate_delta
from .remote_rental import StaleObservation
from . import remote_rental_gpu as transport
from .remote_rental_gpu import observation, retry_reads


def offer():
    return dict(id="o", available=True, disk=dict(max_gb=100), max_duration_days=3,
                gpu=dict(slug="rtx-3060-12gb", count=1, vram_gb=12), ram_gb=16, country="FI",
                price=dict(currency="RUB", on_demand_kop_h=600, storage_kop_gb_month=672,
                           traffic_kop_gb=3))


P = Plan("o", "pytorch", "key", 10**10 + 1, 10**9 + 1, 10, 10, 40, 5, 6, 3600, 100)
RESTARTABLE = replace(P, stop_s=120)
LONG_WATCH = replace(P, work_s=120)  # Keep the Stop reserve beyond the 90 s recovery window.


def pilot_rates():
    p = replace(P, offer_id="75ty920swp", disk_bytes=50_000_000_000, budget_kop=1500)
    o = dict(offer(), id=p.offer_id)
    o["price"].update(on_demand_kop_h=820, storage_kop_gb_month=3338, traffic_kop_gb=66)
    return p, o, dict(running_kop_h=902, stopped_kop_h=580, traffic_kop_gb=66)


class Quote(unittest.TestCase):
    def test_parallel_denial_overrides_timeout_and_retries_are_shared(self):
        fake = Fake()
        fake.scopes = []
        requests = []
        barrier = Barrier(4, timeout=2)

        def send(path, *args, timeout):
            requests.append(path)
            if fake.scopes == []:
                barrier.wait()
            if path == "/api/v1/me" or path.startswith("/api/v1/instances?"):
                raise TimeoutError
            return fake(path, *args)
        with patch("audit.remote_rental_gpu.request", send), patch("audit.remote_rental_gpu.os", environ={}):
            gpu = GPU(send, prefix_matches=lambda value: value == "fixture")
            with self.assertRaisesRegex(Blocked, "permissions"):
                gpu.check()
            fake.scopes = Fake().scopes
            requests.clear()
            with retry_reads(lambda: True), self.assertRaises(TimeoutError):
                gpu.check()
            self.assertEqual(len(requests), 5)

    def test_operator_limits_and_traffic_pin(self):
        p = replace(P, disk_bytes=50_000_000_000, upload_bytes=11_000_000_000,
                    download_bytes=1_000_000_000, prepare_s=4500, work_s=1800, export_s=780,
                    stop_s=120, budget_kop=4000, max_running_kop_h=1100,
                    max_stopped_kop_h=600, expected_traffic_kop_gb=44)
        o = offer()
        o["price"].update(storage_kop_gb_month=220, traffic_kop_gb=44)
        q = estimate(p, o)
        self.assertEqual(q["rates"], o["price"])
        self.assertEqual(q["rate_source"], "operator_limits")
        self.assertEqual((q["minutes"], q["transfer_kop"], q["storage_kop"], q["total_kop"]),
                         (120, 528, 600, 3328))
        self.assertTrue(q["within_budget"])
        self.assertFalse(estimate(replace(p, budget_kop=3327), o)["within_budget"])
        self.assertEqual(Plan(**q["plan"]), p)
        with self.assertRaisesRegex(Blocked, "traffic"):
            estimate(replace(p, expected_traffic_kop_gb=43), o)
        o["price"]["on_demand_kop_h"] = 1101
        with self.assertRaisesRegex(Blocked, "base"):
            estimate(p, o)

    def test_hourly_limits_are_an_optional_integer_pair(self):
        for field in ("max_running_kop_h", "max_stopped_kop_h"):
            self.assertNotIn(field, estimate(P, offer())["plan"])
            with self.assertRaises(Blocked):
                replace(P, **{field: 100})
            for value in (True, 1.5, "600", -1, 0):
                limits = dict(max_running_kop_h=1100, max_stopped_kop_h=600)
                limits[field] = value
                with self.assertRaises(Blocked):
                    replace(P, **limits)

    def test_pilot_rates_are_not_a_provider_quote(self):
        p, o, observed = pilot_rates()
        q = estimate(p, o)
        self.assertFalse(q["exact_launch_rates"])
        self.assertEqual(q["rate_source"], "offer_policy_limits")
        self.assertEqual((q["running_kop_h"], q["stopped_kop_h"]), (1069, 249))
        self.assertEqual(rate_delta(q, observed),
                         dict(running_kop_h=-167, stopped_kop_h=331, traffic_kop_gb=0))

    def test_no_retry_for_writes_or_permanent_errors(self):
        for operation in (lambda g: g.create(P, "fixture", "id"),
                          *(lambda g, a=a: g.action(a, "n") for a in ("start", "stop", "destroy"))):
            send = Mock(side_effect=URLError(ssl.SSLEOFError()))
            with retry_reads(lambda: True), self.assertRaises(URLError):
                operation(GPU(send))
            send.assert_called_once()
        for error in (ssl.SSLCertVerificationError(), ssl.SSLError(), ValueError("invalid response")):
            send = Mock(side_effect=error)
            with retry_reads(lambda: True), self.assertRaises(type(error)):
                GPU(send).account()
            send.assert_called_once()

    def test_hardware_pin(self):
        o = offer()
        quote = estimate(P, o)
        o["gpu"]["slug"] = "other"
        self.assertNotEqual(o["gpu"], quote["gpu"])
        for field in ("count", "vram_gb"):
            o = offer()
            o["gpu"][field] = 2
            with self.assertRaises(Blocked):
                estimate(P, o)
        with self.assertRaises(Blocked):
            estimate(P, offer(), dict(offer(), country="US"))

    def test_rounding_reserves(self):
        q = estimate(P, offer())
        self.assertEqual((q["minutes"], q["disk_gb"], q["transfer_kop"], q["storage_kop"],
                          q["total_kop"]), (2, 11, 9, 11, 41))

    def test_unknown_or_changed(self):
        o = offer()
        before = digest(estimate(P, o))
        o["price"]["on_demand_kop_h"] += 1
        self.assertNotEqual(before, digest(estimate(P, o)))
        del o["price"]["traffic_kop_gb"]
        with self.assertRaises(Blocked):
            estimate(P, o)

    def test_cli_only_reads_offer(self):
        calls = []
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()) as out:
            plan = Path(tmp) / "p"
            plan.write_text(json.dumps(asdict(P)))
            main(["quote", str(plan)], GPU(lambda *args: calls.append(args) or offer()))
        self.assertEqual(calls, [("/api/v1/offers/o",)])
        self.assertEqual(json.loads(out.getvalue())["total_kop"], 41)

    def test_start_requote_is_not_accepted(self):
        def reprice(path, body):
            self.assertEqual((path, body), ("/api/v1/instances/n/start", {}))
            raise HTTPError(path, 409, "Conflict", {}, BytesIO(b'{"error":{"code":"price_changed"}}'))
        with self.assertRaises(PriceChanged):
            GPU(reprice).action("start", "n")


class Fake:
    def __init__(self):
        self.calls = []
        self.offer = offer()
        self.nodes = []
        self.lose = None
        self.account = "acct"
        self.scopes = ["instances:read", "instances:write", "billing:read"]

    def __call__(self, path, body=None, key=None):
        if path == "/api/v1/me":
            return dict(id=self.account)
        if path == "/api/v1/api-keys":
            return dict(data=[dict(prefix="fixture", scopes=self.scopes)])
        if path == "/api/v1/instances?status=active&limit=1":
            return dict(data=[])
        if path == "/api/v1/offers/" + self.offer["id"]:
            return deepcopy(self.offer)
        if path == "/api/v1/balance":
            return dict(currency="RUB", available_kop=3000)
        if path == "/api/v1/instances?status=all&limit=200":
            return dict(data=deepcopy(self.nodes), next_cursor=None)
        if path == "/api/v1/instances/n":
            return deepcopy(self.nodes[0])
        if path == "/api/v1/instances":
            assert body["auto_replace"] is False and key and body["ssh_key_ids"] == ["key"]
            assert "idle_stop_minutes" not in body
            self.calls.append("create")
            self.nodes.append(dict(id="n", name=body["name"], status="running", currency="RUB",
                                   desired_state="running", cost_so_far_kop=0,
                                   ssh=dict(host="host", port=22, user="root"),
                                   gpu=deepcopy(self.offer["gpu"]), country="FI",
                                   template=dict(slug="pytorch"), type="on_demand", disk_gb=body["disk_gb"],
                                   price=dict(running_kop_h=605, stopped_kop_h=10, traffic_kop_gb=3)))
            if self.lose == "create":
                raise TimeoutError
            return deepcopy(self.nodes[0])
        if path == "/api/v1/instances/n/start":
            assert body == {}
            self.calls.append("start")
            if self.lose == "price":
                raise PriceChanged
            self.nodes[0].update(status="running", desired_state="running")
            return deepcopy(self.nodes[0])
        assert path == "/mcp"
        if body["method"] == "tools/list":
            return dict(id=1, result=dict(tools=[dict(name=a+"_instance")
                                                for a in ("start", "stop", "destroy")]))
        assert body["params"]["arguments"] == {"instance_id": "n"}
        action = body["params"]["name"].split("_")[0]
        self.calls.append(action)
        if self.lose == "before":
            raise TimeoutError
        if self.lose == "429":
            raise HTTPError(path, 429, "Rate limited", {}, None)
        self.nodes[0]["status"] = dict(start="running", stop="stopped", destroy="destroyed")[action]
        self.nodes[0]["desired_state"] = self.nodes[0]["status"]
        if self.lose == action:
            raise TimeoutError
        return dict(id=1, result=dict(content=[]))


class TrafficLimit(unittest.TestCase):
    def test_limit_is_exclusive_and_legacy_payload_is_unchanged(self):
        for value in (True, -1, 2.5, "200"):
            with self.assertRaises(Blocked):
                replace(P, max_traffic_kop_gb=value)
        with self.assertRaises(Blocked):
            replace(P, expected_traffic_kop_gb=3, max_traffic_kop_gb=200)
        for plan in (P, replace(P, expected_traffic_kop_gb=3)):
            quote = estimate(plan, offer())
            self.assertNotIn("max_traffic_kop_gb", quote["plan"])
            self.assertEqual(quote["traffic_kop_gb"], 3)
            self.assertEqual(quote["transfer_kop"], 9)

    def test_reserve_at_limit_and_check_both_prices(self):
        plan = replace(RESTARTABLE, max_traffic_kop_gb=200, budget_kop=1000)
        instance = dict(offer(), price=dict(running_kop_h=605, stopped_kop_h=10, traffic_kop_gb=200))
        for node in (None, instance):
            quote = estimate(plan, offer(), node)
            self.assertEqual((quote["traffic_kop_gb"], quote["transfer_kop"]), (200, 600))
            self.assertFalse(estimate(replace(plan, budget_kop=599), offer(), node)["within_budget"])
        instance["price"]["traffic_kop_gb"] = 201
        with self.assertRaises(Blocked):
            estimate(plan, offer(), instance)
        instance["price"]["traffic_kop_gb"] = 1
        expensive = offer()
        expensive["price"]["traffic_kop_gb"] = 201
        with self.assertRaises(Blocked):
            estimate(plan, expensive, instance)
        for limit in (None, 199, 201):
            with self.assertRaises(Blocked):
                replace(plan, max_traffic_kop_gb=limit).check_restart(plan)


class Session(unittest.TestCase):
    def setUp(self):
        # Isolated shared memory even for restart and concurrent-controller tests.
        connect = sqlite3.connect
        uri = f"file:fixture-{id(self)}?mode=memory&cache=shared"
        keeper = connect(uri, uri=True)
        self.addCleanup(keeper.close)
        self.enterContext(patch("audit.remote_rental.sqlite3.connect",
                                lambda path, **kw: connect(uri, uri=True, **kw)))
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.fake = Fake()
        self.now = 100
        self.provider = GPU(self.fake, prefix_matches=lambda value: value == "fixture")
        self.restart = lambda: Rental(self.provider, Path(tmp.name)/"db", lambda: self.now)
        self.r = self.restart()
        self.lock = locked(self.r.path.with_suffix(".nonce.lock"))
        self.enterContext(self.lock)
        with patch("audit.remote_rental.os.getpid", return_value=999999):
            self.r._watch_cycle("nonce")

    def approve(self, action="create", disposition=None, plan=None, *, supervise=True):
        if action == "create" and plan is None:
            plan = P
        t = self.r.terms(action, plan, disposition)
        state = self.r.apply(t, action + " " + digest(t))
        if supervise and state["status"] == "running":
            with patch("audit.remote_rental.os.getpid", return_value=999999):
                return self.restart()._watch_cycle("nonce")
        return state

    def test_running_apply_cannot_reuse_pre_launch_permissions(self):
        for action in ("create", "start"):
            with self.subTest(action=action):
                state = self.approve(action, plan=RESTARTABLE, supervise=False)
                self.assertEqual(state["status"], "running")
                self.assertTrue(self.r._live(state["watch"], state["account"]))
                with self.assertRaises(Blocked), self.r.guard(expected=self.r._binding(state)):
                    self.fail("claimed before the new session's permissions check")
                with self.r.locked() as current:
                    self.assertNotEqual(current.get("claimed"), state["session"])
                    self.assertIsNone(current["reason"])
                with patch("audit.remote_rental.os.getpid", return_value=999999), \
                        patch.object(self.provider, "check", wraps=self.provider.check) as check:
                    self.restart()._watch_cycle("nonce")
                    check.assert_called_once()
                with self.r.guard(expected=self.r._binding(state)) as node:
                    self.assertEqual(node, state["id"])
        self.assertEqual(self.fake.calls, ["create", "stop", "start", "stop"])

    def test_running_apply_lost_permission_stops_before_claim(self):
        self.approve(supervise=False)
        self.fake.scopes.clear()
        with patch("audit.remote_rental.os.getpid", return_value=999999), self.assertRaises(Blocked):
            self.restart()._watch_cycle("nonce")
        with self.r.locked() as state:
            self.assertNotIn("claimed", state)
            self.assertNotIn("watch", state)
            self.assertEqual(state["monitor_failure"]["phase"], "permissions")
        self.assertEqual(self.fake.calls, ["create", "stop"])

    def visible_startup_race(self, conflicts):
        self.r.monotonic = lambda: self.now
        self.fake.lose = "create"
        with self.assertRaisesRegex(Blocked, "Unknown outcome"):
            self.approve(plan=LONG_WATCH)
        node = self.fake.nodes[0]
        node["status"] = "creating"
        self.assertEqual(self.r.reconcile()["observed"], "creating")
        self.now += 65

        def update(n):
            with self.r.locked() as current:
                if n <= conflicts and not current.get("reason"):
                    self.assertNotIn("claimed", current)
                    current["cost_kop"] = node["cost_so_far_kop"] = n

        def advance(delay):
            self.now += delay
            with self.r.locked() as current:
                self.assertEqual(current["watch"]["at"], 100)
                self.assertEqual(current["watch_startup"], current["session"])

        self.enterContext(self.destination_race(update))
        return self.enterContext(patch("audit.remote_rental.time.sleep", side_effect=advance))

    def test_visible_startup_rechecks_stale_read_after_visibility_window(self):
        sleep = self.visible_startup_race(1)
        self.assertEqual(self.r._watch_cycle("nonce")["observed"], "creating")
        sleep.assert_called_once_with(1)
        self.fake.nodes[0]["status"] = "running"
        with patch("audit.remote_rental.os.getpid", return_value=999999):
            state = self.r._watch_cycle("nonce")
        self.assertNotIn("monitor_failure", state)
        self.assertEqual(state["cost_kop"], 1)
        with self.r.guard() as node:
            self.assertEqual(node, "n")
        self.assertEqual(self.fake.calls, ["create", "stop"])

    def test_visible_startup_conflicts_have_finite_limit(self):
        sleep = self.visible_startup_race(100)
        with self.assertRaisesRegex(Blocked, "stale"):
            self.r._watch_cycle("nonce")
        self.assertEqual([call.args[0] for call in sleep.call_args_list], [1, 4])
        with self.r.locked() as current:
            self.assertEqual((current["reason"], current["status"]), ("monitor_failure", "stopped"))
            self.assertNotIn("claimed", current)
        self.assertEqual(self.fake.calls, ["create", "stop"])

    def test_pending_create_before_first_observation(self):
        self.fake.lose = "create"
        with self.assertRaisesRegex(Blocked, "Unknown"):
            self.approve()
        with self.r.locked() as state:
            binding = self.r._binding(state)
            self.assertNotIn("compatible", state)
        self.assertIsNone(self.r._stop_after_conflict(binding)[1])
        self.assertEqual(self.r._stop_reason(dict(state, status="running"), self.now), "configuration")
        self.assertEqual(self.r._stop_reason(dict(state, compatible=False), self.now), "configuration")
        self.assertEqual(self.r._stop_reason(dict(state, reason="cancel"), self.now), "cancel")
        self.now = state["deadline"]
        self.assertEqual(self.r._stop_after_conflict(binding)[1], "deadline")
        self.assertEqual(self.fake.calls, ["create"])

    def test_loss_restart_foreign(self):
        self.fake.lose = "create"
        with self.assertRaisesRegex(Blocked, "Unknown"):
            self.approve()
        self.r = self.restart()
        with self.assertRaises(Blocked):
            self.approve()
        self.assertEqual(self.r.reconcile()["id"], "n")
        self.fake.nodes[0].update(name="other", status="stopped")
        with self.assertRaises(Blocked):
            self.approve("destroy", "accept-loss")
        self.assertEqual(self.fake.calls, ["create"])

    def test_price_and_consent(self):
        t = self.r.terms("create", P)
        with self.assertRaises(Blocked):
            self.r.apply(t, "yes")
        self.fake.offer["price"]["on_demand_kop_h"] += 1
        with self.assertRaises(Blocked):
            self.r.apply(t, "create " + digest(t))
        self.assertFalse(self.fake.calls)

    def test_distinct_approvals(self):
        self.approve(plan=RESTARTABLE)
        self.fake.nodes[0].update(status="stopped", desired_state="stopped")
        self.approve("start")
        self.fake.nodes[0].update(status="stopped", desired_state="stopped")
        with self.assertRaises(Blocked):
            self.approve("destroy")
        self.approve("destroy", "copy-verified")
        self.assertEqual(self.fake.calls, ["create", "start", "destroy"])

    def test_price_changed_and_generation(self):
        self.approve(plan=RESTARTABLE)
        self.r.finish("complete")
        delete = self.r.terms("destroy", disposition="copy-verified")
        start = self.r.terms("start")
        self.fake.lose = "price"
        with self.assertRaises(PriceChanged):
            self.r.apply(start, "start " + digest(start))
        self.fake.lose = None
        self.approve("start")
        self.r.finish("complete")
        for t in (start, delete):
            with self.assertRaises(Blocked):
                self.r.apply(t, t["action"] + " " + digest(t))
        t = self.r.terms("destroy", disposition="accept-loss")
        self.now += 61
        with self.assertRaises(Blocked):
            self.r.apply(t, "destroy " + digest(t))
        self.assertNotIn("destroy", self.fake.calls)

    def test_traffic_cap_create_start_and_watch(self):
        plan = replace(RESTARTABLE, max_traffic_kop_gb=200, budget_kop=1000)
        self.assertEqual(self.approve(plan=plan)["status"], "running")
        self.r.finish("complete")
        price = self.fake.nodes[0]["price"]
        price["traffic_kop_gb"] = 201
        with self.assertRaises(Blocked):
            self.r.terms("start")
        price["traffic_kop_gb"] = 100
        self.assertEqual(self.approve("start")["quote"]["transfer_kop"], 600)
        price["traffic_kop_gb"] = 200
        self.assertEqual(self.r._watch_cycle("nonce")["status"], "running")
        price["traffic_kop_gb"] = 201
        self.assertEqual(self.r._watch_cycle("nonce")["reason"], "tariff")
        self.assertEqual(self.fake.calls, ["create", "stop", "start", "stop"])

    def test_create_over_traffic_cap_stops_immediately(self):
        self.fake.offer["price"]["traffic_kop_gb"] = 1
        state = self.approve(plan=replace(P, max_traffic_kop_gb=2))
        self.assertEqual((state["reason"], state["status"]), ("tariff", "stopped"))
        self.assertEqual(self.fake.calls, ["create", "stop"])

    def test_restart_rejects_expansion_and_changed_identity(self):
        p = replace(RESTARTABLE, max_running_kop_h=1100, max_stopped_kop_h=600,
                    expected_traffic_kop_gb=3, budget_kop=1000)
        self.approve(plan=p)
        self.r.finish("complete")
        for field, value in p.terms().items():
            if field == "type":
                continue  # Plan only supports on_demand.
            with self.subTest(field=field), self.assertRaisesRegex(Blocked, field):
                self.r.terms("start", replace(p, **{field: value + (1 if type(value) is int else "x")}))
        for changes in (dict(stop_s=119), dict(max_running_kop_h=1099),
                        dict(max_running_kop_h=None, max_stopped_kop_h=None),
                        dict(expected_traffic_kop_gb=None), dict(budget_kop=1)):
            with self.subTest(changes=changes), self.assertRaises(Blocked):
                self.r.terms("start", replace(p, **changes))
        self.assertEqual(self.fake.calls, ["create", "stop"])

    def test_restart_without_file_also_requires_stop_reserve(self):
        self.approve()
        self.r.finish("complete")
        with self.assertRaisesRegex(Blocked, "stop_s"):
            self.r.terms("start")

    def test_cli_restart_narrows_session_and_next_approval(self):
        self.approve(plan=RESTARTABLE)
        self.r.finish("complete")
        short = replace(RESTARTABLE, work_s=20, upload_bytes=50, budget_kop=80)
        path = self.r.path.with_name("restart.json")
        path.write_text(json.dumps(short.terms()), encoding="utf8")
        old = self.r.terms("start")
        terms = self.r.terms("start", short)
        with self.assertRaises(Blocked):
            self.r.apply(terms, "start " + digest(old))
        with patch.object(self.r, "_live", return_value=False), self.assertRaisesRegex(Blocked, "watch"):
            self.r.apply(terms, "start " + digest(terms))
        with patch("audit.remote_rental.Rental", return_value=self.r), redirect_stdout(StringIO()), \
                patch("builtins.input", side_effect=lambda prompt: prompt.split("typing ")[1][:-2]):
            main(["start", str(path)], gpu=self.provider)
        state = self.restart().reconcile()
        self.assertEqual(state["quote"]["plan"], short.terms())
        self.assertEqual(state["deadline"], self.now + short.duration)
        self.r.finish("complete")
        self.assertEqual(self.r.terms("start")["quote"]["plan"], short.terms())
        with self.assertRaisesRegex(Blocked, "increase"):
            self.r.terms("start", RESTARTABLE)
        self.assertEqual(self.fake.calls, ["create", "stop", "start", "stop"])

    def test_start_requires_matching_gpu(self):
        self.approve()
        self.r.finish("complete")
        self.fake.nodes[0]["gpu"]["slug"] = "different"
        with self.assertRaises(Blocked):
            self.approve("start")

    def test_deadline_and_retention(self):
        self.approve()
        self.now += P.duration - P.stop_s
        state = self.restart().tick()
        self.assertEqual((state["reason"], state["disk_kop_day"]), ("deadline", 240))
        self.assertEqual(self.fake.calls, ["create", "stop"])

    def test_ssh_failure(self):
        self.approve()
        with self.assertRaises(ConnectionError), self.r.guard():
            raise ConnectionError
        self.assertEqual(self.fake.calls, ["create", "stop"])

    def test_guard_pins_endpoint(self):
        self.approve()
        with self.r.guard():
            dest = self.r.destination("host", 22, "root")
            self.assertEqual((dest["instance_id"], dest["generation"]), ("n", 1))
            with self.assertRaises(Blocked):
                self.r.destination("other", 22, "root")
        with self.assertRaises(Blocked):
            self.r.destination("host", 22, "root")

    def destination_race(self, update):
        # Interleave a second controller after GET, before validation of its response.
        instance = self.provider.instance
        count = 0

        def delayed(node):
            nonlocal count
            reply = instance(node)
            count += 1
            update(count)
            return reply

        return patch.object(self.provider, "instance", side_effect=delayed)

    def controller_recovery(self, retry_elapsed=1.047):
        """Two controllers, separate provider objects, simulated 5.2 clocks and watch PID."""
        self.approve(plan=replace(P, prepare_s=60))
        watch = self.restart()
        watch.gpu = GPU(self.fake, prefix_matches=lambda value: value == "fixture")
        self.mono = 1000
        watch.monotonic = self.r.monotonic = lambda: self.mono
        owner = get_ident()
        pool = self.enterContext(ThreadPoolExecutor(1))
        self.enterContext(patch("audit.remote_rental.os.getpid",
                                side_effect=lambda: 111111 if get_ident() == owner else 999999))
        pool.submit(watch._watch_cycle, "nonce").result(2)
        paused, resume = Event(), Event()
        self.addCleanup(resume.set)
        self.enterContext(patch.object(watch.gpu, "check", side_effect=[TimeoutError(), "acct"]))
        self.wait_checks = []

        def wait(seconds):
            if get_ident() != owner:
                self.assertEqual(seconds, 1)
                paused.set()
                self.assertTrue(resume.wait(2))
                self.now += retry_elapsed
                self.mono += retry_elapsed
                return
            self.assertLessEqual(seconds, .1)
            # Prove that the controller released its transaction before waiting.
            with watch.locked() as s:
                self.assertNotIn("watch", s)
                self.assertIsNone(s["reason"])
                self.assertEqual(s["watch_recovery"]["phase"], "permissions")
                self.wait_checks.append(deepcopy(s))
            self.assertEqual(self.fake.calls, ["create"])
            resume.set()
            future.result(2)

        self.enterContext(patch("audit.remote_rental.time.sleep", side_effect=wait))
        future = None

        def interrupt():
            nonlocal future
            self.now += 13.925
            self.mono += 13.925
            future = pool.submit(watch._watch_cycle, "nonce")
            self.assertTrue(paused.wait(2))
        return interrupt

    def test_preview_waits_for_same_monitor_without_finishing_guard(self):
        interrupt = self.controller_recovery()
        with self.r.guard():
            target = self.r.destination("host", 22, "root")
            interrupt()
            with patch.object(self.provider, "instance", wraps=self.provider.instance) as read:
                self.assertEqual(self.r.destination("host", 22, "root"), target)
                read.assert_called_once()
            self.assertEqual(len(self.wait_checks), 1)
            with self.r.locked() as s:
                self.assertEqual(s["watch_recovery"]["outcome"], "recovered")
                self.assertEqual(s["deadline"], target["deadline"])
                self.assertIsNone(s["reason"])
        self.assertEqual(self.fake.calls, ["create", "stop"])

    def test_recovery_during_get_discards_old_reply(self):
        interrupt = self.controller_recovery(retry_elapsed=12)
        with self.r.guard():
            def outage(n):
                if n == 1:
                    interrupt()
                    self.fake.nodes[0]["cost_so_far_kop"] = 3

            with self.destination_race(outage) as reads:
                self.r.destination("host", 22, "root")
            self.assertEqual(reads.call_count, 2)
            with self.r.locked() as state:
                self.assertEqual(state["cost_kop"], 3)
                self.assertGreater(state["watch"]["at"] - state["watch_recovery"]["last_ok"], 25)
            self.assertEqual(self.fake.calls, ["create"])

    def test_guard_waits_before_claim(self):
        interrupt = self.controller_recovery()
        interrupt()
        with self.r.guard():
            self.assertNotIn("claimed", self.wait_checks[0])
            self.r.destination("host", 22, "root")

    def test_guard_recovery_during_initial_reconcile(self):
        interrupt = self.controller_recovery()
        with self.destination_race(lambda n: interrupt() if n == 1 else None), self.r.guard():
            self.assertEqual(len(self.wait_checks), 1)
        self.assertEqual(self.fake.calls, ["create", "stop"])

    def test_recovery_before_reservation_commits_once_only_after_success(self):
        interrupt = self.controller_recovery()
        with self.r.guard():
            target = self.r.destination("host", 22, "root")
            limits = self.r.installation_limits(target, 100, 5)
            interrupt()
            self.r.installation_limits(target, 100, 5, reserve=limits)
            self.assertNotIn("installation", self.wait_checks[0])
            with self.r.locked() as s:
                self.assertEqual(s["installation"]["bytes"], 100)

    def pending_recovery(self):
        with self.r.locked() as s:
            beat = s.pop("watch")
            s["watch_recovery"] = dict(previous_watch=beat, binding=list(self.r._binding(s)),
                                       last_ok=beat["at"], last_mono=1000, last_cost=0,
                                       at=114, phase="permissions", code="timeout",
                                       outcome="retry", failures=1)
        self.now, self.mono = 114, 1014
        self.r.monotonic = lambda: self.mono

    def test_controller_wait_never_renews_last_ok_when_clock_stalls(self):
        self.approve(plan=LONG_WATCH)
        with self.assertRaisesRegex(Blocked, "window"), self.r.guard():
            self.pending_recovery()

            def wait(seconds):
                self.mono += seconds
                self.assertLessEqual(self.mono, 1090)

            with patch("audit.remote_rental.time.sleep", wait), \
                    patch.object(self.provider, "instance", side_effect=AssertionError):
                self.r.destination("host", 22, "root")
        self.assertAlmostEqual(self.mono, 1090)
        self.assertEqual(self.fake.calls, ["create", "stop"])

    def test_controller_rejects_replaced_or_unverified_heartbeat(self):
        self.approve(plan=LONG_WATCH)
        with self.r.guard():
            self.pending_recovery()
            with self.r.locked() as state:
                pending = deepcopy(state)
            for change in ("pid", "nonce", "account", "session", "generation", "deadline",
                           "price", "limits", "cost", "last_ok", "failed", "late", "pending"):
                def replace_watch(seconds):
                    with self.restart().locked() as s:
                        r = s["watch_recovery"]
                        if change == "late":
                            self.mono = 1090
                        s["watch"] = dict(r["previous_watch"], at=self.now)
                        r.update(outcome="recovered", ended=self.now)
                        if change in ("pid", "nonce"):
                            s["watch"][change] = 12345 if change == "pid" else "different"
                        elif change in ("session", "account", "pending"):
                            s[change] = "other"
                        elif change in ("generation", "deadline"):
                            s[change] += 1
                        elif change == "price":
                            s["price"]["running_kop_h"] -= 1
                        elif change == "limits":
                            s["quote"]["plan"]["budget_kop"] += 1
                        elif change == "cost":
                            s["cost_kop"] = 90
                        elif change == "last_ok":
                            r["last_ok"] += 1
                        elif change == "failed":
                            r["outcome"] = "failed"

                with self.subTest(change=change), patch("audit.remote_rental.time.sleep", replace_watch), \
                        patch.object(self.provider, "instance", side_effect=AssertionError), \
                        self.assertRaises(Blocked):
                    self.r.destination("host", 22, "root")
                with self.r.locked() as s:
                    s.clear()
                    s.update(deepcopy(pending))
                self.mono = 1014
            self.assertEqual(self.fake.calls, ["create"])

    def test_controller_cancel_during_wait_has_priority(self):
        self.approve()
        with self.assertRaises(Blocked), self.r.guard():
            self.pending_recovery()
            with patch("audit.remote_rental.time.sleep", side_effect=lambda _: self.restart().finish("cancel")):
                self.r.destination("host", 22, "root")
        with self.r.locked() as state:
            self.assertEqual(state["reason"], "cancel")
        self.assertEqual(self.fake.calls, ["create", "stop"])

    def test_unproven_missing_monitor_at_init_does_not_wait(self):
        self.approve()
        self.pending_recovery()
        with self.r.locked() as s:
            del s["watch_recovery"]["previous_watch"]
        with patch("audit.remote_rental.time.sleep", side_effect=AssertionError), \
                self.assertRaises(Blocked), self.r.guard():
            self.fail("unverified guard")
        self.assertEqual(self.fake.calls, ["create", "stop"])

    def test_controller_deadline_preempts_wait(self):
        self.approve(plan=replace(P, work_s=8))
        with self.assertRaisesRegex(Blocked, "deadline"), self.r.guard():
            self.pending_recovery()
            with patch("audit.remote_rental.time.sleep", side_effect=AssertionError):
                self.r.destination("host", 22, "root")
        self.assertEqual(self.fake.calls, ["create", "stop"])

    def test_destination_refreshes_cost_after_second_reservation(self):
        self.approve()
        other = self.restart()
        other.gpu = GPU(self.fake, prefix_matches=lambda value: value == "fixture")
        with self.r.guard():
            target = self.r.destination("host", 22, "root")
            for _ in range(2):
                limits = self.r.installation_limits(target, 100, 5)
                self.r.installation_limits(target, 100, 5, reserve=limits)

            def update(n):
                if n == 1:
                    self.fake.nodes[0]["cost_so_far_kop"] = 12
                    other.reconcile()
                    self.fake.nodes[0]["cost_so_far_kop"] = 13

            with self.destination_race(update) as reads:
                self.assertEqual(self.r.destination("host", 22, "root"), target)
                self.assertEqual(reads.call_count, 2)
            with self.r.locked() as state:
                self.assertEqual(state["cost_kop"], 13)
                self.assertEqual(state["installation"]["bytes"], 200)
                self.assertEqual(state["deadline"], 100 + P.duration)
            self.assertEqual(self.fake.calls, ["create"])
        self.assertEqual(self.fake.calls, ["create", "stop"])

    def test_destination_persistent_cost_conflict_is_bounded(self):
        self.approve()

        def update(n):
            self.fake.nodes[0]["cost_so_far_kop"] = n
            with self.restart().locked() as state:
                state["cost_kop"] = n

        with self.assertRaises(StaleObservation), self.r.guard():
            with self.destination_race(update) as reads:
                self.r.destination("host", 22, "root")
        self.assertEqual(reads.call_count, 2)
        self.assertEqual(self.fake.calls, ["create", "stop"])

    def test_destination_does_not_follow_new_session_or_changed_limits(self):
        self.approve()
        with self.r.guard():
            with self.r.locked() as state:
                original = deepcopy(state)
            for change in (dict(session="new", claimed="new"), dict(generation=2),
                           dict(deadline=999), dict(pending="stop"), dict(reason="cancel"),
                           dict(installation={"bytes": 1}), dict(compatible=False),
                           dict(watch=dict(original["watch"], pid=12345)),
                           dict(price=dict(original["price"], running_kop_h=604)),
                           dict(quote=dict(original["quote"], plan=dict(P.terms(), budget_kop=101))),
                           dict(cost_kop=90)):
                def update(n):
                    with self.restart().locked() as state:
                        state["cost_kop"] = 1
                        state.update(change)

                with self.subTest(change=change), self.destination_race(update) as reads:
                    with self.assertRaises(Blocked):
                        self.r.destination("host", 22, "root")
                    self.assertEqual(reads.call_count, 1)
                with self.r.locked() as state:
                    state.clear()
                    state.update(original)

    def test_destination_rechecks_permissions_before_retry(self):
        self.approve()

        def revoke(n):
            with self.restart().locked() as state:
                state["cost_kop"] = 1
            self.fake.scopes.remove("instances:write")

        with self.assertRaisesRegex(Blocked, "permissions"), self.r.guard():
            with self.destination_race(revoke) as reads:
                self.r.destination("host", 22, "root")
        self.assertEqual(reads.call_count, 1)
        self.assertEqual(self.fake.calls, ["create", "stop"])

    def test_destination_deadline_during_retry(self):
        self.approve()

        def advance(n):
            if n == 1:
                self.fake.nodes[0]["cost_so_far_kop"] = 1
                with self.restart().locked() as state:
                    state["cost_kop"] = 1
            else:
                self.now += P.duration - P.stop_s
                with self.restart().locked() as state:
                    state["watch"]["at"] = self.now

        with self.assertRaises(Blocked), self.r.guard():
            with self.destination_race(advance) as reads:
                self.r.destination("host", 22, "root")
        self.assertEqual(reads.call_count, 2)
        with self.r.locked() as state:
            self.assertEqual(state["deadline"], 100 + P.duration)
        self.assertEqual(self.fake.calls, ["create", "stop"])

    def test_destination_cancel_during_read_does_not_repeat_stop(self):
        self.approve()
        other = self.restart()
        other.gpu = GPU(self.fake, prefix_matches=lambda value: value == "fixture")
        with self.assertRaises(Blocked), self.r.guard():
            with self.destination_race(lambda n: other.finish("cancel")) as reads:
                self.r.destination("host", 22, "root")
        self.assertEqual(reads.call_count, 1)
        self.assertEqual(self.fake.calls, ["create", "stop"])
        with self.r.locked() as state:
            self.assertEqual((state["reason"], state["status"]), ("cancel", "stopped"))

    def test_destination_rechecks_fresh_node_after_cost_race(self):
        self.approve()
        with self.r.guard():
            original = deepcopy(self.fake.nodes[0])
            for change in (dict(ssh=dict(original["ssh"], host="other")),
                           dict(price=dict(original["price"], stopped_kop_h=11)),
                           dict(desired_state="stopped"), dict(disk_gb=99),
                           dict(cost_so_far_kop=90), dict(cost_so_far_kop=0)):
                def update(n):
                    if n == 1:
                        with self.restart().locked() as state:
                            state["cost_kop"] = 1
                        self.fake.nodes[0].update(change)

                with self.subTest(change=change), self.destination_race(update) as reads:
                    with self.assertRaises(Blocked):
                        self.r.destination("host", 22, "root")
                    self.assertEqual(reads.call_count, 2)
                self.fake.nodes[0] = deepcopy(original)
                with self.r.locked() as state:
                    state["cost_kop"] = 0

    def test_cancel_lost_stop(self):
        self.approve()
        self.fake.lose = "stop"
        with self.assertRaisesRegex(Blocked, "Stop unknown"):
            self.r.finish("cancel")
        self.assertEqual(self.restart().tick()["status"], "stopped")
        self.assertEqual(self.fake.calls, ["create", "stop"])

    def test_budget(self):
        self.approve()
        self.fake.nodes[0]["cost_so_far_kop"] = 80
        self.assertEqual(self.r.tick()["reason"], "budget")

    def test_ordinary_heartbeat_valid_at_25_seconds(self):
        self.now += 25
        self.approve()
        self.assertEqual(self.fake.calls, ["create"])

    def test_watch_required(self):
        self.now += 25.001
        self.r.tick()
        with self.assertRaisesRegex(Blocked, "watch"):
            self.approve()
        self.assertFalse(self.fake.calls)

    def test_watch_dead_or_same_process(self):
        self.r._watch_cycle("nonce")
        with self.assertRaisesRegex(Blocked, "watch"):
            self.approve()
        with patch("audit.remote_rental.os.getpid", return_value=999999):
            self.r._watch_cycle("unlocked")
        with self.assertRaisesRegex(Blocked, "watch"):
            self.approve()
        self.assertFalse(self.fake.calls)

    def test_watch_minute(self):
        t = self.r.terms("create", replace(P, work_s=180, budget_kop=500))
        self.r.apply(t, "create " + digest(t))

        def wait(seconds):
            self.assertEqual(seconds, 8)
            self.now += seconds
            if self.now >= 160:
                raise KeyboardInterrupt

        with patch.object(self.provider, "send", wraps=self.fake) as send, \
                patch("audit.remote_rental.time.sleep", wait), self.assertRaises(KeyboardInterrupt):
            self.r._watch_loop("nonce")
        self.assertEqual(send.call_count, 8 * 6)  # cycles at 0, 8, ..., 56
        self.assertEqual(self.fake.calls, ["create"])

    def test_shorter_pause_does_not_spend_stop_margin(self):
        state = self.approve()
        boundary = state["deadline"] - P.stop_s - 10
        self.assertIsNone(self.r._stop_reason(state, boundary - 1))
        self.assertEqual(self.r._stop_reason(state, boundary), "deadline")
        self.now = boundary - 1
        self.assertFalse(self.r._read_budget()())

    def test_cancel_during_status(self):
        self.approve()
        entered, release = Event(), Event()
        other = Rental(GPU(self.fake), self.r.path, lambda: self.now)

        def slow(node):
            old = deepcopy(self.provider.instance(node))
            entered.set()
            self.assertTrue(release.wait(5))
            return old

        with patch.object(other.gpu, "instance", slow), ThreadPoolExecutor(1) as pool:
            future = pool.submit(other.reconcile)
            try:
                self.assertTrue(entered.wait(2))
                self.r.finish("cancel")
                with self.restart().locked() as state:
                    self.assertEqual((state["reason"], state["status"]), ("cancel", "stopped"))
            finally:
                release.set()
            with self.assertRaisesRegex(Blocked, "Stale"):
                future.result()
        self.assertEqual(self.restart().reconcile()["status"], "stopped")

    def test_watch_429_backs_off(self):
        self.approve()
        def limited(*args):
            raise HTTPError("fixture", 429, "limited", {}, BytesIO())
        with patch.object(self.provider, "check", limited), \
                patch("audit.remote_rental.time.sleep", side_effect=KeyboardInterrupt) as sleep, \
                self.assertRaises(KeyboardInterrupt):
            self.r._watch_loop("nonce")
        sleep.assert_called_once_with(20)
        self.assertEqual(self.fake.calls, ["create", "stop"])
        self.assertNotIn("watch", self.r.reconcile())

    def test_invalid_watch_permissions_and_account(self):
        self.fake.scopes.remove("instances:write")
        with self.assertRaises(Blocked):
            self.r._watch_cycle("nonce")
        self.fake.scopes.append("instances:write")
        with self.assertRaisesRegex(Blocked, "watch"):
            self.approve()
        with patch("audit.remote_rental.os.getpid", return_value=999999):
            self.r._watch_cycle("nonce")
        self.fake.account = "other"
        with self.assertRaisesRegex(Blocked, "watch"):
            self.approve()

    def test_stop_retry_only_if_confirmed_running(self):
        self.approve()
        self.fake.lose = "before"
        with self.assertRaises(Blocked):
            self.r.finish("cancel")
        self.r.tick()
        self.now += 3
        self.fake.nodes[0]["desired_state"] = "stopped"
        self.r.tick()
        self.assertEqual(self.fake.calls, ["create", "stop"])
        self.fake.nodes[0]["desired_state"] = "running"
        self.fake.lose = None
        self.assertEqual(self.restart().tick()["status"], "stopped")
        self.assertEqual(self.fake.calls, ["create", "stop", "stop"])

    def test_rate_limit_backoff_capped_and_identity_rechecked(self):
        self.approve()
        self.fake.lose = "429"
        for delay in (2, 4, 8, 16, 30, 30):
            with self.assertRaisesRegex(Blocked, "Stop unknown"):
                self.r.finish("cancel")
            self.assertEqual(self.r.reconcile()["retry_after"], self.now + delay)
            self.now += delay
        self.fake.nodes[0]["id"] = "foreign"
        with self.assertRaises(Blocked):
            self.r.tick()
        self.assertEqual(self.fake.calls.count("stop"), 6)

    def test_bad_tariff_or_cost_and_deadline(self):
        self.approve()
        self.fake.nodes[0]["price"] = None
        self.fake.nodes[0]["cost_so_far_kop"] = "bad"
        self.now += P.duration
        self.assertEqual(self.r.tick()["reason"], "deadline")
        self.assertEqual(self.fake.calls, ["create", "stop"])

    def test_configuration_mismatch_still_stops(self):
        self.approve()
        self.fake.nodes[0]["country"] = "XX"
        self.assertEqual(self.r.tick()["reason"], "configuration")
        self.assertEqual(self.fake.calls, ["create", "stop"])

    def test_billing_unknown(self):
        self.approve()
        self.fake.nodes[0]["price"] = {}
        self.assertEqual(self.r.tick()["reason"], "billing_unknown")
        self.assertEqual(self.fake.calls, ["create", "stop"])

    def test_stopped_foreign_billing_never_becomes_rubles(self):
        self.approve()
        node = self.fake.nodes[0]
        node["cost_so_far_kop"] = 30
        self.r.reconcile()
        node.update(status="stopped", desired_state="stopped", cost_so_far_kop=999)
        for change in (dict(currency="USD"), dict(currency=None), dict(country="XX")):
            with self.subTest(change=change), patch.dict(node, change):
                state = self.r.reconcile()
                self.assertEqual(state["status"], "stopped")
                self.assertFalse(state["compatible"])
                self.assertTrue(state["billing_unverified"])
                self.assertEqual(state["cost_kop"], 30)
                self.assertIsNone(state["disk_kop_h"])
                self.assertIsNone(state["disk_kop_day"])
        node["cost_so_far_kop"] = 31
        verified = self.r.reconcile()
        self.assertTrue(verified["compatible"])
        self.assertEqual((verified["currency"], verified["cost_kop"]), ("RUB", 31))
        self.assertNotIn("billing_unverified", verified)
        self.assertEqual(self.fake.calls, ["create"])

    def test_monitor_failure_stops(self):
        self.approve()
        self.fake.scopes.clear()
        with self.assertRaises(Blocked):
            self.r._watch_cycle("nonce")
        self.assertEqual(self.fake.calls, ["create", "stop"])
        self.assertNotIn("watch", self.r.reconcile())

    def test_late_tick_error_cannot_stop_next_generation(self):
        self.approve(plan=RESTARTABLE)
        other = self.restart()
        other.gpu = GPU(self.fake, prefix_matches=lambda value: value == "fixture")
        entered, release = Event(), Event()

        def delayed(node):
            entered.set()
            release.wait(3)
            raise OSError("old observation")

        with patch.object(self.provider, "instance", delayed), ThreadPoolExecutor(1) as pool:
            tick = pool.submit(self.r.tick)
            try:
                self.assertTrue(entered.wait(2))
                other.finish("complete")
                terms = other.terms("start")
                new = other.apply(terms, "start " + digest(terms))
            finally:
                release.set()
            with self.assertRaises(StaleObservation):
                tick.result(2)
        with self.r.locked() as state:
            self.assertEqual(state, new)
            self.assertEqual(state["generation"], 2)
            self.assertIn("watch", state)
        self.assertEqual(self.fake.calls, ["create", "stop", "start"])

    def test_guard_rejects_restarted_same_id_before_claim(self):
        initial = self.approve(plan=RESTARTABLE)
        expected = Rental._binding(initial)
        self.r.finish("complete")
        new = self.approve("start")
        self.assertEqual(new["id"], initial["id"])
        self.assertNotEqual(new["generation"], initial["generation"])
        with patch.object(self.r, "_claim") as claim, patch.object(self.r, "finish") as stop:
            with self.assertRaises(StaleObservation), self.r.guard(expected=expected):
                self.fail("stale driver entered guard")
            claim.assert_not_called()
            stop.assert_not_called()
        with self.r.locked() as current:
            self.assertEqual(current, new)
        self.assertEqual(self.fake.calls, ["create", "stop", "start"])

    def test_guard_checks_binding_again_before_claim_commit(self):
        expected = Rental._binding(self.approve(plan=RESTARTABLE))
        other = self.restart()
        reconcile = self.r.reconcile
        new = {}

        def race(**kwargs):
            observed = reconcile(**kwargs)
            other.finish("complete")
            terms = other.terms("start")
            new.update(other.apply(terms, "start " + digest(terms)))
            return observed

        with patch.object(self.r, "reconcile", side_effect=race), \
                self.assertRaises(StaleObservation), self.r.guard(expected=expected):
            self.fail("claim crossed generations")
        with self.r.locked() as current:
            self.assertEqual(current, new)
        self.assertEqual(self.fake.calls, ["create", "stop", "start"])

    def first_guard_lock_failure(self, expected, race=None):
        lock = self.r.locked
        def fail_once():
            first.side_effect = lock
            if race:
                race()
            raise sqlite3.OperationalError("first lock busy")

        with patch.object(self.r, "locked", side_effect=fail_once) as first, \
                patch.object(self.r, "_claim") as claim, \
                self.assertRaisesRegex(sqlite3.OperationalError, "first lock busy"), \
                self.r.guard(expected=expected):
            self.fail("guard body entered")
        claim.assert_not_called()

    def test_guard_first_lock_failure_stops_expected_only(self):
        state = self.approve()
        self.first_guard_lock_failure(None)
        self.assertEqual(self.fake.calls, ["create"])
        self.first_guard_lock_failure(Rental._binding(state))
        with self.r.locked() as current:
            self.assertEqual((current["status"], current["reason"]), ("stopped", "failure"))
        self.assertEqual(self.fake.calls, ["create", "stop"])

    def test_guard_first_lock_failure_respects_competing_claim(self):
        expected = Rental._binding(self.approve())
        other = self.restart()
        self.first_guard_lock_failure(expected, lambda: other._claim(expected))
        with self.r.locked() as current:
            self.assertEqual(current["claimed"], expected[1])
            self.assertIsNone(current["reason"])
        self.assertEqual(self.fake.calls, ["create"])

    def test_guard_first_lock_failure_respects_restarted_same_id(self):
        expected = Rental._binding(self.approve(plan=RESTARTABLE))
        other = self.restart()
        def restart():
            other.finish("complete")
            terms = other.terms("start")
            other.apply(terms, "start " + digest(terms))
        self.first_guard_lock_failure(expected, restart)
        with self.r.locked() as current:
            self.assertEqual(current["id"], expected[3])
            self.assertNotEqual(current["generation"], expected[2])
            self.assertIsNone(current["reason"])
            self.assertEqual(current["status"], "running")
        self.assertEqual(self.fake.calls, ["create", "stop", "start"])

    def test_sqlite_failure_before_claim_stops_unclaimed_session(self):
        self.approve()
        with patch.object(self.r, "_claim", side_effect=sqlite3.OperationalError("busy")), \
                self.assertRaises(sqlite3.OperationalError), self.r.guard():
            self.fail("no claim")
        self.assertEqual(self.fake.calls, ["create", "stop"])

    def test_sqlite_failure_loses_race_to_other_claimant(self):
        self.approve()
        other = self.restart()

        def failed(binding):
            other._claim(binding)
            raise sqlite3.OperationalError("busy")

        with patch.object(self.r, "_claim", failed), self.assertRaises(sqlite3.OperationalError), self.r.guard():
            self.fail("no claim")
        with other.locked() as s:
            self.assertEqual(s["claimed"], s["session"])
            self.assertIsNone(s["reason"])
        self.assertEqual(self.fake.calls, ["create"])

    def test_cumulative_cost_cannot_decrease_or_reset_on_bad_read(self):
        self.approve()
        self.fake.nodes[0]["cost_so_far_kop"] = 30
        self.r.reconcile()
        for value in (1, None, False, 2):
            self.fake.nodes[0]["cost_so_far_kop"] = value
            state = self.restart().reconcile()
            self.assertEqual(state["cost_kop"], 30)
            self.assertEqual(self.r._stop_reason(state, self.now), "billing_unknown")
        self.assertEqual(self.r.tick()["cost_kop"], 30)
        self.assertEqual(self.fake.calls, ["create", "stop"])

    def test_stalled_reads_share_deadline_and_leave_stop_lane_free(self):
        self.approve()
        release, entered, finished = Event(), Event(), Event()
        stalled = []

        def send(path, *args):
            if path != "/mcp" and transport._lane.get() is not transport._stop:
                stalled.append(path)
                entered.set()
                try:
                    release.wait(3)
                finally:
                    finished.set()
            return self.fake(path, *args)

        serial = BoundedSemaphore(1)
        gpu = GPU(send)
        try:
            with patch.object(self.provider, "send", send), observation(.1):
                token = transport._lane.set(serial)
                try:
                    with self.assertRaises(TimeoutError):
                        gpu.account()
                    self.assertTrue(entered.is_set())
                    self.assertFalse(finished.is_set())
                    with self.assertRaises(TimeoutError):
                        gpu.instance("n")
                    self.assertEqual(stalled, ["/api/v1/me"])
                    self.assertEqual(self.r.finish("cancel")["status"], "stopped")
                    self.assertFalse(finished.is_set())
                finally:
                    transport._lane.reset(token)
        finally:
            release.set()
        self.assertTrue(finished.wait(2))
        self.assertEqual(self.fake.calls, ["create", "stop"])

    def test_hung_permissions_are_bounded_and_do_not_queue(self):
        self.approve()
        release, all_started = Event(), Event()
        started = []

        def hung():
            started.append(1)
            if len(started) == 4:
                all_started.set()
            release.wait(3)

        with patch.object(transport, "_permissions", BoundedSemaphore(4)):
            try:
                with observation(.2), self.assertRaises(TimeoutError):
                    self.provider._permissions([hung]*4)
                self.assertTrue(all_started.is_set())
                with self.assertRaisesRegex(TimeoutError, "capacity"):
                    self.provider._permissions([hung])
                self.assertEqual(len(started), 4)
                self.assertEqual(self.r.finish("cancel")["status"], "stopped")
            finally:
                release.set()
        self.assertEqual(self.fake.calls, ["create", "stop"])

    def test_slow_instance_does_not_get_a_new_deadline_or_publish_late_cost(self):
        state = self.approve()
        release, finished = Event(), Event()
        now = [100.]

        def delayed(path, *args):
            if path == "/api/v1/me":
                now[0] += 7.9
            else:
                release.wait(3)
                finished.set()
            return self.fake(path, *args)

        self.fake.nodes[0]["cost_so_far_kop"] = 15
        try:
            with patch.object(transport, "monotonic", lambda: now[0]), \
                    patch.object(self.provider, "send", delayed), self.assertRaises(TimeoutError):
                self.r.reconcile()
            self.assertFalse(finished.is_set())
        finally:
            release.set()
        self.assertTrue(finished.wait(2))
        with self.r.locked() as current:
            self.assertEqual(current, state)

    def test_watch_stale_during_retry_preserves_original_anchor(self):
        self.active_watch(LONG_WATCH, age=8)
        other = self.restart()
        other.gpu = GPU(self.fake, prefix_matches=lambda value: value == "fixture")

        def conflict(n):
            self.fake.nodes[0]["cost_so_far_kop"] = n
            other.reconcile()

        with self.destination_race(conflict):
            with self.assertRaises(StaleObservation):
                self.r._watch_cycle("nonce")
            self.now += 16
            self.mono += 16
            with self.assertRaises(StaleObservation):
                self.r._watch_cycle("nonce")
        with self.r.locked() as s:
            self.assertEqual(s["watch_recovery"]["last_ok"], 100)
            self.assertNotIn("watch", s)
        self.now = 190
        self.mono = 1090
        with self.assertRaisesRegex(Blocked, "window"):
            self.r._watch_cycle("nonce")
        with self.r.locked() as s:
            self.assertNotIn("watch", s)
            self.assertEqual(s["watch_recovery"]["outcome"], "window")
        self.assertEqual(self.fake.calls, ["create", "stop"])

    def continuous_cost_conflict(self, anchored):
        if anchored:
            self.active_watch(LONG_WATCH, age=8)
            boundary = 190
        else:
            state = self.approve()
            self.assertIsNone(self.r._last_watch)
            boundary = state["deadline"] - P.stop_s - 10
            self.now = boundary - 5
            self.mono = 1000
        reads = []
        def conflict(n):
            with self.restart().locked() as s:
                reads.append((s.get("reason"), s.get("pending")))
                s["cost_kop"] += 1
            self.fake.nodes[0]["cost_so_far_kop"] = n
            self.now += 1
            self.mono += 1

        with self.destination_race(conflict):
            while self.now < boundary:
                with self.assertRaises(StaleObservation):
                    self.r._watch_cycle("nonce")
                if anchored and self.now < boundary:
                    self.assertEqual(self.r._last_watch.wall, 100)
            self.assertEqual(self.fake.calls, ["create", "stop"])
            self.assertEqual(self.fake.nodes[0]["status"], "stopped")
            reason = "monitor_failure" if anchored else "deadline"
            self.assertEqual(reads[-2:], [(reason, None), (reason, "stop")])
            # Even the post-Stop GET lost the race. Never import its stale facts.
            with self.r.locked() as current:
                self.assertEqual(current["cost_kop"], len(reads))
                self.assertEqual((current["status"], current["pending"]), ("unknown", "stop"))
            self.now += P.duration
            self.mono += P.duration
            self.r._watch_cycle("nonce")
            self.assertEqual(self.fake.calls, ["create", "stop"])
        self.assertEqual(self.r.reconcile()["status"], "stopped")

    def test_continuous_stale_conflicts_cannot_extend_window(self):
        self.continuous_cost_conflict(True)

    def test_continuous_stale_conflicts_without_anchor_still_stop(self):
        self.continuous_cost_conflict(False)

    def test_tick_discards_stale_read_but_honors_current_deadline(self):
        state = self.approve()
        self.now = state["deadline"] - P.stop_s - 11
        def conflict(n):
            with self.restart().locked() as current:
                current["cost_kop"] = n
            self.now += 1
        with self.destination_race(conflict), self.assertRaises(StaleObservation):
            self.r.tick()
        with self.r.locked() as current:
            self.assertEqual((current["reason"], current["pending"], current["cost_kop"]),
                             ("deadline", "stop", 3))
        self.assertEqual(self.fake.calls, ["create", "stop"])

    def test_cost_race_does_not_hide_other_stop_conflicts(self):
        self.approve()
        with self.r.locked() as s:
            original = s.copy()
        for change in (dict(account="other"), dict(name="foreign"), dict(id="other"),
                       dict(session="new"), dict(generation=2), dict(pending="destroy"),
                       dict(reason="cancel"), dict(claimed=original["session"]), dict(price={})):
            def race(_):
                with self.restart().locked() as s:
                    s.update(change, cost_kop=1)
            with self.subTest(change=change), self.destination_race(race), self.assertRaises(StaleObservation):
                self.r.finish("deadline")
            with self.r.locked() as s:
                s.clear()
                s.update(original)
        self.assertEqual(self.fake.calls, ["create"])

    def fail_me(self, failures):
        calls = []

        def send(path, *args):
            if path == "/api/v1/me":
                calls.append(path)
                if len(calls) in failures:
                    raise URLError(ssl.SSLEOFError(8, "UNEXPECTED_EOF_WHILE_READING private-marker"))
            return self.fake(path, *args)
        self.enterContext(patch.object(self.provider, "send", send))
        return calls

    def test_one_transient_me_failure_recovers(self):
        self.approve()
        calls = self.fail_me({1})
        with patch("audit.remote_rental.time.sleep", side_effect=AssertionError):
            self.assertEqual(self.r._watch_cycle("nonce")["status"], "running")
        self.assertEqual(len(calls), 3)  # two checks plus one retry
        self.assertEqual(self.fake.calls, ["create"])

    def active_watch(self, plan=P, cost=0, age=10):
        self.mono = 1000
        self.r.monotonic = lambda: self.mono
        terms = self.r.terms("create", plan)
        self.r.apply(terms, "create " + digest(terms))
        self.fake.nodes[0]["cost_so_far_kop"] = cost
        self.r._watch_cycle("nonce")
        self.mono += age
        self.now += age
        self.delays = []

        def wait(seconds):
            with self.restart().locked() as state:
                self.assertNotIn("watch", state)
                self.assertEqual(state["watch_recovery"]["last_ok"], 100)
            self.delays.append(seconds)
            self.now += seconds
            self.mono += seconds
        return self.enterContext(patch("audit.remote_rental.time.sleep", side_effect=wait))

    def timed_reads(self, durations):
        """Drive the production timeout branch without transport, credentials or sleep."""
        reads = []
        durations = iter(durations)

        context = ContextVar("fixture")
        context.set("watch")
        batch = []

        def advance():
            elapsed = max(batch)
            batch.clear()
            self.now += elapsed
            self.mono += elapsed

        overlap = Barrier(4, action=advance, timeout=2)

        def send(path, *args, timeout=None):
            if timeout is not None and transport._lane.get() is not transport._stop:
                self.assertEqual(context.get(), "watch")
                reads.append((path, timeout))
                elapsed = min(next(durations), timeout)
                if transport._lane.get() is transport._permissions:
                    batch.append(elapsed)
                    overlap.wait()
                else:
                    self.now += elapsed
                    self.mono += elapsed
                if elapsed == timeout:
                    raise TimeoutError
            return self.fake(path, *args)

        self.enterContext(patch("audit.remote_rental_gpu.os", environ={}))
        self.enterContext(patch("audit.remote_rental_gpu.monotonic", lambda: self.mono))
        self.enterContext(patch("audit.remote_rental_gpu.request", send))
        self.enterContext(patch.object(self.provider, "send", send))
        return reads

    def test_permissions_timeout_leaves_time_for_complete_retry(self):
        self.active_watch()
        # Generation 9: ~1.95 seconds before an 8-second permissions timeout.
        reads = self.timed_reads([.5, .5, .5, .45, 8, .5] + [.4]*6)
        self.assertEqual(self.r._watch_cycle("nonce")["status"], "running")
        self.assertEqual({path for path, _ in reads[2:6]},
                         {"/api/v1/api-keys", "/api/v1/me", "/mcp", "/api/v1/instances?status=active&limit=1"})
        self.assertEqual([timeout for _, timeout in reads[:6]], [4]*6)
        self.assertEqual([timeout for _, timeout in reads[6:]], [6]*6)
        self.assertEqual(reads[6][0], "/api/v1/me")
        self.assertEqual(self.delays, [1])
        self.assertEqual(self.fake.calls, ["create"])
        with self.r.locked() as state:
            recovery = state["watch_recovery"]
            self.assertEqual((recovery["phase"], recovery["code"], recovery["outcome"]),
                             ("permissions", "timeout", "recovered"))
            self.assertAlmostEqual(recovery["at"] - recovery["last_ok"], 15)
            self.assertAlmostEqual(state["watch"]["at"], 117.2)
            self.assertEqual(state["deadline"], 100 + P.duration)

    def test_healthy_reads_share_first_pass_budget(self):
        self.active_watch()
        reads = self.timed_reads([.5]*6)
        self.r._watch_cycle("nonce")
        self.assertEqual([timeout for _, timeout in reads], [4]*6)
        self.assertEqual(self.delays, [])
        with self.r.locked() as state:
            self.assertNotIn("watch_recovery", state)
            self.assertEqual(state["watch"]["at"], 111.5)

    def test_eight_second_pause_allows_slow_permissions_without_retry(self):
        self.active_watch(age=8)
        reads = self.timed_reads([1.5, 1.5, 3.9, 1, 1, 1])
        self.r._watch_cycle("nonce")
        self.assertEqual([timeout for _, timeout in reads], [4]*6)
        self.assertEqual(self.delays, [])
        with self.r.locked() as state:
            self.assertNotIn("watch_recovery", state)
            self.assertAlmostEqual(state["watch"]["at"], 114.9)

    def test_permissions_share_observation_deadline_after_slow_gets(self):
        self.active_watch(age=16)
        reads = self.timed_reads([3, 3, 3, 1, 1, 1] + [.9]*6)
        self.r._watch_cycle("nonce")
        self.assertEqual([timeout for _, timeout in reads], [4, 4] + [2]*4 + [6]*6)
        self.assertEqual(self.delays, [1])
        with self.r.locked() as state:
            self.assertEqual(state["watch_recovery"]["at"], 124)
            self.assertAlmostEqual(state["watch"]["at"], 127.7)
            self.assertEqual(state["deadline"], 100 + P.duration)

    def test_upload_pressure_recovery_still_finishes_inside_window(self):
        self.active_watch(LONG_WATCH)
        reads = self.timed_reads([8, 8, 8] + [.9]*6)
        self.r._watch_cycle("nonce")
        self.assertEqual([t for _, t in reads], [4, 6, 8] + [8]*6)
        self.assertEqual(self.delays, [1, 4, 8])
        with self.r.locked() as state:
            self.assertEqual(state["watch_recovery"]["outcome"], "recovered")
            self.assertAlmostEqual(state["watch"]["at"], 143.7)
            self.assertEqual(state["deadline"], 100 + LONG_WATCH.duration)

    def delayed_retry(self, age):
        sleep = self.active_watch(LONG_WATCH)
        wait = sleep.side_effect

        def resume(seconds):
            wait(seconds)
            # A suspended monitor wakes late, still bound to the original success.
            self.now, self.mono = 100 + age, 1000 + age

        sleep.side_effect = resume

    def test_first_get_timeout_and_second_timeout_do_not_extend_window(self):
        self.delayed_retry(88.5)
        reads = self.timed_reads([8, 8])
        with self.assertRaisesRegex(Blocked, "window"):
            self.r._watch_cycle("nonce")
        self.assertEqual([timeout for _, timeout in reads], [4, 1.5])
        self.assertEqual(self.delays, [1])
        self.assertEqual(self.fake.calls, ["create", "stop"])
        with self.r.locked() as state:
            self.assertNotIn("watch", state)
            self.assertEqual(state["watch_recovery"]["outcome"], "window")
            self.assertEqual(state["monitor_failure"]["code"], "timeout")

    def test_retry_just_inside_window_can_publish_verified_heartbeat(self):
        self.delayed_retry(89)
        reads = self.timed_reads([8, .25, .25, .49, .25, .25, .25])
        self.r._watch_cycle("nonce")
        self.assertEqual([t for _, t in reads], [4, 1, .75] + [.5]*4)
        self.assertEqual(self.fake.calls, ["create"])
        with self.r.locked() as state:
            self.assertEqual(state["watch_recovery"]["outcome"], "recovered")
            self.assertAlmostEqual(state["watch"]["at"], 189.99)

    def test_late_initial_success_cannot_publish_heartbeat(self):
        self.active_watch(LONG_WATCH)
        check = self.provider.check

        def late():
            account = check()
            self.mono += 80
            return account

        with patch.object(self.provider, "check", late), self.assertRaisesRegex(Blocked, "window"):
            self.r._watch_cycle("nonce")
        self.assertEqual(self.delays, [])
        with self.r.locked() as state:
            self.assertNotIn("watch", state)
            self.assertEqual(state["reason"], "monitor_failure")
        self.assertEqual(self.fake.calls, ["create", "stop"])

    def test_late_instance_reply_cannot_commit_cost_before_retry(self):
        sleep = self.active_watch()
        wait = sleep.side_effect
        self.fake.nodes[0]["cost_so_far_kop"] = 15

        def delayed(n):
            if n == 1:
                self.mono += 12  # The entire initial observation has expired.

        def retry(seconds):
            with self.r.locked() as state:
                self.assertEqual(state["cost_kop"], 0)
                self.assertEqual(state["watch_recovery"]["phase"], "reconcile")
            self.fake.nodes[0]["cost_so_far_kop"] = 3
            wait(seconds)

        sleep.side_effect = retry
        with self.destination_race(delayed) as reads:
            self.r._watch_cycle("nonce")
        self.assertEqual(reads.call_count, 2)
        with self.r.locked() as state:
            self.assertEqual(state["cost_kop"], 3)
            self.assertEqual(state["watch_recovery"]["outcome"], "recovered")

    def test_watch_recovers_after_eof_and_reset(self):
        self.active_watch()
        errors = [ssl.SSLEOFError(), ConnectionResetError(), ssl.SSLEOFError()]

        def send(path, *args):
            if path == "/api/v1/api-keys" and errors:
                raise URLError(errors.pop(0))
            return self.fake(path, *args)

        with patch.object(self.provider, "send", send):
            self.r._watch_cycle("nonce")
        self.assertEqual(self.delays, [1, 4, 8])
        self.assertEqual(self.fake.calls, ["create"])
        with self.restart().locked() as state:
            self.assertEqual(state["watch"]["at"], 123)
            self.assertEqual(state["watch_recovery"]["outcome"], "recovered")
            self.assertEqual(state["watch_recovery"]["failures"], 3)
            self.assertIsNone(state["reason"])
            self.assertNotIn("monitor_failure", state)

    def test_window_does_not_slide_when_wall_clock_stalls(self):
        sleep = self.active_watch(LONG_WATCH)
        sleep.side_effect = lambda seconds: setattr(self, "mono", 1086)
        # The second backoff would reach exactly 90 seconds.
        self.fail_me({1, 2})
        with self.assertRaisesRegex(Blocked, "window"):
            self.r._watch_cycle("nonce")
        sleep.assert_called_once_with(1)
        self.assertEqual(self.fake.calls, ["create", "stop"])
        with self.restart().locked() as state:
            self.assertEqual(state["watch_recovery"]["outcome"], "window")
            self.assertEqual(state["monitor_failure"]["code"], "tls_eof")
            self.assertNotIn("private-marker", json.dumps(state))

    def long_loss_before_stop_dispatch(self):
        self.active_watch(LONG_WATCH)
        with patch.object(self.provider, "send", side_effect=URLError(ConnectionResetError())):
            with self.assertRaises(URLError):
                self.r._watch_cycle("nonce")
        self.assertEqual(self.delays, [1, 4, 8] + [10]*6)
        with self.restart().locked() as state:
            self.assertNotIn("watch", state)
            self.assertEqual(state["reason"], "monitor_failure")
            self.assertEqual(state["monitor_failure"]["code"], "connection_reset")
            self.assertEqual(state["watch_recovery"]["outcome"], "window")
            self.assertEqual(state["status"], "running")
            self.assertIsNone(state.get("pending"))
        self.assertEqual(self.fake.calls, ["create"])

    def test_long_loss_records_stop_before_connectivity_returns(self):
        self.long_loss_before_stop_dispatch()
        self.assertEqual(self.r._watch_cycle("nonce")["status"], "stopped")
        self.assertEqual(self.fake.calls, ["create", "stop"])

    def test_long_loss_reconciles_already_stopped_node_without_pending_stop(self):
        self.long_loss_before_stop_dispatch()
        self.fake.nodes[0].update(status="stopped", desired_state="stopped", cost_so_far_kop=17)
        self.r._watch_cycle("nonce")
        with self.restart().locked() as state:
            self.assertEqual((state["status"], state["observed"]), ("stopped", "stopped"))
            self.assertEqual(state["cost_kop"], 17)
            self.assertIsNone(state.get("pending"))
        self.assertEqual(self.fake.calls, ["create"])

    def test_recovery_account_mismatch_wins_over_parallel_timeout(self):
        self.active_watch(LONG_WATCH)
        permissions_started = Barrier(4, timeout=2)
        wrong_account = Event()
        account = self.provider.account

        def read_account():
            result = account()
            if result == "other":
                wrong_account.set()
            return result

        def send(path, *args, timeout=None):
            if transport._lane.get() is transport._permissions:
                permissions_started.wait()
                if path == "/api/v1/me":
                    return dict(id="other")
                if path == "/api/v1/api-keys":
                    self.assertTrue(wrong_account.wait(2))
                    raise TimeoutError
            elif path == "/api/v1/me" and not self.delays:
                raise TimeoutError
            return self.fake(path, *args)

        with patch.object(transport, "request", send), patch.object(self.provider, "send", send), \
                patch.object(self.provider, "account", read_account), patch.object(transport, "os", environ={}), \
                self.assertRaisesRegex(Blocked, "(?i)account"):
            self.r._watch_cycle("nonce")
        self.assertTrue(wrong_account.is_set())
        self.assertEqual(self.delays, [1])
        with self.restart().locked() as state:
            self.assertNotIn("watch", state)
            self.assertEqual(state["monitor_failure"]["code"], "verification")
            self.assertEqual(state["watch_recovery"]["outcome"], "failed")
        self.assertEqual(self.fake.calls, ["create", "stop"])

    def test_recovery_cannot_spend_deadline_reserve(self):
        sleep = self.active_watch(replace(P, work_s=10))
        reads = self.timed_reads([8])
        self.assertEqual(self.r._watch_cycle("nonce")["reason"], "deadline")
        self.assertEqual(reads, [("/api/v1/me", 4)])
        sleep.assert_not_called()
        self.assertEqual(self.fake.calls, ["create", "stop"])

    def test_recovery_cannot_spend_budget_reserve(self):
        sleep = self.active_watch(replace(P, stop_s=35), cost=68)
        reads = self.timed_reads([8])
        self.assertEqual(self.r._watch_cycle("nonce")["reason"], "budget")
        self.assertEqual(reads, [("/api/v1/me", 4)])
        sleep.assert_not_called()
        self.assertEqual(self.fake.calls, ["create", "stop"])

    def test_manual_cancel_during_backoff(self):
        sleep = self.active_watch()
        self.fail_me({1})
        sleep.side_effect = lambda seconds: self.restart().finish("cancel")
        result = self.r._watch_cycle("nonce")
        self.assertEqual((result["status"], result["reason"]), ("stopped", "cancel"))
        sleep.assert_called_once_with(1)
        self.assertEqual(self.fake.calls, ["create", "stop"])

    def test_recovery_rechecks_tariff(self):
        sleep = self.active_watch()
        self.fail_me({1})
        sleep.side_effect = lambda seconds: self.fake.nodes[0]["price"].update(running_kop_h=999)
        self.assertEqual(self.r._watch_cycle("nonce")["reason"], "tariff")
        self.assertEqual(self.fake.calls, ["create", "stop"])
        with self.restart().locked() as state:
            self.assertEqual(state["watch_recovery"]["outcome"], "tariff")

    def test_late_success_does_not_refresh_heartbeat(self):
        self.active_watch(LONG_WATCH)
        self.fail_me({1})
        check = self.provider.check

        def late():
            account = check()
            self.now += 79
            return account

        with patch.object(self.provider, "check", late), self.assertRaisesRegex(Blocked, "window"):
            self.r._watch_cycle("nonce")
        with self.restart().locked() as state:
            self.assertNotIn("watch", state)
            self.assertEqual(state["watch_recovery"]["outcome"], "window")
        self.assertEqual(self.fake.calls, ["create", "stop"])

    def test_no_grace_for_restarted_monitor(self):
        self.active_watch()
        self.fail_me({1, 2})
        restarted = self.restart()
        restarted.monotonic = self.r.monotonic
        with self.assertRaises(URLError):
            restarted._watch_cycle("nonce")
        self.assertEqual(self.delays, [])
        self.assertEqual(self.fake.calls, ["create", "stop"])

    def test_no_restart_approval_during_outage(self):
        sleep = self.active_watch(RESTARTABLE)
        self.fail_me({1})

        def cancel_and_restart(seconds):
            self.restart().finish("cancel")
            with self.assertRaisesRegex(Blocked, "watch"):
                self.approve("start")

        sleep.side_effect = cancel_and_restart
        self.assertEqual(self.r._watch_cycle("nonce")["status"], "stopped")
        self.assertEqual(self.fake.calls, ["create", "stop"])

    def test_permission_loss_after_eof_does_not_get_another_retry(self):
        sleep = self.active_watch()
        self.fail_me({1})
        sleep.side_effect = lambda seconds: self.fake.scopes.clear()
        with self.assertRaises(Blocked):
            self.r._watch_cycle("nonce")
        sleep.assert_called_once_with(1)
        with self.restart().locked() as state:
            self.assertEqual(state["monitor_failure"]["code"], "verification")
            self.assertEqual(state["watch_recovery"]["outcome"], "failed")
        self.assertEqual(self.fake.calls, ["create", "stop"])

    def test_lost_permission_is_not_transient(self):
        sleep = self.active_watch()
        self.fake.scopes.clear()
        with self.assertRaises(Blocked):
            self.r._watch_cycle("nonce")
        sleep.assert_not_called()
        self.assertEqual(self.fake.calls, ["create", "stop"])

    def test_changed_identity_is_not_transient(self):
        sleep = self.active_watch()
        self.fake.nodes[0]["id"] = "foreign"
        with self.assertRaises(Blocked):
            self.r._watch_cycle("nonce")
        sleep.assert_not_called()
        self.assertEqual(self.fake.calls, ["create"])

    def test_retry_shared_and_cause_redacted(self):
        self.approve()
        calls = self.fail_me({1, 3})
        with self.assertRaises(URLError):
            self.r._watch_cycle("nonce")
        self.assertEqual(len(calls), 5)  # 3 monitor reads, ownership before/after Stop
        self.assertEqual(self.fake.calls, ["create", "stop"])
        with self.restart().locked() as state:
            self.assertEqual(state["reason"], "monitor_failure")
            self.assertEqual(state["monitor_failure"],
                             dict(phase="permissions", code="tls_eof", at=self.now))
            self.assertNotIn("private-marker", json.dumps(state))

    def test_stop_and_deadline_do_not_retry_reads(self):
        self.approve()
        calls = self.fail_me({1, 2})
        self.now += P.duration - P.stop_s
        with self.assertRaises(URLError):
            self.r.tick()
        self.assertEqual(len(calls), 2)  # one observation, one mandatory ownership check
        with self.restart().locked() as state:
            self.assertEqual(state["monitor_failure"]["phase"], "reconcile")
            self.assertEqual(state["reason"], "monitor_failure")
        self.assertEqual(self.fake.calls, ["create"])
        self.assertEqual(self.r.tick()["status"], "stopped")

    def test_storage_overrun_still_stops(self):
        p, self.fake.offer, observed = pilot_rates()
        terms = self.r.terms("create", p)
        self.r.apply(terms, "create " + digest(terms))
        self.fake.nodes[0]["price"] = observed
        result = self.r.tick()
        self.assertEqual(result["reason"], "tariff")
        self.assertEqual(result["rate_delta"]["stopped_kop_h"], 331)
        self.assertEqual(result["disk_kop_day"], 13920)
        self.assertEqual(self.fake.calls, ["create", "stop"])

    def test_operator_limits_bound_to_confirmation_and_watch(self):
        p = replace(RESTARTABLE, max_running_kop_h=1100, max_stopped_kop_h=600, budget_kop=1000)
        terms = self.r.terms("create", p)
        confirmation = "create " + digest(terms)
        changed = deepcopy(terms)
        changed["quote"]["plan"]["max_stopped_kop_h"] += 1
        with self.assertRaises(Blocked):
            self.r.apply(changed, confirmation)
        with self.assertRaises(Blocked):
            self.r.apply(changed, "create " + digest(changed))
        self.assertFalse(self.fake.calls)
        self.r.apply(terms, confirmation)
        price = self.fake.nodes[0]["price"]
        price.update(running_kop_h=1100, stopped_kop_h=600)
        self.assertEqual(self.r.tick()["status"], "running")
        price["stopped_kop_h"] += 1
        self.assertEqual(self.r.tick()["reason"], "tariff")
        with self.assertRaises(Blocked):
            self.r.terms("start")
        price.update(running_kop_h=905, stopped_kop_h=580)
        restart = self.r.terms("start")
        self.assertEqual(restart["quote"]["running_kop_h"], 905)
        self.assertEqual(restart["quote"]["stopped_kop_h"], 580)
        with self.assertRaises(Blocked):
            self.r.apply(restart, confirmation)
        price["running_kop_h"] += 1
        with self.assertRaises(Blocked):
            self.r.apply(restart, "start " + digest(restart))
        self.assertEqual(self.fake.calls, ["create", "stop"])

    def test_running_cap_and_budget_enforced(self):
        p = replace(P, max_running_kop_h=1100, max_stopped_kop_h=600)
        with self.assertRaisesRegex(Blocked, "Budget"):
            self.r.terms("create", p)
        terms = self.r.terms("create", replace(p, budget_kop=1000))
        self.r.apply(terms, "create " + digest(terms))
        self.fake.nodes[0]["price"]["running_kop_h"] = 1101
        self.assertEqual(self.r.tick()["reason"], "tariff")
        self.assertEqual(self.fake.calls, ["create", "stop"])

    def test_cancel_async_start(self):
        self.approve(plan=RESTARTABLE)
        self.r.finish("complete")
        self.approve("start")
        self.fake.nodes[0].update(status="stopped", desired_state="running")
        self.assertEqual(self.r.reconcile()["status"], "unknown")
        self.r.finish("cancel")
        self.assertEqual(self.fake.calls, ["create", "stop", "start", "stop"])
