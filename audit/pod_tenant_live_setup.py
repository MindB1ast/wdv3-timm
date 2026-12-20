"""Operator-only sealed setup. Preparation is local; only the returned callable uses SSH.

Use immutable private staging. The caller owns Rental.guard and its final Stop.
The attempt marker beside the rental journal covers the entire rental binding.
"""
from copy import deepcopy
from hashlib import sha256
import json
import math
from pathlib import Path
from threading import Lock
import time

from manager.pod_client import canonical
from wdv3_server.contract import digest, is_hex, require
from wdv3_server.manifest import Original
from wdv3_server.receipts import Environment
from . import pod_tenant_attestation as attestation, pod_tenant_delivery as delivery
from . import pod_tenant_install_ssh as installer, pod_tenant_journal_ssh as remote
from . import pod_tenant_preflight as preflight
from . import remote_rental as rentals
from .pod_deploy_tenant import TenantPython
from .pod_session import Series, Window
from .pod_session_limits import exchange, portion_budget
from .remote_rental import identifier, number
from .remote_rental_gpu import observation


def budget(config, delivery_wire_bytes, journal_wire_bytes):
    """Series reservation, including command allowances, replies and lifecycle."""
    up, down = attestation.budget(config)
    for payload in (number(delivery_wire_bytes, 1) + delivery.BLOCK, 1,
                    number(journal_wire_bytes, 1)):
        sent, received = exchange(65536 + payload)
        up += sent
        down += received
    return up, down


def prepare(tenant, series, binding, transport, standalone, models, check, journals, *,
            initial, expected_series_sha256, approval, volume, uid,
            expected_binding_sha256, expected_environment_sha256,
            expected_launch_sha256, expected_directory, expected_journals_sha256,
            expected_journal_ids, expected_wire_bytes, slot_refs, prepare_deadline):
    """Supply independent operator pins, never values from peer replies.

    Pin series.approval(initial) independently. prepare_deadline is absolute
    monotonic. Inside the caller's rental.guard(expected=Rental._binding(initial))
    invoke run(rental=rental, instance_id=<yielded ID>, deadline=<Unix cutoff>).
    Propagate failures through the guard. Returns only a fresh observation.
    """
    require(type(tenant) is TenantPython and type(series) is Series
            and type(series.portions) is tuple and series.portions
            and type(approval) is dict and type(binding) is dict
            and type(uid) is int and 0 < uid < 2**32 - 1
            and type(slot_refs) is tuple and type(expected_journal_ids) is tuple
            and type(expected_wire_bytes) is int and expected_wire_bytes > 0
            and all(is_hex(pin, 64) for pin in (expected_binding_sha256,
                    expected_environment_sha256, expected_launch_sha256, expected_journals_sha256)))
    initial = deepcopy(initial)
    anchor = rentals.Rental._binding(initial)
    require(all(anchor) and series.preview is None and is_hex(expected_series_sha256, 64)
            and series.approval(initial) == expected_series_sha256
            and digest(dict(instance_id=initial["id"], session=initial["session"],
                            generation=initial["generation"], deadline=initial["deadline"])) == expected_binding_sha256)
    quote = rentals.Plan(**initial["quote"]["plan"])
    series.validate(quote, initial["deadline"] - quote.stop_s - rentals.STOP_MARGIN)
    number(series.setup_s, 15)
    require(binding.keys() == {"instance_id", "session", "generation", "deadline"}
            and identifier(binding["instance_id"]) and is_hex(binding["session"])
            and number(binding["generation"], 1) and type(binding["deadline"]) in (int, float)
            and math.isfinite(binding["deadline"]) and tenant._config["deadline"] < binding["deadline"])
    release = approval.copy()
    destination, pins = installer._binding(transport, **release)
    node, receiver, code, weights, checker, manifest = pins
    root = destination + "/root"
    attestation.sealed_request_bound(root=root, state=expected_directory, volume=volume, node=node)
    publication = dict(expected_directory=expected_directory, expected_launch_sha256=expected_launch_sha256,
                       expected_journals_sha256=expected_journals_sha256,
                       expected_journal_ids=expected_journal_ids, slot_refs=slot_refs)
    inputs = tuple(Path(p).absolute() for p in (standalone, models, check))
    directory = Path(journals).absolute()
    plans = tuple(p.plan for p in series.portions)

    def current(live):
        require(type(live) is dict and digest(live) == digest(binding) == expected_binding_sha256
                and not tenant._attempted and tenant.root == root and tenant.installation == code
                and type(tenant.environment) is Environment and tenant.environment.node == node
                and tenant.environment.commitment == expected_environment_sha256
                and tenant.environment.ssh_user == transport.user and transport.api_port == 8189
                and approval == release and installer._binding(transport, **release) == (destination, pins)
                and transport.identity.is_file()
                and digest(tenant._checked_manifest(series)) == expected_launch_sha256
                and tenant._config["directory"] == expected_directory
                and tuple(p.ref for p in series.portions) == slot_refs
                and tuple(p.session.journal_id for p in series.portions) == expected_journal_ids)

    def verify_journals():
        prepared = remote.journals.verify(directory, plans, expected_manifest_sha256=expected_journals_sha256)
        files = json.loads(prepared.manifest)["files"]
        require(prepared.journal_ids == expected_journal_ids
                and 88 * len(plans) + sum(f["bytes"] for f in files.values()) == expected_wire_bytes)

    delivery._remaining(prepare_deadline)
    current(binding)
    # Series.validate covers the minimum, without the actual input entries.
    usage = [portion_budget(part, tuple(Original(**row) for row in slot["entries"]))
             for part, slot in zip(series.portions, tenant._config["slots"], strict=True)]
    require(series.install_bytes + sum(up for up, _ in usage) <= quote.upload_bytes
            and series.setup_download + sum(down for _, down in usage) <= quote.download_bytes)
    for (_, grants), slot in zip(remote.journals._slots(plans), tenant._config["slots"], strict=True):
        require(canonical(grants) == canonical(slot["grants"]))
    verify_journals()
    source = Path(delivery.__file__).read_bytes()
    require(0 < len(source) <= delivery.BLOCK and sha256(source).hexdigest() == receiver)
    plan = delivery.plan(*inputs, standalone_sha256=code, models_sha256=weights,
                         check_sha256=checker, deadline=prepare_deadline)
    require(plan["manifest_sha256"] == manifest)
    up, down = budget(tenant._config, plan["wire_bytes"], expected_wire_bytes)
    require(series.install_bytes >= up and series.setup_download >= down)
    delivery._remaining(prepare_deadline)
    attempt = Lock()

    def run(*, rental, instance_id, deadline):
        start, wall = time.monotonic(), time.time()
        require(attempt.acquire(blocking=False))
        require(type(rental) is rentals.Rental and instance_id == initial["id"]
                and type(deadline) in (int, float) and math.isfinite(deadline)
                and wall < deadline <= min(wall + min(series.setup_s, 86400),
                                           series.portions[0].session.deadline))
        end = start + (deadline - wall)
        window = Window(rental, initial, series, dict(upload=0, download=0))
        window.limit = min(window.limit, deadline)
        live = binding

        def checkpoint(*, seconds=False):
            window.supervise()
            current(live)
            tick = time.monotonic()
            now = time.time()
            require(wall <= now < deadline and start <= tick < end)
            if seconds:
                return math.ceil(deadline - now)
            return min(end, tick + (deadline - now))

        checkpoint()
        marker = rental.path.with_name("tenant-" + digest(anchor))
        marker.mkdir(mode=0o700)
        verify_journals()
        limits = rental.installation_limits(live, series.install_bytes, checkpoint(seconds=True))
        # A prior installation has no trustworthy download counter in Rental.
        require(limits["reserved_before"] == 0 and deadline <= limits["prepare_deadline"]
                and limits["quote_sha256"] == rentals.digest(initial["quote"]))
        window.reserve(series.install_bytes, series.setup_download)
        require(delivery._remaining(checkpoint()) > installer._RESERVE + 2)
        with observation(min(8, window.left())):
            live = rental.destination(transport.host, transport.ssh_port, transport.user)
        # Destination verification consumes preparation time. Keep both absolute
        # cutoffs, but charge only the remaining rounded seconds at commit.
        rental.installation_limits(live, series.install_bytes, checkpoint(seconds=True), reserve=limits)
        delivered = preflight.deliver_v2(
            transport, *inputs, expected_directory=expected_directory, volume=volume,
            deadline=checkpoint(), max_bytes=plan["wire_bytes"] + delivery.BLOCK + 65536, **release)
        installed = remote.install_v2(transport, delivered, deadline=checkpoint(), **release)
        confirmation = remote.send_v2(
            transport, installed, directory, plans, config=tenant._config, launch=tenant._manifest,
            deadline=checkpoint(), max_bytes=expected_wire_bytes + 65536, **publication, **release)
        limit = checkpoint()
        exchange_start = time.monotonic()
        result = preflight.observe(
            tenant, series, live, transport, confirmation=confirmation, approval=release,
            volume=volume, uid=uid, expected_binding_sha256=expected_binding_sha256,
            expected_environment_sha256=expected_environment_sha256,
            expected_wire_bytes=expected_wire_bytes,
            deadline=min(deadline, time.time() + delivery._remaining(limit)), **publication)
        checkpoint()
        require(result["issued"] <= time.time() < result["expires"]
                and time.monotonic() < min(end, exchange_start + (result["expires"] - result["issued"])))
        return result

    return run
