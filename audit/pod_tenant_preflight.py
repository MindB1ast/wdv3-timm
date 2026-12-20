"""One fresh operator observation. Never cache it or use it as a launch grant."""
import math
import time

from wdv3_server.contract import digest, is_hex, require
from . import pod_tenant_attestation as attestation
from . import pod_tenant_install_ssh as installer
from . import pod_tenant_journal_ssh as journals
from .pod_deploy_tenant import TenantPython
from .pod_session import Series


def deliver_v2(transport, standalone, models, check, *, expected_directory, volume,
               deadline, max_bytes, **approval):
    """Check the planned sealed request before transferring any release bytes.

    Reuse expected_directory for send_v2 and observe, and volume for observe.
    The delivery object remains the original consumed by install_v2.
    """
    destination, pins = installer._binding(transport, **approval)
    attestation.sealed_request_bound(root=destination + "/root", state=expected_directory,
                                     volume=volume, node=pins[0])
    return installer.deliver(transport, standalone, models, check, deadline=deadline,
                             max_bytes=max_bytes, **approval)


def observe(tenant, series, binding, transport, *, confirmation, approval, volume, uid,
            deadline, expected_binding_sha256, expected_environment_sha256,
            expected_launch_sha256, expected_directory, expected_journals_sha256,
            expected_journal_ids, expected_wire_bytes, slot_refs):
    """Hold the current lease exclusively throughout this call.

    Supply the operator's original install approval, inventory and publication
    pins (including stdin size from the prepared journals), independently of
    the confirmation. Deadline is the absolute Unix setup cutoff. The returned
    measurement describes this exchange only; it cannot unlock TenantPython.

    The ACK covers publication only. SQLite files are not rehashed here after
    publication. A later start must retain tenant_series._pristine at startup
    and activation (file pins, identity/grants and empty jobs/bindings).
    Those checks do not prove byte equality with the publication manifest.
    """
    start, issued = time.monotonic(), time.time()
    require(type(tenant) is TenantPython and type(series) is Series
            and type(series.portions) is tuple and series.portions
            and type(approval) is dict and type(binding) is dict
            and type(deadline) in (float, int) and math.isfinite(deadline)
            and type(series.setup_s) is int and issued < deadline <= issued + series.setup_s
            and type(expected_directory) is str
            and type(expected_journal_ids) is tuple and type(slot_refs) is tuple
            and type(expected_wire_bytes) is int and expected_wire_bytes > 0
            and all(is_hex(pin, 64) for pin in (expected_binding_sha256, expected_environment_sha256,
                                               expected_launch_sha256, expected_journals_sha256)))
    install_binding = installer._binding(transport, **approval)
    evidence, receipt = journals.sealed_journal(confirmation, install_binding)
    expected = dict(schema="pod-tenant-journal-ssh-v2", launch=expected_launch_sha256,
                    directory=expected_directory, manifest_sha256=expected_journals_sha256,
                    slots=len(series.portions), wire_bytes=expected_wire_bytes)
    require(digest(receipt) == digest(expected))

    def check_current():
        require(tenant._server is None and tenant._series is None and tenant._runtime is None
                and tenant._index == 0 and digest(binding) == expected_binding_sha256
                and tenant.environment.commitment == expected_environment_sha256
                and digest(tenant._manifest) == series.launch_sha256 == expected_launch_sha256
                and tenant._config["directory"] == expected_directory
                and digest(tenant._config) == series.resources_sha256
                and tuple(p.ref for p in series.portions) == slot_refs
                and tuple(p.session.journal_id for p in series.portions) == expected_journal_ids
                and installer._binding(transport, **approval) == install_binding)
        now = time.time()
        require(issued <= now < deadline and time.monotonic() - start < deadline - issued)

    check_current()
    exchange_start = time.monotonic()
    observation = attestation.attest_sealed(
        tenant, series, binding, transport, approval=approval, evidence=evidence,
        volume=volume, uid=uid, deadline=deadline)
    require(observation["schema"] == "pod-tenant-environment-v2"
            and observation["binding"] == expected_binding_sha256
            and observation["environment"] == expected_environment_sha256
            and observation["launch"] == expected_launch_sha256
            and observation["state"] == expected_directory)
    request_issued, expires = observation["issued"], observation["expires"]
    # Anchor the observation's own (possibly shorter) TTL before attestation.
    # Rechecking the binding and hashing the config also consume that budget.
    end = min(start + (deadline - issued), exchange_start + (expires - request_issued))
    check_current()
    require(issued <= request_issued <= time.time() < expires <= deadline
            and time.monotonic() < end)
    return observation
