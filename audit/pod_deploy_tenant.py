"""Guarded tag/ordinary tenant series. No attach or accepted live installation."""
import json
import math
from threading import Lock
import time

from manager.pod_client import Session, canonical
from manager.pod_transport import SSHTransport, unique
from wdv3_server.contract import Plan, digest, is_hex, require
from wdv3_server.manifest import Memory
from wdv3_server.receipts import Environment
from .pod_deploy import WIRE
from .pod_session import Portion, Series
from .pod_session_limits import check_cuda_series, exchange
from .pod_tenant_ssh import TenantSSHServer, _cleanup, _command, _validate
from .remote_rental import Blocked


def _require_installation(manifest, binding=None):
    # No production verifier yet. Neither the bootstrap ACK nor a local
    # manifest proves delivery, installed files, GPU, boot or storage identity.
    raise Blocked("tenant delivery, environment and installation not verified")


def setup_budget(config):
    """Reserve stdio including the full bootstrap line, plus one SSH health per slot."""
    size = len(canonical(config)) + 1
    require(size <= 4 * 1024 * 1024)
    count = len(config["slots"])
    control = WIRE * (count + 3)
    up, down = exchange()
    return control + size + count * up, control + count * down


def launch_manifest(root, installation_sha256, environment, config, portions, ram, disk):
    return dict(profile="tenant-python-v1", root=root, installation=installation_sha256,
                environment=environment.commitment, node=environment.node, bootstrap=digest(config),
                slots=digest([dict(ref=p.ref, plan=p.plan.sha256, journal=p.session.journal_id,
                                   until=p.session.deadline) for p in portions]),
                ram=ram, disk=disk, deadline=config["deadline"])


class TenantPython:
    def __init__(self, *, root, installation_sha256, environment, config, manifest):
        require(type(environment) is Environment and environment.api_port == 8189
                and environment.ssh_user != "root" and is_hex(installation_sha256, 64))
        _command(root)
        self.root, self.installation, self.environment = root, installation_sha256, environment
        self._config = json.loads(canonical(config), object_pairs_hook=unique)
        self._manifest = json.loads(canonical(manifest), object_pairs_hook=unique)
        self._server = self._series = self._runtime = None
        self._index = 0
        self._launch_lock = Lock()
        self._attempted = False

    def check_launch(self, series):
        require(not self._attempted)
        _require_installation(self._checked_manifest(series))

    def _checked_manifest(self, series):
        require(self._series is None and self._server is None and self._runtime is None
                and self._index == 0 and type(series) is Series and series.portions)
        check_cuda_series(series)
        config, parts = self._config, series.portions
        up, down = setup_budget(config)
        if series.install_bytes < up or series.setup_download < down:
            raise Blocked("tenant lifecycle traffic budget")
        require(series.setup_s >= 15 and series.image_sha256 == self.installation
                and series.resources_sha256 == digest(config))
        plans = _validate(config, self.root)
        require(len(parts) == len(plans))
        for part, plan, slot in zip(parts, plans, config["slots"], strict=True):
            require(type(part) is Portion and type(part.session) is Session and type(part.plan) is Plan
                    and part.plan == plan and plan.role == "tag" and plan.partition == "ordinary"
                    and is_hex(part.ref) and part.session.node == self.environment.node
                    and part.session.session_id == plan.session_id and part.session.generation == plan.generation
                    and part.session.journal_id == slot["journal_id"] and part.session.deadline == slot["until"])
        require(len({p.ref for p in parts}) == len({p.session.session_id for p in parts}) == len(parts))
        expected = launch_manifest(self.root, self.installation, self.environment, config, parts,
                                   series.ram_bytes, series.disk_bytes)
        require(digest(expected) == digest(self._manifest) == series.launch_sha256)
        return expected

    def check_client(self, client, portion, index=None):
        if index is None:
            index = self._index
            require(portion == self._series.portions[index])
        slot = self._config["slots"][index]
        ssh = client.transport
        if not (client.session == portion.session and isinstance(ssh, SSHTransport)
                and ssh.node == self.environment.node == portion.session.node
                and ssh.token == slot["token"] and slot["journal_id"] == portion.session.journal_id
                and digest(slot["plan"]) == portion.plan.sha256):
            raise Blocked("unbound tenant client")

    async def launch(self, series, binding, endpoint, deadline):
        # Consume the attempt even on failure. Observation needs an uncommitted tenant.
        with self._launch_lock:
            require(not self._attempted)
            self._attempted = True
        manifest = self._checked_manifest(series)
        frozen_binding = json.loads(canonical(binding), object_pairs_hook=unique)
        launch_pin, binding_pin = digest(manifest), digest(frozen_binding)
        _require_installation(manifest)
        require(type(endpoint) is SSHTransport and endpoint.api_port == 8189
                and endpoint.node == self.environment.node
                and type(deadline) in (int, float) and math.isfinite(deadline)
                and self._config["deadline"] < frozen_binding["deadline"]
                and digest(binding) == binding_pin)
        start, wall = time.monotonic(), time.time()
        cutoff = min(deadline, series.portions[0].session.deadline)
        require(wall < cutoff and deadline <= wall + series.setup_s)
        proof = _require_installation(self._manifest.copy(), frozen_binding.copy())
        require(proof["binding"] == binding_pin and proof["launch"] == launch_pin
                and proof["installation"] == self.installation
                and proof["environment"] == self.environment.commitment
                and type(proof["free_disk"]) is int and proof["free_disk"] >= series.disk_bytes
                and proof["free_ram"] >= series.ram_bytes)
        Memory(proof["free_ram"], proof["free_vram"]).admit(Memory(**self._config["workspace"]))
        server = TenantSSHServer(host=endpoint.host, user=endpoint.user, ssh_port=endpoint.ssh_port,
                                 identity=endpoint.identity, known_hosts=endpoint.known_hosts,
                                 root=self.root, expected_node=self.environment.node,
                                 series_sha256=series.resources_sha256)
        # Revalidate live inputs independently of the verifier's returned pins.
        require(digest(self._checked_manifest(series)) == launch_pin
                and digest(binding) == binding_pin and endpoint.node == self.environment.node)
        issued, expires = proof["issued"], proof["expires"]
        require(type(issued) in (int, float) and type(expires) in (int, float)
                and wall <= issued < expires <= cutoff)

        def fresh():
            return issued <= time.time() < expires and time.monotonic() - start < expires - issued

        def before_bootstrap():
            require(digest(binding) == binding_pin)
            if not fresh():
                raise TimeoutError

        require(fresh())
        self._series, self._server = series, server
        started = await server.launch(self._config, deadline, before_bootstrap=before_bootstrap)
        try:
            require(digest(binding) == binding_pin)
            self._runtime = digest([launch_pin, frozen_binding, started])[:32]
        except BaseException as error:
            # Bootstrap may have run. Keep the attempt committed and unconfirmed.
            await _cleanup(error, self.abort(), "control")
            raise
        return dict(runtime=self._runtime, launched=True, image_sha256=self.installation,
                    resources_sha256=series.resources_sha256, node=self.environment.node,
                    free_disk=proof["free_disk"], free_ram=proof["free_ram"])

    async def warm(self, runtime, deadline):
        require(is_hex(runtime) and runtime == self._runtime)
        await self._server.warm(deadline)
        return runtime

    async def activate(self, runtime, portion, deadline):
        require(is_hex(runtime) and runtime == self._runtime
                and portion == self._series.portions[self._index])
        await self._server.activate(portion.plan, portion.session.journal_id, deadline)
        self._index += 1
        return runtime

    def bind(self, client, portion):
        self.check_client(client, portion, self._index - 1)
        channel = self._server.transport
        require(self._server.plan == portion.plan and channel.token == client.transport.token
                and channel.node == client.transport.node)
        channel._before_write()
        client.transport = channel

    async def close(self, runtime, deadline):
        require(is_hex(runtime) and runtime == self._runtime and self._index == len(self._series.portions))
        await self._server.close(deadline)
        self._server = None
        return runtime

    async def abort(self):
        if self._server is not None and self._server._state != "aborted":
            await self._server.abort()
