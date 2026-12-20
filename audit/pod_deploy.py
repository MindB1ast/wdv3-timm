"""One guarded start or explicit attach on an independently provisioned host."""
import asyncio
import hashlib
import json
import secrets
import time
from pathlib import Path

from manager.pod_transport import SSHTransport, unique
from wdv3_server.contract import digest, is_hex, require
from wdv3_server.lifecycle import LIMIT, signed, slot_id, verified

WIRE = 65536 + 2 * LIMIT


def key_file(path):
    require(path.is_file() and not path.is_symlink() and 0 < path.stat().st_size <= 65536)
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").digest()


class LinuxPrepare:
    def __init__(self, *, identity: Path, control_key: bytes, memory: int, environment, manifest=None):
        require(type(control_key) is bytes and len(control_key) == 32)
        require(type(memory) is int and memory > 0)
        self.identity, self.key = identity, control_key
        self.memory, self.environment = memory, environment
        self.sequence = 0
        self.runtime = self.host = self.series = None
        self.failed = False
        self.receipts = []
        self.manifest = manifest

    def check_launch(self, series):
        require(series.setup_s >= 15 and 0 < series.ram_bytes <= self.memory)
        require(series.portions and all(p.plan.role == "prepare" and p.session.node == self.environment.node
                                        for p in series.portions))
        require(min(series.install_bytes, series.setup_download) >= WIRE * (len(series.portions)+2))
        require(self.manifest == dict(profile="linux-rootful-v1", image=series.image_sha256,
                    memory=self.memory, resources=series.resources_sha256, node=self.environment.node,
                    environment=self.environment.commitment, key=hashlib.sha256(self.key).hexdigest(),
                    slots=digest([slot_id(p.plan, p.session.journal_id) for p in series.portions]),
                    deadline=max(p.session.deadline for p in series.portions))
                and digest(self.manifest) == series.launch_sha256)

    async def exchange(self, line):
        # Same pinned user/host as the data channel, different authorized_keys restriction.
        ssh = self.ssh
        require(ssh.node == self.environment.node)
        cmd = ["ssh", "-F", "none", "-T", "-a", "-x", "-oBatchMode=yes", "-oIdentitiesOnly=yes",
               "-oIdentityAgent=none", "-oStrictHostKeyChecking=yes", "-oGlobalKnownHostsFile=none",
               "-oUpdateHostKeys=no", "-oConnectTimeout=5", "-oClearAllForwardings=yes",
               f'-oUserKnownHostsFile="{ssh.known_hosts.as_posix()}"', "-i", str(ssh.identity),
               "-p", str(ssh.ssh_port), f"{ssh.user}@{ssh.host}", "wdv3-prepare-v1"]
        proc = await asyncio.create_subprocess_exec(*cmd, stdin=asyncio.subprocess.PIPE,
                                                    stdout=asyncio.subprocess.PIPE,
                                                    stderr=asyncio.subprocess.DEVNULL, limit=LIMIT)
        try:
            proc.stdin.write(line)
            await proc.stdin.drain()
            proc.stdin.close()
            host = await proc.stdout.readline()
            reply = await proc.stdout.readline()
            require(len(host) <= LIMIT and len(reply) <= LIMIT and not await proc.stdout.read(1))
            require(await proc.wait() == 0)
            return host, reply
        finally:
            if proc.returncode is None:
                try:
                    proc.kill()
                except ProcessLookupError:
                    pass
                await asyncio.wait_for(proc.wait(), 1)

    async def _command(self, action, deadline, part=None):
        require(not self.failed)
        self.failed = True
        series = self.series
        until = part.session.deadline if part else 0
        expires = min(deadline, time.time()+55, until or self.end)
        left = expires - time.time()
        require(0 < left <= 55)
        request = dict(action=action, role="prepare", sequence=self.sequence, nonce=secrets.token_hex(16),
                       binding=self.binding, slots=self.slots, runtime=self.runtime, expires=expires,
                       until=until, deadline=self.end, image=series.image_sha256, memory=self.memory,
                       resources=series.resources_sha256, environment=self.environment.commitment,
                       ram=series.ram_bytes, disk=series.disk_bytes, node=self.environment.node,
                       slot=slot_id(part.plan, part.session.journal_id) if part else None)
        if action == "deliver" and self.launch_pin:
            request["launch"] = self.launch_pin
            request["rental"] = self.rental
        start = time.monotonic()
        async with asyncio.timeout(left):
            host_line, reply = await self.exchange(signed(self.key, request))
        require(time.time() < expires and time.monotonic() - start < left)
        host = json.loads(host_line, object_pairs_hook=unique)
        require(host.pop("launched", False) is bool(request.get("launch")))
        require(host["image_sha256"] == series.image_sha256 and host["memory"] == self.memory
                and is_hex(host["container"], 64) and type(host["pid"]) is int and host["pid"] > 1
                and host["started"] and (self.host is None or self.host == host))
        facts = verified(self.key, reply)
        require(facts["request"] == digest(request) and is_hex(facts["runtime"])
                and (self.runtime is None or self.runtime == facts["runtime"])
                and facts["role"] == "prepare" and facts["deadline"] == self.end and facts["until"] == until
                and facts["mode"] == ("prepare-codecs" if action == "warm" else None)
                and facts["resources_sha256"] == series.resources_sha256
                and facts["environment"] == self.environment.commitment and facts["node"] == self.environment.node
                and facts["memory"] == self.memory and series.ram_bytes <= facts["free_ram"] <= self.memory
                and facts["free_disk"] >= series.disk_bytes)
        self.runtime, self.host = facts["runtime"], host
        self.receipts.append(dict(action=action, host=host.copy(), process=facts.copy()))
        self.sequence += 1
        self.failed = False
        return facts

    async def deliver(self, series, binding, endpoint, deadline):
        require(not getattr(series, "launch_sha256", ""))
        return await self.attach(series, binding, endpoint, deadline)

    async def launch(self, series, binding, endpoint, deadline):
        self.check_launch(series)
        facts = await self.attach(series, binding, endpoint, deadline, series.launch_sha256)
        return dict(facts, launched=True)

    async def attach(self, series, binding, endpoint, deadline, launch_pin=""):
        require(self.series is None and series.portions and endpoint.api_port == 8189)
        self.launch_pin = launch_pin
        require(endpoint.node == self.environment.node and key_file(self.identity) != key_file(endpoint.identity))
        require(all(p.plan.role == p.session.role == "prepare" and p.session.node == endpoint.node
                    and time.time() < p.session.deadline < binding["deadline"] for p in series.portions))
        require(is_hex(series.image_sha256, 64) and is_hex(series.resources_sha256, 64))
        require(0 < series.ram_bytes <= self.memory and series.disk_bytes > 0)
        require(min(series.install_bytes, series.setup_download) >= WIRE * (len(series.portions)+2))
        self.series, self.binding, self.rental = series, digest(binding), binding.copy()
        self.slots = digest([slot_id(p.plan, p.session.journal_id) for p in series.portions])
        self.end = max(p.session.deadline for p in series.portions)
        require(not launch_pin or min(deadline, self.end) - time.time() > 10)
        self.ssh = SSHTransport(endpoint.host, endpoint.user, endpoint.ssh_port, 8189, self.identity,
                                endpoint.known_hosts, "unused")
        facts = await self._command("deliver", deadline)
        return dict(facts, image_sha256=self.host["image_sha256"])

    async def warm(self, runtime, deadline):
        require(self.sequence == 1 and runtime == self.runtime)
        await self._command("warm", deadline)
        return self.runtime

    async def activate(self, runtime, portion, deadline):
        require(runtime == self.runtime and 2 <= self.sequence < len(self.series.portions)+2
                and portion == self.series.portions[self.sequence-2])
        await self._command("activate", deadline, portion)
        return self.runtime
