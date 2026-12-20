"""Local operator bridge for one deployment lifecycle and verified imports."""
import hashlib
import json
import os
import stat
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryFile

from manager import pod_api
from manager.locking import locked
from manager.pod_api import _load_client
from manager.pod_transport import unique
from manager.pod_upload import upload
from wdv3_server.archive_stream import V2
from wdv3_server.contract import digest
from wdv3_server.manifest import check_manifest
from .pod_session import check
from .pod_session_limits import archive_limit
from .pod_session_recovery import pristine


def tenant_for(operator):
    if type(operator) is ManagerOperator:
        from .pod_deploy_tenant import TenantPython
        if type(operator.deployment) is TenantPython:
            return operator.deployment
    return None


def _source(path, entry):
    check(isinstance(path, Path), "missing upload source")
    before = path.lstat()
    check(stat.S_ISREG(before.st_mode) and before.st_size == entry.size, "invalid upload source")
    with path.open("rb") as stream:
        check(os.path.samestat(before, os.fstat(stream.fileno())), "changed upload source")
        check(hashlib.file_digest(stream, "sha256").hexdigest() == entry.image_sha256,
              "upload source pin mismatch")


def _search_access(catalog, portion):
    access = pod_api.access_from_storage(catalog)
    with pod_api.search_access(access, portion.grant, write=False, surface="queue") as (_, _, run):
        check(run == portion.run, "changed search owner")
    return access


def refresh_search(client, portion):
    """Replace the immutable approval before entering a new Manager transaction."""
    if portion.plan.role == "search":
        approval = client.approval
        access = _search_access(approval.catalog, portion)
        client.approval = replace(approval, access=access)


@dataclass(frozen=True)
class Materials:
    directory: Path
    spec: object
    sources: dict[str, Path]  # commitment -> original; no caller-selected path over HTTP
    vocabulary: Path | None = None
    archive_root: Path | None = None
    schema: str | None = None
    versions_sha256: str | None = None  # independently approved version_pin(..., schema=V2)


@dataclass
class ManagerOperator:
    deployment: object
    materials: dict[str, Materials]  # plan SHA-256 -> provisioned files
    catalog: object = None
    access: object = None

    def manifest(self, portion):
        data = self.materials[portion.plan.sha256]
        if portion.plan.role in ("tag", "search"):
            from wdv3_server.inference import Inference

            check(type(data.spec) is Inference, "invalid inference manifest")
            data.spec.__post_init__()
            check(data.schema == V2 and data.versions_sha256 == portion.plan.versions_sha256,
                  "unapproved v2 archive binding")
        check(data.spec.plan == portion.plan, "wrong local manifest")
        return data.spec

    def directory(self, portion):
        return self.materials[portion.plan.sha256].directory

    def check_series_materials(self, series):
        from manager import pod_archive

        volumes = {}
        tenant = tenant_for(self)
        for index, portion in enumerate(series.portions):
            if tenant is not None:
                directory = self.directory(portion)
                # Snapshot only. Window takes this lock again and repeats
                # pristine before writing the claim and activating the slot.
                with locked(directory / "pod-operator.lock"):
                    pristine(directory, portion)
                    self._checked_client(portion, tenant, index)
            self.check_materials(portion)
            if portion.plan.role == "prepare":
                continue
            root = self.materials[portion.plan.sha256].archive_root
            # Directory rename publishes in place. All completed imports stay;
            # at most one V2 parity sort runs at a time on this volume.
            device = root.stat().st_dev
            roots, retained, scratch = volumes.get(device, (set(), 0, 0))
            roots.add(root)
            retained += portion.archive_bytes + 65536 + 1024 * len(portion.plan.ends)
            scratch = max(scratch, 2 * portion.archive_bytes)
            volumes[device] = roots, retained, scratch
        for roots, retained, scratch in volumes.values():
            for root in roots:  # distinct mounts can expose different quotas
                pod_archive.check_space(root, retained + scratch)

    def check_materials(self, portion):
        data = self.materials[portion.plan.sha256]
        spec = self.manifest(portion)
        for entry in spec.entries:
            if entry.cdn_md5 is None:
                _source(data.sources.get(entry.commitment), entry)
        if portion.plan.role == "prepare":
            return
        from manager import pod_archive

        root = data.archive_root
        check(isinstance(data.vocabulary, Path) and data.vocabulary.is_file()
              and not data.vocabulary.is_symlink(), "missing vocabulary")
        pod_archive.dictionary(data.vocabulary, spec.plan.vocabulary_sha256)
        check(isinstance(root, Path) and not root.is_symlink(), "invalid archive root")
        pod_archive.private_directory(root)
        lock = root / ".import.lock"
        check(not lock.is_symlink(), "invalid archive lock")
        with pod_archive.locked(lock):
            for name in (spec.plan.sha256, f".{spec.plan.sha256}.partial"):
                target = root / name
                check(not target.is_symlink() and not target.exists(), "archive already present")
            with TemporaryFile(dir=root):
                pass

    def check_search(self, series):
        """Check the whole sealed order locally. Live authorization still runs at the wire."""
        from manager import optimizer_data as data
        from manager.pod_api import run_access_in_transaction

        first = series.portions[0]
        check(self.catalog is not None, "missing search access")
        access = pod_api.access_from_storage(self.catalog)
        with self.catalog.open(write=False) as db:
            db.execute("PRAGMA busy_timeout=0")
            db.execute("BEGIN")
            scope, run = run_access_in_transaction(access, db, first.grant, surface="queue")
            check(run == first.run and scope.split_id == series.split, "changed search owner")
            record = data._split(db, series.split)
            check("pod_preparation" in json.loads(record["body"])
                  and record["manifest_digest"] == first.plan.split_sha256, "unsealed search")
            data._bound_run(db, scope, ("queue",))  # includes complete snapshot and digest
            data.assert_search_open(db, series.split)
            expected = [(ref, frame["image_sha256"]) for frame, ref in
                        data._eligible_frames(db, series.split, "search")]
            entries = self.manifest(first).entries
            check(len(expected) >= 100 and expected == [(e.ref, e.image_sha256) for e in entries],
                  "incomplete search order")

    async def deliver(self, series, binding, endpoint, deadline):
        return await self.deployment.deliver(series, binding, endpoint, deadline)

    async def launch(self, series, binding, endpoint, deadline):
        if series.portions[0].plan.role == "search":
            self.check_search(series)
        return await self.deployment.launch(series, binding, endpoint, deadline)

    async def warm(self, runtime, deadline):
        return await self.deployment.warm(runtime, deadline)

    async def close(self, runtime, deadline):
        return await self.deployment.close(runtime, deadline)

    def _checked_client(self, portion, tenant, index=None):
        data = self.materials[portion.plan.sha256]
        check_manifest(portion.plan, self.manifest(portion).entries)
        access = None
        if portion.plan.role == "search":
            access = _search_access(self.catalog, portion)
        client = _load_client(data.directory, access, self.catalog, operator=True)
        check(client.session == portion.session and not client.lease.active(client.session), "busy Manager")
        if portion.plan.role == "tag":
            check(client.tag_spec == (portion.plan, data.spec.entries), "tag manifest missing")
        if tenant is not None:
            lease = client.lease.path
            # active() alone cannot see another operator's private lease.
            check(not lease.is_symlink() and (not lease.exists() or
                  json.loads(lease.read_bytes(), object_pairs_hook=unique).get("active") is False),
                  "busy Manager")
            check(not client.lease.revoked(portion.session), "revoked Manager lease")
            tenant.check_client(client, portion, index)
            client.check_owner(portion.ref, portion.grant, portion.run, portion.plan.sha256)
            with client.permission(portion.ref, portion.grant, portion.run) as (run, pin, entries):
                check((run, pin, entries) == (portion.run, portion.plan.sha256, data.spec.entries),
                      "tag permission")
        return client

    async def activate(self, runtime, portion, deadline):
        tenant = tenant_for(self)
        client = self._checked_client(portion, tenant)
        observed = await self.deployment.activate(runtime, portion, deadline)
        if tenant is not None:
            tenant.bind(client, portion)
        return observed, client

    async def inputs(self, client, portion, deadline):
        data = self.materials[portion.plan.sha256]
        for entry in data.spec.entries:
            client.transport.guard.checkpoint()
            if entry.cdn_md5 is None:
                refresh_search(client, portion)
                upload(client, portion.ref, portion.plan, entry, data.sources[entry.commitment], grant=portion.grant)
            else:
                # Direct pod ingress and request overhead, outside the Manager SSH channel.
                client.transport.guard.reserve(entry.size + 65536, 65536)

    async def archive(self, client, portion, deadline):
        from manager.pod_archive import import_archive

        data = self.materials[portion.plan.sha256]
        check(portion.plan.role in ("tag", "search"), "not an inference archive")
        refresh_search(client, portion)
        receipt = import_archive(client, portion.ref, self.manifest(portion), schema=V2,
                                 root=data.archive_root, vocabulary=data.vocabulary,
                                 maximum=portion.archive_bytes, traffic_limit=archive_limit(portion.archive_bytes),
                                 grant=portion.grant)
        check(receipt["plan"] == portion.plan.sha256 and receipt["journal"] == client.session.journal_id
              and receipt["link"]["schema"] == V2 and receipt["link"]["archive"] == portion.plan.sha256,
              "wrong archive receipt")
        return digest(receipt)
