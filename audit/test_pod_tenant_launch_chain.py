"""Separate offline client and server probes, not an end-to-end CUDA smoke test.

The scripted SSH peer supplies ACKs, not jobs, archives or Manager imports.
Only the separate tenant_series fixture exercises the server's advance gate.
"""
import asyncio
import json
import time
import unittest
from unittest.mock import call, patch

from manager.pod_client import canonical
from wdv3_server import tenant_series, test_tenant_series as server_fixture
from wdv3_server.contract import digest
from . import pod_deploy_tenant as deploy, pod_tenant_attestation as attestation
from . import test_pod_deploy_tenant as deployment, test_pod_tenant_preflight as preflight
from .remote_rental import Blocked


class TenantLaunchChain(unittest.IsolatedAsyncioTestCase):
    async def test_client_two_slots_after_sealed_publication(self):
        await self._client_chain()

    async def test_client_expired_switch_before_dispatch(self):
        await self._client_chain("expired")

    async def test_client_unconfirmed_close(self):
        await self._client_chain("close")

    async def _client_chain(self, failure=""):
        # Reuse the actual deliver_v2 -> install_v2 -> send_v2 fixture, including
        # its opaque ACK. Those calls share a monotonic cutoff, not a Unix time.
        f = preflight.PreflightTests()
        self.addCleanup(f.doCleanups)
        f.setUp()
        tenant, series, binding = f.tenant, f.series, f.binding
        config = tenant._config
        first, second = series.portions
        # A separate in-memory peer: f.spawn is the synchronous Popen mock.
        peer = deployment.TenantRental()
        peer.series, peer.config = series, config
        peer.events, peer.health_pipes, peer.failure = [], [], failure
        ssh = self.enterContext(patch.object(asyncio, "create_subprocess_exec", side_effect=peer.spawn))

        # Unix setup cutoff; observation TTL can be shorter. Neither extends a
        # slot lease or the outer binding. The fixture does not hold a real lease.
        setup_end = time.time() + series.setup_s
        observed = f.check(deadline=setup_end)
        self.assertEqual(observed["expires"], min(setup_end, observed["issued"] + attestation._TTL,
                                                 first.session.deadline))
        self.assertLess(time.time(), observed["expires"])
        self.assertLess(observed["expires"], setup_end)
        self.assertLess(setup_end, first.session.deadline)
        self.assertLess(first.session.deadline, second.session.deadline)
        self.assertEqual(second.session.deadline, config["deadline"])
        self.assertLess(config["deadline"], binding["deadline"])

        # Even a fresh v2 observation does not authorize either production gate.
        denied = deploy.TenantPython(root=tenant.root, installation_sha256=tenant.installation,
                                     environment=tenant.environment, config=config, manifest=tenant._manifest)
        with self.assertRaisesRegex(Blocked, "not verified"):
            await denied.launch(series, binding, f.ssh, setup_end)
        with self.assertRaises(ValueError):
            await denied.launch(series, binding, f.ssh, setup_end)
        with self.assertRaisesRegex(Blocked, "not verified"):
            deploy._require_installation(tenant._manifest, binding)
        ssh.assert_not_called()
        self.assertIsNone(denied._series)
        self.assertIsNone(denied._server)

        # No missing proof fields in v2. installation is the standalone pin,
        # not venv_sha256. Raw binding, config and publication pins must come
        # from the caller; the hashes cannot reconstruct them or prove a lease.
        fields = ("binding", "launch", "installation", "environment",
                  "free_disk", "free_ram", "free_vram")
        self.assertFalse(set(fields) - observed.keys())
        self.assertEqual(observed["installation"], observed["standalone_sha256"])
        self.assertNotEqual(observed["installation"], observed["venv_sha256"])
        self.assertNotIn("journal_ids", observed)
        self.assertNotIn("slot_refs", observed)

        def fixture_only(manifest, current=None):
            self.assertEqual(digest(manifest), observed["launch"])
            if current is None:
                # check_launch has neither a binding nor the observe inputs.
                self.assertIsNone(tenant._series)
                return
            self.assertEqual(digest(current), observed["binding"])
            self.assertIsNone(tenant._series)
            self.assertIsNone(tenant._server)
            ssh.assert_not_called()
            f.spawn.assert_called_once()
            fresh = preflight.observe(tenant, series, current, f.ssh, **(f.options | dict(deadline=setup_end)))
            self.assertNotEqual(fresh["challenge"], observed["challenge"])
            self.assertEqual(f.spawn.call_count, 2)
            return fresh

        with patch.object(deploy, "_require_installation", side_effect=fixture_only) as gate:
            started = await tenant.launch(series, binding, f.ssh, setup_end)
        self.assertEqual(gate.call_args_list, [call(tenant._manifest), call(tenant._manifest, binding)])
        self.assertIs(tenant._series, series)
        self.assertEqual(started["image_sha256"], observed["installation"])
        self.assertEqual(started["resources_sha256"], digest(config))
        runtime = started["runtime"]
        self.assertEqual(await tenant.warm(runtime, setup_end), runtime)
        self.assertEqual(await tenant.activate(runtime, first, first.session.deadline), runtime)
        if failure == "expired":
            # A later second lease cannot authorize dispatch after the first.
            with patch.object(tenant._server, "_now", return_value=first.session.deadline):
                with self.assertRaisesRegex(TimeoutError, "tenant SSH deadline expired"):
                    await tenant.activate(runtime, second, second.session.deadline)
            self.assertEqual(len(peer.peer.lines), 3)  # bootstrap, warm, first
            self.assertEqual(len(peer.health_pipes), 1)
            self.assertEqual(tenant._index, 1)
            self.assertEqual(tenant._server._state, "aborted")
            return

        # Client protocol only: the scripted second ACK assumes that the server
        # has already accepted the first result. Health cannot establish that.
        self.assertEqual(await tenant.activate(runtime, second, second.session.deadline), runtime)
        if failure == "close":
            # TenantRental.spawn returns a closed ACK with a different PID.
            with self.assertRaisesRegex(RuntimeError, "tenant SSH exchange unconfirmed"):
                await tenant.close(runtime, second.session.deadline)
            self.assertEqual(peer.peer.lines[-1], b'{"action":"close"}\n')
            self.assertEqual(tenant._server._state, "aborted")
            self.assertTrue(peer.peer.closed and peer.peer.waited)
            return
        self.assertEqual(await tenant.close(runtime, second.session.deadline), runtime)

        self.assertIsNone(tenant._server)
        self.assertEqual(peer.events, ["launch"])
        self.assertEqual(ssh.await_count, 3)
        self.assertEqual(peer.peer.lines[0], canonical(config) + b"\n")
        self.assertEqual([json.loads(line) for line in peer.peer.lines[1:]], [
            dict(action="warm"),
            *(dict(action="activate", index=i, plan_sha256=p.plan.sha256,
                   journal_id=p.session.journal_id) for i, p in enumerate(series.portions)),
            dict(action="close"),
        ])
        self.assertTrue(peer.peer.closed and peer.peer.waited)
        for pipe, slot in zip(peer.health_pipes, config["slots"], strict=True):
            request, = pipe.lines
            self.assertTrue(request.startswith(b"GET /v1/health HTTP/1.1\r\n"))
            self.assertIn(f"Authorization: Bearer {slot['token']}\r\n".encode(), request)
            self.assertTrue(pipe.closed and pipe.waited and pipe.returncode == 0)


class TenantServerAdvance(unittest.IsolatedAsyncioTestCase):
    """Independent SQLite journals and real Series, with fixture GPU computation.

    retire(advance=True) checks the previous result. Plain retirement on close
    is cleanup, not evidence that the final job completed or was imported.
    """
    setUp = server_fixture.TenantTest.setUp
    complete = server_fixture.TenantTest.complete
    test_completed_without_result = server_fixture.TenantTest.test_null_result_even_with_consumed_witness_refused
    test_completed_without_witness = server_fixture.TenantTest.test_completed_without_consumed_witness_refused

    async def _activate_first(self):
        self.config["slots"][0]["until"] -= 100
        self.series = tenant_series.Series(self.config)
        self.series.warm(self.lifetime)
        self.addAsyncCleanup(self.series.retire)
        await self.series.activate(self.commands[0])

    async def test_missing_job_blocks_second_claim(self):
        await self._activate_first()
        with self.assertRaises(ValueError):
            await self.series.activate(self.commands[1])
        self.assertEqual(self.series.index, 1)
        self.assertFalse((self.paths[1].parent / ".claimed").exists())

    async def test_ready_result_does_not_extend_previous_lease(self):
        await self._activate_first()
        await self.complete(self.series)
        self.assertLess(self.series.until, self.config["deadline"])
        with patch.object(tenant_series.time, "time", return_value=self.series.until):
            with self.assertRaises(ValueError):
                await self.series.activate(self.commands[1])
        self.assertFalse((self.paths[1].parent / ".claimed").exists())

    async def test_ready_result_allows_second_claim(self):
        await self._activate_first()
        first = self.series.active.state.journal
        await self.complete(self.series)
        ack = await self.series.activate(self.commands[1])
        self.assertTrue(first.stop.is_set())
        self.assertEqual((ack["state"], ack["index"], ack["journal_id"]),
                         ("active", 1, self.commands[1]["journal_id"]))
        self.assertTrue((self.paths[1].parent / ".claimed").exists())
        await self.complete(self.series)
