"""Search ASGI to the operator's offline preview file, without sockets."""
from contextlib import ExitStack, closing, nullcontext
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from time import monotonic, time
import unittest
from unittest.mock import Mock, patch

from audit import test_pod_preview_client as client_fixture
from audit import test_pod_preview_route as route_fixture
from manager import pod_report_preview as report
from manager.optimizer_contract import digest
from manager.pod_api import Approval
from manager.pod_client import Denied, Plan, PodClient, Session, provision
from manager.pod_preview_client import MAX_PACKAGE, PreviewPermit, receive
from wdv3_server.report_preview import Region


class ASGITransport(client_fixture.MemoryHTTP):
    """Feed TestClient's actual status, headers and bytes to HTTPResponse."""

    def __init__(self, client):
        super().__init__()
        self.client = client

    def response(self, method, path, headers, blocks, size, seconds):
        fields = [("Authorization", "Bearer " + self.token)]
        fields.extend(line.split(": ", 1) for line in headers.splitlines())
        reply = self.client.request(method, path, headers=fields, content=b"".join(blocks),
                                    follow_redirects=False)
        self.status = reply.status_code
        self.headers = "".join(f"{k}: {v}\r\n" for k, v in reply.headers.multi_items())
        self.body = reply.content
        return super().response(method, path, headers, blocks, size, seconds)


class PreviewWire(unittest.TestCase):
    def test_completed_search_to_offline_report(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        ledger, spool = root / "operator.db", root / "preview.bin"
        with ExitStack() as live:
            server = route_fixture.PreviewRoute()
            live.callback(server.doCleanups)
            server.setUp()
            run = "4" * 32
            region = Region(digest("face"), (110, 75, 310, 260))
            frame = replace(server.before.frames[0], regions=(region,))
            selection = replace(server.before, run_id_sha256=digest(run), frames=(frame,))
            approved = report.Approval(selection, ("frame",), frozenset({server.entry.image_sha256}))
            server.start(selection=selection)
            server.completed()

            transport = ASGITransport(server.client)
            plan = server.plan
            session = Session(plan.protocol, transport.node, plan.session_id, plan.generation,
                              server.jid, plan.role, 100, 10, int(time()) + 60)
            job = Plan(plan.sha256, 5, "owner", run)
            ref, = provision(ledger, session, [job])
            # The fixture already submitted the job. Learn completion via Manager's status GET.
            with closing(sqlite3.connect(ledger)) as db, db:
                db.execute("UPDATE jobs SET sent=1, remote=? WHERE ref=?", (server.job, ref))
            lease = Mock()
            lease.active.return_value = True
            client = PodClient(ledger, session, lease, transport, approval=Approval(None, None, (), {}))
            status = client.call(ref, "status", grant=job.grant, run=run)
            self.assertEqual(status["state"], "completed")
            permit = PreviewPermit(session, ref, job.grant, run, server.job, job.plan_sha256,
                                   sha256(route_fixture.PREVIEW.encode()).hexdigest(),
                                   MAX_PACKAGE, monotonic() + 30)
            check = live.enter_context(patch.object(Approval, "check", return_value=nullcontext(
                (run, plan, (server.entry,)))))
            packet = receive(client, permit, token=client_fixture.TOKEN)
            self.assertEqual(packet, transport.body)
            self.assertEqual(sum(server.chunks), len(packet))
            pin = report.save(spool, packet, approved=approved, key=route_fixture.KEY)
            self.assertEqual(pin, sha256(packet).hexdigest())
            self.assertEqual(spool.read_bytes(), packet)

            calls = len(transport.calls)
            with self.assertRaises(Denied):
                receive(client, permit, token=client_fixture.TOKEN)
            self.assertEqual(len(transport.calls), calls)
            check.assert_called_once_with(client, ref, job.grant, run)
            self.assertEqual(server.client.get(server.url, headers=route_fixture.HEADERS).status_code, 409)

        result = report.reload(spool, approved=approved, key=route_fixture.KEY, package_sha256=pin)
        self.assertEqual(result["package_sha256"], pin)
        self.assertEqual(result["regions"], {"frame": (region,)})
        self.assertEqual(result["preview_records"], {"frame": dict(
            part="search", image_sha256=frame.image_sha256, pixel_sha256=frame.pixel_sha256,
            preview_sha256=sha256(result["previews"]["frame"]).hexdigest())})
        other = replace(selection, run_id_sha256=digest("9" * 32))
        with self.assertRaises(ValueError):
            report.reload(spool, approved=replace(approved, selection=other),
                          key=route_fixture.KEY, package_sha256=pin)
