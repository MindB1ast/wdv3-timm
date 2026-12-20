import os
import socket
import sqlite3
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import httpx

from comfy_manager import allowed
from manager import __main__ as cli
from manager import migrations, vocabularies
from manager.api import create_app
from manager.catalog import Catalog
from manager.knowledge import Knowledge


class Deployment(unittest.TestCase):
    def test_local_bridge(self):
        req = SimpleNamespace(
            remote="127.0.0.1",
            scheme="http",
            headers={"Host": "localhost:8188", "Origin": "http://localhost:8188"},
        )
        self.assertTrue(allowed(req))
        req.remote = "192.168.1.12"
        self.assertFalse(allowed(req))
        req.remote = "127.0.0.1"
        req.headers["Origin"] = "https://example.org"
        self.assertFalse(allowed(req))
        req.headers["Host"] = "example.org"
        req.scheme = "https"
        self.assertFalse(allowed(req))

    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.data = Path(work.name).resolve()

    def test_vocab(self):
        local = self.data / "local"
        path = local / "wd-vit-tagger-v3/selected_tags.csv"
        path.parent.mkdir(parents=True)
        path.write_text("tag_id,name,category,count\n1,dress,0,9\n")
        requests = []

        def respond(req):
            requests.append(req.url.path)
            if len(requests) == 1:
                raise httpx.ConnectError("offline")
            return httpx.Response(200, content=b"bad")

        client = httpx.Client(transport=httpx.MockTransport(respond))
        with (
            patch.object(vocabularies, "LOCAL", local),
            patch.object(httpx, "Client", return_value=client),
        ):
            vocabularies.prepare(self.data)
            vocabularies.prepare(self.data)
        self.assertEqual(len(requests), 3)
        for path in requests:
            self.assertRegex(path, r"/resolve/[a-f0-9]{40}/selected_tags.csv$")
        self.assertFalse(list((self.data / "vocabularies").rglob("*.csv")))
        kb = Knowledge(Catalog(self.data))
        self.assertEqual(len(vocabularies.load(kb, local)), 3)
        self.assertEqual(kb.search("dress")["count"], 1)

    def test_config(self):
        with patch.dict(
            os.environ, WDV3_MANAGER_DATA=str(self.data), WDV3_MANAGER_PORT="8891"
        ):
            self.assertEqual(cli.options([]).data, self.data)
            self.assertEqual(cli.options([]).port, 8891)
            args = cli.options(["--data", str(self.data / "other"), "--port", "8911"])
            self.assertEqual(args.port, 8911)
            self.assertEqual(args.data, self.data / "other")
        with patch.object(cli, "DIST", self.data), self.assertRaises(ValueError):
            cli.bundle()
        with socket.socket() as other:
            other.bind(("127.0.0.1", 0))
            other.listen()
            args = cli.options(
                ["--data", str(self.data), "--port", str(other.getsockname()[1])]
            )
            with self.assertRaisesRegex(ValueError, "Port"):
                cli.start(args, "", self.data / "instance.json", {})

    def test_unknown(self):
        db = sqlite3.connect(self.data / "knowledge.sqlite3")
        db.execute("PRAGMA user_version=9")
        db.close()
        with self.assertRaisesRegex(ValueError, "version 9"):
            create_app(self.data)
        self.assertFalse((self.data / "catalog.sqlite3").exists())

    def test_upgrade(self):
        cat = Catalog(self.data)
        kb = Knowledge(cat)
        with cat.open(True) as db:
            db.execute("INSERT INTO roots(path,ro) VALUES('original',1)")
        with kb.open(True) as db:
            db.execute("""INSERT INTO revisions(id,kind,author,payload)
                VALUES('id','tag','local','{"examples":[{"image":10,"version":3}]}')""")

        def fail(db):
            raise RuntimeError("interrupted")

        def change(db):
            db.execute("UPDATE roots SET ro=0")

        steps = {
            "catalog.sqlite3": [*migrations.STEPS["catalog.sqlite3"], change],
            "knowledge.sqlite3": [fail],
        }
        with patch.dict(migrations.STEPS, steps):
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                migrations.preflight(self.data)
            with cat.open() as db:
                self.assertEqual(db.execute("SELECT ro FROM roots").fetchone()[0], 1)
            with kb.open() as db:
                self.assertIn(
                    '"version":3',
                    db.execute("SELECT payload FROM revisions").fetchone()[0],
                )
            steps["knowledge.sqlite3"][0] = lambda db: db.execute(
                "CREATE TABLE extra(id)"
            )
            migrations.preflight(self.data)
            migrations.preflight(self.data)
            for name, upgrades in steps.items():
                self.assertEqual(
                    migrations.inspect(self.data / name), len(upgrades) + 1
                )
            with cat.open() as db:
                self.assertEqual(db.execute("SELECT ro FROM roots").fetchone()[0], 0)
