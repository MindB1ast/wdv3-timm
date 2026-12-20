"""MCP SDK boundary tests. No HTTP sockets, remote JWT keys or Manager data."""

import asyncio
import os
import unittest
from dataclasses import replace
from unittest.mock import patch

from Scripts.low_ram_monitor import LowRamMonitor


class AgentTests(unittest.TestCase):
    def setUp(self):
        LowRamMonitor().preflight()

    def test_read_only(self):
        import wdv3_optimizer_mcp as adapter

        async def exercise():
            arguments = {"ref": "a" * 32, "action": "submit"}
            with patch.object(adapter, "_request", return_value={"state": "queued"}) as call:
                with patch.dict(os.environ, WDV3_OPTIMIZER_READ_ONLY="1"):
                    self.assertNotIn("optimizer_pod", [t.name for t in await adapter.server.list_tools()])
                    with self.assertRaises(ValueError):
                        await adapter.server.call_tool("optimizer_pod", arguments)
                    call.assert_not_called()
                with patch.dict(os.environ, WDV3_OPTIMIZER_READ_ONLY="0"):
                    with self.assertRaises(ValueError):
                        await adapter.server.call_tool("optimizer_pod", dict(arguments, role="search"))
                    await adapter.server.call_tool("optimizer_pod", arguments)
                    call.assert_called_once_with("pod/submit/" + arguments["ref"], body={})

        asyncio.run(exercise())

    def test_dot_subject_and_scope(self):
        from starlette.testclient import TestClient
        from audit.test_dot_bridge import HttpSurface, TokenVerifier, _sign
        from dot_bridge.http_server import build_app

        fixture = HttpSurface()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        self.enterContext(patch.dict(os.environ, DOT_POD_SUBJECT="dot-user-a",
                                     DOT_POD_GRANT_TOKEN="fixture"))
        with self.assertRaises(ValueError):
            build_app(fixture.store, fixture.verifier, fixture.cfg)
        config = replace(fixture.cfg, jwt_required_scopes=frozenset({"dotbridge:access", "dotbridge:pod"}))
        with self.assertRaises(ValueError):
            build_app(fixture.store, fixture.verifier, config)
        verifier = TokenVerifier(config, jwks_fetcher=lambda _: fixture.jwks)
        send = self.enterContext(patch("dot_bridge.pod.pod_request", return_value={"state": "queued"}))
        app, _ = build_app(fixture.store, verifier, config)
        ref = "c" * 32
        body = dict(jsonrpc="2.0", id=1, method="tools/call",
                    params=dict(name="pod_job", arguments=dict(ref=ref, action="submit")))

        def call(token):
            return http.post("/mcp", headers={"Authorization": "Bearer " + token,
                             "x-bridge-principal": "dot-user-a"}, json=body)

        def signed(subject):
            return _sign(dict(iss=config.jwt_issuer, aud=config.jwt_audience, sub=subject,
                              exp=4_000_000_000, scope="dotbridge:access dotbridge:pod"), fixture.key)

        with TestClient(app, base_url="http://127.0.0.1:8801") as http:
            self.assertEqual(call(fixture.token_a).status_code, 401)
            self.assertTrue(call(signed("dot-user-b")).json()["result"]["isError"])
            send.assert_not_called()
            self.assertFalse(call(signed("dot-user-a")).json()["result"].get("isError"))
            send.assert_called_once_with(ref, "submit")


if __name__ == "__main__":
    unittest.main()
