import unittest
from unittest.mock import patch


class Wire(unittest.TestCase):
    def test_horde_requires_two_images_of_one_observation(self):
        try:
            import wdv3_mcp as mcp
        except ModuleNotFoundError as exc:
            if exc.name not in {"mcp", "mcp.server.fastmcp"}:
                raise
            self.skipTest("Run with the wdv3_mcp.py environment (mcp==1.30.0)")
        from .test_remote_comfy_manager import Fixture

        fixture = Fixture()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        uid = fixture.horde_job()
        run = fixture.begin()

        def local(method, path, **kwargs):
            return fixture.client.request(method, "/api/"+path, **kwargs)

        with patch.object(mcp.client, "request", side_effect=local):
            observation = mcp.generation_input(run, uid)["observation"]
            other = mcp.generation_input(run, uid)["observation"]
            self.assertNotEqual(observation, other)
            args = dict(run=run, observation=observation, task="generation", model="fixture",
                        summary="checked", scene="scene", preparation="prompt",
                        checks=[mcp.PromptCheck(index=i, verdict="met", evidence="pixels")
                                for i in range(2)])
            with self.assertRaises(ValueError):
                mcp.generation_report(**args)
            mcp.generation_image(uid, run=run, observation=observation, side="generated")
            mcp.generation_image(uid, run=run, observation=other, side="original")
            with self.assertRaises(ValueError):
                mcp.generation_report(**args)
            mcp.generation_image(uid, run=run, observation=observation, side="original")
            saved = mcp.generation_report(**args)
            self.assertEqual(saved["outcome"], "success")
            self.assertEqual(len(fixture.report(saved["attempt"])["used"]), 3)

    def test_explicit_and_default_provider(self):
        try:
            import wdv3_mcp as mcp
        except ModuleNotFoundError as exc:
            if exc.name not in {"mcp", "mcp.server.fastmcp"}:
                raise
            self.skipTest("Run with the wdv3_mcp.py environment (mcp==1.30.0)")

        with patch.object(mcp, "request") as request:
            request.return_value.content = b"PNG"
            mcp.import_comfy_pair("run", "a" * 32)
            request.assert_called_once_with(
                "review/comfyui/import", body={"run": "run", "pair": "a" * 32}
            )
            mcp.generation_input("run", "job", provider="comfyui")
            self.assertEqual(request.call_args.kwargs["body"]["provider"], "comfyui")
            mcp.generation_image("job", provider="comfyui")
            request.assert_called_with(
                "review/generation/image", job="job", provider="comfyui"
            )
            mcp.generation_input("run", "job")
            self.assertEqual(request.call_args.kwargs["body"]["provider"], "horde")
            with patch.object(mcp, "preview_pixels") as preview:
                mcp.generation_image("job", "comfyui", "run", 9, "original")
                request.assert_called_with("review/generation/pixels", side="original", job="job", provider="comfyui",
                                           body={"run": "run", "observation": 9})
                preview.assert_called_once_with(b"PNG")
                preview.reset_mock()
                mcp.comparison_original("run", "pair-x")
                preview.assert_called_once_with(b"PNG")
            mcp.comparison_original_report(
                "run",
                "pair-x",
                "task",
                "fixture",
                "summary",
                mcp.OriginalCoverage(whole="scene"),
                [],
                "interrupted",
            )
            self.assertEqual(
                request.call_args.kwargs["body"]["coverage"]["whole"], "scene"
            )
            self.assertEqual(
                request.call_args.kwargs["body"]["incomplete"], "interrupted"
            )
