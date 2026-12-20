"""Pinned ranges and admission. Large dimensions are metadata only."""
import hashlib
import io
import unittest
from dataclasses import replace
from unittest.mock import Mock, call, patch

from . import test_cpu_inference
from .archive_stream import V2
from .contract import digest
from .inference import version_pin
from .manifest import MIB, RESERVE, Memory, Original, estimate, schedule
from .prepare import prepare_adapter
from .test_preparation import original, spec_for


class RangeTest(unittest.TestCase):
    def test_first_pixel_over_file_limit(self):
        for ext, width, height, limit in (
            ("jpg", 14041, 3561, 50_000_000),
            ("jpeg", 14041, 3561, 50_000_000),
            ("png", 24961, 641, 16_000_000),
            ("webp", 24961, 641, 16_000_000),
        ):
            with self.subTest(ext=ext):
                self.assertEqual(width * height, limit + 1)
                with self.assertRaises(ValueError):
                    original(1, width, height, ext=ext)
        self.assertEqual(original(1, 10000, 5000, ext="jpeg").pixels, 50_000_000)

    def test_mixed_limits_reset_and_canonical_ends(self):
        # 80 MP, then 128 MiB (the first byte over starts this range's tail).
        pixels = (original(1, 10000, 5000), original(2, 6000, 5000))
        large = tuple(original(i, 1, 1, 32 * MIB) for i in range(3, 7))
        tiny = tuple(original(i, 1, 1) for i in range(7, 24))
        spec = spec_for(pixels + large + tiny)
        self.assertEqual(spec.plan.ends, (2, 6, 22, 23))
        for ends in ((3, 6, 22, 23), (2, 7, 22, 23), (2, 6, 21, 23)):
            # Structurally valid complete coverage, but not the committed packing.
            plan = replace(spec.plan, ends=ends)
            with self.subTest(ends=ends), self.assertRaises(ValueError):
                replace(spec, plan=plan)
        for ends in ((2, 6, 23), (2, 6, 6, 22, 23), (2, 6, 5, 21, 23), (2, 6, 22, 24)):
            with self.subTest(ends=ends), self.assertRaises(ValueError):
                replace(spec.plan, ends=ends)

    def test_same_packing_does_not_authorize_replaced_originals(self):
        first, second = original(1, 3, 4), original(2, 2, 2)
        spec = spec_for((first, second))
        for change in (dict(ref="f" * 32), dict(image_sha256=digest("other")), dict(size=2),
                       dict(ext="jpeg"), dict(width=4, height=3), dict(cdn_md5="a" * 32)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                replace(spec, entries=(replace(first, **change), second))
        with self.assertRaises(ValueError):
            schedule((first, replace(second, ref=first.ref)))

    def test_prepare_visits_every_ref_once_including_singleton_tail(self):
        from PIL import Image

        with Image.new("RGB", (2, 3)) as image, io.BytesIO() as stream:
            image.save(stream, "PNG")
            raw = stream.getvalue()
        entries = tuple(Original(f"{i:032x}", hashlib.sha256(raw).hexdigest(),
                                 len(raw), "png", 2, 3) for i in range(33))
        spec = spec_for(entries)
        upload = Mock(side_effect=lambda ref: io.BytesIO(raw))
        execute, accept = prepare_adapter(spec, key=bytes(32), runtime=spec.challenge,
                                          available=lambda: Memory(2 << 30, 0), upload=upload)
        progress = []
        forged = replace(spec.plan, ends=(15, 31, 33))
        with self.assertRaises(ValueError):
            execute(forged, self.fail, lambda: False)
        upload.assert_not_called()
        result = execute(spec.plan, progress.append, lambda: False)
        frames = accept(spec.plan, result)["frames"]
        self.assertEqual(upload.call_args_list, [call(e.ref) for e in entries])
        self.assertEqual(progress, list(range(1, 34)))
        self.assertEqual([frame["ref"] for frame in frames], [e.ref for e in entries])
        with self.assertRaises(ValueError):
            accept(forged, result)

    def test_long_png_axis_rejected_before_upload_in_either_orientation(self):
        square = original(1, 4000, 4000, ext="png")
        free = Memory(RESERVE + estimate(square).ram, 0)
        for axes in ((1, 16_000_000), (16_000_000, 1)):
            spec = spec_for((original(1, *axes, ext="png"),))
            execute, _ = prepare_adapter(spec, key=bytes(32), runtime=spec.challenge,
                                         available=lambda: free, upload=self.fail)
            with self.subTest(axes=axes), self.assertRaises(MemoryError):
                execute(spec.plan, self.fail, lambda: False)

    def test_square_workspace_and_exact_overlap_limit(self):
        from .inference_core import admission

        square = original(1, 4000, 4000, ext="png")
        views = [(4000, 4000)] * 5
        for device, workspace in (("cpu", Memory(1024, 0)), ("cuda", Memory(1024, 1))):
            with self.subTest(device=device):
                cost = admission(square, views, 4, workspace, device=device)
                Memory(RESERVE + cost.ram, cost.vram).admit(cost)
                with self.assertRaises(ValueError):
                    admission(square, views + [(1, 1)], 4, workspace, device=device)
                for axes in ((1, 16_000_000), (16_000_000, 1)):
                    thin = original(2, *axes, ext="png")
                    free = Memory(64 << 30, 16 << 30)
                    free.admit(estimate(thin, progressive=True, workspace=workspace))
                    with self.assertRaises(MemoryError):
                        free.admit(admission(thin, [], 4, workspace, device=device))


class CropAdmissionTest(unittest.TestCase):
    def setUp(self):
        # Reuse the tiny V2 fixture without inheriting its test methods.
        self.fixture = test_cpu_inference.CpuTagTest()
        self.addCleanup(self.fixture.doCleanups)
        self.fixture.setUp()
        self.fixture.synthetic()

    def test_long_original_stops_in_inference_before_upload_or_decode(self):
        fixture = self.fixture
        free = Memory(64 << 30, 0)
        for axes in ((1, 16_000_000), (16_000_000, 1)):
            with self.subTest(axes=axes):
                entry = replace(fixture.entry, width=axes[0], height=axes[1])
                free.admit(estimate(entry, progressive=True, workspace=fixture.workspace))
                plan = replace(fixture.plan, inputs=(entry.commitment,))
                spec = replace(fixture.spec, plan=plan, entries=(entry,))
                execute, _ = fixture.adapter(spec, available=lambda: free)
                with patch("PIL.Image.open", side_effect=AssertionError("unexpected decode")) as decode:
                    with self.assertRaises(MemoryError):
                        execute(plan, self.fail, lambda: False)
                    decode.assert_not_called()
                fixture.upload.assert_not_called()
                self.assertFalse(fixture.calls)
                self.assertFalse(fixture.events)
                self.assertFalse(list(fixture.archive.iterdir()))

    def assert_rejected_before_crop(self, detectors, boxes, expected, free, error):
        from Scripts import regions
        from . import inference_core

        fixture = self.fixture
        profiles = (dict(fixture.spec.profiles[0], detectors=detectors),)
        plan = replace(fixture.plan, profiles_sha256=digest(profiles))
        spec = replace(fixture.spec, plan=plan, profiles=profiles)
        hooks = dict(
            yolo=Mock(side_effect=lambda im, src: dict(regions=[
                dict(bbox=box, class_id=0, confidence=.9) for box in boxes[src["name"]]])),
            wd=Mock(side_effect=lambda images: [
                dict(general=dict(bow=.8, low=.01), character=dict(hero=.75),
                     ratings=dict(safe=.94)) for _ in images]),
        )
        execute, _ = fixture.adapter(spec, available=lambda: free, hooks=hooks)
        with patch.object(inference_core, "admission", wraps=inference_core.admission) as admit, \
                patch.object(regions, "prepare_region_view", side_effect=AssertionError("early crop")) as crop:
            with self.assertRaises(error):
                execute(plan, self.fail, lambda: False)
            crop.assert_not_called()
        self.assertEqual(hooks["yolo"].call_count, len(detectors))
        self.assertCountEqual(admit.call_args.args[1], expected)
        self.assertFalse(fixture.events)
        self.assertFalse(list(fixture.archive.iterdir()))

    def test_redistributed_long_axis_needs_square_workspace_in_both_orientations(self):
        from .inference_core import admission

        fixture = self.fixture
        person = fixture.spec.profiles[0]["detectors"][0]
        view = dict(edge_policy="redistribute", padding_unit="percent", padding_value=500)
        # The control's extra area pays more than the long axis's linear surcharge:
        # 28 * (40² - 110 * 11) > 32 * (110 - 40). Only square padding forces rejection.
        control = admission(fixture.entry, [(40, 40)], 4, fixture.workspace, device="cpu")
        free = Memory(RESERVE + control.ram, 0)
        for width, height in ((10, 1), (1, 10)):
            with self.subTest(width=width, height=height):
                self.assert_rejected_before_crop(
                    [dict(person, wd_view=view)], {"person": [[0, 0, width, height]]},
                    [(11 * width, 11 * height)], free, MemoryError)

    def test_executor_rejects_80_mp_plus_one_before_first_crop(self):
        person, face = self.fixture.spec.profiles[0]["detectors"]
        view = dict(edge_policy="redistribute", padding_unit="px", padding_value=1999)
        boxes = dict(person=[[x, 0, x + 2, 2] for x in range(0, 10, 2)], face=[[0, 0, 1, 1]])
        self.assert_rejected_before_crop(
            [dict(person, wd_view=view), face], boxes, [(4000, 4000)] * 5 + [(1, 1)],
            Memory(64 << 30, 0), ValueError)

    def test_one_byte_short_before_first_and_between_overlapping_views(self):
        from Scripts import regions
        from .inference_core import admission

        fixture = self.fixture
        prepare = regions.prepare_region_view
        for device, resource in (("cpu", "ram"), ("cuda", "ram"), ("cuda", "vram")):
            settings = dict(fixture.settings, device=device)
            fixture.binding["compute"]["device"] = device
            workspace = Memory(1024, int(device == "cuda"))
            pin = version_pin(settings, workspace, schema=V2)
            spec = replace(fixture.spec, plan=replace(fixture.plan, versions_sha256=pin))
            cost = admission(fixture.entry, [(8, 7), (7, 7)], 4, workspace, device=device)
            exact = Memory(RESERVE + cost.ram, cost.vram)
            short = replace(exact, **{resource: getattr(exact, resource) - 1})
            for allowed in (0, 1):
                with self.subTest(device=device, resource=resource, allowed=allowed):
                    closed = []

                    def view(*args):
                        image, meta = prepare(*args)
                        close = image.close

                        def release():
                            close()
                            closed.append(image.size)

                        image.close = release
                        return image, meta

                    def available():
                        return exact if len(closed) < allowed else short

                    hooks = dict(
                        yolo=Mock(side_effect=lambda im, src: dict(regions=[dict(
                            bbox=[int(src["name"] == "face"), 1, 8, 8], class_id=0, confidence=.9)])),
                        wd=Mock(side_effect=lambda images: [
                            dict(general=dict(bow=.8, low=.01), character=dict(hero=.75),
                                 ratings=dict(safe=.94)) for _ in images]),
                    )
                    execute, _ = fixture.adapter(spec, settings=settings, workspace=workspace,
                                                 available=available, hooks=hooks)
                    with patch.object(regions, "prepare_region_view", side_effect=view) as crop:
                        with self.assertRaises(MemoryError):
                            execute(spec.plan, self.fail, lambda: False)
                    self.assertEqual(hooks["yolo"].call_count, 2)
                    self.assertEqual(crop.call_count, allowed)
                    self.assertEqual(len(closed), allowed)
                    self.assertFalse(fixture.events)
                    self.assertFalse(list(fixture.archive.iterdir()))
