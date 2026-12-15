import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
from Scripts.regions import prepare_region_view
from Scripts.sam_config import RegionViewConfig, wd_config, wd_settings


class PaddingTests(unittest.TestCase):
    def setUp(self):
        self.frame = Image.new('RGB', (20, 10), 'red')
        self.addCleanup(self.frame.close)

    def crop(self, box, pad, unit='px', mask=None, mode='bbox'):
        config = wd_config(wd_settings(unit, pad, '#0000ff'), mode)
        image, meta = prepare_region_view(self.frame, dict(image_size=list(self.frame.size), bbox=box), config, mask)
        self.addCleanup(image.close)
        return image, meta

    def test_contract(self):
        for args in [('fraction', 1, '#ff0000'), ('px', 0, 'blue'),
                     *(('percent', n, '#ffffff') for n in (False, -1, float('nan'), float('inf')))]:
            with self.assertRaises(ValueError):
                wd_settings(*args)
        with patch.object(self.frame, 'crop', side_effect=AssertionError):
            for value in (2100, 100000):
                with self.assertRaisesRegex(ValueError, 'too large'):
                    self.crop([0, 0, 4, 4], value)
        legacy, meta = prepare_region_view(self.frame, dict(image_size=[20,10], bbox=[0,0,4,4]),
                                           RegionViewConfig(padding_value=2))
        with legacy:
            self.assertEqual(legacy.size, (6, 6))
            self.assertEqual(meta['fingerprint'], 'c3aa0d5725164f82a75beae4d6b29818ca4cef7ecf9e3d0104d7c5132f55b82e')
        self.assertEqual(self.crop([0,0,4,4], .1)[0].size, (6,6))
        self.assertEqual(self.crop([0,0,4,4], 26, 'percent')[0].size, (8,8))

    def test_edges(self):
        for x, left in [(0,0), (8,6), (16,12)]:
            for y, top in [(0,0), (3,1), (6,2)]:
                image, meta = self.crop([x,y,x+4,y+4], 2)
                self.assertEqual(meta['window'], [left,top,left+8,top+8])
                self.assertEqual(image.getcolors(), [(64,(255,0,0))])
        self.assertEqual(self.crop([1,1,3,3],0)[0].size, (2,2))
        self.assertEqual(self.crop([2,2,18,8],2)[1]['fill_px'], [0]*4)
        self.assertEqual(self.crop([0,0,20,2],2)[1]['fill_px'], [2,0,2,0])
        self.assertEqual(self.crop([0,0,4,10],2)[1]['fill_px'], [0,2,0,2])
        self.frame = Image.new('RGB', (300,200), 'red')
        self.addCleanup(self.frame.close)
        self.assertEqual(self.crop([5,50,205,150],20)[1]['window'], [0,30,240,170])
        self.assertEqual(self.crop([5,50,205,150],10,'percent')[0].size, (240,120))

    def test_mask_and_fields(self):
        mask = np.zeros((10,20), bool)
        mask[0,0] = mask[-1,-1] = True
        original = mask.copy()
        box = [0,0,20,10]
        bbox, meta = self.crop(box, 2)
        self.assertEqual(meta['destination_offset'], [2,2])
        self.assertEqual(meta['offset'], [2,2])
        self.assertEqual(meta['window'], [-2,-2,22,12])
        self.assertEqual(meta['crop_bbox'], box)
        self.assertEqual(meta['target_size'], [24,14])
        self.assertEqual(bbox.tobytes(), self.crop(box,2,mask=mask)[0].tobytes())
        self.assertEqual(bbox.getpixel((8,5)), (255,0,0))
        masked, _ = self.crop(box,2,mask=mask,mode='mask')
        self.assertEqual(masked.getpixel((4,4)), (255,0,0))
        self.assertEqual(masked.getpixel((5,4)), (0,0,255))
        self.assertEqual(masked.getpixel((0,0)), (0,0,255))
        np.testing.assert_array_equal(mask, original)
