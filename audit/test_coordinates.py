import json
from copy import deepcopy
from itertools import permutations
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image

from audit.test_comfy_nodes import PACKAGE
from audit.test_result_package import frame
from wdv3_comfy_test.comfy_export import save_region_results
from wdv3_comfy_test.Scripts.coordinates import profile, profiles, project, ORDERS
from wdv3_comfy_test.Scripts.coordinate_export import annotate, load_export, reexport, validate_document
from wdv3_comfy_test.Scripts.regions import canonical_image, prepare_region_view
from wdv3_comfy_test.Scripts.sam_config import RegionViewConfig
from wdv3_comfy_test.Scripts.result_package import ResultPackage
from wdv3_comfy_test.Scripts.result_files import export_package


class Coordinates(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)

    def test_orders_and_anchors(self):
        box, ref = [100,50,500,250], [0,0,1000,500]
        expected = dict(x1=100,y1=50,x2=500,y2=250,x=100,y=50,w=400,h=200,cx=300,cy=150)
        for group in ORDERS:
            for keys in permutations(group.split(',')):
                p = profile(order=','.join(keys))
                self.assertEqual(project(box,ref,p)['bbox'], [expected[k] for k in keys])
        for i,name in enumerate(('top_left','top','top_right','left','center','right',
                                 'bottom_left','bottom','bottom_right')):
            p = profile('xywh',anchor=name)
            self.assertEqual(project(box,ref,p)['bbox'], [100+200*(i%3),50+100*(i//3),400,200])
        p = profile('xywh',anchor='center',origin='bottom_right',invert_y=True,invert_x=True)
        self.assertEqual(project(box,ref,p)['bbox'], [700,350,400,200])

    def test_moss(self):
        ref=[0,0,1536,1024]
        draft=[176,224,800,864]
        self.assertEqual(project(draft,ref,profile('MOSS Draft'))['bbox'],draft)
        for box in (draft,[176.4,224.2,799.1,863.9]):
            self.assertEqual(project(box,ref,profile('MOSS Layout')),
                             dict(bbox=[-288,-592,352,32],bbox_coord_space='abs_centralized',bbox_format='yxyx'))
        self.assertEqual(project(draft,ref,profile('center_xywh'))['bbox'],[488,544,624,640])

    def test_ranges_templates_and_rounding(self):
        ref = [0,0,1000,500]
        for units,expected in [('normalized',[0,0,1,1]),('percent',[0,0,100,100]),
                               ('signed',[-1,-1,1,1]),('custom',[-2,-2,8,8])]:
            p=profile(units=units,minimum=-2,maximum=8,invert_y=True)
            self.assertEqual(project(ref,ref,p)['bbox'],expected)
        p=profile('normalized',order='y1,x1,y2,x2',template='<bbox>{y1},{x1},{y2},{x2}</bbox>',precision=2)
        self.assertEqual(project([102,75,601,200],ref,p)['text'],'<bbox>0.15,0.1,0.4,0.6</bbox>')
        for mode,expected in [('floor',-4),('ceil',-3),('nearest',-4)]:
            p=profile(origin='center',precision=0,rounding=mode)
            self.assertEqual(project([496.25,1,600,4],ref,p)['bbox'][0],expected)

    def test_invalid(self):
        for value in [dict(order='x1,x1,y2,x2'),dict(order='x,y,w'),dict(order='x1,y1,w,h'),
                      dict(units='guess'),dict(maximum=float('inf')),dict(minimum=1000),
                      dict(precision=True),dict(template='{x1.real}'),dict(template='{x1[0]}'),
                      dict(template='{x1!r}'),dict(template='{foo}'),dict(template='{x1:{w}}')]:
            with self.assertRaises(ValueError):
                profile(**value)
        with self.assertRaises(ValueError):
            profiles([profile(),profile()])
        for size,box in [([0,5],[0,0,1,1]),([2,5],[0,0,3,1]),([2,5],[0,0,float('nan'),1])]:
            with self.assertRaises(ValueError):
                annotate(dict(image_id='x',image_size=size,regions=[dict(bbox=box)]),[profile()])
        for setting in (dict(box='crop_bbox'),dict(reference='parent')):
            with self.assertRaises(ValueError):
                annotate(dict(image_id='x',image_size=[4,5],regions=[dict(bbox=[0,0,2,2],depth=2)]),[setting])

    def test_exif_padding_parent_and_filtered_depth(self):
        path=self.root/'oriented.jpg'
        with Image.new('RGB',(50,100)) as raw:
            exif=raw.getexif()
            exif[274]=6
            raw.save(path,exif=exif)
        image,_=canonical_image(path)
        with image:
            self.assertEqual(image.size,(100,50))
            box=[20,10,40,20]
            crop,view=prepare_region_view(image,dict(image_size=[100,50],bbox=box),
                                           RegionViewConfig(mode='bbox',padding_value=3))
            crop.close()
        parent=dict(region_id=0,region_uid='p',depth=1,bbox=[10,5,50,25],general={},character={})
        child=dict(region_id=0,region_uid='c',parent_region_uid='p',depth=2,bbox=box,view=view,general={},character={})
        detail=dict(image_id='exif',image_size=[100,50],full_image={},detectors=dict(body=[parent],face=[child]))
        settings=[profile('normalized',name='parent',reference='parent'),profile(name='crop',box='crop_bbox')]
        path,_=save_region_results([json.dumps(detail)],self.root,'test',depth_mode='exact',depth_level=2,
                                   coordinate_profiles=settings)
        data=load_export(path)
        row,=data['images'][0]['regions']
        self.assertEqual(row['parent_bbox'],parent['bbox'])
        self.assertEqual(row['coordinates']['parent']['bbox'],[.25,.25,.75,.75])
        self.assertEqual(row['coordinates']['crop']['bbox'],[17,7,43,23])
        self.assertEqual(row['bbox'],box)
        row['coordinates']['parent']['bbox'][0]=0
        with self.assertRaises(ValueError):
            validate_document(data)
        old,_=save_region_results([json.dumps(detail)],self.root,'legacy')
        self.assertEqual(load_export(old)['schema_version'],1)
        new=load_export(reexport(old,self.root/'again.json',[profile('normalized')]))
        self.assertEqual(new['images'][0]['regions'][1]['coordinates']['box']['bbox'],[.2,.2,.4,.4])

    def test_package_assets_replay(self):
        original=frame()
        subpixel=[.15,.2,1.9,1.75]
        original['detectors']['box'][0]['bbox']=subpixel
        before=deepcopy(original)
        package=ResultPackage.from_results(original)
        old=export_package(package,self.root,crops=True,preview=True)
        legacy=load_export(old)
        path=export_package(package,self.root,mode='overwrite',crops=True,preview=True,
                            coordinate_profiles=[profile('normalized',precision=0)])
        data=load_export(path)
        self.assertEqual(data['snapshot_id'],legacy['snapshot_id'])
        self.assertEqual(data['preview'],legacy['preview'])
        for lhs,rhs in zip(legacy['regions'],data['regions'],strict=True):
            for key in ('mask','crop','region_uid','parent_key','local','bbox'):
                self.assertEqual(lhs[key],rhs[key])
        copy=load_export(reexport(path,path.with_name('copy.json'),[profile()]))
        self.assertEqual(copy['regions'][2]['coordinates']['box']['bbox'],subpixel)
        self.assertEqual(copy['regions'][2]['bbox'],[0,0,2,2])
        self.assertEqual(original,before)
        self.assertEqual(package,ResultPackage.from_json(package.to_json()))
