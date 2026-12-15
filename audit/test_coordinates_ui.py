"""ComfyUI execution of the published coordinate graph and package paths."""
import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image
from audit.test_child_subtraction_ui import WorkflowCase, PACKAGE
from audit.test_comfy_nodes import runtime, nodes as adapters
from audit.test_result_package import frame
from wdv3_comfy_test import comfy_ui_nodes as ui
from wdv3_comfy_test.Scripts.coordinate_export import load_export
from wdv3_comfy_test.Scripts.result_package import ResultPackage


class CoordinateGraph(WorkflowCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)

    def test_graph(self):
        import execution
        import folder_paths
        import nodes
        prompt,_ = self.prompt_from_example('comfyui_wdv3_coordinate_settings.json')
        save, = [v for v in prompt.values() if v['class_type']=='WDV3SaveRegionResults']
        save['inputs']['output_directory'] = str(self.root)
        with patch.dict(nodes.NODE_CLASS_MAPPINGS,PACKAGE.NODE_CLASS_MAPPINGS), \
                patch.object(folder_paths,'temp_directory',str(self.root)):
            valid = asyncio.run(execution.validate_prompt('coordinates',prompt,None))
            self.assertTrue(valid[0],valid)
            self.assertFalse(valid[3],valid)
            server = SimpleNamespace(client_id=None,send_sync=lambda *args:None)
            executor = execution.PromptExecutor(server,cache_args={'ram':0,'ram_inactive':0})
            executor.execute(prompt,'coordinates',execute_outputs=valid[2])
            self.assertTrue(executor.success,executor.status_messages)
        doc = load_export(self.root/'coordinates-demo.regions.json')
        face, = [r for r in doc['images'][0]['regions'] if r['source']=='face' and r['region_id']==1]
        self.assertEqual(face['bbox'],[100,0,150,50])
        values = face['coordinates']
        self.assertEqual(values['moss']['bbox'],[-50,0,0,50])
        self.assertEqual(values['moss']['text'],'<bbox>-50,0,0,50</bbox>')
        self.assertEqual(values['relative']['bbox'],[.25,.25,.5,.5])
        self.assertEqual(values['shuffled']['bbox'],[100,150,0,50])
        print('PASS face #1',values)

    def test_settings_and_package(self):
        make = PACKAGE.NODE_CLASS_MAPPINGS['WDV3CoordinateSettings'].execute
        one = make(preset='MOSS Layout',profile_name='moss')[0]
        chain = make(previous_profiles=one,profile_name='other',coordinate_order='y,x,h,w',anchor='center')[0]
        settings = ui.WDResultSaveSettings.execute(save_package=True,coordinate_profiles=chain)[0]
        with patch.object(ui,'preset_directory',return_value=self.root):
            ui.WDSaveConfig.execute('coords',False,save_settings=settings)
            loaded = ui.WDLoadConfig.execute('Saved: coords')
        self.assertEqual(loaded[10],settings)
        self.assertEqual(loaded[12],chain)
        package = ResultPackage.from_results(frame())
        ui.WDSaveResult.execute(tags=['tag'],output_directory=[str(self.root)],filename=['demo'],
            result_index=[0],save_txt=[True],save_json=[False],overwrite=[False],
            result_package=[package],save_settings=[loaded[10]])
        doc = load_export(self.root/'demo.package/manifest.json')
        self.assertEqual(doc['regions'][1]['coordinates']['other']['bbox'],[2,2,2,2])

    def test_folder(self):
        import torch
        path = self.root/'image.png'
        with Image.new('RGB',(16,10),'white') as image:
            image.save(path)
        def detector(*args,**kwargs):
            return [SimpleNamespace(boxes=[SimpleNamespace(xyxy=torch.tensor([[1.,2.,8.5,9.]]))])]
        stack = ([adapters.DetectorConfig('face','demo.pt')],{'demo.pt':detector})
        settings = ui.WDResultSaveSettings.execute(save_package=True,coordinate_profiles=[
            dict(preset='normalized'),dict(name='crop',box='crop_bbox')])[0]
        ui.WDTagFolder.execute(dict(root=self.root,paths=[path]),runtime(),{},False,False,
                               str(self.root/'out'),False,1,detectors=stack,save_settings=settings)
        doc = load_export(self.root/'out/image.png.package/manifest.json')
        self.assertEqual(doc['regions'][0]['coordinates']['box']['bbox'],[1/16,.2,8.5/16,.9])
        self.assertEqual(doc['regions'][0]['coordinates']['crop']['bbox'],[1,2,8,9])
        self.assertEqual(doc['regions'][0]['bbox'],[1,2,9,9])
