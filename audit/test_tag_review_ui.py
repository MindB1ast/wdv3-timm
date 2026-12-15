import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from audit.test_child_subtraction_ui import WorkflowCase, PACKAGE
from wdv3_comfy_test.comfy_review_nodes import CompareTags, ReleaseReference, review


class ReviewUI(WorkflowCase):
    def test_graph(self):
        import execution
        import nodes
        graph = review.read(Path(__file__).parents[1]/'examples/comfyui_wdv3_tag_delta_review.json')
        compare, html, data = graph['nodes']
        self.assertEqual([link[2] for link in graph['links']], [0,1])
        self.assertEqual([n['type'] for n in (html,data)], ['PreviewAny']*2)
        schema = CompareTags.INPUT_TYPES()['required']
        inputs = dict(zip(schema,compare['widgets_values'],strict=True))
        prompt = {'1':dict(class_type=compare['type'],inputs=inputs)}
        with patch.dict(nodes.NODE_CLASS_MAPPINGS,PACKAGE.NODE_CLASS_MAPPINGS):
            valid = asyncio.run(execution.validate_prompt('delta',prompt,None))
            self.assertTrue(valid[0],valid)
            server = SimpleNamespace(client_id=None,send_sync=lambda *args:None)
            executor = execution.PromptExecutor(server,cache_args={'ram':0,'ram_inactive':0})
            executor.execute(prompt,'delta',execute_outputs=valid[2])
            self.assertTrue(executor.success,executor.status_messages)
        path, = self.root.rglob('comparison.json')
        report = review.read(path)
        self.assertEqual(report['summary']['counts'],dict(unchecked=3,lost=1))
        self.assertEqual(report['summary']['changed'],3)

    def setUp(self):
        import folder_paths
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        output = patch.object(folder_paths,'get_output_directory',return_value=tmp.name)
        output.start()
        self.addCleanup(output.stop)

    def test_api(self):
        html, path = CompareTags.execute(mode='demo').result
        self.assertTrue(Path(html).is_file())
        report = review.read(path)
        key = report['reference']['frames']['1.png']['key']
        feedback = self.root/'feedback.json'
        review.write_json(feedback, dict(schema=1,base=report['base'],comparison=report['comparison'],
                          events=[dict(id='a',key=key,tag='circle',decision='positive',time='12:30')]))
        with self.assertRaisesRegex(ValueError,'Outside'):
            ReleaseReference.execute(str(feedback),str(feedback))
        version = ReleaseReference.execute(path,str(feedback))[0]
        updated = review.read(CompareTags.execute(mode='demo',reference_version=version)[1])
        self.assertEqual(updated['summary']['counts'], dict(lost=1,restored=1,unchecked=2))
