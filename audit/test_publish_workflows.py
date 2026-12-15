import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from audit.publish_workflows import publish, FOLDER


class PublicationTests(unittest.TestCase):
    def test_preserve_edits_and_ignore_other_json(self):
        with TemporaryDirectory() as work:
            root = Path(work)
            graph = root / 'test.json'
            graph.write_text(json.dumps(dict(nodes=[dict(id=1, type='WDV3Preview')], links=[])))
            other = root / 'report.json'
            other.write_text('{"images":[]}')
            sources = [(graph, 'Test'), (other, 'Report')]
            path, = publish(root, sources)
            self.assertEqual(publish(root, sources), [path])
            edited = graph.read_bytes().replace(b'WDV3Preview', b'WDV3Tagger')
            path.write_bytes(edited)
            copy, = publish(root, sources)
            self.assertEqual(path.read_bytes(), edited)
            self.assertEqual(copy.read_bytes(), graph.read_bytes())
            self.assertEqual(publish(root, sources), [copy])
            self.assertEqual(set((root / FOLDER).iterdir()), {path, copy})
