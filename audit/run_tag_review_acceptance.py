"""Verify archived deltas and unlabelled real package round-trips without inference."""
from base64 import b64decode
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

from Scripts import tag_review as review
from Scripts.review_report import render
from Scripts.result_files import export_package
from Scripts.result_package import ResultPackage
from audit.test_result_package import frame

ROOT = Path(__file__).resolve().parents[1]


def round_trip(work, root, ref, before, after, name, tag):
    report = review.compare(ref,after,before)
    html = render(report,root,work)
    report = review.read(html.with_name('comparison.json'))
    key = ref['frames'][name]['key']
    session = dict(schema=1, base=report['base'], comparison=report['comparison'],
                   events=[dict(id='fixture',time='12:31',key=key,tag=tag,decision='positive')])
    path = review.release(work/'versions',report,session)
    updated = review.version(path,ref)
    revised = review.compare(updated,after,before)
    assert revised['comparison'] == report['comparison']
    assert revised['summary']['counts']['restored'] == report['summary']['counts'].get('restored',0)+1
    assert review.compare(ref,after,before) == report
    return html


def main():
    def forbid(event, args):
        if event == 'import' and args[0].split('.')[0] in ('torch','timm','ultralytics','transformers'):
            raise AssertionError(f'Unexpected model dependency: {args[0]}')

    sys.addaudithook(forbid)
    with TemporaryDirectory(dir=ROOT/'temp') as tmp:
        work = Path(tmp)
        root = work/'dataset'
        original = ROOT/'temp/readme-benchmark/dataset'
        benchmark = ROOT/'docs/benchmarks/2026-11-05-test-yolo-wd'
        for name in review.read(benchmark/'manifest.json')['reference_hashes']:
            target = review.inside(root,name)
            target.parent.mkdir(exist_ok=True,parents=True)
            shutil.copyfile(review.inside(original,name),target)
        ref = review.dataset(root,read_txt=True)
        before, after = review.archive(benchmark,ref)
        result = review.compare(ref,after,before)
        matches = [r for r in result['rows'] if r['tag']=='hoodie' and r['delta']=='added'
                   and r['status']=='unchecked' and r['name'].startswith('Wide_shot/')]
        assert len(matches)==7 and len(ref['orphans'])==4 and len(before)==len(after)==108
        assert all(set(ref['labels'][ref['frames'][r['image']]['key']]['positive'])==set(r['truth'])
                   for r in review.read(benchmark/'per-image.json'))
        round_trip(work,root,ref,before,after,matches[0]['name'],'hoodie')
        assert review.dataset(root,read_txt=True)==ref
        print('Archive:',result['summary'],'hoodie:',len(matches),'orphans:',len(ref['orphans']))

        root = work/'unlabelled'
        (root/'a').mkdir(parents=True)
        source = frame()
        name = source['dataset_relative_path']
        (root/name).write_bytes(b64decode(source['image_png']))
        ref = review.dataset(root)
        runs = []
        for tag in ('portrait','hair'):
            source['merged_tags'] = {'general':{tag:.7}}
            source['detectors']['face'][0]['member_scores'] = {'vit':{'general':{'hair':.72}}}
            export_package(ResultPackage.from_results(source),work/tag)
            runs.append(review.packages(work/tag,root,ref))
        page = round_trip(work,root,ref,*runs,name,'hair')
        assert 'member_scores.vit.general' in page.read_text(encoding='utf-8')
        print('Unlabelled:', review.compare(ref,runs[1],runs[0])['summary'])


if __name__ == '__main__':
    main()
