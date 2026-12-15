"""ComfyUI entry points for offline tag comparison and explicit reference release."""
from pathlib import Path
from tempfile import TemporaryDirectory

from comfy_api.latest import io
import folder_paths

from .Scripts import tag_review as review
from .Scripts.review_report import render
from .comfy_input_help import string_input


ROOT = Path(__file__).resolve().parent


def output():
    return review.inside(Path(folder_paths.get_output_directory()).resolve(), 'wdv3/tag-review')


def check_inputs(mode, dataset_folder='', current_packages='', previous_packages='',
                 reference_version='', verified_txt=False, **kwargs):
    if mode == 'packages':
        if not dataset_folder or not current_packages:
            raise ValueError('Укажите dataset_folder и current_packages')
        if not (previous_packages or verified_txt or reference_version):
            raise ValueError('Нужны previous_packages или эталон')
    for path in (dataset_folder, current_packages, previous_packages):
        if path and not Path(path).is_dir():
            raise ValueError(f'Нет папки: {path}')
    if reference_version and not Path(reference_version).is_file():
        raise ValueError('Нет файла reference_version')


def example(root):
    from PIL import Image, ImageDraw
    before, after = {}, {}
    for i, shape in enumerate(('ellipse','rectangle','ellipse')):
        name = f'{i+1}.png'
        image = Image.new('RGB',(480,320),'#13243a')
        getattr(ImageDraw.Draw(image), shape)((120,40,360,280), fill=['#74ddbf','#ffbe70','#95c1fa'][i])
        image.save(root/name)
        before[name] = dict(snapshot_id='a'+str(i), tags=['square'] if i==1 else [])
        after[name] = dict(snapshot_id='b'+str(i), tags=['circle'], model='Demo WD',
                           checksum=review.digest(name), regions=[dict(source='shape',bbox=[110,30,370,290],
                           local=dict(general={'circle':.8},decisions={'general':{'circle':{'rule':'score > 0.35'}}}))])
    (root/'2.txt').write_text('square')
    return review.dataset(root, read_txt=True, dataset_id='demo-v1'), before, after


class CompareTags(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id='WDV3CompareTags', display_name='WDV3 Compare Tags',
            category='WDV3/Output', is_output_node=True, not_idempotent=True,
            description='Проверка изменений тегов без запуска моделей. Откройте report.html в output/wdv3/tag-review.',
            inputs=[
                io.Combo.Input('mode', options=['demo','packages','Test_Yolo_WD'],
                               tooltip='demo — три фигуры, packages — папки запусков, Test_Yolo_WD — архивный тест.'),
                string_input('dataset_folder', default='', tooltip='Корневая папка изображений. В архивном режиме пусто = локальная копия проекта.'),
                string_input('current_packages', default='', tooltip='Текущая папка с .package/manifest.json.'),
                string_input('previous_packages', default='', tooltip='Предыдущая папка пакетов. Пусто — сравнить только с эталоном.'),
                io.Boolean.Input('verified_txt', default=False, tooltip='Считать соседние TXT проверенными вручную. Версия имеет приоритет.'),
                string_input('reference_version', default='', tooltip='Файл версии из Release Tag Reference. Пусто — начать с TXT или без эталона.')],
            outputs=[io.String.Output('report_html',tooltip='Путь к HTML-галерее.'),
                     io.String.Output('comparison_json',tooltip='Снимок сравнения для выпуска версии.')])

    @classmethod
    def execute(cls, mode, dataset_folder='', current_packages='', previous_packages='',
                verified_txt=False, reference_version=''):
        check_inputs(mode,dataset_folder,current_packages,previous_packages,reference_version,verified_txt)
        with TemporaryDirectory() as tmp:
            if mode == 'demo':
                root = Path(tmp)
                ref, before, after = example(root)
            else:
                root = Path(dataset_folder) if dataset_folder else ROOT/'temp/readme-benchmark/dataset'
                ref = review.dataset(root, read_txt=verified_txt and not reference_version)
                if mode == 'Test_Yolo_WD':
                    before, after = review.archive(ROOT/'docs/benchmarks/2026-11-05-test-yolo-wd',ref)
                else:
                    before = review.packages(previous_packages,root,ref) if previous_packages else None
                    after = review.packages(current_packages,root,ref)
            if reference_version:
                ref = review.version(reference_version,ref)
            path = render(review.compare(ref,after,before),root,output())
        paths = [str(path),str(path.with_name('comparison.json'))]
        return io.NodeOutput(*paths, ui={'text':paths})


class ReleaseReference(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id='WDV3ReleaseReference', display_name='WDV3 Release Tag Reference',
            category='WDV3/Output', is_output_node=True, not_idempotent=True,
            description='Создаёт версию разметки по сохранённому отчёту и решениям из браузера.',
            inputs=[string_input('comparison_file', default='', tooltip='Исходный comparison.json из папки отчёта.'),
                    string_input('feedback_file', default='', tooltip='Скачанный из этого отчёта feedback.json.')],
            outputs=[io.String.Output('reference_version',tooltip='Укажите этот файл в Compare Tags при следующем сравнении.')])

    @classmethod
    def execute(cls, comparison_file, feedback_file):
        report = review.read(review.inside(output(),comparison_file))
        path = review.release(review.inside(output(),'versions'),report,review.read(feedback_file))
        return io.NodeOutput(str(path),ui={'text':[str(path)]})
