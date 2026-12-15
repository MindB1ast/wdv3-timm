"""Compare local WD scores on one saved full-frame SAM mask, without re-segmenting."""
import argparse
import csv
from hashlib import sha256
from html import escape
import json
from pathlib import Path

import numpy as np
from PIL import Image

from audit.test_comfy_nodes import nodes
from wdv3_comfy_test.Scripts.mask_ops import mask_bbox, mask_digest
from wdv3_comfy_test.Scripts.regions import prepare_region_view
from wdv3_comfy_test.Scripts.region_tagging import RegionTagger
from wdv3_comfy_test.Scripts.sam_config import wd_config, wd_settings


COLORS = {'Белый':'#FFFFFF', 'Чёрный':'#000000', 'Серый':'#808080', 'Синий':'#0000FF'}
THRESHOLDS = {'general':.35, 'character':.75}


def compare(root):
    with Image.open(root/'image.png') as source, Image.open(root/'mask.png') as saved:
        image = source.convert('RGB')
        mask = np.array(saved.convert('L')) > 0
    box = mask_bbox(mask)
    if not box or mask.shape != (image.height, image.width):
        raise ValueError('Expected one nonempty full-frame SAM mask')
    x,y,r,b = box
    visible = mask[y:b,x:r]
    if visible.all():
        raise ValueError('No visible background in this mask')
    wd = nodes.WDModelLoader().load('vit','cpu',False)[0]
    tagger = RegionTagger(wd.model,wd.transform,wd.labels,wd.device)
    report = dict(model=wd.persistent_identity, image_sha256=sha256(image.tobytes()).hexdigest(),
                  mask_sha256=mask_digest(mask), bbox=box, thresholds=THRESHOLDS, results={})
    original = np.asarray(image)[y:b,x:r]
    for name,color in COLORS.items():
        config = wd_config(wd_settings('px',0,color),'mask')
        crop,view = prepare_region_view(image,dict(image_size=list(image.size),bbox=box),config,mask)
        with crop:
            pixels = np.asarray(crop)
            np.testing.assert_array_equal(pixels[visible],original[visible])
            assert (pixels[~visible] == config.background_rgb).all()
            crop.save(root/(color[1:]+'.png'))
            raw = tagger.score_batch([crop])[0]
            scores = {k:{tag:float(score) for tag,score in raw[k].items()} for k in THRESHOLDS}
            report['results'][name] = dict(view=view, scores=scores)
    (root/'scores.json').write_text(json.dumps(report,ensure_ascii=False),encoding='utf8')
    render(root)


def render(root):
    data = json.loads((root/'scores.json').read_bytes())
    rows = []
    for category,threshold in data['thresholds'].items():
        series = [data['results'][name]['scores'][category] for name in COLORS]
        assert all(scores.keys() == series[0].keys() for scores in series)
        for tag in series[0]:
            values = [scores[tag] for scores in series]
            rows.append([category,tag,*values,max(values)-min(values),threshold,
                         ', '.join(name for name,v in zip(COLORS,values) if v > threshold)])
    rows.sort(key=lambda row: -row[6])
    with (root/'comparison.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['Категория','Тег',*COLORS,'Разброс','Порог','Принят'])
        writer.writerows(rows)
    with (root/'comparison.csv').open(encoding='utf-8-sig') as stream:
        reader = csv.reader(stream)
        next(reader)
        for category,tag,*fields in reader:
            for name,value in zip(COLORS,fields):
                assert float(value) == data['results'][name]['scores'][category][tag]
    html = ['''<!doctype html><meta charset="utf-8"><title>SAM · влияние фона</title>
    <style>body{background:#191c22;color:#eef;font:16px system-ui;margin:3%}
    main{max-width:1060px;margin:auto}section{display:flex;gap:1%}figure{margin:0;width:24%}
    img{width:100%}table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}
    th,td{padding:7px;text-align:right;border-bottom:1px solid #3c4350}td:first-child{text-align:left}
    b{color:#81ecc1}th{position:sticky;top:0;background:#292f39}a{color:#9bcfff}</style>
    <main><h1>Один объект SAM · четыре фона</h1>''',
            f"<p>{escape(data['model']['model_id'])} · bbox {data['bbox']} · mask · 0 px</p><section>"]
    for name,color in COLORS.items():
        html.append(f'<figure><img src="{color[1:]}.png"><figcaption>{name} {color}</figcaption></figure>')
    html.append('''</section><p><b>Зелёный</b> — оценка выше порога (general 35%, character 75%).
    Δ — разница между максимумом и минимумом в процентных пунктах. Показаны теги с оценкой от 5% хотя бы на одном фоне.
    <a href="comparison.csv">Все оценки CSV</a></p><table><tr><th>Тег</th>''' +
                ''.join(f'<th>{name}</th>' for name in COLORS) + '<th>Δ</th></tr>')
    for category,tag,*fields in rows:
        values,spread,threshold = fields[:4],fields[4],fields[5]
        if max(values) < .05:
            continue
        cells = [f'<b>{v:.2%}</b>' if v > threshold else f'{v:.2%}' for v in values]
        html.append(f'<tr><td>{escape(tag)}</td>'+''.join(f'<td>{s}</td>' for s in cells)+f'<td>{100*spread:.2f}</td></tr>')
    (root/'index.html').write_text('\n'.join(html)+ '</table></main>',encoding='utf8')
    print(len(rows), 'tags;', sum(min(r[2:6]) <= r[7] < max(r[2:6]) for r in rows), 'threshold crossings')
    for row in rows[:10]:
        print(row[1], *(f'{score:.2%}' for score in row[2:6]))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path,help='Directory containing image.png and mask.png')
    parser.add_argument('--render-only',action='store_true')
    args = parser.parse_args()
    (render if args.render_only else compare)(args.directory)
