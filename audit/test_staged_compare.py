"""Тесты оценщика audit/staged_compare.py на синтетических фикстурах.

Поднимается настоящее приложение Manager (manager.api.create_app) на
временных данных; через реализованные маршруты строится полный слепой прогон
пилота: полное кадровое измерение 3.1, передача детекторной базы, агентные
этапы, Direct и финальные черновики с контрольными точками. Оценивщик
подключается к этому же приложению через транспорт TestClient — сокеты не
открываются, живой Manager, реальный reference.json и файлы эксперимента не
затрагиваются.

Методика: три эталона general из reference.json (current — актуальный
Danbooru, normalized — подпись пользователя после алиасов, new — добавления
сообщества), ни один не является предсказанием Manager. Алиасы объединяются
со всех кадров (doughnut -> donut из кадра 1 применяется к предсказаниям
кадра 4). Теги вне словаря Huge (puppy в эталоне, pon_de_ring в предсказании)
не отбрасываются. Фикстура содержит явный удалённый тег (red_eyes теряется
на объединении кадра 3) и добавления на каждом этапе.
"""

import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient
from PIL import Image

from audit import staged_compare
from manager.api import create_app

PORT = 18769
ORIGIN = f"http://127.0.0.1:{PORT}"

VOCABULARY = (
    "tag_id,name,category,count\n"
    "1,solo,0,999\n"
    "2,red_eyes,0,500\n"
    "3,skirt,0,300\n"
    "4,black_skirt,0,120\n"
    "5,miniskirt,0,90\n"
    "6,box,0,80\n"
    "7,happy_birthday,0,10\n"
    "8,holding,0,50\n"
    "9,blush,0,60\n"
    "10,sneakers,0,40\n"
    "11,dog,0,70\n"
    "14,donut,0,85\n"
    "12,oshino_shinobu,4,200\n"
    "13,general,9,9999\n"
)

# Кадр 1: алиас doughnut->donut объявлен здесь и действует на все кадры;
# удаление blush на объединении; donut принят исправлением Direct.
# Кадр 2: без детекций; добавление sneakers на объединении.
# Кадр 3: red_eyes покрыт полным кадром и удалён на объединении (потеря);
# пустой третий эталон new.
# Кадр 4: предсказание детектора содержит старое имя doughnut — применяется
# алиас кадра 1; эталон содержит puppy вне словаря Huge, предсказание
# pon_de_ring тоже вне словаря и не отбрасывается.
FRAMES = [
    {
        "filename": "01.png",
        "post": 959816,
        "full": ["solo", "red_eyes", "black_skirt", "box", "holding", "blush", "oshino_shinobu"],
        "regions": [
            ("person-1", [2, 2, 20, 20], ["happy_birthday", "sneakers"]),
            ("face-1", [21, 21, 30, 30], ["red_eyes"]),
        ],
        "handoff_root": ["happy_birthday", "sneakers", "red_eyes"],
        "merge": [
            "solo", "red_eyes", "black_skirt", "box", "holding",
            "happy_birthday", "sneakers", "miniskirt", "oshino_shinobu",
        ],
        "findings": [
            {
                "subject": "donut",
                "regions": [],
                "comment": "не отмечен пончик в коробке",
                "issue": "missing",
                "severity": "important",
                "confidence": "high",
            }
        ],
        "corrections": [
            "solo", "red_eyes", "black_skirt", "box", "holding",
            "happy_birthday", "sneakers", "miniskirt", "donut", "oshino_shinobu",
        ],
        "final": [
            "solo", "red_eyes", "black_skirt", "miniskirt", "box", "donut",
            "happy_birthday", "holding", "sneakers", "oshino_shinobu",
        ],
        "observations": [("коробка с пончиками на столе", 800)],
        "research": ["miniskirt"],
        "reference": {
            "original": ["solo", "red_eyes", "black_skirt", "box", "happy_birthday", "holding"],
            "normalized": ["solo", "red_eyes", "black_skirt", "box", "happy_birthday", "holding"],
            "current": [
                "solo", "red_eyes", "black_skirt", "box", "happy_birthday",
                "holding", "donut", "sneakers", "miniskirt",
            ],
            "new": ["donut", "sneakers", "miniskirt"],
            "renamed": {"doughnut": "donut"},
        },
    },
    {
        "filename": "02.png",
        "post": 959817,
        "full": ["solo", "skirt", "blush", "oshino_shinobu"],
        "regions": [],
        "handoff_root": ["solo", "skirt", "blush", "oshino_shinobu"],
        "merge": ["solo", "skirt", "sneakers", "blush", "oshino_shinobu"],
        "findings": [
            {
                "subject": "lap_dog",
                "regions": [],
                "comment": "возможна собака, требует проверки пикселей",
                "issue": "uncertain",
                "severity": "detail",
                "confidence": "low",
            }
        ],
        "corrections": None,
        "final": ["solo", "skirt", "sneakers", "blush", "oshino_shinobu"],
        "observations": [("на ногах кеды", 600)],
        "research": [],
        "reference": {
            "original": ["solo", "skirt", "doughnut"],
            "normalized": ["solo", "skirt", "donut"],
            "current": ["solo", "skirt", "sneakers", "dog"],
            "new": ["sneakers", "dog"],
            "renamed": {},
        },
    },
    {
        "filename": "03.png",
        "post": 959818,
        "full": ["solo", "red_eyes", "holding"],
        "regions": [("person-3", [3, 3, 22, 22], ["holding"])],
        "handoff_root": ["holding"],
        "merge": ["solo", "holding"],
        "findings": [
            {
                "subject": "red_eyes",
                "regions": [],
                "comment": "глаза кажутся красными",
                "issue": "missing",
                "severity": "detail",
                "confidence": "low",
            }
        ],
        "corrections": None,
        "final": ["solo", "holding"],
        "observations": [("персонаж держит коробку", 700)],
        "research": [],
        "reference": {
            "original": ["solo", "red_eyes", "holding"],
            "normalized": ["solo", "red_eyes", "holding"],
            "current": ["solo", "red_eyes", "holding"],
            "new": [],
            "renamed": {},
        },
    },
    {
        "filename": "04.png",
        "post": 959819,
        "full": ["solo", "box", "general", "oshino_shinobu"],
        "regions": [("person-4", [4, 4, 24, 24], ["box", "doughnut"])],
        "handoff_root": ["box", "doughnut"],
        "merge": ["box", "doughnut", "solo", "pon_de_ring"],
        "findings": [],
        "corrections": None,
        "final": ["solo", "box", "donut", "pon_de_ring"],
        "observations": [("коробка на переднем плане", 500)],
        "research": [],
        "reference": {
            "original": ["solo", "box", "doughnut"],
            "normalized": ["solo", "box", "donut"],
            "current": ["solo", "box", "donut", "dog", "puppy"],
            "new": ["dog", "puppy"],
            "renamed": {},
        },
    },
]


class CountingTransport(httpx.BaseTransport):
    """Обёртка синхронного транспорта TestClient с журналом вызовов.

    Оценивщик работает через собственный httpx.Client; сокеты не открываются —
    запросы уходят в то же приложение через транспорт starlette TestClient.
    """

    def __init__(self, inner):
        self.inner = inner
        self.calls = []

    def handle_request(self, request):
        response = self.inner.handle_request(request)
        self.calls.append((request.method, request.url.path))
        return response

    def close(self):
        self.inner.close()


class StagedCompare(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.blind = root / "Blind"
        self.blind.mkdir()
        for spec in FRAMES:
            Image.new("RGB", (32, 32), "red").save(self.blind / spec["filename"])
        models = root / "models" / "huge"
        models.mkdir(parents=True)
        self.selected_tags = models / "selected_tags.csv"
        self.selected_tags.write_text(VOCABULARY, encoding="utf8")
        self.data = root / "data"
        app = create_app(self.data, root / "models")
        self.client = TestClient(
            app, base_url=ORIGIN + "/api/", headers={"origin": ORIGIN}
        )
        self.addCleanup(self.client.close)
        self.transport = CountingTransport(self.client._transport)
        self.reference = root / "reference.json"
        self.reference.write_text(
            json.dumps(
                [
                    {"filename": spec["filename"], "post": spec["post"]} | spec["reference"]
                    for spec in FRAMES
                ],
                ensure_ascii=False,
            ),
            encoding="utf8",
        )
        self.report = root / "compare.md"
        self.frames_json = root / "compare.json"
        self.root_id = self.client.post(
            "roots", params={"path": str(self.blind), "ro": False}
        ).raise_for_status().json()
        self.client.post("scan", params={"root": self.root_id}).raise_for_status()
        rows, page = [], 1
        while True:
            data = self.get("images", page=page)
            rows += data["items"]
            if len(data["items"]) < 48 or len(rows) >= data["count"]:
                break
            page += 1
        self.images = rows
        self.assertEqual(len(self.images), 4)

    def post(self, path, /, **data):
        return self.client.post(path, json=data).raise_for_status().json()

    def get(self, path, **params):
        return self.client.get(path, params=params).raise_for_status().json()

    def build_pilot(self, skip_checkpoint=(), drop_direct=False, reuse_handoff=()):
        """Синтетический слепой прогон пилота через реализованные маршруты."""
        tag_method = self.post(
            "methods",
            stage="tag",
            name="WDV3 Tagger",
            procedure="пилот staged-procedure",
            reason="test",
        )
        self.client.post(
            f"methods/{tag_method}/accept", params={"expected": 0}
        ).raise_for_status()
        review_method = self.post(
            "methods",
            stage="tag_description_review",
            name="Tag Description Review",
            procedure="direct",
            reason="test",
        )
        self.client.post(
            f"methods/{review_method}/accept", params={"expected": 0}
        ).raise_for_status()
        full_run = self.post("runs", stage="tag")["run"]
        info = {"finals": {}, "heads": {}, "stamps": {}, "runs": {}}
        for spec, row in zip(FRAMES, self.images):
            image, head, stamp = row["id"], row["head"], row["stamp"]
            info["heads"][image] = head
            info["stamps"][image] = stamp
            region_draft = self.client.post(
                f"regions/{image}",
                json={
                    "parent": head,
                    "stamp": stamp,
                    "run": full_run,
                    "reason": (
                        f"staged-pilot:full:{image}:region область всего кадра; "
                        f"основание head={head},stamp={stamp}"
                    ),
                    "operations": [
                        {"alias": "full", "name": "full-frame", "bbox": [0, 0, 32, 32]}
                    ],
                },
            ).raise_for_status().json()
            full_version = self.post(
                f"proposals/{image}",
                parent=region_draft["draft"],
                stamp=stamp,
                run=full_run,
                text=", ".join(spec["full"]),
                reason=(
                    f"staged-pilot:full:{image}:caption полное кадровое измерение; "
                    f"основание head={head},stamp={stamp}"
                ),
            )
            self.post(
                "attempts",
                event=f"staged-pilot-full-{image}",
                task=f"staged-pilot-full-{image}",
                kind="staged_measure",
                question="Полное кадровое измерение пилота",
                subject="full-frame",
                image=image,
                version=full_version,
                run=full_run,
                agent="staged_measure",
                agent_version="1",
                actions=[
                    f"propose_regions:{region_draft['draft']}",
                    f"region-wd:huge:job{image}",
                    f"propose_caption:{full_version}",
                ],
                evidence=[
                    f"job:j{image}",
                    "profile:huge",
                    "weights:abcdef0123456789",
                    "general:0.35",
                    "character:0.75",
                    f"basis:head={head},stamp={stamp}",
                    f"tags:{len(spec['full'])}",
                ],
                outcome="success",
                result=f"полный кадр: {len(spec['full'])} тегов; версия {full_version}",
                duration_ms=1200 + image,
            )
            run_i = self.post("runs", stage="tag", parameters={"threshold": 0.35})["run"]
            info["runs"][image] = run_i
            self.post(
                "tag/selection",
                run=run_i,
                root=self.root_id,
                instruction="пилот staged-pilot",
                mode="new",
                image=image,
                images=[],
                path="",
                all_frames=False,
                limit=None,
                missing_txt=False,
            )
            regions_draft = None
            if spec["regions"]:
                operations = [
                    {"alias": f"a{n}", "name": name, "bbox": bbox, "text": ", ".join(tags)}
                    for n, (name, bbox, tags) in enumerate(spec["regions"], 1)
                ]
                regions_draft = self.client.post(
                    f"regions/{image}",
                    json={
                        "parent": head,
                        "stamp": stamp,
                        "run": run_i,
                        "reason": (
                            f"staged-pilot:handoff:{image}:regions передача областей "
                            f"импорта; основание head={head},stamp={stamp}"
                        ),
                        "operations": operations,
                    },
                ).raise_for_status().json()["draft"]
            handoff_version = self.post(
                f"proposals/{image}",
                parent=regions_draft or head,
                stamp=stamp,
                run=run_i,
                text=", ".join(spec["handoff_root"]),
                reason=(
                    f"staged-pilot:handoff:{image}:caption передача корневых тегов; "
                    f"основание head={head},stamp={stamp}"
                ),
            )
            hand_evidence = [
                f"import:{40 + 2 * image}",
                f"import:{41 + 2 * image}",
                f"full:{full_version}",
                f"caption-draft:{handoff_version}",
                f"basis:head={head},stamp={stamp}",
                f"regions:{len(spec['regions'])}",
                f"root-tags:{len(spec['handoff_root'])}",
                f"root-tags-source:import:{40 + 2 * image},import:{41 + 2 * image}",
                "detector-sources:"
                + ("yolo-person,yolo-face" if spec["regions"] else "none"),
            ]
            if not spec["regions"]:
                hand_evidence.append("limitation:no-detector-regions")
            actions = [f"import:{40 + 2 * image}", f"propose_caption:{handoff_version}"]
            if regions_draft:
                actions.insert(1, f"propose_regions:{regions_draft}")
            self.post(
                "attempts",
                event=f"staged-pilot-handoff-{image}",
                task=f"staged-pilot-handoff-{image}",
                kind="staged_handoff",
                question="Передача детекторной базы в черновик ветки tag",
                subject="detector-base",
                image=image,
                version=handoff_version,
                run=run_i,
                agent="staged_measure",
                agent_version="1",
                actions=actions,
                evidence=hand_evidence,
                outcome="success",
                result=(
                    f"детекторная база передана: {len(spec['regions'])} областей, "
                    f"{len(spec['handoff_root'])} корневых тегов"
                ),
                duration_ms=800 + image,
            )
            for n, (subject_text, duration) in enumerate(spec["observations"], 1):
                self.post(
                    "attempts",
                    event=f"staged-observe-{image}-{n}",
                    task=f"staged-observe-{image}",
                    kind="observation",
                    question="визуальный этап: наблюдение обычными словами",
                    subject=subject_text,
                    region="",
                    image=image,
                    version=handoff_version,
                    run=run_i,
                    agent="wdv3-tagger",
                    agent_version="1",
                    actions=["view_frame"],
                    outcome="success",
                    result=f"наблюдение: {subject_text}",
                    evidence=["окно:1"],
                    duration_ms=duration,
                )
            for n, term in enumerate(spec["research"], 1):
                self.post(
                    "attempts",
                    event=f"staged-research-{image}-{n}",
                    task=f"staged-research-{image}",
                    kind="tag_discovery",
                    question=f"подтверждение термина {term}",
                    subject=term,
                    region="",
                    image=image,
                    version=handoff_version,
                    run=run_i,
                    agent="tag-discovery",
                    agent_version="1",
                    actions=[f"danbooru_search:names:{term}"],
                    outcome="success",
                    result=f"название подтверждено: {term}",
                    evidence=[f"wiki:{term}"],
                    duration_ms=400,
                )
            merge_version = handoff_version if image in reuse_handoff else self.post(
                f"proposals/{image}",
                parent=handoff_version,
                stamp=stamp,
                run=run_i,
                text=", ".join(spec["merge"]),
                reason=f"staged-pilot:merge:{image} объединение базы и наблюдений",
            )
            direct_run = self.post("runs", stage="tag_description_review")["run"]
            look = self.post(
                "review/input",
                run=direct_run,
                image=image,
                version=merge_version,
                scene=f"первый осмотр черновика {merge_version}",
            )
            self.post(
                "review/report",
                run=direct_run,
                observation=look["observation"],
                task=f"direct-review-{image}",
                model="test-reviewer",
                summary="проверка черновика выполнена",
                coverage=["кадр целиком"],
                findings=spec["findings"],
                limitations=[],
                incomplete="",
            )
            corrections_version = None
            if spec["corrections"]:
                corrections_version = self.post(
                    f"proposals/{image}",
                    parent=merge_version,
                    stamp=stamp,
                    run=run_i,
                    text=", ".join(spec["corrections"]),
                    reason=f"staged-pilot:corrections:{image} принятые замечания Direct",
                )
            final_version = self.post(
                f"proposals/{image}",
                parent=corrections_version or merge_version,
                stamp=stamp,
                run=run_i,
                text=", ".join(spec["final"]),
                reason=f"staged-pilot:final:{image} финальная нормализация",
                models=["animetimm/convnextv2_huge.dbv4-full"],
                tools=["tag_context"],
            )
            info["finals"][image] = final_version
            if image not in skip_checkpoint:
                body = {
                    "run": run_i,
                    "image": image,
                    "version": final_version,
                    "status": "draft",
                    "summary": f"финал кадра {image}",
                }
                if not drop_direct:
                    body["direct"] = f"direct-{direct_run}"
                self.post("tag/checkpoint", **body)
        return info

    def run_compare(self, extra=()):
        argv = [
            "--port", str(PORT),
            "--reference", str(self.reference),
            "--selected-tags", str(self.selected_tags),
            "--report", str(self.report),
            "--json", str(self.frames_json),
            *extra,
        ]
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = staged_compare.main(argv, transport=self.transport)
        text = out.getvalue().strip()
        summary = json.loads(text) if text else None
        return code, summary, err.getvalue()

    def test_stage_matrix_report_and_json(self):
        ids = self.build_pilot()
        access_id = staged_compare.access_event_id(ids["finals"])
        code, summary, err = self.run_compare()
        self.assertEqual(code, 0, err)
        self.assertEqual(summary["status"], "done")
        self.assertTrue(summary["access"]["posted"])
        integrity = summary["integrity"]
        self.assertTrue(integrity["frames_unchanged"])
        self.assertTrue(integrity["journal_unchanged"])
        self.assertTrue(integrity["reference_unchanged"])
        self.assertTrue(integrity["access_event_unique"])
        # единственная запись за весь прогон — событие доступа
        posts = [call for call in self.transport.calls if call[0] == "POST"]
        self.assertEqual(posts, [("POST", "/api/attempts")])
        self.assertEqual(self.get("attempts", event=access_id)["count"], 1)

        totals = summary["totals"]
        self.assertEqual(totals["etalons"], {"current": 21, "normalized": 15, "new": 7})
        covered = {
            stage: {
                name: totals["stages"][stage][name]["covered"] for name in ("current", "normalized", "new")
            }
            for stage in staged_compare.STAGE_ORDER
        }
        self.assertEqual(covered["full"], {"current": 12, "normalized": 12, "new": 0})
        self.assertEqual(covered["detector"], {"current": 8, "normalized": 7, "new": 1})
        self.assertEqual(covered["merge"], {"current": 16, "normalized": 13, "new": 3})
        self.assertEqual(covered["corrected"], {"current": 17, "normalized": 13, "new": 4})
        self.assertEqual(covered["final"], {"current": 17, "normalized": 13, "new": 4})
        self.assertEqual(totals["stages"]["final"]["current"]["coverage"], 0.8095)
        self.assertEqual(totals["stages"]["full"]["current"]["coverage"], 0.5714)
        self.assertEqual(totals["stages"]["final"]["new"]["coverage"], 0.5714)
        extra = {
            stage: {
                name: totals["stages"][stage][name]["extra"] for name in ("current", "normalized", "new")
            }
            for stage in staged_compare.STAGE_ORDER
        }
        self.assertEqual(extra["full"], {"current": 2, "normalized": 2, "new": 14})
        self.assertEqual(extra["detector"], {"current": 1, "normalized": 2, "new": 8})
        self.assertEqual(extra["merge"], {"current": 2, "normalized": 5, "new": 15})
        self.assertEqual(extra["final"], {"current": 2, "normalized": 6, "new": 15})
        self.assertEqual(
            totals["deltas_current"],
            {
                "detector": {"added": 3, "removed": 7},
                "merge": {"added": 8, "removed": 0},
                "corrected": {"added": 1, "removed": 0},
                "final": {"added": 0, "removed": 0},
            },
        )
        self.assertEqual(totals["net_final_vs_full"], {"added": 6, "removed": 1})
        self.assertEqual(
            totals["per_tag"]["gains"],
            {
                "donut": [1, 4],
                "happy_birthday": [1],
                "miniskirt": [1],
                "sneakers": [1, 2],
            },
        )
        self.assertEqual(totals["per_tag"]["losses"], {"red_eyes": [3]})
        self.assertEqual(
            totals["per_tag"]["final_missed_current"],
            {"dog": [2, 4], "puppy": [4], "red_eyes": [3]},
        )
        self.assertEqual(
            totals["per_tag"]["extra_final_current"],
            {"blush": [2], "pon_de_ring": [4]},
        )
        self.assertEqual(totals["miss_categories"], {"нигде": 3, "полный кадр": 1})

        data = json.loads(self.frames_json.read_text(encoding="utf8"))
        self.assertEqual(len(data["frames"]), 4)
        frame1, frame2, frame3, frame4 = data["frames"]
        # кадр 1: добавления детекторов, объединения и исправления по current
        self.assertEqual(frame1["stage_metrics"]["full"]["current"]["covered_count"], 5)
        self.assertEqual(frame1["stage_metrics"]["detector"]["current"]["covered_count"], 3)
        self.assertEqual(frame1["stage_metrics"]["merge"]["current"]["covered_count"], 8)
        self.assertEqual(frame1["stage_metrics"]["corrected"]["current"]["covered_count"], 9)
        self.assertEqual(frame1["stage_metrics"]["final"]["current"]["covered_count"], 9)
        self.assertEqual(
            frame1["deltas_current"]["detector"]["added"],
            [staged_compare.key("happy_birthday"), staged_compare.key("sneakers")],
        )
        self.assertEqual(frame1["deltas_current"]["corrected"]["added"], [staged_compare.key("donut")])
        self.assertEqual(
            [g["source"] for g in frame1["gains"] if g["tag"] == staged_compare.key("donut")],
            ["исправления"],
        )
        self.assertTrue(frame1["corrected_has_drafts"])
        # удалённый тег: blush есть в extra полного кадра и исчезает после объединения
        self.assertEqual(
            frame1["stage_metrics"]["full"]["current"]["extra"], [staged_compare.key("blush")]
        )
        self.assertEqual(frame1["stage_metrics"]["merge"]["current"]["extra"], [])
        # кадр 2: без детекций, исправлений нет, добавление на объединении
        self.assertEqual(frame2["stage_metrics"]["detector"]["current"]["covered_count"], 2)
        self.assertFalse(frame2["corrected_has_drafts"])
        self.assertEqual(
            frame2["deltas_current"]["detector"], {"added": [], "removed": []}
        )
        self.assertEqual(
            frame2["deltas_current"]["merge"]["added"], [staged_compare.key("sneakers")]
        )
        self.assertEqual(
            frame2["stage_metrics"]["merge"]["normalized"]["extra"],
            [staged_compare.key("blush"), staged_compare.key("sneakers")],
        )
        # кадр 3: красные глаза потеряны после полного кадра, третий эталон пуст
        self.assertEqual(frame3["stage_metrics"]["full"]["current"]["covered_count"], 3)
        self.assertEqual(frame3["stage_metrics"]["final"]["current"]["covered_count"], 2)
        self.assertEqual(frame3["sets"]["etalons"]["new"]["count"], 0)
        self.assertEqual(frame3["stage_metrics"]["final"]["new"]["covered_count"], 0)
        self.assertEqual(frame3["losses"][0]["tag"], staged_compare.key("red_eyes"))
        self.assertEqual(frame3["losses"][0]["found_in"], ["полный кадр"])
        self.assertEqual(
            frame3["deltas_current"]["detector"]["removed"],
            [staged_compare.key("red_eyes"), staged_compare.key("solo")],
        )
        # кадр 4: детектор нашёл donut через алиас кадра 1
        self.assertEqual(
            frame4["stage_metrics"]["detector"]["current"]["covered"],
            [staged_compare.key("box"), staged_compare.key("donut")],
        )
        self.assertEqual(
            frame4["deltas_current"]["detector"]["added"], [staged_compare.key("donut")]
        )
        self.assertEqual(
            frame4["stage_metrics"]["final"]["current"]["extra"],
            [staged_compare.key("pon_de_ring")],
        )
        self.assertEqual(
            frame4["stage_metrics"]["final"]["current"]["missed"],
            [staged_compare.key("dog"), staged_compare.key("puppy")],
        )
        self.assertTrue(all(frame1["consistency"]["journal_counts_match"].values()))
        markdown = self.report.read_text(encoding="utf8")
        for marker in (
            "0.8095", "doughnut → donut", "puppy", "pon_de_ring",
            "вне эталона", "исследовательский", "Δ по current",
            "Итого по вхождениям", "Затраты и времена", "| dog |",
        ):
            self.assertIn(marker, markdown)

    def test_global_alias_applies_to_other_frames(self):
        self.build_pilot()
        code, summary, err = self.run_compare()
        self.assertEqual(code, 0, err)
        data = json.loads(self.frames_json.read_text(encoding="utf8"))
        frame4 = data["frames"][3]
        # старое имя doughnut из предсказания детектора кадра 4 приведено
        # алиасом кадра 1 к donut и покрыто основным эталоном
        self.assertIn(staged_compare.key("donut"), frame4["sets"]["stages"]["detector"]["keys"])
        self.assertNotIn(staged_compare.key("doughnut"), frame4["sets"]["stages"]["detector"]["keys"])
        self.assertIn(
            (staged_compare.key("doughnut"), staged_compare.key("donut")),
            [(staged_compare.key(old), new) for old, new in frame4["renamed_applied"]],
        )
        for frame in data["frames"]:
            for group in ("etalons", "stages"):
                for view in frame["sets"][group].values():
                    self.assertNotIn(staged_compare.key("doughnut"), view["keys"])
        self.assertEqual(
            data["sources"]["aliases"],
            {staged_compare.key("doughnut"): staged_compare.key("donut")},
        )

    def test_alias_conflict_stops(self):
        self.build_pilot()
        objects = json.loads(self.reference.read_text(encoding="utf8"))
        objects[1]["renamed"] = {"doughnut": "box"}
        self.reference.write_text(json.dumps(objects, ensure_ascii=False), encoding="utf8")
        code, summary, err = self.run_compare()
        self.assertEqual(code, 3)
        self.assertIn("алиас", err)
        self.assertIn("конфликтует", err)
        self.assertEqual(self.get("attempts", task=staged_compare.ACCESS_TASK)["count"], 1)

    def test_out_of_vocabulary_tags_are_kept(self):
        self.build_pilot()
        code, summary, err = self.run_compare()
        self.assertEqual(code, 0, err)
        data = json.loads(self.frames_json.read_text(encoding="utf8"))
        frame4 = data["frames"][3]
        # эталонный тег вне словаря Huge остаётся в метрике и считается пропуском
        self.assertIn("puppy", frame4["sets"]["etalons"]["current"]["unclassified"])
        self.assertIn(staged_compare.key("puppy"), frame4["sets"]["etalons"]["current"]["keys"])
        self.assertIn(
            staged_compare.key("puppy"),
            frame4["stage_metrics"]["final"]["current"]["missed"],
        )
        self.assertIn(
            staged_compare.key("puppy"), summary["totals"]["per_tag"]["final_missed_current"]
        )
        # предсказанный тег вне словаря остаётся и показан как extra, не ошибка
        self.assertIn("pon_de_ring", frame4["sets"]["stages"]["final"]["unclassified"])
        self.assertIn(staged_compare.key("pon_de_ring"), frame4["sets"]["stages"]["final"]["keys"])
        self.assertEqual(
            frame4["stage_metrics"]["final"]["current"]["extra"],
            [staged_compare.key("pon_de_ring")],
        )
        markdown = self.report.read_text(encoding="utf8")
        self.assertIn("теги вне словаря Huge не отбрасываются", markdown)
        self.assertIn("pon_de_ring", markdown)
        self.assertIn("puppy", markdown)

    def test_no_reference_vs_manager_comparison(self):
        self.build_pilot()
        code, summary, err = self.run_compare()
        self.assertEqual(code, 0, err)
        data = json.loads(self.frames_json.read_text(encoding="utf8"))
        for frame in data["frames"]:
            self.assertEqual(set(frame["consistency"]), {"journal_counts_match"})
            self.assertNotIn("declared_current_matches", frame)
            self.assertNotIn("declared_new_matches", frame)
        markdown = self.report.read_text(encoding="utf8")
        self.assertIn("не является предсказанием Manager", markdown)

    def test_access_event_precedes_reference_read(self):
        ids = self.build_pilot()
        access_id = staged_compare.access_event_id(ids["finals"])
        seen = []
        real = staged_compare.read_reference

        def spy(path):
            found = self.get("attempts", event=access_id)
            self.assertEqual(
                found["count"], 1, "событие доступа должно существовать до чтения эталона"
            )
            seen.append(path)
            return real(path)

        with patch.object(staged_compare, "read_reference", spy):
            code, summary, err = self.run_compare()
        self.assertEqual(code, 0, err)
        self.assertEqual(seen, [self.reference])

    def test_access_event_is_idempotent(self):
        self.build_pilot()
        code1, first, err1 = self.run_compare()
        self.assertEqual(code1, 0, err1)
        self.assertTrue(first["access"]["posted"])
        before = len(self.transport.calls)
        code2, second, err2 = self.run_compare()
        self.assertEqual(code2, 0, err2)
        self.assertFalse(second["access"]["posted"])
        posts = [call for call in self.transport.calls[before:] if call[0] == "POST"]
        self.assertEqual(posts, [])
        self.assertEqual(self.get("attempts", task=staged_compare.ACCESS_TASK)["count"], 1)

    def test_gate_stops_without_final_checkpoint(self):
        last = self.images[3]["id"]
        self.build_pilot(skip_checkpoint={last})
        code, summary, err = self.run_compare()
        self.assertEqual(code, 3)
        self.assertIn(f"кадр {last}", err)
        self.assertIn("evidence Direct", err)
        self.assertEqual(self.get("attempts", task=staged_compare.ACCESS_TASK)["count"], 0)
        self.assertFalse(self.report.exists())

    def test_gate_stops_without_direct_evidence(self):
        self.build_pilot(drop_direct=True)
        code, summary, err = self.run_compare()
        self.assertEqual(code, 3)
        self.assertIn("evidence Direct", err)
        self.assertEqual(self.get("attempts", task=staged_compare.ACCESS_TASK)["count"], 0)

    def test_equal_merge_requires_prior_success_on_same_run_and_version(self):
        image = self.images[2]["id"]
        self.build_pilot(reuse_handoff={image})
        handoff = self.get("attempts", event=f"staged-pilot-handoff-{image}")["items"][0]
        direct = self.get("attempts", kind="direct", image=image)["items"][0]
        event = f"stage-3-4-{image}"
        record = {
            "event": event, "kind": "stage_checkpoint", "subject": "stage-3-4",
            "outcome": "success", "image": image, "run": handoff["run"],
            "version": handoff["version"], "created": "2000-01-01 00:00:00",
            "result": "Новых принятых добавлений нет.",
        }
        original = staged_compare.collect_attempts
        api = staged_compare.Manager(PORT, transport=self.transport)
        self.addCleanup(api.close)
        db = self.data / "catalog.sqlite3"
        with self.assertRaisesRegex(staged_compare.Diagnose, "не на детекторной"):
            staged_compare.gate_frame(api, image, db)

        for invalid in (
            {"image": image + 1}, {"version": handoff["version"] + 1}, {"run": "other-run"},
            {"kind": "checkpoint"}, {"subject": "stage-3-5"}, {"outcome": "partial"},
            {"created": direct["created"]}, {"created": "9999-12-31 00:00:00"},
            {"result": "Принято добавление."},
        ):
            with self.subTest(invalid=invalid):
                def attempts(manager, **filters):
                    if filters.get("event") == event:
                        return [record | invalid]
                    return original(manager, **filters)

                with patch.object(staged_compare, "collect_attempts", attempts):
                    with self.assertRaisesRegex(staged_compare.Diagnose, "не на детекторной"):
                        staged_compare.gate_frame(api, image, db)

        with patch.object(
            staged_compare, "collect_attempts",
            lambda manager, **filters: [record] if filters.get("event") == event
            else original(manager, **filters),
        ):
            with self.assertRaisesRegex(staged_compare.Diagnose, "до начала Direct"):
                staged_compare.gate_frame(api, image)
            entry = staged_compare.gate_frame(api, image, db)
        self.assertEqual(entry["unchanged_merge"]["event"], event)
        self.assertLess(entry["unchanged_merge"]["created"], entry["unchanged_merge"]["direct_started"])
        self.assertEqual(entry["merge"], entry["handoff_version"])
        self.assertEqual(self.get("attempts", task=staged_compare.ACCESS_TASK)["count"], 0)

    def test_requires_four_frames_before_opening_reference(self):
        with patch.object(staged_compare.Manager, "get", return_value={"count": 3, "items": [{}] * 3}):
            with patch.object(staged_compare, "read_reference") as read:
                code, _, err = self.run_compare()
        self.assertEqual(code, 3, err)
        read.assert_not_called()
        self.assertEqual(self.transport.calls, [])

    def test_changed_head_is_conflict_without_records(self):
        ids = self.build_pilot()
        image = self.images[1]["id"]
        self.client.post(
            f"edit/{image}",
            json={
                "parent": ids["heads"][image],
                "stamp": ids["stamps"][image],
                "text": "solo",
            },
        ).raise_for_status()
        code, summary, err = self.run_compare()
        self.assertEqual(code, 2)
        self.assertIn("основание", err)
        self.assertIn("автоматическая запись не выполнялась", err)
        self.assertEqual(self.get("attempts", task=staged_compare.ACCESS_TASK)["count"], 0)
        self.assertFalse(self.report.exists())

    def test_reference_with_unknown_filename_stops(self):
        self.build_pilot()
        objects = json.loads(self.reference.read_text(encoding="utf8"))
        objects.append(dict(objects[0], filename="05.png"))
        self.reference.write_text(json.dumps(objects, ensure_ascii=False), encoding="utf8")
        code, summary, err = self.run_compare()
        self.assertEqual(code, 3)
        self.assertIn("05.png", err)
        # эталон уже был открыт — событие доступа записано ровно одно
        self.assertEqual(self.get("attempts", task=staged_compare.ACCESS_TASK)["count"], 1)

    def test_missing_selected_tags_stops_before_access(self):
        self.build_pilot()
        missing = self.reference.parent / "no-such.csv"
        code, summary, err = self.run_compare(extra=["--selected-tags", str(missing)])
        self.assertEqual(code, 3)
        self.assertIn("no-such.csv", err)
        self.assertEqual(self.get("attempts", task=staged_compare.ACCESS_TASK)["count"], 0)

    def test_reference_validation_names_the_object(self):
        self.build_pilot()
        objects = json.loads(self.reference.read_text(encoding="utf8"))
        del objects[1]["normalized"]
        self.reference.write_text(json.dumps(objects, ensure_ascii=False), encoding="utf8")
        code, summary, err = self.run_compare()
        self.assertEqual(code, 3)
        self.assertIn("объект 2", err)
        self.assertIn("normalized", err)
        self.assertEqual(self.get("attempts", task=staged_compare.ACCESS_TASK)["count"], 1)

    def test_character_and_rating_excluded_from_metrics(self):
        self.build_pilot()
        code, summary, err = self.run_compare()
        self.assertEqual(code, 0, err)
        data = json.loads(self.frames_json.read_text(encoding="utf8"))
        frame1, frame4 = data["frames"][0], data["frames"][3]
        self.assertIn("oshino_shinobu", frame1["sets"]["stages"]["full"]["excluded_character"])
        self.assertNotIn(
            staged_compare.key("oshino_shinobu"),
            frame1["stage_metrics"]["full"]["current"]["covered"],
        )
        self.assertEqual(frame4["sets"]["stages"]["full"]["excluded_rating"], ["general"])
        self.assertNotIn(
            staged_compare.key("general"), frame4["stage_metrics"]["full"]["current"]["covered"]
        )
        for frame in data["frames"]:
            for name in ("current", "normalized", "new"):
                self.assertNotIn(
                    staged_compare.key("oshino_shinobu"),
                    frame["sets"]["etalons"][name]["keys"],
                )
        self.assertEqual(summary["totals"]["etalons"]["current"], 21)

    def test_collect_attempts_pages_over_24(self):
        class Paged:
            def get(self, path, **params):
                page = params.get("page", 1)
                if page == 1:
                    return {"count": 30, "items": [{"event": f"e{n}"} for n in range(24)]}
                return {"count": 30, "items": [{"event": f"e{n}"} for n in range(24, 30)]}

        items = staged_compare.collect_attempts(Paged())
        self.assertEqual(len(items), 30)

    def test_basis_and_field_parsers(self):
        evidence = [
            "job:j1", "basis:head=7,stamp=3", "general:0.35",
            "character:0.75", "tags:9",
        ]
        self.assertEqual(staged_compare.parse_basis(evidence), (7, 3))
        self.assertEqual(staged_compare.pick_int(evidence, "tags:"), 9)
        self.assertEqual(staged_compare.pick_float(evidence, "general:"), 0.35)
        self.assertEqual(staged_compare.pick_text(evidence, "job:"), "j1")
        self.assertIsNone(staged_compare.parse_basis(["basis:head=x,stamp=3"]))
        self.assertIsNone(staged_compare.parse_basis([]))

    def test_tagset_renames_and_categories(self):
        vocab = staged_compare.parse_selected_tags(self.selected_tags)
        renames = {staged_compare.key("doughnut"): staged_compare.key("donut")}
        tagset = staged_compare.TagSet(
            ["doughnut", "oshino_shinobu", "general", "pon_de_ring", "Solo", "puppy"],
            vocab,
            renames,
        )
        self.assertIn(staged_compare.key("donut"), tagset.keys)
        self.assertNotIn(staged_compare.key("doughnut"), tagset.keys)
        self.assertEqual(tagset.excluded_character, ["oshino_shinobu"])
        self.assertEqual(tagset.excluded_rating, ["general"])
        # вне словаря Huge: предсказание и эталонный тег сохраняются
        self.assertEqual(tagset.unclassified, ["pon_de_ring", "puppy"])
        self.assertIn(staged_compare.key("pon_de_ring"), tagset.keys)
        self.assertIn(staged_compare.key("puppy"), tagset.keys)
        self.assertIn(staged_compare.key("solo"), tagset.keys)

    def test_coverage_against_three_etalons(self):
        vocab = staged_compare.parse_selected_tags(self.selected_tags)
        etalons = {
            "current": staged_compare.TagSet(["solo", "dog"], vocab, {}),
            "normalized": staged_compare.TagSet(["solo"], vocab, {}),
            "new": staged_compare.TagSet(["dog"], vocab, {}),
        }
        tagset = staged_compare.TagSet(["solo", "dog", "blush"], vocab, {})
        metrics = staged_compare.coverage_against(etalons, tagset)
        self.assertEqual(metrics["current"]["covered_count"], 2)
        self.assertEqual(metrics["current"]["coverage"], 1.0)
        self.assertEqual(metrics["current"]["extra"], [staged_compare.key("blush")])
        self.assertEqual(metrics["normalized"]["covered"], [staged_compare.key("solo")])
        self.assertEqual(
            metrics["normalized"]["extra"],
            [staged_compare.key("blush"), staged_compare.key("dog")],
        )
        self.assertEqual(metrics["new"]["covered"], [staged_compare.key("dog")])
        self.assertEqual(metrics["new"]["missed"], [])
        empty = staged_compare.TagSet([], vocab, {})
        self.assertEqual(staged_compare.coverage_against(etalons, empty)["new"]["coverage"], 0.0)

    def test_access_event_id_is_deterministic(self):
        self.assertEqual(
            staged_compare.access_event_id({2: 9, 1: 5}),
            staged_compare.access_event_id({1: 5, 2: 9}),
        )


if __name__ == "__main__":
    unittest.main()
