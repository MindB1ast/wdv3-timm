"""Regenerate the ComfyUI examples against the installed V3 API."""
import importlib.util
from copy import deepcopy
import json
from pathlib import Path
import sys


def build(root, only=None):
    spec = importlib.util.spec_from_file_location("wdv3_workflow_builder", root / "__init__.py",
                                                submodule_search_locations=[str(root)])
    package = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = package
    spec.loader.exec_module(package)
    classes = package.NODE_CLASS_MAPPINGS

    def node(number, kind, position, values=None):
        values = values or {}
        if kind == "LoadImage":
            inputs = {"required": {"image": (["tag_managing1.png"], {})}}
            output_types, output_names = ["IMAGE", "MASK"], ["IMAGE", "MASK"]
        elif kind == "PreviewAny":
            inputs = {"required": {"source": ("*", {})}}
            output_types, output_names = ["STRING"], ["STRING"]
        else:
            cls = classes[kind]
            inputs = cls.INPUT_TYPES()
            output_types, output_names = cls.RETURN_TYPES, cls.RETURN_NAMES
        sockets, widgets = [], []
        for section in ("required", "optional"):
            for name, data in inputs.get(section, {}).items():
                kind_or_choices = data[0]
                options = data[1] if len(data) > 1 else {}
                if kind_or_choices == "COMFY_AUTOGROW_V3":
                    template = options["template"]
                    nested = next(iter(template["input"]["required"].values()))[0]
                    for index in range(values.get("_count", 2)):
                        sockets.append({"name": f'{name}.{template["prefix"]}{index}', "type": nested, "link": None})
                    continue
                combo = isinstance(kind_or_choices, list) or kind_or_choices == "COMBO"
                choices = kind_or_choices if isinstance(kind_or_choices, list) else options.get("options", [])
                widget = combo or kind_or_choices in ("STRING", "INT", "FLOAT", "BOOLEAN")
                if widget and not options.get("forceInput"):
                    default = options.get("default")
                    if default is None:
                        default = choices[0] if combo else ""
                    widgets.append(values.get(name, default))
                else:
                    sockets.append({"name": name, "type": kind_or_choices, "link": None})
        if kind == "LoadImage":
            widgets.append("image")
        height = 430 if kind in ("WDV3Tagger", "WDV3Options", "WDV3RegionRules") else max(120, 70 + 32 * len(widgets))
        if kind == "WDV3RegionRules":
            height = 1000
        if kind == "WDV3Options":
            height = 640
        if kind == "LoadImage":
            height = 340
        return {"id": number, "type": kind, "pos": position,
                "size": [520, 760] if kind == "WDV3Preview" else [340, height],
                "flags": {}, "order": number - 1, "mode": 0, "inputs": sockets,
                "outputs": [{"name": name, "type": output, "links": None, "slot_index": slot}
                            for slot, (name, output) in enumerate(zip(output_names, output_types))],
                "properties": {"Node name for S&R": kind}, "widgets_values": widgets}

    def wire(graph, source, output_name, target, input_name):
        output = next(i for i, item in enumerate(source["outputs"]) if item["name"] == output_name)
        index = next(i for i, item in enumerate(target["inputs"]) if item["name"] == input_name)
        number = max((row[0] for row in graph["links"]), default=0) + 1
        graph["links"].append([number, source["id"], output, target["id"], index, source["outputs"][output]["type"]])
        source["outputs"][output]["links"] = (source["outputs"][output]["links"] or []) + [number]
        target["inputs"][index]["link"] = number

    def remove_nodes(graph, ids):
        graph["nodes"] = [n for n in graph["nodes"] if n["id"] not in ids]
        graph["links"] = [row for row in graph["links"] if row[1] not in ids and row[3] not in ids]
        active = {row[0] for row in graph["links"]}
        for n in graph["nodes"]:
            for slot in n["inputs"]:
                if slot["link"] not in active:
                    slot["link"] = None
            for slot in n["outputs"]:
                slot["links"] = [i for i in (slot["links"] or []) if i in active] or None

    def disconnect(graph, target, input_name):
        slot = next(item for item in target["inputs"] if item["name"] == input_name)
        old = slot["link"]
        graph["links"] = [row for row in graph["links"] if row[0] != old]
        for n in graph["nodes"]:
            for output in n["outputs"]:
                output["links"] = [i for i in (output["links"] or []) if i != old] or None
        slot["link"] = None

    def workflow(folder=False, sam=False, yolo=False):
        graph = {"nodes": [], "links": [], "groups": [], "config": {},
                 "extra": {"ds": {"scale": .65, "offset": [40, 40]}}, "version": .4}
        add = lambda kind, pos, values=None: graph["nodes"].append(node(len(graph["nodes"]) + 1, kind, pos, values)) or graph["nodes"][-1]
        def link(source, output_name, target, input_name):
            wire(graph, source, output_name, target, input_name)
        image = add("WDV3LoadFolder" if folder else "LoadImage", [20, 20],
                    {"limit": 0, "image": "tag_managing1.png", "directory": "input"})
        wd = add("WDV3ModelLoader", [20, 390])
        options = add("WDV3Options", [410, 20])
        tagger = add("WDV3TagFolder" if folder else "WDV3Tagger", [820, 20],
                     {"output_directory": "output/wdv3"} if folder else None)
        viewer = add("WDV3Preview", [1240, 20])
        link(wd, "wd_model", tagger, "wd_model")
        link(options, "options", tagger, "options")
        link(image, "files" if folder else "IMAGE", tagger, "files" if folder else "images")
        link(tagger, "results_json", viewer, "results_json")
        if not folder:
            link(image, "IMAGE", viewer, "images")
        if yolo or sam:
            rules = add("WDV3RegionRules", [410, 720])
            if yolo:
                detector = add("WDV3YOLODetector", [820, 530])
                link(rules, "rules", detector, "rules")
                link(detector, "detectors", tagger, "detectors")
            if sam:
                source = add("WDV3SAMSource", [20, 840])
                loader = add("WDV3SAMLoader", [20, 590])
                link(rules, "rules", source, "rules")
                link(loader, "sam_model", tagger, "sam_model")
                link(source, "sources", tagger, "sources")
                if not folder:
                    link(tagger, "sam_regions", viewer, "sam_regions")
        graph["last_node_id"] = len(graph["nodes"])
        graph["last_link_id"] = len(graph["links"])
        return graph

    def rule_values(rules):
        values = dict(general_threshold=rules.get("region_gen_threshold", .35),
                    character_threshold=rules.get("region_char_threshold", .75),
                    remove_from_full=", ".join(rules.get("remove_tags_from_full", [])),
                    remove_from_regions=", ".join(rules.get("remove_tags_from_region", [])),
                    add_to_regions=", ".join(tag if score == 1 else f'{tag}:{score}' for tag,score in rules.get("add_tags_to_region", {}).items()),
                    require_full_confirmation=", ".join(rules.get("exclude_from_region", [])),
                    only_from_source=", ".join(rules.get("only_from_source", [])),
                    allowed_tags=", ".join(rules.get("allowed_tags", [])))
        if rules.get('full_image_only_tags') is not None:
            values['full_image_only_tags']=', '.join(rules['full_image_only_tags'])
        return values

    def multi_workflow(sam):
        graph = workflow(sam=sam, yolo=not sam)
        # Replace the single-source branch with independently editable sources.
        remove_nodes(graph, {6, 7})
        by_id = {n["id"]: n for n in graph["nodes"]}
        by_id[4]["pos"] = [1240, 20]
        by_id[5]["pos"] = [1660, 20]
        if sam:
            by_id[8]["pos"] = [820, 20]
        preset = json.loads((root / "configs" / ("multi_sam.json" if sam else "multi_yolo.json")).read_text())
        rows = preset["sam_sources"] if sam else preset["detectors"]
        combine = node(10, "WDV3CombineSAMSources" if sam else "WDV3CombineDetectors", [820, 500], {"_count": len(rows)})
        graph["nodes"].append(combine)
        for index, row in enumerate(rows):
            x = 20 + 390 * index
            rule = node(11 + index * 2, "WDV3RegionRules", [x, 650], rule_values(row.get("rules", row)))
            if sam:
                values = {**row, "source_name": row["name"]}
                source = node(12 + index * 2, "WDV3SAMSource", [x, 1320], values)
                input_name, output_name = f"sources.source{index}", "sources"
            else:
                values = dict(model=row["model_path"], source_name=row["name"], confidence=row["confidence"],
                              classes=", ".join(str(value) for value in (row.get("classes") or [])))
                source = node(12 + index * 2, "WDV3YOLODetector", [x, 1320], values)
                input_name, output_name = f"detectors.detector{index}", "detectors"
            rule["title"] = row["name"] + " / tag rules"
            source["title"] = row["name"] + (" / SAM prompt and view" if sam else " / YOLO")
            graph["nodes"].extend([rule, source])
            wire(graph, rule, "rules", source, "rules")
            wire(graph, source, output_name, combine, input_name)
        wire(graph, combine, "sources" if sam else "detectors", by_id[4],
             "sources" if sam else "detectors")
        graph["last_node_id"] = max(n["id"] for n in graph["nodes"])
        graph["last_link_id"] = max(row[0] for row in graph["links"])
        return graph

    def config_workflow(save):
        graph = multi_workflow(sam=True) if save else workflow(sam=True)
        if save:
            remove_nodes(graph, {1, 2, 4, 5, 8, 9})
            by_id = {n["id"]: n for n in graph["nodes"]}
            target = node(20, "WDV3SaveConfig", [1240, 20], {"preset_name": "my_multi_sam"})
            preview = node(21, "PreviewAny", [1660, 20])
            model = node(22, "WDV3SAMLoader", [820, 20])
            graph["nodes"].extend([target, preview, model])
            wire(graph, by_id[3], "options", target, "options")
            wire(graph, by_id[10], "sources", target, "sources")
            wire(graph, model, "sam_model", target, "sam_model")
            wire(graph, target, "config_path", preview, "source")
        else:
            remove_nodes(graph, {3, 6, 7, 8})
            by_id = {n["id"]: n for n in graph["nodes"]}
            target = node(10, "WDV3LoadConfig", [410, 20], {"preset": "Example: multi_sam"})
            graph["nodes"].append(target)
            wire(graph, target, "options", by_id[4], "options")
            wire(graph, target, "sources", by_id[4], "sources")
            wire(graph, target, "sam_model", by_id[4], "sam_model")
        graph["last_node_id"] = max(n["id"] for n in graph["nodes"])
        graph["last_link_id"] = max(row[0] for row in graph["links"])
        return graph

    variants = {
        "comfyui_wdv3.json": workflow(),
        "comfyui_wdv3_pipeline.json": workflow(),
        "comfyui_wdv3_pipeline_yolo.json": workflow(yolo=True),
        "comfyui_wdv3_sam.json": workflow(sam=True),
        "comfyui_wdv3_folder.json": workflow(folder=True),
        "comfyui_wdv3_folder_sam.json": workflow(folder=True, sam=True),
        "comfyui_wdv3_multi_yolo.json": multi_workflow(sam=False),
        "comfyui_wdv3_multi_sam.json": multi_workflow(sam=True),
        "comfyui_wdv3_save_config.json": config_workflow(save=True),
        "comfyui_wdv3_from_config.json": config_workflow(save=False),
    }
    pipeline = workflow(yolo=True)
    by_id = {n['id']: n for n in pipeline['nodes']}
    remove_nodes(pipeline, {4, 5})
    collect_node = node(20, 'WDV3CollectEvidence', [820, 20])
    filtered = node(21, 'WDV3ApplyFilters', [1230, 20])
    inspect = node(22, 'WDV3Inspect', [1640, 20])
    export = node(23, 'WDV3ExportReport', [2400, 20], {'output_directory': 'output/wdv3'})
    face_rules = node(24, 'WDV3RegionRules', [20, 720], {'add_to_regions':'face', 'require_full_confirmation':'portrait, upper_body'})
    face_rules['title'] = 'Face / tag rules'
    face = node(25, 'WDV3YOLODetector', [820, 1000], {'model':'face_yolov9c.pt','source_name':'face'})
    pipeline['nodes'].extend([collect_node, filtered, inspect, export, face_rules, face])
    for src, output, dst, target in [(by_id[1], 'IMAGE', collect_node, 'images'),
        (by_id[2], 'wd_model', collect_node, 'wd_model'), (by_id[3], 'options', collect_node, 'options'),
        (by_id[7], 'detectors', face, 'previous_detectors'), (face_rules, 'rules', face, 'rules'),
        (face, 'detectors', collect_node, 'detectors'), (collect_node, 'evidence', filtered, 'evidence'),
        (by_id[3], 'options', filtered, 'options'), (face, 'detectors', filtered, 'detectors'),
        (filtered, 'results', inspect, 'results'), (inspect, 'report', export, 'report')]:
        wire(pipeline, src, output, dst, target)
    pipeline['last_node_id'] = 25
    pipeline['last_link_id'] = max(row[0] for row in pipeline['links'])
    variants['comfyui_wdv3_evidence.json'] = pipeline

    mask_graph = workflow(sam=True)
    remove_nodes(mask_graph, {4, 5})
    mask_nodes = {n['id']: n for n in mask_graph['nodes']}
    for node_id, pos in {2: [20, 420], 3: [410, 400], 6: [20, 1000],
                         7: [820, 480], 8: [410, 20]}.items():
        mask_nodes[node_id]['pos'] = pos
    collect_masks = node(20, 'WDV3CollectEvidence', [1240, 20])
    filter_masks = node(21, 'WDV3ApplyFilters', [1650, 20])
    face_query = node(22, 'WDV3SAMSource', [820, 950],
                      {'source_name': 'sam_face', 'prompt': 'face'})
    queries = node(23, 'WDV3CombineSAMSources', [1240, 440], {'_count': 2})
    report_masks = node(24, 'WDV3ExportReport', [2080, 20],
                        {'output_directory': 'output/wdv3', 'prefix': 'sam-masks',
                         'save_html': False, 'save_txt': False})
    compact_masks = node(25, 'WDV3SaveRegionResults', [2080, 370],
                         {'output_directory': 'output/wdv3', 'filename': 'sam-masks',
                          'result_index': -1, 'include_masks': True})
    collect_masks['title'] = 'Collect SAM masks and WD scores'
    filter_masks['title'] = 'Apply filters and keep structured results'
    report_masks['title'] = 'Full JSON report with masks (no Inspect)'
    compact_masks['title'] = 'Compact JSON + full-frame PNG masks'
    mask_graph['nodes'].extend([collect_masks, filter_masks, face_query, queries, report_masks, compact_masks])
    for src, output, dst, target in [
        (mask_nodes[1], 'IMAGE', collect_masks, 'images'),
        (mask_nodes[2], 'wd_model', collect_masks, 'wd_model'),
        (mask_nodes[3], 'options', collect_masks, 'options'),
        (mask_nodes[3], 'options', filter_masks, 'options'),
        (mask_nodes[8], 'sam_model', collect_masks, 'sam_model'),
        (mask_nodes[7], 'sources', queries, 'sources.source0'),
        (face_query, 'sources', queries, 'sources.source1'),
        (queries, 'sources', collect_masks, 'sources'),
        (collect_masks, 'evidence', filter_masks, 'evidence'),
        (filter_masks, 'results', report_masks, 'results'),
        (filter_masks, 'results', compact_masks, 'results'),
    ]:
        wire(mask_graph, src, output, dst, target)
    mask_graph['last_node_id'] = 25
    mask_graph['last_link_id'] = max(row[0] for row in mask_graph['links'])
    mask_graph['extra']['description'] = (
        'Choose an image and local WD/SAM models, then queue. Apply Filters.results feeds both '
        'exports directly. Compact JSON is opt-in for masks and defaults to error on an existing file.')
    variants['comfyui_wdv3_direct_mask_export.json'] = mask_graph

    batch_export_graph = deepcopy(mask_graph)
    remove_nodes(batch_export_graph, {24, 25})
    batch_source = next(n for n in batch_export_graph['nodes'] if n['type'] == 'WDV3ApplyFilters')
    caption_export = node(24, 'WDV3SaveBatchResults', [2080, 20], {
        'output_directory': 'output/wdv3', 'suffix': '_review', 'extension': '.caption'})
    json_export = node(25, 'WDV3SaveBatchResults', [2490, 20], {
        'content': 'compact_json', 'layout': 'batch', 'output_directory': 'output/wdv3',
        'filename': 'batch', 'include_masks': True})
    caption_export['title'] = 'One _review.caption per image'
    json_export['title'] = 'One batch.regions.json with SAM masks'
    batch_export_graph['nodes'].extend([caption_export, json_export])
    for exporter in (caption_export, json_export):
        wire(batch_export_graph, batch_source, 'results', exporter, 'results')
    batch_export_graph['last_link_id'] = max(row[0] for row in batch_export_graph['links'])
    batch_export_graph['extra']['description'] = (
        'One filtered result feeds both exports. Load Image provides pixels only, so captions '
        'use image_0001_review.caption unless paths are already in results or supplied as files.')
    variants['comfyui_wdv3_batch_export.json'] = batch_export_graph

    local_graph = deepcopy(pipeline)
    remove_nodes(local_graph, {21})
    local_nodes = {n['id']: n for n in local_graph['nodes']}
    local_filter = node(21, 'WDV3FilterTagSets', [1230, 20])
    cleanup = node(30, 'WDV3RemoveRedundantTags', [1640, 20], {
        'regex_enabled': True, 'scope': 'all',
        'regex_relations_json': json.dumps([
            {'id': 'colors', 'specific': r'(?:black|white|red|blue)_(?P<base>.+)', 'general': r'\g<base>'},
            {'id': 'skirt_lengths', 'specific': r'(?:mini|micro)(?P<base>skirt)', 'general': r'\g<base>'}])})
    local_merge = node(31, 'WDV3MergeTagSets', [2050, 20])
    local_inspect = node(32, 'WDV3Inspect', [2050, 500])
    local_inspect['title'] = 'Local tags / before and after'
    local_nodes[22]['pos'] = [2460, 20]
    local_nodes[23]['pos'] = [2870, 20]
    local_graph['nodes'].extend([local_filter, cleanup, local_merge, local_inspect])
    wire(local_graph, local_nodes[20], 'evidence', local_filter, 'evidence')
    wire(local_graph, local_nodes[3], 'options', local_filter, 'options')
    wire(local_graph, local_filter, 'tag_sets', cleanup, 'tag_sets')
    wire(local_graph, cleanup, 'tag_sets', local_merge, 'tag_sets')
    wire(local_graph, cleanup, 'tag_sets', local_inspect, 'tag_sets')
    wire(local_graph, local_merge, 'results', local_nodes[22], 'results')
    local_graph['last_node_id'] = 32
    local_graph['last_link_id'] = max(row[0] for row in local_graph['links'])
    variants['comfyui_wdv3_postprocessing.json'] = local_graph
    conditional_graph = deepcopy(local_graph)
    detector = next(n for n in conditional_graph['nodes'] if n['id'] == 7)
    clothes = node(7, 'WDV3YOLODetector', detector['pos'], {'source_name': 'clothes'})
    clothes['inputs'] = detector['inputs']
    clothes['outputs'] = detector['outputs']
    conditional_graph['nodes'][conditional_graph['nodes'].index(detector)] = clothes

    old = next(n for n in conditional_graph['nodes'] if n['id'] == 30)
    conditional = node(30, 'WDV3ConditionalTagRules', old['pos'], {
        'scope': 'regions', 'sources': 'clothes',
        'rules_json': json.dumps([{'id': 'apron_suppresses_dress', 'all_of': ['apron'], 'remove': ['dress']}])})
    conditional['inputs'][0]['link'] = old['inputs'][0]['link']
    conditional['outputs'] = old['outputs']
    conditional_graph['nodes'][conditional_graph['nodes'].index(old)] = conditional
    variants['comfyui_wdv3_conditional_tags.json'] = conditional_graph

    text_graph = {'nodes': [], 'links': [], 'groups': [], 'config': {},
                  'extra': {'description': 'Edit either string and queue the graph. No image or models are needed.'},
                  'version': .4, 'last_node_id': 6, 'last_link_id': 4}
    for start, y, title, entry, operation, fields in [
            (1, 20, 'Full frame: jacket → purple jacket', {'tags': 'jacket, purple jacket'},
             'WDV3RemoveRedundantTags', {'textual_enabled': True, 'scope': 'full'}),
            (4, 400, 'Region clothes: apron removes dress',
             {'tags': 'apron, dress', 'target': 'region', 'source_name': 'clothes'},
             'WDV3ConditionalTagRules', {'scope': 'regions', 'sources': 'clothes',
                'rules_json': json.dumps([{'id': 'apron', 'all_of': ['apron'], 'remove': ['dress']}])}),
    ]:
        source = node(start, 'WDV3TagSetsFromText', [20, y], entry)
        source['title'] = title
        step = node(start + 1, operation, [420, y], fields)
        result = node(start + 2, 'WDV3TagSetsToText', [820, y])
        text_graph['nodes'].extend([source, step, result])
        wire(text_graph, source, 'tag_sets', step, 'tag_sets')
        wire(text_graph, step, 'tag_sets', result, 'tag_sets')
    variants['comfyui_wdv3_text_postprocessing.json'] = text_graph

    folder_post = workflow(folder=True, yolo=True)
    folder_node = next(n for n in folder_post['nodes'] if n['type']=='WDV3TagFolder')
    config_node = node(90, 'WDV3PostprocessingConfig', [800,1100], {'postprocessing_json': json.dumps([
        {'operation':'conditional_remove','scope':'regions','rules':[{'id':'apron','all_of':['apron'],'remove':['dress']}]},
        {'operation':'remove_redundant','scope':'all','textual_enabled':True}])})
    folder_post['nodes'].append(config_node)
    wire(folder_post, config_node, 'postprocessing', folder_node, 'postprocessing')
    folder_post['last_node_id']=90
    folder_post['last_link_id']=max(row[0] for row in folder_post['links'])
    variants['comfyui_wdv3_folder_postprocessing.json']=folder_post
    folder_redundancy = deepcopy(folder_post)
    remove_nodes(folder_redundancy, {90})
    settings = node(90, 'WDV3RedundancySettings', [800,1100],
                    {'textual_enabled': True, 'scope': 'all'})
    settings['title'] = 'Enable or disable whole-word redundancy here'
    folder_redundancy['nodes'].append(settings)
    wire(folder_redundancy, settings, 'postprocessing',
         next(n for n in folder_redundancy['nodes'] if n['type'] == 'WDV3TagFolder'), 'postprocessing')
    folder_redundancy['last_link_id'] = max(row[0] for row in folder_redundancy['links'])
    folder_redundancy['extra']['description'] = (
        'Choose an input folder and configure the models. Redundancy Settings replaces the JSON '
        'configuration: toggle the heuristic, select a scope, or protect tags before saving.')
    variants['comfyui_wdv3_folder_redundancy.json'] = folder_redundancy
    automatic_graph=workflow(yolo=True)
    for index,existing in enumerate(automatic_graph['nodes']):
        if existing['type']=='WDV3Options':
            settings=node(existing['id'],'WDV3Options',existing['pos'],
                          {'cache_mode':'reuse','cache_dataset_root':'CHANGE_TO_DATASET_FOLDER'})
            settings['outputs']=existing['outputs']
            automatic_graph['nodes'][index]=settings
    variants['comfyui_wdv3_automatic_cache.json']=automatic_graph
    def dataset_graph(name, append=False, cold=False):
        graph={'nodes':[], 'links':[], 'groups':[], 'config':{}, 'extra':{}, 'version':0.4}
        store=node(1,'WDV3CalculationStore',[20,20],{'dataset_root':'CHANGE_TO_DATASET_FOLDER','mode':'reuse_only' if cold else 'reuse'})
        options=node(2,'WDV3Options',[20,400])
        graph['nodes']=[store,options]
        if name=='txt':
            captions=node(3,'WDV3LoadCaptions',[430,20])
            editor=node(4,'WDV3EditCaptions',[840,20],{'operations_json':json.dumps([{'remove':['watermark'],'add_after':['dataset_tag']}])})
            graph['nodes'] += [captions,editor]
            wire(graph,store,'calculation_store',captions,'calculation_store')
            wire(graph,captions,'captions',editor,'captions')
            prepared=editor
        else:
            if cold:
                source=node(3,'WDV3LoadEvidence',[430,20],{'artifact_ids':'PASTE_ARTIFACT_ID'})
                graph['nodes'].append(source)
                wire(graph,store,'calculation_store',source,'calculation_store')
            else:
                files=node(3,'WDV3DatasetFiles',[20,1100],{'recursive':True})
                settings=node(4,'WDV3InferenceSettings',[430,400],{'wd_local_path':'CHANGE_TO_LOCAL_WD_FOLDER'})
                planner=node(5,'WDV3PlanCalculations',[840,20])
                source=node(6,'WDV3ComputeMissingEvidence',[1250,20])
                graph['nodes'] += [files,settings,planner,source]
                wire(graph,store,'calculation_store',files,'calculation_store')
                wire(graph,store,'calculation_store',planner,'calculation_store')
                wire(graph,settings,'inference',planner,'inference')
                wire(graph,files,'files',planner,'files')
                wire(graph,options,'options',planner,'options')
                wire(graph,planner,'plan',source,'plan')
            filtering=node(10,'WDV3FilterTagSets',[1660,20])
            cleanup=node(11,'WDV3RemoveRedundantTags',[2070,20],{'textual_enabled':True})
            merged=node(12,'WDV3MergeTagSets',[2480,20])
            prepared=node(13,'WDV3CombineCaptions',[2890,20])
            graph['nodes'] += [filtering,cleanup,merged,prepared]
            wire(graph,source,'evidence',filtering,'evidence')
            wire(graph,options,'options',filtering,'options')
            wire(graph,filtering,'tag_sets',cleanup,'tag_sets')
            wire(graph,cleanup,'tag_sets',merged,'tag_sets')
            wire(graph,merged,'results',prepared,'results')
            if append:
                old=node(14,'WDV3LoadCaptions',[2480,500]);graph['nodes'].append(old)
                wire(graph,store,'calculation_store',old,'calculation_store')
                wire(graph,old,'captions',prepared,'captions')
        export_settings=node(20,'WDV3CaptionExportSettings',[3300,400],{'write_mode':'append' if append else ('overwrite' if name=='txt' else 'error')})
        preview=node(21,'WDV3PlanCaptionExport',[3710,20])
        save=node(22,'WDV3SaveCaptions',[4120,20])
        graph['nodes'] += [export_settings,preview,save]
        wire(graph,options,'options',export_settings,'options')
        wire(graph,store,'calculation_store',preview,'calculation_store')
        wire(graph,prepared,'captions',preview,'captions')
        wire(graph,export_settings,'caption_export',preview,'caption_export')
        wire(graph,preview,'caption_plan',save,'caption_plan')
        graph.update(last_node_id=22,last_link_id=max(row[0] for row in graph['links']))
        return graph
    variants['comfyui_wdv3_caption_txt_only.json']=dataset_graph('txt')
    variants['comfyui_wdv3_caption_append.json']=dataset_graph('append',append=True,cold=True)
    variants['comfyui_wdv3_cold_restart_refilter.json']=dataset_graph('cold',cold=True)
    variants['comfyui_wdv3_incremental_folder.json']=dataset_graph('folder')
    for route, suffix in [('separate', 'separate'), ('merge_to_parent', 'merge')]:
        loader = node(1, 'LoadImage', [20, 20])
        wd = node(2, 'WDV3ModelLoader', [20, 400])
        options = node(3, 'WDV3Options', [410, 20])
        eyes = node(4, 'WDV3YOLODetector', [800, 20], {'source_name': 'eyes', 'custom_model_path': 'eyes.pt'})
        face_rules = node(5, 'WDV3RegionRules', [1200, 20], {'child_tag_route': route})
        face = node(6, 'WDV3YOLODetector', [1600, 20], {'source_name': 'face', 'model': 'face_yolov9c.pt'})
        body_rules = node(7, 'WDV3RegionRules', [2000, 20], {'child_tag_route': route})
        body = node(8, 'WDV3YOLODetector', [2400, 20], {'source_name': 'body'})
        tagger = node(9, 'WDV3Tagger', [2800, 20])
        preview = node(10, 'WDV3Preview', [3200, 20])
        graph = dict(nodes=[loader, wd, options, eyes, face_rules, face, body_rules, body, tagger, preview],
                     links=[], groups=[], config={}, extra={}, version=.4)
        for src, out, dst, inp in [(eyes, 'detectors', face_rules, 'child_detectors'),
            (face_rules, 'rules', face, 'rules'), (face, 'detectors', body_rules, 'child_detectors'),
            (body_rules, 'rules', body, 'rules'), (body, 'detectors', tagger, 'detectors'),
            (loader, 'IMAGE', tagger, 'images'), (wd, 'wd_model', tagger, 'wd_model'),
            (options, 'options', tagger, 'options'), (tagger, 'results_json', preview, 'results_json')]:
            wire(graph, src, out, dst, inp)
        graph.update(last_node_id=10, last_link_id=len(graph['links']))
        variants['comfyui_wdv3_cascade_'+suffix+'.json'] = graph
    txt_graph = workflow()
    tagger = next(n for n in txt_graph['nodes'] if n['type']=='WDV3Tagger')
    saver = node(90, 'WDV3SaveResult', [1640,20], {'save_txt':True,'save_json':False,
        'filename':'tags-only','output_directory':'output/wdv3'})
    saver['title']='Save TXT: only tags connected; JSON disabled'
    tagger['title']='Tag image: connect tags to Save Result'
    txt_graph['nodes'].append(saver)
    wire(txt_graph,tagger,'tags',saver,'tags')
    txt_graph['last_node_id']=90
    txt_graph['last_link_id']=max(row[0] for row in txt_graph['links'])
    txt_graph['extra']['description']='Load an image and select a tagger model. Save Result receives only tags. save_txt=true, save_json=false. Expected: output/wdv3/tags-only.txt contains the exact tags; no JSON input or JSON file is needed. Set overwrite=true to replace an existing TXT.'
    variants['comfyui_wdv3_save_txt_only.json']=txt_graph
    region_graph = workflow(yolo=True)
    tagger = next(n for n in region_graph['nodes'] if n['type'] == 'WDV3Tagger')
    saver = node(91, 'WDV3SaveRegionResults', [1660, 20], {
        'output_directory': 'output/wdv3', 'filename': 'person-regions', 'write_mode': 'overwrite'})
    saver['title'] = 'Compact JSON: frame and separate regions'
    region_graph['nodes'].append(saver)
    wire(region_graph, tagger, 'results_json', saver, 'results_json')
    region_graph['last_node_id'] = 91
    region_graph['last_link_id'] = max(link[0] for link in region_graph['links'])
    region_graph['extra']['description'] = (
        'Select an image and YOLO model. View region tags in Results Viewer. '
        'Save Region Results writes person-regions.regions.json with accepted tags and region geometry. '
        'Enable include_scores, include_caption or include_aggregate to add detail.')
    variants['comfyui_wdv3_save_region_results.json'] = region_graph
    for name, graph in variants.items():
        if only is not None and name not in only:
            continue
        path = root / "examples" / name
        path.write_text(json.dumps(graph, ensure_ascii=False, indent=2), encoding="utf-8")
        print(path)


if __name__ == "__main__":
    build(Path(__file__).resolve().parents[1], set(sys.argv[1:]) or None)
