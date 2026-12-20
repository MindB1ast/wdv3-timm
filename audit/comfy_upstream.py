"""Offline, read-only proof of the pinned Anima base branch. No ComfyUI imports."""
import argparse
import hashlib
import json
from pathlib import Path

from . import comfy_pair as pair
from .comfy_pod import base_branch
from .remote_rental import Blocked


def require(condition, reason):
    if not condition:
        raise Blocked(reason)


def nodes_by_id(nodes):
    result = {n["id"]: n for n in nodes}
    require(len(result) == len(nodes) and all(type(k) is int and n["mode"] == 0
                                              for k, n in result.items()), "duplicate or disabled node")
    return result


def wiring(nodes, links, group=None):
    """Reconcile both port tables with every link, including the virtual group ports."""
    incoming, outgoing = {}, {}

    def add(table, ids, key, index, port):
        for uid in ids:
            require(type(uid) is int and uid not in table, "duplicate link")
            table[uid] = (key, index, port["type"], port["name"])

    for key, node in nodes.items():
        for slot, port in enumerate(node["inputs"]):
            if port["link"] is not None:
                add(incoming, [port["link"]], key, slot, port)
            else:
                require(key == 90, "disconnected input")
        for slot, port in enumerate(node["outputs"]):
            add(outgoing, port["links"] or [], key, slot, port)
    if group:
        for index, port in enumerate(group["inputs"]):
            add(outgoing, port["linkIds"], group["inputNode"]["id"], index, port)
        for index, port in enumerate(group["outputs"]):
            add(incoming, port["linkIds"], group["outputNode"]["id"], index, port)

    require(len(links) == len(incoming) and incoming.keys() == outgoing.keys(), "orphan link")
    edges = {}
    for row in links:
        if group:
            row = [row[k] for k in ("id", "origin_id", "origin_slot", "target_id", "target_slot", "type")]
        uid, src, index, dst, slot, kind = row
        require(all(type(v) is int for v in row[:5]) and uid in incoming, "invalid link")
        source, target = outgoing.pop(uid), incoming.pop(uid)
        require(source[:3] == (src, index, kind) and target[:3] == (dst, slot, kind),
                f"link {uid} disagrees with ports")
        key = (dst, target[3])
        require(key not in edges, "ambiguous input")
        edges[key] = (src, index)
    return edges


def project(template):
    """Validate the structure before folding switches or substituting any slots."""
    group, = template["definitions"]["subgraphs"]
    top = nodes_by_id(template["nodes"])
    nodes = nodes_by_id(group["nodes"])
    require({k: n["type"] for k, n in top.items()} == {
        46: "SaveImage", 48: "MarkdownNote", 90: group["id"], 91: "ResolutionSelector",
    }, "unexpected outer graph")
    require({k: n["type"] for k, n in nodes.items()} == {
        71: "CLIPLoader", 72: "VAELoader", 73: "VAEDecode", 74: "EmptyLatentImage",
        75: "CLIPTextEncode", 76: "KSampler", 77: "CLIPTextEncode", 78: "UNETLoader",
        79: "PrimitiveInt", 81: "PrimitiveInt", 83: "LoraLoaderModelOnly",
        84: "ComfySwitchNode", 85: "ComfySwitchNode", 86: "PrimitiveFloat",
        87: "ComfySwitchNode", 88: "PrimitiveFloat", 89: "PrimitiveBoolean",
    }, "unexpected nested node")
    require(wiring(top, template["links"]) == {
        (46, "images"): (90, 0), (90, "width"): (91, 0), (90, "height"): (91, 1),
    } and top[91]["widgets_values"] == ["1:1 (Square)", 1, 16], "outer wiring")
    proxies = [(77, "text"), (75, "text"), (74, "width"), (74, "height"), (76, "seed"),
               (78, "unet_name"), (71, "clip_name"), (72, "vae_name"), (89, "value"), (83, "lora_name")]
    require(top[90]["properties"]["proxyWidgets"] == [[str(k), name] for k, name in proxies]
            and not top[90]["widgets_values"] and not group["widgets"]
            and [i["name"] for i in group["inputs"]] ==
            ["text", "text_1", "width", "height", "seed", "unet_name", "clip_name",
             "vae_name", "value", "lora_name"], "subgraph proxy override")
    expected = {target: (-10, index) for index, target in enumerate(proxies)}
    expected.update({
        (-20, "IMAGE"): (73, 0), (73, "samples"): (76, 0), (73, "vae"): (72, 0),
        (75, "clip"): (71, 0), (77, "clip"): (71, 0), (83, "model"): (78, 0),
        (76, "positive"): (77, 0), (76, "negative"): (75, 0), (76, "latent_image"): (74, 0),
    })
    for control, switch, off, on in (("model", 84, 78, 83), ("steps", 85, 79, 81), ("cfg", 87, 86, 88)):
        expected[76, control] = switch, 0
        expected[switch, "on_false"] = off, 0
        expected[switch, "on_true"] = on, 0
        expected[switch, "switch"] = 89, 0
        require(nodes[switch]["widgets_values"][0] is False, "switch default")
    require(wiring(nodes, group["links"], group) == expected, "subgraph wiring")
    require(nodes[89]["widgets_values"][0] is False, "turbo enabled")
    sampler = nodes[76]["widgets_values"]
    require(sampler[1] == "randomize" and sampler[2:4] ==
            [nodes[79]["widgets_values"][0], nodes[86]["widgets_values"][0]], "sampler defaults")
    for key, (path, _, _) in zip((78, 71, 72), pair.FILES, strict=True):
        directory, filename = path.split("/")
        model, = nodes[key]["properties"]["models"]
        require(nodes[key]["widgets_values"][0] == filename and model["name"] == filename
                and model["directory"] == directory and model["url"] ==
                "https://huggingface.co/circlestone-labs/Anima/resolve/main/split_files/"+path,
                f"model mismatch: {key}")
    base = base_branch(template)
    require(pair.fingerprint(base) == pair.BASE_API_SHA, "upstream base parameters changed")
    return base


def verify(path, object_info=None):
    source = pair.resources()[0]
    raw = path.read_bytes()
    require(len(raw) == source["size"] and hashlib.sha256(raw).hexdigest() == source["sha256"],
            "upstream size or SHA-256 mismatch")
    base = project(json.loads(raw))
    pins = []
    for width, height, seed, prompt in ((1024, 1024, 0, ""), (1248, 832, 34172, "blue sky, cloud")):
        slots = dict(width=width, height=height, seed=seed)
        api = pair.graph(slots, prompt)
        pin = pair.api_pin(api, slots, prompt)
        require(pin == pair.fingerprint(pair.expanded(slots, prompt)), "editor/API mismatch")
        pins.append(pin)
    report = dict(template=pair.TEMPLATE, bytes=len(raw), sha256=source["sha256"],
                  nodes=len(base), branch_sha256=pair.fingerprint(base), api_sha256=pins)
    if object_info:
        from .comfy_queue import check_node_schema

        data = object_info.read_bytes()
        schemas = json.loads(data)
        missing = check_node_schema(schemas, api)
        report.update(object_info_sha256=hashlib.sha256(data).hexdigest(),
                      schemas_checked=len({n["class_type"] for n in api.values()}),
                      missing_models=missing, models_listed=not missing)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("template", type=Path)
    parser.add_argument("--object-info", type=Path, help="Local snapshot; report model availability separately")
    args = parser.parse_args()
    try:
        print(json.dumps(verify(args.template, args.object_info), indent=2))
    except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        parser.error(str(exc))
