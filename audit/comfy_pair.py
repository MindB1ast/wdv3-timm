"""Local Direct inputs and the fixed non-turbo branch of image_anima_base_v1."""
import hashlib
import json
import math
import re
import unicodedata
from copy import deepcopy
from pathlib import Path

from .remote_rental import Blocked, number


TEMPLATE = "image_anima_base_v1"
SOURCE = "https://raw.githubusercontent.com/Comfy-Org/workflow_templates/eabca39e45ea28b45ebba760e0d39aad3433acfb/templates/image_anima_base_v1.json"
HF = "https://huggingface.co/circlestone-labs/Anima/resolve/1bb9a04f43992ebb2ad28bcdb79bf14fc6ddf101/"
LICENSE = "CircleStone Labs Non-Commercial v1.2 + NVIDIA Open Model (derivative)"
COMFY = "81ede5430d11d1b4020e8bf0d84fbf990896696e"
NEGATIVE = "worst quality, low quality, score_1, score_2, score_3, blurry, jpeg artifacts, sepia"
FILES = (
    ("diffusion_models/anima-base-v1.0.safetensors", 4182218328, "bd43b7cffe1ed1153d9c41e7beb2f18cb1273eafbaa3af3edd6a173dc90a006e"),
    ("text_encoders/qwen_3_06b_base.safetensors", 1192135096, "cd2a512003e2f9f3cd3c32a9c3573f820bb28c940f73c57b1ddaa983d9223eba"),
    ("vae/qwen_image_vae.safetensors", 253806246, "a70580f0213e67967ee9c95f05bb400e8fb08307e017a924bf3441223e023d1f"),
)


def resources():
    return [
        dict(name="template.json", url=SOURCE, size=43129, license="MIT",
             sha256="5b4202bac676961b07ab41397c97b0c15d2929e8b56ac3f4b2f2bd38ec1b4897"),
        dict(name="LICENSE.md", url=HF+"LICENSE.md", size=18259, license=LICENSE,
             sha256="761ed5af40f4be63701fdd6a52336c23778961a4fb4e3cd20e4259a501e4e7f8"),
        dict(name="comfy.zip", url="https://codeload.github.com/Comfy-Org/ComfyUI/zip/"+COMFY,
             size=14003970, license="GPL-3.0", sha256="2cfbd899f0dc2a5ad3f5ed7102c6b21ddc6ed942dc4127579513f2600e3f30b6"),
        *[dict(name=name, url=HF+"split_files/"+name, size=size, sha256=sha, license=LICENSE)
          for name, size, sha in FILES],
    ]


def fingerprint(value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def direct(item):
    tags = item["reviewed_tags"]
    if (item["kind"] != "direct" or item["outcome"] != "success" or item.get("reason")
            or not re.fullmatch(r"direct-[\w-]+", item["event"])
            or not isinstance(tags, list) or not tags
            or any(not isinstance(t, str) or not t.strip() for t in tags)):
        raise Blocked("Completed Direct required")
    text = ", ".join(tags)
    if (len(text.encode()) > 8192 or any(unicodedata.category(c).startswith("C") for c in text)
            or re.search(r"[/\\]|://|\b(?:nsfw|explicit|nude|naked|sex|porn)\b", text, re.I)):
        raise Blocked("Unsafe text or path")
    return dict(direct=item["event"], image=number(item["image"], 1),
                version=number(item["version"], 1), prompt=text)


def plan(directs, size, seed):
    a, b = map(direct, directs)
    if (a["image"] != b["image"] or a["version"] == b["version"]
            or a["direct"] == b["direct"] or a["prompt"] == b["prompt"]):
        raise Blocked("Two distinct descriptions of one frame required")
    w, h = (number(v, 1) for v in size)
    scale = 1024 / math.sqrt(w*h)
    width, height = (round(v*scale/16)*16 for v in (w, h))
    if min(width, height) < 512:
        raise Blocked("Unsupported aspect")
    return dict(jobs=[a, b], size=[w, h], width=width, height=height, seed=number(seed),
                negative_prompt=NEGATIVE)


def approve(value, answer):
    if answer != "SFW " + fingerprint(value):
        raise Blocked("Explicit SFW approval of exact texts required")


def graph(pair, prompt):
    def node(kind, **inputs):
        return dict(class_type=kind, inputs=inputs)

    model, clip, vae = (name.split("/")[1] for name, _, _ in FILES)
    return {
        "71": node("CLIPLoader", clip_name=clip, type="stable_diffusion", device="default"),
        "72": node("VAELoader", vae_name=vae),
        "78": node("UNETLoader", unet_name=model, weight_dtype="default"),
        "74": node("EmptyLatentImage", width=pair["width"], height=pair["height"], batch_size=1),
        "75": node("CLIPTextEncode", clip=["71", 0], text=NEGATIVE),
        "77": node("CLIPTextEncode", clip=["71", 0], text=prompt),
        "76": node("KSampler", model=["78", 0], positive=["77", 0], negative=["75", 0],
                   latent_image=["74", 0], seed=pair["seed"], steps=30, cfg=4.0,
                   sampler_name="euler", scheduler="simple", denoise=1.0),
        "73": node("VAEDecode", samples=["76", 0], vae=["72", 0]),
        "46": node("SaveImage", images=["73", 0], filename_prefix="Anima"),
    }


BRANCH = Path(__file__).resolve().parents[1]/"examples/comfyui_wdv3_anima_base.json"
BRANCH_SHA = "2b6131309cf219d4992d4370bc8bc5271505a681eb3e295122fe62971e618ecd"
# Reproduce from the official template with `python -m audit.comfy_upstream FILE`.
BASE_API_SHA = "b323114ccd5ae729401525b594f99dad9809542d1b8f18f8bfe9880707ae2344"


def api_pin(actual, pair, prompt):
    """Only these four leaf values may vary from the verified upstream projection."""
    neutral = deepcopy(actual)
    for key, name, value, default in (
        ("77", "text", prompt, ""), ("76", "seed", pair["seed"], 0),
        ("74", "width", pair["width"], 1024), ("74", "height", pair["height"], 1024),
    ):
        args = neutral[key]["inputs"]
        if type(value) is not type(default) or type(args.get(name)) is not type(default) or args[name] != value:
            raise Blocked(f"Unexpected graph slot {key}.{name}")
        args[name] = default
    if fingerprint(neutral) != BASE_API_SHA:
        raise Blocked("Unexpected graph: upstream template branch mismatch")
    return fingerprint(actual)


def expanded(pair, prompt):
    """Translate the independently pinned, flattened non-turbo workflow."""
    raw = BRANCH.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(raw).hexdigest() != BRANCH_SHA:
        raise Blocked("Expanded template changed")
    template = json.loads(raw)
    widgets = {"71": "clip_name type device", "72": "vae_name", "78": "unet_name weight_dtype",
               "74": "width height batch_size", "75": "text", "77": "text",
               "76": "seed control steps cfg sampler_name scheduler denoise",
               "73": "", "46": "filename_prefix"}
    nodes = {str(n["id"]): n for n in template["nodes"]}
    result = {}
    for key, n in nodes.items():
        args = dict(zip(widgets[key].split(), n["widgets_values"], strict=True))
        result[key] = dict(class_type=n["type"], inputs=args)
    for _, src, port, dest, slot, _ in template["links"]:
        name = nodes[str(dest)]["inputs"][slot]["name"]
        result[str(dest)]["inputs"][name] = [str(src), port]
    result["74"]["inputs"].update(width=pair["width"], height=pair["height"])
    result["77"]["inputs"]["text"] = prompt
    sampler = result["76"]["inputs"]
    sampler.pop("control")
    sampler.update(seed=pair["seed"], cfg=float(sampler["cfg"]), denoise=float(sampler["denoise"]))
    return result


def graph_pins(pair):
    pins = []
    for job in pair["jobs"]:
        prompt = job["prompt"]
        pin = fingerprint(expanded(pair, prompt))
        if api_pin(graph(pair, prompt), pair, prompt) != pin:
            raise Blocked("Graph differs from expanded template")
        pins.append(pin)
    return pins


def settings(pair, actual, prompt, environment):
    if api_pin(actual, pair, prompt) != fingerprint(expanded(pair, prompt)):
        raise Blocked("Unexpected graph or execution parameters")
    sampler = actual["76"]["inputs"]
    return dict(template=TEMPLATE, model="Anima", model_sha256=FILES[0][2],
                graph_sha256=fingerprint(graph(pair, "")), environment_sha256=environment,
                seed=sampler["seed"], width=pair["width"], height=pair["height"],
                steps=sampler["steps"], cfg=sampler["cfg"], sampler=sampler["sampler_name"],
                scheduler=sampler["scheduler"], negative_prompt=NEGATIVE)
