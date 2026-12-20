"""One SSH session, one private queue, two at-most-once submissions."""
import asyncio
import base64
from contextlib import AsyncExitStack, suppress
import hashlib
import io
import json
import os
from pathlib import Path
import re
import time
import uuid
from threading import Thread
from concurrent.futures import Future
import getpass
import warnings

from PIL import Image
from manager.comfy_evidence import local_export

from .comfy_lease import CONTROL, MAX_RETURN
from .comfy_pair import expanded, fingerprint, graph, graph_pins, settings
from .remote_rental import Blocked, STOP_MARGIN
from .remote_ssh import pinned_connection, regular


HELPER = Path(__file__).with_name("comfy_pod.py")


def serialized(data):
    return json.dumps(data, ensure_ascii=False, allow_nan=False).encode()


def save(path, data):
    temp = path.with_suffix(".tmp")
    if not isinstance(data, bytes):
        data = serialized(data)
    with temp.open("xb") as out:
        out.write(data)
        out.flush()
        os.fsync(out.fileno())
    temp.replace(path)
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_text("utf8"))


OUTPUTS = {"71": "CLIP", "72": "VAE", "78": "MODEL", "74": "LATENT", "75": "CONDITIONING",
           "77": "CONDITIONING", "76": "LATENT", "73": "IMAGE", "46": "IMAGE"}


def check_node_schema(nodes, actual):
    """Report absent model files separately, without relaxing the execution gate."""
    missing = []
    for key, node in actual.items():
        info = nodes[node["class_type"]]
        inputs = info["input"]
        required = inputs["required"]
        args = node["inputs"]
        if (info.get("api_node") or not required.keys() <= args.keys()
                or info["output"] != [OUTPUTS[key]]
                or (key == "46") is not info["output_node"]):
            raise Blocked("Node schema mismatch")
        for name, value in args.items():
            spec = (required | inputs.get("optional", {}))[name]
            kind = spec[0]
            options = spec[1] if len(spec) > 1 else {}
            if isinstance(value, list):
                ok = kind == OUTPUTS[value[0]]
            elif isinstance(kind, list) or kind == "COMBO":
                choices = kind if isinstance(kind, list) else options["options"]
                ok = isinstance(choices, list) and value in choices
                if not ok and isinstance(choices, list) and (key, name) in {
                    ("71", "clip_name"), ("72", "vae_name"), ("78", "unet_name")
                }:
                    missing.append(value)
                    continue
            elif type(value) in (float, int):
                ok = (kind == ("FLOAT" if type(value) is float else "INT")
                      and options.get("min", value) <= value <= options.get("max", value))
            else:
                ok = kind == "STRING" and name in ("text", "filename_prefix")
            if not ok:
                raise Blocked("Node input or model unavailable")
    return missing


def validate_nodes(nodes, actual):
    if check_node_schema(nodes, actual):
        raise Blocked("Node input or model unavailable")


def ready(report, policy, pair):
    gpu, = report["devices"]
    required = {n["class_type"] for n in graph(pair, "").values()}
    if (gpu["type"] != "cuda" or gpu["vram_free"] < 10*1024**3
            or report["free"] < 10**9 or report["sockets"] != ["0100007F:1FFC"]
            or not isinstance(report["nodes"], dict) or set(report["nodes"]) != required
            or fingerprint(report.get("isolation")) != fingerprint(dict(
                uid=65534, gid=65534, capabilities=0, no_new_privs=True, interfaces=["lo"], same_netns=True))
            or report["files"] != {r["name"]: r["sha256"] for r in policy["files"]}
            or not 0 <= report["used"] <= policy["inbound_bytes"]):
        raise Blocked("Invalid GPU, disk, listener, nodes, traffic or file receipt")
    try:
        for job in pair["jobs"]:
            validate_nodes(report["nodes"], graph(pair, job["prompt"]))
    except (KeyError, TypeError, IndexError):
        raise Blocked("Invalid object_info") from None
    return fingerprint(report)


def receive(folder, side, job, pair, environment, uid, response, hashes):
    h = response["history"]
    if (h["prompt"][1] != uid or h["status"]["completed"] is not True
            or h["status"]["status_str"] != "success"
            or len(h["outputs"]["46"]["images"]) != 1):
        raise Blocked("Execution history mismatch")
    facts = settings(pair, h["prompt"][2], job["prompt"], environment)
    data = base64.b64decode(response["png"], validate=True)
    sha = hashlib.sha256(data).hexdigest()
    if sha != response["sha256"]:
        raise Blocked("Transfer integrity failure")
    with Image.open(io.BytesIO(data), formats=["PNG"]) as im:
        if im.size != (pair["width"], pair["height"]) or im.is_animated:
            raise Blocked("Unexpected PNG dimensions")
        im.verify()
    with Image.open(io.BytesIO(data), formats=["PNG"]) as im:
        im.load()
    hashes[f"{side}.history.json"] = save(folder / f"{side}.history.json", h)
    hashes[f"{side}.png"] = save(folder / f"{side}.png", data)
    return dict(job, id=f"{folder.name}-{side}", prompt_id=uid, settings=facts,
                file=f"{side}.png", sha256=sha)


class Tunnel:
    """Framed loopback HTTP over SSH stdio, without an exposed local TCP listener."""

    def __init__(self, process, command_size):
        self.proc = process
        self.sent = command_size
        self.received = 0
        self.buffer = bytearray()
        self.used = 0
        self.complete = False

    async def call(self, body):
        request = uuid.uuid4().hex if "op" in body else None
        line = json.dumps(dict(body, request=request)).encode()+b"\n"
        if self.sent + len(line) > CONTROL:
            raise Blocked("Control traffic")
        self.proc.stdin.write(line)
        self.sent += len(line)
        await self.proc.stdin.drain()
        while True:
            while b"\n" not in self.buffer:
                if self.received >= MAX_RETURN:
                    raise Blocked("Return limit reached")
                chunk = await self.proc.stdout.read(min(65536, MAX_RETURN-self.received))
                self.received += len(chunk)
                if not chunk or self.received > MAX_RETURN:
                    raise Blocked("SSH interrupted or return limit reached")
                self.buffer.extend(chunk)
            raw, _, self.buffer = self.buffer.partition(b"\n")
            reply = json.loads(raw)
            if request is None:
                count = reply.get("progress", reply.get("used"))
                if type(count) is not int or not self.used <= count <= body["inbound_bytes"]:
                    raise Blocked("Invalid resource traffic")
                self.used = count
                if "progress" in reply:
                    continue
                self.complete = True
                if reply.get("failed"):
                    raise Blocked("Resource preparation failed")
                return reply
            if reply.get("request") == request:
                return reply["payload"]


async def execute(folder, pair, policy, tunnel, journal, check, timeout, *, root, prepared=None):
    state = folder/"state.json"
    initial = {k: policy[k] for k in ("files", "cached", "inbound_bytes")}
    initial["branch_hash"] = fingerprint(expanded(dict(seed=0, width=1024, height=1024), ""))
    initial["required"] = sorted({n["class_type"] for n in graph(pair, "").values()})
    initial["space"] = policy["inbound_bytes"] + 4*10**9 + 3*sum(
        r["size"] for r in policy["files"] if r["name"].endswith(".whl"))
    active = None
    pending = root/"pending"/folder.name
    pending.parent.mkdir(mode=0o700, exist_ok=True)
    hashes = {name: save(folder/name, value) for name, value in
              (("plan.json", pair), ("policy.json", policy))}
    def checkpoint():
        save(pending, dict(pair=folder.name, session=journal["session"], jobs=journal["jobs"],
                           hashes=hashes, reason=journal.get("failure", "execution_interrupted")))
    try:
        seconds = timeout("prepare")
        report = await asyncio.wait_for(tunnel.call(initial), seconds)
        timeout("prepare")
        environment = ready(report, policy, pair)
        hashes["environment.json"] = save(folder/"environment.json", report)
        timeout("prepare")
        if prepared:
            prepared(journal["session"])
        for side, job in zip("AB", pair["jobs"], strict=True):
            journal.update(side=side)
            timeout("work")
            uid = str(uuid.uuid4())
            command = dict(op="submit", prompt_id=uid, prompt=graph(pair, job["prompt"]))
            if (fingerprint(pair) != policy["pair_sha256"] or graph_pins(pair) != policy["graphs"]
                    or fingerprint(command["prompt"]) != policy["graphs"][len(journal["jobs"])]):
                raise Blocked("Unapproved graph")
            hashes[side+".graph.json"] = save(folder/(side+".graph.json"), command["prompt"])
            await asyncio.wait_for(bounded_read(check), timeout("work"))
            timeout("work")
            journal.update(intent=uid, phase="unknown", side=side)
            save(state, journal)
            active = uid
            seconds = min(30, timeout("work"))
            try:
                ack = await asyncio.wait_for(tunnel.call(command), seconds)
            except (TimeoutError, OSError, Blocked, ValueError):
                ack = {}
            response = None
            if ack.get("prompt_id") != uid:
                journal.update(phase="unknown")
                save(state, journal)
                seconds = min(15, timeout("export"))
                found = await asyncio.wait_for(tunnel.call(dict(command, op="reconcile")), seconds)
                if found and ("history" in found or "error" in found):
                    response = found
                elif not found or found.get("queued") is not True:
                    raise TimeoutError("Unknown POST; absent from history and queue")
            elif ack.get("node_errors"):
                raise Blocked("Queue rejected job")
            journal.update(phase="queued")
            save(state, journal)
            while not response:
                await asyncio.wait_for(bounded_read(check), timeout("export"))
                seconds = timeout("export")
                response = await asyncio.wait_for(
                    tunnel.call(dict(op="history", prompt_id=uid)), seconds)
                if response:
                    break
                timeout("work")
                await asyncio.sleep(2)
            if response.get("error") == "execution_failed":
                raise Blocked("ComfyUI execution failed")
            result = receive(folder, side, job, pair, environment, uid, response, hashes)
            journal["jobs"].append(result)
            journal.update(phase="verified")
            checkpoint()
            save(state, journal)
            active = None
    except BaseException as exc:
        journal["failure"] = f'{journal.get("side", "setup")}: {type(exc).__name__}'
        if isinstance(exc, (Blocked, TimeoutError)):
            journal["failure"] += ": " + str(exc)[:180]
        checkpoint()
        raise
    finally:
        if active:
            with suppress(Exception):
                ack = await asyncio.wait_for(tunnel.call(dict(op="cancel", prompt_id=active)), 4)
                journal["cancel_requested"] = ack.get("cancelled") == active
        with suppress(Exception):
            ack = await asyncio.wait_for(tunnel.call(dict(op="close")), 8)
            journal["clean"] = ack == {"clean": True}
        traffic = dict(sent=tunnel.sent, received=tunnel.received,
                       resource_bytes_observed=getattr(tunnel, "used", 0),
                       resource_measurement_complete=getattr(tunnel, "complete", False),
                       resource_upper_bound=policy["inbound_bytes"])
        journal.update(traffic)
        hashes["traffic.json"] = save(folder/"traffic.json", traffic)
        checkpoint()
        save(state, journal)


async def bounded_read(read):
    future = Future()
    def run():
        if future.set_running_or_notify_cancel():
            try:
                future.set_result(read())
            except BaseException as exc:
                future.set_exception(exc)
    Thread(target=run, daemon=True).start()
    return await asyncio.wrap_future(future)


def unlock(key, encrypted):
    import asyncssh
    with warnings.catch_warnings():
        warnings.simplefilter("error", getpass.GetPassWarning)
        password = getpass.getpass("SSH key passphrase: ") if encrypted else None
    return asyncssh.import_private_key(regular(key).read_bytes(), password)


async def connect(lease, policy, pair, target, key, folder, journal, binding, manager):
    if not re.fullmatch(r"SHA256:[A-Za-z0-9+/]{43}", target["fingerprint"]):
        raise Blocked("Trusted host key fingerprint required")
    p = policy["rental"]
    deadline = binding["deadline"] - p["stop_s"] - STOP_MARGIN
    cutoffs = dict(prepare=binding["since"]+p["prepare_s"],
                   work=deadline-p["export_s"], export=deadline)

    start = time.monotonic()
    wall = time.time()
    def timeout(stage):
        left = cutoffs[stage] - max(time.time(), wall + time.monotonic()-start)
        if left <= 0:
            raise Blocked("Stage time exhausted")
        return left

    def check():
        if local_export(manager, pair) != policy["direct_export"]:
            raise Blocked("Direct export changed")
        lease.binding(policy)
        with lease._supervised() as current:
            if (lease._binding(current) != lease._binding(binding)
                    or current.get("claimed") != binding["session"]
                    or current.get("claimed_watch") != binding["claimed_watch"]
                    or current["approval"] != binding["approval"]
                    or current["status"] != "running" or current.get("pending")
                    or lease._stop_reason(current, lease.clock())):
                raise Blocked("Inactive or expired lease")

    source = HELPER.read_bytes()
    if hashlib.sha256(source).hexdigest() != policy["helper"]:
        raise Blocked("Helper changed")
    encoded = base64.b64encode(source).decode()
    command = f"""python3.12 -I -u -c "import base64;exec(base64.b64decode('{encoded}'))" """
    async with AsyncExitStack() as stack:
        async with asyncio.timeout(timeout("prepare")):
            selected = await bounded_read(lambda: lease.destination(target["host"], target["port"], target["user"]))
            if selected["session"] != binding["session"]:
                raise Blocked("Wrong lease")
            timeout("prepare")
            identity = await bounded_read(lambda: unlock(key, target.get("encrypted_key", True)))
            timeout("prepare")
            conn = await stack.enter_async_context(pinned_connection(target, identity))
            timeout("prepare")
            if conn.get_server_host_key().get_fingerprint("sha256") != target["fingerprint"]:
                raise Blocked("Host key changed")
            await bounded_read(check)
            timeout("prepare")
            process = await stack.enter_async_context(conn.create_process(command, encoding=None))
        await execute(folder, pair, policy, Tunnel(process, len(command)), journal, check, timeout,
                      root=lease.root, prepared=lease.prepared)


def seal(lease, folder):
    if not re.fullmatch("[0-9a-f]{32}", folder.name):
        raise Blocked("Invalid pair directory")
    pending = lease.root/"pending"/folder.name
    if not pending.is_file():
        raise Blocked("Missing private execution record")
    journal = read(pending)
    status = lease.reconcile()
    if status["session"] != journal["session"] or status["status"] != "stopped":
        raise Blocked("Stop unconfirmed; reconcile before publishing")
    stop = {k: status.get(k) for k in
            ("id", "session", "generation", "status", "cost_kop", "disk_kop_h", "disk_kop_day", "notice")}
    stop["billing_unverified"] = bool(status.get("billing_unverified") or type(stop["cost_kop"]) is not int)
    if stop["billing_unverified"]:
        stop["last_verified_cost_kop"] = stop["cost_kop"]
        stop["cost_kop"] = None
        stop["notice"] = "Stop confirmed; cumulative cost unverified. Check provider billing. " + (stop["notice"] or "")
    journal["billing_unverified"] = stop["billing_unverified"]
    hashes = journal["hashes"]
    for name, expected in hashes.items():
        with (folder/name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise Blocked("Changed result: "+name)
    directory = lease.root/"receipts"
    directory.mkdir(mode=0o700, exist_ok=True)
    receipt = directory/(folder.name+".json")
    if receipt.exists():
        raise Blocked("Already sealed")
    hashes["stop.json"] = save(folder/"stop.json", stop)
    if journal["jobs"]:
        reason = journal["reason"] if len(journal["jobs"]) < 2 else ""
        manifest = dict(schema="wdv3.comfy-pair.v1", provider="comfyui",
                        pair=folder.name, jobs=journal["jobs"], reason=reason)
        hashes["manifest.json"] = save(folder/"manifest.json", manifest)
        save(receipt, journal)
    return stop
