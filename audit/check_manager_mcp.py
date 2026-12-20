# /// script
# requires-python = ">=3.12"
# dependencies = ["mcp==1.30.0", "pillow==13.0.0", "fastapi==0.168.1", "uvicorn==0.57.0"]
# ///
"""Run from the repository root: uv run --script audit/check_manager_mcp.py"""

import asyncio
import base64
import json
import os
import socket
import sys
import tempfile
import threading
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import httpx
import uvicorn
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from manager.api import create_app
from manager.catalog import Catalog


async def check(root):
    data = root / "db"
    folder = root / "dataset"
    folder.mkdir()
    txt = folder / "image.txt"
    txt.write_text("red")
    Image.new("RGB", (90, 70), "red").save(folder / "image.png")
    cat = Catalog(data)
    cat.scan(cat.register(folder, False))
    app = create_app(data, models=root / "models")
    config = json.loads(Path("opencode.json").read_text())
    cmd = config["mcp"]["servers"]["wdv3"]["command"]
    with socket.create_server(("127.0.0.1", 0)) as sock:
        server = uvicorn.Server(uvicorn.Config(app, log_level="error"))
        thread = threading.Thread(
            target=server.run, kwargs={"sockets": [sock]}, daemon=True
        )
        params = StdioServerParameters(
            command=cmd[0],
            args=cmd[1:],
            env={**os.environ, "WDV3_MANAGER_PORT": str(sock.getsockname()[1])},
        )
        thread.start()
        try:
            async with stdio_client(params) as io, ClientSession(*io) as session:
                await session.initialize()

                async def call(name, /, **args):
                    result = await session.call_tool(name, args)
                    assert not result.isError, result.content
                    return result.content[0]

                async def read(name, /, **args):
                    return json.loads((await call(name, **args)).text)

                assert (await read("datasets"))["count"] == 1
                assert (await read("horde_status"))["state"] == "idle"
                plan = await read("horde_size", image=1)
                assert plan["source_size"] == [90, 70] and (
                    plan["width"],
                    plan["height"],
                ) == (1152, 896)
                assert (
                    await session.call_tool("horde_submit", {"prompt": "private"})
                ).isError
                assert (await read("find_frames", root=1, tags="red"))["count"] == 1
                crop = await call("view_frame", image=1, bbox=[1, 2, 60, 55])
                with Image.open(BytesIO(base64.b64decode(crop.data))) as im:
                    assert im.size == (59, 53)
                bad = await session.call_tool(
                    "view_frame", {"image": 1, "bbox": [0, 0, 500, 500]}
                )
                assert bad.isError
                frame = await read("inspect_frame", image=1)
                url = f"http://127.0.0.1:{sock.getsockname()[1]}"
                with httpx.Client(
                    base_url=url, headers={"origin": url}, trust_env=False
                ) as api:
                    api.post(
                        "/api/methods",
                        json={
                            "name": "verify",
                            "stage": "tag",
                            "reason": "test",
                            "procedure": "check",
                        },
                    ).raise_for_status()
                    api.post("/api/methods/1/accept?expected=0").raise_for_status()
                    api.post(
                        "/api/library/cards",
                        json={"name": "red", "description": "colour"},
                    ).raise_for_status()
                    rule = api.post(
                        "/api/library/instructions",
                        json={"tags": ["red"], "task": "tag", "text": "old"},
                    ).json()
                    run = (await read("begin_review"))["run"]
                    api.post(
                        "/api/library/instructions", json=rule | {"text": "new"}
                    ).raise_for_status()
                    state = api.get("/api/impacts").json()
                    revision = state["changes"][0]
                    api.post(
                        "/api/impacts/" + str(revision["revision"]),
                        params={
                            "library": state["library"],
                            "expected": revision["digest"],
                        },
                        json={"mode": "semantic", "tags": ["red"]},
                    ).raise_for_status()
                    assert (await read("review_frames"))["count"] == 1
                    receipt = await read("tag_context", query="red", run=run)
                    assert receipt["instructions"][0]["text"] == "old"
                    assert receipt["definition"] == "colour"
                    entry = {
                        "event": "try1",
                        "task": "colour",
                        "kind": "review",
                        "question": "Background?",
                        "agent": "test",
                        "agent_version": "1",
                        "run": run,
                        "image": 1,
                        "version": 1,
                        "actions": ["view_frame"],
                        "used": [receipt["observation"]],
                    }
                    await read(
                        "log_attempt", **entry, outcome="no_answer", reason="unclear"
                    )
                    entry["event"] = "try2"
                    await read(
                        "log_attempt",
                        **entry,
                        outcome="success",
                        result="red",
                        evidence=["solid red crop"],
                    )
                    await read(
                        "assess_attempt",
                        attempt="try2",
                        event="vote",
                        role="self",
                        author="test",
                        verdict="confirmed",
                        reason="visual",
                    )
                    assert (
                        await read("research_log", task="colour", verdict="pending")
                    )["count"] == 2
                    assert api.get("/api/images?researched=true").json()["count"] == 1
                    for status in ("partial", "error", "limit"):
                        entry["event"] = status
                        await read(
                            "log_attempt", **entry, outcome=status, reason="test"
                        )
                    await read("log_attempt", **entry, outcome="limit", reason="test")
                    assert (await read("research_log", query="background"))[
                        "count"
                    ] == 5
                    for n, decision in enumerate(("confirmed", "rejected")):
                        api.post(
                            "/api/attempts/try2/feedback",
                            json={
                                "event": f"user-{n}",
                                "reason": "correction",
                                "verdict": decision,
                            },
                        ).raise_for_status()
                    attempt = (await read("research_log", event="try2"))["items"][0]
                    assert (
                        attempt["verdict"] == "rejected"
                        and len(attempt["feedback"]) == 3
                    )
                    assert attempt["used"] == [receipt["observation"]]
                    assert (await read("inspect_frame", image=1)) == frame
                    old = await read(
                        "propose_caption",
                        image=1,
                        parent=1,
                        stamp=1,
                        text="red",
                        reason="old",
                        run=run,
                        used=[receipt["observation"]],
                        models=["test@1"],
                        tools=["inspect@1"],
                    )
                    report = await read("provenance", image=1, version=old["draft"])
                    assert (
                        report
                        == api.get(
                            "/api/provenance/1", params={"version": old["draft"]}
                        ).json()
                    )
                    assert report["status"] == "different"
                    fresh = (await read("begin_review"))["run"]
                    new = await read("tag_context", query="red", run=fresh)
                    assert new["instructions"][0]["text"] == "new"
                    recheck = await read(
                        "propose_caption",
                        image=1,
                        parent=old["draft"],
                        stamp=1,
                        text="red",
                        reason="recheck",
                        run=fresh,
                        used=[new["observation"]],
                        models=["test@1"],
                        tools=["inspect@1"],
                    )
                    assert (
                        await read("provenance", image=1, version=recheck["draft"])
                    )["status"] == "current"
                    procedure = Path("docs/tag-discovery.md").read_text("utf8")
                    mid = (
                        api.post(
                            "/api/methods",
                            json={
                                "name": "search",
                                "stage": "tag_discovery",
                                "procedure": procedure,
                                "reason": "test",
                            },
                        )
                        .raise_for_status()
                        .json()
                    )
                    api.post(f"/api/methods/{mid}/accept?expected=0").raise_for_status()
                    pinned = await read("begin_review", stage="tag_discovery")
                    assert pinned["method"]["procedure"] == procedure.strip()
                    run = pinned["run"]
                    tag = {
                        "name": "red_background",
                        "is_deprecated": False,
                        "post_count": 123,
                    }
                    wiki = {"title": "red_background", "body": "A background in red."}
                    with patch(
                        "manager.danbooru.request",
                        side_effect=[[tag], [tag], wiki, [], [], [], []],
                    ):
                        names = await read(
                            "danbooru_search", run=run, mode="names", query="background"
                        )
                        saved = await read(
                            "remember_tag", run=run, name=names["items"][0]["name"]
                        )
                    assert (await read("tag_context", run=run, query=tag["name"]))[
                        "status"
                    ] == "no_match"
                    followup = await read("begin_review", stage="tag_discovery")
                    ctx = await read(
                        "tag_context", run=followup["run"], query=tag["name"]
                    )
                    assert ctx["definition"] == wiki["body"]
                    answer = await read(
                        "log_attempt",
                        event="discovery-test",
                        task="detail",
                        kind="search",
                        question="What background?",
                        subject="background",
                        image=1,
                        version=1,
                        run=followup["run"],
                        agent="fixture",
                        agent_version="1",
                        actions=["view_frame", "tag_context"],
                        used=[ctx["observation"]],
                        outcome="success",
                        result=tag["name"],
                        evidence=[saved["source"], "solid red"],
                    )
                    assert (
                        api.get(
                            "/api/attempts", params={"event": answer["attempt"]}
                        ).json()["items"][0]["verdict"]
                        == "pending"
                    )
                    api.post(
                        "/api/attempts/discovery-test/feedback",
                        json={
                            "event": "human-test",
                            "reason": "checked",
                            "verdict": "confirmed",
                        },
                    ).raise_for_status()
                    assert (await read("research_log", event=answer["attempt"]))[
                        "items"
                    ][0]["verdict"] == "confirmed"
                proposal = await read(
                    "propose_caption",
                    image=1,
                    parent=frame["version"],
                    stamp=frame["stamp"],
                    text="red background",
                    reason="solid red",
                )
                draft = await read("inspect_frame", image=1, version=proposal["draft"])
                assert draft["head"] == frame["version"]
                assert (
                    draft["tags"] == ["red background"]
                    and draft["reason"] == "solid red"
                )
                assert txt.read_text() == "red"
                areas = await read(
                    "propose_regions",
                    image=1,
                    parent=draft["version"],
                    stamp=draft["stamp"],
                    operations=[
                        {"name": "sample", "alias": "x", "bbox": [2, 3, 14, 15]}
                    ],
                    reason="detail",
                )
                key = areas["aliases"]["x"]
                assert "vit" in await read("region_profiles")
                assert (
                    await session.call_tool(
                        "tag_regions",
                        {
                            "image": 1,
                            "version": areas["draft"],
                            "stamp": 1,
                            "profile": "missing",
                            "items": [{"key": key}],
                        },
                    )
                ).isError
                overlay = await session.call_tool(
                    "region_coverage",
                    {
                        "image": 1,
                        "version": areas["draft"],
                        "region": key,
                        "padding": 50,
                    },
                )
                assert not overlay.isError and overlay.content[-1].type == "image", (
                    overlay.content
                )
                local = await read(
                    "propose_caption",
                    image=1,
                    parent=areas["draft"],
                    stamp=draft["stamp"],
                    region=key,
                    text="red",
                    reason="sample",
                )
                check = await read("inspect_frame", image=1, version=local["draft"])
                assert (
                    check["regions"][key]["tags"] == ["red"]
                    and check["head"] == frame["version"]
                )
                with httpx.Client(
                    base_url=url, headers={"origin": url}, trust_env=False
                ) as api:
                    stage = "tag_description_review"
                    method = {
                        "name": "Direct",
                        "stage": stage,
                        "procedure": Path("docs/tag-description-review.md").read_text(
                            "utf8"
                        ),
                        "reason": "trial",
                    }
                    mid = (
                        api.post("/api/methods", json=method).raise_for_status().json()
                    )
                    api.post(f"/api/methods/{mid}/accept?expected=0").raise_for_status()
                    run = (await read("begin_review", stage=stage))["run"]
                    next_id = (
                        api.post(
                            "/api/methods",
                            json=method | {"parent": mid, "procedure": "next"},
                        )
                        .raise_for_status()
                        .json()
                    )
                    api.post(
                        f"/api/methods/{next_id}/accept?expected={mid}"
                    ).raise_for_status()
                    data = await read(
                        "direct_input",
                        run=run,
                        image=1,
                        version=proposal["draft"],
                        scene="Solid red",
                    )
                    assert data["tags"] == ["red background"]
                    ref = {"run": run, "observation": data["observation"]}
                    definition = await read(
                        "direct_definition", **ref, tag="red_background"
                    )
                    assert definition["definition"] == wiki["body"]
                    invalid = await session.call_tool(
                        "direct_definition", ref | {"tag": "blue", "online": True}
                    )
                    assert invalid.isError
                    result = await read(
                        "direct_report",
                        **ref,
                        task="direct-demo",
                        model="test",
                        summary="checked",
                        coverage=["whole frame"],
                        findings=[
                            {
                                "subject": "background",
                                "comment": "flat fill",
                                "issue": "specificity",
                                "severity": "detail",
                                "confidence": "high",
                            }
                        ],
                        used=[definition["observation"]],
                    )
                    record = (await read("research_log", event=result["attempt"]))[
                        "items"
                    ][0]
                    assert (
                        record["method"] == mid
                        and record["version"] == proposal["draft"]
                    )
                    assert record["findings"][0]["comment"] == "flat fill"
                    from uuid import uuid4

                    folder = root / "db" / "horde"
                    folder.mkdir(exist_ok=True)
                    (folder / "key.path").write_text("unused")
                    (folder / "prompts.json").write_text('["background"]')
                    buf = BytesIO()
                    Image.new("RGB", (1152, 896), "red").save(buf, "PNG")
                    with patch.object(
                        app.state.horde,
                        "call",
                        side_effect=[
                            {"id": str(uuid4())},
                            {"faulted": False, "done": True},
                            {
                                "generations": [
                                    {
                                        "model": "test",
                                        "seed": "34172",
                                        "img": base64.b64encode(
                                            buf.getvalue()
                                        ).decode(),
                                    }
                                ]
                            },
                        ],
                    ) as remote:
                        job = await read(
                            "horde_submit",
                            prompt="background",
                            direct=result["attempt"],
                        )
                        assert "direct" not in remote.call_args_list[0].args[2]
                        app.state.horde.tick()
                    uid = job["id"]
                    assert (await read("horde_status", job=uid))["state"] == "ready"
                    generation_run = (await read("begin_review", stage=stage))["run"]
                    review = await read("generation_input", job=uid, run=generation_run)
                    assert review["changes"] == [
                        {
                            "operation": "replace",
                            "before": ["red background"],
                            "after": ["background"],
                        }
                    ]
                    args = {
                        "run": generation_run,
                        "observation": review["observation"],
                        "model": "test",
                        "task": "generation-demo",
                        "summary": "colour not specified",
                        "scene": "Both are red",
                        "preparation": "red dropped",
                        "checks": [],
                    }
                    assert (await session.call_tool("generation_report", args)).isError
                    args["checks"] = [
                        {"index": 0, "verdict": "met", "evidence": "solid background"}
                    ]
                    assert (
                        await session.call_tool(
                            "generation_report", args | {"run": run}
                        )
                    ).isError
                    pixels = dict(job=uid, run=generation_run, observation=review["observation"])
                    assert (await session.call_tool("generation_report", args)).isError
                    generated = await call("generation_image", **pixels, side="generated")
                    assert base64.b64decode(generated.data) == (folder / f"{uid}.png").read_bytes()
                    other = await read("generation_input", job=uid, run=generation_run)
                    assert other["observation"] != review["observation"]
                    await call("generation_image", job=uid, run=generation_run,
                               observation=other["observation"], side="original")
                    assert (await session.call_tool("generation_report", args)).isError
                    original = await call("generation_image", **pixels, side="original")
                    with Image.open(BytesIO(base64.b64decode(original.data))) as im:
                        assert im.size == (90, 70)
                    assert (await session.call_tool("generation_report", args | {"checks": []})).isError
                    saved = await read("generation_report", **args)
                    entry = (await read("research_log", event=saved["attempt"]))[
                        "items"
                    ][0]
                    assert (
                        entry["version"] == proposal["draft"]
                        and entry["checks"] == args["checks"]
                    )
                    assert (
                        entry["generation"]["job"]["direct"] == result["attempt"]
                        and entry["verdict"] == "pending"
                    )
                    assert (
                        await session.call_tool(
                            "compare_generations",
                            {
                                "run": generation_run,
                                "task": "invalid-pair",
                                "before": saved["attempt"],
                                "after": saved["attempt"],
                            },
                        )
                    ).isError
                    assert (await read("inspect_frame", image=1))["head"] == 1
                    tagging = (await read("begin_review", stage="tag"))["run"]
                    selection = await read(
                        "tag_selection",
                        run=tagging,
                        root=1,
                        instruction="extend red",
                        mode="extend",
                        path="image.png",
                    )
                    step = selection["next"]
                    assert step["image"] == 1 and not step["missing_txt"]
                    basis = await read("provenance", image=1, version=step["version"])
                    receipt = await read("tag_context", query="red", run=tagging)
                    args = {
                        "image": 1,
                        "run": tagging,
                        "parent": step["version"],
                        "stamp": step["stamp"],
                        "reason": "detail",
                        "used": [receipt["observation"]],
                        "inputs": basis["bindings"],
                    }
                    boxes = await read(
                        "propose_regions",
                        **args,
                        operations=[
                            {
                                "name": "sample",
                                "bbox": [1, 2, 20, 30],
                                "text": "red, solo",
                            }
                        ],
                    )
                    resumed = await read("tag_progress", run=tagging)
                    assert (
                        resumed["next"]["unreported"]
                        and resumed["next"]["version"] == boxes["draft"]
                    )
                    assert (
                        await session.call_tool(
                            "propose_caption", args | {"text": "stale"}
                        )
                    ).isError
                    args["parent"] = boxes["draft"]
                    args["inputs"] = (
                        await read("provenance", image=1, version=args["parent"])
                    )["bindings"]
                    final = await read(
                        "propose_caption", **args, text="red, red background"
                    )
                    tip = await read("inspect_frame", image=1, version=final["draft"])
                    assert (
                        not tip["stale"]
                        and tip["head"] == 1
                        and tip["tags"] == ["red", "red background"]
                    )
                    assert (
                        tip["versions"][0]["parent"] == boxes["draft"]
                        and txt.read_text() == "red"
                    )
                    facts = (await read("provenance", image=1, version=tip["version"]))[
                        "facts"
                    ]
                    assert any(
                        f.get("run") == tagging
                        and f["inputs"]
                        and any(o["used"] for o in f["observations"])
                        for f in facts
                    )
                    done = await read(
                        "tag_checkpoint",
                        run=tagging,
                        image=1,
                        version=tip["version"],
                        status="draft",
                        summary="preserved original",
                    )
                    assert done["completed"] == 1 and done["next"] is None
                server.should_exit = True
                thread.join(8)
                unavailable = await session.call_tool("datasets", {})
                assert (
                    unavailable.isError
                    and "start_manager.bat" in unavailable.content[0].text
                )
        finally:
            server.should_exit = True
            thread.join(8)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as work:
        asyncio.run(check(Path(work)))
    print("WDV3 MCP: OK")
