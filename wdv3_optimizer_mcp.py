# /// script
# requires-python = ">=3.12"
# dependencies = ["mcp==1.30.0", "httpx==0.29.0"]
# ///
"""Scoped stdio adapter for the Manager optimizer API."""

import os
import re
from typing import Literal

import httpx
from mcp.server.fastmcp import FastMCP, Image

_READ_ONLY = {"optimizer_catalog", "optimizer_policy", "optimizer_runs", "optimizer_method",
              "optimizer_frames", "optimizer_preview", "optimizer_memory", "optimizer_report"}


class OptimizerMCP(FastMCP):
    async def list_tools(self):
        tools = await super().list_tools()
        if os.getenv("WDV3_OPTIMIZER_READ_ONLY") == "1":
            tools = [tool for tool in tools if tool.name in _READ_ONLY]
        for tool in tools:
            tool.inputSchema = dict(tool.inputSchema, additionalProperties=False)
        return tools

    async def call_tool(self, name, arguments):
        tool = next((entry for entry in await self.list_tools() if entry.name == name), None)
        if tool is None or arguments.keys() - tool.inputSchema.get("properties", {}).keys():
            raise ValueError("Unsupported optimizer tool or parameters")
        return await super().call_tool(name, arguments)


server = OptimizerMCP("WDV3 Optimizer", instructions=(
    "Use optimizer_policy for the server-approved search scope and limits. "
    "Only submit structured allowed changes. The optimizer credential cannot read "
    "closed frames, edit references, install models, or accept a profile."
))


def _request(path, *, query=None, body=None, image=False):
    origin = f"http://127.0.0.1:{int(os.getenv('WDV3_MANAGER_PORT', '8765'))}"
    token = os.environ.get("WDV3_OPTIMIZER_TOKEN")
    if not token:
        raise ValueError("WDV3_OPTIMIZER_TOKEN is unavailable")
    with httpx.Client(base_url=origin + "/api/optimizer/", trust_env=False, timeout=30,
                      headers={"Origin": origin, "Authorization": "Bearer " + token}) as client:
        response = client.request("GET" if body is None else "POST", path, params=query, json=body)
    if not response.is_success:
        raise ValueError(f"Optimizer refused the request ({response.status_code})")
    if image:
        if response.headers.get("content-type") != "image/png":
            raise ValueError("Optimizer returned an unexpected preview format")
        return Image(data=response.content, format="png")
    return response.json()


def _handle(value: str):
    if not re.fullmatch(r"[a-f0-9]{32}", value):
        raise ValueError("Invalid optimizer handle")
    return value


@server.tool()
def optimizer_pod(ref: str, action: Literal["submit", "status", "cancel", "result"]) -> dict:
    """Submit or inspect one operator-approved search plan by its opaque Manager reference."""
    if os.getenv("WDV3_OPTIMIZER_READ_ONLY") == "1":
        raise ValueError("This MCP connection is read-only")
    return _request(f"pod/{action}/{_handle(ref)}", body={})


@server.tool()
def optimizer_catalog(goal: str) -> dict:
    """Search the local read-only example and model catalog by goal."""
    return _request("catalog", query={"goal": goal})


@server.tool()
def optimizer_policy() -> dict:
    """Read the fixed search policy, allowed operations, budget and search size."""
    return _request("plan")


@server.tool()
def optimizer_runs(create: bool = False) -> dict:
    """List this grant's runs, or create its run using the server-selected policy."""
    if create and os.getenv("WDV3_OPTIMIZER_READ_ONLY") == "1":
        raise ValueError("This MCP connection is read-only")
    return _request("runs", body={} if create else None)


@server.tool()
def optimizer_method(run: str) -> dict:
    """Read the specific Manager method version pinned to this authorized run."""
    return _request(f"runs/{_handle(run)}/method")


@server.tool()
def optimizer_frames(run: str, limit: int = 48, after: str | None = None) -> dict:
    """Page through the authorized search frames using opaque handles."""
    query = {"limit": limit} if after is None else {"limit": limit, "after": after}
    return _request(f"runs/{_handle(run)}/frames", query=query)


@server.tool()
def optimizer_preview(run: str, frame_ref: str) -> Image:
    """View one authorized search frame. Closed frames and version overrides are unavailable."""
    return _request(f"runs/{_handle(run)}/frames/{_handle(frame_ref)}/preview", image=True)


@server.tool()
def optimizer_plan(run: str, candidates: list[list[dict]], check_cache: bool = False) -> dict:
    """Validate and preview the ordered candidate variants without running a model."""
    return _request(f"runs/{_handle(run)}/plan", body={"candidates": candidates, "check_cache": check_cache})


@server.tool()
def optimizer_series(run: str, action: Literal["enqueue", "advance", "stop", "resume", "reconcile"],
                     candidates: list[list[dict]] | None = None) -> dict:
    """Manage a finite series. Only enqueue accepts candidate changes."""
    if (action == "enqueue") != (candidates is not None):
        raise ValueError("Supply candidates only when enqueuing a series")
    return _request(f"runs/{_handle(run)}/series/{action}",
                    body={} if candidates is None else {"candidates": candidates})


@server.tool()
def optimizer_memory(run: str, frame_ref: str | None = None, limit: int = 20,
                     tag: str | None = None, detector: str | None = None,
                     source: Literal["full", "yolo", "sam", "mixed", "unknown"] | None = None,
                     outcome: Literal["improved", "regressed", "inconclusive", "failed"] | None = None) -> dict:
    """Find attributable search trials and counterexamples in the authorized memory."""
    filters = dict(frame_ref=frame_ref, limit=limit, tag=tag, detector=detector, source=source, outcome=outcome)
    return _request(f"runs/{_handle(run)}/memory",
                    body={key: value for key, value in filters.items() if value is not None})


@server.tool()
def optimizer_compare(run: str, baseline: int, candidate: int) -> dict:
    """Record a comparison of two positions using the server's saved search receipts."""
    return _request(f"runs/{_handle(run)}/memory/compare",
                    body={"baseline": baseline, "candidate": candidate})


@server.tool()
def optimizer_report(run: str) -> dict:
    """Read queue progress, costs and the public evaluation state."""
    return _request(f"runs/{_handle(run)}/report")


if __name__ == "__main__":
    server.run()
