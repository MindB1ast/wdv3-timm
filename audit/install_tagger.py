# /// script
# requires-python = ">=3.12"
# dependencies = ["httpx==0.29.0"]
# ///
"""Install the first tag procedure into an unassigned local Manager."""

import os
from pathlib import Path

import httpx


def install(client):
    methods = client.get("methods").raise_for_status().json()
    if current := methods["accepted"].get("tag"):
        return current
    procedure = (
        (Path(__file__).resolve().parents[1] / "docs/primary-tagging.md")
        .read_text(encoding="utf8")
        .strip()
    )
    mid = next(
        (
            v["id"]
            for v in methods["versions"]
            if v["stage"] == "tag" and v["procedure"] == procedure and not v["parent"]
        ),
        None,
    )
    if mid is None:
        mid = (
            client.post(
                "methods",
                json={
                    "stage": "tag",
                    "name": "WDV3 Tagger",
                    "procedure": procedure,
                    "reason": "Начальная методика основного агента",
                },
            )
            .raise_for_status()
            .json()
        )
    return (
        client.post(f"methods/{mid}/accept?expected=0").raise_for_status().json()["tag"]
    )


if __name__ == "__main__":
    origin = f"http://127.0.0.1:{int(os.getenv('WDV3_MANAGER_PORT', '8765'))}"
    try:
        with httpx.Client(
            base_url=origin + "/api/", headers={"origin": origin}, trust_env=False
        ) as c:
            print("WDV3 tag:", install(c))
    except (httpx.HTTPError, OSError, ValueError, KeyError) as exc:
        raise SystemExit(
            f"Проверьте start_manager.bat, порт {origin} и версию проекта: {exc}"
        ) from exc
