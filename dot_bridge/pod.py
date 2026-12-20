"""Fixed local endpoint, dedicated optimizer grant; no pod credentials."""

import http.client
import json
import os
import re
from contextlib import closing


def pod_request(ref: str, action: str) -> dict:
    if not re.fullmatch("[a-f0-9]{32}", ref) or action not in ("submit", "status", "result", "cancel"):
        raise ValueError("Invalid job request")
    try:
        port = int(os.getenv("WDV3_MANAGER_PORT", "8765"))
        with closing(http.client.HTTPConnection("127.0.0.1", port, timeout=25)) as client:
            headers = {"Authorization": "Bearer " + os.environ["DOT_POD_GRANT_TOKEN"],
                       "Origin": f"http://127.0.0.1:{port}", "Content-Type": "application/json"}
            client.request("POST", f"/api/optimizer/pod/{action}/{ref}", b"{}", headers)
            with client.getresponse() as response:
                if response.status == 200:
                    return json.loads(response.read(1024))
    except Exception:
        pass
    raise ValueError("Job unavailable")
