"""Stdlib-only validation for the explicit frame/staged_cpu schedule setting.

Manager imports this module without pulling torch, PIL, numpy, or ComfyUI.
"""

from __future__ import annotations

import math

SCHEDULES = ("frame", "staged_cpu")
DEFAULT_LIMITS = {
    "reserve_mib": 768,
    "tree_limit_mib": 4608,
    "poll_seconds": 0.25,
}


def normalize_schedule(schedule="frame", low_memory_mode=True):
    if not isinstance(schedule, str) or schedule not in SCHEDULES:
        raise ValueError(f"schedule must be one of {', '.join(SCHEDULES)}")
    if type(low_memory_mode) is not bool:
        raise ValueError("low_memory_mode must be boolean")
    if schedule == "staged_cpu" and low_memory_mode is not True:
        raise ValueError("schedule=staged_cpu requires low_memory_mode=true")
    return schedule


def normalize_limits(reserve_mib=768, tree_limit_mib=4608, poll_seconds=0.25):
    if type(reserve_mib) is not int or reserve_mib < 0:
        raise ValueError("reserve_mib must be a non-negative integer")
    if type(tree_limit_mib) is not int or tree_limit_mib <= 0:
        raise ValueError("tree_limit_mib must be a positive integer")
    if (isinstance(poll_seconds, bool) or not isinstance(poll_seconds, (int, float))
            or not math.isfinite(poll_seconds) or poll_seconds <= 0):
        raise ValueError("poll_seconds must be a positive finite number")
    return {
        "reserve_mib": reserve_mib,
        "tree_limit_mib": tree_limit_mib,
        "poll_seconds": float(poll_seconds),
    }


def schedule_settings(options=None, *, request=None):
    """Read schedule, low_memory_mode and limits from options/request.

    Both may be supplied; if both specify the same key they must agree.
    Unknown schedule values fail before any model or file work.
    """
    options = dict(options or {})
    request = dict(request or {})

    def read(name, default):
        in_options = name in options
        in_request = name in request
        if in_options and in_request and options[name] != request[name]:
            raise ValueError(f"Conflicting {name} between request and options")
        if in_options:
            return options[name]
        if in_request:
            return request[name]
        return default

    schedule = normalize_schedule(
        read("schedule", "frame"),
        read("low_memory_mode", True),
    )
    limits = normalize_limits(
        read("reserve_mib", DEFAULT_LIMITS["reserve_mib"]),
        read("tree_limit_mib", DEFAULT_LIMITS["tree_limit_mib"]),
        read("poll_seconds", DEFAULT_LIMITS["poll_seconds"]),
    )
    return {"schedule": schedule, "low_memory_mode": read("low_memory_mode", True),
            "limits": limits}
