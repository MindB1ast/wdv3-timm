"""Synthetic metadata only. Never produces actual inference or identity receipts."""
import time

from .contract import Cancelled, Plan, require


def execute(plan: Plan, progress, cancelled, *, delay=0.0):
    for i in range(len(plan.inputs)):
        if delay:
            time.sleep(delay)
        if cancelled():
            raise Cancelled
        progress(i + 1)
    return {"simulated": True, "count": len(plan.inputs)}


def accept(plan: Plan, result: dict):
    require(result == {"simulated": True, "count": len(plan.inputs)})
    require(result["simulated"] is True and type(result["count"]) is int)
    return {"simulated": True, "count": len(plan.inputs)}
