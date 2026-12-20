"""Provider-free microbenchmarks and disposable synthetic config."""
import json
import secrets
import sys
from dataclasses import asdict
from timeit import timeit

from .contract import PARTITIONS, PROTOCOL, Plan, accept_result, digest
from .simulation import accept, execute


def fixture(role="search", count=2):
    session = secrets.token_hex(16)
    split = digest("synthetic split") if role in ("search", "evaluate") else None
    plans = tuple(Plan(PROTOCOL, session, 1, role, PARTITIONS[role], split,
                       tuple(digest((i, j)) for j in range(16)), (8, 16),
                       digest("profile"), digest("limits"), digest("versions"), digest("vocabulary"))
                  for i in range(count))
    grants = dict(protocol=PROTOCOL, session_id=session, generation=1, role=role,
                  plans=[p.sha256 for p in plans])
    return plans, grants


def main(mode):
    plans, grants = fixture()
    if mode == "fixture":
        print(json.dumps(dict(plans=list(map(asdict, plans)), grants=grants)))
        return
    plan = plans[0]

    def run():
        return execute(plan, lambda n: None, lambda: False)

    job = secrets.token_hex(16)
    envelope = dict(job_id=job, plan_sha256=plan.sha256, result=run())
    target = {"executor": run, "acceptance": lambda: accept_result(plan, job, envelope, accept)}[mode]
    print(json.dumps(dict(mode=mode, iterations=1000, seconds=timeit(target, number=1000))))


if __name__ == "__main__":
    main(sys.argv[1])
