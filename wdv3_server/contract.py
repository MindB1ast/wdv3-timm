"""Shared, dependency-free pod-compute-v1 contract."""
import hashlib
import json
import re
from dataclasses import asdict, dataclass
from typing import Callable, Protocol

PROTOCOL = "pod-compute-v1"
PARTITIONS = {"prepare": "unassigned", "tag": "ordinary", "search": "search", "evaluate": "closed"}
STATES = frozenset(("queued", "running", "cancel_requested", "cancelled", "completed", "failed", "unknown"))


def require(condition):
    if not condition:
        raise ValueError("invalid pod contract")


def is_hex(value, size=32):
    return type(value) is str and len(value) == size and bool(re.fullmatch("[a-f0-9]+", value))


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def validate_request(data):
    require(type(data) is dict and set(data) == {"session_id", "generation", "journal_id", "role", "plan_sha256"})
    require(is_hex(data["session_id"]) and is_hex(data["journal_id"]))
    require(type(data["generation"]) is int and data["generation"] > 0)
    require(type(data["role"]) is str and data["role"] in PARTITIONS and is_hex(data["plan_sha256"], 64))


@dataclass(frozen=True)
class Plan:
    protocol: str
    session_id: str
    generation: int
    role: str
    partition: str
    split_sha256: str | None
    inputs: tuple[str, ...]  # ordered commitments to opaque manifest entries
    ends: tuple[int, ...]  # exclusive range ends
    profiles_sha256: str
    limits_sha256: str
    versions_sha256: str
    vocabulary_sha256: str

    def __post_init__(self):
        require(self.protocol == PROTOCOL and is_hex(self.session_id))
        require(type(self.generation) is int and self.generation > 0)
        require(type(self.role) is str and self.role in PARTITIONS and self.partition == PARTITIONS[self.role])
        if self.role in ("search", "evaluate"):
            require(is_hex(self.split_sha256, 64))
        else:
            require(self.split_sha256 is None)
        for value in (self.profiles_sha256, self.limits_sha256, self.versions_sha256, self.vocabulary_sha256):
            require(is_hex(value, 64))
        require(type(self.inputs) is tuple and 1 <= len(self.inputs) <= 10000)
        require(all(is_hex(x, 64) for x in self.inputs) and len(set(self.inputs)) == len(self.inputs))
        require(type(self.ends) is tuple)
        start = 0
        for end in self.ends:
            require(type(end) is int and 1 <= end - start <= 16)
            start = end
        require(start == len(self.inputs))

    @property
    def sha256(self):
        return digest(asdict(self))

    def request(self, journal_id):
        data = dict(session_id=self.session_id, generation=self.generation, journal_id=journal_id,
                    role=self.role, plan_sha256=self.sha256)
        validate_request(data)
        return data


def authorize(plans: tuple[Plan, ...], grants: dict) -> dict[str, Plan]:
    """Grants are independently supplied by the operator, never by POST."""
    require(bool(plans) and type(grants) is dict)
    first = plans[0]
    require(set(grants) == {"protocol", "session_id", "generation", "role", "plans"})
    require(type(grants["generation"]) is int and grants == dict(
        protocol=PROTOCOL, session_id=first.session_id, generation=first.generation,
        role=first.role, plans=[p.sha256 for p in plans]))
    seen = set()
    for plan in plans:
        require((plan.session_id, plan.generation, plan.role, plan.split_sha256) ==
                (first.session_id, first.generation, first.role, first.split_sha256))
        require(seen.isdisjoint(plan.inputs))
        seen.update(plan.inputs)
    return {p.sha256: p for p in plans}


class Cancelled(Exception):
    """Executor confirms that work has stopped at a safe boundary."""


class Executor(Protocol):
    def __call__(self, plan: Plan, progress: Callable[[int], None],
                 cancelled: Callable[[], bool]) -> dict: ...


class Acceptance(Protocol):
    def __call__(self, plan: Plan, result: dict) -> dict:
        """Validate and project onto an explicit public schema, or raise."""
        ...


def accept_result(plan: Plan, job_id: str, envelope: dict, acceptance: Acceptance) -> dict:
    require(type(envelope) is dict and set(envelope) == {"job_id", "plan_sha256", "result"})
    require(is_hex(job_id) and envelope["job_id"] == job_id and envelope["plan_sha256"] == plan.sha256)
    require(type(envelope["result"]) is dict)
    return acceptance(plan, envelope["result"])
