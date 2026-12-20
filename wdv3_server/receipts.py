"""Lightweight verifier for prepare only. Does not import Pillow or the server."""
import hmac
import hashlib
import json
import re
import sqlite3
from dataclasses import asdict, dataclass

from .contract import Plan, digest, is_hex, require
from .manifest import FORMATS, Original, check_manifest

SCHEMA = "pod-prepare-identity-v1"


@dataclass(frozen=True)
class Environment:
    """Public transport pin plus independently inventoried host and storage facts."""
    ssh_user: str
    host_pin: str
    api_port: int
    boot_id: str
    volume_id: str

    def __post_init__(self):
        require(bool(re.fullmatch(r"[a-zA-Z0-9._-]+", self.ssh_user)))
        require(bool(re.fullmatch(r"\S+ ssh-ed25519 [A-Za-z0-9+/]+=*", self.host_pin)))
        require(type(self.api_port) is int and 1 <= self.api_port <= 65535)
        require(is_hex(self.boot_id) and is_hex(self.volume_id, 64))

    @property
    def node(self):
        return hashlib.sha256(f"{self.ssh_user}@{self.host_pin}:{self.api_port}".encode("ascii")).hexdigest()

    @property
    def commitment(self):
        return digest(asdict(self))

    def separate_from(self, other):
        host, _, key = self.host_pin.split()
        other_host, _, other_key = other.host_pin.split()
        return (host.casefold() != other_host.casefold() and key.rstrip("=") != other_key.rstrip("=")
                and self.boot_id != other.boot_id and self.volume_id != other.volume_id)


@dataclass(frozen=True)
class Challenge:
    nonce: str
    node_sha256: str
    code_sha256: str
    versions_sha256: str
    isolation_sha256: str
    environment_sha256: str

    def __post_init__(self):
        require(is_hex(self.nonce))
        require(all(is_hex(x, 64) for x in (self.node_sha256, self.code_sha256, self.versions_sha256,
                                           self.isolation_sha256, self.environment_sha256)))

    @property
    def commitment(self):
        return digest({"schema": SCHEMA, **asdict(self)})


@dataclass(frozen=True)
class Preparation:
    plan: Plan
    entries: tuple[Original, ...]
    challenge: Challenge

    def __post_init__(self):
        require(self.plan.role == "prepare" and self.plan.versions_sha256 == self.challenge.commitment)
        # Bound control-plane receipts independently of range width.
        require(len(self.entries) <= 128)
        check_manifest(self.plan, self.entries)

    def header(self):
        return dict(schema=SCHEMA, plan_sha256=self.plan.sha256, **asdict(self.challenge))


def mac(key: bytes, payload: dict) -> str:
    require(type(key) is bytes and len(key) == 32)
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hmac.digest(key, b"wdv3-prepare-v1\0" + raw, "sha256").hex()


def verify(spec: Preparation, receipt: dict, key: bytes) -> dict:
    """Reconstruct the only permitted public fields; pure check, no nonce consumption."""
    header = spec.header()
    require(type(receipt) is dict and set(receipt) == {*header, "frames", "mac"})
    require(all(receipt[k] == value for k, value in header.items()))
    require(is_hex(receipt["mac"], 64))
    frames = receipt["frames"]
    require(type(frames) is list and len(frames) == len(spec.entries))
    checked = []
    for frame, entry in zip(frames, spec.entries):
        require(type(frame) is dict and is_hex(frame.get("pixel_sha256"), 64))
        width, height = frame.get("width"), frame.get("height")
        require(type(width) is int and type(height) is int and type(frame.get("size")) is int)
        require((width, height) in ((entry.width, entry.height), (entry.height, entry.width)))
        expected = dict(ref=entry.ref, image_sha256=entry.image_sha256, pixel_sha256=frame["pixel_sha256"],
                        size=entry.size, width=width, height=height, format=FORMATS[entry.ext], status="verified")
        require(frame == expected)
        checked.append(expected)
    payload = dict(header, frames=checked)
    require(hmac.compare_digest(receipt["mac"], mac(key, payload)))
    return dict(payload, mac=receipt["mac"])


def consume(db: sqlite3.Connection, spec: Preparation, receipt: dict, key: bytes) -> list[dict]:
    """Call inside the operator's transaction with storage of the accepted facts."""
    checked = verify(spec, receipt, key)
    require(db.in_transaction)
    db.execute("""CREATE TABLE IF NOT EXISTS pod_prepare_consumed (
        nonce TEXT PRIMARY KEY, plan_sha256 TEXT NOT NULL UNIQUE, receipt_sha256 TEXT NOT NULL)""")
    try:
        db.execute("INSERT INTO pod_prepare_consumed VALUES (?,?,?)",
                   (spec.challenge.nonce, spec.plan.sha256, digest(checked)))
    except sqlite3.IntegrityError:
        raise ValueError("prepare receipt already consumed") from None
    return checked["frames"]
