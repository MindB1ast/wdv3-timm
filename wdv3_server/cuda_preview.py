"""Private operator handoff for a single final search slot, never a wire field."""
from dataclasses import dataclass, field
from hashlib import sha256
import json
from threading import Event, Lock

from . import report_preview as wire
from .contract import is_hex, require


def _selection(header):
    """Reconstruct only the two canonical, domain-separated wire headers."""
    require(type(header) is dict)
    data = header.copy()
    require(data.pop("part", None) == "search" and data.pop("encoding", None) == "rgb-zlib-v2")
    cls = wire.Selection
    if "scope" in data:
        require(data.pop("scope") == "pod-report-before-replay-v1")
        cls = wire.BeforeReplay
    rows = data.pop("frames", None)
    require(type(rows) is list and 0 < len(rows) <= wire.MAX_COUNT)
    frames = []
    for row in rows:
        require(type(row) is dict and type(row.get("regions")) is list
                and len(row["regions"]) <= wire.MAX_REGIONS)
        regions = []
        for region in row["regions"]:
            require(type(region) is dict and type(region.get("bbox")) is list)
            regions.append(wire.Region(**dict(region, bbox=tuple(region["bbox"]))))
        frames.append(wire.Frame(**dict(row, regions=tuple(regions))))
    selection = cls(**data, frames=tuple(frames))
    require(json.loads(selection.header()) == header)
    return selection


@dataclass(frozen=True, kw_only=True, repr=False)
class PreviewBinding:
    """Provision independently of the slot JSON. Hash the ASCII job bearer as sent."""

    selection: wire.Selection | wire.BeforeReplay
    plan_sha256: str
    journal_id: str
    node: str
    environment: str
    token_sha256: str
    preview_token: str
    key: bytes
    maximum: int = wire.MAX_PACKAGE
    timeout_s: int = 10
    close_reserve_s: int = 5
    _revoked: Event = field(default_factory=Event, init=False)
    _claimed: Lock = field(default_factory=Lock, init=False)

    def __post_init__(self):
        require(type(self.selection) in (wire.Selection, wire.BeforeReplay)
                and self.selection.plan_sha256 == self.plan_sha256
                and is_hex(self.journal_id)
                and all(wire.is_pin(value) for value in (
                    self.node, self.environment, self.token_sha256, self.preview_token)))
        header = self.selection.header()
        count = len(self.selection.frames)
        ceiling = len(header) + 32 + 4 * count + min(wire.MAX_TOTAL, count * wire.MAX_JPEG)
        require(type(self.maximum) is int and ceiling <= self.maximum <= wire.MAX_PACKAGE
                and type(self.timeout_s) is int and 1 <= self.timeout_s <= 30
                and type(self.close_reserve_s) is int and self.close_reserve_s >= 5)
        wire.authenticator(self.key)
        require(self.key != bytes(32) and self.key.hex() != self.preview_token
                and self.token_sha256 not in (self.preview_token, self.key.hex()))
        require(len({self.key.hex(), self.preview_token, sha256(self.key).hexdigest(),
                     sha256(self.preview_token.encode("ascii")).hexdigest(),
                     sha256(header).hexdigest()}) == 5)

    def private_record(self):
        """Only for root provisioning, never for a launch manifest or request."""
        return dict(header=json.loads(self.selection.header()), journal_id=self.journal_id,
                    node=self.node, environment=self.environment, token_sha256=self.token_sha256,
                    preview_token=self.preview_token, key=self.key.hex(), maximum=self.maximum,
                    timeout_s=self.timeout_s, close_reserve_s=self.close_reserve_s)

    @classmethod
    def from_record(cls, record):
        require(type(record) is dict and set(record) == {
            "header", "journal_id", "node", "environment", "token_sha256", "preview_token",
            "key", "maximum", "timeout_s", "close_reserve_s"} and wire.is_pin(record["key"]))
        fields = record.copy()
        try:
            selection = _selection(fields.pop("header"))
        except (TypeError, KeyError):
            raise ValueError("invalid preview header") from None
        fields["key"] = bytes.fromhex(fields["key"])
        return cls(selection=selection, plan_sha256=selection.plan_sha256, **fields)

    def revoke(self):
        self._revoked.set()

    def _check(self, plan, journal_id, token, node, environment):
        require(not self._revoked.is_set() and plan.role == plan.partition == "search"
                and plan.sha256 == self.plan_sha256
                and plan.split_sha256 == self.selection.sealed_manifest_sha256
                and journal_id == self.journal_id and node == self.node
                and environment == self.environment
                and sha256(token.encode("ascii")).hexdigest() == self.token_sha256)

    def bind_final(self, plans, slots, limits, control_key):
        self._check(plans[-1], slots[-1]["journal_id"], slots[-1]["token"],
                    limits["node"], limits["environment"])
        seen = {self.preview_token, self.key.hex(), sha256(self.key).hexdigest(),
                sha256(self.preview_token.encode("ascii")).hexdigest(), sha256(self.selection.header()).hexdigest()}
        for secret in (control_key, *(slot["token"] for slot in slots)):
            raw = secret.encode("ascii")
            forms = {secret.lower(), raw.hex(), sha256(raw).hexdigest()}
            if is_hex(secret.lower(), 64):
                forms.add(sha256(bytes.fromhex(secret)).hexdigest())
            require(forms.isdisjoint(seen))
            seen.update(forms)
        return _FinalPreview(self)


@dataclass(frozen=True, repr=False)
class _FinalPreview:
    approval: PreviewBinding

    def claim(self, spec, journal_id, token, environment):
        approval = self.approval
        approval._check(spec.plan, journal_id, token, environment.node, environment.commitment)
        # A failed factory or a second lifecycle must not reissue the approval.
        require(approval._claimed.acquire(blocking=False))
        return dict(selection=approval.selection, preview_token=approval.preview_token,
                    key=approval.key, revoked=approval._revoked, timeout=approval.timeout_s)
