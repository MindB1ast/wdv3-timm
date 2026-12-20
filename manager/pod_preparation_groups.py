"""Operator-only inventory, grouping and cohort exclusions. No raster dependencies."""
from dataclasses import asdict, dataclass

from wdv3_server.contract import is_hex
from wdv3_server.manifest import Original

from . import optimizer_data as data
from .optimizer_contract import digest, validate_snapshot


def check(ok):
    if not ok:
        raise data.SplitError("Не подтверждён состав удалённой подготовки")


@dataclass(frozen=True)
class Post:
    id: int
    parent_id: int | None
    md5: str | None


@dataclass(frozen=True)
class Prior:
    md5: str
    image_sha256: str
    pixel_sha256: str
    post_id: int | None = None
    staged_sha256: str | None = None


@dataclass(frozen=True)
class Candidate:
    post_id: int
    original: Original
    label_sha256: str


@dataclass(frozen=True)
class Inventory:
    posts: tuple[Post, ...]  # includes excluded parents and prior links
    prior: tuple[Prior, ...]
    candidates: tuple[Candidate, ...]
    vocabulary_sha256: str
    inventory_receipt_sha256: str

    @property
    def commitment(self):
        return digest(asdict(self))

    def validate(self, db):
        check(is_hex(self.vocabulary_sha256, 64) and is_hex(self.inventory_receipt_sha256, 64))
        check(self.inventory_receipt_sha256 == digest(inventory_receipt(
            self.posts, self.prior, self.candidates, self.vocabulary_sha256)))
        check(all(type(xs) is tuple and xs for xs in (self.posts, self.prior, self.candidates)))
        posts = {p.id: p for p in self.posts}
        check(len(posts) == len(self.posts))
        reached = set()
        for p in self.posts:
            check(type(p.id) is int and p.id > 0 and (p.md5 is None or is_hex(p.md5)))
            check(p.parent_id is None or (type(p.parent_id) is int and p.parent_id in posts))
            chain = set()
            node = p.id
            while node is not None and node not in reached:
                check(node in posts and node not in chain)
                chain.add(node)
                node = posts[node].parent_id
            reached.update(chain)
        data._registry(db)
        known = dict(db.execute("SELECT image,pixel FROM optimizer_verified_pixels"))
        historical = set()
        local = set()
        staged = set()
        for row in self.prior:
            check(is_hex(row.md5) and is_hex(row.image_sha256, 64) and is_hex(row.pixel_sha256, 64))
            if row.post_id is not None:
                check(type(row.post_id) is int and row.post_id in posts and posts[row.post_id].md5 == row.md5)
                historical.add(row.post_id)
            else:
                local.add(row.md5)
            if row.staged_sha256 is not None:
                check(row.post_id is not None and row.staged_sha256 in data.REVEALED_PILOT_IMAGE_SHA256)
                check(known[row.staged_sha256] == row.pixel_sha256)
                staged.add(row.staged_sha256)
        check(staged == data.REVEALED_PILOT_IMAGE_SHA256)
        check(len(historical) == 12 and len(local) == 2 and len(self.prior) == 14)
        check(len({row.image_sha256 for row in self.prior}) == len(self.prior))
        check(len({c.post_id for c in self.candidates}) == len(self.candidates))
        check(len({c.original.ref for c in self.candidates}) == len(self.candidates))
        for c in self.candidates:
            check(type(c.post_id) is int and c.post_id in posts and c.post_id not in historical)
            check(type(c.original) is Original and is_hex(c.label_sha256, 64))
            check(is_hex(posts[c.post_id].md5))
            check(c.original.cdn_md5 in (None, posts[c.post_id].md5))
            check(c.original.image_sha256 not in data.REVEALED_PILOT_IMAGE_SHA256)
            check(all(c.original.image_sha256 != p.image_sha256 and posts[c.post_id].md5 != p.md5
                      for p in self.prior))
        self.components({})

    def components(self, facts):
        """Same minimum-ID components as cohort_originals.groups; zero denotes history."""
        parent = {}
        aliases = {}

        def root(i):
            while parent.setdefault(i, i) != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        def join(i, j):
            a, b = root(i), root(j)
            parent[max(a, b)] = min(a, b)

        def link(i, field, value):
            if value is not None:
                join(i, aliases.setdefault((field, value), i))

        for p in self.posts:
            if p.parent_id is not None:
                join(p.id, p.parent_id)
            link(p.id, "md5", p.md5)
        for row in self.prior:
            if row.post_id is not None:
                join(0, row.post_id)
            link(0, "md5", row.md5)
            link(0, "image", row.image_sha256)
            link(0, "pixel", row.pixel_sha256)
        for c in self.candidates:
            link(c.post_id, "image", c.original.image_sha256)
            if facts:
                link(c.post_id, "pixel", facts[c.original.ref]["pixel_sha256"])
        incomplete = {root(p.id) for p in self.posts if p.md5 is None}
        check(0 not in incomplete and all(root(c.post_id) not in incomplete for c in self.candidates))
        return {p.id: root(p.id) for p in self.posts}

    def snapshot(self, facts):
        check(set(facts) == {c.original.ref for c in self.candidates})
        groups = self.components(facts)
        labels = {}
        identities = {}
        for c in self.candidates:
            frame = facts[c.original.ref]
            pixel = frame["pixel_sha256"]
            identity = (pixel, frame["width"], frame["height"])
            check(identities.setdefault(c.original.image_sha256, identity) == identity)
            labels.setdefault(pixel, set()).add(c.label_sha256)
        seen = set()
        frames = []
        reasons = {}
        for c in sorted(self.candidates, key=lambda x: x.post_id):
            item = facts[c.original.ref]
            pixel = item["pixel_sha256"]
            group = groups[c.post_id]
            if not group:
                reason = "prior_group"
            elif len(labels[pixel]) != 1:
                reason = "label_conflict"
            elif pixel in seen:
                reason = "duplicate"
            else:
                reason = "verified"
                frames.append(dict(id=f"{c.post_id}.{c.original.ext}", group=str(group),
                                   width=item["width"], height=item["height"], image_sha256=item["image_sha256"],
                                   pixel_sha256=pixel, label_status="unverified", label_sha256=c.label_sha256))
            seen.add(pixel)
            reasons[str(c.post_id)] = reason
        return validate_snapshot(dict(schema_version=1, vocabulary_sha256=self.vocabulary_sha256,
                                      frames=frames)), reasons


def inventory_receipt(posts, prior, candidates, vocabulary_sha256):
    """Canonical source projection; operator checks it against the complete independent audit."""
    return dict(schema="cohort-959816-inventory-v1", vocabulary_sha256=vocabulary_sha256,
                posts=[asdict(p) for p in posts], prior=[asdict(p) for p in prior],
                candidates=[asdict(c) for c in candidates])
