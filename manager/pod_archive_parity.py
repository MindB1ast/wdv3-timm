"""Reproduce optimizer_parity hashes from one score pair at a time."""
from contextlib import closing, contextmanager
import hashlib
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

from Scripts.artifact_store import canonical_bytes as encode
from Scripts.optimizer_parity import frame_signature, _tag_set
from .pod_client import require


def manual_expectations(options, sources, characters, merged, candidates=()):
    """Stock emissions before removing tags supplied by Full or a region.

    Keep the replay helper's positional API. Neither the supplied output nor
    its provenance can establish that a local winner existed.
    """
    require(type(options) is dict and type(merged) is dict
            and "general" in merged and "character" in merged)
    return _manual_plan(options, sources, characters)[0]


def _manual_plan(options, sources, characters):
    from Scripts.tag_names import parse_tags
    from Scripts.tag_rules import TagMatcher, composition_tags, parse_regex, rule_matcher, source_owners
    from types import SimpleNamespace

    if not options.get("prefix_tags") and not options.get("suffix_tags"):
        return [], {}
    configs = [SimpleNamespace(**row) for row in sources]
    full_only = {
        "general": TagMatcher(
            [tag for rule in configs for tag in composition_tags(rule)],
            [pattern for rule in configs for pattern in parse_regex(rule.full_image_only_tags_regex)]),
        "character": TagMatcher(
            [tag for rule in configs for tag in parse_tags(rule.full_image_only_tags)],
            [pattern for rule in configs for pattern in parse_regex(rule.full_image_only_tags_regex)]),
    }
    manual = [tag for field in ("prefix_tags", "suffix_tags")
              for tag in parse_tags(options.get(field, ""))
              if tag not in full_only["character" if tag in characters else "general"]]
    owners = source_owners(configs, manual)
    remove = TagMatcher(options.get("remove_tags", ""), options.get("remove_tags_regex", []))
    expected = []
    for tag in manual:
        category = "character" if tag in characters else "general"
        if tag in remove:
            reason = "global_remove"
        elif tag in owners:
            reason = "owned_by_other_sources"
        else:
            reason = "manual_rule"
        item = dict(tag=tag, category=category, source="manual_rule", region_id=None,
                    score=1.0, status="accepted" if reason == "manual_rule" else "rejected",
                    reason=reason)
        matches = [dict(match, action="only_from_source", source=name)
                   for name, matcher in ((rule.name, rule_matcher(rule, "only_from_source"))
                                         for rule in configs)
                   if matcher.compiled for match in matcher.matches(tag) if match["kind"] == "regex"]
        if remove.compiled:
            matches.extend(dict(match, action="remove_tags", source="global")
                           for match in remove.matches(tag) if match["kind"] == "regex")
        if matches:
            item["matched_rules"] = matches
        expected.append(item)
    return expected, owners


def manual_item(item, expected):
    """One extra manual_rule decision must be exactly the stock emission."""
    require(type(item) is dict and type(expected) is dict
            and set(item) <= set(expected) | {"matched_rules"})
    for key in ("tag", "category", "source", "region_id", "status", "reason"):
        require(key in item and type(item[key]) is type(expected[key])
                and item[key] == expected[key])
    score = item.get("score")
    require(type(score) is type(expected["score"]) and type(score) in (int, float)
            and score == expected["score"])
    rules = item.get("matched_rules")
    if rules is None:
        require("matched_rules" not in item and not expected.get("matched_rules"))
    else:
        require(rules == expected.get("matched_rules"))
    return True


def local_decisions(name, region, record):
    """Expand one filtered record in stock merge order."""
    local = record["decisions"]
    require(set(local) == {"general", "character"})
    for category in ("general", "character"):
        for tag, item in local[category].items():
            if item["status"] == "accepted":
                score = record[category].get(tag)
                require(type(score) is type(item["score"]) and score == item["score"])
            yield dict(item, tag=tag, category=category, source=name, region_id=region)


class ManualChecks:
    """Keep only prefix/suffix evidence across streamed records."""

    def __init__(self, result, characters):
        from types import SimpleNamespace
        from Scripts.tag_rules import rule_matcher

        settings = result["settings"]
        self.options = settings["options"]
        self.rules, self.owners = _manual_plan(self.options, settings["sources"], characters)
        self.eligible = {rule["tag"]: rule for rule in self.rules}
        self.full = set()
        self.excluded = set()
        self.sources = {}
        if not self.rules:
            return
        for row in settings["sources"]:
            source = SimpleNamespace(**row)
            self.sources[source.name] = SimpleNamespace(
                config=source, remove=rule_matcher(source, "remove_tags_from_region"),
                allowed=rule_matcher(source, "allowed_tags"),
                confirm=rule_matcher(source, "exclude_from_region"))
            if result["detectors"][source.name]:
                remove = rule_matcher(source, "remove_tags_from_full")
                self.excluded.update(tag for tag in self.eligible if tag in remove)

    def record(self, name, raw, detail):
        """Reproduce filter_record for eligible names while raw scores are live."""
        for tag, rule in self.eligible.items():
            category = rule["category"]
            other = "general" if category == "character" else "character"
            require(tag not in detail[other] and tag not in detail["decisions"][other])
            model = raw[category].get(tag)
            threshold = self.options[category + "_threshold"]
            addition = blocked = None
            if name != "full":
                checks = self.sources[name]
                source = checks.config
                override = (source.region_gen_threshold if category == "general"
                            else source.region_char_threshold)
                if override is not None:
                    threshold = override
                addition = source.add_tags_to_region.get(tag)
                if tag in checks.remove:
                    blocked = "remove_from_regions"
                elif checks.allowed and tag not in checks.allowed:
                    blocked = "not_in_allowed_tags"
            decisions = detail["decisions"][category]
            provenance = detail.get("provenance", {})
            if model is None and addition is None:
                require(tag not in decisions and tag not in detail[category] and tag not in provenance)
                continue
            passed = model is not None and model > threshold
            assigned = not blocked and not passed and addition is not None
            accepted = not blocked and (passed or assigned)
            score = addition if assigned or model is None else model
            reason = blocked or ("manual_rule" if assigned else
                                 "threshold_pass" if passed else "below_threshold")
            expected = dict(score=score, reason=reason, status="accepted" if accepted else "rejected")
            if assigned:
                expected.update(model_score=model, assigned_score=addition)
                require(encode(provenance.get(tag)) == encode(
                    dict(source="manual_rule", assigned_score=addition)))
            else:
                require(tag not in provenance)
            require(tag in decisions)
            item = decisions[tag]
            # Merge attaches regex diagnostics to local decisions afterwards.
            require(encode({k: v for k, v in item.items() if k != "matched_rules"}) == encode(expected))
            if accepted:
                require(encode(detail[category].get(tag)) == encode(score))
                if name == "full":
                    self.full.add(tag)
            else:
                require(tag not in detail[category])

    def rejection(self, name, tag):
        # Full-only names were already excluded by _manual_plan.
        if tag in self.owners and name not in self.owners[tag]:
            return "owned_by_other_sources"
        if name == "full":
            if tag in self.excluded:
                return "remove_from_full"
        elif tag not in self.full and tag in self.sources[name].confirm:
            return "requires_full_confirmation"
        if self.eligible[tag]["reason"] == "global_remove":
            return "global_remove"
        return None


def checked_decisions(result, manual, local, decisions):
    """Consume the exact local prefix, then require the entire manual tail."""
    merged = result["merged_tags"]
    require(type(merged) is dict and "general" in merged and "character" in merged)
    winners = {}
    decisions = iter(decisions)
    for original in local:
        item = next(decisions, None)
        require(type(item) is dict and item["status"] in ("accepted", "rejected")
                and type(item["reason"]) is str and item["reason"]
                and type(item["score"]) in (int, float) and 0 <= item["score"] <= 1)
        if original["status"] == "accepted":
            category, tag, name = original["category"], original["tag"], original["source"]
            if tag in manual.eligible:
                rejection = manual.rejection(name, tag)
                if rejection is None:
                    require(item["status"] == "accepted")
                else:
                    require(item["status"] == "rejected" and item["reason"] == rejection)
            if item["status"] == "accepted":
                score = original["score"]
                reason = "merged" if merged[category].get(tag) == score else "lower_score"
                require(item["reason"] == reason)
                if tag in manual.eligible:
                    region = original["region_id"]
                    # _merge_source retains the first equal score: Full, then
                    # detectors by name and regions by id, regardless of wire order.
                    rank = (-score, region is not None, name, region)
                    if tag not in winners or rank < winners[tag][0]:
                        source = "full" if region is None else f"{name}:{region}"
                        origin = dict(source=source, model_score=score)
                        if "assigned_score" in original:
                            origin = dict(source="manual_rule", assigned_score=score,
                                          region_source=source)
                        winners[tag] = rank, score, origin
            else:
                require(item["reason"] in ("owned_by_other_sources", "remove_from_full",
                        "requires_full_confirmation", "composition_full_only", "global_remove"))
            original.update(status=item["status"], reason=item["reason"])
        body = encode(item)
        require(encode(original) == body)
        yield body

    provenance = merged.get("provenance", {})
    for rule in manual.rules:
        category, tag = rule["category"], rule["tag"]
        other = "general" if category == "character" else "character"
        require(tag not in merged[other])
        score = merged[category].get(tag)
        origin = provenance.get(tag, {})
        if tag in winners:
            _, expected_score, expected_origin = winners[tag]
            require(encode(score) == encode(expected_score) and encode(origin) == encode(expected_origin))
            continue
        if rule["status"] == "accepted":
            require(type(score) is float and score == 1.0
                    and encode(origin) == encode(dict(source="manual_rule", assigned_score=1.0)))
        else:
            require(tag not in merged[category] and tag not in provenance)
        item = next(decisions, None)
        manual_item(item, rule)
        yield encode(item)
    end = object()
    require(next(decisions, end) is end)


@contextmanager
def parity_store(reader, directory):
    """Private, disposable, disk-backed sort. No durable Manager tables."""
    # The scratch holds no verdict: a Windows cleanup race (an external
    # scanner briefly holding sort.sqlite after close) must never mask the
    # admission outcome, so cleanup errors on this private directory are
    # ignored by the context manager itself.
    with TemporaryDirectory(dir=directory, ignore_cleanup_errors=True) as tmp, closing(
            sqlite3.connect(Path(tmp) / "sort.sqlite", cached_statements=12)) as db:
        db.execute("PRAGMA journal_mode=OFF")
        db.execute("PRAGMA cache_size=-1024")
        db.execute("PRAGMA temp_store=FILE")
        db.execute("CREATE TABLE expected(body BLOB)")
        db.execute("CREATE TABLE ordered(body BLOB, ordinal INTEGER, PRIMARY KEY(body,ordinal)) WITHOUT ROWID")
        db.execute("CREATE TABLE tags(source TEXT, region TEXT, body BLOB, PRIMARY KEY(source,region)) WITHOUT ROWID")
        yield StreamingParity(db, reader)


class StreamingParity:
    def __init__(self, db, reader):
        self.db = db
        self.reader = reader

    def record(self, name, i, raw, filtered):
        raw, filtered = self.reader.record(name, i, raw, filtered)
        tags = encode(_tag_set(filtered))
        if i is None:
            self.full = tags
        else:
            self.db.execute("INSERT INTO tags VALUES (?,?,?)", (name, str(i), tags))
        # Stock merge emits every local decision, in this exact order, then
        # any extra manual rules. Rejected decisions must survive unchanged.
        self.db.executemany("INSERT INTO expected VALUES (?)", (
            (encode(item),) for item in local_decisions(name, i, filtered)))
        return raw, filtered

    def _rules(self, result, manual):
        expected = (json.loads(body) for (body,) in self.db.execute(
            "SELECT body FROM expected ORDER BY rowid"))
        settings = result["settings"]
        bodies = checked_decisions(result, manual, expected, self.reader.decisions())
        for ordinal, body in enumerate(bodies):
            self.db.execute("INSERT INTO ordered VALUES (?,?)", (body, ordinal))
        rules = [{k: v for k, v in source.items() if k != "model_path"} for source in settings["sources"]]
        fields = ("general_threshold", "character_threshold", "remove_tags", "remove_tags_regex",
                  "prefix_tags", "suffix_tags")
        options = {k: v for k, v in settings["options"].items() if k in fields}
        sha = hashlib.sha256(b'{"decisions":[')
        for n, (body,) in enumerate(self.db.execute("SELECT body FROM ordered ORDER BY body,ordinal")):
            if n:
                sha.update(b",")
            sha.update(body)
        sha.update(b'],"options":' + encode(options) + b',"rules":' + encode(rules) + b"}")
        return sha.hexdigest()

    def signature(self, result, manual):
        # The skeleton retains boxes, views, settings and model identity.
        signature = frame_signature(result)
        signature["rules"] = self._rules(result, manual)
        sha = hashlib.sha256(b'{"full":' + self.full + b',"merged":' +
                             encode(_tag_set(result["merged_tags"])) + b',"regions":{')
        for n, name in enumerate(sorted(result["detectors"])):
            if n:
                sha.update(b",")
            sha.update(encode(name) + b":{")
            rows = self.db.execute("SELECT region,body FROM tags WHERE source=? ORDER BY region", (name,))
            for i, (region, body) in enumerate(rows):
                if i:
                    sha.update(b",")
                sha.update(encode(region) + b":" + body)
            sha.update(b"}")
        sha.update(b"}}")
        signature["tags"] = sha.hexdigest()
        return signature
