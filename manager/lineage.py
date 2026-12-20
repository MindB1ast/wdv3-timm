"""Bindings share facts between versions. Only explicit inputs imply computation."""

import json

from .catalog import one
from .methods import encode, snapshot


def register(db, version, parent, kind, scope, state, trace=None, restored=None):
    origin = restored if restored is not None else parent
    if origin:
        db.execute(
            """INSERT INTO bindings SELECT ?,scope,stage,fact FROM bindings
            WHERE version=?""",
            (version, origin),
        )
    if restored is not None or kind == "Восстановление":
        return
    if kind == "Области":
        for key in state["region_changes"]:
            record_edit(db, version, parent, kind, key, state, trace)
        return
    record_edit(db, version, parent, kind, scope, state, trace)


def record_edit(db, version, parent, kind, scope, state, trace):
    record = state.get("record") or {}
    regions = state.get("regions", {})
    run = trace.run if trace else None
    snap = snapshot(db, run) if run else None

    def add(area, stage, extra):
        region = regions.get(area) or state.get("excluded", {}).get(area, {})
        details = {
            "kind": kind,
            "source": region.get("source", "frame"),
            "snapshot_id": record.get("snapshot_id"),
            **extra,
        }
        fid = db.execute(
            "INSERT INTO facts(version,scope,stage,run,details) VALUES(?,?,?,?,?)",
            (version, area, stage, run, encode(details)),
        ).lastrowid
        db.execute(
            "INSERT OR REPLACE INTO bindings VALUES(?,?,?,?)",
            (version, area, stage, fid),
        )
        return fid

    if kind == "WDV3":
        # Snapshot metadata stays in the original version, including raw model settings.
        for key, r in regions.items():
            local = r.get("local") or {}
            before = set(local.get("general") or {}) | set(local.get("character") or {})
            add(
                key,
                r.get("stage") or "region",
                {
                    "policy_digest": record.get("policy_digest"),
                    "before": sorted(before),
                },
            )
        add("", "merge", {"policy_digest": record.get("policy_digest")})
        return
    if (
        trace
        and not run
        and (trace.used or trace.inputs or trace.models or trace.tools)
    ):
        raise ValueError("Для указания зависимостей нужна задача")
    if not snap:
        stage = "txt" if kind in ("TXT", "Внешний TXT") else "edit"
        # A replacement is not a fresh execution of any previous stage.
        db.execute("DELETE FROM bindings WHERE version=? AND scope=?", (version, scope))
        add(scope, stage, {"basis": parent})
        return
    for source in trace.inputs:
        one(db, "SELECT fact FROM bindings WHERE version=? AND fact=?", parent, source)
    db.execute("DELETE FROM bindings WHERE version=? AND scope=?", (version, scope))
    last_observation = db.execute(
        "SELECT coalesce(max(id),0) FROM observations WHERE run=?", (run,)
    ).fetchone()[0]
    fid = add(
        scope,
        snap["stage"],
        {
            "basis": parent,
            "last_observation": last_observation,
            "declared": {"models": trace.models, "tools": trace.tools},
        },
    )
    db.executemany(
        "INSERT INTO inputs VALUES(?,?)", [(fid, s) for s in set(trace.inputs)]
    )
    for oid in set(trace.used):
        response = json.loads(
            one(db, "SELECT response FROM observations WHERE id=? AND run=?", oid, run)[
                "response"
            ]
        )
        revisions = {r["version"] for r in response.get("instructions", [])}
        if response.get("card"):
            revisions.add(response["card"]["version"])
        for edges in response.get("paths", {}).values():
            revisions.update(edge[3] for edge in edges)
        db.executemany(
            "INSERT INTO consulted VALUES(?,?,?)",
            [(fid, oid, v) for v in revisions or {0}],
        )


def describe(db, fid, procedures):
    row = one(
        db,
        """SELECT f.*,v.parent,v.author,v.created,i.digest,i.id AS image
       FROM facts f JOIN versions v ON f.version=v.id JOIN images i ON i.id=v.image
       WHERE f.id=?""",
        fid,
    )
    row.update(json.loads(row.pop("details")))
    row["inputs"] = [
        r[0] for r in db.execute("SELECT source FROM inputs WHERE fact=?", (fid,))
    ]
    if row["kind"] == "WDV3":
        from .methods import Parameters

        info = json.loads(
            one(
                db,
                "SELECT json_extract(state,'$.record') AS record FROM versions WHERE id=?",
                row["version"],
            )["record"]
        )
        model = info.get("model")
        if isinstance(model, dict):
            model = {
                k: v
                for k, v in model.items()
                if k in ("name", "id", "version") and isinstance(v, str)
            }
        row["imported"] = {
            "model": model if isinstance(model, (dict, str)) else None,
            "settings": {
                k: v
                for k, v in (info.get("settings") or {}).items()
                if k in Parameters.model_fields and isinstance(v, (str, float, int))
            },
        }
    if row["run"]:
        snap = snapshot(db, row["run"])
        row["snapshot"] = snap
        row["method"] = procedures[snap["methods"][row["stage"]]]
        row["observations"] = [
            {
                "id": r["id"],
                "query": json.loads(r["query"]),
                "response": json.loads(r["response"]),
                "used": bool(r["used"]),
            }
            for r in db.execute(
                """SELECT *,EXISTS(
             SELECT 1 FROM consulted c WHERE c.fact=? AND c.observation=o.id) AS used
             FROM observations o WHERE run=? AND o.id<=? ORDER BY o.id""",
                (fid, row["run"], row["last_observation"]),
            )
        ]
    return row


def provenance(db, image, version, procedures, scope=None):
    head = one(db, "SELECT head FROM images WHERE id=?", image)["head"]
    version = version or head
    meta = one(
        db,
        "SELECT id,parent,kind,scope,author,created FROM versions WHERE image=? AND id=?",
        image,
        version,
    )
    ids = [
        r[0]
        for r in db.execute(
            """SELECT fact FROM bindings WHERE version=?
        AND (? IS NULL OR scope=?)""",
            (version, scope, scope),
        )
    ]
    if scope and not ids:
        raise ValueError("Область отсутствует")
    facts = {}
    pending = ids.copy()
    while pending:
        fid = pending.pop()
        if fid not in facts:
            facts[fid] = describe(db, fid, procedures)
            pending.extend(facts[fid]["inputs"])
    return {
        "image": image,
        "version": version,
        "head": head,
        "revision": meta,
        "bindings": ids,
        "facts": list(facts.values()),
    }
