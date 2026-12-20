"""Use the Manager's method/version registry for the optimizer stage."""

import json

from . import methods
from .optimizer_contract import digest
from .optimizer_data import AccessDenied

STAGE = "optimizer"
NAME = "WDV3 Optimizer"


def install(catalog, procedure, *, author="local operator"):
    procedure = procedure.strip()
    if not procedure:
        raise ValueError("Empty optimizer procedure")
    with catalog.open(True) as db:
        previous = methods.accepted(db).get(STAGE)
        if previous is not None and read(db, previous)["procedure"] == procedure:
            return previous
        method = methods.Method(stage=STAGE, name=NAME, parent=previous, procedure=procedure,
                                reason="Версия методики оптимизатора")
        version = db.execute(
            "INSERT INTO methods(stage,name,parent,author,body) VALUES(?,?,?,?,?)",
            (STAGE, NAME, previous, author, methods.encode(method.model_dump())),
        ).lastrowid
        db.execute("INSERT INTO assignments(method,author) VALUES(?,?)", (version, author))
        return version


def read(db, version=None):
    if version is None:
        version = methods.accepted(db).get(STAGE)
    row = db.execute("SELECT id,body FROM methods WHERE stage=? AND id=?", (STAGE, version)).fetchone()
    if row is None:
        raise AccessDenied("Методика оптимизатора не назначена")
    method = json.loads(row["body"])
    return {"version": row["id"], "name": method["name"], "procedure": method["procedure"],
            "digest": digest(method)}


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    from .catalog import Catalog
    from .migrations import preflight

    parser = argparse.ArgumentParser(description="Publish the optimizer procedure in a local Manager")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--procedure", type=Path,
                        default=Path(__file__).resolve().parents[1] / "docs/optimizer-method.md")
    args = parser.parse_args()
    procedure = args.procedure.read_text(encoding="utf-8")
    preflight(args.data.resolve())
    print(install(Catalog(args.data), procedure))
