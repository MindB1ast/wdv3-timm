"""Read-only acceptance on directories supplied by the operator."""

import sys
from pathlib import Path
from time import perf_counter

import psutil

from manager.catalog import FORMATS, Catalog, digest
from manager.gallery import search


def hashes(root):
    return {f: digest(f) for f in root.rglob("*") if f.is_file()}


def verify(data, folders):
    cat = Catalog(data)
    total = 0
    for folder in folders:
        before = hashes(folder)
        pairs = sum(
            f.suffix.lower() in FORMATS and f.with_suffix(".txt") in before
            for f in before
        )
        start = perf_counter()
        rid = cat.register(folder)
        cat.scan(rid)
        elapsed = perf_counter() - start
        total += elapsed
        with cat.open() as db:
            found = search(db, root=rid, caption="yes")["count"]
        same = before == hashes(folder)
        print(folder.name, pairs, found, round(elapsed, 2), same, flush=True)
        assert pairs == found and same
    start = perf_counter()
    with cat.open() as db:
        page = search(db)
    print(
        "all",
        page["count"],
        total,
        perf_counter() - start,
        psutil.Process().memory_info().peak_wset / 2**20,
    )


if __name__ == "__main__":
    verify(Path(sys.argv[1]), [Path(p) for p in sys.argv[2:]])
