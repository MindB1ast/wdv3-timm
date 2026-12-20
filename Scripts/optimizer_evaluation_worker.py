"""Operator-only evaluation process, separate from the Manager and search cache."""

from contextlib import closing, contextmanager
from io import BytesIO
import json
from pathlib import Path
import sqlite3
import sys
import time

from manager.locking import locked
from manager.optimizer_data import AccessContext
from manager.optimizer_evaluation import OptimizerEvaluator, executor_predictor

from .artifact_store import ArtifactStore, sha256
from .optimizer_queue_worker import _watchdog
from .optimizer_versions import observed_versions
from .workflow_api import normalized_image


class _EvaluationCatalog:
    def __init__(self, path):
        self.file = path

    @contextmanager
    def open(self, write=False):
        with closing(sqlite3.connect(self.file, timeout=30)) as db, db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys=ON")
            if write:
                db.execute("BEGIN IMMEDIATE")
            yield db


def _local_read(root, name):
    path = (root / name).resolve(strict=True)
    if not path.is_relative_to(root) or path.relative_to(root).as_posix() != name:
        raise ValueError("Evaluation input is outside the authorized directory")
    return path.read_bytes()


def evaluate(request):
    catalog = _EvaluationCatalog(Path(request["catalog"]))
    access = AccessContext("evaluation", request["split"], request["run"])
    settings = dict(request["settings"])
    config = request["evaluation"]
    dataset_root = Path(settings.pop("dataset_root")).resolve(strict=True)
    search_cache = Path(settings.pop("store_path")).resolve()
    evaluation_cache = Path(config["store_path"]).resolve()
    if (evaluation_cache.is_relative_to(search_cache) or search_cache.is_relative_to(evaluation_cache)
            or evaluation_cache.is_relative_to(dataset_root) or dataset_root.is_relative_to(evaluation_cache)):
        raise ValueError("Evaluation requires a separate cache")
    mode = settings.pop("mode")
    labels_root = Path(config["labels_root"]).resolve(strict=True)
    with catalog.open() as db:
        row = db.execute("SELECT body FROM optimizer_evaluation_finals WHERE split=? AND run=?",
                         (access.split_id, access.run_id)).fetchone()
    if row is None:
        raise ValueError("Evaluation candidate is not pinned")
    frozen = json.loads(row["body"])
    timer = _watchdog(time.monotonic() + frozen["budget"]["max_seconds"])
    try:
        if observed_versions(settings) != frozen["versions"]:
            raise ValueError("Evaluation resources do not match frozen versions")
        from .optimizer_executor import CandidateExecutor

        def predict(profile, selection, load_image, expected_versions):
            class ExactExecutor(CandidateExecutor):
                @contextmanager
                def _image(self, name, checksum):
                    raw = load_image(name)
                    if sha256(raw) != checksum:
                        raise ValueError("Evaluation image digest mismatch")
                    with normalized_image(BytesIO(raw)) as image:
                        yield image

            executor = ExactExecutor(ArtifactStore(dataset_root, evaluation_cache), **settings)
            adapter = executor_predictor(executor, read_versions=lambda: observed_versions(settings),
                                         mode=config.get("mode", mode))
            return adapter(profile, selection, load_image, expected_versions)

        def load_label(name):
            relative = config.get("label_files", {}).get(name, str(Path(name).with_suffix(".txt").as_posix()))
            return _local_read(labels_root, relative)

        return OptimizerEvaluator(catalog).evaluate(
            access, load_image=lambda name: _local_read(dataset_root, name), load_label=load_label,
            vocabulary_bytes=Path(config["vocabulary"]).read_bytes(), predict=predict)
    finally:
        timer.cancel()


if __name__ == "__main__":
    request = json.load(sys.stdin)
    root = Path(request["catalog"]).parent / "optimizer-queue"
    with locked(root / "worker.lock"):
        evaluate(request)
