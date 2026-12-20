"""Private worker used by audit.optimizer_demo to seed synthetic evidence only."""

import json
import sys

from Scripts.artifact_store import ArtifactStore
from Scripts.optimizer_executor import CandidateExecutor
from Scripts.optimizer_versions import observed_versions


def main():
    request = json.load(sys.stdin)
    config = request["worker"]
    versions = observed_versions(config)
    def wd(images):
        return [dict(general={"bow": .47, "ribbon": .39}, character={}, ratings={"safe": .94})
                for _ in images]

    for path, frames in ((config["store_path"], request["frames"]),
                         (request["evaluation_cache"], request["closed"])):
        store = ArtifactStore(config["dataset_root"], path)
        executor = CandidateExecutor(store, wd_models=config["wd_models"], hooks={"wd": wd})
        report = executor.run(request["profile"], frames)
        if not report["complete"]:
            raise RuntimeError("Synthetic evidence was not generated")
    print(json.dumps(versions))


if __name__ == "__main__":
    main()
