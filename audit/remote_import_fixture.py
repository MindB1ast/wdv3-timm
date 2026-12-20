"""Isolated test node: execute the delivered runtime, substituting hardware and networks."""
from contextlib import contextmanager
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace as NS
from unittest.mock import patch


def offline(event, args):
    if event in ("socket.connect", "socket.getaddrinfo", "socket.sendto"):
        raise AssertionError(event)


class Network:
    tensor = NS(device="cuda:0")

    def parameters(self):
        return iter([self.tensor])

    def register_forward_pre_hook(self, hook):
        return patch.object(self, "before", hook, create=True)

    def register_forward_hook(self, hook):
        return patch.object(self, "after", hook, create=True)

    def forward(self):
        self.before(self, [self.tensor])
        if hasattr(self, "after"):
            self.after(self, [self.tensor], self.tensor)

    def to(self, device):
        pass


class Detector(Network):
    def __init__(self, person):
        self.model = Network()
        self.person = person
        self.predictor = NS(device="cuda", done_warmup=False)

    def __call__(self, image, **kwargs):
        if not self.predictor.done_warmup:
            self.model.forward()
            self.predictor.done_warmup = True
        elif not Path("first-read").exists():
            # Hold the second synthetic inference until the first publication
            # has been fetched. A final-only importer must fail this test.
            limit = time.monotonic() + 60
            while not Path("first-read").exists():
                if time.monotonic() >= limit:
                    raise TimeoutError("no live import")
                time.sleep(.05)
        self.model.forward()

        class Boxes(list):
            data = Network.tensor

        box = [0, 0, 2, 2] if self.person else [1, 0, 3, 1]
        return [NS(boxes=Boxes([NS(conf=[.9], cls=[0], xyxy=[NS(tolist=lambda: box)])]))]


def wd(model):
    model.network = Network()
    model.categories = dict(general=["bow"], character=[], ratings=[])

    def score(images):
        model.network.forward()
        return [dict(general={"bow": .75}, character={}, ratings={}) for _ in images]

    model.tagger = NS(score_batch=score)


@contextmanager
def slot(pin):
    with Path(pin).open("xb"):
        yield


if __name__ == "__main__":
    sys.addaudithook(offline)
    request, pins, runtime = json.load(sys.stdin)
    root = Path.cwd()
    sys.path.insert(0, str(root / "code"))
    from audit import remote_cuda as cuda, remote_cuda_groups as groups
    from audit.remote_cuda_models import Model
    from Scripts import inference_plan
    from Scripts.optimizer_versions import observed_versions
    if __import__("os").environ.get("WDV3_SYNTHETIC_LITE") == "1":
        from Scripts import optimizer_executor
        def metadata(profile, path, device, digest_cache=None):
            return (dict(model_id=cuda.WD, local_path=str(path), compute={"device": device},
                         files={"weights": str(path/"model.safetensors"),
                                "selected_tags.csv": str(path/"selected_tags.csv")}),
                    dict(general={"bow"}, character=set(), ratings=set()))
        optimizer_executor._preflight_wd = metadata
        sys.modules["_wdv3_backend.Scripts.region_tagging"] = NS(RegionTagger=None)
        sys.modules["torch"] = None

    assert cuda.ROOT == root / "code"
    cuda.CONFIG_PINS.update(pins)
    packages = runtime["versions"]
    cuda.installation = lambda settings: dict(
        python="3.11.17", packages=packages, versions=observed_versions(settings), transformers=None,
        **{k: runtime[k] for k in ("gpu", "ram_mib", "vram_mib", "cuda")})
    cuda.worker_slot = slot
    groups.memory_mib = lambda: (128, 64)
    Model._load_wd = wd
    Model._load_yolo = lambda m: setattr(m, "network", Detector(m.path.name.startswith("person")))
    inference_plan.package_version = lambda name: packages.get(name.lower())
    result = cuda.run(root, request["binding"], request["confirmation"])
    if request["confirmation"]:
        Path("oracle.json").write_text(json.dumps(result["results"]))
        result = {"complete": result["complete"]}
    print(json.dumps(result))
