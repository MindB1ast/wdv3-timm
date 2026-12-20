"""Offline expected V2 pins for the immutable R3 operator staging directories.

From the trusted checkout, using the variables in docs/verification/pod-standalone-r3.md:
  python -B -m audit.pod_tenant_version --standalone $env:CODE_DIR --standalone-sha256 $env:CODE \
      --models $env:MODELS_DIR --models-sha256 $env:MODELS --ram $ramBytes --vram $vramBytes

Both counts are the planned workspace in bytes. No concurrent writers. This
predicts a clean locked installation; the server must still verify its own pin.
"""

import argparse
from email.parser import BytesHeaderParser
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

from audit import pod_standalone_bundle as bundle, pod_standalone_models as models
from audit.remote_package import regular
from Scripts import metric_math, optimizer_versions
from manager import optimizer_contract
from wdv3_server import archive_stream, contract


CHECKOUT = Path(__file__).resolve().parents[1]
# Independent release record: docs/verification/pod-standalone-r3.md.
R3 = ("51427ef8b4d05a0b380b5f24c0f3e38b207eaae9fc788c6e4cb05743d8f5bb66",
      "38625c8adaec3c7181f553a3512ce9b408d18bbcf28ab06d00b35af72fa63edf")
# R3 wdv3_server/inference.py:version_pin, CUDA branch with schema V2.
SERVER = ("inference", "inference_core", "inference_export", "prepare", "delivery",
          "manifest", "archive_stream", "resident_models")
SCRIPTS = ("region_tagging", "model", "wdv3_timm", "optimizer_parity", "configs",
           "sam_config", "artifact_store", "workflow_api", "persistent_evidence",
           "evidence", "region_export", "custom_rules", "tagger_catalog")


class CheckoutDrift(ValueError):
    """Local fingerprint logic is not the reviewed release's logic."""


def _check_checkout(root, sources):
    for module in (optimizer_versions, optimizer_contract, metric_math, contract, archive_stream):
        name = module.__name__.replace(".", "/") + ".py"
        try:
            local = regular(module.__file__)
            raw = regular(root / "app" / name).read_bytes()
            matches = (local == CHECKOUT / name and sha256(raw).hexdigest() == sources[name]["sha256"]
                       and local.read_bytes().replace(b"\r\n", b"\n") == raw.replace(b"\r\n", b"\n"))
        except (OSError, KeyError, TypeError, ValueError) as exc:
            raise CheckoutDrift("R3 checkout unavailable") from exc
        if not matches:
            raise CheckoutDrift("R3 checkout drift")


def _engines(root, pins):
    # R3 has no transformers wheel. Match PackageNotFoundError in observed_versions,
    # irrespective of what is installed in the operator's interpreter.
    if "transformers" in pins:
        raise ValueError("unexpected engine")
    engines = {"transformers": None}
    for package in ("torch", "timm", "ultralytics", "Pillow"):
        dist = package.lower()
        pin = pins[dist]
        with ZipFile(regular(root / "wheels" / pin["file"])) as wheel:
            entries = [e for e in wheel.infolist() if e.filename.endswith(".dist-info/METADATA")]
            expected = f"{dist}-{pin['version']}.dist-info/METADATA"
            if (len(entries) != 1 or entries[0].filename.lower() != expected.lower()
                    or entries[0].file_size > 2 << 20):
                raise ValueError("invalid wheel metadata")
            headers = BytesHeaderParser().parsebytes(wheel.read(entries[0]))
        if (headers.defects or len(headers.get_all("Name", [])) != 1
                or headers["Name"].lower() != dist or headers.get_all("Version") != [pin["version"]]):
            raise ValueError("engine lock mismatch")
        engines[package] = headers["Version"]
    return engines


def expected_versions(standalone, models_dir, *, standalone_sha256, models_sha256, ram, vram):
    if (standalone_sha256, models_sha256) != R3:
        raise ValueError("R3 pins required")
    if any(type(n) is not int or n <= 0 for n in (ram, vram)):
        raise ValueError("positive CUDA workspace bytes required")
    root = models._absolute(standalone)
    bundle.verify(root, expected_manifest_sha256=standalone_sha256)
    inventory = models.verify(models_dir, expected_manifest_sha256=models_sha256)
    # verify rebuilt this exact manifest from every source file and the trusted
    # lock, and checked every wheel. Bind the reopened bytes to that same pin.
    raw = regular(root / bundle.MANIFEST).read_bytes()
    if sha256(raw).hexdigest() != standalone_sha256:
        raise ValueError("manifest changed")
    manifest = json.loads(raw)
    sources = manifest["sources"]
    _check_checkout(root, sources)
    engines = _engines(root, manifest["wheels"])
    code = {name: sources[f"wdv3_server/{name}.py"]["sha256"] for name in SERVER}
    for name in SCRIPTS:
        path = f"Scripts/{name}.py"
        code[path] = sources[path]["sha256"]
    optimizer_digest = optimizer_contract.digest
    versions = dict(code=optimizer_digest([sources[p]["sha256"] for p in optimizer_versions._CODE]),
                    rules=optimizer_digest([sources[p]["sha256"] for p in optimizer_versions._RULES]),
                    metric_policy=optimizer_contract.METRIC_POLICY_VERSION)

    # _settings selects only this WD folder and enabled detector paths.
    # The revision cache is copied but is not part of observed_versions._WD.
    files = inventory["files"]
    prefix = f"wd/{models.CA}/"
    wd = {name: files[prefix + name]["sha256"] for name in optimizer_versions._WD
          if prefix + name in files}
    yolo = {name: files["yolo/" + name]["sha256"] for name in models.YOLO.values()}
    workspace = dict(ram=ram, vram=vram)
    expected = {}
    for mode, detectors in (("Full", {}), ("Full+Person+Face", yolo)):
        material = dict(wd={models.CA: wd}, yolo=detectors, sam={}, device="cuda", engines=engines)
        expected[mode] = contract.digest(dict(
            schema=archive_stream.V2, code=code, workspace=workspace,
            versions=dict(versions, models=optimizer_digest(material))))
    return dict(ok=True, release="R3", schema=archive_stream.V2, device="cuda", model=models.CA,
                workspace=workspace, expected_versions_sha256=expected)


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError("invalid arguments")


def main(argv=None):
    parser = _Parser(allow_abbrev=False)
    parser.add_argument("--standalone", required=True)
    parser.add_argument("--models", dest="models_dir", required=True)
    for name in ("standalone", "models"):
        parser.add_argument(f"--{name}-sha256", required=True)
    for name in ("ram", "vram"):
        parser.add_argument(f"--{name}", type=int, required=True, help="workspace bytes")
    try:
        report = expected_versions(**vars(parser.parse_args(argv)))
    except CheckoutDrift:
        print(json.dumps({"ok": False, "reason": "checkout_drift"}))
        return 1
    except Exception:
        # Never echo paths, argv, wheel headers or exception text.
        print(json.dumps({"ok": False}))
        return 1
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
