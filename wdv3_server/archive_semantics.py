"""Clean archive semantics shared by Manager admission and pod replay.

Pure functions only -- no Manager control modules, no torch, no model
imports.  These are the exact rules previously defined in
``manager.pod_archive_check`` (caption ordering/escaping and the
producer weights-identity contract), moved here so the replay consumer
on a clean pod can apply byte-identical checks without importing the
Manager client/transport stack.  ``manager.pod_archive_check`` keeps
its public names as thin delegates over this module.

Invalid weights identities raise ``ValueError`` here; the Manager
delegate converts that back to its ``Denied`` semantics.
"""
import hashlib
import re

from Scripts.artifact_store import canonical_bytes
from Scripts.tag_names import parse_tags

_HEX64 = re.compile(r"[0-9a-f]{64}")


def _content_hash(value):
    """Same hash as manager.pod_archive_check's ``content_hash`` producer:
    SHA-256 over the canonical JSON bytes (artifact_store.canonical_bytes
    is byte-identical to optimizer_contract.canonical)."""
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def caption(merged):
    """Stock caption for merged tags (moved verbatim from pod_archive_check):
    tags named in the archived caption keep that order, the remaining
    merged general/character tags follow sorted, underscores become
    spaces and parentheses are escaped."""
    names = set(merged["general"]) | set(merged["character"])
    ordered = [tag for tag in parse_tags(merged.get("caption")) if tag in names]
    ordered.extend(sorted(names - set(ordered)))
    return ", ".join(tag.replace("_", " ").replace("(", r"\(").replace(")", r"\)")
                     for tag in ordered)


def weights_identity(identity):
    """Producer contract (Scripts.inference_plan.model_identity): a resolved
    identity always carries a file digest map and the derived weights hash
    sha256(canonical({name: digest for name, digest in files if "weight" in name})).

    Raises ``ValueError`` for any malformed or mismatched identity.
    """
    if type(identity) is not dict:
        raise ValueError("model identity must be an object")
    files = identity.get("files")
    if type(files) is not dict or not files or not all(
            type(name) is str and name
            and type(value) is str and _HEX64.fullmatch(value)
            for name, value in files.items()):
        raise ValueError("model identity files must be a nonempty digest map")
    weights = {name: value for name, value in files.items() if "weight" in name}
    if "weights" not in weights or identity.get("weights_sha256") != _content_hash(weights):
        raise ValueError("model identity weights hash mismatch")
