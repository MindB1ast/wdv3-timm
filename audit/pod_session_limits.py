"""Cost the same bounded SSH exchanges before admission and at the wire."""
from manager.optimizer_contract import validate_profile
from manager.pod_transport import CONTROL_BYTES
from wdv3_server.contract import digest, is_hex
from wdv3_server.manifest import check_manifest
from .remote_rental import Blocked

OVERHEAD = 65536
ARCHIVE_ATTEMPTS = 2
RECOVERIES = 2
CUDA_PAID_SCHEMA = "cuda-paid-inputs-v2"


def archive_limit(maximum):
    return 2 * maximum + OVERHEAD


def exchange(size=0, archive=0):
    response = archive_limit(archive) if archive else CONTROL_BYTES + 1
    return size + OVERHEAD, response + OVERHEAD


def portion_budget(part, entries=()):
    # Health + operation for submit, polls, result and lost responses.
    if type(part.input_retries) is not int or part.input_retries not in (0, 1):
        raise Blocked("input retry limit")
    search = int(part.plan.role == "search")
    attempts = 1 + part.input_retries
    # inputs/health replaces health. A 412 can also come from the POST itself.
    controls = 2 * (1 + part.max_polls + RECOVERIES) + attempts * (2 + search)
    up = down = 0
    for entry in entries:
        if entry.cdn_md5 is None:
            controls += attempts * (2 + search)
            up += attempts * entry.size
        else:
            up += attempts * (entry.size + OVERHEAD)
            down += attempts * OVERHEAD
    if part.plan.role != "prepare":
        controls += ARCHIVE_ATTEMPTS * (4 + search)  # probe, health/result before and after transfer
        send, receive = exchange(archive=part.archive_bytes)
        up += ARCHIVE_ATTEMPTS * send
        down += ARCHIVE_ATTEMPTS * receive
    send, receive = exchange(1024)
    return up + controls * send, down + controls * receive


def computation(profile, *, paid_vocabulary=None):
    """Names, formatting, score filters and model path aliases are not new inference."""
    normalized = validate_profile(profile)
    wd = normalized["tagger"]
    if paid_vocabulary is not None:
        # Pin the actual weights. Optional assertions about the same installed
        # labels/preprocessing do not select a different forward pass.
        if not wd["weights_sha256"] or wd["labels_sha256"] not in (None, paid_vocabulary):
            raise Blocked("ambiguous CUDA tagger")
        wd.update(labels_sha256=None, preprocess={})
    if wd["weights_sha256"]:
        wd.pop("model")
    detectors = set()
    for detector in normalized["detectors"]:
        if not detector["enabled"]:
            continue
        if paid_vocabulary is not None and (detector["kind"] != "yolo" or not detector.get("model_sha256")):
            raise Blocked("ambiguous CUDA detector")
        detector.pop("name")
        detector.pop("rules")
        if detector.get("model_sha256"):
            detector.pop("model_path", None)
        detectors.add(digest(detector))
    return digest([wd, sorted(detectors)])


def paid_inputs(part, spec, *, cuda=False):
    """Stable even if refs, generation, grouping or order of profiles change."""
    plan = part.plan
    if spec.plan != plan:
        raise Blocked("manifest mismatch")
    check_manifest(plan, spec.entries)
    if plan.role == "prepare":
        profiles = ("prepare-identity",)
    else:
        if not spec.profiles or digest(spec.profiles) != plan.profiles_sha256:
            raise Blocked("profile mismatch")
        vocabulary = plan.vocabulary_sha256 if cuda else None
        profiles = sorted({computation(p, paid_vocabulary=vocabulary) for p in spec.profiles})
        if cuda and len(profiles) != len(spec.profiles):
            raise Blocked("duplicate search profile")
    keys = [digest([plan.role, e.image_sha256, profile]) for profile in profiles for e in spec.entries]
    if len(set(keys)) != len(keys):
        raise Blocked("duplicate input/profile")
    return keys


def cuda_route(series):
    return bool(series.launch_sha256) and series.portions[0].plan.role in ("tag", "search")


def check_cuda_series(series):
    from .pod_deploy import WIRE

    first = series.portions[0]
    search = first.plan.role == "search"
    if first.plan.role not in ("tag", "search") or not is_hex(series.launch_sha256, 64):
        raise Blocked("missing CUDA launch approval")
    if any(type(n) is not int or n < WIRE * (len(series.portions) + 3)
           for n in (series.install_bytes, series.setup_download)):
        raise Blocked("CUDA lifecycle traffic budget")
    if search and (not series.split or type(first.grant) is not str or not first.grant or not is_hex(first.run)
                   or len(first.plan.inputs) < 100):
        raise Blocked("incomplete search scope")
    journals = set()
    inputs = set()
    until = 0
    for p in series.portions:
        if (p.plan.role != first.plan.role or p.session.role != first.plan.role
                or p.plan.versions_sha256 != first.plan.versions_sha256
                or p.plan.vocabulary_sha256 != first.plan.vocabulary_sha256
                or p.plan.split_sha256 != first.plan.split_sha256
                or p.session.journal_id in journals or p.session.deadline < until):
            raise Blocked("incompatible CUDA slots")
        if search:
            if (p.grant, p.run, p.plan.inputs) != (first.grant, first.run, first.plan.inputs):
                raise Blocked("changed search scope or inputs")
        else:
            if p.grant or p.run or series.split or p.plan.profiles_sha256 != first.plan.profiles_sha256:
                raise Blocked("changed tag scope or profile")
            if not inputs.isdisjoint(p.plan.inputs):
                raise Blocked("duplicate tag inputs")
            inputs.update(p.plan.inputs)
        journals.add(p.session.journal_id)
        until = p.session.deadline


def check_launch(series, operator):
    deployment = getattr(operator, "deployment", None)
    if not series.launch_sha256:
        # Legacy deliver-only operators never acquire a launch capability.
        if hasattr(type(deployment), "check_launch"):
            raise Blocked("missing launch approval")
        return
    if cuda_route(series):
        check_cuda_series(series)
        try:
            from .pod_deploy_cuda import LinuxCuda
        except ImportError as exc:
            raise Blocked("CUDA deployment unavailable") from exc
        from .pod_session_manager import ManagerOperator
        from .pod_deploy_tenant import TenantPython
        if type(operator) is not ManagerOperator or (type(deployment) is not LinuxCuda
                and not (type(deployment) is TenantPython and series.portions[0].plan.role == "tag")):
            raise Blocked("unsupported CUDA host")
    else:
        from .pod_deploy import LinuxPrepare
        if type(deployment) is not LinuxPrepare or series.portions[0].plan.role != "prepare":
            raise Blocked("unsupported host")
    deployment.check_launch(series)


def preflight(series, operator, quote, completed, reserved=0):
    check_launch(series, operator)
    up, down = reserved + series.install_bytes, series.setup_download
    paid = {}
    seen = set(completed)
    refs = set()
    cuda = cuda_route(series)
    for part in series.portions:
        spec = operator.manifest(part)
        if series.launch_sha256 and any(e.cdn_md5 is not None for e in spec.entries):
            raise Blocked("unsupported deployment input")
        keys = paid_inputs(part, spec, cuda=cuda)
        if cuda and part.plan.role == "tag":
            if len(spec.profiles) != 1 or any(e.ref in refs for e in spec.entries):
                raise Blocked("duplicate tag ref or multiple profiles")
            refs.update(e.ref for e in spec.entries)
        if not seen.isdisjoint(keys):
            raise Blocked("already paid input/profile")
        seen.update(keys)
        paid[part.ref] = keys
        send, receive = portion_budget(part, spec.entries)
        up += send
        down += receive
    if up > quote.upload_bytes or down > quote.download_bytes:
        raise Blocked("traffic budget preflight")
    if cuda and series.portions[0].plan.role == "search":
        operator.check_search(series)
    from .pod_session_manager import ManagerOperator
    if isinstance(operator, ManagerOperator):
        operator.check_series_materials(series)
    return paid, up, down
