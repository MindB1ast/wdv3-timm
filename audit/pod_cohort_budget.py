"""Offline traffic reservations for the preliminary cohort, never launch approval."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from manager.pod_archive_check import dictionary
from wdv3_server.archive_stream import V2
from wdv3_server.report_preview import MAX_PACKAGE

from .pod_cohort_inventory import check_inventory
from .pod_deploy import WIRE
from .pod_session import Portion
from .pod_session_limits import ARCHIVE_ATTEMPTS, exchange, portion_budget
from .pod_session_preview import RemotePreview


CSV = (Path(__file__).resolve().parents[1] /
       "models/taggers/animetimm/caformer_b36.dbv4-full/selected_tags.csv")
PIN = "d99cf8cc1293bb7c7671b425d25e5f3688f6937f191ab6957de93acfefdb0e55"
DOWNLOAD = 100_000_000
UPLOADS = (15_000_000_000, 7_000_000_000)
MIN_SEARCH = 100
LABEL_COUNT = 12_476


def _full_floor(labels):
    """Count only the source Full maps, not even the second copy in raw_scores.

    pod_archive_check.scores requires every CSV key in all three maps, including
    ratings. Integer 0 is a shortest legal JSON probability. Order cannot affect
    compact UTF-8 length; additional source fields only increase it. Writer.row
    embeds this object in a distinct scores section per frame/profile. Writer.section
    base64-encodes chunks of a multiple-of-three capacity without compression.
    Thus even ignoring the enclosing array, filtered result and JSONL framing,
    4*ceil(bytes/3) is a lower bound PER FRAME. inference_export.blocks uses zlib
    only after sizing the file; import maximum applies to the uncompressed file.
    """
    source = {category: dict.fromkeys(names, 0) for category, names in labels.items()}
    size = len(json.dumps(source, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    return size, 4 * ((size + 2) // 3)


def _traffic(up, down):
    return dict(upload_bytes=up, download_bytes=down,
                upload_headroom_bytes={str(cap): cap - up for cap in UPLOADS},
                download_headroom_bytes=DOWNLOAD - down)


def _prepare(parts, retries):
    # One LinuxPrepare series on a provisioned host. Exact admission ceilings
    # at minimum lifecycle allocation; no previous transfers or extra setup.
    lifecycle = WIRE * (len(parts) + 2)
    up = down = lifecycle
    for entries in parts:
        part = SimpleNamespace(plan=SimpleNamespace(role="prepare"), input_retries=retries,
                               max_polls=Portion.max_polls)
        send, receive = portion_budget(part, entries)
        up += send
        down += receive
    return dict(input_retries=retries, max_polls=Portion.max_polls,
                lifecycle_each_way_bytes=lifecycle, **_traffic(up, down))


def _search_budget(entries, archive):
    part = SimpleNamespace(plan=SimpleNamespace(role="search"), input_retries=0,
                           max_polls=1, archive_bytes=archive)
    up, down = portion_budget(part, entries)
    lifecycle = 4 * WIRE
    return up + lifecycle, down + lifecycle


def _universal_floor():
    # Each nonempty key requires >=3 bytes, ':' and a digit. In each map
    # n-1 commas plus two braces cover at least one more byte per label.
    # Upload sizes do not affect download for non-CDN inputs.
    pair = 4 * ((2 * LABEL_COUNT * 6 + 2) // 3)
    inputs = [SimpleNamespace(cdn_md5=None, size=1)] * MIN_SEARCH
    _, down = _search_budget(inputs, MIN_SEARCH * pair)
    return dict(full_pair_base64_floor_per_frame=pair, download_bytes=down)


def _search(entries, labels):
    raw, encoded = _full_floor(labels)
    # Writer.row also retains filtered["raw_scores"], required equal by
    # pod_archive_check.scores. Both maps share ONE section: round only once.
    pair = 4 * ((2 * raw + 2) // 3)
    archive = MIN_SEARCH * pair
    # check_cuda_series and Series.validate require the same entire search
    # in every slot. Even the smallest 100 originals bound any eligible subset
    # from below. No assumption about group sizes, crops or the final split.
    smallest = sorted(entries, key=lambda e: e.size)[:MIN_SEARCH]
    up, down = _search_budget(smallest, archive)
    lifecycle = 4 * WIRE
    archive_down = ARCHIVE_ATTEMPTS * exchange(archive=archive)[1]
    controls_down = down - archive_down - lifecycle
    # Only the packet ceiling and the permission/GET exchanges affect traffic.
    preview_up, preview_down = RemotePreview("", "", MAX_PACKAGE, 1, 5, "").traffic()
    return dict(schema=V2, applies_only_to="current_cuda_search_unsplit_full_scope_v2",
                universal_floor_without_csv=_universal_floor(),
                min_frames=MIN_SEARCH, profiles=1, max_polls=1, input_retries=0,
                labels=sum(map(len, labels.values())), raw_full_json_bytes_per_frame=raw,
                raw_full_base64_floor_per_frame=encoded, full_pair_base64_floor_per_frame=pair,
                archive_floor_bytes=archive,
                archive_attempts=ARCHIVE_ATTEMPTS, archive_download_bytes=archive_down,
                control_exchanges=controls_down // exchange(1024)[1],
                control_download_bytes=controls_down, lifecycle_each_way_bytes=lifecycle,
                lower_bound=_traffic(up, down),
                source_only_download_floor_bytes=(
                    controls_down + lifecycle + ARCHIVE_ATTEMPTS * exchange(archive=MIN_SEARCH * encoded)[1]),
                blocked_for_every_split_at_or_above_minimum=down > DOWNLOAD,
                remote_preview_extra=dict(packet_limit_bytes=MAX_PACKAGE,
                                          upload_bytes=preview_up, download_bytes=preview_down),
                with_max_remote_preview=_traffic(up + preview_up, down + preview_down))


def assess(root, trusted_catalog):
    if not trusted_catalog:
        raise ValueError("catalog")
    labels = dictionary(CSV, PIN)
    if sum(map(len, labels.values())) != LABEL_COUNT:
        raise ValueError("vocabulary")
    checked = check_inventory(root, PIN, trusted_catalog=trusted_catalog, verify_history=True)
    report = checked.report
    entries = tuple(c.original for c in checked.inventory.candidates)
    parts = [entries[i:i + 128] for i in range(0, len(entries), 128)]
    sizes = list(map(len, parts))
    total = sum(e.size for e in entries)
    if (report["status"] != "preliminary" or report["authorized"] is not False
            or report["registry"] != "checked" or report["history"] != "checked"
            or report["plannable"] != 293 or sizes != [128, 128, 37]
            or report["bytes"] != total or total != 311_245_077
            or any(e.cdn_md5 is not None for e in entries)):
        raise ValueError("inventory")
    return dict(status="preliminary", authorized=False, download_limit_bytes=DOWNLOAD,
                quantity="admission_reservations", compressed_wire_traffic=False,
                prepare_scope="preprovisioned_linux_prepare_minimum_lifecycle",
                upload_limits_bytes=UPLOADS, frames=len(entries), input_bytes=total,
                prepare_portions=sizes, prepare_reservations=[_prepare(parts, n) for n in (0, 1)],
                conditional_full_search=_search(entries, labels))


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError("arguments")


def main(argv=None):
    parser = _Parser(prog="pod_cohort_budget", allow_abbrev=False)
    parser.add_argument("--root", required=True)
    parser.add_argument("--trusted-catalog", required=True)
    parser.add_argument("--check-only", required=True, action="store_true")
    try:
        args = parser.parse_args(argv)
        result = assess(args.root, args.trusted_catalog)
    except Exception:
        # Parser, filesystem, catalog and CSV exceptions can contain private data.
        print(json.dumps(dict(status="rejected", authorized=False)))
        return 1
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
