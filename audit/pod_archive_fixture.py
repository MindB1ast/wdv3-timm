"""Write a synthetic archive without loading the inference backend.

Run only in a fresh process: python -m audit.pod_archive_fixture --out DIR --crops 1
Accepts the options of audit.pod_archive_memory generate. Never use this
process for validation, measurement, inference or real inputs. The stock
filter module imports inference symbols eagerly; the two unavailable
symbols below are import placeholders only. Calling either fails. Backend
modules cache these bindings until process exit.

The generator shares repeated synthetic scores and local filter results
across ten-crop cycles. Global decisions and their parity sort still grow
with labels times views; this is not a constant-memory writer.
"""

if __name__ == "__main__":
    import sys
    from types import SimpleNamespace

    blocked = {
        "torch": None,
        "ultralytics": None,
        "_wdv3_backend.Scripts.region_tagging": SimpleNamespace(RegionTagger=None),
        "_wdv3_backend.Scripts.model": SimpleNamespace(load_yolo_model=None),
    }
    if any(name in sys.modules for name in (*blocked, "_wdv3_backend",
                                             "Scripts.region_tagging", "Scripts.model")):
        raise SystemExit("Synthetic fixture writer requires a fresh Python process")
    sys.modules.update(blocked)

    from audit.pod_archive_memory import main

    raise SystemExit(main(["generate", *sys.argv[1:]]))
