"""Synthetic replay definitions shared by Manager and executor tests."""
from . import cohort_registry as registry


def definitions(root):
    def changes(person, face, threshold):
        steps = [dict(op="set_full_threshold", category="general", value=threshold),
                 dict(op="set_enabled", detector="person", enabled=person),
                 dict(op="set_enabled", detector="face", enabled=face)]
        for source, enabled in (("person", person), ("face", face)):
            if enabled:
                steps.append(dict(op="set_region_threshold", detector=source, category="general", value=.15))
        if face:
            steps.append(dict(op="set_rule_tags", detector="face", field="allowed_tags", value=[]))
        return steps
    data = dict(A=changes(False, False, .15), C=changes(True, False, .15),
                E=changes(True, True, .15), G=changes(True, True, .25))
    data["G-fast"] = changes(True, False, .45)
    registry.append(root / "candidates.json", data)
    data["H"] = changes(True, True, .85)
    registry.append(root / "H-local.json", data["H"])
    return registry.digest(data)
